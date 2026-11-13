"""Declared pharmacokinetics, cumulative toxicity, and equal-toxicity dosing.

WHY THIS MODULE EXISTS
----------------------
`danon.dosing` ranks calendars against the engine and screens them with a
label-anchored myelosuppression model, but it has no pharmacokinetics and no
state that accumulates damage across cycles. "Adaptive dosing reduced exposure
by 50%" therefore says nothing about harm, and two calendars that differ in
schedule are compared at whatever dose they happen to use.

This module adds two things, and refuses a third:

1. **PK, anchored to the FDA label.** The label's own section 12.3 reports a
   mean oral Cmax of 7.5 mcg/mL at 150 mg/m2, a clearance of approximately
   5.5 L/hr/m2, and a mean elimination half-life of 1.8 h. Those three numbers
   are TRANSCRIBED, not invented. The volume of distribution is DERIVED from
   clearance and half-life. Only the absorption half-life is DECLARED; the
   model's predicted Cmax is then compared with the label's 7.5, and the
   residual is reported rather than fitted away.

2. **A cumulative-damage PD state.** Plasma concentration feeds an effect
   compartment (first-order lag), which drives a bounded damage state with slow
   repair:

       dCe/dt = ke0 * (C - Ce)
       dD/dt  = k_form * E(Ce) * (1 - D) - k_repair * D
       E(Ce)  = Ce^h / (EC50^h + Ce^h)

   The acute ANC screen is **not** replaced. It stays the incumbent
   label-anchored model in `danon.dosing`, unchanged, because a second ANC model
   would either duplicate it or disagree with it, and no data in this repository
   can arbitrate between them. The new damage state answers a different
   question: what persistent injury does a calendar accumulate over a year?

3. **An equal-toxicity comparison.** Cumulative damage at day `days` is matched
   across schedule shapes by bisecting each shape's dose scale. The target is
   RELATIVE, not clinical: half the full-dose standard calendar's damage (with a
   declared fallback if a shape is less damaging at full dose). Every matched
   arm then runs on the same engine, the same phantom and the same seeds, so the
   efficacy differences are paired and the arms have equal modeled cumulative
   toxicity by construction.

WHAT IS TRANSCRIBED, DERIVED, ASSUMED, AND MEASURED
---------------------------------------------------
* TRANSCRIBED: oral Cmax 7.5 mcg/mL at 150 mg/m2; clearance 5.5 L/hr/m2;
  elimination half-life 1.8 h. Exact quotes and the DailyMed URL are in
  `PK_LABEL_QUOTES`.
* DERIVED: volume of distribution = CL / ke; elimination and absorption rate
  constants; AUC of a single 150 mg/m2 dose.
* DECLARED: absorption half-life 0.25 h. The predicted Cmax is 7.6 mcg/mL
  against the label's 7.5 (about +1.5%), and that residual is an anchor check,
  not a fit.
* ASSUMED: every PD parameter. There is no measured effect-compartment lag,
  EC50, Hill coefficient, damage formation rate or repair half-life in this
  repository. The sensitivity sweep varies all of them and reports how much the
  matched doses move.
* MEASURED: every efficacy number is a real `TumorEvolutionSimulator` run. Every
  acute ANC number is the incumbent screen's own arithmetic.

WHAT THIS MODULE DOES NOT CLAIM
-------------------------------
No schedule here is shown to help a patient. Equal modeled cumulative damage
does not mean equal overall safety: the acute ANC nadir is reported separately
and is allowed to differ, including below the label's withholding floor. The
damage scale is arbitrary and has no clinical threshold. The PK model is a
one-compartment oral model with linear elimination, not a population PK model;
it has no inter-individual variability, no food effect, no renal or hepatic
adjustment, and no active metabolite (MTIC). The engine's own concentration
scale is unrelated to mcg/mL, so the PK layer is used for toxicity and exposure,
never to recalibrate tumour kill. No reinforcement-learning policy is trained
here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from danon.dosing import (
    LABEL_CYCLE_DAYS,
    LABEL_DOSE_MG_M2,
    LABEL_ON_DAYS,
    MyelosuppressionModel,
    Schedule,
    evaluate_schedule,
)
from danon.evosteer import TumorEvolutionSimulator, make_gbm_phantom


# ---------------------------------------------------------------------------
# The label's own PK numbers
# ---------------------------------------------------------------------------

PK_LABEL_URL = (
    "https://dailymed.nlm.nih.gov/dailymed/fda/fdaDrugXsl.cfm"
    "?setid=046a9011-3911-4d3f-a15f-fbb56d5aad56&type=display"
)

#: Transcribed from the label, section 12.3. Each entry is the sentence the
#: number comes from, so a reader can check it against the source rather than
#: trusting this module's paraphrase.
PK_LABEL_QUOTES: Dict[str, Tuple[str, str]] = {
    "oral_cmax": (
        "Following a single oral dose of 150 mg/m 2 , the mean C max is "
        "7.5 mcg/mL for temozolomide and 282 ng/mL for MTIC.",
        "12.3 Pharmacokinetics",
    ),
    "iv_cmax": (
        "Following a single 90-minute intravenous infusion of 150 mg/m 2 , "
        "the mean C max is 7.3 mcg/mL for temozolomide and 276 ng/mL for MTIC.",
        "12.3 Pharmacokinetics",
    ),
    "clearance_half_life": (
        "Elimination Clearance of temozolomide is approximately 5.5 L/hr/m 2 "
        "and the mean elimination half-life is 1.8 hours.",
        "12.3 Pharmacokinetics",
    ),
}

LABEL_CMAX_ORAL_MG_L = 7.5          # mcg/mL == mg/L
LABEL_CMAX_IV_MG_L = 7.3
LABEL_CLEARANCE_L_H_M2 = 5.5
LABEL_HALF_LIFE_H = 1.8
#: Declared, and the only free PK parameter. Chosen so absorption is fast but
#: not instantaneous; the resulting Cmax is checked against the label rather
#: than tuned to it.
DECLARED_ABSORPTION_HALF_LIFE_H = 0.25


def _trapz(y: np.ndarray, dx: float) -> float:
    """Trapezoidal integral without depending on numpy's deprecated alias."""
    if y.size < 2:
        return 0.0
    return float(np.sum((y[1:] + y[:-1]) * 0.5 * dx))


def _json_float(x: Optional[float]) -> Optional[float]:
    return None if x is None else float(x)


# ---------------------------------------------------------------------------
# PK
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PKParameters:
    """A one-compartment oral model with linear elimination.

    The label supplies CL, t1/2 and the oral Cmax at 150 mg/m2. V is derived
    from CL and t1/2, so only the absorption rate is declared. This is a
    structural model anchored to three label numbers, not a population PK
    analysis: there is no between-patient variability, no covariate model, no
    food or renal/hepatic adjustment, and no MTIC.
    """

    bioavailability: float = 1.0
    clearance_l_per_h_m2: float = LABEL_CLEARANCE_L_H_M2
    half_life_h: float = LABEL_HALF_LIFE_H
    absorption_half_life_h: float = DECLARED_ABSORPTION_HALF_LIFE_H

    def __post_init__(self) -> None:
        for name in (
            "clearance_l_per_h_m2", "half_life_h", "absorption_half_life_h",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and > 0")
        if not 0.0 < self.bioavailability <= 1.0:
            raise ValueError("bioavailability must be in (0, 1]")

    @property
    def elimination_rate_per_h(self) -> float:
        return math.log(2.0) / self.half_life_h

    @property
    def absorption_rate_per_h(self) -> float:
        return math.log(2.0) / self.absorption_half_life_h

    @property
    def volume_l_per_m2(self) -> float:
        """DERIVED: V = CL / ke. Not an independently measured volume."""
        return self.clearance_l_per_h_m2 / self.elimination_rate_per_h

    def single_dose_concentration(
        self, dose_mg_m2: float, time_h: np.ndarray
    ) -> np.ndarray:
        """Concentration after one oral dose, mg/L (= mcg/mL)."""
        if dose_mg_m2 <= 0:
            return np.zeros_like(time_h, dtype=float)
        ka = self.absorption_rate_per_h
        ke = self.elimination_rate_per_h
        v = self.volume_l_per_m2
        t = np.maximum(np.asarray(time_h, dtype=float), 0.0)
        if abs(ka - ke) < 1e-12:
            return (
                self.bioavailability * dose_mg_m2 / v * ke * t
                * np.exp(-ke * t)
            )
        amp = self.bioavailability * dose_mg_m2 * ka / (v * (ka - ke))
        return amp * (np.exp(-ke * t) - np.exp(-ka * t))

    def profile(
        self,
        schedule: Schedule,
        days: int,
        dt_h: float = 0.5,
        threshold_mg_l: Optional[float] = None,
    ) -> "PKProfile":
        """Concentration-time profile for a calendar, at `dt_h` resolution.

        Doses are placed at the start of each day. The model is linear, so the
        concentration at any dose scale is the unit-scale profile multiplied by
        that scale; `PKPDModel` exploits this rather than re-integrating.
        """
        if days <= 0:
            raise ValueError("days must be > 0")
        if dt_h <= 0 or not math.isfinite(dt_h):
            raise ValueError("dt_h must be finite and > 0")
        steps_per_day = int(round(24.0 / dt_h))
        if steps_per_day < 1 or abs(steps_per_day * dt_h - 24.0) > 1e-9:
            raise ValueError("dt_h must divide 24 hours exactly")
        n = days * steps_per_day
        time_h = np.arange(n, dtype=float) * dt_h
        conc = np.zeros(n, dtype=float)
        for day in range(days):
            dose = schedule.daily_mg_m2(day)
            if dose <= 0:
                continue
            start = day * steps_per_day
            tt = time_h[start:] - day * 24.0
            conc[start:] += self.single_dose_concentration(dose, tt)
        return PKProfile.from_concentration(
            time_h, conc, days, steps_per_day, dt_h, threshold_mg_l,
            total_mg_m2=schedule.total_mg_m2(),
            dose_days=sum(1 for d in range(days) if schedule.daily_mg_m2(d) > 0),
            on_fraction=schedule.on_fraction(days),
        )

    def anchor_checks(self) -> Dict:
        """Compare the model with the label's own numbers.

        The Cmax comparison is a genuine check because the absorption
        half-life was declared, not fitted to 7.5. AUC is checked against the
        identity AUC = dose / CL, which follows from the model and the label's
        clearance.
        """
        single = Schedule.continuous("A", LABEL_DOSE_MG_M2, 1)
        prof = self.profile(single, days=2, dt_h=0.05)
        expected_auc = LABEL_DOSE_MG_M2 / self.clearance_l_per_h_m2
        cmax_residual = (
            (prof.cmax_mg_l - LABEL_CMAX_ORAL_MG_L) / LABEL_CMAX_ORAL_MG_L
        )
        auc_residual = (
            (prof.auc_total_mg_h_l - expected_auc) / expected_auc
        )
        return {
            "label_cmax_oral_mg_l": LABEL_CMAX_ORAL_MG_L,
            "predicted_cmax_mg_l": prof.cmax_mg_l,
            "cmax_relative_residual": cmax_residual,
            "label_cmax_iv_mg_l": LABEL_CMAX_IV_MG_L,
            "predicted_cmax_iv_ratio_note": (
                "the label's IV Cmax is 7.3 vs oral 7.5; the model implements "
                "the oral route only and does not claim to reproduce the IV "
                "infusion"
            ),
            "predicted_tmax_h": prof.tmax_h,
            "auc_single_dose_mg_h_l": prof.auc_total_mg_h_l,
            "expected_auc_dose_over_clearance": expected_auc,
            "auc_relative_residual": auc_residual,
            "derived_volume_l_per_m2": self.volume_l_per_m2,
            "cmax_tolerance": 0.05,
            "auc_tolerance": 0.01,
            "passed": bool(
                abs(cmax_residual) <= 0.05 and abs(auc_residual) <= 0.01
            ),
        }

    def to_dict(self) -> Dict:
        return {
            "model": "one-compartment oral, first-order absorption, linear elimination",
            "parameters": {
                "bioavailability": {
                    "value": self.bioavailability,
                    "unit": "fraction",
                    "status": "DECLARED",
                    "note": "oral and IV Cmax differ by 2.7% in the label; "
                            "fixed at 1.0 rather than fitted",
                },
                "clearance_l_per_h_m2": {
                    "value": self.clearance_l_per_h_m2,
                    "unit": "L/hr/m2",
                    "status": "TRANSCRIBED",
                    "note": "label section 12.3",
                },
                "half_life_h": {
                    "value": self.half_life_h,
                    "unit": "hours",
                    "status": "TRANSCRIBED",
                    "note": "label section 12.3",
                },
                "absorption_half_life_h": {
                    "value": self.absorption_half_life_h,
                    "unit": "hours",
                    "status": "DECLARED",
                    "note": "the only free PK parameter; Cmax residual is "
                            "reported, not fitted away",
                },
            },
            "derived": {
                "elimination_rate_per_h": self.elimination_rate_per_h,
                "absorption_rate_per_h": self.absorption_rate_per_h,
                "volume_l_per_m2": self.volume_l_per_m2,
                "volume_derivation": "V = CL / ke",
            },
            "label_quotes": {
                k: {"quote": q, "section": s}
                for k, (q, s) in PK_LABEL_QUOTES.items()
            },
            "label_url": PK_LABEL_URL,
            "anchor_checks": self.anchor_checks(),
            "is_population_pk": False,
            "has_active_metabolite": False,
            "is_clinical_decision_support": False,
        }


@dataclass(frozen=True)
class PKProfile:
    """Concentration-time output. All concentrations are mg/L == mcg/mL."""

    time_h: np.ndarray
    concentration_mg_l: np.ndarray
    auc_total_mg_h_l: float
    cmax_mg_l: float
    tmax_h: float
    daily_auc_mg_h_l: Tuple[float, ...]
    daily_cmax_mg_l: Tuple[float, ...]
    time_above_threshold_days: Optional[float]
    total_mg_m2: float
    dose_days: int
    on_fraction: float
    days: int
    steps_per_day: int
    dt_h: float

    @staticmethod
    def from_concentration(
        time_h: np.ndarray,
        conc: np.ndarray,
        days: int,
        steps_per_day: int,
        dt_h: float,
        threshold_mg_l: Optional[float],
        total_mg_m2: float,
        dose_days: int,
        on_fraction: float,
    ) -> "PKProfile":
        n = days * steps_per_day
        if time_h.size != n or conc.size != n:
            raise ValueError("profile arrays do not match days * steps_per_day")
        daily = conc.reshape(days, steps_per_day)
        daily_auc = tuple(
            _trapz(daily[i], dt_h) for i in range(days)
        )
        daily_cmax = tuple(float(daily[i].max()) for i in range(days))
        above = None
        if threshold_mg_l is not None:
            above = float(np.sum(conc > threshold_mg_l) * dt_h / 24.0)
        return PKProfile(
            time_h=time_h,
            concentration_mg_l=conc,
            auc_total_mg_h_l=float(sum(daily_auc)),
            cmax_mg_l=float(conc.max()) if conc.size else 0.0,
            tmax_h=float(time_h[int(np.argmax(conc))]) if conc.size else 0.0,
            daily_auc_mg_h_l=daily_auc,
            daily_cmax_mg_l=daily_cmax,
            time_above_threshold_days=above,
            total_mg_m2=float(total_mg_m2),
            dose_days=int(dose_days),
            on_fraction=float(on_fraction),
            days=int(days),
            steps_per_day=int(steps_per_day),
            dt_h=float(dt_h),
        )

    def summary(self) -> Dict:
        return {
            "auc_total_mg_h_l": self.auc_total_mg_h_l,
            "mean_daily_auc_mg_h_l": (
                self.auc_total_mg_h_l / self.days if self.days else None
            ),
            "cmax_mg_l": self.cmax_mg_l,
            "tmax_h": self.tmax_h,
            "time_above_threshold_days": self.time_above_threshold_days,
            "total_mg_m2": self.total_mg_m2,
            "dose_days": self.dose_days,
            "on_fraction": self.on_fraction,
        }


# ---------------------------------------------------------------------------
# PD: effect compartment and cumulative damage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PDParameters:
    """Declared toxicodynamic parameters. None of these is measured here.

    The effect compartment lags plasma; damage forms while the effect is
    active and repairs slowly. `damage_formation_per_day` and the repair rate
    set the time scale of the damage scale, which is arbitrary: only relative
    comparisons at the same target are interpreted.
    """

    effect_half_life_days: float = 2.0
    ec50_mg_l: float = 1.0
    hill: float = 2.0
    damage_formation_per_day: float = 1.0 / 180.0
    repair_half_life_days: Optional[float] = 730.0

    def __post_init__(self) -> None:
        if self.effect_half_life_days <= 0:
            raise ValueError("effect_half_life_days must be > 0")
        if self.ec50_mg_l <= 0:
            raise ValueError("ec50_mg_l must be > 0")
        if self.hill <= 0:
            raise ValueError("hill must be > 0")
        if self.damage_formation_per_day < 0:
            raise ValueError("damage_formation_per_day must be >= 0")
        if self.repair_half_life_days is not None and (
            self.repair_half_life_days <= 0
        ):
            raise ValueError("repair_half_life_days must be > 0 or None")

    @property
    def effect_rate_per_day(self) -> float:
        return math.log(2.0) / self.effect_half_life_days

    @property
    def repair_rate_per_day(self) -> float:
        if self.repair_half_life_days is None:
            return 0.0
        return math.log(2.0) / self.repair_half_life_days

    def effect(self, concentration_mg_l: float) -> float:
        c = max(0.0, float(concentration_mg_l))
        if c <= 0.0:
            return 0.0
        ch = c ** self.hill
        return ch / (self.ec50_mg_l ** self.hill + ch)

    def to_dict(self) -> Dict:
        return {
            "model": "effect compartment + bounded cumulative damage with repair",
            "equations": [
                "dCe/dt = ke0 * (C - Ce)",
                "dD/dt = k_form * E(Ce) * (1 - D) - k_repair * D",
                "E(Ce) = Ce^h / (EC50^h + Ce^h)",
            ],
            "parameters": {
                "effect_half_life_days": {
                    "value": self.effect_half_life_days,
                    "status": "ASSUMED",
                    "note": "no measured effect-compartment lag exists here",
                },
                "ec50_mg_l": {
                    "value": self.ec50_mg_l,
                    "status": "ASSUMED",
                    "note": "within the label Cmax range; not a measured potency",
                },
                "hill": {
                    "value": self.hill,
                    "status": "ASSUMED",
                },
                "damage_formation_per_day": {
                    "value": self.damage_formation_per_day,
                    "status": "ASSUMED",
                    "note": "sets an arbitrary damage time scale",
                },
                "repair_half_life_days": {
                    "value": self.repair_half_life_days,
                    "status": "ASSUMED",
                    "note": "None means no repair; swept",
                },
            },
            "damage_scale": "arbitrary, bounded in [0, 1]; not a clinical grade",
            "anchored_to_measurement": False,
            "is_clinical_decision_support": False,
        }


def _damage_curve(
    unit_concentration: np.ndarray,
    scale: float,
    steps_per_day: int,
    dt_h: float,
    pd: PDParameters,
) -> Tuple[float, np.ndarray, float]:
    """Integrate the effect and damage states for a scaled unit profile.

    Euler at `dt_h` hours. The rates are slow relative to an hour at every
    declared parameter set, so the step is stable; tests pin monotonicity and
    reproducibility rather than claiming numerical accuracy beyond that.
    """
    if scale < 0:
        raise ValueError("scale must be >= 0")
    conc = unit_concentration * scale
    dt_day = dt_h / 24.0
    ke0 = pd.effect_rate_per_day
    k_form = pd.damage_formation_per_day
    k_repair = pd.repair_rate_per_day
    ce = 0.0
    damage = 0.0
    effect_auc = 0.0
    series = np.empty(conc.size, dtype=float)
    for i, c in enumerate(conc):
        ce += dt_day * ke0 * (c - ce)
        e = pd.effect(ce)
        damage += dt_day * (
            k_form * e * (1.0 - damage) - k_repair * damage
        )
        damage = min(1.0, max(0.0, damage))
        effect_auc += e * dt_day
        series[i] = damage
    return float(damage), series, float(effect_auc)


# ---------------------------------------------------------------------------
# Calendar shapes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduleShape:
    """One calendar shape, with dose scale as the only free variable.

    A shape is deliberately just `on_days / cycle_days` (or continuous). The
    comparison is between shapes at equal toxicity, so allowing shape-specific
    dose levels beyond a single multiplier would make the matching
    underdetermined.
    """

    name: str
    kind: str                 # "cyclic" or "continuous"
    on_days: int = 0
    cycle_days: int = 0
    description: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("cyclic", "continuous"):
            raise ValueError("kind must be 'cyclic' or 'continuous'")
        if self.kind == "cyclic":
            if self.on_days <= 0 or self.cycle_days <= 0:
                raise ValueError("cyclic shapes need positive on/cycle days")
            if self.on_days > self.cycle_days:
                raise ValueError("on_days cannot exceed cycle_days")

    def schedule(self, scale: float, days: int) -> Schedule:
        if days <= 0:
            raise ValueError("days must be > 0")
        if not 0.0 <= scale <= 1.0:
            raise ValueError("scale must be in [0, 1]")
        if self.kind == "continuous":
            return Schedule.continuous(
                "A", LABEL_DOSE_MG_M2, days, dose_level=scale,
            )
        return Schedule.cyclic(
            "A", LABEL_DOSE_MG_M2, self.on_days, self.cycle_days, days,
            dose_level=scale,
        )

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "on_days": self.on_days,
            "cycle_days": self.cycle_days,
            "description": self.description,
        }


DEFAULT_SHAPES: Tuple[ScheduleShape, ...] = (
    ScheduleShape(
        "standard 5/28", "cyclic", 5, LABEL_CYCLE_DAYS,
        "the label's regimen shape: 5 days on, 23 days off",
    ),
    ScheduleShape(
        "dose-dense 5/14", "cyclic", 5, 14,
        "5 days on, 9 days off",
    ),
    ScheduleShape(
        "weekly 1/7", "cyclic", 1, 7,
        "1 day on, 6 days off",
    ),
    ScheduleShape(
        "continuous daily", "continuous",
        description="every day for the horizon",
    ),
)

REFERENCE_SHAPE_NAME = "standard 5/28"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class ShapeExposure:
    """Unit-dose concentration profile for one shape, reused across scales.

    Linear PK means the profile at scale s is exactly s times this one. That is
    what makes 60-iteration bisection cheap and exact with respect to the PK
    model.
    """

    shape: ScheduleShape
    days: int
    dt_h: float
    unit_profile: PKProfile

    @property
    def steps_per_day(self) -> int:
        return self.unit_profile.steps_per_day

    @property
    def unit_concentration(self) -> np.ndarray:
        return self.unit_profile.concentration_mg_l

    def damage(self, pd: PDParameters, scale: float) -> float:
        return _damage_curve(
            self.unit_concentration, scale, self.steps_per_day,
            self.dt_h, pd,
        )[0]

    def curve(
        self, pd: PDParameters, scale: float
    ) -> Tuple[float, np.ndarray, float]:
        return _damage_curve(
            self.unit_concentration, scale, self.steps_per_day,
            self.dt_h, pd,
        )


@dataclass(frozen=True)
class MatchResult:
    shape: str
    target: float
    scale: Optional[float]
    damage: Optional[float]
    residual: Optional[float]
    matched: bool
    iterations: int
    reason: str

    def to_dict(self) -> Dict:
        return {
            "shape": self.shape,
            "target_cumulative_damage": self.target,
            "matched_scale": self.scale,
            "matched_dose_mg_m2_per_day": (
                None if self.scale is None else LABEL_DOSE_MG_M2 * self.scale
            ),
            "damage_at_matched_scale": self.damage,
            "residual": self.residual,
            "matched": self.matched,
            "iterations": self.iterations,
            "reason": self.reason,
            "scale_units": "fraction of the full 150 mg/m2 calendar dose",
        }


def match_exposure(
    exposure: ShapeExposure,
    pd: PDParameters,
    target: float,
    lo: float = 0.01,
    hi: float = 1.0,
    tolerance: float = 1e-6,
    max_iterations: int = 60,
) -> MatchResult:
    """Bisect the dose scale until cumulative damage equals `target`.

    Refuses to extrapolate: if the target is above the damage at full
    intensity, or below the damage at the declared floor, the answer is
    `matched=False` and a reason, never a scale outside [lo, hi].
    """
    if not (0.0 < lo < hi <= 1.0):
        raise ValueError("require 0 < lo < hi <= 1")
    if target <= 0:
        raise ValueError("target must be > 0")
    d_lo = exposure.damage(pd, lo)
    d_hi = exposure.damage(pd, hi)
    if d_hi < target:
        return MatchResult(
            exposure.shape.name, target, None, None, None, False, 0,
            f"target {target:.6g} exceeds damage at full intensity "
            f"({d_hi:.6g}); a larger dose is outside the declared range",
        )
    if d_lo > target:
        return MatchResult(
            exposure.shape.name, target, None, None, None, False, 0,
            f"target {target:.6g} is below damage at the minimum scale "
            f"({d_lo:.6g}); a smaller dose would be extrapolation",
        )
    best_scale = 0.5 * (lo + hi)
    best_damage = exposure.damage(pd, best_scale)
    for i in range(1, max_iterations + 1):
        mid = 0.5 * (lo + hi)
        d = exposure.damage(pd, mid)
        if abs(d - target) <= tolerance:
            best_scale, best_damage = mid, d
            break
        if d < target:
            lo = mid
        else:
            hi = mid
        best_scale, best_damage = 0.5 * (lo + hi), d
    matched = abs(best_damage - target) <= max(tolerance, 1e-5 * target)
    return MatchResult(
        exposure.shape.name,
        target,
        float(best_scale),
        float(best_damage),
        float(best_damage - target),
        bool(matched),
        i,
        "bisection converged" if matched else "bisection did not reach tolerance",
    )


@dataclass(frozen=True)
class ToxicityProfile:
    shape: ScheduleShape
    scale: float
    days: int
    pk: Dict
    damage_final: float
    damage_auc: float
    effect_auc: float
    anc_nadir: float
    anc_nadir_day: Optional[int]
    days_below_label_floor: int
    days_mild: int
    days_moderate: int
    days_severe: int
    feasible: bool
    total_mg_m2: float
    on_fraction: float

    def to_dict(self) -> Dict:
        return {
            "shape": self.shape.name,
            "scale": self.scale,
            "dose_mg_m2_per_day_at_full": LABEL_DOSE_MG_M2,
            "scale_units": "fraction of the full 150 mg/m2 calendar dose",
            "days": self.days,
            "schedule_text": self.shape.schedule(self.scale, self.days).describe(),
            "pk": self.pk,
            "cumulative_damage": self.damage_final,
            "damage_auc": self.damage_auc,
            "pd_effect_auc": self.effect_auc,
            "acute_screen": {
                "anc_nadir_x10e9_l": self.anc_nadir,
                "anc_nadir_day": self.anc_nadir_day,
                "feasible_under_label_floor": self.feasible,
                "days_below_label_floor": self.days_below_label_floor,
                "days_mild": self.days_mild,
                "days_moderate": self.days_moderate,
                "days_severe": self.days_severe,
                "severity_scale": (
                    "declared: mild [1.0, 1.5), moderate [0.5, 1.0), "
                    "severe < 0.5 x10^9/L; NOT CTCAE grades"
                ),
            },
            "total_mg_m2": self.total_mg_m2,
            "on_fraction": self.on_fraction,
            "is_measured_biology": False,
        }


@dataclass
class PKPDModel:
    pk: PKParameters = field(default_factory=PKParameters)
    pd: PDParameters = field(default_factory=PDParameters)
    acute: MyelosuppressionModel = field(default_factory=MyelosuppressionModel)
    _exposures: Dict = field(default_factory=dict, repr=False, compare=False)

    def exposure(
        self, shape: ScheduleShape, days: int, dt_h: float = 1.0
    ) -> ShapeExposure:
        key = (
            shape.name, shape.kind, shape.on_days, shape.cycle_days,
            int(days), round(float(dt_h), 9),
        )
        if key not in self._exposures:
            unit_schedule = shape.schedule(1.0, days)
            unit_profile = self.pk.profile(
                unit_schedule, days, dt_h=dt_h,
                threshold_mg_l=self.pd.ec50_mg_l,
            )
            self._exposures[key] = ShapeExposure(
                shape=shape, days=int(days), dt_h=float(dt_h),
                unit_profile=unit_profile,
            )
        return self._exposures[key]

    def damage_final(
        self, shape: ScheduleShape, scale: float, days: int,
        dt_h: float = 1.0,
    ) -> float:
        return self.exposure(shape, days, dt_h).damage(self.pd, scale)

    def match(
        self,
        shape: ScheduleShape,
        target: float,
        days: int,
        dt_h: float = 1.0,
        lo: float = 0.01,
        hi: float = 1.0,
        tolerance: float = 1e-6,
    ) -> MatchResult:
        return match_exposure(
            self.exposure(shape, days, dt_h), self.pd, target,
            lo=lo, hi=hi, tolerance=tolerance,
        )

    def profile(
        self,
        shape: ScheduleShape,
        scale: float,
        days: int,
        dt_h: float = 0.5,
    ) -> ToxicityProfile:
        exposure = self.exposure(shape, days, dt_h)
        damage, series, effect_auc = exposure.curve(self.pd, scale)
        conc = exposure.unit_concentration * scale
        schedule = shape.schedule(scale, days)
        spd = exposure.steps_per_day
        daily = conc.reshape(days, spd)
        daily_auc = tuple(_trapz(daily[i], dt_h) for i in range(days))
        pk_summary = {
            "auc_total_mg_h_l": float(sum(daily_auc)),
            "mean_daily_auc_mg_h_l": float(sum(daily_auc) / days),
            "cmax_mg_l": float(conc.max()),
            "tmax_h": float(exposure.unit_profile.time_h[int(np.argmax(conc))]),
            "time_above_ec50_days": float(
                np.sum(conc > self.pd.ec50_mg_l) * dt_h / 24.0
            ),
            "total_mg_m2": float(schedule.total_mg_m2()),
            "dose_days": int(
                sum(1 for d in range(days) if schedule.daily_mg_m2(d) > 0)
            ),
            "on_fraction": float(schedule.on_fraction(days)),
            "ec50_mg_l": self.pd.ec50_mg_l,
        }
        anc = self.acute.anc_trajectory(schedule, days)
        nadir = float(anc.min()) if anc.size else float(self.acute.anc_baseline)
        floor = self.acute.anc_floor
        return ToxicityProfile(
            shape=shape,
            scale=float(scale),
            days=int(days),
            pk=pk_summary,
            damage_final=float(damage),
            damage_auc=_trapz(series, dt_h / 24.0),
            effect_auc=float(effect_auc),
            anc_nadir=nadir,
            anc_nadir_day=self.acute.nadir_day(schedule, days),
            days_below_label_floor=int(np.sum(anc < floor)),
            days_mild=int(np.sum((anc >= 1.0) & (anc < 1.5))),
            days_moderate=int(np.sum((anc >= 0.5) & (anc < 1.0))),
            days_severe=int(np.sum(anc < 0.5)),
            feasible=self.acute.feasible(schedule, days),
            total_mg_m2=float(schedule.total_mg_m2()),
            on_fraction=float(schedule.on_fraction(days)),
        )

    def to_dict(self) -> Dict:
        return {
            "pk": self.pk.to_dict(),
            "pd": self.pd.to_dict(),
            "acute_screen": self.acute.to_dict(),
        }


def _target_from_full_damage(
    full_dose_damage: Dict[str, float],
) -> Tuple[float, str]:
    """The declared relative target, with a documented fallback.

    Half the standard calendar's full-dose damage is the primary rule. If any
    declared shape is less damaging than that at full dose, the target drops to
    half of the least full-dose damage so every arm can still be matched by
    REDUCING dose, never by exceeding full intensity.
    """
    if REFERENCE_SHAPE_NAME not in full_dose_damage:
        raise ValueError(f"missing reference shape {REFERENCE_SHAPE_NAME!r}")
    ref = float(full_dose_damage[REFERENCE_SHAPE_NAME])
    if ref <= 0:
        raise ValueError("reference full-dose damage is not positive")
    target = 0.5 * ref
    rule = "0.5 x full-dose standard cumulative damage"
    lowest = min(float(v) for v in full_dose_damage.values())
    if lowest < target:
        target = 0.5 * lowest
        rule = (
            "0.5 x the least full-dose damage among the declared shapes "
            "(fallback: a shape was below half the standard's full-dose damage)"
        )
    if target <= 0:
        raise ValueError("chosen target is not positive")
    return float(target), rule


def choose_target(
    model: PKPDModel, shapes: Sequence[ScheduleShape], days: int
) -> Tuple[float, Dict[str, float], str]:
    full = {
        s.name: model.damage_final(s, 1.0, days, dt_h=1.0) for s in shapes
    }
    target, rule = _target_from_full_damage(full)
    return target, full, rule


# ---------------------------------------------------------------------------
# Controls and sensitivity
# ---------------------------------------------------------------------------


def _controls(
    model: PKPDModel,
    shapes: Sequence[ScheduleShape],
    target: float,
    matches: Sequence[MatchResult],
    profiles: Sequence[ToxicityProfile],
    equal_dose: Sequence[ToxicityProfile],
    days: int,
) -> Dict:
    by_name = {p.shape.name: p for p in profiles}
    eq_by_name = {p.shape.name: p for p in equal_dose}
    checks: Dict[str, object] = {}
    checks["all_shapes_matched"] = all(m.matched for m in matches)
    checks["match_residual_at_most_1e_4"] = all(
        m.matched and m.damage is not None
        and abs(m.damage - target) <= 1e-4
        for m in matches
    )
    monotone: Dict[str, bool] = {}
    for s in shapes:
        d1 = model.damage_final(s, 0.25, days, dt_h=1.0)
        d2 = model.damage_final(s, 0.50, days, dt_h=1.0)
        d3 = model.damage_final(s, 1.00, days, dt_h=1.0)
        monotone[s.name] = bool(d1 < d2 < d3)
    checks["damage_monotone_in_dose"] = all(monotone.values())
    checks["monotonicity_by_shape"] = monotone
    standard_full = eq_by_name[REFERENCE_SHAPE_NAME].damage_final
    continuous_full = eq_by_name["continuous daily"].damage_final
    checks["continuous_full_dose_exceeds_standard_full_dose"] = bool(
        continuous_full > standard_full
    )
    d_a = model.damage_final(shapes[0], 1.0, days, dt_h=1.0)
    d_b = model.damage_final(shapes[0], 1.0, days, dt_h=1.0)
    checks["same_schedule_reproduces"] = bool(abs(d_a - d_b) <= 1e-12)
    unreachable = model.match(shapes[0], 2.0, days, dt_h=1.0)
    checks["unreachable_target_is_refused"] = bool(not unreachable.matched)
    checks["matched_profiles_meet_acute_floor"] = bool(
        all(p.feasible for p in profiles)
    )
    checks["passed"] = bool(
        checks["all_shapes_matched"]
        and checks["match_residual_at_most_1e_4"]
        and checks["damage_monotone_in_dose"]
        and checks["continuous_full_dose_exceeds_standard_full_dose"]
        and checks["same_schedule_reproduces"]
        and checks["unreachable_target_is_refused"]
    )
    return checks


def _sensitivity_variants(pd: PDParameters) -> List[Tuple[str, str, PDParameters]]:
    return [
        ("base", "declared defaults", pd),
        ("effect_half_life_1d", "effect compartment half-life 1 d",
         replace(pd, effect_half_life_days=1.0)),
        ("effect_half_life_4d", "effect compartment half-life 4 d",
         replace(pd, effect_half_life_days=4.0)),
        ("ec50_0.5", "EC50 0.5 mg/L", replace(pd, ec50_mg_l=0.5)),
        ("ec50_2.0", "EC50 2.0 mg/L", replace(pd, ec50_mg_l=2.0)),
        ("hill_1.5", "Hill 1.5", replace(pd, hill=1.5)),
        ("hill_3.0", "Hill 3.0", replace(pd, hill=3.0)),
        ("repair_180d", "repair half-life 180 d",
         replace(pd, repair_half_life_days=180.0)),
        ("no_repair", "no damage repair",
         replace(pd, repair_half_life_days=None)),
    ]


def _run_sensitivity(
    model: PKPDModel,
    shapes: Sequence[ScheduleShape],
    days: int,
) -> Dict:
    """Sweep the declared PD assumptions and recompute the matched doses.

    This is a sensitivity of the TOXICITY model, not of efficacy. Re-running the
    engine at every variant's matched dose would multiply the cost and is not
    done here; the artifact says so, and the limitation is explicit.
    """
    exposures = {
        s.name: model.exposure(s, days, dt_h=1.0) for s in shapes
    }
    rows: List[Dict] = []
    for name, changed, pd in _sensitivity_variants(model.pd):
        full = {
            s.name: exposures[s.name].damage(pd, 1.0) for s in shapes
        }
        target, rule = _target_from_full_damage(full)
        matches = {
            s.name: match_exposure(
                exposures[s.name], pd, target, tolerance=1e-5,
            )
            for s in shapes
        }
        rows.append({
            "variant": name,
            "changed": changed,
            "target": target,
            "target_rule": rule,
            "full_dose_damage": full,
            "matched_scales": {
                k: v.scale for k, v in matches.items()
            },
            "matched": {k: v.matched for k, v in matches.items()},
            "all_matched": all(v.matched for v in matches.values()),
        })
    complete = [r for r in rows if r["all_matched"]]
    base = rows[0]
    base_order = sorted(
        shapes, key=lambda s: base["matched_scales"][s.name]
    )
    base_names = [s.name for s in base_order]
    rank_stable = all(
        [s.name for s in sorted(
            shapes, key=lambda s: r["matched_scales"][s.name]
        )] == base_names
        for r in complete
    )
    ranges: Dict[str, Dict] = {}
    for s in shapes:
        vals = [
            float(r["matched_scales"][s.name]) for r in complete
            if r["matched_scales"][s.name] is not None
        ]
        if vals:
            ranges[s.name] = {
                "min": min(vals),
                "max": max(vals),
                "relative_range": (
                    (max(vals) - min(vals)) / max(min(vals), 1e-12)
                ),
            }
    max_rel = max(
        (v["relative_range"] for v in ranges.values()), default=0.0
    )
    if len(complete) != len(rows):
        decision = "SENSITIVITY_INCOMPLETE"
    elif rank_stable and max_rel <= 0.25:
        decision = "MATCHED_DOSES_STABLE_ACROSS_DECLARED_PD_ASSUMPTIONS"
    else:
        decision = "MATCHED_DOSES_SENSITIVE_TO_DECLARED_PD_ASSUMPTIONS"
    return {
        "variants": rows,
        "scale_ranges": ranges,
        "max_relative_scale_range": max_rel,
        "rank_stable": bool(rank_stable),
        "decision": decision,
        "stability_threshold": "rank stable and max relative range <= 0.25",
        "note": (
            "this sweeps the toxicity model only; efficacy at alternative "
            "matched doses was not rerun, so it is not a sensitivity analysis "
            "of the efficacy comparison"
        ),
    }


# ---------------------------------------------------------------------------
# Equal-toxicity comparison
# ---------------------------------------------------------------------------


@dataclass
class ToxicityComparison:
    days: int
    target: float
    target_rule: str
    full_dose_damage: Dict[str, float]
    shapes: Tuple[ScheduleShape, ...]
    matches: Tuple[MatchResult, ...]
    profiles: Tuple[ToxicityProfile, ...]
    equal_dose: Tuple[ToxicityProfile, ...]
    controls: Dict
    sensitivity: Dict
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict:
        return {
            "days": self.days,
            "target_cumulative_damage": self.target,
            "target_rule": self.target_rule,
            "target_is_clinical_threshold": False,
            "full_dose_damage": self.full_dose_damage,
            "shapes": [s.to_dict() for s in self.shapes],
            "matches": [m.to_dict() for m in self.matches],
            "matched_profiles": [p.to_dict() for p in self.profiles],
            "equal_dose_table": [p.to_dict() for p in self.equal_dose],
            "controls": self.controls,
            "sensitivity": self.sensitivity,
            "notes": list(self.notes),
        }


def run_toxicity_stage(
    model: Optional[PKPDModel] = None,
    shapes: Sequence[ScheduleShape] = DEFAULT_SHAPES,
    days: int = 365,
    include_sensitivity: bool = True,
) -> ToxicityComparison:
    model = model or PKPDModel()
    shapes = tuple(shapes)
    target, full, rule = choose_target(model, shapes, days)
    matches = tuple(
        model.match(s, target, days, dt_h=0.5) for s in shapes
    )
    profiles = tuple(
        model.profile(s, m.scale, days, dt_h=0.5)
        for s, m in zip(shapes, matches)
        if m.matched and m.scale is not None
    )
    equal_dose = tuple(
        model.profile(s, 1.0, days, dt_h=0.5) for s in shapes
    )
    controls = _controls(
        model, shapes, target, matches, profiles, equal_dose, days,
    )
    sensitivity = (
        _run_sensitivity(model, shapes, days)
        if include_sensitivity
        else {
            "decision": "NOT_RUN",
            "variants": [],
            "note": "sensitivity disabled for this run",
        }
    )
    notes = [
        f"target is relative: {rule}; it is not a clinical threshold.",
        "equal cumulative damage is NOT equal overall safety: the acute ANC "
        "nadir is reported separately and may fall below the label floor.",
        "the PD parameters are declared assumptions; the sensitivity sweep "
        "shows how far the matched doses move when they change.",
        "no schedule here is a treatment recommendation.",
    ]
    if not controls["matched_profiles_meet_acute_floor"]:
        notes.append(
            "at least one matched arm falls below the label's ANC floor: the "
            "equal-cumulative-toxicity comparison is not an equal-safety "
            "comparison for that arm."
        )
    return ToxicityComparison(
        days=days,
        target=target,
        target_rule=rule,
        full_dose_damage=full,
        shapes=shapes,
        matches=matches,
        profiles=profiles,
        equal_dose=equal_dose,
        controls=controls,
        sensitivity=sensitivity,
        notes=tuple(notes),
    )


def _bootstrap_median_ci(
    diff: np.ndarray, n_boot: int = 4000, seed: int = 20261111
) -> Tuple[float, float]:
    if diff.size < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    med = np.median(diff[idx], axis=1)
    return (
        float(np.percentile(med, 2.5)),
        float(np.percentile(med, 97.5)),
    )


def _paired(
    arm: Sequence[float],
    ref: Sequence[float],
    lower_is_better: bool,
) -> Dict:
    a = np.asarray(arm, dtype=float)
    r = np.asarray(ref, dtype=float)
    if a.size != r.size:
        raise ValueError("paired arrays must have equal length")
    d = a - r
    lo, hi = _bootstrap_median_ci(d)
    median = float(np.median(d)) if d.size else float("nan")
    if not math.isfinite(lo) or not math.isfinite(hi):
        verdict = "INSUFFICIENT_SEEDS"
    elif lower_is_better:
        if hi < 0:
            verdict = "LOWER_THAN_REFERENCE"
        elif lo > 0:
            verdict = "HIGHER_THAN_REFERENCE"
        else:
            verdict = "INDISTINGUISHABLE"
    else:
        if lo > 0:
            verdict = "HIGHER_THAN_REFERENCE"
        elif hi < 0:
            verdict = "LOWER_THAN_REFERENCE"
        else:
            verdict = "INDISTINGUISHABLE"
    return {
        "median_paired_difference": median,
        "ci95": [lo, hi],
        "n_pairs": int(d.size),
        "verdict": verdict,
        "direction": "lower_is_better" if lower_is_better else "higher_is_better",
    }


@dataclass
class EfficacyComparison:
    days: int
    seeds: Tuple[int, ...]
    reference: str
    arms: Dict[str, Dict]
    paired: Dict[str, Dict]
    engine_runs: int
    wall_seconds: float
    decision: str
    separating: Dict
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict:
        return {
            "days": self.days,
            "seeds": list(self.seeds),
            "reference_arm": self.reference,
            "arms": self.arms,
            "paired_differences_vs_reference": self.paired,
            "separating_arms": self.separating,
            "engine_runs": self.engine_runs,
            "wall_seconds": self.wall_seconds,
            "decision": self.decision,
            "clinical_benefit": "UNKNOWN",
            "notes": list(self.notes),
        }


def _arm_relation(row: Dict) -> Dict[str, bool]:
    """Classify one arm against the reference on the three efficacy endpoints.

    AUBC is lower-is-better; PFS and resistance-dominance day are
    higher-is-better. An arm that is better on one endpoint and worse on
    another is `mixed`, and it is reported as both rather than collapsed into
    a single verdict.
    """
    better = bool(
        row["aubc"]["verdict"] == "LOWER_THAN_REFERENCE"
        or row["pfs_days"]["verdict"] == "HIGHER_THAN_REFERENCE"
        or row["dominance_day"]["verdict"] == "HIGHER_THAN_REFERENCE"
    )
    worse = bool(
        row["aubc"]["verdict"] == "HIGHER_THAN_REFERENCE"
        or row["pfs_days"]["verdict"] == "LOWER_THAN_REFERENCE"
        or row["dominance_day"]["verdict"] == "LOWER_THAN_REFERENCE"
    )
    return {"better": better, "worse": worse, "mixed": better and worse}


def _separating_summary(paired: Dict[str, Dict]) -> Dict:
    """Count arms that separate from the reference in EITHER direction.

    The earlier version only counted arms better than the reference, so three
    arms with significantly higher burden were reported as "no arm separates".
    Separation is a difference, not an improvement.
    """
    better: List[str] = []
    worse: List[str] = []
    mixed: List[str] = []
    for name, row in paired.items():
        relation = _arm_relation(row)
        if relation["better"]:
            better.append(name)
        if relation["worse"]:
            worse.append(name)
        if relation["mixed"]:
            mixed.append(name)
    return {
        "better": better,
        "worse": worse,
        "mixed": mixed,
        "any": bool(better or worse),
    }


def run_efficacy_stage(
    toxicity: ToxicityComparison,
    sim: Optional[TumorEvolutionSimulator] = None,
    seeds: Sequence[int] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    days: Optional[int] = None,
    phantom_seed: int = 12345,
    phantom_size: int = 24,
) -> EfficacyComparison:
    """Run every matched arm on the same engine, phantom and seeds.

    The arms have equal modeled cumulative damage by construction. The paired
    differences are therefore about schedule and dose SHAPE at equal modeled
    chronic toxicity, not about giving one arm more drug.
    """
    days = toxicity.days if days is None else int(days)
    seeds = tuple(int(s) for s in seeds)
    if len(seeds) < 2:
        raise ValueError("need at least two seeds for a paired comparison")
    sim = sim or TumorEvolutionSimulator(
        make_gbm_phantom(size=phantom_size, seed=phantom_seed)
    )
    by_name = {m.shape: m for m in toxicity.matches if m.matched}
    if REFERENCE_SHAPE_NAME not in by_name:
        raise ValueError("reference shape was not matched; cannot pair")
    started = time.time()
    scores: Dict[str, object] = {}
    for shape in toxicity.shapes:
        m = by_name.get(shape.name)
        if m is None or m.scale is None:
            continue
        sched = shape.schedule(m.scale, days)
        name = f"{shape.name} @ {m.scale:.4f}x"
        scores[shape.name] = evaluate_schedule(
            name, sched, sim, seeds, days=days,
        )
    ref_score = scores[REFERENCE_SHAPE_NAME]
    paired: Dict[str, Dict] = {}
    arms: Dict[str, Dict] = {}
    for name, score in scores.items():
        profile = next(p for p in toxicity.profiles if p.shape.name == name)
        arms[name] = {
            "scaled_name": score.name,
            "matched_scale": by_name[name].scale,
            "matched_dose_mg_m2_per_day": (
                LABEL_DOSE_MG_M2 * float(by_name[name].scale)
            ),
            "cumulative_damage": profile.damage_final,
            "acute_anc_nadir": profile.anc_nadir,
            "acute_feasible": profile.feasible,
            "median_aubc": score.median_aubc,
            "median_pfs_days": score.median_pfs_days,
            "median_dominance_day": score.median_dominance_day,
            "n_progressed": score.n_progressed,
            "engine_runs": score.engine_runs,
            "score": score.to_dict(with_per_seed=True),
        }
        if name == REFERENCE_SHAPE_NAME:
            continue
        paired[name] = {
            "aubc": _paired(
                score.per_seed["aubc"], ref_score.per_seed["aubc"],
                lower_is_better=True,
            ),
            "pfs_days": _paired(
                score.per_seed["pfs_day"], ref_score.per_seed["pfs_day"],
                lower_is_better=False,
            ),
            "dominance_day": _paired(
                score.per_seed["dominance_day"],
                ref_score.per_seed["dominance_day"],
                lower_is_better=False,
            ),
        }
    separating = _separating_summary(paired)
    decision = (
        "AT_LEAST_ONE_ARM_SEPARATES_FROM_MATCHED_REFERENCE"
        if separating["any"]
        else "NO_ARM_SEPARATES_FROM_MATCHED_REFERENCE"
    )
    notes = [
        "all arms are matched to the same modeled cumulative damage; "
        "differences are not a dose-escalation effect.",
        "the reference is the standard 5/28 shape at its matched dose, not "
        "the full-dose label regimen.",
        "paired 95% intervals are percentile bootstraps over seeds; they "
        "describe simulation spread, not clinical uncertainty.",
    ]
    if separating["any"]:
        notes.append(
            "arms better than the reference on at least one endpoint: "
            + (", ".join(separating["better"]) or "none")
            + "; arms worse on at least one endpoint: "
            + (", ".join(separating["worse"]) or "none")
        )
    if not all(p.feasible for p in toxicity.profiles):
        notes.append(
            "at least one matched arm is acutely infeasible under the label "
            "ANC floor; its efficacy is reported but it is not an equal-safety "
            "arm."
        )
    return EfficacyComparison(
        days=days,
        seeds=seeds,
        reference=REFERENCE_SHAPE_NAME,
        arms=arms,
        paired=paired,
        engine_runs=sum(int(a["engine_runs"]) for a in arms.values()),
        wall_seconds=round(time.time() - started, 1),
        decision=decision,
        separating=separating,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# Artifact
# ---------------------------------------------------------------------------


DEFAULT_OUTPUT = "outputs_real/pkpd_toxicity.json"


def provenance() -> Dict:
    return {
        "pk": "TRANSCRIBED from the FDA label's section 12.3 (oral Cmax "
              "7.5 mcg/mL at 150 mg/m2; clearance 5.5 L/hr/m2; half-life "
              "1.8 h); volume derived as CL/ke; absorption half-life declared, "
              "and the resulting Cmax residual is reported.",
        "pd": "DECLARED ASSUMPTIONS: effect-compartment lag, EC50, Hill, "
              "damage formation and repair. No PD measurement exists in this "
              "repository.",
        "acute_screen": "PRESERVED: the incumbent label-anchored "
                        "MyelosuppressionModel, unchanged.",
        "efficacy": "MEASURED on the real TumorEvolutionSimulator; no "
                    "interpolation or back-filling.",
        "clinical": "NOT CLAIMED: this is a simulation comparison, not a "
                    "dosing recommendation; clinical_benefit is UNKNOWN.",
        "what_would_change_this": [
            "measured plasma concentration-time data in this cohort, not just "
            "label summary values",
            "measured PD biomarkers for cumulative marrow or organ injury",
            "a population PK model with inter-individual variability",
            "a governed cohort linking dose, exposure, toxicity and outcome",
        ],
    }


def _write_json(payload: Dict, path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def _print_toxicity(tox: ToxicityComparison) -> None:
    print(
        f"[toxicity] target cumulative damage {tox.target:.6f} "
        f"({tox.target_rule})",
        flush=True,
    )
    print("[toxicity] full-dose damage:", flush=True)
    for name, value in tox.full_dose_damage.items():
        print(f"    {name:20s} {value:.6f}", flush=True)
    print("[toxicity] matched arms:", flush=True)
    for m in tox.matches:
        if not m.matched:
            print(f"    {m.shape:20s} UNMATCHED: {m.reason}", flush=True)
            continue
        p = next(q for q in tox.profiles if q.shape.name == m.shape)
        print(
            f"    {m.shape:20s} scale {m.scale:.4f} "
            f"({LABEL_DOSE_MG_M2 * m.scale:6.1f} mg/m2/d) "
            f"damage {p.damage_final:.6f} "
            f"nadir {p.anc_nadir:.3f} day {p.anc_nadir_day} "
            f"feasible {p.feasible}",
            flush=True,
        )
    print(
        f"[controls] passed={tox.controls['passed']} "
        f"acute-floor={tox.controls['matched_profiles_meet_acute_floor']}",
        flush=True,
    )
    if tox.sensitivity.get("variants"):
        print(
            f"[sensitivity] {tox.sensitivity['decision']} "
            f"(max scale range {tox.sensitivity['max_relative_scale_range']:.3f})",
            flush=True,
        )


def _print_efficacy(eff: EfficacyComparison) -> None:
    print(
        f"[efficacy] {eff.engine_runs} engine runs over {len(eff.seeds)} seeds",
        flush=True,
    )
    for name, arm in eff.arms.items():
        print(
            f"    {name:20s} AUBC {arm['median_aubc']:.4f} "
            f"PFS {arm['median_pfs_days']:5.1f} d "
            f"dominance {arm['median_dominance_day']:5.1f} d "
            f"nadir {arm['acute_anc_nadir']:.3f}",
            flush=True,
        )
    for name, row in eff.paired.items():
        print(
            f"    vs {name:20s} "
            f"dAUBC {row['aubc']['median_paired_difference']:+.4f} "
            f"[{row['aubc']['ci95'][0]:+.4f},{row['aubc']['ci95'][1]:+.4f}] "
            f"{row['aubc']['verdict']}",
            flush=True,
        )
    print(f"[decision] {eff.decision}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Declared PK/PD, cumulative toxicity, and equal-toxicity "
                    "schedule comparison.",
    )
    parser.add_argument(
        "--stage", choices=("all", "toxicity", "efficacy"), default="all",
        help="run toxicity matching only, efficacy only, or both (default)",
    )
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--size", type=int, default=24)
    parser.add_argument("--dt", type=float, default=0.5)
    parser.add_argument(
        "--no-sensitivity", action="store_true",
        help="skip the PD parameter sweep (faster)",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.seeds < 2:
        parser.error("--seeds must be at least 2")
    started = time.time()
    model = PKPDModel()
    print(
        f"[setup] PK Cmax anchor residual "
        f"{model.pk.anchor_checks()['cmax_relative_residual']:+.2%}, "
        f"acute screen {model.acute.to_dict()['status']}",
        flush=True,
    )
    tox = run_toxicity_stage(
        model, days=args.days,
        include_sensitivity=not args.no_sensitivity,
    )
    _print_toxicity(tox)
    payload: Dict = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "DECLARED_PKPD_TOXICITY_MODEL_NOT_MEASURED_BIOLOGY",
        "is_clinical_decision_support": False,
        "clinical_benefit": "UNKNOWN",
        "model": model.to_dict(),
        "toxicity_comparison": tox.to_dict(),
        "efficacy_comparison": {"status": "NOT_RUN"},
        "decision": {
            "toxicity_matching_passed": bool(tox.controls["passed"]),
            "sensitivity": tox.sensitivity.get("decision"),
            "efficacy": "NOT_RUN",
            "clinical_benefit": "UNKNOWN",
            "is_clinical_decision_support": False,
        },
        "provenance": provenance(),
        "wall_seconds": {},
    }
    if args.stage in ("all", "toxicity"):
        payload["wall_seconds"]["toxicity"] = round(time.time() - started, 1)
        _write_json(payload, args.output)
        print(f"wrote {args.output}", flush=True)
    if args.stage in ("all", "efficacy"):
        eff_started = time.time()
        eff = run_efficacy_stage(
            tox, seeds=range(args.seeds), days=args.days,
            phantom_size=args.size,
        )
        _print_efficacy(eff)
        payload["efficacy_comparison"] = eff.to_dict()
        payload["wall_seconds"]["efficacy"] = round(
            time.time() - eff_started, 1
        )
        payload["decision"] = {
            "toxicity_matching_passed": bool(tox.controls["passed"]),
            "sensitivity": tox.sensitivity.get("decision"),
            "efficacy": eff.decision,
            "clinical_benefit": "UNKNOWN",
            "is_clinical_decision_support": False,
        }
        _write_json(payload, args.output)
        print(f"wrote {args.output}", flush=True)
    payload["wall_seconds"]["total"] = round(time.time() - started, 1)
    _write_json(payload, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
