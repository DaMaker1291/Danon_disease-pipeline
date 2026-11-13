"""Synthetic ground-truth benchmark for resistant-subclone elimination.

WHAT THIS ASKS
--------------
The forecasting work asked whether a VAF trajectory could be predicted. This
benchmark asks a different question: under the existing spatial simulator, does
a pre-declared treatment strategy actually eliminate the resistant population,
or does it only drive total burden below a detection floor and then let the
resistant clone return?

The distinction is the point:

* ``ERADICATED`` means the engine's own state is exactly zero at the horizon,
  after its per-voxel viability floor has been applied. It is a statement about
  this simulator, not a clinical cure.
* ``SUBDETECTABLE_RESIDUAL`` means total burden is below the declared imaging
  detection floor but cells remain. It is **not** ctDNA negativity, molecular
  residual disease, or eradication.
* ``RECURRENCE_AFTER_UNDETECTABLE`` means burden crossed below the floor and
  later rose above it. A strategy that produces this has suppressed disease,
  not eliminated it.
* ``DURABLE_REMISSION`` means burden stayed below the floor for at least
  ``DURABLE_REMISSION_DAYS`` through the horizon. It is still a simulation
  outcome, not a clinical remission.

FOCUS
-----
One declared setting: newly diagnosed glioblastoma (GBM) treated with adjuvant
temozolomide (TMZ), represented by the repository's existing GBM phantom and
two-population sensitive/resistant engine. The resistant fraction at diagnosis
is **not measured** in this repository. The benchmark therefore sweeps it,
including a no-resistance control and a mutation-only scenario. A conclusion
that depends on an unmeasured initial fraction is conditional, and the artifact
says so.

WHAT IS PRESERVED
-----------------
* The incumbent ``TumorEvolutionSimulator`` and its calibrated/assumed
  constants are not changed.
* The incumbent ``MyelosuppressionModel`` remains the acute safety screen.
* The declared PK/PD layer supplies the equal-toxicity matching.
* No reinforcement-learning policy is trained. Every strategy is a fixed,
  pre-declared calendar. There is no reward function and no policy search.

WHAT THIS IS NOT
----------------
It is not a patient prediction, a clinical trial, a dosing recommendation, or
evidence that any schedule improves survival. ``clinical_benefit`` remains
``UNKNOWN`` and ``is_clinical_decision_support`` is false in the artifact.

WHY THE DETECTION FLOOR MATTERS
-------------------------------
``DETECTION_BURDEN_DENSITY`` is the engine's own declaration that below about
1e8 cells a lesion is not detectable. A model that reports "undetectable" at
the horizon has not shown that the resistant clone is gone. This benchmark
therefore reports absolute sensitive and resistant burdens beside every
detection-based label, and it counts residual resistant cells separately.

RUN
---
    python -m danon.eradication_benchmark --days 365 --seeds 6 --size 16

The default grid is five scenarios x six strategies x six paired seeds = 180
engine runs. At size 16 and 365 days that is roughly one minute on the
development machine; the artifact records the actual wall time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from danon.dosing import Schedule, SchedulePolicy
from danon.evosteer import (
    CELLS_PER_VOXEL_AT_UNIT_DENSITY,
    DEFAULT_CLONES,
    DETECTION_BURDEN_DENSITY,
    TumorEvolutionSimulator,
    make_gbm_phantom,
)
from danon.pkpd import (
    DEFAULT_SHAPES,
    PKPDModel,
    REFERENCE_SHAPE_NAME,
    ToxicityProfile,
    choose_target,
)


#: A remission must last this long through the horizon to be called durable.
#: With a 365-day horizon this is a 90-day confirmation window; it is declared
#: before the run, not chosen after seeing a result.
DURABLE_REMISSION_DAYS = 90

#: An elimination claim requires the strategy to eliminate the resistant
#: population in at least this share of paired seeds. A single lucky seed is
#: reported as a minority observation, not as a strategy-level achievement.
ELIMINATION_RATE_THRESHOLD = 0.5

DEFAULT_DAYS = 365
DEFAULT_SIZE = 16
DEFAULT_SEEDS = 6
GEOMETRY_SEED = 1
DETECTION_FLOOR_CELLS = DETECTION_BURDEN_DENSITY * CELLS_PER_VOXEL_AT_UNIT_DENSITY

ARTIFACT_STATUS = "SYNTHETIC_GROUND_TRUTH_BENCHMARK_NOT_BIOLOGICAL_VALIDATION"


@dataclass(frozen=True)
class Scenario:
    """One declared resistance scenario.

    ``initial_resistant_fraction`` is the engine's seeded R fraction at t=0.
    ``mutation_rate`` is the S->R per-division probability. The no-resistance
    control sets both to zero: it is a negative control for the classifier,
    not a treatment arm.
    """

    name: str
    initial_resistant_fraction: float
    mutation_rate: float
    description: str

    @property
    def is_resistance_bearing(self) -> bool:
        return (
            self.initial_resistant_fraction > 0.0
            or self.mutation_rate > 0.0
        )

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "initial_resistant_fraction": self.initial_resistant_fraction,
            "mutation_rate": self.mutation_rate,
            "description": self.description,
            "is_resistance_bearing": self.is_resistance_bearing,
            "initial_resistant_fraction_status": "UNMEASURED; swept",
        }


SCENARIOS: Tuple[Scenario, ...] = (
    Scenario(
        "no_resistance_control",
        0.0,
        0.0,
        "no seeded resistant clone and mutation off: no R can exist; "
        "negative control for the outcome classifier",
    ),
    Scenario(
        "mutation_only",
        0.0,
        DEFAULT_CLONES.mutation_rate,
        "no seeded resistant clone; resistance must arise by mutation",
    ),
    Scenario(
        "seed_0.005",
        0.005,
        DEFAULT_CLONES.mutation_rate,
        "pre-existing resistant fraction 0.5%",
    ),
    Scenario(
        "seed_0.01",
        0.01,
        DEFAULT_CLONES.mutation_rate,
        "pre-existing resistant fraction 1% (engine default)",
    ),
    Scenario(
        "seed_0.05",
        0.05,
        DEFAULT_CLONES.mutation_rate,
        "pre-existing resistant fraction 5%",
    ),
)


@dataclass(frozen=True)
class Strategy:
    """A pre-declared treatment calendar and its declared toxicity profile."""

    name: str
    role: str  # "control", "full_dose", "equal_toxicity"
    schedule: Schedule
    equal_toxicity: bool
    cumulative_damage: float
    anc_nadir: float
    days_below_label_floor: int
    total_mg_m2: float
    on_fraction: float
    shape_name: Optional[str] = None
    matched_scale: Optional[float] = None
    note: str = ""

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "role": self.role,
            "schedule_text": self.schedule.describe(),
            "equal_toxicity": self.equal_toxicity,
            "shape_name": self.shape_name,
            "matched_scale": self.matched_scale,
            "dose_mg_m2_per_day_at_full": 150.0,
            "total_mg_m2": self.total_mg_m2,
            "on_fraction": self.on_fraction,
            "cumulative_damage": self.cumulative_damage,
            "anc_nadir_x10e9_l": self.anc_nadir,
            "days_below_label_floor": self.days_below_label_floor,
            "note": self.note,
        }


def build_strategies(
    days: int,
    model: Optional[PKPDModel] = None,
) -> Tuple[float, Dict[str, float], str, List[Strategy]]:
    """Build the six pre-declared strategies and the equal-toxicity target.

    The equal-toxicity arms are the four declared shapes from ``danon.pkpd``,
    each matched by bisection to the same declared cumulative damage. The
    full-dose MTD arm is the existing continuous maximum-tolerated-dose
    comparator; it is deliberately *not* equal-toxicity, and its much larger
    damage is reported rather than hidden.

    No arm is selected because it is expected to win. The set is fixed before
    any engine run.
    """
    if days < 2:
        raise ValueError("days must be >= 2")
    model = model or PKPDModel()
    target, full, rule = choose_target(model, DEFAULT_SHAPES, days)

    strategies: List[Strategy] = [
        Strategy(
            name="no treatment",
            role="control",
            schedule=Schedule(()),
            equal_toxicity=False,
            cumulative_damage=0.0,
            anc_nadir=float(model.acute.anc_baseline),
            days_below_label_floor=0,
            total_mg_m2=0.0,
            on_fraction=0.0,
            note="negative control: no drug at any time",
        )
    ]

    mtd_schedule = Schedule.continuous(
        "A", 150.0, days, dose_level=1.0
    )
    mtd_profile = model.profile(DEFAULT_SHAPES[3], 1.0, days)
    strategies.append(
        Strategy(
            name="full-dose MTD (continuous A)",
            role="full_dose",
            schedule=mtd_schedule,
            equal_toxicity=False,
            cumulative_damage=mtd_profile.damage_final,
            anc_nadir=mtd_profile.anc_nadir,
            days_below_label_floor=mtd_profile.days_below_label_floor,
            total_mg_m2=mtd_schedule.total_mg_m2(),
            on_fraction=mtd_schedule.on_fraction(days),
            shape_name=DEFAULT_SHAPES[3].name,
            matched_scale=1.0,
            note=(
                "the incumbent full-intensity comparator; not matched to the "
                "equal-toxicity target, so a burden difference here is not a "
                "schedule effect at equal toxicity"
            ),
        )
    )

    for shape in DEFAULT_SHAPES:
        match = model.match(shape, target, days, dt_h=0.5)
        if not match.matched or match.scale is None:
            raise RuntimeError(
                f"could not match {shape.name!r} to the declared target: "
                f"{match.reason}"
            )
        schedule = shape.schedule(match.scale, days)
        profile = model.profile(shape, match.scale, days)
        strategies.append(
            Strategy(
                name=f"{shape.name} @ equal toxicity",
                role="equal_toxicity",
                schedule=schedule,
                equal_toxicity=True,
                cumulative_damage=profile.damage_final,
                anc_nadir=profile.anc_nadir,
                days_below_label_floor=profile.days_below_label_floor,
                total_mg_m2=schedule.total_mg_m2(),
                on_fraction=schedule.on_fraction(days),
                shape_name=shape.name,
                matched_scale=match.scale,
                note=(
                    "matched to the same declared cumulative damage as the "
                    "other equal-toxicity arms; this is not clinical safety"
                ),
            )
        )
    return target, full, rule, strategies


@dataclass
class TrajectoryOutcome:
    """One engine run, classified without equating detectability with cure."""

    strategy: str
    scenario: str
    seed: int
    final_total: float
    final_sensitive: float
    final_resistant: float
    final_resistant_fraction: float
    max_resistant_burden: float
    resistant_ever_present: bool
    min_total: float
    min_day: int
    aubc: float
    pfs_day: Optional[int]
    progressed: bool
    dominance_day: Optional[int]
    first_below_detection_day: Optional[int]
    last_below_detection_day: Optional[int]
    days_below_detection: int
    undetectable_at_horizon: bool
    eradicated: bool
    resistant_eradicated: bool
    sensitive_eradicated: bool
    durable_remission: bool
    transient_regression: bool
    recurrence_after_undetectable: bool
    subdetectable_residual: bool
    residual_resistant: bool
    outcome_class: str
    cumulative_damage: float
    anc_nadir: float
    days_below_label_floor: int
    total_mg_m2: float
    on_fraction: float

    def to_dict(self) -> Dict:
        return {
            "strategy": self.strategy,
            "scenario": self.scenario,
            "seed": self.seed,
            "final_total_burden": self.final_total,
            "final_sensitive_burden": self.final_sensitive,
            "final_resistant_burden": self.final_resistant,
            "final_resistant_fraction": self.final_resistant_fraction,
            "max_resistant_burden": self.max_resistant_burden,
            "resistant_ever_present": self.resistant_ever_present,
            "min_total_burden": self.min_total,
            "min_day": self.min_day,
            "mean_total_burden_aubc": self.aubc,
            "pfs_day": self.pfs_day,
            "progressed": self.progressed,
            "resistant_dominance_day": self.dominance_day,
            "first_below_detection_day": self.first_below_detection_day,
            "last_below_detection_day": self.last_below_detection_day,
            "days_below_detection": self.days_below_detection,
            "undetectable_at_horizon": self.undetectable_at_horizon,
            "eradicated": self.eradicated,
            "resistant_eradicated": self.resistant_eradicated,
            "sensitive_eradicated": self.sensitive_eradicated,
            "durable_remission": self.durable_remission,
            "transient_regression": self.transient_regression,
            "recurrence_after_undetectable": self.recurrence_after_undetectable,
            "subdetectable_residual": self.subdetectable_residual,
            "residual_resistant": self.residual_resistant,
            "outcome_class": self.outcome_class,
            "cumulative_damage": self.cumulative_damage,
            "anc_nadir_x10e9_l": self.anc_nadir,
            "days_below_label_floor": self.days_below_label_floor,
            "total_mg_m2": self.total_mg_m2,
            "on_fraction": self.on_fraction,
        }


def classify_trajectory(
    total: Sequence[float],
    resistant: Sequence[float],
    *,
    detection_floor: float = DETECTION_BURDEN_DENSITY,
    durable_days: int = DURABLE_REMISSION_DAYS,
) -> Dict:
    """Classify one burden trajectory without conflating detectability and cure.

    The labels are deliberately conservative:

    * ``ERADICATED`` is exact zero in the engine, after its viability floor.
    * ``DURABLE_REMISSION`` is below the detection floor continuously for at
      least ``durable_days`` through the horizon, but not necessarily zero.
    * ``SUBDETECTABLE_RESIDUAL`` is below the floor at the horizon with cells
      still present. The absolute resistant burden is returned beside it.
    * ``RECURRENCE_AFTER_UNDETECTABLE`` requires a later rise back above the
      floor; a dip below and a return is not remission.

    This function does not know what ctDNA is. The detection floor is an
    engine burden threshold, not an assay result.
    """
    total_arr = np.asarray(total, dtype=float)
    res_arr = np.asarray(resistant, dtype=float)
    if total_arr.ndim != 1 or res_arr.shape != total_arr.shape:
        raise ValueError("total and resistant must be one-dimensional and equal length")
    if total_arr.size < 2:
        raise ValueError("need at least two days")
    if np.any(total_arr < 0.0) or np.any(res_arr < 0.0):
        raise ValueError("burdens must be non-negative")
    if np.any(res_arr > total_arr + 1e-12):
        raise ValueError("resistant burden cannot exceed total burden")

    days = int(total_arr.size)
    below = total_arr < detection_floor
    any_below = bool(np.any(below))
    first_below = int(np.argmax(below)) if any_below else None
    last_below = (
        int(days - 1 - np.argmax(below[::-1])) if any_below else None
    )
    final_total = float(total_arr[-1])
    final_resistant = float(res_arr[-1])
    final_below = bool(below[-1])
    final_zero = final_total <= 0.0
    final_res_zero = final_resistant <= 0.0
    ever_resistant = bool(np.any(res_arr > 0.0))

    durable = bool(
        first_below is not None
        and final_below
        and np.all(below[first_below:])
        and (days - first_below) >= durable_days
    )
    transient = bool(any_below and not final_below)
    recurrence = bool(
        first_below is not None
        and np.any(total_arr[first_below + 1:] >= detection_floor)
    )
    subdetectable_residual = bool(final_below and not final_zero)
    residual_resistant = bool(final_below and not final_res_zero)

    if final_zero:
        outcome_class = "ERADICATED"
    elif recurrence:
        outcome_class = "RECURRENCE_AFTER_UNDETECTABLE"
    elif durable:
        outcome_class = "DURABLE_REMISSION"
    elif final_below and first_below is not None and (
        days - first_below
    ) < durable_days:
        outcome_class = "SUBDETECTABLE_REMISSION_UNCONFIRMED"
    elif subdetectable_residual:
        outcome_class = "SUBDETECTABLE_RESIDUAL"
    else:
        outcome_class = "PROGRESSION_WITHOUT_UNDETECTABLE"

    return {
        "first_below_detection_day": first_below,
        "last_below_detection_day": last_below,
        "days_below_detection": int(np.sum(below)),
        "undetectable_at_horizon": final_below,
        "eradicated": final_zero,
        # A zero final resistant burden is not "resistant eradication" when no
        # resistant cell ever existed. That control case was the benchmark's
        # false-positive path; keep the two claims separate.
        "resistant_eradicated": bool(final_res_zero and ever_resistant),
        "sensitive_eradicated": float(total_arr[-1] - final_resistant) <= 0.0,
        "durable_remission": durable,
        "transient_regression": transient,
        "recurrence_after_undetectable": recurrence,
        "subdetectable_residual": subdetectable_residual,
        "residual_resistant": residual_resistant,
        "max_resistant_burden": float(res_arr.max()),
        "resistant_ever_present": ever_resistant,
        "outcome_class": outcome_class,
    }


def _aubc(burden: np.ndarray) -> float:
    """Mean burden over the horizon, by the trapezoid rule on daily samples."""
    if burden.size < 2:
        return float(burden[0]) if burden.size else 0.0
    return float(np.sum(0.5 * (burden[:-1] + burden[1:])) / (burden.size - 1))


def run_one(
    sim: TumorEvolutionSimulator,
    strategy: Strategy,
    scenario: Scenario,
    seed: int,
    days: int,
    initial_state: Tuple[np.ndarray, np.ndarray],
) -> TrajectoryOutcome:
    """Run one strategy on the exact initial state used by every other arm.

    Passing ``initial_state`` is what makes the comparison paired: every arm
    for a given (scenario, seed) starts from the same S/R field, not from a
    re-seeded approximation. The engine's own rng is still seeded with the same
    ``seed`` across arms, so the noise draws are paired too.
    """
    traj = sim.run(
        SchedulePolicy(strategy.schedule, strategy.name),
        days=days,
        initial_resistant_fraction=scenario.initial_resistant_fraction,
        seed=int(seed),
        initial_state=initial_state,
        keep_fields=False,
    )
    total = np.asarray(traj.burden_S, dtype=float) + np.asarray(
        traj.burden_R, dtype=float
    )
    resistant = np.asarray(traj.burden_R, dtype=float)
    labels = classify_trajectory(total, resistant)
    final_total = float(total[-1])
    final_res = float(resistant[-1])
    return TrajectoryOutcome(
        strategy=strategy.name,
        scenario=scenario.name,
        seed=int(seed),
        final_total=final_total,
        final_sensitive=float(final_total - final_res),
        final_resistant=final_res,
        final_resistant_fraction=(
            final_res / final_total if final_total > 0.0 else 0.0
        ),
        min_total=float(total.min()),
        min_day=int(np.argmin(total)),
        aubc=_aubc(total),
        pfs_day=traj.pfs_day,
        progressed=bool(traj.progressed),
        dominance_day=traj.resistant_dominance_day,
        cumulative_damage=strategy.cumulative_damage,
        anc_nadir=strategy.anc_nadir,
        days_below_label_floor=strategy.days_below_label_floor,
        total_mg_m2=strategy.total_mg_m2,
        on_fraction=strategy.on_fraction,
        **labels,
    )


@dataclass
class ScenarioStrategySummary:
    strategy: str
    scenario: str
    n_seeds: int
    outcome_counts: Dict[str, int]
    rates: Dict[str, float]
    medians: Dict[str, Optional[float]]
    per_seed: List[Dict]

    def to_dict(self) -> Dict:
        return {
            "strategy": self.strategy,
            "scenario": self.scenario,
            "n_seeds": self.n_seeds,
            "outcome_counts": self.outcome_counts,
            "rates": self.rates,
            "medians": self.medians,
            "per_seed": self.per_seed,
        }


def summarize(
    outcomes: Sequence[TrajectoryOutcome],
) -> ScenarioStrategySummary:
    if not outcomes:
        raise ValueError("cannot summarize an empty outcome list")
    names = {o.strategy for o in outcomes}
    scenarios = {o.scenario for o in outcomes}
    if len(names) != 1 or len(scenarios) != 1:
        raise ValueError("summarize expects exactly one strategy and one scenario")
    n = len(outcomes)
    classes = sorted({o.outcome_class for o in outcomes})
    counts = {c: sum(1 for o in outcomes if o.outcome_class == c) for c in classes}
    bool_rate = lambda attr: float(sum(bool(getattr(o, attr)) for o in outcomes)) / n
    med = lambda attr: float(np.median([getattr(o, attr) for o in outcomes]))
    optional_med = lambda attr: (
        None
        if all(getattr(o, attr) is None for o in outcomes)
        else float(np.median([
            getattr(o, attr) for o in outcomes if getattr(o, attr) is not None
        ]))
    )
    return ScenarioStrategySummary(
        strategy=outcomes[0].strategy,
        scenario=outcomes[0].scenario,
        n_seeds=n,
        outcome_counts=counts,
        rates={
            "eradication": bool_rate("eradicated"),
            "resistant_eradication": bool_rate("resistant_eradicated"),
            "resistant_eradication_given_ever_present": (
                sum(
                    o.resistant_eradicated for o in outcomes
                    if o.resistant_ever_present
                ) / sum(o.resistant_ever_present for o in outcomes)
                if any(o.resistant_ever_present for o in outcomes) else None
            ),
            "sensitive_eradication": bool_rate("sensitive_eradicated"),
            "durable_remission": bool_rate("durable_remission"),
            "transient_regression": bool_rate("transient_regression"),
            "recurrence_after_undetectable": bool_rate(
                "recurrence_after_undetectable"
            ),
            "subdetectable_residual": bool_rate("subdetectable_residual"),
            "residual_resistant": bool_rate("residual_resistant"),
            "resistant_ever_present": bool_rate("resistant_ever_present"),
            "undetectable_at_horizon": bool_rate("undetectable_at_horizon"),
            "progression": bool_rate("progressed"),
        },
        medians={
            "final_total_burden": med("final_total"),
            "final_resistant_burden": med("final_resistant"),
            "final_resistant_fraction": med("final_resistant_fraction"),
            "max_resistant_burden": med("max_resistant_burden"),
            "min_total_burden": med("min_total"),
            "mean_total_burden_aubc": med("aubc"),
            "pfs_day": optional_med("pfs_day"),
            "resistant_dominance_day": optional_med("dominance_day"),
            "cumulative_damage": med("cumulative_damage"),
            "anc_nadir_x10e9_l": med("anc_nadir"),
        },
        per_seed=[o.to_dict() for o in outcomes],
    )


def _decision(
    summaries: Sequence[ScenarioStrategySummary],
    scenarios: Sequence[Scenario],
) -> Tuple[str, Dict]:
    """Pre-declared decision rule; no arm is promoted by a single seed.

    Two exclusions are part of the question, not post-hoc pruning:

    * ``no treatment`` is a negative control, never a treatment strategy;
    * a resistance-bearing scenario in which no resistant cell ever appears
      has nothing to eradicate. Counting its zero-resistant end state as
      ``resistant eradication`` is the exact false positive this rule exists
      to prevent.
    """
    resistance = {s.name for s in scenarios if s.is_resistance_bearing}
    control = {s.name for s in scenarios if not s.is_resistance_bearing}
    resistance_rows = [s for s in summaries if s.scenario in resistance]
    control_rows = [s for s in summaries if s.scenario in control]

    # A zero-resistant scenario has nothing to eradicate; no treatment is a
    # negative control. Neither may supply a "resistant eradication" finding.
    tested_rows = [
        s for s in resistance_rows
        if s.rates.get("resistant_ever_present", 0.0) > 0.0
        and s.strategy != "no treatment"
    ]
    excluded_zero = sorted({
        f"{s.scenario} / {s.strategy}" for s in resistance_rows
        if s.strategy != "no treatment"
        and s.rates.get("resistant_ever_present", 0.0) <= 0.0
    })

    robust_res_elim = [
        s for s in tested_rows
        if s.rates["resistant_eradication"] >= ELIMINATION_RATE_THRESHOLD
    ]
    any_res_elim = [
        s for s in tested_rows if s.rates["resistant_eradication"] > 0.0
    ]
    robust_durable = [
        s for s in tested_rows
        if s.rates["durable_remission"] >= ELIMINATION_RATE_THRESHOLD
    ]
    joint = [
        s for s in tested_rows
        if s.rates["resistant_eradication"] >= ELIMINATION_RATE_THRESHOLD
        and s.rates["durable_remission"] >= ELIMINATION_RATE_THRESHOLD
    ]
    any_transient = [
        s for s in tested_rows if s.rates["transient_regression"] > 0.0
    ]
    any_recurrence = [
        s for s in tested_rows
        if s.rates["recurrence_after_undetectable"] > 0.0
    ]
    any_residual_res = [
        s for s in tested_rows if s.rates["residual_resistant"] > 0.0
    ]
    control_eradication = [
        s for s in control_rows if s.rates["eradication"] > 0.0
    ]

    if joint:
        decision = (
            "AT_LEAST_ONE_STRATEGY_ACHIEVES_DURABLE_RESISTANT_ERADICATION_"
            "IN_SIMULATION"
        )
    elif robust_res_elim:
        decision = (
            "RESISTANT_ERADICATION_WITHOUT_ROBUST_DURABLE_REMISSION"
        )
    elif robust_durable:
        decision = (
            "DURABLE_REMISSION_WITHOUT_ROBUST_RESISTANT_ERADICATION"
        )
    elif any_res_elim:
        decision = (
            "RESISTANT_ERADICATION_OBSERVED_IN_A_MINORITY_OF_SEEDS"
        )
    elif control_eradication:
        decision = "ERADICATION_ONLY_IN_THE_NO_RESISTANCE_CONTROL"
    elif any_transient:
        decision = "TRANSIENT_REGRESSION_WITHOUT_RESISTANT_ERADICATION"
    else:
        decision = "NO_STRATEGY_ELIMINATES_RESISTANT_SUBCLONES"

    names = lambda rows: sorted({r.strategy for r in rows})
    findings = {
        "resistant_eradication_observed": bool(any_res_elim),
        "resistant_eradication_robust": bool(robust_res_elim),
        "durable_remission_observed": bool(
            any(r.rates["durable_remission"] > 0.0 for r in tested_rows)
        ),
        "durable_remission_robust": bool(robust_durable),
        "joint_robust_eradication_and_remission": bool(joint),
        "transient_regression_observed": bool(any_transient),
        "recurrence_after_undetectable_observed": bool(any_recurrence),
        "subdetectable_resistant_residual_observed": bool(any_residual_res),
        "no_resistance_control_eradicated": bool(control_eradication),
        "resistance_bearing_scenarios_with_resistant_cells": sorted({
            s.scenario for s in tested_rows
        }),
        "zero_resistance_strategy_arms_excluded": excluded_zero,
        "no_treatment_excluded_from_strategy_findings": True,
        "resistant_elimination_strategies": names(robust_res_elim),
        "resistant_elimination_minority_strategies": names(any_res_elim),
        "durable_remission_strategies": names(robust_durable),
        "transient_regression_strategies": names(any_transient),
        "recurrence_strategies": names(any_recurrence),
        "residual_resistant_strategies": names(any_residual_res),
    }
    return decision, findings


@dataclass
class EradicationBenchmark:
    status: str
    days: int
    size: int
    seeds: Tuple[int, ...]
    geometry_seed: int
    target: float
    target_rule: str
    full_dose_damage: Dict[str, float]
    strategies: List[Strategy]
    scenarios: List[Scenario]
    summaries: List[ScenarioStrategySummary]
    decision: str
    findings: Dict
    notes: Tuple[str, ...]
    provenance: Dict
    wall_seconds: float
    is_clinical_decision_support: bool = False
    clinical_benefit: str = "UNKNOWN"

    def to_dict(self) -> Dict:
        return {
            "status": self.status,
            "indication": (
                "glioblastoma (GBM), adjuvant temozolomide, abstract "
                "sensitive/resistant two-population model"
            ),
            "question": (
                "Does any pre-declared schedule eliminate the resistant "
                "subclone, or only drive burden below a detection floor?"
            ),
            "is_clinical_decision_support": self.is_clinical_decision_support,
            "clinical_benefit": self.clinical_benefit,
            "evidence_kind": "synthetic",
            "data_linkage_verified": False,
            "no_reinforcement_learning": True,
            "days": self.days,
            "size": self.size,
            "seeds": list(self.seeds),
            "n_seeds": len(self.seeds),
            "geometry_seed": self.geometry_seed,
            "durable_remission_days": DURABLE_REMISSION_DAYS,
            "elimination_rate_threshold": ELIMINATION_RATE_THRESHOLD,
            "detection_floor": {
                "density_units": DETECTION_BURDEN_DENSITY,
                "cells": DETECTION_FLOOR_CELLS,
                "note": (
                    "engine density threshold for a detectable lesion; it is "
                    "not a ctDNA assay detection limit and not a clinical "
                    "imaging threshold"
                ),
            },
            "toxicity_target": {
                "cumulative_damage": self.target,
                "rule": self.target_rule,
                "full_dose_damage": self.full_dose_damage,
                "is_clinical_threshold": False,
            },
            "strategies": [s.to_dict() for s in self.strategies],
            "scenarios": [s.to_dict() for s in self.scenarios],
            "summaries": [s.to_dict() for s in self.summaries],
            "decision": self.decision,
            "findings": self.findings,
            "notes": list(self.notes),
            "provenance": self.provenance,
            "wall_seconds": self.wall_seconds,
        }


def run_benchmark(
    *,
    days: int = DEFAULT_DAYS,
    seeds: Sequence[int] = tuple(range(DEFAULT_SEEDS)),
    size: int = DEFAULT_SIZE,
    geometry_seed: int = GEOMETRY_SEED,
    scenarios: Sequence[Scenario] = SCENARIOS,
    model: Optional[PKPDModel] = None,
) -> EradicationBenchmark:
    """Run the full declared grid. This function does not tune any parameter."""
    if days < DURABLE_REMISSION_DAYS + 1:
        raise ValueError(
            f"days must be >= {DURABLE_REMISSION_DAYS + 1} to allow a "
            "durable-remission window"
        )
    if size < 8:
        raise ValueError("size must be >= 8")
    seeds = tuple(int(s) for s in seeds)
    if not seeds:
        raise ValueError("need at least one seed")
    scenarios = tuple(scenarios)
    if not scenarios:
        raise ValueError("need at least one scenario")

    started = time.time()
    model = model or PKPDModel()
    target, full, rule, strategies = build_strategies(days, model)
    geometry = make_gbm_phantom(size=size, seed=geometry_seed)

    grouped: Dict[Tuple[str, str], List[TrajectoryOutcome]] = {}
    for scenario in scenarios:
        clones = replace(DEFAULT_CLONES, mutation_rate=scenario.mutation_rate)
        sim = TumorEvolutionSimulator(geometry, clones=clones)
        for seed in seeds:
            initial_state = sim.seed(
                scenario.initial_resistant_fraction,
                seed=seed,
                fill_fraction=0.65,
            )
            for strategy in strategies:
                outcome = run_one(
                    sim, strategy, scenario, seed, days, initial_state
                )
                grouped.setdefault(
                    (scenario.name, strategy.name), []
                ).append(outcome)
    final_summaries = [
        summarize(rows)
        for _, rows in sorted(
            grouped.items(), key=lambda item: (item[0][0], item[0][1])
        )
    ]

    decision, findings = _decision(final_summaries, scenarios)
    notes = (
        "synthetic ground truth: the engine's own S/R state is the truth, not "
        "a patient observation.",
        "ERADICATED means exact zero after the engine's viability floor; it is "
        "not a clinical cure.",
        "SUBDETECTABLE_RESIDUAL is below an engine burden floor with cells "
        "still present; it is not ctDNA negativity or molecular remission.",
        "the initial resistant fraction is unmeasured in this repository, so "
        "the scenario sweep is a sensitivity analysis, not a prevalence claim.",
        "all strategies are pre-declared calendars; no reinforcement-learning "
        "policy was trained and no reward was optimized.",
        "the equal-toxicity arms share a declared cumulative-damage target; "
        "that is not clinical safety and does not establish a therapeutic "
        "window.",
        "the GBM phantom is one geometry; a different geometry is a different "
        "experiment, not a subgroup analysis.",
        "no treatment is a negative control and is excluded from strategy "
        "findings; a resistance-bearing scenario in which no resistant cell "
        "ever appears is excluded from eradication findings.",
    )
    provenance = {
        "engine": "danon.evosteer.TumorEvolutionSimulator",
        "engine_constants_status": "ASSUMED/CALIBRATED; see module docstring",
        "pkpd": "danon.pkpd declared PK/PD layer",
        "acute_screen": "danon.dosing.MyelosuppressionModel (preserved)",
        "geometry": "danon.evosteer.make_gbm_phantom",
        "scenario_source": "declared; initial resistant fraction is unmeasured",
        "policy_source": "pre-declared schedules; no RL",
        "artifact": "outputs_real/eradication_benchmark.json",
    }
    return EradicationBenchmark(
        status=ARTIFACT_STATUS,
        days=days,
        size=size,
        seeds=seeds,
        geometry_seed=geometry_seed,
        target=target,
        target_rule=rule,
        full_dose_damage=full,
        strategies=strategies,
        scenarios=list(scenarios),
        summaries=final_summaries,
        decision=decision,
        findings=findings,
        notes=notes,
        provenance=provenance,
        wall_seconds=round(time.time() - started, 1),
    )


def _row_to_outcome(row: Dict) -> TrajectoryOutcome:
    """Rebuild the dataclass from its JSON row for regrouping.

    The row is produced by ``TrajectoryOutcome.to_dict``; the fields are
    explicit so a schema change fails loudly rather than silently dropping a
    column.
    """
    return TrajectoryOutcome(
        strategy=row["strategy"],
        scenario=row["scenario"],
        seed=int(row["seed"]),
        final_total=float(row["final_total_burden"]),
        final_sensitive=float(row["final_sensitive_burden"]),
        final_resistant=float(row["final_resistant_burden"]),
        final_resistant_fraction=float(row["final_resistant_fraction"]),
        max_resistant_burden=float(row["max_resistant_burden"]),
        resistant_ever_present=bool(row["resistant_ever_present"]),
        min_total=float(row["min_total_burden"]),
        min_day=int(row["min_day"]),
        aubc=float(row["mean_total_burden_aubc"]),
        pfs_day=None if row["pfs_day"] is None else int(row["pfs_day"]),
        progressed=bool(row["progressed"]),
        dominance_day=(
            None
            if row["resistant_dominance_day"] is None
            else int(row["resistant_dominance_day"])
        ),
        first_below_detection_day=(
            None
            if row["first_below_detection_day"] is None
            else int(row["first_below_detection_day"])
        ),
        last_below_detection_day=(
            None
            if row["last_below_detection_day"] is None
            else int(row["last_below_detection_day"])
        ),
        days_below_detection=int(row["days_below_detection"]),
        undetectable_at_horizon=bool(row["undetectable_at_horizon"]),
        eradicated=bool(row["eradicated"]),
        resistant_eradicated=bool(row["resistant_eradicated"]),
        sensitive_eradicated=bool(row["sensitive_eradicated"]),
        durable_remission=bool(row["durable_remission"]),
        transient_regression=bool(row["transient_regression"]),
        recurrence_after_undetectable=bool(
            row["recurrence_after_undetectable"]
        ),
        subdetectable_residual=bool(row["subdetectable_residual"]),
        residual_resistant=bool(row["residual_resistant"]),
        outcome_class=row["outcome_class"],
        cumulative_damage=float(row["cumulative_damage"]),
        anc_nadir=float(row["anc_nadir_x10e9_l"]),
        days_below_label_floor=int(row["days_below_label_floor"]),
        total_mg_m2=float(row["total_mg_m2"]),
        on_fraction=float(row["on_fraction"]),
    )


def _write_json(payload: Dict, path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _print_summary(bench: EradicationBenchmark) -> None:
    print(f"[status] {bench.status}")
    print(
        f"[grid] {bench.days} d, size {bench.size}, "
        f"{len(bench.seeds)} paired seeds, {len(bench.scenarios)} scenarios, "
        f"{len(bench.strategies)} strategies"
    )
    print(
        f"[toxicity] equal-damage target {bench.target:.6g} "
        f"({bench.target_rule})"
    )
    for strategy in bench.strategies:
        print(
            f"    {strategy.name:38s} damage {strategy.cumulative_damage:.5f} "
            f"nadir {strategy.anc_nadir:.2f} equal_toxicity="
            f"{strategy.equal_toxicity}"
        )
    print("[decision]", bench.decision)
    for scenario in bench.scenarios:
        print(f"  scenario {scenario.name}")
        for summary in bench.summaries:
            if summary.scenario != scenario.name:
                continue
            rates = summary.rates
            print(
                f"    {summary.strategy:38s} "
                f"ER {rates['eradication']:.2f} "
                f"R-ER {rates['resistant_eradication']:.2f} "
                f"durable {rates['durable_remission']:.2f} "
                f"recur {rates['recurrence_after_undetectable']:.2f} "
                f"resid-R {rates['residual_resistant']:.2f}"
            )
    print(f"[wall] {bench.wall_seconds:.1f} s")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Synthetic ground-truth benchmark for resistant-subclone "
            "elimination and recurrence. Not clinical evidence."
        )
    )
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument(
        "--seeds", type=int, default=DEFAULT_SEEDS,
        help="number of paired seeds, starting at 0",
    )
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument(
        "--output", default="outputs_real/eradication_benchmark.json"
    )
    args = parser.parse_args(argv)
    bench = run_benchmark(
        days=args.days,
        seeds=tuple(range(args.seeds)),
        size=args.size,
    )
    _write_json(bench.to_dict(), args.output)
    _print_summary(bench)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
