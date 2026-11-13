"""
EvoCast's simulation core: stochastic clonal dynamics, adaptive dosing, calibration.

WHY THIS EXISTS
---------------
The audit established that no reachable cohort links a pre-treatment profile, the
treatment given, a serial draw, an outcome and baseline covariates. This module is
what can be built without one: a simulator whose generating process is written down,
so that the modelling pipeline -- stochastic dynamics, control, calibration,
abstention -- can be exercised and *measured* before any patient data exist.

WHAT IT ACTUALLY SIMULATES, AND WHAT IT EXPANDS
-----------------------------------------------
The stochastic engine is a Gillespie (SSA) simulation over a handful of coupled
populations: sensitive (S) and resistant (R1, R2), competing through a shared
carrying capacity, with mutation from S into R1 and a dose-dependent kill. That is
the tractable object: an exact SSA over 1,000 coupled species is not computable at
this scale, and the within-population structure is not identifiable from VAF anyway.

The 1,000-sub-clone VAF matrix is therefore an EXPANSION of the population
trajectory, not a simulation of 1,000 species: each population is split into
sub-clones with fixed Dirichlet weights that inherit the population's dynamics. The
artifact labels it that way. A claim of "1,000 independently simulated sub-clones"
would be false.

WHAT THIS IS NOT
----------------
Not clinical evidence. Every record carries ``evidence_kind: "synthetic"``,
``data_linkage_verified: false`` and ``clinical_benefit: "UNKNOWN"``. The "adaptive"
arm is a dynamic program over a MEAN-FIELD model, so it is optimal for that model and
not for a patient. Nothing here estimates a treatment effect in humans.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Params",
    "gillespie",
    "replicator",
    "make_params",
    "estimate_selection",
    "infer_tree",
    "dp_policy",
    "run_patient",
    "run_trial",
    "calibration",
    "optimise",
    "SUBCLONES",
    "SYNTHETIC",
    "PROGRESSION_F",
    "select_resistance_weight",
    "schedule_trial",
    "resistant_velocity",
    "SCHEDULES",
]

SUBCLONES = 1000
SYNTHETIC = "synthetic"

#: Progression is a burden crossing this fraction of the carrying capacity. It is an
#: ABSOLUTE threshold, shared by the controller and the evaluator, because a
#: per-patient 1.2x-baseline rule cannot be baked into a policy applied to patients
#: with different baselines -- doing that made the first policy never dose at all.
PROGRESSION_F = 0.6

#: Species order is fixed: S, R1, R2. Mutation moves S -> R1 only.
S, R1, R2 = 0, 1, 2


@dataclass(frozen=True)
class Params:
    """All rate constants, in units of 1/day, with populations in cell units."""

    K: float = 400.0
    birth: Tuple[float, float, float] = (0.070, 0.060, 0.062)
    death: Tuple[float, float, float] = (0.020, 0.020, 0.022)
    #: kill_S was 0.100 in the first calibration. At that rate the sensitive
    #: population was extinct by day ~60 under BOTH arms, every patient responded,
    #: and the trial produced a single outcome class -- so no Brier score existed.
    #: 0.050 leaves the sensitive population present long enough for competition to
    #: matter, which is the whole mechanism adaptive dosing is supposed to exploit.
    dose_kill: Tuple[float, float, float] = (0.050, 0.002, 0.000)
    mutation: float = 0.05  # per S birth
    initial: Tuple[float, float, float] = (60.0, 4.0, 0.0)
    horizon_days: int = 180
    draw_every: int = 30

    def arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.asarray(self.birth, float),
            np.asarray(self.death, float),
            np.asarray(self.dose_kill, float),
            np.asarray(self.initial, float),
        )


def make_params(**overrides: object) -> Params:
    return Params(**{**Params().__dict__, **overrides})  # type: ignore[arg-type]


def _rates(state: np.ndarray, dose: float, p: Params) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    birth, death, kill, _ = p.arrays()
    total = float(state.sum())
    capacity = max(0.0, 1.0 - total / p.K)
    return birth * state * capacity, death * state, kill * state * dose


def gillespie(
    p: Params,
    dose_of_day: Callable[[float], float],
    seed: int,
    max_events: int = 400_000,
) -> Dict[str, object]:
    """Exact stochastic simulation of the three coupled populations.

    Propensities are birth (with a shared carrying capacity), death, dose-dependent
    kill, and S->R1 mutation. A total propensity of zero ends the trajectory, so a
    population that cannot grow produces no events rather than spinning.
    """
    rng = np.random.default_rng(seed)
    state = p.arrays()[3].copy()
    t = 0.0
    events = 0
    times = [0.0]
    sizes = [state.copy()]
    next_draw = float(p.draw_every)
    while t < p.horizon_days and events < max_events:
        births, deaths, kills = _rates(state, dose_of_day(t), p)
        mutation_flux = p.mutation * float(births[S])
        props = np.concatenate([births, deaths, kills, [mutation_flux]])
        total = float(props.sum())
        if not np.isfinite(total) or total <= 0.0:
            break
        t += -math.log(max(rng.random(), 1e-12)) / total
        if t >= p.horizon_days:
            break
        index = int(np.searchsorted(np.cumsum(props), rng.random() * total))
        n = state.size
        if index < n:
            state[index] += 1.0
        elif index < 2 * n:
            state[index - n] = max(0.0, state[index - n] - 1.0)
        elif index < 3 * n:
            state[index - 2 * n] = max(0.0, state[index - 2 * n] - 1.0)
        else:
            state[R1] += 1.0
            state[S] = max(0.0, state[S] - 1.0)
        events += 1
        while next_draw <= t and next_draw <= p.horizon_days:
            times.append(next_draw)
            sizes.append(state.copy())
            next_draw += p.draw_every
    times.append(float(p.horizon_days))
    sizes.append(state.copy())
    return {"times": times, "sizes": sizes, "events": events}


def _mean_field_step(state: np.ndarray, dose: float, p: Params, dt: float) -> np.ndarray:
    """One explicit Euler step of the same Law of Mass Action the SSA samples."""
    births, deaths, kills = _rates(state, dose, p)
    mutant = p.mutation * float(births[S])
    out = state + dt * (births - deaths - kills)
    out[S] = out[S] - dt * mutant
    out[R1] = out[R1] + dt * mutant
    return np.maximum(out, 0.0)


def replicator(p: Params, dose_of_day: Callable[[float], float], dt: float = 0.05) -> Dict[str, object]:
    """Deterministic mean-field twin of :func:`gillespie`, for comparison only."""
    state = p.arrays()[3].copy()
    times = [0.0]
    sizes = [state.copy()]
    t = 0.0
    while t < p.horizon_days:
        state = _mean_field_step(state, dose_of_day(t), p, min(dt, p.horizon_days - t))
        t += dt
        times.append(t)
        sizes.append(state.copy())
    return {"times": times, "sizes": sizes}


# --------------------------------------------------------------------------- #
# Reading the parameters back out of a VAF series
# --------------------------------------------------------------------------- #


def estimate_selection(
    times: Sequence[float],
    fractions: Sequence[float],
    *,
    min_points: int = 3,
) -> Dict[str, object]:
    """Fit an exponential growth rate to a clone's frequency, with a bootstrap CI.

    A frequency p(t) growing logistically in a closed population grows
    approximately exponentially while small, so a slope on log(p/(1-p)) is an
    interpretable selection coefficient, not a black box. Fewer than three points
    returns ``estimated: False`` rather than a number, because two points always fit
    a line.
    """
    t = np.asarray(times, float)
    p = np.clip(np.asarray(fractions, float), 1e-6, 1 - 1e-6)
    keep = np.isfinite(t) & np.isfinite(p)
    t, p = t[keep], p[keep]
    if len(t) < min_points:
        return {
            "estimated": False,
            "reason": f"{len(t)} usable points; {min_points} required",
        }
    x = t - t.mean()
    y = np.log(p / (1 - p))
    slope, intercept = np.polyfit(x, y, 1)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(200):
        idx = rng.integers(0, len(x), len(x))
        if len(set(idx)) < 3:
            continue
        draws.append(float(np.polyfit(x[idx], y[idx], 1)[0]))
    if len(draws) < 20:
        return {"estimated": False, "reason": "too few informative resamples"}
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "estimated": True,
        "slope_per_day": float(slope),
        "interval_95": [float(lo), float(hi)],
        "intercept": float(intercept),
        "n_points": int(len(t)),
    }


def infer_tree(
    fractions: Sequence[Sequence[float]],
) -> List[Dict[str, object]]:
    """"Parent" every clone by the clone that dominates it at every timepoint.

    This is a NESTING heuristic, not a validated phylogeny: a clone whose frequency
    never exceeds another's is placed under it. It cannot detect a parent that
    disappeared, and it does not use mutation identity. It exists so downstream code
    has a tree shape to consume, and it is labelled inferred.
    """
    f = np.asarray(fractions, float)
    n = f.shape[0]
    edges: List[Dict[str, object]] = []
    for child in range(n):
        candidates = [
            parent
            for parent in range(n)
            if parent != child and np.all(f[parent] >= f[child] - 1e-12)
            and np.any(f[parent] > f[child] + 1e-12)
        ]
        parent = min(candidates, key=lambda c: float(f[c].sum())) if candidates else None
        edges.append({"clone": child, "parent": parent, "inferred": True})
    return edges


# --------------------------------------------------------------------------- #
# Adaptive dosing: a finite-horizon dynamic program over the mean-field model
# --------------------------------------------------------------------------- #

BUDGET = 10  # epochs at full dose
#: Grid resolution. At 15x8 the DP's own rolled-out reward was 4.8 while a naive
#: alternating schedule scored 8.6 on the same transition: the policy was losing to a
#: hand-written plan because the grid was too coarse near the progression cliff. At
#: 24x10 the same comparison is 8.7 vs 8.6, so the discretisation no longer dominates.
N_BURDEN, N_RESIST = 24, 10


def _grid() -> Tuple[np.ndarray, np.ndarray, float]:
    return (
        (np.arange(N_BURDEN) + 0.5) / N_BURDEN * 1.5,  # burden as a fraction of K
        (np.arange(N_RESIST) + 0.5) / N_RESIST,
        1.5,
    )


def _bin(value: float, n: int, top: float) -> int:
    return int(np.clip(int(value / top * n), 0, n - 1))


def _value_lookup(table: np.ndarray, f: float, r: float, budget: int, top: float) -> float:
    """Bilinear read of the value table at an un-gridded state.

    Snapping the next state to a bin centre instead was the defect that made this
    controller unusable: the burden could drop to the centre of a lower bin for free,
    so the table reported 16.8 of value at a state whose own policy rolled out at 8.7,
    and the extracted policy changed from 4 doses to 1 dose when the grid changed.
    Interpolating keeps the table consistent with the transition it is built from.
    """
    nb, nr = table.shape[0], table.shape[1]
    x = float(np.clip(f / top * nb - 0.5, 0.0, nb - 1.0))
    y = float(np.clip(r * nr - 0.5, 0.0, nr - 1.0))
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    x1, y1 = min(x0 + 1, nb - 1), min(y0 + 1, nr - 1)
    wx, wy = x - x0, y - y0
    return float(
        table[x0, y0, budget] * (1 - wx) * (1 - wy)
        + table[x1, y0, budget] * wx * (1 - wy)
        + table[x0, y1, budget] * (1 - wx) * wy
        + table[x1, y1, budget] * wx * wy
    )


def dp_policy(
    p: Params,
    epochs: int = 18,
    epoch_days: float = 10.0,
    resistance_weight: float = 1.0,
    dose_cost: float = 0.0,
    max_doses: int = BUDGET,
) -> Dict[str, object]:
    """Backward induction over (burden, resistant fraction, dose budget).

    The reward is one per epoch survived below the progression threshold, minus a
    penalty for resistant burden and an optional per-dose cost, so the objective is
    time-to-progression with competitive release priced in -- not fastest shrinkage.

    ``resistance_weight`` is the single hyperparameter that decides how much of the
    TTP gain the policy will trade away to hold resistance down. It is NOT guessed:
    :func:`select_resistance_weight` searches it on a separate synthetic cohort. At
    1.0 the policy starved the tumour of drug (4 of 18 epochs) and lost on TTP, so
    the value matters and is reported rather than hidden.

    The transition is the mean-field model, so the policy is optimal for THAT model;
    its value on the stochastic engine is a separate, measured question.
    """
    burden_grid, resist_grid, top = _grid()
    value = np.zeros((N_BURDEN, N_RESIST, int(max_doses) + 1))
    action = np.zeros_like(value, dtype=int)
    def step(f: float, r: float, dose: float) -> Tuple[float, float]:
        state = np.array([f * (1 - r) * p.K, f * r * p.K, 0.0])
        for _ in range(int(epoch_days)):
            state = _mean_field_step(state, dose, p, 1.0)
        total = float(state.sum())
        if total <= 0:
            return 0.0, r
        return total / p.K, float(state[R1] / total)

    for epoch in range(epochs):
        # Backward induction into FRESH arrays. Writing into ``value`` while also
        # reading it for the dose=0 branch made the recursion self-referential, so the
        # policy could collect several epoch rewards for one action: it scored 9.5 at
        # a state where its own rolled-out policy achieved 4.7, and lost the trial to
        # a naive alternating schedule. Keeping the previous epoch's table read-only
        # removes that.
        new_value = value.copy()
        new_action = action.copy()
        for b in range(N_BURDEN):
            for rr in range(N_RESIST):
                for budget in range(int(max_doses) + 1):
                    best, best_a = -1e9, 0
                    for dose in (0.0, 1.0):
                        if dose > 0 and budget == 0:
                            continue
                        f2, r2 = step(float(burden_grid[b]), float(resist_grid[rr]), dose)
                        # Survive while below the progression threshold, pay for a
                        # resistant population, and lose heavily on progression. The
                        # threshold is the SAME constant the evaluator uses.
                        reward = (
                            (1.0 if f2 < PROGRESSION_F else -3.0)
                            - resistance_weight * r2
                            - dose_cost * dose
                        )
                        nxt = _value_lookup(
                            value, f2, r2, budget - (1 if dose > 0 else 0), top
                        )
                        total = reward + nxt
                        if total > best:
                            best, best_a = total, int(dose)
                    new_value[b, rr, budget] = best
                    new_action[b, rr, budget] = best_a
        value, action = new_value, new_action
    return {
        "value": value,
        "action": action,
        "burden_grid": burden_grid,
        "resist_grid": resist_grid,
        "top": top,
        "epochs": epochs,
        "epoch_days": epoch_days,
        "max_doses": int(max_doses),
        "resistance_weight": float(resistance_weight),
        "dose_cost": float(dose_cost),
        "objective": (
            "survive each epoch below the progression threshold, minus "
            f"{resistance_weight:g} x resistant fraction"
            + (f", minus {dose_cost:g} per dose" if dose_cost else "")
        ),
        "note": (
            "optimal for the mean-field transition used here; its value on the "
            "stochastic engine is measured, not assumed. The value table is "
            "OPTIMISTIC relative to a rolled-out reward because each epoch restarts "
            "from a bin centre, so report rolled-out performance, not those values"
        ),
    }


def _policy_dose(policy: Mapping[str, object], state: np.ndarray, budget: int, p: Params) -> float:
    total = float(state.sum())
    f = total / p.K
    r = float(state[R1] / total) if total > 0 else 0.0
    b = _bin(f, N_BURDEN, float(policy["top"]))
    rr = _bin(r, N_RESIST, 1.0)
    action = policy["action"]  # type: ignore[index]
    cap = int(action.shape[2]) - 1
    return float(action[b, rr, max(0, min(cap, budget))])


# --------------------------------------------------------------------------- #
# A patient: two arms, one record with the five links
# --------------------------------------------------------------------------- #


def _expand_subclones(populations: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Split each population into sub-clones with fixed Dirichlet weights.

    Declared as an expansion: the weights are fixed per patient and the sub-clone
    frequencies inherit their population's dynamics exactly.
    """
    weights = rng.dirichlet(np.full(SUBCLONES, 0.4))
    total = float(populations.sum())
    if total <= 0:
        return np.zeros(SUBCLONES)
    return weights * total


def _summarise(series: Mapping[str, object], p: Params) -> Dict[str, object]:
    times = np.asarray(series["times"], float)
    sizes = np.asarray([s.sum() for s in series["sizes"]], float)
    resistant_abs = np.asarray([float(s[R1] + s[R2]) for s in series["sizes"]], float)
    resistant = np.asarray(
        [float(s[R1] + s[R2]) / max(1e-9, float(s.sum())) for s in series["sizes"]]
    )
    dominant = np.where(resistant >= 0.5)[0]
    resistance_day = float(times[dominant[0]]) if dominant.size else None
    baseline = float(sizes[0])
    progressed = np.where(sizes >= PROGRESSION_F * p.K)[0]
    ttp = float(times[progressed[0]]) if progressed.size else float(times[-1])
    censored = progressed.size == 0
    nadir = float(sizes.min())
    response = bool(nadir <= 0.7 * baseline)
    return {
        "times": times.tolist(),
        "burden": sizes.tolist(),
        "resistant_fraction": resistant.tolist(),
        "baseline_burden": baseline,
        "ttp_days": ttp,
        "censored": bool(censored),
        "best_response_fraction": nadir / baseline if baseline else None,
        "response": response,
        "final_resistant_fraction": float(resistant[-1]),
        "resistant_burden": resistant_abs.tolist(),
        "resistance_dominance_day": resistance_day,
        "events": int(series["events"]) if "events" in series else None,
    }


def run_patient(policy: Mapping[str, object], seed: int, p: Optional[Params] = None) -> Dict[str, object]:
    """Run both arms on one simulated patient and build a five-link record."""
    p = p or Params()
    rng = np.random.default_rng(seed + 99_991)
    # Baseline resistant burden varies per patient; that variation is what makes the
    # response label estimable at all. A fixed initial condition gave every patient
    # the same outcome.
    patient = make_params(initial=(60.0, float(rng.uniform(0.5, 12.0)), 0.0))

    mtd = _summarise(gillespie(patient, lambda t: 1.0, seed), patient)

    epochs = int(policy["epochs"])
    epoch_days = float(policy["epoch_days"])
    budget = int(policy.get("max_doses", BUDGET))
    plan: List[float] = []

    # The controller runs on the MEAN-FIELD model it was optimised for, so the plan is
    # generated there and then EVALUATED on the stochastic engine. Feeding the policy
    # a stochastic state would make the two arms differ in their feedback path as well
    # as in their dosing, and the comparison would stop measuring the policy.
    state = patient.arrays()[3].copy()
    for _ in range(epochs):
        dose = _policy_dose(policy, state, budget, patient)
        if dose > 0:
            budget -= 1
        plan.append(dose)
        for _day in range(int(epoch_days)):
            state = _mean_field_step(state, dose, patient, 1.0)
    adaptive_series = gillespie(
        patient,
        lambda t_: plan[min(len(plan) - 1, int(t_ // epoch_days))],
        seed,
    )
    adaptive = _summarise(adaptive_series, patient)
    adaptive["doses"] = plan
    adaptive["dose_delivered"] = float(sum(plan))
    mtd["doses"] = [1.0] * epochs
    mtd["dose_delivered"] = float(epochs)

    record = {
        "patient_id": f"SIM-{seed:05d}",
        "evidence_kind": SYNTHETIC,
        "data_linkage_verified": False,
        "clinical_benefit": "UNKNOWN",
        "baseline_profile": {
            "n_subclones_reported": SUBCLONES,
            "expansion": "dirichlet over population trajectory, not independently simulated",
            "top_subclone_vaf": sorted(
                (float(v) for v in _expand_subclones(np.asarray(patient.arrays()[3]), rng)),
                reverse=True,
            )[:10],
            "resistant_fraction": float(
                patient.arrays()[3][R1] / patient.arrays()[3].sum()
            ),
        },
        "treatment_start_day": 0,
        "arms": {
            "mtd": {
                k: v for k, v in mtd.items() if k not in ("times", "burden", "resistant_fraction")
            }
            | {
                "resistant_velocity_per_day": resistant_velocity(mtd),
                "series": {
                    "times": mtd["times"],
                    "burden": mtd["burden"],
                    "resistant_fraction": mtd["resistant_fraction"],
                },
            },
            "adaptive": {
                k: v for k, v in adaptive.items() if k not in ("times", "burden", "resistant_fraction")
            }
            | {
                "resistant_velocity_per_day": resistant_velocity(adaptive),
                "series": {
                    "times": adaptive["times"],
                    "burden": adaptive["burden"],
                    "resistant_fraction": adaptive["resistant_fraction"],
                },
            },
        },
        "outcome": {
            "agent": "simulated-agent",
            "line": 1,
            "recist": ("PR" if adaptive["response"] else "SD")
            if not adaptive["censored"]
            else ("PR" if adaptive["response"] else "SD"),
            "progression": not adaptive["censored"],
        },
        "ctdna_draw_days": adaptive["times"],
    }
    return record


def resistant_velocity(summary: Mapping[str, object]) -> Optional[float]:
    """Expansion rate of the resistant BURDEN, in log units per day.

    An earlier version fitted the resistant FRACTION, which saturates at 1.0 in both
    arms and therefore cannot separate them: once the sensitive population is gone
    the fraction has nowhere to go. Absolute burden does not saturate.
    """
    t = np.asarray(summary["times"], float)
    r = np.asarray(summary["resistant_burden"], float)
    mask = r > 0
    if mask.sum() < 3:
        return None
    return float(np.polyfit(t[mask], np.log(r[mask]), 1)[0])


#: Fixed, pre-registered schedules compared on the stochastic engine. The DP plan is
#: added separately because it is generated per patient. These exist because the
#: mean-field DP can be self-consistent and still wrong about the stochastic dynamics,
#: so "is the controller good" has to be answered against simple schedules on the SSA.
SCHEDULES: Dict[str, Callable[[float], float]] = {
    "mtd_continuous": lambda day: 1.0,
    "alternating_10d": lambda day: 1.0 if int(day // 10) % 2 == 0 else 0.0,
    "pulse_1in3": lambda day: 1.0 if int(day // 10) % 3 == 0 else 0.0,
}


def schedule_trial(
    n: int = 100,
    seed: int = 0,
    p: Optional[Params] = None,
    schedules: Optional[Mapping[str, Callable[[float], float]]] = None,
) -> Dict[str, object]:
    """Evaluate fixed dosing schedules on the same stochastic engine, same patients."""
    p = p or Params()
    schedules = schedules or SCHEDULES
    out: Dict[str, object] = {}
    for name, fn in schedules.items():
        rows = []
        for i in range(n):
            rng = np.random.default_rng(seed + i + 99_991)
            patient = make_params(initial=(60.0, float(rng.uniform(0.5, 12.0)), 0.0))
            rows.append(_summarise(gillespie(patient, fn, seed + i), patient))
        ttps = np.asarray([r["ttp_days"] for r in rows], float)
        vel = [resistant_velocity(r) for r in rows]
        epochs = p.horizon_days // p.draw_every
        # Time-weighted exposure: the fraction of DAYS spent at full dose. Sampling
        # exposure only on draw days made a 1-day-in-3 pulse report as continuous
        # dosing, because every scheduled draw happened to land on an "on" day. The
        # metric was wrong, not the schedule: exposure is a property of the horizon.
        horizon_days = np.arange(0.5, float(p.horizon_days), 1.0)
        exposure = float(np.mean([fn(float(d)) for d in horizon_days]))
        at_draws = float(
            np.mean([fn(float(d) + 0.5) for d in range(0, p.horizon_days, p.draw_every)])
        )
        out[name] = {
            "median_ttp_days": float(np.median(ttps)),
            "censored_fraction": float(np.mean([r["censored"] for r in rows])),
            "median_resistant_velocity": float(np.median([v for v in vel if v is not None])),
            "dose_epochs": float(exposure * epochs),
            "dose_fraction_of_mtd": exposure,
            "dose_fraction_at_draw_days": at_draws,
            "median_final_resistant_fraction": float(
                np.median([r["final_resistant_fraction"] for r in rows])
            ),
        }
    base = out.get("mtd_continuous", {})
    for name, row in out.items():
        m = base.get("median_resistant_velocity")
        v = row["median_resistant_velocity"]
        row["velocity_ratio_vs_mtd"] = float(v / m) if m else None
    return {
        "n": n,
        "seed": seed,
        "evidence_kind": SYNTHETIC,
        "data_linkage_verified": False,
        "clinical_benefit": "UNKNOWN",
        "schedules": out,
    }


def _median_or_none(values: Sequence[Optional[float]]) -> Optional[float]:
    kept = [v for v in values if v is not None]
    return float(np.median(kept)) if kept else None


def run_trial(
    n: int = 100,
    seed: int = 0,
    p: Optional[Params] = None,
    policy_kwargs: Optional[Mapping[str, object]] = None,
) -> Dict[str, object]:
    """Run ``n`` simulated patients on both arms and aggregate the comparison."""
    p = p or Params()
    policy = dp_policy(p, **dict(policy_kwargs or {}))
    records = [run_patient(policy, seed + i, p) for i in range(n)]
    mtd = np.asarray([r["arms"]["mtd"]["ttp_days"] for r in records], float)
    ad = np.asarray([r["arms"]["adaptive"]["ttp_days"] for r in records], float)
    mtd_r = np.asarray([r["arms"]["mtd"]["final_resistant_fraction"] for r in records], float)
    ad_r = np.asarray([r["arms"]["adaptive"]["final_resistant_fraction"] for r in records], float)
    mtd_v = [r["arms"]["mtd"]["resistant_velocity_per_day"] for r in records]
    ad_v = [r["arms"]["adaptive"]["resistant_velocity_per_day"] for r in records]
    paired = [a / m for a, m in zip(ad_v, mtd_v) if a is not None and m is not None and m > 0]
    ratio = float(np.median(paired)) if paired else float("nan")
    return {
        "n_patients": n,
        "seed": seed,
        "evidence_kind": SYNTHETIC,
        "data_linkage_verified": False,
        "clinical_benefit": "UNKNOWN",
        "policy": "finite-horizon DP over the mean-field transition",
        "policy_parameters": {
            "resistance_weight": policy["resistance_weight"],
            "dose_cost": policy["dose_cost"],
            "objective": policy["objective"],
        },
        "arms": {
            "mtd": {
                "median_ttp_days": float(np.median(mtd)),
                "median_final_resistant_fraction": float(np.median(mtd_r)),
                "median_resistant_velocity": float(np.median([v for v in mtd_v if v is not None])),
                "mean_dose_delivered": float(np.mean([r["arms"]["mtd"]["dose_delivered"] for r in records])),
            },
            "adaptive": {
                "median_ttp_days": float(np.median(ad)),
                "median_final_resistant_fraction": float(np.median(ad_r)),
                "median_resistant_velocity": float(np.median([v for v in ad_v if v is not None])),
                "mean_dose_delivered": float(np.mean([r["arms"]["adaptive"]["dose_delivered"] for r in records])),
            },
        },
        "ttp_win_rate": float(np.mean(ad >= mtd)),
        "resistance_velocity_ratio": ratio,
        "velocity_pairs_used": len(paired),
        "median_resistance_dominance_day": {
            "mtd": _median_or_none([r["arms"]["mtd"]["resistance_dominance_day"] for r in records]),
            "adaptive": _median_or_none([r["arms"]["adaptive"]["resistance_dominance_day"] for r in records]),
        },
        "target_velocity_reduction_90pct_met": bool(ratio <= 0.1),
        "records": records,
        "limits": [
            "the truth is this simulator; nothing here is evidence about a tumour",
            "'adaptive' is optimal for the mean-field transition, and only evaluated "
            "on the stochastic engine",
            "progression is modelled as burden crossing 0.6x carrying capacity, not "
            "RECIST imaging",
            "the resistance weight is selected on a separate synthetic cohort, so the "
            "reported trial is still a held-out evaluation",
            "the adaptive arm is capped at 10 of 18 dose-epochs while MTD uses 18, so "
            "the comparison is less-drug vs full-drug, not two equal-budget schedules "
            "unless the cap is raised with max_doses",
            "the drug kills S only, so the resistant expansion rate is set by R's own "
            "birth/death difference and cannot be lowered much by any SCHEDULE",
            "the DP's value table is optimistic versus a rolled-out reward (each "
            "epoch restarts at a bin centre); only rolled-out trial numbers are used",
        ],
    }


# --------------------------------------------------------------------------- #
# Calibration over the synthetic trial, with abstention
# --------------------------------------------------------------------------- #


def _design(records: Sequence[Mapping[str, object]]) -> Tuple[np.ndarray, np.ndarray]:
    rows = []
    for r in records:
        baseline = r["baseline_profile"]
        rows.append(
            [
                float(baseline["resistant_fraction"]),
                float(np.mean(baseline["top_subclone_vaf"]) if baseline["top_subclone_vaf"] else 0.0),
            ]
        )
    X = np.asarray(rows, float)
    y = np.asarray([1.0 if r["arms"]["mtd"]["response"] else 0.0 for r in records], float)
    # Standardise BEFORE penalising. The raw features are fractions of order 1e-3, so
    # an l2 of 1.0 was a penalty ~1000x larger than the feature scale and drove both
    # coefficients to zero -- which is why the model could not beat the base rate.
    # This is a scaling bug, not a signal problem.
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    X = (X - mu) / sd
    return np.column_stack([X, np.ones(len(X))]), y


def _logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 60) -> np.ndarray:
    beta = np.zeros(X.shape[1])
    penalty = l2 * np.eye(X.shape[1])
    penalty[-1, -1] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = np.clip(p * (1 - p), 1e-6, None)
        grad = X.T @ (p - y) + penalty @ beta
        hess = (X * w[:, None]).T @ X + penalty
        step = np.linalg.solve(hess, grad)
        beta -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return beta


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def _calibration_line(raw: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Slope and intercept of the outcome on the logit of the prediction.

    Perfect calibration is 1.0 / 0.0. A slope below 1 means the model's probabilities
    are too extreme (over-confident); above 1 means too timid.
    """
    X = np.column_stack([_logit(raw), np.ones(len(y))])
    beta = np.zeros(2)
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = np.clip(p * (1 - p), 1e-9, None)
        grad = X.T @ (p - y)
        hess = (X * w[:, None]).T @ X + 1e-8 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def _ece(raw: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over EQUAL-WIDTH bins.

    The reliability bins reported alongside are equal-count, which is the right way to
    show every bin with its own sample size. ECE is conventionally computed on equal
    width, so it is computed separately rather than reusing those bins.
    """
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (raw >= lo) & (raw <= hi if hi == 1.0 else raw < hi)
        if not np.any(mask):
            continue
        total += float(np.mean(mask)) * abs(float(np.mean(y[mask])) - float(np.mean(raw[mask])))
    return float(total)


def calibration(
    trial: Mapping[str, object],
    *,
    min_samples: int = 50,
    folds: int = 5,
    l2: float = 1.0,
    seed: int = 0,
) -> Dict[str, object]:
    """Out-of-fold Brier scores per bin, abstaining below the declared sample floor.

    Every patient is scored exactly once by a model that never saw them, so a
    100-patient trial yields 100 predictions rather than a 30-patient hold-out. A
    small hold-out would have made the Brier score unavailable on exactly the trial
    this framework was asked to run, which would be a threshold chosen to fail.
    """
    records = trial["records"]
    X, y = _design(records)
    report: Dict[str, object] = {
        "evidence_kind": SYNTHETIC,
        "data_linkage_verified": False,
        "clinical_benefit": "UNKNOWN",
        "n": len(y),
        "folds": folds,
        "l2": l2,
        "abstain": True,
        "estimated_response_probability": None,
        "confidence_interval_95": [None, None],
        "bins": [],
        "reason": "",
    }
    if len(y) < min_samples:
        report["reason"] = f"too small: {len(y)} patients; {min_samples} required"
        return report
    if len(set(y)) < 2:
        report["reason"] = "a single outcome class; nothing is estimable"
        return report
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    raw = np.empty(len(y), dtype=float)
    for fold in np.array_split(order, min(folds, len(y))):
        mask = np.ones(len(y), dtype=bool)
        mask[fold] = False
        if len(set(y[mask])) < 2:
            raw[fold] = float(np.mean(y[mask]))
            continue
        beta = _logistic(X[mask], y[mask], l2)
        raw[fold] = 1.0 / (1.0 + np.exp(-np.clip(X[fold] @ beta, -30, 30)))
    base = float(np.mean(y))
    brier_model = float(np.mean((raw - y) ** 2))
    brier_base = float(np.mean((base - y) ** 2))
    bins = []
    for chunk in np.array_split(np.argsort(raw), 5):
        if not chunk.size:
            continue
        bins.append(
            {
                "n": int(chunk.size),
                "predicted": float(np.mean(raw[chunk])),
                "observed": float(np.mean(y[chunk])),
            }
        )
    top = bins[-1] if bins else {"predicted": 0.0, "observed": 0.0}
    drift = abs(float(top["observed"]) - float(top["predicted"]))
    slope, intercept = _calibration_line(raw, y)
    log_loss = float(
        -np.mean(
            y * np.log(np.clip(raw, 1e-12, 1.0))
            + (1 - y) * np.log(np.clip(1 - raw, 1e-12, 1.0))
        )
    )
    # Bootstrap the Brier score over PATIENTS, with its own generator so the fold
    # assignment above is untouched and previously reported scores stay reproducible.
    boot_rng = np.random.default_rng(seed + 7)
    draws = [
        float(np.mean((raw[idx] - y[idx]) ** 2))
        for idx in (boot_rng.integers(0, len(y), len(y)) for _ in range(1000))
    ]
    brier_lo, brier_hi = np.percentile(draws, [2.5, 97.5])
    report.update(
        {
            "brier_model": brier_model,
            "brier_base": brier_base,
            "bins": bins,
            "top_bin_drift": drift,
            "diagnostics": {
                "ece_10_equal_width_bins": _ece(raw, y),
                "log_loss": log_loss,
                "calibration_slope": slope,
                "calibration_intercept": intercept,
                "brier_interval_95": [float(brier_lo), float(brier_hi)],
                "brier_bootstrap_draws": 1000,
                "n_patients": int(len(y)),
                "base_rate": base,
            },
        }
    )
    if brier_model >= brier_base:
        report["reason"] = (
            f"model does not beat the base rate (Brier {brier_model:.4f} vs "
            f"{brier_base:.4f}); estimate withheld"
        )
        return report
    if drift > 0.25:
        report["reason"] = (
            f"top-bin calibration drift {drift:.3f} exceeds 0.25; estimate withheld"
        )
        return report
    report["abstain"] = False
    report["estimated_response_probability"] = float(np.mean(raw))
    report["confidence_interval_95"] = [
        float(np.percentile(raw, 2.5)),
        float(np.percentile(raw, 97.5)),
    ]
    report["reason"] = "synthetic hold-out; demonstrates the pipeline, not a patient result"
    return report


def select_resistance_weight(
    candidates: Sequence[float] = (0.1, 1.0, 3.0),
    n: int = 40,
    seed: int = 1000,
    p: Optional[Params] = None,
) -> Dict[str, object]:
    """Choose the controller's resistance price on a HELD-OUT synthetic cohort.

    It is the one hyperparameter that decides how much time-to-progression the policy
    trades away to hold resistance down, and its value changes whether the adaptive
    arm beats MTD. Searching it on the same 100 patients used for the headline result
    would be model selection leaking into the evaluation, so this runs on a different
    seed set and the chosen value is then frozen for the reported trial.
    """
    results: List[Dict[str, object]] = []
    for w in candidates:
        t = run_trial(n, seed, p, {"resistance_weight": float(w)})
        ratio = t["resistance_velocity_ratio"]
        results.append(
            {
                "resistance_weight": float(w),
                "median_ttp_adaptive": t["arms"]["adaptive"]["median_ttp_days"],
                "median_ttp_mtd": t["arms"]["mtd"]["median_ttp_days"],
                "ttp_win_rate": t["ttp_win_rate"],
                "velocity_ratio": ratio,
                "mean_dose_delivered": t["arms"]["adaptive"]["mean_dose_delivered"],
            }
        )

    def rank(r: Mapping[str, object]) -> Tuple[float, float]:
        ratio = float(r["velocity_ratio"])
        return (float(r["median_ttp_adaptive"]), -(ratio if np.isfinite(ratio) else 9.9))

    best = max(results, key=rank)
    return {
        "evidence_kind": SYNTHETIC,
        "n": n,
        "seed": seed,
        "criterion": (
            "highest median adaptive TTP on the held-out cohort; ties broken by the "
            "lower resistance-velocity ratio"
        ),
        "candidates": results,
        "chosen": float(best["resistance_weight"]),
    }


def optimise(
    n: int = 100,
    seed: int = 0,
    rounds: int = 2,
    p: Optional[Params] = None,
    resistance_weight: Optional[float] = None,
    selection: Optional[Mapping[str, object]] = None,
) -> Dict[str, object]:
    """One declared iteration: fit, measure drift, adjust l2, refit, compare.

    The adjustment rule is fixed in advance -- multiply the ridge penalty by 10 when
    the top-bin drift exceeds 0.10 -- so the second round is a test of that rule
    rather than a search for a number that looks good.
    """
    if resistance_weight is None:
        selection = select_resistance_weight(n=min(40, n), seed=seed + 1000, p=p)
        resistance_weight = float(selection["chosen"])
    kwargs = {"resistance_weight": float(resistance_weight)}
    history: List[Dict[str, object]] = []
    l2 = 1.0
    for _ in range(rounds):
        trial = run_trial(n, seed, p, kwargs)
        cal = calibration(trial, l2=l2, seed=seed)
        history.append(
            {
                "l2": l2,
                "resistance_weight": float(resistance_weight),
                "brier_model": cal.get("brier_model"),
                "brier_base": cal.get("brier_base"),
                "top_bin_drift": cal.get("top_bin_drift"),
                "abstain": cal["abstain"],
                "reason": cal["reason"],
                "median_ttp_mtd": trial["arms"]["mtd"]["median_ttp_days"],
                "median_ttp_adaptive": trial["arms"]["adaptive"]["median_ttp_days"],
                "velocity_ratio": trial["resistance_velocity_ratio"],
            }
        )
        drift = cal.get("top_bin_drift") or 0.0
        l2 = l2 * 10.0 if drift > 0.10 else l2
    return {
        "evidence_kind": SYNTHETIC,
        "data_linkage_verified": False,
        "clinical_benefit": "UNKNOWN",
        "rule": "multiply l2 by 10 while top-bin drift exceeds 0.10",
        "controller_selection": selection,
        "history": history,
        "improved": bool(
            history[-1]["brier_model"] is not None
            and history[0]["brier_model"] is not None
            and history[-1]["brier_model"] < history[0]["brier_model"]
        ),
    }


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "outputs_real", "evocast_sim.json")
    selection = select_resistance_weight(n=40, seed=1000)
    trial = run_trial(100, 0, policy_kwargs={"resistance_weight": selection["chosen"]})
    cal = calibration(trial)
    opt = optimise(
        100, 0, rounds=2, resistance_weight=selection["chosen"], selection=selection
    )
    sched = schedule_trial(100, 0)
    artifact = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "controller_selection": selection,
        "schedules": sched,
        "trial": {k: v for k, v in trial.items() if k != "records"},
        "calibration": cal,
        "optimisation": opt,
        "records_sample": trial["records"][:3],
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=1)
        fh.write("\n")
    config = {
        "seed": 0,
        "n_patients": 100,
        "resistance_weight": selection["chosen"],
        "grid": [N_BURDEN, N_RESIST],
        "max_doses": BUDGET,
        "min_samples": 50,
    }
    experiment = {
        "experiment_id": hashlib.sha1(
            json.dumps(config, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16],
        "generated_utc": artifact["generated_utc"],
        "config": config,
        "metrics": {
            "brier_model": cal.get("brier_model"),
            "brier_base": cal.get("brier_base"),
            "abstain": cal["abstain"],
            "median_ttp_mtd": trial["arms"]["mtd"]["median_ttp_days"],
            "median_ttp_adaptive": trial["arms"]["adaptive"]["median_ttp_days"],
            "velocity_ratio": trial["resistance_velocity_ratio"],
        },
        "schedules": {
            k: v["median_ttp_days"] for k, v in sched["schedules"].items()
        },
    }
    log_path = os.path.join(root, "outputs_real", "evocast_experiments.jsonl")
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(experiment, sort_keys=True) + "\n")
    print("experiment", experiment["experiment_id"], "->", log_path)
    print(json.dumps({k: artifact["trial"][k] for k in ("n_patients", "ttp_win_rate", "resistance_velocity_ratio", "target_velocity_reduction_90pct_met")}, indent=1))
    print("mtd", artifact["trial"]["arms"]["mtd"])
    print("adaptive", artifact["trial"]["arms"]["adaptive"])
    print(
        "selection",
        {
            "chosen": selection["chosen"],
            "candidates": [
                (c["resistance_weight"], c["median_ttp_adaptive"], round(c["velocity_ratio"], 3))
                for c in selection["candidates"]
            ],
        },
    )
    print("calibration", {k: cal.get(k) for k in ("brier_model", "brier_base", "top_bin_drift", "abstain", "reason")})
    print("optimisation", opt["history"])
    print(
        "schedules",
        {
            k: (v["median_ttp_days"], round(v["dose_fraction_of_mtd"], 3), round(v["velocity_ratio_vs_mtd"], 3))
            for k, v in sched["schedules"].items()
        },
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
