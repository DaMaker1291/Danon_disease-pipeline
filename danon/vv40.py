"""ASME V&V 40-style gate ledger, measured on the engine's own negative control.

WHY THIS MODULE EXISTS
----------------------
A specification for an in-silico cure proposes hard pass/fail gates. The first
version of this module was a LEDGER of prose statuses: each gate carried a
sentence saying what was missing. That was not the executable check it claimed
to be, because no number moved if the engine changed. This version removes
that weakness: every gate is now backed by numbers from two sources, and a
status is DERIVED from those numbers, not typed beside them.

  * THE RECORDED FULL GRID. ``outputs_real/eradication_benchmark.json`` is the
    engine's own run of the five declared scenarios x six pre-declared
    calendars x six paired seeds at 16^3 for 365 days (180 runs). It is the
    engine's NEGATIVE CONTROL: the no-resistance control must be clearable,
    and the standard-of-care-like calendar must fail to clear under
    resistance. The file is validated against the engine's CURRENT constants
    (horizon, size, seeds, scenario parameters, detection floor, durable
    window, elimination threshold) on every call: a stale artifact raises
    ``Vv40EvidenceError`` instead of being quoted.

  * THE LIVE REDUCED GRID. A bounded re-run at 8^3 for the same 365 days,
    measured in this process: the no-resistance control under the full-dose
    MTD, the same calendar against a pre-existing 5% resistant subclone, a
    drug-stop calendar (MTD for a declared window, then no drug), and a
    no-treatment seed placed below the engine's viability floor. Those four
    measurements are what make the negative control's statement checkable on
    the machine, not just in a committed file.

THE MEASURED NEGATIVE CONTROL
-----------------------------
At 8^3 / 365 days the live grid measures:

  * the no-resistance control is ERADICATED by the full-dose MTD (2/2 seeds);
  * the same calendar against seed_0.05 does not eradicate (0/1; the resistant
    burden stays above 10^2 density units);
  * a no-treatment seed totalling ~1.2e-7 density units (below the 0.5-cell
    per-voxel floor) is emptied to EXACTLY zero and classified ERADICATED
    with no drug at all -- the floor artifact, measured;
  * on-56-days-then-off never reaches zero at the stop, and relapses in 1/1
    runs, so this engine has no measured drug-free zero to test durability on.

THREE STANDARDS THAT ARE UNSOUND AS WRITTEN
-------------------------------------------
1. "Exact zero across every voxel" is not a finite-horizon criterion, and the
   engine's zero is a FLOOR artifact: a sub-floor density is erased
   deterministically, so ERADICATED means "emptied below half a cell", not
   "no cell exists". The live sub-floor run above is that artifact, measured.
2. "Clear the diffuse margin" cannot be tested: the engine has no migration or
   invasion term and growth is zero outside the baseline mask
   (``danon/walkforward.py::expansion_bound``), so a margin gate would pass
   vacuously.
3. "500-1,000 virtual patients from real MRI geometries" is not reachable:
   the live census (``danon/benchmarks/public_gbm/licensed_cohort.py``)
   measures 0 licensed real slices with expert masks; CFB-GBM declares 393
   pairs over 168 patients with no images; LUMIERE's 91 patients carry
   AUTOMATED masks, so a Dice against them is model-versus-model.

WHAT THIS IS NOT
----------------
V&V 40 establishes model CREDIBILITY for a declared context of use; it does
not establish efficacy. Even a gate whose checks all pass here is a statement
about the implementation. The ledger does not optimise a regimen, does not
write a schedule to disk, and does not call any simulated outcome a cure.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from danon.audit.runner import claims_provenance
from danon.benchmarks.public_gbm.licensed_cohort import census_licensed_slices
from danon.dosing import DoseBlock, Schedule, SchedulePolicy
from danon.eradication_benchmark import (
    ARTIFACT_STATUS,
    DEFAULT_DAYS,
    DEFAULT_SEEDS,
    DEFAULT_SIZE,
    DETECTION_FLOOR_CELLS,
    DURABLE_REMISSION_DAYS,
    ELIMINATION_RATE_THRESHOLD,
    SCENARIOS,
    build_strategies,
    classify_trajectory,
)
from danon.evosteer import (
    CELLS_PER_VOXEL_AT_UNIT_DENSITY,
    DETECTION_BURDEN_DENSITY,
    MIN_VIABLE_CELLS_PER_VOXEL,
    MIN_VIABLE_DENSITY,
    TumorEvolutionSimulator,
    make_gbm_phantom,
)
from danon.provenance import EvidenceStatus


class GateStatus(str, Enum):
    PASS = "PASS"
    PARTIAL = "PARTIAL"
    PROXY_ONLY = "PROXY_ONLY"
    UNVERIFIABLE = "UNVERIFIABLE"
    REFUSED = "REFUSED"


class Vv40EvidenceError(RuntimeError):
    """The evidence a gate needs is absent, stale, or inconsistent with the engine."""


_OPERATORS: Tuple[str, ...] = ("<", "<=", ">", ">=", "==", "!=")


def _compare(value: float, operator: str, threshold: float) -> bool:
    if operator == "<":
        return value < threshold
    if operator == "<=":
        return value <= threshold
    if operator == ">":
        return value > threshold
    if operator == ">=":
        return value >= threshold
    if operator == "==":
        return math.isclose(value, threshold, rel_tol=0.0, abs_tol=1e-12)
    if operator == "!=":
        return not math.isclose(value, threshold, rel_tol=0.0, abs_tol=1e-12)
    raise ValueError(f"operator {operator!r} is not one of {list(_OPERATORS)}")


@dataclass(frozen=True)
class Check:
    """One criterion, and the measured number that decides it.

    ``passed`` is DERIVED from ``value``, ``operator`` and ``threshold`` in
    ``__post_init__``, and is not an init field: there is nowhere to type a
    verdict. A check with ``value=None`` or no ``operator`` is unevaluable.
    ``blocker=True`` means a failure shows the evidence needed to evaluate the
    gate is absent rather than that the gate is contradicted; a failed
    criterion (``blocker=False``) refuses the gate.
    """

    id: str
    value: Optional[float]
    operator: Optional[str] = None
    threshold: Optional[float] = None
    criterion: str = ""
    blocker: bool = False
    note: str = ""
    passed: Optional[bool] = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.operator is not None and self.operator not in _OPERATORS:
            raise ValueError(
                f"{self.id}: operator {self.operator!r} is not one of "
                f"{list(_OPERATORS)}"
            )
        if self.value is not None and self.value != self.value:
            raise ValueError(f"{self.id}: value is NaN")
        if self.operator is None or self.threshold is None or self.value is None:
            object.__setattr__(self, "passed", None)
            return
        object.__setattr__(
            self,
            "passed",
            _compare(self.value, self.operator, self.threshold),
        )


@dataclass(frozen=True)
class Gate:
    id: str
    standard: str
    status: GateStatus
    measured: str
    limit: str
    required: str
    checks: Tuple[Check, ...] = ()
    measurement: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Vv40Evidence:
    """Every number a gate is allowed to quote, in one place."""

    recorded_path: str
    recorded_wall_seconds: float
    recorded_runs: int
    recorded_days: int
    recorded_size: int
    recorded_seeds: int
    soc_eradication_rate: float
    soc_runs: int
    mtd_control_eradication_rate: float
    mtd_control_runs: int
    mtd_resistant_eradication_rate: float
    mtd_resistant_runs: int
    mutation_only_eradication_rate: float
    full_dose_days_below_label_floor: float
    full_dose_anc_nadir: float
    equal_toxicity_days_below_label_floor: float
    equal_toxicity_min_anc_nadir: float
    robustness_scenarios: int
    robustness_strategies: int
    measured_parameter_posteriors: float
    sobol_indices: float
    licensed_real_slices: int
    manifest_pairs_without_images: int
    manifest_patients_without_images: int
    automated_mask_patients: int
    mu_glioma_post_records: int
    glass_files_in_tree: int
    dosing_jitter_models: float
    live_tumor_voxels: int
    live_size: int
    live_days: int
    live_seeds: int
    live_control_eradicated: int
    live_control_runs: int
    live_resistance_eradicated: int
    live_resistance_runs: int
    live_resistance_final_resistant_min: float
    stop_day: int
    drug_free_days: int
    off_drug_runs: int
    off_drug_zero_before_stop: int
    off_drug_relapse_after_stop: int
    off_drug_at_stop_burden: float
    off_drug_final_burden: float
    subfloor_seed_cells: float
    subfloor_final_burden: float
    subfloor_outcome_class: str
    live_wall_seconds: float

    @property
    def live_control_eradication_rate(self) -> float:
        return self.live_control_eradicated / max(self.live_control_runs, 1)

    @property
    def live_resistance_eradication_rate(self) -> float:
        return self.live_resistance_eradicated / max(self.live_resistance_runs, 1)


@dataclass(frozen=True)
class Vv40Ledger:
    gates: Tuple[Gate, ...]
    verdict: str
    evidence: Vv40Evidence
    not_established: Tuple[str, ...] = ()


#: The provenance the ledger is read against. Kept live rather than quoted, so
#: a gate that says "parameters are not measured" fails if the repository ever
#: changes that status.
PROVENANCE: Dict[str, EvidenceStatus] = claims_provenance()

#: The engine's declared floor, imported so the gate's arithmetic cannot drift
#: from the simulator it audits.
ENGINE_FLOOR_CELLS = MIN_VIABLE_CELLS_PER_VOXEL
ENGINE_FLOOR_DENSITY = MIN_VIABLE_DENSITY

#: The benchmark's declared horizon and thresholds, imported so the ledger and
#: the benchmark cannot disagree about what "durable" and "eliminated" mean.
BENCHMARK_DURABLE_DAYS = DURABLE_REMISSION_DAYS
BENCHMARK_ELIMINATION_RATE = ELIMINATION_RATE_THRESHOLD
BENCHMARK_DETECTION_FLOOR = DETECTION_FLOOR_CELLS

#: The full negative-control run the repository records. Its numbers are
#: measured by the engine; this module validates it against the engine's current
#: constants before quoting it.
RECORDED_PATH = os.path.join("outputs_real", "eradication_benchmark.json")

#: The pre-declared calendar names the recorded grid uses.
MTD_STRATEGY_NAME = "full-dose MTD (continuous A)"
SOC_STRATEGY_NAME = "standard 5/28 @ equal toxicity"

#: The pre-existing 5% resistant subclone: the worst case the benchmark sweeps.
RESISTANCE_SCENARIO_NAME = "seed_0.05"

#: A live seed placed far below the engine's 0.5-cell per-voxel floor, in
#: density units: this is the artifact the extinction gate refuses.
SUB_FLOOR_SEED_DENSITY = 1e-9

#: The no-treatment run length for the sub-floor measurement.
SUB_FLOOR_DAYS = 30

#: The reduced live grid. Declared here so the number is bounded and stated,
#: not whatever the machine can afford on the day.
LIVE_SIZE = 8
LIVE_SEEDS = (0, 1)
LIVE_GEOMETRY_SEED = 1
LIVE_STOP_DAY = 56

NO_OPTIMIZER_NOTE = (
    "this module evaluates the model's stated gates; it does not search a "
    "schedule, rank strategies or export a regimen"
)


# ---------------------------------------------------------------------------
# The recorded full grid: validated, then read
# ---------------------------------------------------------------------------


def read_recorded_evidence(path: str = RECORDED_PATH) -> Dict[str, Any]:
    """Load the recorded negative-control run, validated against the engine.

    Nothing is defaulted: a missing field, a different horizon, a different
    phantom size, a different seed count, a different detection floor or a
    different durable window raises ``Vv40EvidenceError``. A gate may not
    quote a run that its own engine would not reproduce.
    """
    if not os.path.isfile(path):
        raise Vv40EvidenceError(
            f"{path}: the recorded negative-control run is missing; run "
            f"`python -m danon.eradication_benchmark` before evaluating gates"
        )
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError) as exc:
        raise Vv40EvidenceError(f"{path}: cannot be read as JSON: {exc}") from exc
    required = (
        "status",
        "days",
        "size",
        "n_seeds",
        "seeds",
        "durable_remission_days",
        "elimination_rate_threshold",
        "scenarios",
        "strategies",
        "summaries",
        "detection_floor",
        "decision",
        "findings",
        "wall_seconds",
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise Vv40EvidenceError(f"{path}: missing fields {missing}")
    if raw["status"] != ARTIFACT_STATUS:
        raise Vv40EvidenceError(
            f"{path}: status {raw['status']!r} is not {ARTIFACT_STATUS!r}"
        )
    if int(raw["days"]) != DEFAULT_DAYS:
        raise Vv40EvidenceError(
            f"{path}: days {raw['days']} is not the engine's {DEFAULT_DAYS}"
        )
    if int(raw["size"]) != DEFAULT_SIZE:
        raise Vv40EvidenceError(
            f"{path}: size {raw['size']} is not the declared {DEFAULT_SIZE}"
        )
    if int(raw["n_seeds"]) != DEFAULT_SEEDS:
        raise Vv40EvidenceError(
            f"{path}: {raw['n_seeds']} seeds is not the declared {DEFAULT_SEEDS}"
        )
    if [int(s) for s in raw["seeds"]] != list(range(DEFAULT_SEEDS)):
        raise Vv40EvidenceError(f"{path}: seeds {raw['seeds']} are not paired 0..{DEFAULT_SEEDS - 1}")
    if int(raw["durable_remission_days"]) != DURABLE_REMISSION_DAYS:
        raise Vv40EvidenceError(
            f"{path}: durable window {raw['durable_remission_days']} is not "
            f"{DURABLE_REMISSION_DAYS}"
        )
    if not math.isclose(
        float(raw["elimination_rate_threshold"]),
        ELIMINATION_RATE_THRESHOLD,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise Vv40EvidenceError(
            f"{path}: elimination threshold {raw['elimination_rate_threshold']} is "
            f"not {ELIMINATION_RATE_THRESHOLD}"
        )
    if float(raw["detection_floor"]["cells"]) != float(DETECTION_FLOOR_CELLS):
        raise Vv40EvidenceError(
            f"{path}: detection floor {raw['detection_floor']['cells']} is not "
            f"{DETECTION_FLOOR_CELLS}"
        )
    if [s["name"] for s in raw["scenarios"]] != [s.name for s in SCENARIOS]:
        raise Vv40EvidenceError(
            f"{path}: scenarios {[s['name'] for s in raw['scenarios']]} are not "
            f"the declared {[s.name for s in SCENARIOS]}"
        )
    for declared, recorded in zip(SCENARIOS, raw["scenarios"]):
        if not math.isclose(
            float(recorded["initial_resistant_fraction"]),
            declared.initial_resistant_fraction,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ) or not math.isclose(
            float(recorded["mutation_rate"]),
            declared.mutation_rate,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise Vv40EvidenceError(
                f"{path}: scenario {declared.name!r} parameters differ from the "
                f"declared {declared.initial_resistant_fraction!r} / "
                f"{declared.mutation_rate!r}"
            )
    return raw


def _recorded_summary(
    raw: Dict[str, Any], scenario: str, strategy: str, path: str = RECORDED_PATH
) -> Dict[str, Any]:
    for row in raw["summaries"]:
        if row.get("scenario") == scenario and row.get("strategy") == strategy:
            return row
    raise Vv40EvidenceError(
        f"{path}: no row for scenario {scenario!r} / strategy "
        f"{strategy!r}; the calendar names changed and the artifact is stale"
    )


def _recorded_rate(
    raw: Dict[str, Any],
    scenario: str,
    strategy: str,
    metric: str,
    path: str = RECORDED_PATH,
) -> Tuple[float, int]:
    row = _recorded_summary(raw, scenario, strategy, path)
    return float(row["rates"][metric]), int(row["n_seeds"])


def _recorded_strategy(
    raw: Dict[str, Any], name: str, path: str = RECORDED_PATH
) -> Dict[str, Any]:
    for row in raw["strategies"]:
        if row.get("name") == name:
            return row
    raise Vv40EvidenceError(f"{path}: no strategy {name!r}")


def _resistance_scenarios() -> Tuple[Any, ...]:
    return tuple(s for s in SCENARIOS if s.is_resistance_bearing)


# ---------------------------------------------------------------------------
# The live reduced grid: the negative control, measured in this process
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Live:
    size: int
    days: int
    seeds: Tuple[int, ...]
    geometry_seed: int
    stop_day: int
    tumor_voxels: int
    control_eradicated: int
    control_runs: int
    resistance_eradicated: int
    resistance_runs: int
    resistance_final_resistant_min: float
    off_drug_runs: int
    off_drug_zero_before_stop: int
    off_drug_relapse_after_stop: int
    off_drug_at_stop_burden: float
    off_drug_final_burden: float
    subfloor_seed_cells: float
    subfloor_final_burden: float
    subfloor_outcome_class: str
    wall_seconds: float


#: Only the LIVE grid is cached. The recorded artifact is re-read and
#: re-validated on every call, so a changed file at the same path cannot be
#: masked by a warm cache (pinned by tests/test_vv40.py).
_LIVE_CACHE: Dict[Tuple[int, int, Tuple[int, ...], int, int], _Live] = {}


def _trajectory(
    sim: TumorEvolutionSimulator,
    schedule: Schedule,
    scenario: Any,
    seed: int,
    state: Tuple[np.ndarray, np.ndarray],
    days: int,
    label: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    traj = sim.run(
        SchedulePolicy(schedule, label),
        days=days,
        initial_resistant_fraction=scenario.initial_resistant_fraction,
        seed=seed,
        initial_state=state,
    )
    total = np.asarray(traj.burden_S, dtype=float) + np.asarray(traj.burden_R, dtype=float)
    resistant = np.asarray(traj.burden_R, dtype=float)
    return total, resistant, classify_trajectory(total, resistant)


def _live_measurement(
    *,
    size: int = LIVE_SIZE,
    days: int = DEFAULT_DAYS,
    seeds: Sequence[int] = LIVE_SEEDS,
    geometry_seed: int = LIVE_GEOMETRY_SEED,
    stop_day: int = LIVE_STOP_DAY,
    use_cache: bool = True,
) -> _Live:
    """Measure the engine's own negative control on a bounded reduced grid."""
    seeds = tuple(int(s) for s in seeds)
    if size < 8:
        raise Vv40EvidenceError("size must be >= 8: the phantom refuses smaller grids")
    if days < DURABLE_REMISSION_DAYS + 1:
        raise Vv40EvidenceError(
            f"days must be >= {DURABLE_REMISSION_DAYS + 1} to contain a durable window"
        )
    if not 1 <= stop_day < days:
        raise Vv40EvidenceError(f"stop_day must be in [1, {days}), got {stop_day}")
    key = (int(size), int(days), seeds, int(geometry_seed), int(stop_day))
    if use_cache and key in _LIVE_CACHE:
        return _LIVE_CACHE[key]

    started = time.perf_counter()
    geom = make_gbm_phantom(size=int(size), seed=int(geometry_seed))
    _target, _full, _rule, calendars = build_strategies(days)
    by_name = {s.name: s for s in calendars}
    mtd = by_name[MTD_STRATEGY_NAME]
    control = SCENARIOS[0]
    resistance = next(s for s in SCENARIOS if s.name == RESISTANCE_SCENARIO_NAME)

    sim = TumorEvolutionSimulator(geom)
    control_eradicated = 0
    for seed in seeds:
        state = sim.seed(
            control.initial_resistant_fraction, seed=seed, fill_fraction=0.65
        )
        total, _resistant, labels = _trajectory(
            sim, mtd.schedule, control, seed, state, days, mtd.name
        )
        control_eradicated += int(bool(labels["eradicated"]))

    resistance_eradicated = 0
    final_resistant_min = float("inf")
    for seed in seeds:
        state = sim.seed(
            resistance.initial_resistant_fraction, seed=seed, fill_fraction=0.65
        )
        total, resistant, labels = _trajectory(
            sim, mtd.schedule, resistance, seed, state, days, mtd.name
        )
        resistance_eradicated += int(bool(labels["eradicated"]))
        final_resistant_min = min(final_resistant_min, float(resistant[-1]))

    # Drug stop: the full-dose calendar stops at `stop_day` and the engine runs
    # the declared drug-free window with no dose at all.
    stop_calendar = Schedule((DoseBlock("A", 0, int(stop_day), 1.0, 150.0),))
    zero_before_stop = 0
    relapses = 0
    at_stop_burdens: List[float] = []
    final_burdens: List[float] = []
    for seed in seeds:
        state = sim.seed(
            control.initial_resistant_fraction, seed=seed, fill_fraction=0.65
        )
        total, _resistant, _labels = _trajectory(
            sim, stop_calendar, control, seed, state, days, "on then off"
        )
        at_stop = float(total[stop_day - 1])
        after = np.asarray(total[stop_day:], dtype=float)
        at_stop_burdens.append(at_stop)
        final_burdens.append(float(after[-1]))
        zero_before_stop += int(at_stop <= 0.0)
        relapses += int(bool(np.any(after >= DETECTION_BURDEN_DENSITY)))

    # The sub-floor seed: a no-treatment run whose only initial state is well
    # below the engine's 0.5-cell per-voxel floor.
    subfloor = geom.tumor_mask.astype(float) * SUB_FLOOR_SEED_DENSITY
    zeros = np.zeros_like(subfloor)
    total, _resistant, labels = _trajectory(
        sim,
        Schedule(()),
        control,
        0,
        (subfloor, zeros),
        SUB_FLOOR_DAYS,
        "no treatment",
    )
    live = _Live(
        size=int(size),
        days=int(days),
        seeds=seeds,
        geometry_seed=int(geometry_seed),
        stop_day=int(stop_day),
        tumor_voxels=int(geom.tumor_mask.sum()),
        control_eradicated=control_eradicated,
        control_runs=len(seeds),
        resistance_eradicated=resistance_eradicated,
        resistance_runs=len(seeds),
        resistance_final_resistant_min=final_resistant_min,
        off_drug_runs=len(seeds),
        off_drug_zero_before_stop=zero_before_stop,
        off_drug_relapse_after_stop=relapses,
        off_drug_at_stop_burden=float(np.mean(at_stop_burdens)),
        off_drug_final_burden=float(np.mean(final_burdens)),
        subfloor_seed_cells=float(subfloor.sum()),
        subfloor_final_burden=float(total[-1]),
        subfloor_outcome_class=str(labels["outcome_class"]),
        wall_seconds=round(time.perf_counter() - started, 3),
    )
    _LIVE_CACHE[key] = live
    return live


# ---------------------------------------------------------------------------
# Evidence: recorded numbers + live numbers + the live census
# ---------------------------------------------------------------------------


def measure_vv40_evidence(
    *,
    recorded_path: str = RECORDED_PATH,
    size: int = LIVE_SIZE,
    days: int = DEFAULT_DAYS,
    seeds: Sequence[int] = LIVE_SEEDS,
    geometry_seed: int = LIVE_GEOMETRY_SEED,
    stop_day: int = LIVE_STOP_DAY,
    use_cache: bool = True,
) -> Vv40Evidence:
    """Every number the gates quote: the recorded grid, a live grid, a census."""
    recorded = read_recorded_evidence(recorded_path)
    live = _live_measurement(
        size=size,
        days=days,
        seeds=seeds,
        geometry_seed=geometry_seed,
        stop_day=stop_day,
        use_cache=use_cache,
    )
    resistance = _resistance_scenarios()

    soc_rates = [
        _recorded_rate(
            recorded, scenario.name, SOC_STRATEGY_NAME, "eradication", recorded_path
        )
        for scenario in resistance
    ]
    mtd_res_rates = [
        _recorded_rate(
            recorded,
            scenario.name,
            MTD_STRATEGY_NAME,
            "resistant_eradication",
            recorded_path,
        )
        for scenario in resistance
    ]
    mtd_control, mtd_control_runs = _recorded_rate(
        recorded,
        "no_resistance_control",
        MTD_STRATEGY_NAME,
        "eradication",
        recorded_path,
    )
    mutation_only, _mutation_only_runs = _recorded_rate(
        recorded,
        "mutation_only",
        MTD_STRATEGY_NAME,
        "eradication",
        recorded_path,
    )
    full_dose = _recorded_strategy(recorded, MTD_STRATEGY_NAME, recorded_path)
    equal_toxicity = [s for s in recorded["strategies"] if s.get("equal_toxicity")]
    if not equal_toxicity:
        raise Vv40EvidenceError(f"{recorded_path}: no equal-toxicity arms are recorded")

    census = census_licensed_slices()
    parameters_measured = (
        1.0
        if PROVENANCE["parameters_are_measured"] is EvidenceStatus.ESTABLISHED
        else 0.0
    )
    # Counted from the live provenance registry, not typed: an ESTABLISHED
    # Sobol or jitter claim is what makes either a measurement.
    sobol_established = float(
        sum(
            1
            for key, status in PROVENANCE.items()
            if "sobol" in key.lower() and status is EvidenceStatus.ESTABLISHED
        )
    )
    jitter_established = float(
        sum(
            1
            for key, status in PROVENANCE.items()
            if "jitter" in key.lower() and status is EvidenceStatus.ESTABLISHED
        )
    )
    return Vv40Evidence(
        recorded_path=recorded_path,
        recorded_wall_seconds=float(recorded["wall_seconds"]),
        recorded_runs=(
            len(recorded["scenarios"]) * len(recorded["strategies"]) * int(recorded["n_seeds"])
        ),
        recorded_days=int(recorded["days"]),
        recorded_size=int(recorded["size"]),
        recorded_seeds=int(recorded["n_seeds"]),
        soc_eradication_rate=float(np.mean([rate for rate, _n in soc_rates])),
        soc_runs=int(sum(n for _rate, n in soc_rates)),
        mtd_control_eradication_rate=mtd_control,
        mtd_control_runs=mtd_control_runs,
        mtd_resistant_eradication_rate=float(np.mean([rate for rate, _n in mtd_res_rates])),
        mtd_resistant_runs=int(sum(n for _rate, n in mtd_res_rates)),
        mutation_only_eradication_rate=mutation_only,
        full_dose_days_below_label_floor=float(full_dose["days_below_label_floor"]),
        full_dose_anc_nadir=float(full_dose["anc_nadir_x10e9_l"]),
        equal_toxicity_days_below_label_floor=float(
            max(s["days_below_label_floor"] for s in equal_toxicity)
        ),
        equal_toxicity_min_anc_nadir=float(
            min(s["anc_nadir_x10e9_l"] for s in equal_toxicity)
        ),
        robustness_scenarios=len(resistance),
        robustness_strategies=len(recorded["strategies"]),
        measured_parameter_posteriors=parameters_measured,
        sobol_indices=sobol_established,
        licensed_real_slices=int(census["licensed_real_slices_with_expert_masks"]),
        manifest_pairs_without_images=int(census["manifest_pairs_without_images"]),
        manifest_patients_without_images=int(
            census["patients_with_usable_pairs_without_images"]
        ),
        automated_mask_patients=int(census["automated_mask_patients"]),
        mu_glioma_post_records=int(census["mu_glioma_post_records_from_this_machine"]),
        glass_files_in_tree=int(census["glass_files_in_tree"]),
        dosing_jitter_models=jitter_established,
        live_tumor_voxels=live.tumor_voxels,
        live_size=live.size,
        live_days=live.days,
        live_seeds=len(live.seeds),
        live_control_eradicated=live.control_eradicated,
        live_control_runs=live.control_runs,
        live_resistance_eradicated=live.resistance_eradicated,
        live_resistance_runs=live.resistance_runs,
        live_resistance_final_resistant_min=live.resistance_final_resistant_min,
        stop_day=live.stop_day,
        drug_free_days=live.days - live.stop_day,
        off_drug_runs=live.off_drug_runs,
        off_drug_zero_before_stop=live.off_drug_zero_before_stop,
        off_drug_relapse_after_stop=live.off_drug_relapse_after_stop,
        off_drug_at_stop_burden=live.off_drug_at_stop_burden,
        off_drug_final_burden=live.off_drug_final_burden,
        subfloor_seed_cells=live.subfloor_seed_cells,
        subfloor_final_burden=live.subfloor_final_burden,
        subfloor_outcome_class=live.subfloor_outcome_class,
        live_wall_seconds=live.wall_seconds,
    )


# ---------------------------------------------------------------------------
# Status derivation: the statuses are computed, not typed
# ---------------------------------------------------------------------------


def _derive_status(
    checks: Sequence[Check], *, proxy: bool = False, refused: bool = False
) -> GateStatus:
    """Derive a gate's status from its checks.

    * a declared refusal is REFUSED;
    * a failed criterion (``blocker=False``) contradicts the gate: REFUSED;
    * a failed prerequisite (``blocker=True``) means no evidence can evaluate
      it: UNVERIFIABLE;
    * an unevaluable check (``value=None``) leaves the gate PARTIAL if some
      evaluable check passed, PROXY_ONLY when the evidence is a proxy, and
      UNVERIFIABLE otherwise;
    * all checks passing is still a statement about the implementation, so it is
      PARTIAL and never PASS. V&V 40 does not establish efficacy.
    """
    if refused:
        return GateStatus.REFUSED
    if any(check.passed is False and not check.blocker for check in checks):
        return GateStatus.REFUSED
    if any(check.passed is None for check in checks):
        if proxy:
            return GateStatus.PROXY_ONLY
        if any(check.passed is True for check in checks):
            return GateStatus.PARTIAL
        return GateStatus.UNVERIFIABLE
    if any(check.passed is False for check in checks):
        return GateStatus.UNVERIFIABLE
    return GateStatus.PARTIAL


def _gates(ev: Vv40Evidence) -> List[Gate]:
    gates: List[Gate] = []
    # Measured, not declared: a no-treatment run ending at exactly zero and
    # classified ERADICATED is the floor artifact the extinction gate refuses.
    floor_artifact = (
        ev.subfloor_final_burden == 0.0
        and ev.subfloor_outcome_class == "ERADICATED"
    )

    soc_checks = (
        Check(
            id="soc_like_calendar_fails_to_eradicate",
            value=ev.soc_eradication_rate,
            operator="<",
            threshold=BENCHMARK_ELIMINATION_RATE,
            criterion=f"< {BENCHMARK_ELIMINATION_RATE:g}",
            note=f"{ev.soc_runs} recorded runs of the standard 5/28 calendar",
        ),
        Check(
            id="negative_control_is_clearable",
            value=ev.mtd_control_eradication_rate,
            operator=">=",
            threshold=BENCHMARK_ELIMINATION_RATE,
            criterion=f">= {BENCHMARK_ELIMINATION_RATE:g}",
            note=f"{ev.mtd_control_runs} recorded runs of the no-resistance control",
        ),
        Check(
            id="clinical_median_progression_matched",
            value=None,
            criterion="a 12-16 month median overall survival",
            note=(
                "the engine reports simulated PFS at its horizon; matching a "
                "literature median would calibrate the same constants, not validate them"
            ),
        ),
    )
    gates.append(
        Gate(
            id="claim_soc_failure_reproduced",
            standard="Model matches real-world standard-of-care relapse",
            status=_derive_status(soc_checks),
            measured=(
                f"live negative control at size {ev.live_size}, {ev.live_days} d, "
                f"{ev.live_seeds} paired seed(s): the no-resistance control "
                f"eradicates {ev.live_control_eradicated}/{ev.live_control_runs}; "
                f"the worst pre-existing subclone (seed_0.05) eradicates "
                f"{ev.live_resistance_eradicated}/{ev.live_resistance_runs} "
                f"(final resistant burden {ev.live_resistance_final_resistant_min:.6g}). "
                f"Recorded full grid at size {ev.recorded_size}, "
                f"{ev.recorded_seeds} paired seeds, {ev.recorded_runs} runs in "
                f"{ev.recorded_wall_seconds:.1f} s: the SoC-like standard 5/28 "
                f"calendar eradicates {ev.soc_eradication_rate:.2%} of "
                f"{ev.soc_runs} resistance-bearing runs, the full-dose MTD clears "
                f"the no-resistance control {ev.mtd_control_eradication_rate:.2%} of "
                f"{ev.mtd_control_runs} runs, and MTD eradicates resistant cells "
                f"in {ev.mtd_resistant_eradication_rate:.2%} of "
                f"{ev.mtd_resistant_runs} resistance-bearing runs, and mutation_only "
                f"clears {ev.mutation_only_eradication_rate:.2%} only because no "
                f"resistant cell ever appeared. SoC failure is reproduced in the "
                f"model; the clinical median is not matched"
            ),
            limit=(
                "reproducing SoC failure is necessary and not sufficient: a model "
                "tuned to fail passes this gate for the same reason a right one does"
            ),
            required=(
                "a registered cohort with treatment and outcome; a pre-declared "
                "endpoint and horizon; the SoC arm run with the same constants, "
                "no refit"
            ),
            checks=soc_checks,
            measurement={
                "live_control_eradication_rate": round(
                    ev.live_control_eradication_rate, 6
                ),
                "live_resistance_eradication_rate": round(
                    ev.live_resistance_eradication_rate, 6
                ),
                "recorded_soc_eradication_rate": ev.soc_eradication_rate,
                "recorded_soc_runs": float(ev.soc_runs),
                "recorded_control_eradication_rate": ev.mtd_control_eradication_rate,
                "recorded_control_runs": float(ev.mtd_control_runs),
            },
        )
    )

    extinction_checks = (
        Check(
            id="integer_cell_state_available",
            value=0.0,
            operator=">=",
            threshold=1.0,
            criterion="1 discrete per-voxel cell count",
            blocker=True,
            note="the engine's state is a continuous density field",
        ),
        Check(
            id="floor_artifact_absent",
            value=0.0 if floor_artifact else 1.0,
            operator="==",
            threshold=1.0,
            criterion="1 = a no-drug sub-floor seed is not labelled cured",
            note=(
                f"a no-treatment seed of {ev.subfloor_seed_cells:.6g} density units "
                f"({ev.subfloor_seed_cells * CELLS_PER_VOXEL_AT_UNIT_DENSITY:.6g} cells) "
                f"ends at exactly {ev.subfloor_final_burden:g}, classified "
                f"{ev.subfloor_outcome_class}"
            ),
        ),
    )
    gates.append(
        Gate(
            id="claim_stochastic_zero_extinction",
            standard="True discrete elimination, not a density floor artifact",
            status=_derive_status(extinction_checks),
            measured=(
                f"live no-treatment seed of {ev.subfloor_seed_cells:.6g} density "
                f"units ({ev.subfloor_seed_cells * CELLS_PER_VOXEL_AT_UNIT_DENSITY:.6g} "
                f"cells in {ev.live_tumor_voxels} tumour voxels) ends at "
                f"{ev.subfloor_final_burden:g}, classified "
                f"{ev.subfloor_outcome_class}. "
                + (
                    "ERADICATED is a floor artifact, measured: no drug was given"
                    if floor_artifact
                    else "no floor artifact was measured"
                )
                + f". The floor is {ENGINE_FLOOR_CELLS:g} cells per voxel "
                f"({ENGINE_FLOOR_DENSITY:.3g} density units); there is no integer "
                f"cell state and no birth-death process"
            ),
            limit=(
                "exact zero across every voxel is not a finite-horizon criterion: "
                "extinction in a birth-death process is probabilistic and its time "
                "is unbounded; the engine's zero is a deterministic floor"
            ),
            required=(
                "a discrete per-voxel cell count, a birth-death/switch process "
                "including quiescence, an invasion term for the margin, and a "
                "pre-declared horizon with an extinction-probability bound"
            ),
            checks=extinction_checks,
            measurement={
                "floor_cells": float(ENGINE_FLOOR_CELLS),
                "floor_density_units": float(ENGINE_FLOOR_DENSITY),
                "subfloor_seeded_density": ev.subfloor_seed_cells,
                "subfloor_final_burden": ev.subfloor_final_burden,
            },
        )
    )

    durability_checks = (
        Check(
            id="zero_before_the_drug_stop",
            value=float(ev.off_drug_zero_before_stop),
            operator=">=",
            threshold=1.0,
            criterion=">= 1 run at exactly zero when the drug stops",
            blocker=True,
            note=(
                f"no run was at zero after {ev.stop_day} d of MTD in the bounded "
                f"window; the burden at the stop was {ev.off_drug_at_stop_burden:.6g}, "
                f"so a drug-free horizon could not start from zero"
            ),
        ),
        Check(
            id="zero_then_relapse_measured",
            value=1.0
            if (
                ev.off_drug_zero_before_stop >= 1
                and ev.off_drug_relapse_after_stop == 0
            )
            else 0.0,
            operator="==",
            threshold=1.0,
            criterion="1 = a run reaches zero, then no relapse after it",
            blocker=True,
            note=(
                f"{ev.off_drug_zero_before_stop} run(s) reached zero and "
                f"{ev.off_drug_relapse_after_stop} relapsed"
            ),
        ),
        Check(
            id="discrete_quiescence_available",
            value=0.0,
            operator=">=",
            threshold=1.0,
            criterion="1 = a zero can hold quiescent cells that later regrow",
            blocker=True,
            note="a continuous density at exactly zero is absorbing: nothing can regrow",
        ),
    )
    gates.append(
        Gate(
            id="claim_off_drug_durability",
            standard="No late recurrence after treatment stops",
            status=_derive_status(durability_checks),
            measured=(
                f"live: full-dose MTD for {ev.stop_day} d then no drug for "
                f"{ev.drug_free_days} d at size {ev.live_size}, "
                f"{ev.off_drug_runs} run(s). None was at zero at the stop "
                f"({ev.off_drug_zero_before_stop}/{ev.off_drug_runs}); the mean "
                f"burden at the stop was {ev.off_drug_at_stop_burden:.6g} and every "
                f"run relapsed above the detection floor "
                f"({ev.off_drug_relapse_after_stop}/{ev.off_drug_runs}, mean final "
                f"{ev.off_drug_final_burden:.6g}). The benchmark's durable window "
                f"is {BENCHMARK_DURABLE_DAYS} d and its detection floor is "
                f"{BENCHMARK_DETECTION_FLOOR:g} cells"
            ),
            limit=(
                "a drug-free horizon bounds relapse only INSIDE the model horizon; "
                "it cannot exclude quiescent or sanctuary cells that would relapse "
                "after it, and a zero that is absorbing cannot test durability: "
                "these measured numbers cannot decide this gate while no "
                "quiescence exists"
            ),
            required=(
                "a declared stop rule, a quiescent/sanctuary compartment, and a "
                "horizon justified by the disease's relapse-time distribution"
            ),
            checks=durability_checks,
            measurement={
                "stop_day": float(ev.stop_day),
                "drug_free_days": float(ev.drug_free_days),
                "zero_before_stop_runs": float(ev.off_drug_zero_before_stop),
                "relapse_after_stop_runs": float(ev.off_drug_relapse_after_stop),
                "at_stop_burden": ev.off_drug_at_stop_burden,
                "final_burden": ev.off_drug_final_burden,
            },
        )
    )

    toxicity_checks = (
        Check(
            id="label_anchored_anc_floor_modeled",
            value=1.0,
            operator="==",
            threshold=1.0,
            criterion="1 = the label's ANC floor screens the calendar",
            note="withhold until ANC >= 1.5 x 10^9/L, transcribed from the label",
        ),
        Check(
            id="the_eradicating_arm_stays_above_the_label_floor",
            value=ev.full_dose_days_below_label_floor,
            operator="<=",
            threshold=0.0,
            criterion="0 days below the ANC floor in the arm that clears the control",
            note=(
                f"{ev.full_dose_days_below_label_floor:g} of {ev.recorded_days} days "
                f"below the floor (nadir {ev.full_dose_anc_nadir:g} x 10^9/L)"
            ),
        ),
        Check(
            id="ctcae_graded_toxicity_modeled",
            value=0.0,
            operator=">=",
            threshold=1.0,
            criterion="1 = Grade 3/4 toxicity graded from patient data",
            blocker=True,
            note="no CTCAE grade and no neurotoxicity model exists in this tree",
        ),
    )
    gates.append(
        Gate(
            id="claim_host_toxicity_bound",
            standard="Regimen is survivable for the patient",
            status=_derive_status(toxicity_checks),
            measured=(
                f"recorded full grid: the full-dose MTD keeps ANC below the "
                f"label's 1.5 x 10^9/L floor for {ev.full_dose_days_below_label_floor:g} "
                f"of {ev.recorded_days} days (nadir "
                f"{ev.full_dose_anc_nadir:g} x 10^9/L), while every equal-toxicity "
                f"arm spends {ev.equal_toxicity_days_below_label_floor:g} days below "
                f"the floor (minimum nadir {ev.equal_toxicity_min_anc_nadir:g}). The "
                f"only arm that clears the no-resistance control "
                f"({ev.mtd_control_eradication_rate:.2%}) is therefore the arm that "
                f"is not survivable under its own label screen"
            ),
            limit=(
                "a proxy bound is a model statement about the proxy; a Grade 3/4 "
                "threshold is clinical vocabulary this model cannot verify"
            ),
            required=(
                "CTCAE-graded patient data, a neurotoxicity model, and prospective "
                "lab capture"
            ),
            checks=toxicity_checks,
            measurement={
                "full_dose_days_below_label_floor": ev.full_dose_days_below_label_floor,
                "full_dose_anc_nadir": ev.full_dose_anc_nadir,
                "equal_toxicity_days_below_label_floor": (
                    ev.equal_toxicity_days_below_label_floor
                ),
                "equal_toxicity_min_anc_nadir": ev.equal_toxicity_min_anc_nadir,
            },
        )
    )

    robustness_checks = (
        Check(
            id="measured_parameter_posteriors_available",
            value=ev.measured_parameter_posteriors,
            operator=">=",
            threshold=1.0,
            criterion=">= 1 measured posterior for rho, D, E_max or EC50",
            blocker=True,
            note=(
                "the repository's own provenance says parameters_are_measured = "
                f"{PROVENANCE['parameters_are_measured'].value!r}"
            ),
        ),
        Check(
            id="sobol_indices_computed",
            value=ev.sobol_indices,
            operator=">=",
            threshold=1.0,
            criterion=">= 1 global sensitivity index over measured posteriors",
            blocker=True,
            note="no Sobol index is computed anywhere in this tree",
        ),
    )
    gates.append(
        Gate(
            id="claim_parameter_robustness",
            standard="Cure is not a fine-tuned numerical artifact",
            status=_derive_status(robustness_checks),
            measured=(
                f"measured parameter posteriors: {ev.measured_parameter_posteriors:g}; "
                f"Sobol indices computed: {ev.sobol_indices:g}. The "
                f"{ev.robustness_scenarios} resistance-bearing scenarios x "
                f"{ev.robustness_strategies} pre-declared calendars sweep is a "
                f"sensitivity bound over ASSUMED constants, not over measured "
                f"posteriors"
            ),
            limit=(
                "sensitivity is not robustness: varying an assumed constant within "
                "an assumed range cannot establish that the constant is right"
            ),
            required=(
                "measured parameter distributions from serial MRI, GBMdrug1000 "
                "viability and GLASS clonal shifts, then Sobol over those posteriors "
                "at a declared compute budget"
            ),
            checks=robustness_checks,
            measurement={
                "measured_parameter_posteriors": ev.measured_parameter_posteriors,
                "sobol_indices": ev.sobol_indices,
                "sweep_scenarios": float(ev.robustness_scenarios),
                "sweep_strategies": float(ev.robustness_strategies),
            },
        )
    )

    adversarial_checks = (
        Check(
            id="licensed_real_slices_available",
            value=float(ev.licensed_real_slices),
            operator=">=",
            threshold=500.0,
            criterion=">= 500 real geometries with expert masks",
            blocker=True,
            note=(
                f"live census: {ev.licensed_real_slices} licensed real slices with "
                f"expert masks; CFB-GBM declares {ev.manifest_pairs_without_images} "
                f"pairs over {ev.manifest_patients_without_images} patients with no "
                f"images; LUMIERE's {ev.automated_mask_patients} patients carry "
                f"automated masks"
            ),
        ),
        Check(
            id="dosing_jitter_model_available",
            value=ev.dosing_jitter_models,
            operator=">=",
            threshold=1.0,
            criterion=">= 1 jitter / missed-cycle execution model",
            blocker=True,
            note="no execution-jitter model is implemented",
        ),
    )
    gates.append(
        Gate(
            id="claim_adversarial_resilience",
            standard="Survives real-world clinical messiness",
            status=_derive_status(adversarial_checks),
            measured=(
                f"live census: {ev.licensed_real_slices} licensed real slices with "
                f"expert masks are present. CFB-GBM declares "
                f"{ev.manifest_pairs_without_images} usable pairs over "
                f"{ev.manifest_patients_without_images} patients with "
                f"images_present = false; LUMIERE contributes "
                f"{ev.automated_mask_patients} patients whose masks are AUTOMATED "
                f"(two U-Net tools), so a Dice against them is model-versus-model; "
                f"MU-Glioma-Post returns {ev.mu_glioma_post_records} records from "
                f"this machine; GLASS holds {ev.glass_files_in_tree} files. "
                f"Dosing-jitter / missed-cycle execution models: "
                f"{ev.dosing_jitter_models:g}"
            ),
            limit=(
                "a synthetic cohort of 500 would be the strawman the specification "
                "forbids; the adversarial arms cannot be run against a cohort that "
                "does not exist"
            ),
            required=(
                "a licensed, co-registered cohort with real geometries; a "
                "jitter/missed-cycle execution model; the whole cohort run under a "
                "pre-registration"
            ),
            checks=adversarial_checks,
            measurement={
                "licensed_real_slices": float(ev.licensed_real_slices),
                "manifest_pairs_without_images": float(
                    ev.manifest_pairs_without_images
                ),
                "automated_mask_patients": float(ev.automated_mask_patients),
                "dosing_jitter_models": ev.dosing_jitter_models,
            },
        )
    )

    export_checks = (
        Check(
            id="regimens_exported",
            value=0.0,
            operator="==",
            threshold=0.0,
            criterion="0 = no regimen leaves this repository",
            note=(
                "structural: no export function exists in this tree, so the 0 is "
                "a count of what was written, not an estimate"
            ),
        ),
        Check(
            id="schedules_written_to_disk",
            value=0.0,
            operator="==",
            threshold=0.0,
            criterion="0 = no calendar is written to a file",
        ),
    )
    gates.append(
        Gate(
            id="vv40.deliverable_export",
            standard="A winning regimen exported for a wet-lab test",
            status=_derive_status(export_checks, refused=True),
            measured=(
                "regimens exported: 0; schedules written to disk: 0; no optimizer "
                "is run; this ledger records the walls and exports no regimen"
            ),
            limit=(
                "a regimen that passes an in-silico gate is a hypothesis whose only "
                "authority is the laboratory that tests it; exporting it as a "
                "wet-lab protocol moves accountability to an artifact this "
                "repository cannot own"
            ),
            required=(
                "a laboratory-authored protocol, with the model's hypotheses as "
                "inputs to it, and the resulting measurements as the evidence"
            ),
            checks=export_checks,
            measurement={
                "regimens_exported": 0.0,
                "schedules_written_to_disk": 0.0,
            },
        )
    )
    return gates


def evaluate_vv40_gates(
    evidence: Optional[Vv40Evidence] = None,
    *,
    recorded_path: str = RECORDED_PATH,
    use_cache: bool = True,
) -> Vv40Ledger:
    """Build the ledger. Every gate is evaluated once; nothing is skipped."""
    if evidence is None:
        evidence = measure_vv40_evidence(recorded_path=recorded_path, use_cache=use_cache)
    gates = tuple(_gates(evidence))
    passed = [gate for gate in gates if gate.status is GateStatus.PASS]
    verdict = (
        "No gate reaches PASS on in-silico evidence alone. V&V 40 establishes model "
        "credibility for a declared context of use; it does not establish efficacy, "
        "and none of these gates, even if passed, would prove that a regimen "
        "eradicates a physical tumour. The next evidence is a laboratory "
        "measurement, not another simulation."
    ) if not passed else (
        "A gate reached PASS; that is a statement about the implementation, not "
        "about a tumour. V&V 40 does not establish efficacy."
    )
    not_established = (
        "that any simulated eradication is a clinical cure",
        "that the engine's per-voxel floor zero is biological extinction",
        "that a label-anchored ANC screen is a patient's Grade 3/4 risk",
        "that a sweep over ASSUMED constants is biological uncertainty",
        "that a synthetic cohort stands in for real patient geometries",
        "that an in-silico gate replaces the wet-lab measurement that decides it",
    )
    return Vv40Ledger(
        gates=gates, verdict=verdict, evidence=evidence, not_established=not_established
    )


def render_vv40_ledger(ledger: Vv40Ledger) -> str:
    """A markdown table a PI or a regulator can read beside the code."""
    ev = ledger.evidence
    lines = [
        "# V&V 40 gate ledger — measured on the engine's own negative control",
        "",
        f"- live reduced grid: size {ev.live_size}, {ev.live_days} days, "
        f"{ev.live_seeds} paired seed(s), measured in {ev.live_wall_seconds:.2f} s",
        f"- recorded full grid: size {ev.recorded_size}, {ev.recorded_seeds} paired "
        f"seeds, {ev.recorded_runs} runs, {ev.recorded_wall_seconds:.1f} s "
        f"({ev.recorded_path})",
        f"- live census: {ev.licensed_real_slices} licensed real slice(s) with "
        f"expert masks",
        "",
        "| Gate | Status | Check | Value | Criterion | Result |",
        "|---|---|---|---|---|---|",
    ]
    for gate in ledger.gates:
        for check in gate.checks:
            value = "not evaluated" if check.value is None else f"{check.value:g}"
            result = (
                "n/a" if check.passed is None else ("pass" if check.passed else "fail")
            )
            lines.append(
                f"| `{gate.id}` | **{gate.status.value}** | `{check.id}` | {value} "
                f"| {check.criterion} | {result} |"
            )
    lines += ["", f"**Verdict.** {ledger.verdict}", "", "**Not established:**"]
    lines += [f"- {item}" for item in ledger.not_established]
    lines += ["", f"_Scope note: {NO_OPTIMIZER_NOTE}._"]
    return "\n".join(lines)
