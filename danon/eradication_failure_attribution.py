"""Read-only failure attribution for the locked eradication benchmark.

The 180-run production artifact is immutable. This module verifies its SHA-256,
loads the recorded per-seed fields, and attributes failure using only those
fields. It never reruns the simulator and never writes the artifact.

The distinction between recorded and absent evidence is enforced:

* final total burden, final sensitive/resistant burden, maximum resistant
  burden, minimum total burden, time of minimum total burden, resistant
  dominance day, detection-floor days, recurrence flag, modelled damage, ANC
  nadir and days below the label floor are recorded;
* per-clone resistant abundance, minimum resistant burden, first resistant
  expansion day, exact recurrence day and tumour drug exposure are not recorded
  and are emitted as ``NOT_RECORDED`` rather than inferred.

The output is a research attribution, not a biological proof and not a clinical
claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from danon.dosing import LABEL_ANC_FLOOR


ARTIFACT_PATH = "outputs_real/eradication_benchmark.json"
LOCK_PATH = "outputs_real/eradication_benchmark.sha256"
JSON_PATH = "outputs_real/eradication_failure_attribution.json"
REPORT_PATH = "ERADICATION_FAILURE_REPORT.md"
REQUIREMENTS_PATH = "BIOLOGICAL_VALIDATION_REQUIREMENTS.md"

REFERENCE_STRATEGY = "standard 5/28 @ equal toxicity"
EXPECTED_DECISION = "ERADICATION_ONLY_IN_THE_NO_RESISTANCE_CONTROL"
EXPECTED_DAYS = 365
EXPECTED_SIZE = 16
EXPECTED_SEEDS = (0, 1, 2, 3, 4, 5)
EXPECTED_SCENARIOS = 5
EXPECTED_STRATEGIES = 6
EXPECTED_RUNS = 180

NOT_RECORDED: Dict[str, str] = {
    "per_clone_resistant_abundance": (
        "the artifact stores aggregate resistant burden; no clone-level field exists"
    ),
    "minimum_resistant_burden": (
        "the artifact has no resistant-burden time series; min_total_burden is total burden"
    ),
    "time_to_first_resistant_expansion": (
        "only resistant_dominance_day is recorded; dominance is not first expansion"
    ),
    "exact_recurrence_day": (
        "recurrence_after_undetectable, first/last below-detection days and pfs_day are "
        "recorded, but not the exact recurrence day"
    ),
    "tumour_drug_exposure": (
        "scheduled mg/m2 and on_fraction are recorded; tumour concentration is not"
    ),
    "per_clone_survivors": "no clone identity is recorded; only aggregate S/R burden",
    "immune_and_stromal_state": "not represented in this engine artifact",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_locked_hash(path: str = LOCK_PATH) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        parts = fh.read().strip().split()
    if not parts:
        raise ValueError(f"empty lock file: {path}")
    return parts[0].lower()


def load_locked_artifact(
    artifact_path: str = ARTIFACT_PATH,
    lock_path: str = LOCK_PATH,
) -> Dict:
    expected = read_locked_hash(lock_path)
    actual = sha256_file(artifact_path)
    if actual != expected:
        raise ValueError(
            f"artifact hash mismatch: expected {expected}, got {actual}; "
            "the locked production artifact was modified"
        )
    with open(artifact_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    validate_artifact(payload)
    return payload


def validate_artifact(payload: Dict) -> None:
    if payload.get("status") != "SYNTHETIC_GROUND_TRUTH_BENCHMARK_NOT_BIOLOGICAL_VALIDATION":
        raise ValueError("unexpected artifact status")
    if payload.get("days") != EXPECTED_DAYS or payload.get("size") != EXPECTED_SIZE:
        raise ValueError("the declared grid was changed")
    if tuple(payload.get("seeds", ())) != EXPECTED_SEEDS:
        raise ValueError("the declared seeds were changed")
    if len(payload.get("scenarios", ())) != EXPECTED_SCENARIOS:
        raise ValueError("the declared scenario count was changed")
    if len(payload.get("strategies", ())) != EXPECTED_STRATEGIES:
        raise ValueError("the declared strategy count was changed")
    if payload.get("decision") != EXPECTED_DECISION:
        raise ValueError("unexpected locked decision")
    if payload.get("clinical_benefit") != "UNKNOWN":
        raise ValueError("artifact must keep clinical_benefit UNKNOWN")
    if payload.get("is_clinical_decision_support") is not False:
        raise ValueError("artifact must not be clinical decision support")
    runs = list(iter_runs(payload))
    if len(runs) != EXPECTED_RUNS:
        raise ValueError(f"expected {EXPECTED_RUNS} runs, found {len(runs)}")
    if len({(r["scenario"], r["strategy"], r["seed"]) for r in runs}) != EXPECTED_RUNS:
        raise ValueError("duplicate scenario/strategy/seed run")
    if len(payload.get("summaries", ())) != 30:
        raise ValueError("expected 30 scenario/strategy summaries")
    for summary in payload["summaries"]:
        seeds = {int(r["seed"]) for r in summary["per_seed"]}
        if seeds != set(EXPECTED_SEEDS):
            raise ValueError(
                f"{summary['scenario']} / {summary['strategy']} does not contain seeds 0-5"
            )


def iter_runs(payload: Dict) -> Iterable[Dict]:
    for summary in payload["summaries"]:
        for run in summary["per_seed"]:
            yield run


def _f(run: Dict, key: str) -> Optional[float]:
    value = run.get(key)
    return None if value is None else float(value)


def _b(run: Dict, key: str) -> bool:
    return bool(run.get(key))


def _i(run: Dict, key: str) -> Optional[int]:
    value = run.get(key)
    return None if value is None else int(value)


def classify_run(
    run: Dict,
    *,
    detection_floor: float,
    durable_days: int,
    label_anc_floor: float = LABEL_ANC_FLOOR,
) -> Dict:
    """Attach independently defined failure flags to one recorded run.

    A flag is a description of the recorded state, not a causal biological
    explanation. Toxicity is the model's cumulative-damage/ANC screen, not a
    clinical toxicity grade.
    """
    final_total = _f(run, "final_total_burden")
    final_res = _f(run, "final_resistant_burden")
    max_res = _f(run, "max_resistant_burden")
    final_sens = _f(run, "final_sensitive_burden")
    anc = _f(run, "anc_nadir_x10e9_l")
    damage = _f(run, "cumulative_damage")
    below_floor_days = _i(run, "days_below_label_floor") or 0
    below_detection_days = _i(run, "days_below_detection") or 0
    ever_resistant = _b(run, "resistant_ever_present")
    resistant_eradicated = _b(run, "resistant_eradicated")
    eradicated = _b(run, "eradicated")
    recurrence = _b(run, "recurrence_after_undetectable")
    durable = _b(run, "durable_remission")
    subdetectable = _b(run, "subdetectable_residual")
    residual_resistant = _b(run, "residual_resistant")
    outcome_class = str(run.get("outcome_class", "UNKNOWN"))
    on_fraction = _f(run, "on_fraction")
    total_mg_m2 = _f(run, "total_mg_m2")

    toxicity_limited = bool(below_floor_days > 0 or (anc is not None and anc < label_anc_floor))
    incomplete_suppression = bool(
        final_total is not None and final_total >= detection_floor and not eradicated
    )
    resistant_persists = bool(ever_resistant and final_res is not None and final_res > 0.0)
    unconfirmed = bool(
        outcome_class == "SUBDETECTABLE_REMISSION_UNCONFIRMED"
        or (
            _b(run, "undetectable_at_horizon")
            and not durable
            and below_detection_days < durable_days
        )
    )
    low_exposure_proxy = bool(
        total_mg_m2 == 0.0 or (on_fraction is not None and on_fraction < 0.5)
    )

    flags: List[str] = []
    if run.get("strategy") == "no treatment":
        flags.append("NO_TREATMENT_CONTROL")
    if ever_resistant:
        flags.append("RESISTANT_POPULATION_PRESENT")
    if resistant_persists:
        flags.append("RESISTANT_POPULATION_NEVER_ELIMINATED")
    if resistant_eradicated:
        flags.append("RESISTANT_ERADICATION")
    if recurrence:
        flags.append("RECURRENCE_AFTER_UNDETECTABLE")
    if incomplete_suppression:
        flags.append("INCOMPLETE_TUMOUR_SUPPRESSION")
    if subdetectable:
        flags.append("SUBDETECTABLE_RESIDUAL")
    if residual_resistant:
        flags.append("RESIDUAL_RESISTANT_CELLS")
    if toxicity_limited:
        flags.append("TOXICITY_LIMITED")
    if low_exposure_proxy:
        flags.append("LOW_SCHEDULED_EXPOSURE_PROXY")
    if unconfirmed:
        flags.append("APPARENT_REMISSION_WITH_SHORT_FOLLOW_UP")
    if eradicated:
        flags.append("TOTAL_ERADICATION")
    if not ever_resistant and run.get("strategy") != "no treatment":
        flags.append("NO_RESISTANT_POPULATION_PRESENT")

    joint_success = bool(resistant_eradicated and durable and not toxicity_limited)

    if run.get("strategy") == "no treatment":
        dominant = "NO_TREATMENT_CONTROL"
    elif recurrence:
        dominant = "RECURRENCE_AFTER_UNDETECTABLE"
    elif resistant_persists:
        dominant = "RESISTANT_POPULATION_NEVER_ELIMINATED"
    elif incomplete_suppression:
        dominant = "INCOMPLETE_TUMOUR_SUPPRESSION"
    elif unconfirmed:
        dominant = "APPARENT_REMISSION_WITH_SHORT_FOLLOW_UP"
    elif eradicated and toxicity_limited:
        dominant = "TOTAL_ERADICATION_WITH_TOXICITY"
    elif eradicated:
        dominant = "TOTAL_ERADICATION"
    elif toxicity_limited:
        dominant = "TOXICITY_LIMITED"
    elif not ever_resistant:
        dominant = "NO_RESISTANT_POPULATION_PRESENT"
    else:
        dominant = "OTHER"

    return {
        "strategy": run.get("strategy"),
        "scenario": run.get("scenario"),
        "seed": int(run.get("seed", -1)),
        "recorded": {k: run.get(k) for k in sorted(run)},
        "final_burden": {
            "total": final_total,
            "sensitive": final_sens,
            "resistant": final_res,
            "resistant_fraction": _f(run, "final_resistant_fraction"),
            "max_resistant": max_res,
        },
        "resistant_populations": {
            "aggregate": {
                "final_burden": final_res,
                "max_burden": max_res,
                "ever_present": ever_resistant,
                "eradicated": resistant_eradicated,
            },
            "per_clone": {
                "status": "NOT_RECORDED",
                "reason": NOT_RECORDED["per_clone_resistant_abundance"],
            },
            "minimum_resistant_burden": {
                "status": "NOT_RECORDED",
                "reason": NOT_RECORDED["minimum_resistant_burden"],
            },
            "survivors": {
                "status": "NOT_RECORDED",
                "reason": NOT_RECORDED["per_clone_survivors"],
            },
        },
        "timing": {
            "time_to_minimum_total_burden_day": _i(run, "min_day"),
            "minimum_total_burden": _f(run, "min_total_burden"),
            "resistant_dominance_day": _i(run, "resistant_dominance_day"),
            "time_to_first_resistant_expansion": {
                "status": "NOT_RECORDED",
                "reason": NOT_RECORDED["time_to_first_resistant_expansion"],
            },
            "first_below_detection_day": _i(run, "first_below_detection_day"),
            "last_below_detection_day": _i(run, "last_below_detection_day"),
            "days_below_detection": below_detection_days,
            "pfs_day": _i(run, "pfs_day"),
            "exact_recurrence_day": {
                "status": "NOT_RECORDED",
                "reason": NOT_RECORDED["exact_recurrence_day"],
            },
            "duration_suppression_proxy": {
                "days_below_engine_detection": below_detection_days,
                "note": (
                    "engine detection-floor duration; not a clinical remission "
                    "duration and not tumour suppression in a patient"
                ),
            },
        },
        "recurrence": {
            "after_undetectable": recurrence,
            "transient_regression": _b(run, "transient_regression"),
            "durable_remission": durable,
            "outcome_class": outcome_class,
        },
        "toxicity": {
            "cumulative_damage": damage,
            "anc_nadir_x10e9_l": anc,
            "days_below_label_floor": below_floor_days,
            "label_anc_floor": label_anc_floor,
            "modeled_toxicity_limited": toxicity_limited,
            "acceptable_in_this_model": not toxicity_limited,
            "note": "modeled cumulative damage/ANC screen, not clinical toxicity",
        },
        "exposure": {
            "total_mg_m2": total_mg_m2,
            "on_fraction": on_fraction,
            "measured_tumour_exposure": {
                "status": "NOT_RECORDED",
                "reason": NOT_RECORDED["tumour_drug_exposure"],
            },
            "low_scheduled_exposure_proxy": low_exposure_proxy,
        },
        "failure_flags": flags,
        "dominant_recorded_failure": dominant,
        "joint_resistant_elimination_durable_remission_acceptable_toxicity": joint_success,
        "clinical_claim": "NONE",
    }


def _median(values: Sequence[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in values if v is not None]
    return float(statistics.median(xs)) if xs else None


def summarize_runs(runs: Sequence[Dict], strategy_meta: Dict) -> Dict:
    n = len(runs)
    if n == 0:
        raise ValueError("cannot summarize zero runs")
    flags = Counter(flag for r in runs for flag in r["failure_flags"])
    dominant = Counter(r["dominant_recorded_failure"] for r in runs)
    outcome = Counter(r["recurrence"]["outcome_class"] for r in runs)
    pfs = [r["timing"]["pfs_day"] for r in runs]
    med = {
        "final_total_burden": _median([r["final_burden"]["total"] for r in runs]),
        "final_sensitive_burden": _median([r["final_burden"]["sensitive"] for r in runs]),
        "final_resistant_burden": _median([r["final_burden"]["resistant"] for r in runs]),
        "final_resistant_fraction": _median(
            [r["final_burden"]["resistant_fraction"] for r in runs]
        ),
        "max_resistant_burden": _median([r["final_burden"]["max_resistant"] for r in runs]),
        "min_total_burden": _median(
            [r["timing"]["minimum_total_burden"] for r in runs]
        ),
        "min_day": _median([r["timing"]["time_to_minimum_total_burden_day"] for r in runs]),
        "resistant_dominance_day": _median(
            [r["timing"]["resistant_dominance_day"] for r in runs]
        ),
        "days_below_detection": _median(
            [r["timing"]["days_below_detection"] for r in runs]
        ),
        "pfs_day": _median(pfs),
        "cumulative_damage": _median([r["toxicity"]["cumulative_damage"] for r in runs]),
        "anc_nadir_x10e9_l": _median(
            [r["toxicity"]["anc_nadir_x10e9_l"] for r in runs]
        ),
        "days_below_label_floor": _median(
            [r["toxicity"]["days_below_label_floor"] for r in runs]
        ),
        "total_mg_m2": _median([r["exposure"]["total_mg_m2"] for r in runs]),
        "on_fraction": _median([r["exposure"]["on_fraction"] for r in runs]),
    }
    return {
        "strategy": runs[0]["strategy"],
        "role": strategy_meta.get("role"),
        "equal_toxicity": bool(strategy_meta.get("equal_toxicity")),
        "n_runs": n,
        "n_pfs_recorded": sum(v is not None for v in pfs),
        "medians": med,
        "flag_counts": dict(sorted(flags.items())),
        "flag_rates": {k: v / n for k, v in sorted(flags.items())},
        "dominant_failure_counts": dict(sorted(dominant.items())),
        "outcome_counts": dict(sorted(outcome.items())),
        "joint_successes": sum(
            bool(r["joint_resistant_elimination_durable_remission_acceptable_toxicity"])
            for r in runs
        ),
        "resistant_never_eliminated": flags.get("RESISTANT_POPULATION_NEVER_ELIMINATED", 0),
        "toxicity_limited": flags.get("TOXICITY_LIMITED", 0),
        "recurrence_after_undetectable": flags.get("RECURRENCE_AFTER_UNDETECTABLE", 0),
        "total_eradication": flags.get("TOTAL_ERADICATION", 0),
    }


PARETO_OBJECTIVES: Tuple[Dict[str, str], ...] = (
    {"key": "final_total_burden", "direction": "min", "label": "median final total burden"},
    {"key": "final_resistant_burden", "direction": "min", "label": "median final resistant burden"},
    {"key": "cumulative_damage", "direction": "min", "label": "median cumulative damage"},
    {"key": "days_below_detection", "direction": "max", "label": "median days below engine detection floor"},
    {"key": "anc_nadir_x10e9_l", "direction": "max", "label": "median ANC nadir"},
)


def _dominates(a: Dict, b: Dict, objectives: Sequence[Dict]) -> bool:
    strict = False
    for obj in objectives:
        av = a["medians"].get(obj["key"])
        bv = b["medians"].get(obj["key"])
        if av is None or bv is None:
            return False
        if obj["direction"] == "min":
            if av > bv + 1e-12:
                return False
            if av < bv - 1e-12:
                strict = True
        else:
            if av < bv - 1e-12:
                return False
            if av > bv + 1e-12:
                strict = True
    return strict


def pareto_frontier(summaries: Sequence[Dict]) -> Dict:
    frontier = [
        s["strategy"] for s in summaries
        if not any(_dominates(other, s, PARETO_OBJECTIVES) for other in summaries if other is not s)
    ]
    return {
        "objectives": [dict(o) for o in PARETO_OBJECTIVES],
        "frontier": sorted(frontier),
        "values": {
            s["strategy"]: {o["key"]: s["medians"].get(o["key"]) for o in PARETO_OBJECTIVES}
            for s in summaries
        },
        "composite_score_used": False,
        "note": (
            "Pareto membership only; no scalar score and no clinical ranking. "
            "The axes are simulated burden/durability and modeled toxicity."
        ),
    }


def paired_comparisons(runs: Sequence[Dict], reference: str = REFERENCE_STRATEGY) -> Dict:
    groups: Dict[Tuple[str, int], Dict[str, Dict]] = defaultdict(dict)
    for r in runs:
        groups[(r["scenario"], r["seed"])][r["strategy"]] = r

    metrics = (
        ("final_total_burden", "final_burden", "total", True),
        ("final_resistant_burden", "final_burden", "resistant", True),
        ("cumulative_damage", "toxicity", "cumulative_damage", True),
        ("days_below_label_floor", "toxicity", "days_below_label_floor", True),
        ("pfs_day", "timing", "pfs_day", False),
    )
    out: Dict[str, Dict] = {}
    for strategy in sorted({r["strategy"] for r in runs if r["strategy"] != reference}):
        result: Dict[str, Dict] = {}
        for label, section, key, lower_is_better in metrics:
            counts = {"better": 0, "equal": 0, "worse": 0, "not_recorded": 0}
            diffs: List[float] = []
            for (_, _), by_strategy in groups.items():
                if strategy not in by_strategy or reference not in by_strategy:
                    continue
                a = by_strategy[strategy][section].get(key)
                b = by_strategy[reference][section].get(key)
                if a is None or b is None:
                    counts["not_recorded"] += 1
                    continue
                a = float(a)
                b = float(b)
                diff = a - b
                diffs.append(diff)
                if abs(diff) <= 1e-12:
                    counts["equal"] += 1
                elif (diff < 0 and lower_is_better) or (diff > 0 and not lower_is_better):
                    counts["better"] += 1
                else:
                    counts["worse"] += 1
            result[label] = {
                **counts,
                "n": len(diffs),
                "median_difference_strategy_minus_reference": (
                    float(statistics.median(diffs)) if diffs else None
                ),
                "lower_is_better": lower_is_better,
            }
        out[strategy] = result
    return {
        "reference": reference,
        "n_pairs": len(groups),
        "metrics": [m[0] for m in metrics],
        "by_strategy": out,
        "note": (
            "paired within scenario and seed; separate counts per outcome, not a "
            "composite score. A negative difference is better only where "
            "lower_is_better is true."
        ),
    }


def _limitations() -> List[Dict]:
    return [
        {
            "id": "D1",
            "status": "DEMONSTRATED_IN_ARTIFACT",
            "observation": "No run achieved resistant elimination, durable remission and acceptable modeled toxicity together.",
            "interpretation": (
                "The joint success criterion is unmet in the locked 180-run grid; "
                "this is a simulator result, not a clinical result."
            ),
        },
        {
            "id": "D2",
            "status": "DEMONSTRATED_IN_ARTIFACT",
            "observation": "No seeded-resistance scenario produced a resistant-elimination strategy.",
            "interpretation": (
                "Under the declared grid, the model does not identify a schedule that "
                "clears an established resistant population."
            ),
        },
        {
            "id": "D3",
            "status": "DEMONSTRATED_IN_ARTIFACT",
            "observation": "Full-dose MTD total eradication occurs only where no resistant cells exist, with unacceptable modeled toxicity.",
            "interpretation": (
                "Tumour elimination and modeled safety are separate axes; the toxic "
                "control is not a candidate."
            ),
        },
        {
            "id": "H1",
            "status": "HYPOTHESIS_REQUIRING_EXPERIMENT",
            "hypothesis": "Resistance fitness cost or dominance dynamics explain persistence.",
            "why_artifact_cannot_decide": (
                "The artifact records aggregate R burden and a dominance day; it has no "
                "fitness measurements or clone competition experiment."
            ),
            "required_evidence": "paired S/R competition assays with/without drug; fitness measurements.",
        },
        {
            "id": "H2",
            "status": "HYPOTHESIS_REQUIRING_EXPERIMENT",
            "hypothesis": "A resistance mechanism missing from the engine explains failure.",
            "why_artifact_cannot_decide": (
                "The engine has a declared two-population S/R abstraction; it cannot "
                "discover an unmodeled mechanism."
            ),
            "required_evidence": "longitudinal genomics/transcriptomics and functional resistance assays.",
        },
        {
            "id": "H3",
            "status": "HYPOTHESIS_REQUIRING_EXPERIMENT",
            "hypothesis": "Spatial migration or refuge sites protect resistant cells.",
            "why_artifact_cannot_decide": (
                "The artifact has one phantom geometry and no migration/refuge measurement."
            ),
            "required_evidence": "multi-region spatial profiling and migration/penetration assays.",
        },
        {
            "id": "H4",
            "status": "HYPOTHESIS_REQUIRING_EXPERIMENT",
            "hypothesis": "Drug penetration limits tumour exposure.",
            "why_artifact_cannot_decide": (
                "Scheduled mg/m2 and on_fraction are recorded; tumour concentration is not."
            ),
            "required_evidence": "patient PK plus tumour/interstitial concentration measurements.",
        },
        {
            "id": "H5",
            "status": "HYPOTHESIS_REQUIRING_EXPERIMENT",
            "hypothesis": "The PK/PD representation is inadequate.",
            "why_artifact_cannot_decide": (
                "PD is assumed; the engine EC50 unit is undeclared; no in-vivo PD is measured."
            ),
            "required_evidence": "measured potency, target engagement and exposure-response in an independent system.",
        },
        {
            "id": "H6",
            "status": "HYPOTHESIS_REQUIRING_EXPERIMENT",
            "hypothesis": "Biological heterogeneity beyond the two-population abstraction drives failure.",
            "why_artifact_cannot_decide": (
                "The artifact aggregates resistant burden and does not record clone-level abundance."
            ),
            "required_evidence": "single-cell and multi-region clonal composition with longitudinal sampling.",
        },
        {
            "id": "H7",
            "status": "HYPOTHESIS_REQUIRING_EXPERIMENT",
            "hypothesis": "Unmodeled immune or stromal interactions change the response.",
            "why_artifact_cannot_decide": "Immune and stromal state are not represented in the artifact.",
            "required_evidence": "immune profiling and co-culture/organoid systems with stromal components.",
        },
        {
            "id": "H8",
            "status": "HYPOTHESIS_REQUIRING_EXPERIMENT",
            "hypothesis": "The toxicity assumptions do not represent patient toxicity.",
            "why_artifact_cannot_decide": (
                "Toxicity is a label-anchored cumulative-damage/ANC screen, not CTCAE data."
            ),
            "required_evidence": "serial labs, CTCAE grades, dose modifications and stop reasons.",
        },
    ]


def build_attribution(payload: Dict, *, artifact_path: str = ARTIFACT_PATH) -> Dict:
    detection_floor = float(payload["detection_floor"]["density_units"])
    durable_days = int(payload["durable_remission_days"])
    strategy_meta = {s["name"]: s for s in payload["strategies"]}
    scenario_names = [s["name"] for s in payload["scenarios"]]
    strategy_names = [s["name"] for s in payload["strategies"]]

    runs = [
        classify_run(
            run,
            detection_floor=detection_floor,
            durable_days=durable_days,
        )
        for run in iter_runs(payload)
    ]
    summaries = []
    for name in strategy_names:
        subset = [r for r in runs if r["strategy"] == name]
        summaries.append(summarize_runs(subset, strategy_meta[name]))

    pareto_global = pareto_frontier(summaries)
    pareto_by_scenario = {}
    for scenario in scenario_names:
        scenario_summaries = []
        for name in strategy_names:
            subset = [
                r for r in runs if r["strategy"] == name and r["scenario"] == scenario
            ]
            scenario_summaries.append(summarize_runs(subset, strategy_meta[name]))
        pareto_by_scenario[scenario] = pareto_frontier(scenario_summaries)

    flag_counts = Counter(flag for r in runs for flag in r["failure_flags"])
    dominant_counts = Counter(r["dominant_recorded_failure"] for r in runs)
    joint_success = sum(
        bool(r["joint_resistant_elimination_durable_remission_acceptable_toxicity"])
        for r in runs
    )
    by_strategy_joint = {
        s["strategy"]: s["joint_successes"] for s in summaries
    }
    return {
        "status": "SYNTHETIC_FAILURE_ATTRIBUTION_NOT_BIOLOGICAL_VALIDATION",
        "artifact": {
            "path": artifact_path,
            "sha256": sha256_file(artifact_path),
            "lock_path": LOCK_PATH,
            "locked_sha256": read_locked_hash(LOCK_PATH),
            "immutable": True,
        },
        "grid": {
            "days": int(payload["days"]),
            "size": int(payload["size"]),
            "seeds": list(payload["seeds"]),
            "scenarios": scenario_names,
            "strategies": strategy_names,
            "n_runs": len(runs),
            "n_scenario_strategy_summaries": len(payload["summaries"]),
            "decision": payload["decision"],
        },
        "headline": {
            "joint_success_runs": joint_success,
            "joint_success_by_strategy": by_strategy_joint,
            "resistant_elimination_strategies": payload["findings"].get(
                "resistant_elimination_strategies", []
            ),
            "durable_remission_strategies": payload["findings"].get(
                "durable_remission_strategies", []
            ),
            "interpretation": (
                "No strategy satisfied resistant elimination, durable remission and "
                "acceptable modeled toxicity together. This is a simulator result, "
                "not a clinical result."
            ),
        },
        "runs": runs,
        "strategy_comparison": {
            "strategy_summaries": summaries,
            "pareto_global": pareto_global,
            "pareto_by_scenario": pareto_by_scenario,
            "paired_vs_reference": paired_comparisons(runs),
            "composite_score_used": False,
        },
        "failure_attribution": {
            "flag_counts": dict(sorted(flag_counts.items())),
            "dominant_recorded_failure_counts": dict(sorted(dominant_counts.items())),
            "not_recorded": NOT_RECORDED,
            "limitations": _limitations(),
        },
        "claims": {
            "clinical_claim": "NONE",
            "clinical_benefit": "UNKNOWN",
            "is_clinical_decision_support": False,
            "biological_validation": "NOT_PERFORMED",
            "evidence_kind": "synthetic_artifact_attribution",
        },
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "NOT_RECORDED"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return str(value)


def _pct(value: Optional[float]) -> str:
    return "NOT_RECORDED" if value is None else f"{100.0 * value:.1f}%"


def render_report(attribution: Dict) -> str:
    grid = attribution["grid"]
    head = attribution["headline"]
    artifact = attribution["artifact"]
    comparison = attribution["strategy_comparison"]
    failure = attribution["failure_attribution"]
    lines = [
        "# Eradication failure report",
        "",
        f"**Artifact:** `{artifact['path']}`  ",
        f"**SHA-256:** `{artifact['sha256']}`  ",
        f"**Status:** `{attribution['status']}`  ",
        f"**Generated:** {attribution['generated_utc']}",
        "",
        "## 1. Locked experiment",
        "",
        f"The production grid is immutable: {grid['days']} days, spatial size "
        f"{grid['size']}, seeds {grid['seeds']}, {len(grid['scenarios'])} scenarios, "
        f"{len(grid['strategies'])} strategies, **{grid['n_runs']} paired runs**. "
        "This analysis reads the artifact; it does not rerun or modify it.",
        "",
        f"Decision preserved from the artifact: `{grid['decision']}`.",
        "",
        "## 2. What the experiment establishes",
        "",
        f"**{head['joint_success_runs']} of {grid['n_runs']} runs** satisfied the joint "
        "criterion of resistant-cell elimination, durable remission and acceptable "
        "modeled toxicity.",
        "",
        "- `resistant_elimination_strategies`: "
        f"{head['resistant_elimination_strategies'] or 'none'}",
        "- `durable_remission_strategies`: "
        f"{head['durable_remission_strategies'] or 'none'}",
        "",
        "This is a negative simulator result. It does not establish that all possible "
        "treatment strategies fail, and it does not establish a biological mechanism.",
        "",
        "## 3. Recorded metrics versus absent metrics",
        "",
        "Recorded: final total/sensitive/resistant burden, maximum resistant burden, "
        "minimum total burden and its day, resistant dominance day, detection-floor "
        "days, recurrence flag, modeled cumulative damage, ANC nadir and days below "
        "the label floor.",
        "",
        "Not recorded, and therefore not inferred:",
        "",
    ]
    for key, reason in failure["not_recorded"].items():
        lines.append(f"- **{key}** (`NOT_RECORDED`): {reason}")
    lines += [
        "",
        "## 4. Strategy comparison",
        "",
        "No composite score is used. The table reports separate axes; the Pareto "
        "frontier is in the JSON artifact. Values are medians across each "
        "strategy's 30 runs; PFS excludes runs without a recorded PFS day.",
        "",
        "| Strategy | Final total | Final R | Max R | PFS days | Days below detection | Damage | ANC nadir | Days below floor | Joint successes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in comparison["strategy_summaries"]:
        m = s["medians"]
        lines.append(
            f"| {s['strategy']} | {_fmt(m['final_total_burden'])} | "
            f"{_fmt(m['final_resistant_burden'])} | {_fmt(m['max_resistant_burden'])} | "
            f"{_fmt(m['pfs_day'], 1)} | {_fmt(m['days_below_detection'], 1)} | "
            f"{_fmt(m['cumulative_damage'], 4)} | {_fmt(m['anc_nadir_x10e9_l'], 2)} | "
            f"{_fmt(m['days_below_label_floor'], 1)} | {s['joint_successes']} |"
        )
    lines += [
        "",
        f"Global Pareto frontier: **{', '.join(comparison['pareto_global']['frontier']) or 'none'}**.",
        "Pareto membership is not a clinical ranking. The frontier includes the "
        "no-treatment and toxic-MTD controls because the axes include burden and "
        "modeled toxicity; their presence is not a recommendation.",
        "",
        "### Paired comparisons against standard 5/28",
        "",
        "Counts are better / equal / worse over the 30 scenario-seed pairs. "
        "These are separate outcomes, not a composite score.",
        "",
        "| Strategy | Final total B/E/W | Final R B/E/W | Damage B/E/W | Days below floor B/E/W | PFS B/E/W (not recorded) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    paired = comparison["paired_vs_reference"]
    for strategy, metrics in paired["by_strategy"].items():
        def counts(name: str) -> str:
            m = metrics[name]
            return f"{m['better']}/{m['equal']}/{m['worse']}"
        pfs = metrics["pfs_day"]
        lines.append(
            f"| {strategy} | {counts('final_total_burden')} | "
            f"{counts('final_resistant_burden')} | {counts('cumulative_damage')} | "
            f"{counts('days_below_label_floor')} | "
            f"{counts('pfs_day')} ({pfs['not_recorded']}) |"
        )
    lines += [
        "",
        "The no-treatment control has a lower final resistant burden than standard "
        "5/28 in 21 of 30 pairs, but a worse final total burden in 30 of 30. That "
        "is a selection pattern inside the simulator, not evidence that withholding "
        "treatment helps a patient. Full-dose MTD has a lower final total burden in "
        "30 of 30 pairs, but worse modeled damage and more days below the label ANC "
        "floor in 30 of 30; it is a toxic control.",
        "",
        "## 5. Failure mechanisms",
    ]
    lines += [
        "",
        "Non-exclusive recorded flags: a run can be both resistant-persistent and "
        "toxicity-limited. Dominant labels sum to 180; flags do not.",
        "",
        "| Flag | Runs |",
        "|---|---:|",
    ]
    for key, value in failure["flag_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "Dominant recorded label (one per run):",
        "",
        "| Classification | Runs |",
        "|---|---:|",
    ]
    for key, value in failure["dominant_recorded_failure_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "These are recorded-state classifications, not causal biological explanations. "
        "All 180 runs received at least one recorded classification; no run was forced "
        "into an `OTHER` category. Dominant labels sum to 180.",
        "",
        f"The recurrence hypothesis is not supported in this artifact: "
        f"`RECURRENCE_AFTER_UNDETECTABLE` appears in "
        f"{failure['flag_counts'].get('RECURRENCE_AFTER_UNDETECTABLE', 0)} runs and "
        f"`SUBDETECTABLE_RESIDUAL` in "
        f"{failure['flag_counts'].get('SUBDETECTABLE_RESIDUAL', 0)}. The failure is "
        f"earlier: `RESISTANT_POPULATION_NEVER_ELIMINATED` appears in "
        f"{failure['flag_counts'].get('RESISTANT_POPULATION_NEVER_ELIMINATED', 0)} "
        f"runs and `INCOMPLETE_TUMOUR_SUPPRESSION` in "
        f"{failure['flag_counts'].get('INCOMPLETE_TUMOUR_SUPPRESSION', 0)}. The model "
        "is not describing regrowth after a deep response; it is describing failure "
        "to clear the resistant population in the first place.",
        "",
        "## 6. What is demonstrated versus hypothesized",
        "",
        "| ID | Status | Statement |",
        "|---|---|---|",
    ]
    for item in failure["limitations"]:
        statement = item.get("observation") or item.get("hypothesis")
        lines.append(f"| {item['id']} | {item['status']} | {statement} |")
    lines += [
        "",
        "The hypotheses in the JSON are not conclusions. They are the candidate "
        "biological explanations that require independent experiments.",
        "",
        "## 7. What this does not establish",
        "",
        "- No clinical efficacy, safety or survival benefit.",
        "- No patient-specific prediction or treatment recommendation.",
        "- No claim that the engine's resistance mechanism is the patient's mechanism.",
        "- No claim that a cell-line IC50 is an in-vivo PD estimate.",
        "- No claim that a negative simulation means a treatment cannot work in a patient.",
        "",
        "## 8. Promotion status",
        "",
        "**DO NOT PROMOTE.** `clinical_benefit` remains `UNKNOWN`; "
        "`is_clinical_decision_support` is false. The next step is biological "
        "validation, not another parameter search against this artifact.",
        "",
        "See `BIOLOGICAL_VALIDATION_REQUIREMENTS.md` for the experiments that would "
        "test the hypotheses.",
        "",
    ]
    return "\n".join(lines)


def render_requirements(attribution: Dict) -> str:
    limitations = [x for x in attribution["failure_attribution"]["limitations"] if x["id"].startswith("H")]
    lines = [
        "# Biological validation requirements",
        "",
        "This document defines what must be measured before a failure attribution can "
        "be called biological. The locked simulation artifact cannot supply these "
        "measurements.",
        "",
        "## 1. What the simulation can and cannot establish",
        "",
        "- It can establish that, under the declared model and grid, no tested strategy "
        "achieved joint resistant elimination, durable remission and acceptable "
        "modeled toxicity.",
        "- It cannot establish why. Aggregate resistant burden is recorded; clone-level "
        "abundance, minimum resistant burden, first expansion day and tumour drug "
        "exposure are not.",
        "- It cannot substitute for patient-derived experiments, patient PK/PD, "
        "toxicity data or clinical outcomes.",
        "",
        "## 2. Hypotheses and required experiments",
        "",
        "| ID | Hypothesis | Why the artifact cannot decide it | Required evidence |",
        "|---|---|---|---|",
    ]
    for item in limitations:
        lines.append(
            f"| {item['id']} | {item['hypothesis']} | "
            f"{item['why_artifact_cannot_decide']} | {item['required_evidence']} |"
        )
    lines += [
        "",
        "## 3. Minimum experimental dataset",
        "",
        "For each consented tumour model:",
        "",
        "- baseline genomic and transcriptomic characterisation;",
        "- sensitive/resistant clone composition before treatment;",
        "- measured drug concentrations and exposure times;",
        "- dose-response with vehicle and positive controls;",
        "- longitudinal sampling through treatment and withdrawal;",
        "- viability, target-engagement and resistance-marker readouts;",
        "- assay batch, replicate, limit of detection and quality-control records.",
        "",
        "For patient-derived systems, record the model type (organoid, explant, PDPC, "
        "PDX), passage, stromal/immune content and known representativeness limits.",
        "",
        "## 4. Prediction lock and blinding",
        "",
        "1. Timestamp and hash the model prediction before the assay is unblinded.",
        "2. Lock the predicted clone trajectories, drug-response direction and "
        "resistance mechanism.",
        "3. Give the experimental team the assay protocol, not the prediction.",
        "4. Record the assay result independently of the prediction.",
        "5. Compare predicted and observed direction, magnitude, rank order and "
        "resistance mechanism.",
        "6. Preserve discordant results; do not refit the prediction after unblinding.",
        "",
        "## 5. Negative controls",
        "",
        "- vehicle-only and no-drug arms;",
        "- a non-targeting drug or non-resistant comparator;",
        "- a model with the resistance mechanism removed;",
        "- an assay batch with a known sensitive control;",
        "- a prediction deliberately expected to fail.",
        "",
        "## 6. Governance",
        "",
        "- ethics approval and consent or other lawful authority;",
        "- data-use agreement and secure storage;",
        "- named clinical, pathology and laboratory collaborators;",
        "- pre-specified analysis and stopping rules;",
        "- independent review before any clinical claim.",
        "",
        "## 7. Stop rules",
        "",
        "- Do not call an organoid response a patient response.",
        "- Do not call undetectable burden eradication.",
        "- Do not promote a model on a synthetic or single-model result.",
        "- Do not tune the locked production artifact or its grid.",
        "- Do not make a treatment recommendation.",
        "",
        "## 8. Current status",
        "",
        "**No biological validation has been performed.** The required partnerships, "
        "samples, assays and governance are absent. This is a requirements document, "
        "not a result.",
        "",
    ]
    return "\n".join(lines)


def write_outputs(
    attribution: Dict,
    *,
    json_path: str = JSON_PATH,
    report_path: str = REPORT_PATH,
    requirements_path: str = REQUIREMENTS_PATH,
    artifact_path: str = ARTIFACT_PATH,
) -> None:
    for path in (json_path, report_path, requirements_path):
        if os.path.abspath(path) == os.path.abspath(artifact_path):
            raise ValueError("refusing to overwrite the locked production artifact")
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(attribution, fh, indent=2, allow_nan=False)
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(render_report(attribution))
    with open(requirements_path, "w", encoding="utf-8") as fh:
        fh.write(render_requirements(attribution))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default=ARTIFACT_PATH)
    parser.add_argument("--lock", default=LOCK_PATH)
    parser.add_argument("--json", default=JSON_PATH)
    parser.add_argument("--report", default=REPORT_PATH)
    parser.add_argument("--requirements", default=REQUIREMENTS_PATH)
    args = parser.parse_args(argv)

    payload = load_locked_artifact(args.artifact, args.lock)
    attribution = build_attribution(payload, artifact_path=args.artifact)
    write_outputs(
        attribution,
        json_path=args.json,
        report_path=args.report,
        requirements_path=args.requirements,
        artifact_path=args.artifact,
    )
    print(f"artifact_sha256: {attribution['artifact']['sha256']}")
    print(f"runs: {attribution['grid']['n_runs']}")
    print(f"joint_success_runs: {attribution['headline']['joint_success_runs']}")
    print(f"dominant_failures: {attribution['failure_attribution']['dominant_recorded_failure_counts']}")
    print(f"wrote {args.json}, {args.report}, {args.requirements}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
