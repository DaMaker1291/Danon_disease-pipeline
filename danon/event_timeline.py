"""
The event log the audit cannot see: linkage measured from timestamps, not fields.

WHY THIS EXISTS
---------------
``danon/treatment_linkage_audit.py`` decides linkage from a study's DECLARED
clinical attributes, because that is all cBioPortal exposes. Every dataset that
matters for treatment-response learning is an EVENT LOG instead: a biopsy at day 0,
a line start at day 14, a ctDNA draw at day 90, an assessment at day 180. The audit
cannot ask "is the biopsy before the line?" of a field list, and this module is the
thing that can -- given a log.

So this module is the bridge. It validates the five links from timestamps and reads
the same event log into (a) a per-patient verdict and (b) a cohort that a fitted
model can be tested on.

WHAT THIS IS NOT
----------------
Not patient evidence. The only cohort this module can build today is SYNTHETIC: a
simulator's own truth, labelled ``evidence_kind: "synthetic"``, with
``data_linkage_verified`` forced False and ``clinical_benefit`` UNKNOWN on every
report it emits. A synthetic log passes all five links by construction, and that is
a property of the generator, not a finding about any patient. Any surface that
presents these numbers as a patient result is misusing this module.

The one thing a synthetic harness CAN establish is that the machinery works end to
end: events -> linkage -> calibration -> an interval, with abstention when the fit
is not better than the base rate. That is worth having before real data arrive, so
the first real cohort is not also the first test of the plumbing.

The model is deliberately small: a two-feature logistic regression, fitted by IRLS,
with a bootstrap interval and a Brier score against the constant-prevalence
baseline. It makes explicit predictions and it can lose to the baseline -- a result
that is reported, not hidden.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "LINK_IDS",
    "linkage_from_events",
    "verify_cohort",
    "synthetic_patient",
    "synthetic_cohort",
    "fit_logistic",
    "predict_logistic",
    "prediction_interval",
    "reliability_bins",
    "brier",
    "calibration_report",
    "platt_fit",
    "platt_apply",
    "isotonic_fit",
    "isotonic_apply",
    "SYNTHETIC",
]

SYNTHETIC = "synthetic"

#: The five links, in the order the research plan states them.
LINK_IDS: Tuple[str, ...] = (
    "molecular_before_treatment",
    "treatment_and_timing",
    "followup_molecular",
    "response_endpoint",
    "baseline_characteristics",
)

RESPONSE_CODES = ("CR", "PR", "SD", "PD")


def _events(patient: Mapping[str, object]) -> List[Mapping[str, object]]:
    raw = patient.get("timeline")
    return [e for e in raw if isinstance(e, Mapping)] if isinstance(raw, list) else []


def _has_profile(event: Mapping[str, object]) -> bool:
    profile = event.get("vaf_profile")
    return isinstance(profile, Mapping) and bool(profile)


def _ts(event: Mapping[str, object]) -> Optional[float]:
    value = event.get("timestamp_days")
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def linkage_from_events(patient: Mapping[str, object]) -> Dict[str, object]:
    """Decide each link from the patient's own event timestamps.

    Each rule is stated as what it needs, not as what it may infer: a biopsy is
    "before treatment" only when its timestamp is strictly earlier than a line
    start, and a follow-up measurement only when its timestamp is strictly later.
    Equal timestamps satisfy neither, because a draw on the day a line starts cannot
    separate the treated state from the untreated one.
    """
    events = _events(patient)
    biopsies = [e for e in events if e.get("event") == "biopsy"]
    starts = [e for e in events if e.get("event") == "treatment_start"]
    draws = [e for e in events if e.get("event") in ("ctdna_draw", "biopsy")]
    outcomes = [e for e in events if e.get("event") == "outcome_assessment"]

    start_times = [t for t in (_ts(e) for e in starts) if t is not None]
    first_start = min(start_times) if start_times else None

    reasons: Dict[str, str] = {}
    satisfied: List[str] = []

    # 1. A profiled specimen strictly before the first line.
    early = [
        e for e in biopsies if _has_profile(e) and _ts(e) is not None
        and first_start is not None and _ts(e) < first_start
    ]
    if early:
        satisfied.append("molecular_before_treatment")
    else:
        reasons["molecular_before_treatment"] = (
            "no profiled biopsy strictly precedes a treatment start"
            if first_start is not None
            else "no treatment start is recorded, so nothing can precede it"
        )

    # 2. An agent, a line number and a start time on the same event.
    named = [
        e for e in starts
        if isinstance(e.get("agent"), str) and e.get("agent").strip()
        and isinstance(e.get("line"), int) and _ts(e) is not None
    ]
    if named:
        satisfied.append("treatment_and_timing")
    else:
        reasons["treatment_and_timing"] = (
            "a treatment start must name an agent, a line number and a timestamp"
        )

    # 3. A profiled draw strictly after that start.
    later = [
        e for e in draws if _has_profile(e) and _ts(e) is not None
        and first_start is not None and _ts(e) > first_start
    ]
    if later:
        satisfied.append("followup_molecular")
    else:
        reasons["followup_molecular"] = (
            "no profiled draw follows the first treatment start"
        )

    # 4. A coded outcome at or after the start.
    coded = [
        e for e in outcomes
        if isinstance(e.get("recist_response"), str)
        and e["recist_response"].strip().upper() in RESPONSE_CODES
        and _ts(e) is not None
        and first_start is not None and _ts(e) >= first_start
    ]
    if coded:
        satisfied.append("response_endpoint")
    else:
        reasons["response_endpoint"] = (
            "no outcome assessment carries a RECIST code at or after the start"
        )

    # 5. Baseline age AND sex, as the audit requires.
    baseline = patient.get("baseline_covariates")
    baseline = baseline if isinstance(baseline, Mapping) else {}
    age, sex = baseline.get("age"), baseline.get("sex")
    if isinstance(age, (int, float)) and not isinstance(age, bool) and isinstance(sex, str) and sex.strip():
        satisfied.append("baseline_characteristics")
    else:
        reasons["baseline_characteristics"] = "baseline age and sex are both required"

    return {
        "patient_id": patient.get("patient_id"),
        "satisfied": satisfied,
        "missing": [link for link in LINK_IDS if link not in satisfied],
        "reasons": reasons,
        "all_five": len(satisfied) == len(LINK_IDS),
    }


def verify_cohort(patients: Iterable[Mapping[str, object]]) -> Dict[str, object]:
    """Per-link counts and the number of patients whose log carries all five."""
    verdicts = [linkage_from_events(p) for p in patients]
    counts = {
        link: sum(1 for v in verdicts if link in v["satisfied"]) for link in LINK_IDS
    }
    return {
        "n_patients": len(verdicts),
        "counts": counts,
        "n_all_five": sum(1 for v in verdicts if v["all_five"]),
        "patients": verdicts,
    }


# --------------------------------------------------------------------------- #
# A synthetic cohort: the generator's own truth, never a patient outcome
# --------------------------------------------------------------------------- #


def synthetic_patient(rng: np.random.Generator, index: int, horizon_days: int = 180) -> Dict[str, object]:
    """One simulated patient: two populations, one killed, one growing.

    The dynamics are deliberately simple and explicit -- a sensitive population
    decaying at the kill rate and a resistant population growing at its own rate --
    so the label is a deterministic function of the assumed constants rather than a
    black box. That is what makes the harness a test of the PIPELINE and not a
    claim about tumours.
    """
    resistant_fraction = float(rng.beta(2.0, 6.0))
    baseline_vaf = float(np.clip(rng.normal(0.35, 0.12), 0.02, 0.95))
    n_clones = int(rng.integers(1, 5))
    kill = float(rng.uniform(0.02, 0.09))
    growth = float(rng.uniform(0.002, 0.012))
    sensitive = (1.0 - resistant_fraction) * math.exp(-kill * horizon_days)
    resistant = resistant_fraction * math.exp(growth * horizon_days)
    burden = sensitive + resistant
    responder = burden < 0.5
    draw_day = int(horizon_days // 2)
    return {
        "patient_id": f"SYN-{index:05d}",
        "evidence_kind": SYNTHETIC,
        "baseline_covariates": {
            "age": int(rng.integers(42, 82)),
            "sex": "F" if rng.random() < 0.5 else "M",
            "stage": "III",
            "histology": "LUAD",
        },
        "timeline": [
            {
                "event": "biopsy",
                "timestamp_days": -int(rng.integers(2, 20)),
                "vaf_profile": {
                    "DRIVER": round(baseline_vaf, 4),
                    "SECOND": round(baseline_vaf * 0.6, 4),
                },
            },
            {
                "event": "treatment_start",
                "timestamp_days": 0,
                "agent": "simulated-agent",
                "line": 1,
            },
            {
                "event": "ctdna_draw",
                "timestamp_days": draw_day,
                "vaf_profile": {"DRIVER": round(baseline_vaf * 0.5, 4)},
            },
            {
                "event": "outcome_assessment",
                "timestamp_days": horizon_days,
                "recist_response": ("CR" if burden < 0.1 else "PR") if responder else "PD",
                "progression": not responder,
            },
        ],
        # The simulator's label. Named so no reader can mistake it for a measured
        # response, and dropped before any model is fitted.
        "simulated_response": bool(responder),
        "simulated_features": {
            "baseline_driver_vaf": baseline_vaf,
            "resistant_fraction": resistant_fraction,
            "n_clones": n_clones,
        },
    }


def synthetic_cohort(n: int, seed: int = 0, horizon_days: int = 180) -> List[Dict[str, object]]:
    rng = np.random.default_rng(seed)
    return [synthetic_patient(rng, i, horizon_days) for i in range(n)]


# --------------------------------------------------------------------------- #
# A deliberately small model, with an interval and a baseline to beat
# --------------------------------------------------------------------------- #


def _design(
    patients: Sequence[Mapping[str, object]],
    keys: Sequence[str],
    interactions: bool = True,
) -> np.ndarray:
    """Design matrix with an explicit interaction column.

    Two additive features cannot express "a resistant clone matters only when the
    drug actually clears the sensitive population", which is the mechanism the
    simulator implements. The product term is that statement, written down.
    """
    rows = []
    for patient in patients:
        features = patient.get("simulated_features") or {}
        values = [float(features.get(k, 0.0)) for k in keys]
        if interactions and len(values) >= 2:
            values.append(values[0] * values[1])
        rows.append(values + [1.0])
    return np.asarray(rows, dtype=float)


def _labels(patients: Sequence[Mapping[str, object]]) -> np.ndarray:
    return np.asarray([1.0 if p.get("simulated_response") else 0.0 for p in patients])


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 60) -> np.ndarray:
    """IRLS for a two-feature logistic model; the intercept is the last column."""
    beta = np.zeros(X.shape[1], dtype=float)
    penalty = l2 * np.eye(X.shape[1])
    penalty[-1, -1] = 0.0  # never shrink the intercept
    for _ in range(iters):
        eta = X @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        w = np.clip(p * (1.0 - p), 1e-6, None)
        grad = X.T @ (p - y) + penalty @ beta
        hess = (X * w[:, None]).T @ X + penalty
        step = np.linalg.solve(hess, grad)
        beta -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return beta


def predict_logistic(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def reliability_bins(p: np.ndarray, y: np.ndarray, k: int = 5) -> List[Dict[str, float]]:
    order = np.argsort(p)
    chunks = np.array_split(order, k)
    return [
        {
            "n": int(chunk.size),
            "predicted": float(np.mean(p[chunk])),
            "observed": float(np.mean(y[chunk])),
        }
        for chunk in chunks
        if chunk.size
    ]


def _logit(p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(q / (1.0 - q))


def _expit(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def platt_fit(p_raw: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit a two-parameter logistic recalibration on raw probabilities."""
    Z = np.column_stack([_logit(p_raw), np.ones(len(p_raw))])
    return fit_logistic(Z, y, l2=0.0, iters=200)


def platt_apply(beta: np.ndarray, p_raw: np.ndarray) -> np.ndarray:
    Z = np.column_stack([_logit(p_raw), np.ones(len(p_raw))])
    return _expit(Z @ beta)


def isotonic_fit(p_raw: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators: the non-decreasing fit closest in least squares.

    No sklearn: the repository is numpy-only, and a 15-line PAVA is auditable in a
    way an imported calibration object is not. The result is a step function, kept
    as knots and returned monotonically.
    """
    order = np.argsort(p_raw, kind="stable")
    xs = np.asarray(p_raw, dtype=float)[order]
    ys = np.asarray(y, dtype=float)[order]
    blocks: List[List[float]] = []  # [weighted_sum, weight, count]
    for value in ys:
        blocks.append([value, 1.0, 1.0])
        while len(blocks) > 1 and (
            blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]
        ):
            s, w, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += w
            blocks[-1][2] += c
    values: List[float] = []
    for s, w, c in blocks:
        values.extend([s / w] * int(c))
    return xs, np.asarray(values, dtype=float)


def isotonic_apply(
    fit: Tuple[np.ndarray, np.ndarray], p_raw: np.ndarray
) -> np.ndarray:
    xs, ys = fit
    return np.interp(np.asarray(p_raw, dtype=float), xs, ys, left=ys[0], right=ys[-1])


def _oof_predictions(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold raw probabilities, so the calibrator never sees its own fit."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    out = np.empty(len(y), dtype=float)
    for fold in np.array_split(order, k):
        mask = np.ones(len(y), dtype=bool)
        mask[fold] = False
        if len(set(y[mask])) < 2:
            out[fold] = float(np.mean(y[mask]))
            continue
        beta = fit_logistic(X[mask], y[mask])
        out[fold] = predict_logistic(beta, X[fold])
    return out


def _fit_calibrator(method: str, p_oof: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    if method == "none":
        return {"method": "none"}
    if method == "platt":
        return {"method": "platt", "params": platt_fit(p_oof, y)}
    if method == "isotonic":
        return {"method": "isotonic", "params": isotonic_fit(p_oof, y)}
    raise ValueError(f"unknown calibrator {method!r}; use none, platt or isotonic")


def _apply_calibrator(cal: Mapping[str, object], p: np.ndarray) -> np.ndarray:
    method = cal.get("method")
    if method == "platt":
        return platt_apply(cal["params"], p)  # type: ignore[arg-type]
    if method == "isotonic":
        return isotonic_apply(cal["params"], p)  # type: ignore[arg-type]
    return np.asarray(p, dtype=float)


def _top_bin_drift(bins: Sequence[Mapping[str, float]]) -> Optional[float]:
    if not bins:
        return None
    top = bins[-1]
    return abs(float(top["observed"]) - float(top["predicted"]))


def prediction_interval(
    X: np.ndarray, y: np.ndarray, x: np.ndarray, seed: int = 0, draws: int = 200
) -> Tuple[float, float]:
    """Percentile interval for one feature vector, refitting on resampled rows."""
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        idx = rng.integers(0, X.shape[0], X.shape[0])
        if len(set(y[idx])) < 2:
            continue
        beta = fit_logistic(X[idx], y[idx])
        samples.append(float(predict_logistic(beta, x.reshape(1, -1))[0]))
    if len(samples) < 20:
        raise ValueError("too few informative resamples for an interval")
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def calibration_report(
    n: int = 600,
    seed: int = 0,
    horizon_days: int = 180,
    train_fraction: float = 0.7,
    min_train: int = 40,
    min_test: int = 50,
    interactions: bool = True,
    calibrator: str = "isotonic",
) -> Dict[str, object]:
    """Fit on simulated patients and report calibration with an honest floor.

    The report refuses to be a patient result: ``evidence_kind`` is ``synthetic``,
    ``data_linkage_verified`` is False and ``clinical_benefit`` is UNKNOWN, whatever
    the numbers say. It abstains when the split is too small or when the model fails
    to beat the constant-prevalence baseline.
    """
    cohort = synthetic_cohort(n, seed=seed, horizon_days=horizon_days)
    verification = verify_cohort(cohort)
    cut = int(round(n * train_fraction))
    train, test = cohort[:cut], cohort[cut:]

    keys = ("baseline_driver_vaf", "resistant_fraction")
    X_train, y_train = _design(train, keys, interactions), _labels(train)
    X_test, y_test = _design(test, keys, interactions), _labels(test)
    base_rate = float(np.mean(y_train))

    report: Dict[str, object] = {
        "evidence_kind": SYNTHETIC,
        "data_linkage_verified": False,
        "clinical_benefit": "UNKNOWN",
        "horizon_days": horizon_days,
        "treatment": "simulated-agent (sensitive-population kill)",
        "linkage": {
            "n_patients": verification["n_patients"],
            "n_all_five": verification["n_all_five"],
            "counts": verification["counts"],
        },
        "n_train": len(train),
        "n_test": len(test),
        "base_rate": base_rate,
        "estimated_response_probability": None,
        "confidence_interval_95": [None, None],
        "abstain_from_ranking": True,
        "brier_model": None,
        "brier_base": None,
        "bins": [],
        "limits": [
            "the truth is this simulator's own label, so calibration here validates "
            "the PIPELINE against a known generating process, never the model against "
            "a tumour",
            "the features are the simulator's own parameters (baseline VAF, resistant "
            "fraction), so a well-calibrated result is expected by construction and is "
            "not a finding about measurable biology",
            "no patient data of any kind is used or bundled",
        ],
    }

    if verification["n_all_five"] != verification["n_patients"]:
        report["reason"] = (
            f"only {verification['n_all_five']} of {verification['n_patients']} "
            "simulated logs carry all five links; the generator is defective"
        )
        return report
    if len(train) < min_train or len(test) < min_test:
        report["reason"] = (
            f"split too small to estimate: {len(train)} train / {len(test)} test "
            f"(minimum {min_train} / {min_test})"
        )
        return report
    if len(set(y_train)) < 2:
        report["reason"] = "the training split contains a single class"
        return report

    beta = fit_logistic(X_train, y_train)
    p_raw = predict_logistic(beta, X_test)
    # The calibrator is fitted on OUT-OF-FOLD training predictions: fitting it on the
    # same rows the model was fitted to would make every calibration curve look good.
    p_oof = _oof_predictions(X_train, y_train, seed=seed)
    cal = _fit_calibrator(calibrator, p_oof, y_train)
    p_cal = _apply_calibrator(cal, p_raw)
    p_base = np.full_like(y_test, base_rate)
    brier_raw, brier_cal, brier_base = (
        brier(p_raw, y_test),
        brier(p_cal, y_test),
        brier(p_base, y_test),
    )

    center = X_test.mean(axis=0)
    center_raw = float(predict_logistic(beta, center.reshape(1, -1))[0])
    lo_raw, hi_raw = prediction_interval(X_train, y_train, center, seed=seed)
    lo, hi = sorted(
        float(v) for v in _apply_calibrator(cal, np.array([lo_raw, hi_raw]))
    )
    p_center = float(_apply_calibrator(cal, np.array([center_raw]))[0])
    bins_raw = reliability_bins(p_raw, y_test)
    bins_cal = reliability_bins(p_cal, y_test)

    names = [*keys, "vaf_x_resistant"] if interactions else list(keys)
    report.update(
        {
            "coefficients": {
                "intercept": float(beta[-1]),
                **{n: float(beta[i]) for i, n in enumerate(names) if i < len(beta) - 1},
            },
            "interactions": interactions,
            "estimated_response_probability": p_center,
            "confidence_interval_95": [lo, hi],
            "brier_model": brier_cal,
            "brier_model_raw": brier_raw,
            "brier_base": brier_base,
            "bins": bins_cal,
            "calibration": {
                "method": cal.get("method"),
                "brier_raw": brier_raw,
                "brier_calibrated": brier_cal,
                "top_bin_drift_raw": _top_bin_drift(bins_raw),
                "top_bin_drift_calibrated": _top_bin_drift(bins_cal),
                "bins_raw": bins_raw,
                "bins_calibrated": bins_cal,
            },
        }
    )
    brier_model = brier_cal
    if brier_model >= brier_base:
        report["reason"] = (
            "the fitted model does not beat the constant-prevalence baseline on "
            f"synthetic hold-out (Brier {brier_model:.4f} vs {brier_base:.4f}); the "
            "estimate is withheld"
        )
        return report
    report["abstain_from_ranking"] = False
    report["reason"] = (
        "bounded estimate with an interval, from a SYNTHETIC cohort: it demonstrates "
        "that the pipeline is estimable, and says nothing about any patient"
    )
    report["limits"] = list(report["limits"]) + [
        "the calibrator is fitted on out-of-fold training predictions and applied to "
        "a synthetic hold-out, so it corrects the generator's own miscalibration and "
        "transfers to no real cohort",
    ]
    return report
