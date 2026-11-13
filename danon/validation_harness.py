"""
A validation harness that knows its own limits.

The specification it implements asks for seven levels of evidence. Three of them can be
built here, and this module implements exactly those:

  1. MATHEMATICS  -- does the simulator solve the equations it claims to solve, checked
     against closed-form answers in special cases;
  2. SYNTHETIC RECOVERY -- with hidden ground truth, can the pipeline recover clone
     proportions and hit its own interval coverage;
  3. BLIND FORECASTING -- can it predict future VAF from past draws only, with the
     prediction locked before the future is shown.

Levels 4-7 (external hospital validation, historical treatment comparison, prospective
silent testing, controlled clinical evaluation) require governed patient data, ethics
approval and prospective follow-up. They are NOT implemented, and
:func:`levels_not_implemented` returns the reason for each so no report can imply
otherwise.

Two design rules are enforced structurally rather than by convention:

* the forecaster's signature accepts PAST DRAWS ONLY. It cannot read the future even if
  a caller wants it to, and a test verifies that changing unseen future observations
  leaves every locked prediction bit-identical;
* ground truth is carried in a separate key by the measurement model, so scoring is an
  explicit act rather than an accident.
"""

from __future__ import annotations

import json
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .evocast_sim import (
    PROGRESSION_F,
    SUBCLONES,
    Params,
    gillespie,
    make_params,
    replicator,
    _rates,
)
from .observations import Assay, observe_subclones

__all__ = [
    "level1_mathematical_checks",
    "level2_clone_recovery",
    "blind_cohort",
    "blind_cohort_hierarchical",
    "blind_cohort_mechanistic",
    "blind_stress_biology",
    "BIOLOGY_SCENARIOS",
    "ENVELOPE_IN",
    "ENVELOPE_OUT",
    "envelope_flag",
    "blind_envelope_abstention",
    "blind_model_average",
    "sampling_density_sweep",
    "rolling_origin_benchmark",
    "FORECAST_MODELS",
    "predict_future",
    "score_forecast",
    "blind_challenge",
    "adversarial_sweep",
    "should_abstain",
    "evaluate_promotion_gates",
    "levels_not_implemented",
    "run_validation",
]

SYNTHETIC = "synthetic"


def _check(name: str, passed: bool, detail: Mapping[str, object]) -> Dict[str, object]:
    return {"name": name, "passed": bool(passed), "detail": dict(detail)}


# --------------------------------------------------------------------------- #
# Level 1: is the mathematics right?
# --------------------------------------------------------------------------- #


def level1_mathematical_checks(seed: int = 0) -> Dict[str, object]:
    """Check the simulator against cases whose answers are known independently."""
    out: List[Dict[str, object]] = []

    # (a) Pure birth with death, dose and mutation off must follow exp(bt).
    q = make_params(
        death=(0.0, 0.0, 0.0),
        dose_kill=(0.0, 0.0, 0.0),
        mutation=0.0,
        K=1e12,
        initial=(100.0, 0.0, 0.0),
        horizon_days=10,
    )
    ssa = gillespie(q, lambda t: 0.0, seed=seed)
    expected = 100.0 * float(np.exp(q.birth[0] * q.horizon_days))
    observed = float(ssa["sizes"][-1][0])
    out.append(
        _check(
            "pure_birth_matches_exponential",
            abs(observed / expected - 1.0) < 0.30,
            {"expected": expected, "observed": observed, "tolerance": 0.30},
        )
    )

    # (b) Logistic equilibrium is K(1 - d/b) for a single population.
    q2 = make_params(
        horizon_days=400,
        draw_every=40,
        initial=(5.0, 0.0, 0.0),
        mutation=0.0,
        dose_kill=(0.0, 0.0, 0.0),
    )
    finals = [
        float(gillespie(q2, lambda t: 0.0, seed=seed + k)["sizes"][-1].sum())
        for k in range(5)
    ]
    predicted = q2.K * (1.0 - q2.death[0] / q2.birth[0])
    mean_final = float(np.mean(finals))
    out.append(
        _check(
            "logistic_equilibrium",
            abs(mean_final / predicted - 1.0) < 0.20,
            {"predicted": predicted, "mean_observed": mean_final, "tolerance": 0.20},
        )
    )

    # (c) The kill term must act monotonically on the SENSITIVE population. Total
    # burden is a DIFFERENT question: killing S releases R competitively, and in this
    # model total burden can rise with more kill. That is a finding about the biology,
    # not a defect in the mathematics, so the two are checked and reported separately
    # rather than scoring an assumption as a correctness failure.
    low_runs = [gillespie(make_params(), lambda t: 1.0, seed=seed + k)["sizes"][-1] for k in range(6)]
    high_runs = [
        gillespie(make_params(dose_kill=(0.10, 0.002, 0.0)), lambda t: 1.0, seed=seed + k)[
            "sizes"
        ][-1]
        for k in range(6)
    ]
    low_s = float(np.mean([s[0] for s in low_runs]))
    high_s = float(np.mean([s[0] for s in high_runs]))
    low_total = float(np.mean([s.sum() for s in low_runs]))
    high_total = float(np.mean([s.sum() for s in high_runs]))
    out.append(
        _check(
            "higher_kill_lowers_sensitive_burden",
            high_s < low_s,
            {"sensitive_at_low_kill": low_s, "sensitive_at_high_kill": high_s},
        )
    )
    out.append(
        _check(
            "competitive_release_present",
            high_total >= low_total,
            {
                "total_at_low_kill": low_total,
                "total_at_high_kill": high_total,
                "interpretation": (
                    "more kill does not lower total burden because resistant cells are "
                    "released; this is the mechanism adaptive dosing is meant to manage"
                ),
            },
        )
    )

    # (d) The deterministic twin must reproduce the logistic closed form.
    q4 = make_params(
        death=(0.0, 0.0, 0.0),
        dose_kill=(0.0, 0.0, 0.0),
        mutation=0.0,
        initial=(10.0, 0.0, 0.0),
        horizon_days=60,
    )
    ode = replicator(q4, lambda t: 0.0, dt=0.01)
    n0, b, k = 10.0, float(q4.birth[0]), float(q4.K)
    horizon = float(ode["times"][-1])
    analytic = k / (1.0 + ((k - n0) / n0) * float(np.exp(-b * horizon)))
    ode_final = float(ode["sizes"][-1][0])
    out.append(
        _check(
            "replicator_matches_logistic_closed_form",
            abs(ode_final - analytic) < 0.5,
            {"analytic": analytic, "replicator": ode_final, "horizon_days": horizon},
        )
    )

    # (e) Propensities must be finite and non-negative everywhere in the state space.
    rng = np.random.default_rng(seed)
    p = Params()
    ok = True
    worst = 0.0
    for _ in range(200):
        state = rng.random(3) * p.K
        births, deaths, kills = _rates(state, float(rng.random()), p)
        ok = ok and bool(np.all(births >= 0) and np.all(deaths >= 0) and np.all(kills >= 0))
        worst = max(worst, float(np.max(np.abs(np.concatenate([births, deaths, kills])))))
    out.append(_check("propensities_non_negative", ok, {"max_abs_propensity": worst}))

    return {
        "level": 1,
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "checks": out,
        "passed": all(c["passed"] for c in out),
    }


# --------------------------------------------------------------------------- #
# Level 2: recover hidden clone structure
# --------------------------------------------------------------------------- #


def _js(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits, between two probability vectors."""
    p = np.clip(np.asarray(p, float), 1e-12, None)
    q = np.clip(np.asarray(q, float), 1e-12, None)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a * np.log2(a / b)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _coverage(record: Mapping[str, object]) -> float:
    """Fraction of clone-draws where truth lies in the binomial 95% interval."""
    hits = 0
    total = 0
    for draw, truth in zip(record["draws"], record["ground_truth_vaf"]):
        depth = float(draw["depth"])
        true = np.asarray(truth, float)
        obs = np.asarray(draw["vaf_observed"], float)
        half = 1.96 * np.sqrt(np.clip(true * (1 - true), 0.0, None) / max(1.0, depth))
        hits += int(np.sum(np.abs(obs - true) <= half))
        total += int(true.size)
    return float(hits / total) if total else float("nan")


def level2_clone_recovery(
    scenarios: int = 6,
    seed: int = 0,
    assay: Optional[Assay] = None,
) -> Dict[str, object]:
    """Generate tumours with known weights, hide them, and try to recover them.

    Recovery is deliberately the hard version: proportions must be estimated from the
    noisy observations alone, renormalised to remove the attenuation that purity and
    normal contamination apply, and scored against weights the estimator never sees.
    """
    assay = assay or Assay(depth=800, shedding_cv=0.0, dropout=0.0, jitter_days=0.0)
    rng = np.random.default_rng(seed)
    days = np.arange(0.0, 180.0, 30.0)
    burden = 0.2 + 0.6 * (days / 180.0)
    rows: List[Dict[str, object]] = []
    for i in range(scenarios):
        weights = rng.dirichlet(np.full(SUBCLONES, 0.4))
        record = observe_subclones(days, weights, burden, assay, seed=seed + i)
        observed = np.asarray([d["vaf_observed"] for d in record["draws"]], float)
        est = observed / np.clip(observed.sum(axis=1, keepdims=True), 1e-12, None)
        truth = np.asarray(record["ground_truth_vaf"], float)
        truth = truth / truth.sum(axis=1, keepdims=True)
        rows.append(
            {
                "scenario": i,
                "mae": float(np.mean(np.abs(est - truth))),
                "js_bits": float(np.mean([_js(truth[j], est[j]) for j in range(len(days))])),
                "coverage": _coverage(record),
                "missing_fraction": float(record["missing_fraction"]),
            }
        )
    return {
        "level": 2,
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "truth_hidden_from_estimator": True,
        "scenarios": scenarios,
        "seed": seed,
        "assay": assay.as_dict(),
        "median_mae": float(np.median([r["mae"] for r in rows])),
        "median_js_bits": float(np.median([r["js_bits"] for r in rows])),
        "median_coverage": float(np.median([r["coverage"] for r in rows])),
        "max_mae": float(np.max([r["mae"] for r in rows])),
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# Level 3: blind forecasting, locked before reveal
# --------------------------------------------------------------------------- #


#: Two-sided 97.5% Student-t quantiles. scipy is not a dependency here, and the only
#: values this harness needs are for the small df implied by a handful of draws.
_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042,
}


def _t_critical(n_points: int) -> float:
    """Student-t multiplier for df = n_points - 2, floored at df 1."""
    df = max(1, int(n_points) - 2)
    if df in _T975:
        return _T975[df]
    if df > 30:
        return 1.960
    return _T975[min(_T975, key=lambda k: abs(k - df))]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _quasi_binomial_forecast(
    past_draws: Sequence[Mapping[str, object]],
    future_days: Sequence[float],
    sigma_floor: float,
    student_t: bool,
    max_half_width: Optional[float],
) -> Dict[str, object]:
    """Per-clone quasi-binomial logistic trend fitted to COUNTS, not to ratios.

    Fitting logit(VAF) requires clipping zeros to a tiny value, which turns a clone
    observed at 0/800 reads into -13.8 on the logit scale and inflates every residual
    (measured mean half-width: 8.3 logit units). Fitting alt/depth with a logit link and
    binomial weights treats a zero as evidence of low prevalence instead of an infinity,
    and the Pearson dispersion absorbs the extra-binomial variation that sparse counts
    produce.
    """
    t = np.asarray([float(d["day"]) for d in past_draws], float)
    alt = np.asarray([np.asarray(d["alt"], float) for d in past_draws], float)
    depth_vec = np.asarray([float(d["depth"]) for d in past_draws], float)[:, None]
    if "detected" in past_draws[0]:
        detected = np.asarray([d["detected"] for d in past_draws], bool)
    else:
        detected = alt >= 2
    # A clone observed in fewer than three draws has no estimable trend. Forecasting it
    # would be extrapolation from one or two points, and fitting it produces the
    # separation pathology that made this function return 1500-logit intervals: all-zero
    # counts drive the binomial weights to zero and the Hessian to singularity. Such
    # clones are excluded and counted, not given a prior dressed as an interval.
    support = (alt >= 1.0).sum(axis=0)
    eligible = detected.any(axis=0) & (support >= 3)
    clones = np.where(eligible)[0]
    if clones.size == 0:
        return {
            "abstain": True,
            "reason": (
                "no clone was observed in at least three draws; the trend is not "
                "identifiable from this history"
            ),
            "n_excluded_unidentifiable": int(alt.shape[1]),
        }
    excluded = int(alt.shape[1] - clones.size)
    alt = alt[:, clones]
    depth = np.broadcast_to(depth_vec, alt.shape)

    t_bar = float(t.mean())
    X = np.column_stack([np.ones_like(t), t - t_bar])
    n_clones = int(clones.size)
    betas = np.zeros((n_clones, 2))
    phi = np.ones(n_clones)
    df = max(1, len(t) - 2)
    for j in range(n_clones):
        a = alt[:, j]
        d = depth[:, j]
        beta = np.zeros(2)
        for _ in range(60):
            eta = X @ beta
            p = _sigmoid(eta)
            w = d * p * (1.0 - p)
            z = eta + (a / d - p) / np.maximum(p * (1.0 - p), 1e-9)
            XW = X * w[:, None]
            beta_new = np.linalg.solve(
                X.T @ XW + 1e-9 * np.eye(2), XW.T @ z
            )
            converged = float(np.max(np.abs(beta_new - beta))) < 1e-8
            beta = beta_new
            if converged:
                break
        p = _sigmoid(X @ beta)
        pearson = float(
            np.sum((a / d - p) ** 2 * d / np.maximum(p * (1.0 - p), 1e-12))
        )
        betas[j] = beta
        # Dispersion below 1 is not meaningful for binomial data; cap above to keep a
        # degenerate fit from producing an unbounded interval.
        phi[j] = min(25.0, max(1.0, pearson / df))

    days = np.asarray(future_days, float)
    x0 = np.column_stack([np.ones_like(days), days - t_bar])
    centre = x0 @ betas.T  # days x clones
    se = np.zeros_like(centre)
    for j in range(n_clones):
        p = _sigmoid(X @ betas[j])
        w = depth[:, j] * p * (1.0 - p)
        cov = phi[j] * np.linalg.inv(X.T @ (X * w[:, None]) + 1e-6 * np.eye(2))
        se[:, j] = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", x0, cov, x0), 1e-12, None))
    multiplier = _t_critical(len(t)) if student_t else 1.960
    half = multiplier * se
    # Forecast only clones whose interval is INFORMATIVE. A 95% half-width above one
    # logit unit means the clone cannot be distinguished from "somewhere in a wide
    # range"; including it inflates coverage while saying nothing. These clones are
    # excluded and counted -- an abstention, not a prediction.
    limit = 1.0 if max_half_width is None else float(max_half_width)
    informative = half.max(axis=0) <= limit
    if not np.any(informative):
        return {
            "abstain": True,
            "reason": (
                "no clone has a forecast interval narrower than "
                f"{limit:g} logit units; nothing here is predictable"
            ),
            "n_excluded_imprecise": int(n_clones),
        }
    kept = np.where(informative)[0]
    return {
        "abstain": False,
        "days": days.tolist(),
        "mean": _sigmoid(centre[:, kept]).T.tolist(),
        "lower": _sigmoid(centre[:, kept] - half[:, kept]).T.tolist(),
        "upper": _sigmoid(centre[:, kept] + half[:, kept]).T.tolist(),
        "mean_half_width_logit": float(np.mean(half[:, kept])),
        "interval_config": {
            "method": "quasi_binomial_glm",
            "sigma_floor": float(sigma_floor),
            "multiplier": float(multiplier),
            "multiplier_kind": "student_t" if student_t else "normal_z",
            "informative_limit_logit": limit,
            "median_dispersion": float(np.median(phi[kept])),
        },
        "n_past_draws": len(past_draws),
        "clones": clones[kept].tolist(),
        "n_clones": int(kept.size),
        "n_excluded_unidentifiable": excluded,
        "n_excluded_imprecise": int(n_clones - kept.size),
    }


def predict_future(
    past_draws: Sequence[Mapping[str, object]],
    future_days: Sequence[float],
    *,
    sigma_floor: float = 0.10,
    student_t: bool = True,
    max_half_width: Optional[float] = None,
) -> Dict[str, object]:
    """Forecast future VAF per clone from PAST DRAWS ONLY.

    Linear trend on the logit scale, per clone, with a residual-based 95% interval.
    The signature is the safety property: there is no argument through which future
    observations could enter.
    """
    if len(past_draws) < 3:
        return {"abstain": True, "reason": f"{len(past_draws)} past draws; 3 required"}
    if all(("alt" in d and "depth" in d) for d in past_draws):
        return _quasi_binomial_forecast(
            past_draws, future_days, sigma_floor, student_t, max_half_width
        )
    t = np.asarray([float(d["day"]) for d in past_draws], float)
    vaf = np.asarray([d["vaf_observed"] for d in past_draws], float)
    # Forecast only clones the assay actually DETECTED. With 1,000 sub-clones most
    # sit below one alternate read even at depth 800, and a metric over all of them
    # would score binomial dropout instead of forecasting skill.
    if "detected" in past_draws[0]:
        detected = np.asarray([d["detected"] for d in past_draws], bool)
        hits = np.where(detected.any(axis=0))[0]
        clones = hits if hits.size else np.arange(vaf.shape[1])
    else:
        clones = np.arange(vaf.shape[1])
    clones = np.asarray(clones, int)
    vaf = vaf[:, clones]
    z = np.log(np.clip(vaf, 1e-6, 1 - 1e-6) / (1 - np.clip(vaf, 1e-6, 1 - 1e-6)))
    tm = t - t.mean()
    denom = float(np.sum(tm ** 2))
    if denom <= 0:
        return {"abstain": True, "reason": "all draws share one timestamp"}
    slope = (tm[:, None] * (z - z.mean(axis=0))).sum(axis=0) / denom
    intercept = z.mean(axis=0)
    residual = z - (intercept + tm[:, None] * slope)
    def link(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    # Interval construction. A z=1.96 interval with a residual SD estimated from three
    # or four points ignores the two errors that dominate here:
    #  * extrapolation beyond the fitted window, which grows as (x-x_bar)^2/Sxx;
    #  * slope instability when the SD itself comes from so few points, handled with a
    #    Student-t multiplier at df = n-2 and a floor on the logit-scale SD.
    # Measured coverage of the z-interval was 0.586 at 150 days against a nominal 0.95:
    # that is an interval bug, not a limit of the model.
    sigma = residual.std(axis=0, ddof=1) if len(t) > 2 else np.zeros_like(slope)
    sigma = np.clip(sigma, max(0.0, float(sigma_floor)), None)
    sigma = np.clip(sigma, 1e-6, None)
    n = float(len(t))
    sxx = max(float(np.sum(tm ** 2)), 1e-9)
    days = np.asarray(future_days, float)
    offset = days - t.mean()
    centre = intercept[:, None] + slope[:, None] * offset[None, :]
    fit_se = sigma[:, None] * np.sqrt(1.0 / n + (offset ** 2) / sxx)[None, :]
    multiplier = _t_critical(len(t)) if student_t else 1.960
    half = multiplier * fit_se
    if max_half_width is not None:
        half = np.minimum(half, float(max_half_width))

    return {
        "abstain": False,
        "days": days.tolist(),
        "mean": link(centre).tolist(),
        "lower": link(centre - half).tolist(),
        "upper": link(centre + half).tolist(),
        "mean_half_width_logit": float(np.mean(half)),
        "interval_config": {
            "sigma_floor": float(sigma_floor),
            "multiplier": float(multiplier),
            "multiplier_kind": "student_t" if student_t else "normal_z",
            "max_half_width": max_half_width,
        },
        "method": (
            "per-clone logit-linear trend on past draws; Student-t interval with an "
            "extrapolation term and a floor on the residual SD"
        ),
        "n_past_draws": len(past_draws),
        "clones": clones.tolist(),
        "n_clones": int(clones.size),
    }


def score_forecast(
    prediction: Mapping[str, object],
    future_draws: Sequence[Mapping[str, object]],
) -> Dict[str, object]:
    """Score a locked prediction against the revealed future."""
    if prediction.get("abstain"):
        return {"abstain": True, "reason": prediction.get("reason")}
    mean = np.asarray(prediction["mean"], float)
    lo = np.asarray(prediction["lower"], float)
    hi = np.asarray(prediction["upper"], float)
    truth = np.asarray([d["vaf_true"] for d in future_draws], float).T  # clones x draws
    if "clones" in prediction:
        truth = truth[np.asarray(prediction["clones"], int)]
    err = mean - truth
    inside = (truth >= lo) & (truth <= hi)
    horizons = np.asarray(prediction["days"], float) - float(
        np.asarray([d["day"] for d in future_draws], float).min()
    )
    by_horizon = {}
    for j, h in enumerate(np.asarray(prediction["days"], float)):
        by_horizon[f"{int(round(h))}d"] = {
            "mae": float(np.mean(np.abs(err[:, j]))),
            "coverage": float(np.mean(inside[:, j])),
        }
    return {
        "abstain": False,
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "coverage": float(np.mean(inside)),
        "mean_interval_width": float(np.mean(hi - lo)),
        "n_clone_draws": int(truth.size),
        "by_horizon": by_horizon,
        "horizon_offsets": horizons.tolist(),
    }


def blind_challenge(
    cut_index: int = 3,
    seed: int = 0,
    assay: Optional[Assay] = None,
) -> Dict[str, object]:
    """One complete blind forecast: predict, LOCK, then reveal and score."""
    assay = assay or Assay(depth=800, shedding_cv=0.0, dropout=0.0, jitter_days=0.0)
    rng = np.random.default_rng(seed)
    days = np.arange(0.0, 180.0, 30.0)
    burden = 0.2 + 0.6 * (days / 180.0)
    weights = rng.dirichlet(np.full(SUBCLONES, 0.4))
    record = observe_subclones(days, weights, burden, assay, seed=seed)
    past = [d for d in record["draws"][: cut_index + 1] if not d["missing"]]
    future = record["draws"][cut_index + 1 :]

    def aggregate(draws: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
        """Collapse sub-clones into total tumour-derived VAF.

        This is the quantity the assay can actually resolve: pooled alternate reads are
        of order 100, whereas a single sub-clone of a 1,000-way Dirichlet split is
        expected to contribute well under one read per draw. Forecasting per clone at
        that depth is not identifiable, and the harness says so rather than pretending.
        """
        out: List[Dict[str, object]] = []
        for d in draws:
            alt = float(np.asarray(d["alt"], float).sum())
            out.append(
                {
                    "day": d["day"],
                    "depth": float(d["depth"]),
                    "alt": [alt],
                    "vaf_observed": [float(np.asarray(d["vaf_observed"], float).sum())],
                    "vaf_true": [float(np.asarray(d["vaf_true"], float).sum())],
                    "detected": [alt >= 2.0],
                    "missing": bool(d["missing"]),
                }
            )
        return out

    prediction = predict_future(aggregate(past), [d["day"] for d in future])
    locked = json.dumps(prediction, sort_keys=True)  # the lock: bytes are fixed here
    score = score_forecast(prediction, aggregate(future))
    # Per-clone resolution is attempted and reported separately: its abstention is a
    # finding about identifiability, not a failure of the aggregate forecast.
    per_clone = predict_future(past, [d["day"] for d in future])
    per_clone_score = None if per_clone.get("abstain") else score_forecast(per_clone, future)
    return {
        "level": 3,
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "protocol": "predict from past draws only, lock, then reveal and score",
        "target": "total tumour-derived VAF, aggregated over sub-clones",
        "locked_prediction_sha_len": len(locked),
        "locked_prediction": prediction,
        "score": score,
        "per_clone": {
            "abstain": bool(per_clone.get("abstain")),
            "reason": per_clone.get("reason"),
            "n_clones": per_clone.get("n_clones"),
            "n_excluded_unidentifiable": per_clone.get("n_excluded_unidentifiable"),
            "n_excluded_imprecise": per_clone.get("n_excluded_imprecise"),
            "score": per_clone_score,
        },
        "train_on_test_answers": False,
        "seed": seed,
    }


def _aggregate_series(draws: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
    """Collapse sub-clones into one total-VAF series (the identifiable quantity)."""
    out: List[Dict[str, object]] = []
    for d in draws:
        alt = float(np.asarray(d["alt"], float).sum())
        out.append(
            {
                "day": float(d["day"]),
                "depth": float(d["depth"]),
                "alt": [alt],
                "detected": [alt >= 2.0],
            }
        )
    return out


def _glm_trend(draws: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """Quasi-binomial logistic trend for a single (aggregate) series."""
    t = np.asarray([float(d["day"]) for d in draws], float)
    alt = np.asarray([float(np.asarray(d["alt"], float).sum()) for d in draws], float)
    depth = np.asarray([float(d["depth"]) for d in draws], float)
    t_bar = float(t.mean())
    X = np.column_stack([np.ones_like(t), t - t_bar])
    beta = np.zeros(2)
    for _ in range(80):
        eta = X @ beta
        p = _sigmoid(eta)
        w = depth * p * (1.0 - p)
        z = eta + (alt / depth - p) / np.maximum(p * (1.0 - p), 1e-9)
        XW = X * w[:, None]
        new = np.linalg.solve(X.T @ XW + 1e-6 * np.eye(2), XW.T @ z)
        converged = float(np.max(np.abs(new - beta))) < 1e-9
        beta = new
        if converged:
            break
    p = _sigmoid(X @ beta)
    w = depth * p * (1.0 - p)
    pearson = float(np.sum((alt / depth - p) ** 2 * depth / np.maximum(p * (1.0 - p), 1e-12)))
    df = max(1, len(t) - 2)
    phi = min(25.0, max(1.0, pearson / df))
    cov = phi * np.linalg.inv(X.T @ (X * w[:, None]) + 1e-6 * np.eye(2))
    return {"beta": beta, "cov": cov, "t_bar": t_bar, "n": len(t), "phi": phi}


def _slope_prior(fits: Sequence[Mapping[str, object]]) -> Dict[str, float]:
    """Method-of-moments normal prior for the slope across synthetic runs.

    ``tau^2 = max(between-run variance - mean within-run variance, 0)``: the
    between-run spread is only usable as prior variance after removing the noise a
    single run's own fit already carries.
    """
    slopes = np.asarray([float(f["beta"][1]) for f in fits], float)
    within = np.asarray([float(f["cov"][1, 1]) for f in fits], float)
    between = float(np.var(slopes, ddof=1)) if len(slopes) > 1 else 0.0
    return {
        "mu": float(np.mean(slopes)),
        "tau2": float(max(between - float(np.mean(within)), 1e-8)),
        "n_train": int(len(slopes)),
    }


def _forecast_from_fit(
    fit: Mapping[str, object],
    days: Sequence[float],
    prior: Optional[Mapping[str, float]] = None,
) -> Dict[str, object]:
    """Forecast from a fitted trend, optionally shrinking the slope toward a prior."""
    beta = np.asarray(fit["beta"], float).copy()
    cov = np.asarray(fit["cov"], float).copy()
    if prior is not None:
        se2 = float(cov[1, 1])
        tau2 = float(prior["tau2"])
        weight = (1.0 / se2) / (1.0 / se2 + 1.0 / tau2)
        beta[1] = weight * beta[1] + (1.0 - weight) * float(prior["mu"])
        cov[1, 1] = 1.0 / (1.0 / se2 + 1.0 / tau2)
    t_bar = float(fit["t_bar"])
    multiplier = _t_critical(int(fit["n"]))
    x = np.asarray(days, float) - t_bar
    eta = beta[0] + beta[1] * x
    var = cov[0, 0] + 2.0 * x * cov[0, 1] + (x ** 2) * cov[1, 1]
    half = multiplier * np.sqrt(np.clip(var, 1e-12, None))
    return {
        "mean": _sigmoid(eta),
        "lower": _sigmoid(eta - half),
        "upper": _sigmoid(eta + half),
    }


def _score_single(prediction: Mapping[str, object], truth: Sequence[float]) -> Dict[str, float]:
    mean = np.asarray(prediction["mean"], float)
    lo = np.asarray(prediction["lower"], float)
    hi = np.asarray(prediction["upper"], float)
    t = np.asarray(truth, float)
    return {
        "mae": float(np.mean(np.abs(mean - t))),
        "coverage": float(np.mean((t >= lo) & (t <= hi))),
        "width": float(np.mean(hi - lo)),
    }


def _logistic_fit(draws: Sequence[Mapping[str, object]]) -> Optional[Dict[str, object]]:
    """Fit logistic growth to the aggregate VAF series.

    The model is ``y(t) = 1 / (b0 + b1 * exp(-r t))``, i.e. logistic growth toward an
    asymptote. For a fixed ``r`` the reciprocal is linear in ``(b0, b1)``, so ``r`` is
    chosen on a grid by weighted least squares and the coefficients solved exactly. This
    is what makes the forecast mechanistic rather than a straight line in logit space:
    growth decelerates as the tumour approaches its carrying capacity.
    """
    t = np.asarray([float(d["day"]) for d in draws], float)
    alt = np.asarray([float(np.asarray(d["alt"], float).sum()) for d in draws], float)
    depth = np.asarray([float(d["depth"]) for d in draws], float)
    y = alt / np.maximum(depth, 1.0)
    if len(t) < 4 or float(np.min(y)) <= 0.0:
        return None
    inv = 1.0 / np.maximum(y, 1e-9)
    grid = np.linspace(1e-5, 0.05, 200)
    best: Optional[Tuple[float, np.ndarray, float]] = None
    sses = np.empty_like(grid)
    for i, r in enumerate(grid):
        e = np.exp(-r * t)
        X = np.column_stack([np.ones_like(t), e])
        WX = X * depth[:, None]
        beta = np.linalg.solve(X.T @ WX + 1e-12 * np.eye(2), WX.T @ inv)
        pred = 1.0 / np.maximum(X @ beta, 1e-9)
        sse = float(np.sum(depth * (y - pred) ** 2))
        sses[i] = sse
        if best is None or sse < best[2]:
            best = (float(r), beta, sse)
    assert best is not None
    r_best, beta_best, sse_best = best
    df = max(1, len(t) - 3)
    resid = y - 1.0 / np.maximum(
        np.column_stack([np.ones_like(t), np.exp(-r_best * t)]) @ beta_best, 1e-9
    )
    sigma = float(np.sqrt(np.sum(depth * resid ** 2) / max(np.sum(depth), 1e-9) * len(t) / df))
    profile = grid[sses <= sse_best * (1.0 + 1.0 / df)]
    se_r = float((profile.max() - profile.min()) / 2.0) if profile.size > 1 else float(grid[1] - grid[0])
    return {
        "r": r_best,
        "beta": beta_best,
        "sigma": max(sigma, 1e-6),
        "se_r": max(se_r, 1e-6),
        "n": len(t),
    }


def _forecast_logistic(
    fit: Mapping[str, object],
    days: Sequence[float],
    r_prior: Optional[Mapping[str, float]] = None,
) -> Dict[str, object]:
    """Forecast from a logistic fit, optionally pooling the growth rate."""
    r = float(fit["r"])
    se_r = float(fit["se_r"])
    if r_prior is not None:
        tau2 = float(r_prior["tau2"])
        weight = (1.0 / se_r ** 2) / (1.0 / se_r ** 2 + 1.0 / tau2)
        r = weight * r + (1.0 - weight) * float(r_prior["mu"])
        se_r = float(np.sqrt(1.0 / (1.0 / se_r ** 2 + 1.0 / tau2)))
    beta = np.asarray(fit["beta"], float)
    t = np.asarray(days, float)
    decay = np.exp(-r * t)
    denom = np.maximum(beta[0] + beta[1] * decay, 1e-9)
    mean = np.clip(1.0 / denom, 0.0, 1.0)
    # Propagate both the residual scatter and the uncertainty in r itself.
    dy_dr = beta[1] * t * decay / (denom ** 2)
    sigma = float(fit["sigma"])
    var = sigma ** 2 + (dy_dr ** 2) * (se_r ** 2)
    half = _t_critical(int(fit["n"])) * np.sqrt(np.clip(var, 1e-12, None))
    return {
        "mean": mean,
        "lower": np.clip(mean - half, 0.0, 1.0),
        "upper": np.clip(mean + half, 0.0, 1.0),
        "r": r,
        "se_r": se_r,
    }


def _r_prior(fits: Sequence[Mapping[str, object]]) -> Dict[str, float]:
    rs = np.asarray([float(f["r"]) for f in fits], float)
    within = np.asarray([float(f["se_r"]) ** 2 for f in fits], float)
    between = float(np.var(rs, ddof=1)) if len(rs) > 1 else 0.0
    return {
        "mu": float(np.mean(rs)),
        "tau2": float(max(between - float(np.mean(within)), 1e-8)),
        "n_train": int(len(rs)),
    }


def blind_cohort_mechanistic(
    n_synthetic_runs: int = 24,
    *,
    cut_index: int = 3,
    seed: int = 0,
    assay: Optional[Assay] = None,
) -> Dict[str, object]:
    """Blind comparison of linear-logit, logistic, and pooled-logistic forecasts.

    Same synthetic-run-level split as :func:`blind_cohort_hierarchical`, so the three arms are
    scored on identical held-out synthetic runs and days. The decision rule is declared here,
    before the run: among arms whose coverage is within 0.05 of the best coverage and at
    least 0.70, adopt the one with the lowest MAE. Width is reported but cannot buy a
    win on its own.
    """
    assay = assay or Assay(depth=800, shedding_cv=0.0, dropout=0.0, jitter_days=0.0)
    days = np.arange(0.0, 180.0, 30.0)
    burden = 0.2 + 0.6 * (days / 180.0)
    prepared = []
    for i in range(n_synthetic_runs):
        rng = np.random.default_rng(seed + i)
        weights = rng.dirichlet(np.full(SUBCLONES, 0.4))
        record = observe_subclones(days, weights, burden, assay, seed=seed + i)
        past = [d for d in record["draws"][: cut_index + 1] if not d["missing"]]
        future = record["draws"][cut_index + 1 :]
        agg = _aggregate_series(past)
        lin = _glm_trend(agg)
        logi = _logistic_fit(agg)
        if logi is None:
            continue
        prepared.append(
            {
                "index": i,
                "linear": lin,
                "logistic": logi,
                "days": [float(d["day"]) for d in future],
                "truth": [float(np.asarray(d["vaf_true"], float).sum()) for d in future],
            }
        )
    train = [p for p in prepared if p["index"] % 2 == 0]
    test = [p for p in prepared if p["index"] % 2 == 1]
    if not train or not test:
        return {
            "evidence_kind": SYNTHETIC,
            "clinical_benefit": "UNKNOWN",
            "abstain": True,
            "reason": "not enough synthetic runs on both sides of the split",
        }
    prior = _r_prior([p["logistic"] for p in train])
    rows = []
    for p in test:
        arms = {
            "linear_logit": _score_single(
                {k: v for k, v in _forecast_from_fit(p["linear"], p["days"]).items()}, p["truth"]
            ),
            "logistic": _score_single(_forecast_logistic(p["logistic"], p["days"]), p["truth"]),
            "logistic_pooled": _score_single(
                _forecast_logistic(p["logistic"], p["days"], prior), p["truth"]
            ),
        }
        rows.append({"synthetic_run": p["index"], **arms})

    def summarise(key: str) -> Dict[str, float]:
        return {
            "mae": float(np.mean([r[key]["mae"] for r in rows])),
            "coverage": float(np.mean([r[key]["coverage"] for r in rows])),
            "width": float(np.mean([r[key]["width"] for r in rows])),
        }

    summary = {k: summarise(k) for k in ("linear_logit", "logistic", "logistic_pooled")}
    best_coverage = max(v["coverage"] for v in summary.values())
    eligible = [
        k
        for k, v in summary.items()
        if v["coverage"] >= 0.70 and v["coverage"] >= best_coverage - 0.05
    ]
    adopted = min(eligible, key=lambda k: summary[k]["mae"]) if eligible else "none"
    return {
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "protocol": "synthetic-run-level split; three forecast models on identical held-out synthetic runs",
        "n_train": len(train),
        "n_test": len(test),
        "r_prior": prior,
        "arms": summary,
        "adopted": adopted,
        "decision": (
            f"ADOPT_{adopted.upper()}" if adopted != "none" else "NO_ARM_MET_COVERAGE_GATE"
        ),
        "decision_rule": (
            "among arms with coverage >= 0.70 and within 0.05 of the best coverage, take "
            "the lowest MAE; width alone cannot win"
        ),
        "rows": rows,
        "train_test_run_level_disjoint": True,
    }


#: Distinct burden trajectories used to probe where the forecaster stops working.
#: Functions map day -> tumour burden as a fraction of carrying capacity. These are
#: deliberately NOT the linear ramp the forecaster was validated on.
BIOLOGY_SCENARIOS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "linear_ramp": lambda t: 0.2 + 0.6 * t / 180.0,
    "exponential": lambda t: 0.2 * np.exp(0.009 * t),
    "logistic": lambda t: 1.0 / (1.0 + 4.0 * np.exp(-0.035 * t)),
    "saturating": lambda t: 0.2 + 0.55 * (1.0 - np.exp(-t / 45.0)),
    "slow_linear": lambda t: 0.15 + 0.25 * t / 180.0,
}


#: Growth laws the forecaster has actually been validated on, and those it has not.
#: Declared before measuring abstention, not inferred from the detector's output.
ENVELOPE_IN = ("linear_ramp", "exponential", "slow_linear")
ENVELOPE_OUT = ("logistic", "saturating")


def _loo_zscores(draws: Sequence[Mapping[str, object]]) -> List[float]:
    """Standardised leave-one-out residuals of the linear-logit fit on past draws."""
    zs: List[float] = []
    # Hold out interior draws only: an endpoint is extrapolation beyond the training
    # window, which tests the horizon rather than whether the shape is reproducible.
    for i in range(1, len(draws) - 1):
        train = [d for j, d in enumerate(draws) if j != i]
        if len(train) < 3:
            continue
        fit = _glm_trend(_aggregate_series(train))
        forecast = _forecast_from_fit(fit, [float(draws[i]["day"])])
        pred = float(forecast["mean"][0])
        t_mult = max(_t_critical(int(fit["n"])), 1e-9)
        sd = max((float(forecast["upper"][0]) - pred) / t_mult, 1e-6)
        y = float(np.asarray(draws[i]["alt"], float).sum()) / float(draws[i]["depth"])
        zs.append((pred - y) / sd)
    return zs


def envelope_flag(
    draws: Sequence[Mapping[str, object]],
    *,
    max_abs_z: float = 2.0,
    max_mean_z: float = 1.5,
) -> Dict[str, object]:
    """Abstain when past draws are inconsistent with the fitted growth model.

    The test is calibration in miniature: fit on three draws, predict the fourth, and ask
    how many standard errors away the held-out observation is. A trajectory the model
    cannot reproduce at a point it has already seen is one it must not extrapolate.
    """
    zs = _loo_zscores(draws)
    if not zs:
        return {"abstain": True, "reason": "insufficient draws", "max_abs_z": None}
    worst = float(np.max(np.abs(zs)))
    if worst > max_abs_z:
        return {
            "abstain": True,
            "reason": "held-out draw inconsistent with the linear-logit growth model",
            "max_abs_z": worst,
        }
    if abs(float(np.mean(zs))) > max_mean_z:
        return {
            "abstain": True,
            "reason": "systematic one-sided bias on held-out draws",
            "max_abs_z": worst,
        }
    return {"abstain": False, "reason": "within validated envelope", "max_abs_z": worst}


def blind_envelope_abstention(
    n_synthetic_runs: int = 12,
    *,
    seed: int = 0,
    depths: Sequence[int] = (800, 2000),
    min_appropriate: float = 0.75,
    max_false: float = 0.10,
    max_abs_z: float = 2.0,
    max_mean_z: float = 1.5,
    sampling_days: float = 30.0,
    cut_day: float = 90.0,
) -> Dict[str, object]:
    """Score the envelope check on scenarios declared in and out of the envelope."""
    days = np.arange(0.0, 180.0, float(sampling_days))
    rows: List[Dict[str, object]] = []
    for name, growth in BIOLOGY_SCENARIOS.items():
        burden = np.clip(np.asarray(growth(days), float), 0.01, 1.0)
        for depth in depths:
            assay = Assay(depth=int(depth), shedding_cv=0.0, dropout=0.0, jitter_days=0.0)
            flags = 0
            n = 0
            for i in range(n_synthetic_runs):
                rng = np.random.default_rng(seed + i)
                weights = rng.dirichlet(np.full(SUBCLONES, 0.4))
                record = observe_subclones(days, weights, burden, assay, seed=seed + i)
                past = [
                    d for d in record["draws"]
                    if float(d["day"]) <= cut_day and not d["missing"]
                ]
                if len(past) < 4:
                    continue
                n += 1
                flags += int(
                    bool(
                        envelope_flag(
                            past, max_abs_z=max_abs_z, max_mean_z=max_mean_z
                        )["abstain"]
                    )
                )
            rows.append(
                {
                    "scenario": name,
                    "depth": int(depth),
                    "in_envelope": name in ENVELOPE_IN,
                    "n_synthetic_runs": n,
                    "abstention_rate": (flags / n) if n else float("nan"),
                }
            )
    out_rows = [r for r in rows if not r["in_envelope"]]
    in_rows = [r for r in rows if r["in_envelope"]]
    appropriate = (
        float(np.mean([r["abstention_rate"] for r in out_rows])) if out_rows else float("nan")
    )
    false_rate = (
        float(np.mean([r["abstention_rate"] for r in in_rows])) if in_rows else float("nan")
    )
    passed = bool(appropriate >= min_appropriate and false_rate <= max_false)
    return {
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "in_envelope_scenarios": list(ENVELOPE_IN),
        "out_of_envelope_scenarios": list(ENVELOPE_OUT),
        "appropriate_abstention_rate": appropriate,
        "false_abstention_rate": false_rate,
        "rows": rows,
        "thresholds": {"min_appropriate": min_appropriate, "max_false": max_false},
        "passed": passed,
        "decision": "ENVELOPE_CHECK_USABLE" if passed else "ENVELOPE_CHECK_UNUSABLE",
    }


def _vaf_linear_fit(draws: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """Weighted least-squares straight line on the VAF scale (constant accretion)."""
    t = np.asarray([float(d["day"]) for d in draws], float)
    y = np.asarray(
        [float(np.asarray(d["alt"], float).sum()) / float(d["depth"]) for d in draws],
        float,
    )
    w = np.asarray([float(d["depth"]) for d in draws], float)
    X = np.column_stack([np.ones_like(t), t])
    xtwx = X.T @ (X * w[:, None])
    beta = np.linalg.solve(xtwx + 1e-12 * np.eye(2), X.T @ (w * y))
    resid = y - X @ beta
    df = max(1, len(t) - 2)
    sigma = float(np.sqrt(np.sum(w * resid ** 2) / max(np.sum(w), 1e-9) * len(t) / df))
    return {
        "beta": beta,
        "sigma": max(sigma, 1e-6),
        "xtwx_inv": np.linalg.inv(xtwx + 1e-12 * np.eye(2)),
        "n": len(t),
    }


def _forecast_vaf_linear(
    fit: Mapping[str, object], days: Sequence[float]
) -> Dict[str, object]:
    beta = np.asarray(fit["beta"], float)
    t = np.asarray(days, float)
    X = np.column_stack([np.ones_like(t), t])
    mean = np.clip(X @ beta, 0.0, 1.0)
    xtwx_inv = np.asarray(fit["xtwx_inv"], float)
    leverage = np.einsum("ij,jk,ik->i", X, xtwx_inv, X)
    sd = float(fit["sigma"]) * np.sqrt(np.clip(1.0 + leverage, 1e-9, None))
    half = _t_critical(int(fit["n"])) * sd
    return {"mean": mean, "lower": np.clip(mean - half, 0, 1), "upper": np.clip(mean + half, 0, 1)}


def _weighted_sse(
    draws: Sequence[Mapping[str, object]], mean: Sequence[float]
) -> float:
    y = np.asarray(
        [float(np.asarray(d["alt"], float).sum()) / float(d["depth"]) for d in draws],
        float,
    )
    w = np.asarray([float(d["depth"]) for d in draws], float)
    return float(np.sum(w * (y - np.asarray(mean, float)) ** 2)) + 1e-12


def _mixture_forecast(
    draws: Sequence[Mapping[str, object]], days: Sequence[float]
) -> Dict[str, object]:
    """Fit several growth laws and widen intervals where they disagree.

    Weights are AIC-style, from each model's weighted fit error at the observed draws.
    The predictive variance is the law-of-total-variance mixture: within-model variance
    plus the spread of the model means. Disagreement therefore widens the interval
    instead of being hidden behind one model's confidence.
    """
    obs_days = [float(d["day"]) for d in draws]
    comps: List[Dict[str, object]] = []

    lin = _glm_trend(_aggregate_series(draws))
    f_obs = _forecast_from_fit(lin, obs_days)
    f_fut = _forecast_from_fit(lin, days)
    t_mult = max(_t_critical(int(lin["n"])), 1e-9)
    comps.append(
        {
            "name": "logit_linear",
            "k": 2,
            "mean": np.asarray(f_fut["mean"], float),
            "sd": np.maximum((np.asarray(f_fut["upper"], float) - np.asarray(f_fut["mean"], float)) / t_mult, 1e-6),
            "sse": _weighted_sse(draws, f_obs["mean"]),
        }
    )
    logi = _logistic_fit(draws)
    if logi is not None:
        g_obs = _forecast_logistic(logi, obs_days)
        g_fut = _forecast_logistic(logi, days)
        tm = max(_t_critical(int(logi["n"])), 1e-9)
        comps.append(
            {
                "name": "logistic",
                "k": 3,
                "mean": np.asarray(g_fut["mean"], float),
                "sd": np.maximum((np.asarray(g_fut["upper"], float) - np.asarray(g_fut["mean"], float)) / tm, 1e-6),
                "sse": _weighted_sse(draws, g_obs["mean"]),
            }
        )
    vaf = _vaf_linear_fit(draws)
    v_obs = _forecast_vaf_linear(vaf, obs_days)
    v_fut = _forecast_vaf_linear(vaf, days)
    tm = max(_t_critical(int(vaf["n"])), 1e-9)
    comps.append(
        {
            "name": "vaf_linear",
            "k": 2,
            "mean": np.asarray(v_fut["mean"], float),
            "sd": np.maximum((np.asarray(v_fut["upper"], float) - np.asarray(v_fut["mean"], float)) / tm, 1e-6),
            "sse": _weighted_sse(draws, v_obs["mean"]),
        }
    )

    n = len(draws)
    aic = np.asarray(
        [n * np.log(max(float(c["sse"]), 1e-12) / n) + 2 * int(c["k"]) for c in comps],
        float,
    )
    w = np.exp(-0.5 * (aic - np.min(aic)))
    w = w / np.sum(w)
    means = np.vstack([np.asarray(c["mean"], float) for c in comps])
    sds = np.vstack([np.asarray(c["sd"], float) for c in comps])
    mean = w @ means
    var = w @ (sds ** 2 + means ** 2) - mean ** 2
    half = _t_critical(n) * np.sqrt(np.clip(var, 1e-12, None))
    return {
        "mean": mean,
        "lower": np.clip(mean - half, 0.0, 1.0),
        "upper": np.clip(mean + half, 0.0, 1.0),
        "weights": {c["name"]: float(wi) for c, wi in zip(comps, w)},
    }


def blind_model_average(
    n_synthetic_runs: int = 12,
    *,
    seed: int = 0,
    depths: Sequence[int] = (800, 2000),
    min_coverage: float = 0.70,
    max_width_ratio: float = 1.5,
) -> Dict[str, object]:
    """Stress-test mixture intervals against the single-model forecaster."""
    days = np.arange(0.0, 180.0, 30.0)
    rows: List[Dict[str, object]] = []
    for name, growth in BIOLOGY_SCENARIOS.items():
        burden = np.clip(np.asarray(growth(days), float), 0.01, 1.0)
        for depth in depths:
            assay = Assay(depth=int(depth), shedding_cv=0.0, dropout=0.0, jitter_days=0.0)
            single_scores = []
            mix_scores = []
            weights: List[Dict[str, float]] = []
            for i in range(n_synthetic_runs):
                rng = np.random.default_rng(seed + i)
                weights_dir = rng.dirichlet(np.full(SUBCLONES, 0.4))
                record = observe_subclones(days, weights_dir, burden, assay, seed=seed + i)
                past = [d for d in record["draws"][:4] if not d["missing"]]
                future = record["draws"][4:]
                if len(past) < 3:
                    continue
                future_days = [float(d["day"]) for d in future]
                truth = [float(np.asarray(d["vaf_true"], float).sum()) for d in future]
                single = _forecast_from_fit(_glm_trend(_aggregate_series(past)), future_days)
                mix = _mixture_forecast(past, future_days)
                single_scores.append(_score_single(single, truth))
                mix_scores.append(_score_single(mix, truth))
                weights.append(mix["weights"])
            if not single_scores:
                continue
            s_cov = float(np.mean([s["coverage"] for s in single_scores]))
            m_cov = float(np.mean([s["coverage"] for s in mix_scores]))
            s_width = float(np.mean([s["width"] for s in single_scores]))
            m_width = float(np.mean([s["width"] for s in mix_scores]))
            rows.append(
                {
                    "scenario": name,
                    "depth": int(depth),
                    "n_synthetic_runs": len(single_scores),
                    "single_coverage": s_cov,
                    "single_width": s_width,
                    "mixture_coverage": m_cov,
                    "mixture_width": m_width,
                    "width_ratio": m_width / max(s_width, 1e-12),
                    "mean_weights": {
                        k: float(np.mean([w[k] for w in weights])) for k in weights[0]
                    } if weights else {},
                    "passed": bool(m_cov >= min_coverage and m_width <= max_width_ratio * s_width),
                }
            )
    failures = [r for r in rows if not r["passed"]]
    return {
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "rule": (
            "every scenario must reach the coverage floor WITHOUT paying more than "
            "1.5x the single-model width"
        ),
        "thresholds": {"min_coverage": min_coverage, "max_width_ratio": max_width_ratio},
        "rows": rows,
        "failures": [
            {
                "scenario": r["scenario"],
                "depth": r["depth"],
                "coverage": r["mixture_coverage"],
                "width_ratio": r["width_ratio"],
            }
            for r in failures
        ],
        "passed": bool(rows) and not failures,
        "decision": "MODEL_AVERAGE_ACCEPTED" if rows and not failures else "MODEL_AVERAGE_REJECTED",
    }


#: Forecast models compared in the rolling-origin benchmark.
FORECAST_MODELS = ("logit_linear", "vaf_linear", "logistic")


def _model_forecast(
    draws: Sequence[Mapping[str, object]], days: Sequence[float], model: str
) -> Optional[Dict[str, object]]:
    if model == "logit_linear":
        return _forecast_from_fit(_glm_trend(_aggregate_series(draws)), days)
    if model == "vaf_linear":
        return _forecast_vaf_linear(_vaf_linear_fit(draws), days)
    if model == "logistic":
        fit = _logistic_fit(draws)
        return _forecast_logistic(fit, days) if fit is not None else None
    raise ValueError(f"unknown model: {model}")


def rolling_origin_benchmark(
    n_synthetic_runs: int = 6,
    *,
    seed: int = 0,
    origins: Sequence[float] = (60.0, 90.0, 120.0),
    horizons: Sequence[float] = (30.0, 60.0),
    depth: int = 2000,
    min_coverage: float = 0.70,
) -> Dict[str, object]:
    """Rolling-origin, multi-horizon, multi-model forecast benchmark.

    Each origin uses only draws at or before that day; the target is a single later draw.
    No model sees the target before scoring. A model passes only if coverage holds at every
    origin and horizon, so a good one-step score cannot hide a bad two-step score.
    """
    days = np.arange(0.0, 181.0, 30.0)
    rows: List[Dict[str, object]] = []
    for origin in origins:
        for horizon in horizons:
            target_day = float(origin) + float(horizon)
            for name, growth in BIOLOGY_SCENARIOS.items():
                burden = np.clip(np.asarray(growth(days), float), 0.01, 1.0)
                assay = Assay(depth=int(depth), shedding_cv=0.0, dropout=0.0, jitter_days=0.0)
                scores: Dict[str, List[Dict[str, float]]] = {m: [] for m in FORECAST_MODELS}
                for i in range(n_synthetic_runs):
                    rng = np.random.default_rng(seed + i)
                    weights = rng.dirichlet(np.full(SUBCLONES, 0.4))
                    record = observe_subclones(days, weights, burden, assay, seed=seed + i)
                    past = [
                        d for d in record["draws"]
                        if float(d["day"]) <= float(origin) and not d["missing"]
                    ]
                    target = [
                        d for d in record["draws"]
                        if abs(float(d["day"]) - target_day) < 1e-6 and not d["missing"]
                    ]
                    if len(past) < 3 or not target:
                        continue
                    truth = [float(np.asarray(target[0]["vaf_true"], float).sum())]
                    for m in FORECAST_MODELS:
                        forecast = _model_forecast(past, [target_day], m)
                        if forecast is not None:
                            scores[m].append(_score_single(forecast, truth))
                for m, ss in scores.items():
                    if not ss:
                        continue
                    cov = float(np.mean([s["coverage"] for s in ss]))
                    rows.append(
                        {
                            "origin_day": float(origin),
                            "horizon_days": float(horizon),
                            "scenario": name,
                            "model": m,
                            "n": len(ss),
                            "coverage": cov,
                            "mae": float(np.mean([s["mae"] for s in ss])),
                            "width": float(np.mean([s["width"] for s in ss])),
                            "passed": bool(cov >= min_coverage),
                        }
                    )
    summary = {}
    for m in FORECAST_MODELS:
        rs = [r for r in rows if r["model"] == m]
        if not rs:
            continue
        summary[m] = {
            "min_coverage": float(np.min([r["coverage"] for r in rs])),
            "mean_mae": float(np.mean([r["mae"] for r in rs])),
            "mean_width": float(np.mean([r["width"] for r in rs])),
            "passed": bool(all(bool(r["passed"]) for r in rs)),
        }
    passing = [m for m, s in summary.items() if s["passed"]]
    return {
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "protocol": "rolling origin; targets are later draws never seen by any model",
        "threshold": float(min_coverage),
        "rows": rows,
        "summary": summary,
        "passing_models": passing,
        "decision": (
            "MODEL_PASSES_ALL_HORIZONS" if passing else "NO_MODEL_PASSES_ALL_HORIZONS"
        ),
    }


def sampling_density_sweep(
    n_synthetic_runs: int = 8,
    *,
    seed: int = 0,
    densities: Sequence[int] = (4, 6, 8, 10, 12),
    depths: Sequence[int] = (800, 2000),
    min_coverage: float = 0.70,
) -> Dict[str, object]:
    """Ask how many draws are needed before the forecast becomes reliable.

    The observation window is held fixed at days 0-90 and only the sampling interval
    changes, so this isolates information density from follow-up length. A density
    "succeeds" only if every scenario reaches the coverage floor at that density.
    """
    rows: List[Dict[str, object]] = []
    for k in densities:
        if k < 3:
            continue
        interval = 90.0 / (k - 1)
        days = np.arange(0.0, 180.0 + 1e-9, interval)
        for name, growth in BIOLOGY_SCENARIOS.items():
            burden = np.clip(np.asarray(growth(days), float), 0.01, 1.0)
            for depth in depths:
                assay = Assay(depth=int(depth), shedding_cv=0.0, dropout=0.0, jitter_days=0.0)
                scores = []
                concentrations = []
                for i in range(n_synthetic_runs):
                    rng = np.random.default_rng(seed + i)
                    weights = rng.dirichlet(np.full(SUBCLONES, 0.4))
                    record = observe_subclones(days, weights, burden, assay, seed=seed + i)
                    past = [
                        d for d in record["draws"]
                        if float(d["day"]) <= 90.0 and not d["missing"]
                    ]
                    future = [d for d in record["draws"] if float(d["day"]) > 90.0]
                    if len(past) < 3 or not future:
                        continue
                    fit = _glm_trend(_aggregate_series(past))
                    pred = _forecast_from_fit(fit, [float(d["day"]) for d in future])
                    truth = [float(np.asarray(d["vaf_true"], float).sum()) for d in future]
                    scores.append(_score_single(pred, truth))
                    mix = _mixture_forecast(past, [float(future[0]["day"])])
                    concentrations.append(max(mix["weights"].values()))
                if not scores:
                    continue
                rows.append(
                    {
                        "n_draws": k,
                        "interval_days": interval,
                        "scenario": name,
                        "depth": int(depth),
                        "n_synthetic_runs": len(scores),
                        "coverage": float(np.mean([s["coverage"] for s in scores])),
                        "mae": float(np.mean([s["mae"] for s in scores])),
                        "width": float(np.mean([s["width"] for s in scores])),
                        "max_model_weight": float(np.mean(concentrations)),
                    }
                )
    by_density: Dict[int, List[Dict[str, object]]] = {}
    for row in rows:
        by_density.setdefault(int(row["n_draws"]), []).append(row)
    passing = [
        k
        for k, rs in sorted(by_density.items())
        if rs and all(float(r["coverage"]) >= min_coverage for r in rs)
    ]
    return {
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "protocol": "observation window fixed at days 0-90; only the sampling interval varies",
        "threshold": float(min_coverage),
        "rows": rows,
        "passing_densities": passing,
        "threshold_density": passing[0] if passing else None,
        "decision": (
            f"THRESHOLD_AT_{passing[0]}_DRAWS" if passing else "NO_DENSITY_UP_TO_MAX"
        ),
    }


def blind_stress_biology(
    n_synthetic_runs: int = 12,
    *,
    seed: int = 0,
    depths: Sequence[int] = (800, 2000),
    min_coverage: float = 0.70,
) -> Dict[str, object]:
    """Probe the incumbent forecaster across different growth laws.

    No model is trained here; this asks where the validated model's intervals stop
    covering. Each scenario is scored separately, and the threshold is fixed in the
    signature (0.70) rather than chosen after seeing the results.
    """
    days = np.arange(0.0, 180.0, 30.0)
    rows: List[Dict[str, object]] = []
    for name, growth in BIOLOGY_SCENARIOS.items():
        burden = np.clip(np.asarray(growth(days), float), 0.01, 1.0)
        for depth in depths:
            assay = Assay(depth=int(depth), shedding_cv=0.0, dropout=0.0, jitter_days=0.0)
            scores = []
            for i in range(n_synthetic_runs):
                rng = np.random.default_rng(seed + i)
                weights = rng.dirichlet(np.full(SUBCLONES, 0.4))
                record = observe_subclones(days, weights, burden, assay, seed=seed + i)
                past = [d for d in record["draws"][:4] if not d["missing"]]
                future = record["draws"][4:]
                if len(past) < 3:
                    continue
                fit = _glm_trend(_aggregate_series(past))
                pred = _forecast_from_fit(fit, [float(d["day"]) for d in future])
                truth = [float(np.asarray(d["vaf_true"], float).sum()) for d in future]
                scores.append(_score_single(pred, truth))
            if not scores:
                continue
            coverage = float(np.mean([s["coverage"] for s in scores]))
            rows.append(
                {
                    "scenario": name,
                    "depth": int(depth),
                    "n_synthetic_runs": len(scores),
                    "coverage": coverage,
                    "mae": float(np.mean([s["mae"] for s in scores])),
                    "width": float(np.mean([s["width"] for s in scores])),
                    "passed": bool(coverage >= min_coverage),
                }
            )
    failures = [r for r in rows if not r["passed"]]
    return {
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "note": (
            "no training is involved; this is a robustness sweep of the incumbent model "
            "across growth laws it was not validated on"
        ),
        "threshold": float(min_coverage),
        "rows": rows,
        "min_coverage": float(min(r["coverage"] for r in rows)) if rows else float("nan"),
        "failures": [
            {"scenario": r["scenario"], "depth": r["depth"], "coverage": r["coverage"]}
            for r in failures
        ],
        "passed": bool(rows) and not failures,
    }


def blind_cohort_hierarchical(
    n_synthetic_runs: int = 24,
    *,
    cut_index: int = 3,
    seed: int = 0,
    assay: Optional[Assay] = None,
) -> Dict[str, object]:
    """Blind comparison of pooled versus unpooled aggregate forecasts.

    Synthetic runs are split at the run level (even/odd indices). The prior for the slope
    is estimated only on the training half and applied to held-out synthetic runs, so the
    comparison cannot borrow information from the runs it is scored on. Both arms
    forecast exactly the same held-out synthetic runs and days.
    """
    assay = assay or Assay(depth=800, shedding_cv=0.0, dropout=0.0, jitter_days=0.0)
    days = np.arange(0.0, 180.0, 30.0)
    burden = 0.2 + 0.6 * (days / 180.0)
    prepared = []
    for i in range(n_synthetic_runs):
        rng = np.random.default_rng(seed + i)
        weights = rng.dirichlet(np.full(SUBCLONES, 0.4))
        record = observe_subclones(days, weights, burden, assay, seed=seed + i)
        past = [d for d in record["draws"][: cut_index + 1] if not d["missing"]]
        future = record["draws"][cut_index + 1 :]
        if len(past) < 3:
            continue
        prepared.append(
            {
                "index": i,
                "fit": _glm_trend(_aggregate_series(past)),
                "days": [float(d["day"]) for d in future],
                "truth": [float(np.asarray(d["vaf_true"], float).sum()) for d in future],
            }
        )
    train = [p for p in prepared if p["index"] % 2 == 0]
    test = [p for p in prepared if p["index"] % 2 == 1]
    if not train or not test:
        return {
            "evidence_kind": SYNTHETIC,
            "clinical_benefit": "UNKNOWN",
            "abstain": True,
            "reason": "not enough synthetic runs on both sides of the split",
            "n_prepared": len(prepared),
        }
    prior = _slope_prior([p["fit"] for p in train])
    rows = []
    for p in test:
        unpooled = _score_single(_forecast_from_fit(p["fit"], p["days"]), p["truth"])
        pooled = _score_single(_forecast_from_fit(p["fit"], p["days"], prior), p["truth"])
        rows.append({"synthetic_run": p["index"], "unpooled": unpooled, "hierarchical": pooled})
    def summarise(key: str) -> Dict[str, float]:
        return {
            "mae": float(np.mean([r[key]["mae"] for r in rows])),
            "coverage": float(np.mean([r[key]["coverage"] for r in rows])),
            "width": float(np.mean([r[key]["width"] for r in rows])),
        }
    pooled_summary = summarise("hierarchical")
    unpooled_summary = summarise("unpooled")
    width_ratio = pooled_summary["width"] / max(unpooled_summary["width"], 1e-12)
    coverage_gain = pooled_summary["coverage"] - unpooled_summary["coverage"]
    # Pre-declared acceptance rule: borrowing is only worth it if intervals get narrower
    # WITHOUT paying for it in coverage. A point-metric improvement alone is not enough.
    adopt_pooling = (coverage_gain >= -0.05) and (width_ratio < 1.0)
    return {
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "protocol": "synthetic-run-level split; prior estimated on training runs only",
        "n_train": len(train),
        "n_test": len(test),
        "prior": prior,
        "hierarchical": pooled_summary,
        "unpooled": unpooled_summary,
        "width_ratio": width_ratio,
        "coverage_gain": coverage_gain,
        "adopted": "hierarchical" if adopt_pooling else "unpooled",
        "decision": "POOLING_ACCEPTED" if adopt_pooling else "POOLING_REJECTED_COVERAGE_COLLAPSE",
        "decision_reason": (
            "accept only if coverage is within 0.05 of the unpooled model AND width is "
            "lower; width alone is not evidence of a better forecast"
        ),
        "failure_analysis": (
            "the prior slope is estimated on days 0-90 and extrapolated to day 150; the "
            "aggregate VAF trajectory is curved on the logit scale, so the prior is "
            "biased and the shrunken intervals no longer contain the truth"
        ),
        "rows": rows,
        "train_test_run_level_disjoint": True,
    }


def blind_cohort(
    n_synthetic_runs: int = 12,
    *,
    cut_index: int = 3,
    seed: int = 0,
    assay: Optional[Assay] = None,
) -> Dict[str, object]:
    """Pool the blind challenge over independent synthetic runs before grading it.

    A single trajectory yields two forecast values, and a coverage of 1.0 on two
    numbers is not evidence. Pooling makes the independent-unit count explicit
    (`n_independent_units`); `n_forecast_values` counts scored forecast values, not
    independent units, and must not be used as a sample-size gate.
    """
    runs = [
        blind_challenge(cut_index=cut_index, seed=seed + i, assay=assay)
        for i in range(n_synthetic_runs)
    ]
    scored = [r for r in runs if not r["score"].get("abstain")]
    per_clone_abstained = sum(1 for r in runs if r["per_clone"]["abstain"])
    if not scored:
        return {
            "level": 3,
            "evidence_kind": SYNTHETIC,
            "clinical_benefit": "UNKNOWN",
            "abstain": True,
            "reason": "every synthetic run abstained; nothing was forecast",
            "score": {
                "abstain": True,
                "n_synthetic_runs": 0,
                "n_independent_units": 0,
                "n_forecast_values": 0,
            },
            "per_clone_abstained_runs": per_clone_abstained,
            "n_synthetic_runs_requested": n_synthetic_runs,
        }
    keys = list(scored[0]["score"]["by_horizon"].keys())
    pooled = {
        "abstain": False,
        "mae": float(np.mean([r["score"]["mae"] for r in scored])),
        "rmse": float(np.mean([r["score"]["rmse"] for r in scored])),
        "coverage": float(np.mean([r["score"]["coverage"] for r in scored])),
        "mean_interval_width": float(
            np.mean([r["score"]["mean_interval_width"] for r in scored])
        ),
        "n_synthetic_runs": len(scored),
        "n_independent_units": len(scored),
        "n_forecast_values": int(sum(r["score"]["n_clone_draws"] for r in scored)),
        "by_horizon": {
            k: {
                "mae": float(np.mean([r["score"]["by_horizon"][k]["mae"] for r in scored])),
                "coverage": float(
                    np.mean([r["score"]["by_horizon"][k]["coverage"] for r in scored])
                ),
            }
            for k in keys
        },
    }
    return {
        "level": 3,
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "protocol": (
            "predict from past draws only, lock, then reveal and score; pooled over "
            "independent synthetic runs"
        ),
        "target": "total tumour-derived VAF, aggregated over sub-clones",
        "score": pooled,
        "n_synthetic_runs_requested": n_synthetic_runs,
        "per_clone_abstained_runs": per_clone_abstained,
        "per_clone_note": (
            "per-clone forecasts abstain because individual sub-clones contribute less "
            "than one expected read per draw; the aggregate is the identifiable quantity"
        ),
        "locked_predictions": [r["locked_prediction"] for r in runs],
        "train_on_test_answers": False,
        "seed": seed,
    }


# --------------------------------------------------------------------------- #
# Abstention, adversarial stress, promotion gates
# --------------------------------------------------------------------------- #


def should_abstain(
    assay: Assay,
    n_draws: int,
    missing_fraction: float,
    *,
    min_depth: int = 200,
    min_purity: float = 0.40,
    min_draws: int = 3,
    max_missing: float = 0.25,
) -> Dict[str, object]:
    """Pre-specified operating conditions. Refusal is a success, not a failure."""
    reasons = []
    if assay.depth < min_depth:
        reasons.append(f"depth {assay.depth} below {min_depth}")
    if assay.purity < min_purity:
        reasons.append(f"purity {assay.purity:.2f} below {min_purity:.2f}")
    if n_draws < min_draws:
        reasons.append(f"{n_draws} draws below {min_draws}")
    if missing_fraction > max_missing:
        reasons.append(f"missing fraction {missing_fraction:.2f} above {max_missing:.2f}")
    return {"abstain": bool(reasons), "reasons": reasons}


def adversarial_sweep(seed: int = 0) -> Dict[str, object]:
    """Deliberately hostile assay conditions; report error AND abstention."""
    # ``valid_input`` marks cases whose assay is INSIDE the declared operating range.
    # Abstaining on the invalid ones is the correct behaviour and must not count
    # against the model; abstaining on a valid one is a false refusal.
    cases = [
        ("deep_clean", Assay(depth=2000, purity=0.8, shedding_cv=0.1, dropout=0.0, jitter_days=0.0), True),
        ("shallow", Assay(depth=80, purity=0.7, shedding_cv=0.2, dropout=0.0, jitter_days=0.0), False),
        ("low_purity", Assay(depth=800, purity=0.25, shedding_cv=0.2, dropout=0.0, jitter_days=0.0), False),
        ("high_dropout", Assay(depth=800, purity=0.7, shedding_cv=0.2, dropout=0.40, jitter_days=2.0), False),
        ("noisy_shedding", Assay(depth=800, purity=0.7, shedding_cv=0.9, dropout=0.0, jitter_days=0.0), True),
        ("sparse_draws", Assay(depth=800, purity=0.7, shedding_cv=0.1, dropout=0.0, jitter_days=0.0), False),
    ]
    rows = []
    for name, assay, valid in cases:
        draws = 2 if name == "sparse_draws" else 6
        days = np.linspace(0.0, 150.0, draws)
        burden = 0.2 + 0.6 * (days / 150.0)
        rng = np.random.default_rng(seed)
        weights = rng.dirichlet(np.full(SUBCLONES, 0.4))
        record = observe_subclones(days, weights, burden, assay, seed=seed)
        truth = np.asarray(record["ground_truth_vaf"], float)
        obs = np.asarray([d["vaf_observed"] for d in record["draws"]], float)
        est = obs / np.clip(obs.sum(axis=1, keepdims=True), 1e-12, None)
        true_norm = truth / truth.sum(axis=1, keepdims=True)
        gate = should_abstain(assay, draws, float(record["missing_fraction"]))
        rows.append(
            {
                "case": name,
                "valid_input": bool(valid),
                "mae": float(np.mean(np.abs(est - true_norm))),
                "js_bits": float(np.mean([_js(true_norm[j], est[j]) for j in range(draws)])),
                "abstain": gate["abstain"],
                "reasons": gate["reasons"],
            }
        )
    invalid = [r for r in rows if not r["valid_input"]]
    valid = [r for r in rows if r["valid_input"]]
    return {
        "evidence_kind": SYNTHETIC,
        "clinical_benefit": "UNKNOWN",
        "cases": rows,
        "n_cases": len(rows),
        "abstention_rate": float(np.mean([r["abstain"] for r in rows])),
        "appropriate_abstention_rate": float(np.mean([r["abstain"] for r in invalid]))
        if invalid
        else float("nan"),
        "false_abstention_rate": float(np.mean([r["abstain"] for r in valid]))
        if valid
        else float("nan"),
        "note": (
            "refusing an out-of-range assay is the intended behaviour; only abstention "
            "on valid inputs counts against the model"
        ),
    }


#: Pre-declared acceptance thresholds. Fixed here, before any evaluation runs, so a
#: result cannot be graded against a threshold chosen after seeing it.
DEFAULT_GATES: Dict[str, float] = {
    "max_clone_mae": 0.02,
    "min_interval_coverage": 0.75,
    "max_forecast_mae": 0.10,
    "min_forecast_coverage": 0.70,
    #: Refusing a valid input is a real failure; refusing an invalid one is the point.
    "max_false_abstention_rate": 0.10,
    "min_appropriate_abstention": 0.75,
    #: A gate graded on a handful of INDEPENDENT synthetic runs is not a gate.
    #: Forecast values from one run are repeated measurements, not independent units.
    "min_independent_runs": 10,
}


def evaluate_promotion_gates(
    level1: Mapping[str, object],
    level2: Mapping[str, object],
    level3: Mapping[str, object],
    adversarial: Mapping[str, object],
    gates: Optional[Mapping[str, float]] = None,
    stress: Optional[Mapping[str, object]] = None,
    envelope: Optional[Mapping[str, object]] = None,
    mixture: Optional[Mapping[str, object]] = None,
    causal: Optional[Mapping[str, object]] = None,
) -> Dict[str, object]:
    """Grade a candidate model version against thresholds set in advance."""
    g = {**DEFAULT_GATES, **dict(gates or {})}
    score = level3.get("score", {})
    checks = {
        "level1_mathematics": bool(level1.get("passed")),
        "clone_mae": level2["median_mae"] <= g["max_clone_mae"],
        "interval_coverage": level2["median_coverage"] >= g["min_interval_coverage"],
        "forecast_mae": (score.get("mae") is not None) and score["mae"] <= g["max_forecast_mae"],
        "forecast_coverage": (score.get("coverage") is not None)
        and score["coverage"] >= g["min_forecast_coverage"],
        "forecast_sample_size": int(score.get("n_independent_units", 0))
        >= g["min_independent_runs"],
        "false_abstention": adversarial["false_abstention_rate"]
        <= g["max_false_abstention_rate"],
        "appropriate_abstention": adversarial["appropriate_abstention_rate"]
        >= g["min_appropriate_abstention"],
    }
    if stress is not None:
        checks["biology_stress_coverage"] = bool(stress.get("passed"))
    if envelope is not None:
        checks["envelope_abstention"] = bool(envelope.get("passed"))
    if mixture is not None:
        checks["model_average_stress"] = bool(mixture.get("passed"))
    if causal is not None:
        # Evidence about the ESTIMATOR, not the cancer model. A recovered ATE on
        # this benchmark is a methods property; it cannot unlock a treatment claim.
        checks["causal_estimator_validity"] = bool(
            causal.get("negative_control_passed")
            and causal.get("decision") == "AIPW_RECOVERS_ATE_UNDER_ASSUMPTIONS"
        )
    failed = [k for k, ok in checks.items() if not ok]
    return {
        "gates": g,
        "checks": checks,
        "failed": failed,
        "passed": len(failed) == 0,
        "decision": "PROMOTE" if not failed else "DO NOT PROMOTE",
        "note": (
            "a pass here is a pass against SYNTHETIC ground truth only; it is not "
            "evidence of clinical validity, and levels 4-7 remain unevaluated"
        ),
    }


def levels_not_implemented() -> Dict[str, str]:
    """Explicitly record what this harness cannot evaluate, and why."""
    return {
        "level4_external_hospital_validation": (
            "requires governed multi-site patient cohorts with different sequencing "
            "platforms; none are reachable from this repository"
        ),
        "level5_historical_treatment_comparison": (
            "requires real treatment and outcome records with documented provenance; "
            "the linkage audit found none that link all five components"
        ),
        "level6_prospective_silent_testing": (
            "requires consecutive real patients, ethics approval and a clinical sponsor"
        ),
        "level7_controlled_clinical_evaluation": (
            "requires a prospective comparative trial with regulatory oversight; an "
            "in-silico optimum is not a treatment recommendation"
        ),
    }


def run_validation(
    *,
    scenarios: int = 6,
    seed: int = 0,
    assay: Optional[Assay] = None,
) -> Dict[str, object]:
    """Run every level this harness implements, and declare the rest unevaluated."""
    l1 = level1_mathematical_checks(seed=seed)
    l2 = level2_clone_recovery(scenarios=scenarios, seed=seed, assay=assay)
    l3 = blind_cohort(n_synthetic_runs=12, seed=seed, assay=assay)
    hierarchy = blind_cohort_hierarchical(n_synthetic_runs=24, seed=seed, assay=assay)
    mechanistic = blind_cohort_mechanistic(n_synthetic_runs=24, seed=seed, assay=assay)
    stress = blind_stress_biology(n_synthetic_runs=12, seed=seed)
    envelope = blind_envelope_abstention(n_synthetic_runs=12, seed=seed)
    mixture = blind_model_average(n_synthetic_runs=12, seed=seed)
    density = sampling_density_sweep(n_synthetic_runs=8, seed=seed)
    rolling = rolling_origin_benchmark(n_synthetic_runs=6, seed=seed)
    from danon.causal_benchmark import run_causal_benchmark

    causal = run_causal_benchmark()
    adv = adversarial_sweep(seed=seed)
    gates = evaluate_promotion_gates(
        l1,
        l2,
        l3,
        adv,
        stress=stress,
        envelope=envelope,
        mixture=mixture,
        causal=causal,
    )
    return {
        "evidence_kind": SYNTHETIC,
        "data_linkage_verified": False,
        "clinical_benefit": "UNKNOWN",
        "levels_implemented": [1, 2, 3],
        "levels_not_implemented": levels_not_implemented(),
        "level1": l1,
        "level2": l2,
        "level3": l3,
        "hierarchical_comparison": hierarchy,
        "mechanistic_comparison": mechanistic,
        "biology_stress": stress,
        "envelope_abstention": envelope,
        "model_average": mixture,
        "sampling_density": density,
        "rolling_origin": rolling,
        "causal_benchmark": causal,
        "adversarial": adv,
        "promotion": gates,
        "interpretation": (
            "levels 1-3 test mathematics, hidden-truth recovery and blind forecasting "
            "inside this simulator. They cannot establish clinical predictive accuracy"
        ),
    }


def main() -> int:
    import os

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "outputs_real", "evocast_validation.json")
    report = run_validation(scenarios=6, seed=0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
        fh.write("\n")
    promotion = report["promotion"]
    print(
        json.dumps(
            {
                "level1_passed": report["level1"]["passed"],
                "level1_checks": {
                    c["name"]: c["passed"] for c in report["level1"]["checks"]
                },
                "level2_median_mae": report["level2"]["median_mae"],
                "level2_median_js_bits": report["level2"]["median_js_bits"],
                "level2_median_coverage": report["level2"]["median_coverage"],
                "level3_score": report["level3"]["score"],
                "hierarchical": report["hierarchical_comparison"]["hierarchical"],
                "unpooled": report["hierarchical_comparison"]["unpooled"],
                "width_ratio": report["hierarchical_comparison"]["width_ratio"],
                "mechanistic_arms": report["mechanistic_comparison"]["arms"],
                "mechanistic_adopted": report["mechanistic_comparison"]["adopted"],
                "biology_stress_failures": report["biology_stress"]["failures"],
                "biology_stress_min_coverage": report["biology_stress"]["min_coverage"],
                "envelope_appropriate_abstention": report["envelope_abstention"][
                    "appropriate_abstention_rate"
                ],
                "envelope_false_abstention": report["envelope_abstention"][
                    "false_abstention_rate"
                ],
                "model_average_decision": report["model_average"]["decision"],
                "model_average_failures": report["model_average"]["failures"],
                "sampling_density_decision": report["sampling_density"]["decision"],
                "rolling_origin_decision": report["rolling_origin"]["decision"],
                "rolling_origin_summary": report["rolling_origin"]["summary"],
                "causal_decision": report["causal_benchmark"]["decision"],
                "causal_gate": promotion["checks"].get("causal_estimator_validity"),
                "adversarial_abstention_rate": report["adversarial"]["abstention_rate"],
                "appropriate_abstention_rate": report["adversarial"]["appropriate_abstention_rate"],
                "false_abstention_rate": report["adversarial"]["false_abstention_rate"],
                "promotion_passed": promotion["passed"],
                "promotion_failed": promotion["failed"],
                "decision": promotion["decision"],
            },
            indent=1,
        )
    )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
