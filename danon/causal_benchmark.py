"""
Can a treatment effect be estimated at all? A benchmark with known truth.

WHY THIS EXISTS
---------------
The research phase asks for individual treatment-effect estimates, not
prognostic scores. Those are different claims. A model can rank patients by
risk while every "effect" it reports is confounding, and a simulator can
compare two arms it generated itself without ever demonstrating that an
estimator recovers a causal quantity.

So before any treatment recommendation code is written, this module builds the
one situation where the right answer is known: a synthetic randomised trial
with BOTH potential outcomes retained. Treatment assignment is generated from
observed covariates, the factual outcome is the only thing an estimator sees,
and the sample-average treatment effect on the full potential-outcome pair is
the target. An estimator is scored on bias, RMSE and interval coverage against
that target -- never on whether its answer is clinically attractive.

WHAT THE ESTIMATORS ARE ALLOWED TO SEE
--------------------------------------
Each replicate exposes exactly what a real observational analysis has:

    X1, X2   observed baseline covariates
    A        treatment actually received
    Y        the factual outcome only (Y(A), never the other arm)

The counterfactual outcome, the true propensity and any unmeasured confounder
are withheld. ``unmeasured_confounding`` is the negative control: if an
estimator "recovers" the effect there, the benchmark is broken, not the method.

THE FOUR ESTIMATORS
-------------------
  * ``naive``       difference in means; unbiased only under randomisation
  * ``regression``  OLS of Y on A and X; needs a correct outcome model
  * ``ipw``         Hajek inverse-probability weighting with a logistic
                    propensity; needs a correct propensity model and overlap
  * ``aipw``        augmented IPW; consistent if EITHER nuisance model is
                    correct, which is the property being demonstrated

WHAT THIS BENCHMARK DOES NOT ESTABLISH
--------------------------------------
It does not show that any treatment works, that the simulator's biology is
right, or that an effect estimated from real patients would transfer. The
"valid" scenarios are valid by construction; the failure scenario is generated
by breaking an assumption the estimators cannot check. A recovered ATE here is
a property of the estimator on this generator, nothing more. It is a
prerequisite for a treatment-effect claim, not evidence for one.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The population effect every scenario is built around. Negative = the treated
#: arm has lower burden at the endpoint. It is a declared number, not fitted.
TRUE_ATE = -0.15

#: An estimator is called unbiased when |mean estimate - truth| is at most this.
#: 0.02 is 13% of |TRUE_ATE|; declared before any run.
BIAS_TOLERANCE = 0.02

#: 95% intervals are scored at 0.90: with 200 replicates the binomial standard
#: error of a nominal 0.95 is ~0.015, so 0.90 rejects only genuine undercoverage.
COVERAGE_FLOOR = 0.90
NOMINAL_COVERAGE = 0.95
Z_95 = 1.959963984540054

#: Propensities are clipped here for the IPW weights. Clipping changes the
#: estimand when overlap is already failing, so every report carries the count.
PROPENSITY_CLIP = 0.01

#: Outcome noise. Large enough that a single replicate is uninformative, small
#: enough that 200 replicates resolve a 0.02 bias.
NOISE_SD = 0.50

DEFAULT_REPLICATES = 200
DEFAULT_SEED = 20261110


@dataclass(frozen=True)
class Estimate:
    """One estimator's answer on one replicate, with its interval."""

    value: float
    se: float
    ci_low: float
    ci_high: float
    n_clipped: int = 0
    max_weight: float = float("nan")


@dataclass(frozen=True)
class Scenario:
    """One data-generating process, stated so the truth is not inferred."""

    id: str
    description: str
    propensity: str          # randomized | observed | unmeasured | near_positivity
    outcome: str             # linear | nonlinear
    tau: float = TRUE_ATE
    n: int = 400

    def describe(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "description": self.description,
            "propensity": self.propensity,
            "outcome": self.outcome,
            "tau": self.tau,
            "n": self.n,
        }


SCENARIOS: Tuple[Scenario, ...] = (
    Scenario(
        "randomized",
        "A ~ Bernoulli(0.5); linear outcome. All estimators should be unbiased.",
        propensity="randomized",
        outcome="linear",
    ),
    Scenario(
        "confounded_linear",
        "Treatment assigned by a logistic rule in X1/X2; outcome linear in X. "
        "Naive is confounded; adjustment should recover the effect.",
        propensity="observed",
        outcome="linear",
    ),
    Scenario(
        "confounded_nonlinear",
        "Same assignment, but the outcome carries X1^2 and X1*X2 terms. A linear "
        "outcome model is misspecified; IPW and AIPW should survive on the "
        "correct propensity, regression adjustment should not.",
        propensity="observed",
        outcome="nonlinear",
    ),
    Scenario(
        "near_positivity",
        "Assignment almost determined by X (coefficients 3.0/-2.2). The estimand "
        "is unchanged but overlap nearly fails; this is a stress arm, not a "
        "validity claim.",
        propensity="near_positivity",
        outcome="linear",
    ),
    Scenario(
        "unmeasured_confounding",
        "A hidden U drives both assignment and outcome and is absent from X. "
        "Negative control: every estimator must be biased here.",
        propensity="unmeasured",
        outcome="linear",
    ),
)

#: Scenarios where the estimators' assumptions hold by construction.
ASSUMPTION_VALID: Tuple[str, ...] = (
    "randomized",
    "confounded_linear",
    "confounded_nonlinear",
)

#: The scenario that must fail, or the benchmark has no discriminating power.
NEGATIVE_CONTROL = "unmeasured_confounding"


# --------------------------------------------------------------------------- #
# Data generation: both potential outcomes retained, one of them withheld
# --------------------------------------------------------------------------- #


def simulate(scenario: Scenario, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Draw one replicate. Returns ``Y0``/``Y1`` for scoring, ``Y`` for fitting."""
    n = scenario.n
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    u = rng.normal(size=n)  # unobserved: never placed in the design matrix

    f = 0.5 * x1 - 0.3 * x2
    if scenario.outcome == "nonlinear":
        f = f + 0.4 * (x1 ** 2 - 1.0) + 0.25 * x1 * x2

    # The unmeasured term shifts both potential outcomes equally, so it
    # confounds the level but not the individual effect.
    u_term = 0.6 * u if scenario.propensity == "unmeasured" else np.zeros(n)
    y0 = 1.0 + f + u_term + rng.normal(scale=NOISE_SD, size=n)
    # Heterogeneity has mean zero under X ~ N(0, 1), keeping E[Y1 - Y0] == tau.
    y1 = y0 + scenario.tau + 0.05 * (x1 ** 2 - 1.0)

    if scenario.propensity == "randomized":
        e = np.full(n, 0.5)
    elif scenario.propensity == "near_positivity":
        e = _sigmoid(0.2 + 3.0 * x1 - 2.2 * x2)
    elif scenario.propensity == "unmeasured":
        e = _sigmoid(0.4 + 1.0 * x1 - 0.8 * x2 + 0.9 * u)
    else:
        e = _sigmoid(0.4 + 1.0 * x1 - 0.8 * x2)

    a = rng.binomial(1, e)
    y = np.where(a == 1, y1, y0)
    return {
        "x1": x1,
        "x2": x2,
        "u": u,
        "a": a,
        "e": e,
        "y": y,
        "y0": y0,
        "y1": y1,
    }


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


# --------------------------------------------------------------------------- #
# Nuisance fits
# --------------------------------------------------------------------------- #


def _ols(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and their covariance. Raises on a singular design."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(int(X.shape[0] - X.shape[1]), 1)
    sigma2 = float(resid @ resid) / dof
    xtx_inv = np.linalg.pinv(X.T @ X)
    return beta, sigma2 * xtx_inv


def _logit(X: np.ndarray, a: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """Newton-Raphson logistic fit; ridge keeps near-separation finite."""
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = _sigmoid(eta)
        w = np.maximum(mu * (1.0 - mu), 1e-9)
        hessian = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
        grad = X.T @ (a - mu)
        step = np.linalg.solve(hessian, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def _design(d: Dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack([np.ones(len(d["a"])), d["x1"], d["x2"]])


def _propensity(d: Dict[str, np.ndarray]) -> Tuple[np.ndarray, int, float]:
    X = _design(d)
    e = _sigmoid(X @ _logit(X, d["a"]))
    clipped = int(np.sum((e < PROPENSITY_CLIP) | (e > 1.0 - PROPENSITY_CLIP)))
    e = np.clip(e, PROPENSITY_CLIP, 1.0 - PROPENSITY_CLIP)
    w1 = d["a"] / e
    w0 = (1 - d["a"]) / (1.0 - e)
    max_weight = float(max(w1.max(), w0.max()))
    return e, clipped, max_weight


def _normal_interval(value: float, se: float) -> Tuple[float, float]:
    return value - Z_95 * se, value + Z_95 * se


# --------------------------------------------------------------------------- #
# Estimators: each sees x1, x2, a, y -- never u, e or the counterfactual
# --------------------------------------------------------------------------- #


def estimate_naive(d: Dict[str, np.ndarray]) -> Estimate:
    a = d["a"].astype(bool)
    y1, y0 = d["y"][a], d["y"][~a]
    value = float(y1.mean() - y0.mean())
    se = float(
        np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    )
    lo, hi = _normal_interval(value, se)
    return Estimate(value, se, lo, hi)


def estimate_regression(d: Dict[str, np.ndarray]) -> Estimate:
    X = np.column_stack([np.ones(len(d["a"])), d["a"], d["x1"], d["x2"]])
    beta, cov = _ols(X, d["y"])
    value = float(beta[1])
    se = float(np.sqrt(max(cov[1, 1], 0.0)))
    lo, hi = _normal_interval(value, se)
    return Estimate(value, se, lo, hi)


def estimate_ipw(d: Dict[str, np.ndarray]) -> Estimate:
    e, clipped, max_weight = _propensity(d)
    a, y = d["a"], d["y"]
    w1 = a / e
    w0 = (1 - a) / (1.0 - e)
    mu1 = float(w1 @ y / w1.sum())
    mu0 = float(w0 @ y / w0.sum())
    value = mu1 - mu0
    # Influence function of the Hajek estimator, conditional on the fitted
    # propensity. Efficient when that model is correct; conservative in the
    # other direction is not claimed.
    psi = w1 * (y - mu1) / w1.mean() - w0 * (y - mu0) / w0.mean()
    se = float(psi.std(ddof=1) / np.sqrt(len(a)))
    lo, hi = _normal_interval(value, se)
    return Estimate(value, se, lo, hi, clipped, max_weight)


def estimate_aipw(d: Dict[str, np.ndarray]) -> Estimate:
    e, clipped, max_weight = _propensity(d)
    a, y = d["a"], d["y"]
    X = np.column_stack([np.ones(len(a)), d["x1"], d["x2"]])

    treated = a == 1
    m1_beta, _ = _ols(X[treated], y[treated])
    m0_beta, _ = _ols(X[~treated], y[~treated])
    mu1 = X @ m1_beta
    mu0 = X @ m0_beta

    value = float(
        np.mean(mu1 - mu0 + a * (y - mu1) / e - (1 - a) * (y - mu0) / (1 - e))
    )
    psi = (
        mu1 - mu0
        + a * (y - mu1) / e
        - (1 - a) * (y - mu0) / (1 - e)
        - value
    )
    se = float(psi.std(ddof=1) / np.sqrt(len(a)))
    lo, hi = _normal_interval(value, se)
    return Estimate(value, se, lo, hi, clipped, max_weight)


ESTIMATORS: Dict[str, Callable[[Dict[str, np.ndarray]], Estimate]] = {
    "naive": estimate_naive,
    "regression": estimate_regression,
    "ipw": estimate_ipw,
    "aipw": estimate_aipw,
}


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _verdict(bias: float, coverage: float) -> str:
    if abs(bias) > BIAS_TOLERANCE:
        return "BIASED"
    if coverage < COVERAGE_FLOOR:
        return "UNBIASED_BUT_UNDERCOVERED"
    return "RECOVERS_ATE"


def _summarise(estimates: Sequence[Estimate], truth: float) -> Dict[str, object]:
    values = np.array([e.value for e in estimates], dtype=float)
    coverage = float(
        np.mean([(e.ci_low <= truth <= e.ci_high) for e in estimates])
    )
    bias = float(values.mean() - truth)
    return {
        "mean_estimate": float(values.mean()),
        "bias": bias,
        "rmse": float(np.sqrt(np.mean((values - truth) ** 2))),
        "coverage_95": coverage,
        "mean_ci_width": float(
            np.mean([e.ci_high - e.ci_low for e in estimates])
        ),
        "n_clipped": int(sum(e.n_clipped for e in estimates)),
        # Naive/regression fits no propensity, so they carry NaN rather than 0.
        "max_weight": (
            float(max(e.max_weight for e in estimates if np.isfinite(e.max_weight)))
            if any(np.isfinite(e.max_weight) for e in estimates)
            else None
        ),
        "verdict": _verdict(bias, coverage),
    }


def run_causal_benchmark(
    n_replicates: int = DEFAULT_REPLICATES,
    seed: int = DEFAULT_SEED,
) -> Dict[str, object]:
    """Score four estimators against a known ATE across five generators."""
    if n_replicates < 20:
        raise ValueError("need at least 20 replicates to score coverage")

    scenarios: List[Dict[str, object]] = []
    by_scenario: Dict[str, Dict[str, Dict[str, object]]] = {}

    for s_index, scenario in enumerate(SCENARIOS):
        collected: Dict[str, List[Estimate]] = {name: [] for name in ESTIMATORS}
        oracle: List[float] = []
        for r in range(n_replicates):
            rng = np.random.default_rng(
                np.random.SeedSequence([int(seed), s_index, r])
            )
            d = simulate(scenario, rng)
            oracle.append(float(np.mean(d["y1"] - d["y0"])))
            for name, fn in ESTIMATORS.items():
                collected[name].append(fn(d))

        summaries = {
            name: _summarise(collected[name], scenario.tau)
            for name in ESTIMATORS
        }
        by_scenario[scenario.id] = summaries
        scenarios.append(
            {
                **scenario.describe(),
                "sample_oracle_ate": float(np.mean(oracle)),
                "estimators": summaries,
            }
        )

    aipw_ok = all(
        by_scenario[s]["aipw"]["verdict"] == "RECOVERS_ATE"
        for s in ASSUMPTION_VALID
    )
    negative_control = all(
        summary["verdict"] == "BIASED"
        for summary in by_scenario[NEGATIVE_CONTROL].values()
    )
    robust_to_outcome_misspecification = (
        by_scenario["confounded_nonlinear"]["aipw"]["verdict"] == "RECOVERS_ATE"
    )
    regression_fails_nonlinear = (
        by_scenario["confounded_nonlinear"]["regression"]["verdict"] == "BIASED"
    )

    if aipw_ok and negative_control:
        decision = "AIPW_RECOVERS_ATE_UNDER_ASSUMPTIONS"
    elif aipw_ok and not negative_control:
        decision = "BENCHMARK_DOES_NOT_DETECT_CONFOUNDING"
    else:
        decision = "NO_ESTIMATOR_RECOVERS_ATE"

    return {
        "generated_utc": _utc_now(),
        "seed": int(seed),
        "n_replicates": int(n_replicates),
        "truth": {
            "true_ate": TRUE_ATE,
            "bias_tolerance": BIAS_TOLERANCE,
            "coverage_floor": COVERAGE_FLOOR,
            "nominal_coverage": NOMINAL_COVERAGE,
            "n_per_replicate": SCENARIOS[0].n,
        },
        "decision": decision,
        "passing_aipw_scenarios": [
            s for s in ASSUMPTION_VALID
            if by_scenario[s]["aipw"]["verdict"] == "RECOVERS_ATE"
        ],
        "negative_control_passed": bool(negative_control),
        "double_robustness_demonstrated": bool(
            robust_to_outcome_misspecification and regression_fails_nonlinear
        ),
        "scenarios": scenarios,
        "estimand": (
            "sample-average treatment effect E[Y(1) - Y(0)] on the simulated "
            "target population, negative = lower burden on treatment"
        ),
        "what_this_does_not_establish": what_this_does_not_establish(),
    }


def what_this_does_not_establish() -> List[str]:
    """Stated once, carried in the artifact, so a pass cannot be over-read."""
    return [
        "that any treatment works: the outcomes are generated by this module",
        "that the simulator's biology is correct: the benchmark tests an "
        "estimator, not the model of cancer",
        "that unmeasured confounding is detectable in real data: the negative "
        "control shows the failure only because the hidden variable was "
        "generated, not because any diagnostic found it",
        "that a recovery transfers to patients: the propensity and outcome "
        "models are correctly specified by construction in the valid scenarios",
        "that a valid estimate implies a safe or beneficial treatment: effect "
        "estimation and clinical usefulness are separate claims",
    ]


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- #
# Rendering and CLI
# --------------------------------------------------------------------------- #


def render_report(report: Dict[str, object]) -> str:
    lines = [
        "CAUSAL TREATMENT-EFFECT BENCHMARK",
        f"  decision: {report['decision']}",
        f"  true ATE: {report['truth']['true_ate']:+.3f}; "
        f"tolerance {report['truth']['bias_tolerance']:.2f}; "
        f"coverage floor {report['truth']['coverage_floor']:.2f}",
        f"  replicates: {report['n_replicates']} x "
        f"{report['truth']['n_per_replicate']} patients",
        "",
    ]
    header = f"  {'scenario':<24}{'estimator':<12}{'bias':>9}{'rmse':>9}{'coverage':>10}{'width':>9}  verdict"
    lines.append(header)
    for scenario in report["scenarios"]:
        for name, summary in scenario["estimators"].items():
            lines.append(
                f"  {scenario['id']:<24}{name:<12}"
                f"{summary['bias']:>+9.4f}{summary['rmse']:>9.4f}"
                f"{summary['coverage_95']:>10.2f}{summary['mean_ci_width']:>9.3f}"
                f"  {summary['verdict']}"
            )
        lines.append("")
    lines.append(
        f"  negative control detected (all biased): "
        f"{report['negative_control_passed']}"
    )
    lines.append(
        f"  double robustness demonstrated: "
        f"{report['double_robustness_demonstrated']}"
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--out", default=os.path.join(ROOT, "outputs_real", "causal_benchmark.json")
    )
    args = parser.parse_args(argv)

    report = run_causal_benchmark(n_replicates=args.replicates, seed=args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, sort_keys=False)
        fh.write("\n")
    print(render_report(report))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
