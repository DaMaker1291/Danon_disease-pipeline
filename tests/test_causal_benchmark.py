"""
The causal benchmark's contracts: the factual outcome is the only one exposed,
a confounded comparison is detected as biased, a doubly robust estimator
recovers the effect when one nuisance model is wrong, and no estimator survives
an unmeasured confounder.

The expected numbers are not guessed: they are properties the generator fixes
(TRUE_ATE = -0.15, BIAS_TOLERANCE = 0.02, COVERAGE_FLOOR = 0.90) and the
assertions below are stated against those declarations, not against a
convenient run.
"""

from __future__ import annotations

import numpy as np
import pytest

from danon.causal_benchmark import (
    ASSUMPTION_VALID,
    BIAS_TOLERANCE,
    COVERAGE_FLOOR,
    NEGATIVE_CONTROL,
    SCENARIOS,
    TRUE_ATE,
    run_causal_benchmark,
    simulate,
    what_this_does_not_establish,
)


@pytest.fixture(scope="module")
def report():
    return run_causal_benchmark(n_replicates=200, seed=20261110)


def summaries(report, scenario_id):
    scenario = next(s for s in report["scenarios"] if s["id"] == scenario_id)
    return scenario["estimators"]


# --------------------------------------------------------------------------- #
# The generator withholds exactly the counterfactual
# --------------------------------------------------------------------------- #


def test_only_the_factual_outcome_is_exposed() -> None:
    scenario = next(s for s in SCENARIOS if s.id == "confounded_linear")
    d = simulate(scenario, np.random.default_rng(7))
    factual = np.where(d["a"] == 1, d["y1"], d["y0"])
    assert np.allclose(d["y"], factual)
    assert not np.allclose(d["y0"], d["y1"])


def test_the_declared_effect_is_the_population_effect(report) -> None:
    for scenario in report["scenarios"]:
        assert scenario["sample_oracle_ate"] == pytest.approx(TRUE_ATE, abs=0.01)


# --------------------------------------------------------------------------- #
# Confounding is detected, not adjusted away by accident
# --------------------------------------------------------------------------- #


def test_the_naive_comparison_is_biased_under_confounding(report) -> None:
    naive = summaries(report, "confounded_linear")["naive"]
    assert naive["bias"] > 10 * BIAS_TOLERANCE
    assert naive["coverage_95"] < 0.10


def test_adjustment_recovers_the_effect_when_its_model_is_correct(report) -> None:
    for name in ("regression", "ipw", "aipw"):
        summary = summaries(report, "confounded_linear")[name]
        assert abs(summary["bias"]) <= BIAS_TOLERANCE, name
        assert summary["coverage_95"] >= COVERAGE_FLOOR, name


# --------------------------------------------------------------------------- #
# Double robustness: one correct nuisance model is enough
# --------------------------------------------------------------------------- #


def test_linear_adjustment_fails_when_the_outcome_model_is_wrong(report) -> None:
    regression = summaries(report, "confounded_nonlinear")["regression"]
    assert regression["verdict"] == "BIASED"
    assert abs(regression["bias"]) > BIAS_TOLERANCE


def test_aipw_survives_outcome_misspecification(report) -> None:
    aipw = summaries(report, "confounded_nonlinear")["aipw"]
    assert abs(aipw["bias"]) <= BIAS_TOLERANCE
    assert aipw["coverage_95"] >= COVERAGE_FLOOR
    assert report["double_robustness_demonstrated"] is True


# --------------------------------------------------------------------------- #
# The negative control: no estimator fixes an unobserved confounder
# --------------------------------------------------------------------------- #


def test_every_estimator_is_biased_under_unmeasured_confounding(report) -> None:
    assert report["negative_control_passed"] is True
    for name, summary in summaries(report, NEGATIVE_CONTROL).items():
        assert summary["verdict"] == "BIASED", name
        assert abs(summary["bias"]) > 10 * BIAS_TOLERANCE, name


# --------------------------------------------------------------------------- #
# Positivity: weighting needs overlap, and says so when it fails
# --------------------------------------------------------------------------- #


def test_ipw_exposes_the_positivity_violation(report) -> None:
    stressed = summaries(report, "near_positivity")["ipw"]
    assert stressed["verdict"] != "RECOVERS_ATE"
    assert abs(stressed["bias"]) > BIAS_TOLERANCE
    assert stressed["mean_ci_width"] > summaries(report, "confounded_linear")["ipw"][
        "mean_ci_width"
    ]


def test_the_stress_arm_is_not_part_of_the_validity_claim(report) -> None:
    assert "near_positivity" not in ASSUMPTION_VALID
    assert "near_positivity" not in report["passing_aipw_scenarios"]


# --------------------------------------------------------------------------- #
# Reproducibility and scope
# --------------------------------------------------------------------------- #


def test_the_same_seed_reproduces_the_same_scores() -> None:
    a = run_causal_benchmark(n_replicates=25, seed=11)
    b = run_causal_benchmark(n_replicates=25, seed=11)
    assert a["decision"] == b["decision"]
    assert a["scenarios"] == b["scenarios"]


def test_a_reported_pass_carries_its_limits(report) -> None:
    assert report["decision"] == "AIPW_RECOVERS_ATE_UNDER_ASSUMPTIONS"
    limits = what_this_does_not_establish()
    assert len(limits) == 5
    assert any("unmeasured confounding" in line for line in limits)
    assert report["what_this_does_not_establish"] == limits


def test_the_gate_requires_the_negative_control() -> None:
    """A recovered ATE without a detected confounding failure is not evidence."""
    from danon.validation_harness import evaluate_promotion_gates

    base = dict(
        level1={"passed": True},
        level2={"median_mae": 0.0, "median_coverage": 1.0},
        level3={"score": {"mae": 0.0, "coverage": 1.0, "n_independent_units": 20}},
        adversarial={"false_abstention_rate": 0.0, "appropriate_abstention_rate": 1.0},
    )
    passing = {
        "decision": "AIPW_RECOVERS_ATE_UNDER_ASSUMPTIONS",
        "negative_control_passed": True,
    }
    failing = dict(passing, negative_control_passed=False)

    assert evaluate_promotion_gates(
        **base, causal=passing
    )["checks"]["causal_estimator_validity"]
    assert not evaluate_promotion_gates(
        **base, causal=failing
    )["checks"]["causal_estimator_validity"]
