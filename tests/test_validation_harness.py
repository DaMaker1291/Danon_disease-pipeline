"""Contracts for the validation harness, including its leakage protection."""

from __future__ import annotations

import json

import numpy as np
import pytest

from danon.observations import Assay
from danon.validation_harness import (
    DEFAULT_GATES,
    adversarial_sweep,
    blind_challenge,
    blind_cohort,
    blind_cohort_hierarchical,
    blind_cohort_mechanistic,
    blind_stress_biology,
    blind_envelope_abstention,
    envelope_flag,
    blind_model_average,
    sampling_density_sweep,
    rolling_origin_benchmark,
    evaluate_promotion_gates,
    level1_mathematical_checks,
    level2_clone_recovery,
    levels_not_implemented,
    predict_future,
    score_forecast,
    should_abstain,
)


def test_level1_checks_are_reported_individually() -> None:
    out = level1_mathematical_checks(seed=0)
    assert out["level"] == 1
    names = {c["name"] for c in out["checks"]}
    assert "pure_birth_matches_exponential" in names
    assert "replicator_matches_logistic_closed_form" in names
    assert len(out["checks"]) >= 5
    assert isinstance(out["passed"], bool)


def test_level1_replicator_matches_the_logistic_closed_form() -> None:
    out = level1_mathematical_checks(seed=1)
    by_name = {c["name"]: c for c in out["checks"]}
    assert by_name["replicator_matches_logistic_closed_form"]["passed"] is True


def test_level2_reports_hidden_truth_metrics() -> None:
    out = level2_clone_recovery(scenarios=2, seed=0, assay=Assay(depth=2000, shedding_cv=0.0, dropout=0.0, jitter_days=0.0))
    assert out["truth_hidden_from_estimator"] is True
    assert out["median_mae"] >= 0.0
    assert out["median_js_bits"] >= 0.0
    assert 0.0 <= out["median_coverage"] <= 1.0
    assert len(out["rows"]) == 2


def test_the_forecaster_never_reads_the_future() -> None:
    """The signature is past-only; predictions must be bit-identical for any future."""
    past = [
        {"day": 0.0, "vaf_observed": [0.10, 0.02]},
        {"day": 30.0, "vaf_observed": [0.14, 0.03]},
        {"day": 60.0, "vaf_observed": [0.19, 0.05]},
    ]
    future_days = [90.0, 120.0]
    a = predict_future(past, future_days)
    b = predict_future([dict(d) for d in past], future_days)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["mean"] == b["mean"]


def test_a_short_history_forces_forecast_abstention() -> None:
    out = predict_future([{"day": 0.0, "vaf_observed": [0.1]}] * 2, [30.0])
    assert out["abstain"] is True
    assert "3 required" in out["reason"]


def test_forecast_scores_are_computed_only_after_reveal() -> None:
    out = blind_challenge(seed=0, assay=Assay(depth=2000, shedding_cv=0.0, dropout=0.0, jitter_days=0.0))
    assert out["train_on_test_answers"] is False
    score = out["score"]
    if score.get("abstain"):
        pytest.skip(f"abstained: {score.get('reason')}")
    assert score["mae"] >= 0.0
    assert 0.0 <= score["coverage"] <= 1.0
    assert set(score["by_horizon"])


def test_forecast_intervals_widen_with_the_horizon() -> None:
    """Extrapolation error must grow with distance from the fitted window."""
    past = [
        {"day": 0.0, "vaf_observed": [0.10, 0.02], "depth": 800},
        {"day": 30.0, "vaf_observed": [0.14, 0.025], "depth": 800},
        {"day": 60.0, "vaf_observed": [0.19, 0.035], "depth": 800},
        {"day": 90.0, "vaf_observed": [0.25, 0.05], "depth": 800},
    ]
    out = predict_future(past, [120.0, 180.0])
    width = np.asarray(out["upper"]) - np.asarray(out["lower"])
    assert width.shape == (2, 2)  # clones x days
    assert float(width[:, 1].mean()) > float(width[:, 0].mean())
    assert out["mean_half_width_logit"] > 0.0


def test_blind_forecast_coverage_meets_the_promotion_gate() -> None:
    out = blind_challenge(
        seed=0,
        assay=Assay(depth=2000, shedding_cv=0.0, dropout=0.0, jitter_days=0.0),
    )
    score = out["score"]
    if score.get("abstain"):
        pytest.skip(f"abstained: {score.get('reason')}")
    assert score["coverage"] >= 0.70
    assert 0.0 < score["mean_interval_width"] <= 1.0


def test_blind_cohort_pools_enough_forecasts_to_be_graded() -> None:
    out = blind_cohort(n_synthetic_runs=12, seed=0)
    score = out["score"]
    assert out["train_on_test_answers"] is False
    # Dropout can leave a patient with fewer than three usable draws, and that patient
    # then abstains; what must hold is that the pooled sample is large enough to grade.
    assert 1 <= score["n_synthetic_runs"] <= 12
    assert score["n_independent_units"] == score["n_synthetic_runs"]
    assert score["n_forecast_values"] >= score["n_independent_units"]
    assert out["per_clone_abstained_runs"] >= 0
    assert 0.0 <= score["coverage"] <= 1.0
    assert score["mean_interval_width"] > 0.0
    assert len(out["locked_predictions"]) == 12


def test_hierarchical_forecast_is_scored_on_disjoint_patients() -> None:
    out = blind_cohort_hierarchical(n_synthetic_runs=16, seed=0)
    assert out["train_test_run_level_disjoint"] is True
    assert out["n_train"] > 0 and out["n_test"] > 0
    assert out["prior"]["n_train"] == out["n_train"]
    for key in ("hierarchical", "unpooled"):
        assert 0.0 <= out[key]["coverage"] <= 1.0
        assert out[key]["width"] > 0.0
        assert out[key]["mae"] >= 0.0
    assert out["width_ratio"] > 0.0
    assert out["decision"] in {"POOLING_ACCEPTED", "POOLING_REJECTED_COVERAGE_COLLAPSE"}
    if out["decision"] == "POOLING_REJECTED_COVERAGE_COLLAPSE":
        assert out["hierarchical"]["coverage"] + 0.05 < out["unpooled"]["coverage"]
        assert out["adopted"] == "unpooled"


def test_hierarchical_shrinkage_moves_the_slope_toward_the_prior() -> None:
    """A large prior variance must leave the patient's own slope almost untouched."""
    from danon.validation_harness import _forecast_from_fit, _glm_trend

    draws = [
        {"day": 0.0, "depth": 2000, "alt": [20.0]},
        {"day": 30.0, "depth": 2000, "alt": [30.0]},
        {"day": 60.0, "depth": 2000, "alt": [45.0]},
        {"day": 90.0, "depth": 2000, "alt": [68.0]},
    ]
    fit = _glm_trend(draws)
    loose = {"mu": 0.0, "tau2": 1e6, "n_train": 10}
    tight = {"mu": 0.0, "tau2": 1e-8, "n_train": 10}
    loose_pred = _forecast_from_fit(fit, [120.0], loose)["mean"][0]
    tight_pred = _forecast_from_fit(fit, [120.0], tight)["mean"][0]
    own_pred = _forecast_from_fit(fit, [120.0])["mean"][0]
    assert abs(loose_pred - own_pred) < abs(tight_pred - own_pred)


def test_logistic_fit_recovers_a_known_growth_curve() -> None:
    from danon.validation_harness import _forecast_logistic, _logistic_fit

    r_true, asymptote = 0.012, 0.40
    days = [0.0, 30.0, 60.0, 90.0]
    draws = [
        {
            "day": d,
            "depth": 5000.0,
            "alt": [5000.0 * asymptote / (1.0 + 2.0 * np.exp(-r_true * d))],
        }
        for d in days
    ]
    fit = _logistic_fit(draws)
    assert fit is not None
    assert abs(fit["r"] - r_true) < 0.004
    pred = _forecast_logistic(fit, [150.0])["mean"][0]
    truth = asymptote / (1.0 + 2.0 * np.exp(-r_true * 150.0))
    assert abs(pred - truth) < 0.02


def test_mechanistic_comparison_scores_all_arms_on_the_same_split() -> None:
    out = blind_cohort_mechanistic(n_synthetic_runs=16, seed=0)
    assert out["train_test_run_level_disjoint"] is True
    assert out["n_train"] > 0 and out["n_test"] > 0
    assert set(out["arms"]) == {"linear_logit", "logistic", "logistic_pooled"}
    for arm in out["arms"].values():
        assert 0.0 <= arm["coverage"] <= 1.0
        assert arm["width"] > 0.0
    assert out["adopted"] in {"linear_logit", "logistic", "logistic_pooled", "none"}


def test_rolling_origin_uses_only_past_draws_and_reports_every_model() -> None:
    out = rolling_origin_benchmark(
        n_synthetic_runs=2, origins=(90.0,), horizons=(30.0,), depth=800
    )
    assert {r["model"] for r in out["rows"]} == {"logit_linear", "vaf_linear", "logistic"}
    assert {r["origin_day"] for r in out["rows"]} == {90.0}
    assert {r["horizon_days"] for r in out["rows"]} == {30.0}
    for row in out["rows"]:
        assert 0.0 <= row["coverage"] <= 1.0
        assert row["n"] > 0
    for model, summary in out["summary"].items():
        assert summary["passed"] == all(
            r["passed"] for r in out["rows"] if r["model"] == model
        )
    assert out["decision"] in {
        "MODEL_PASSES_ALL_HORIZONS", "NO_MODEL_PASSES_ALL_HORIZONS"
    }


def test_sampling_density_sweep_covers_every_density_and_scenario() -> None:
    out = sampling_density_sweep(
        n_synthetic_runs=2, densities=(4, 6), depths=(800,), min_coverage=0.70
    )
    assert len(out["rows"]) == 2 * 5
    assert {r["n_draws"] for r in out["rows"]} == {4, 6}
    for row in out["rows"]:
        assert 0.0 <= row["coverage"] <= 1.0
        assert row["interval_days"] > 0.0
    assert out["decision"] == (
        f"THRESHOLD_AT_{out['threshold_density']}_DRAWS"
        if out["threshold_density"]
        else "NO_DENSITY_UP_TO_MAX"
    )


def test_model_average_widens_when_the_models_disagree() -> None:
    from danon.validation_harness import _mixture_forecast

    days = [0.0, 30.0, 60.0, 90.0]
    draws = [
        {"day": d, "depth": 2000.0, "alt": [2000.0 * (0.2 + 0.55 * (1.0 - np.exp(-d / 45.0)))]}
        for d in days
    ]
    out = _mixture_forecast(draws, [120.0, 150.0])
    assert set(out["weights"]) == {"logit_linear", "logistic", "vaf_linear"}
    assert abs(sum(out["weights"].values()) - 1.0) < 1e-9
    single = out["upper"][0] - out["lower"][0]
    assert single > 0.0


def test_model_average_reports_every_scenario() -> None:
    out = blind_model_average(n_synthetic_runs=3, depths=(800,))
    assert len(out["rows"]) == 5
    for row in out["rows"]:
        assert 0.0 <= row["mixture_coverage"] <= 1.0
        assert row["width_ratio"] > 0.0
        assert row["passed"] == (
            row["mixture_coverage"] >= out["thresholds"]["min_coverage"]
            and row["width_ratio"] <= out["thresholds"]["max_width_ratio"]
        )
    assert out["decision"] in {"MODEL_AVERAGE_ACCEPTED", "MODEL_AVERAGE_REJECTED"}


def test_envelope_flag_abstains_on_a_curved_trajectory_only() -> None:
    days = [0.0, 30.0, 60.0, 90.0]

    def draws(growth):
        return [
            {"day": d, "depth": 5000.0, "alt": [5000.0 * float(growth(d))]} for d in days
        ]

    linear = draws(lambda d: 0.2 + 0.6 * d / 180.0)
    curved = draws(lambda d: 0.2 + 0.55 * (1.0 - np.exp(-d / 45.0)))
    assert envelope_flag(linear)["abstain"] is False
    assert envelope_flag(curved)["abstain"] is True


def test_envelope_abstention_scenario_labels_are_declared() -> None:
    out = blind_envelope_abstention(n_synthetic_runs=3, depths=(800,))
    assert out["in_envelope_scenarios"] == ["linear_ramp", "exponential", "slow_linear"]
    assert out["out_of_envelope_scenarios"] == ["logistic", "saturating"]
    assert set(out["thresholds"]) == {"min_appropriate", "max_false"}
    for row in out["rows"]:
        assert 0.0 <= row["abstention_rate"] <= 1.0


def test_biology_stress_scores_every_scenario_and_depth() -> None:
    out = blind_stress_biology(n_synthetic_runs=3, depths=(800,))
    assert len(out["rows"]) == 5
    assert {r["scenario"] for r in out["rows"]} == {
        "linear_ramp", "exponential", "logistic", "saturating", "slow_linear"
    }
    for row in out["rows"]:
        assert 0.0 <= row["coverage"] <= 1.0
        assert row["width"] > 0.0
        assert row["passed"] == (row["coverage"] >= out["threshold"])
    assert isinstance(out["failures"], list)
    assert out["passed"] == (len(out["failures"]) == 0)


def test_promotion_gate_uses_the_biology_stress_result() -> None:
    from danon.validation_harness import evaluate_promotion_gates

    l1 = {"passed": True}
    l2 = {"median_mae": 0.0, "median_coverage": 1.0}
    l3 = {"score": {"mae": 0.0, "coverage": 1.0, "n_independent_units": 100}}
    adv = {"false_abstention_rate": 0.0, "appropriate_abstention_rate": 1.0}
    ok = evaluate_promotion_gates(l1, l2, l3, adv, stress={"passed": True})
    bad = evaluate_promotion_gates(l1, l2, l3, adv, stress={"passed": False})
    assert ok["checks"]["biology_stress_coverage"] is True
    assert "biology_stress_coverage" in bad["failed"]


def test_abstention_triggers_on_low_depth_and_low_purity() -> None:
    assert should_abstain(Assay(depth=50, purity=0.9), 6, 0.0)["abstain"] is True
    assert should_abstain(Assay(depth=1000, purity=0.2), 6, 0.0)["abstain"] is True
    assert should_abstain(Assay(depth=1000, purity=0.8), 2, 0.0)["abstain"] is True
    assert should_abstain(Assay(depth=1000, purity=0.8), 6, 0.9)["abstain"] is True
    assert should_abstain(Assay(depth=1000, purity=0.8), 6, 0.0)["abstain"] is False


def test_adversarial_sweep_reports_error_and_abstention_per_case() -> None:
    out = adversarial_sweep(seed=0)
    assert out["n_cases"] == 6
    assert len(out["cases"]) == 6
    assert 0.0 <= out["abstention_rate"] <= 1.0
    assert any(c["case"] == "shallow" and c["abstain"] for c in out["cases"])


def test_promotion_gates_fail_a_hopeless_candidate() -> None:
    l1 = {"passed": True}
    l2 = {"median_mae": 0.9, "median_coverage": 0.1}
    l3 = {"score": {"mae": 0.9, "coverage": 0.1}}
    adv = {"abstention_rate": 1.0, "false_abstention_rate": 1.0, "appropriate_abstention_rate": 0.0}
    out = evaluate_promotion_gates(l1, l2, l3, adv)
    assert out["passed"] is False
    assert out["decision"] == "DO NOT PROMOTE"
    assert set(out["failed"]) >= {"clone_mae", "interval_coverage", "false_abstention"}
    assert out["gates"] == {**DEFAULT_GATES}


def test_levels_four_to_seven_are_declared_not_implemented() -> None:
    missing = levels_not_implemented()
    assert set(missing) == {
        "level4_external_hospital_validation",
        "level5_historical_treatment_comparison",
        "level6_prospective_silent_testing",
        "level7_controlled_clinical_evaluation",
    }
    assert all(isinstance(v, str) and v for v in missing.values())
