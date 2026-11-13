"""
The event-log validator and the synthetic harness: linkage from timestamps, and a
calibration report whose guard is the thing under test.

The guard matters more than the model. A synthetic cohort passes all five links by
construction, so the tests below check that a passing synthetic log still reports
``data_linkage_verified: False`` -- otherwise a demo could be read as a patient
result.
"""

from __future__ import annotations

import copy

import pytest

from danon.event_timeline import (
    LINK_IDS,
    calibration_report,
    fit_logistic,
    isotonic_apply,
    isotonic_fit,
    linkage_from_events,
    platt_apply,
    platt_fit,
    predict_logistic,
    reliability_bins,
    synthetic_cohort,
    synthetic_patient,
    verify_cohort,
)

import numpy as np


def patient(**overrides):
    """A minimal, well-formed logged patient; override one key at a time."""
    base = {
        "patient_id": "P1",
        "baseline_covariates": {"age": 64, "sex": "F", "stage": "IIIA"},
        "timeline": [
            {"event": "biopsy", "timestamp_days": -5, "vaf_profile": {"EGFR": 0.4}},
            {"event": "treatment_start", "timestamp_days": 0, "agent": "osimertinib", "line": 1},
            {"event": "ctdna_draw", "timestamp_days": 90, "vaf_profile": {"EGFR": 0.02}},
            {
                "event": "outcome_assessment",
                "timestamp_days": 180,
                "recist_response": "PR",
                "progression": False,
            },
        ],
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- #
# Linkage from events
# --------------------------------------------------------------------------- #


def test_a_complete_event_log_carries_all_five_links() -> None:
    verdict = linkage_from_events(patient())
    assert verdict["all_five"] is True
    assert verdict["missing"] == []


def test_a_biopsy_after_the_line_is_not_a_pre_treatment_profile() -> None:
    p = patient()
    p["timeline"][0]["timestamp_days"] = 10
    verdict = linkage_from_events(p)
    assert "molecular_before_treatment" in verdict["missing"]
    assert "strictly precedes" in verdict["reasons"]["molecular_before_treatment"]


def test_a_draw_on_the_start_day_is_not_a_followup() -> None:
    p = patient()
    p["timeline"][2]["timestamp_days"] = 0
    verdict = linkage_from_events(p)
    assert "followup_molecular" in verdict["missing"]


def test_a_start_without_a_line_number_is_not_timed_exposure() -> None:
    p = patient()
    del p["timeline"][1]["line"]
    verdict = linkage_from_events(p)
    assert "treatment_and_timing" in verdict["missing"]


def test_an_unrecognised_response_code_is_not_an_endpoint() -> None:
    p = patient()
    p["timeline"][3]["recist_response"] = "improved"
    assert "response_endpoint" in linkage_from_events(p)["missing"]


def test_baseline_needs_both_age_and_sex() -> None:
    p = patient(baseline_covariates={"age": 64})
    assert "baseline_characteristics" in linkage_from_events(p)["missing"]


def test_verify_cohort_counts_each_link() -> None:
    broken = patient()
    broken["timeline"] = broken["timeline"][:2]
    out = verify_cohort([patient(), broken])
    assert out["n_patients"] == 2
    assert out["n_all_five"] == 1
    assert out["counts"]["followup_molecular"] == 1
    assert set(out["counts"]) == set(LINK_IDS)


# --------------------------------------------------------------------------- #
# The synthetic cohort
# --------------------------------------------------------------------------- #


def test_the_same_seed_reproduces_the_same_cohort() -> None:
    a = synthetic_cohort(20, seed=7)
    b = synthetic_cohort(20, seed=7)
    assert [p["simulated_response"] for p in a] == [p["simulated_response"] for p in b]
    assert a == b


def test_a_different_seed_changes_the_cohort() -> None:
    a = synthetic_cohort(20, seed=7)
    b = synthetic_cohort(20, seed=8)
    assert [p["simulated_response"] for p in a] != [p["simulated_response"] for p in b]


def test_every_synthetic_log_passes_all_five_by_construction() -> None:
    cohort = synthetic_cohort(30, seed=3)
    out = verify_cohort(cohort)
    assert out["n_all_five"] == out["n_patients"] == 30


def test_a_synthetic_patient_is_labelled_as_synthetic() -> None:
    p = synthetic_patient(np.random.default_rng(0), 0)
    assert p["evidence_kind"] == "synthetic"
    assert "simulated_response" in p


# --------------------------------------------------------------------------- #
# The harness's guard
# --------------------------------------------------------------------------- #


def test_the_report_never_claims_verified_patient_linkage() -> None:
    report = calibration_report(n=400, seed=1)
    assert report["evidence_kind"] == "synthetic"
    assert report["data_linkage_verified"] is False
    assert report["clinical_benefit"] == "UNKNOWN"


def test_a_verified_estimate_is_bounded_and_inside_its_interval() -> None:
    report = calibration_report(n=600, seed=0)
    p = report["estimated_response_probability"]
    if report["abstain_from_ranking"]:
        assert p is None and report["confidence_interval_95"] == [None, None]
        assert report["reason"]
        return
    lo, hi = report["confidence_interval_95"]
    assert 0.0 < p < 1.0
    assert lo <= p <= hi


def test_the_model_is_scored_against_a_constant_baseline() -> None:
    report = calibration_report(n=600, seed=0)
    if report["abstain_from_ranking"]:
        assert "does not beat" in report["reason"] or "too small" in report["reason"]
        return
    assert report["brier_model"] < report["brier_base"]
    assert report["bins"]


def test_a_small_cohort_abstains_rather_than_fitting() -> None:
    report = calibration_report(n=60, seed=0)
    assert report["abstain_from_ranking"] is True
    assert report["estimated_response_probability"] is None
    assert "too small" in report["reason"]


def test_the_logistic_fit_recovers_a_monotone_direction() -> None:
    """A higher resistant fraction must lower the predicted response probability."""
    rng = np.random.default_rng(11)
    x = rng.random((400, 2))
    y = ((x[:, 0] < 0.5) & (x[:, 1] < 0.5)).astype(float)
    X = np.column_stack([x, np.ones(len(x))])
    beta = fit_logistic(X, y)
    low = predict_logistic(beta, np.array([[0.1, 0.1, 1.0]]))[0]
    high = predict_logistic(beta, np.array([[0.9, 0.9, 1.0]]))[0]
    assert high < low


# ---- recalibration --------------------------------------------------------- #


def test_isotonic_is_non_decreasing() -> None:
    rng = np.random.default_rng(0)
    p = rng.random(200)
    y = (p + rng.normal(0, 0.3, 200) > 0.5).astype(float)
    xs, ys = isotonic_fit(p, y)
    assert np.all(np.diff(ys) >= -1e-12)
    grid = np.linspace(0, 1, 50)
    mapped = isotonic_apply((xs, ys), grid)
    assert np.all(np.diff(mapped) >= -1e-12)
    assert mapped.min() >= 0.0 and mapped.max() <= 1.0


def test_platt_moves_probabilities_into_range() -> None:
    rng = np.random.default_rng(1)
    p = rng.random(300)
    y = (p > 0.5).astype(float)
    beta = platt_fit(p, y)
    out = platt_apply(beta, np.array([0.01, 0.5, 0.99]))
    assert np.all(out > 0.0) and np.all(out < 1.0)
    assert out[0] < out[1] < out[2]


def test_an_unknown_calibrator_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown calibrator"):
        calibration_report(n=400, seed=0, calibrator="temperature")


def test_the_report_carries_raw_and_calibrated_scores_side_by_side() -> None:
    report = calibration_report(n=600, seed=0)
    if report["estimated_response_probability"] is None:
        pytest.skip(f"harness abstained: {report['reason']}")
    block = report["calibration"]
    assert block["method"] == "isotonic"
    assert block["brier_raw"] and block["brier_calibrated"]
    assert len(block["bins_raw"]) == len(block["bins_calibrated"])
    # The calibrator must actually be applied, not merely reported.
    assert block["bins_raw"] != block["bins_calibrated"]
    assert report["brier_model"] == block["brier_calibrated"]


def test_interaction_terms_can_be_switched_off() -> None:
    with_int = calibration_report(n=600, seed=0, interactions=True)
    without = calibration_report(n=600, seed=0, interactions=False)
    if with_int["estimated_response_probability"] is None or without[
        "estimated_response_probability"
    ] is None:
        pytest.skip("harness abstained")
    assert with_int["interactions"] is True and without["interactions"] is False
    assert "vaf_x_resistant" in with_int["coefficients"]
    assert "vaf_x_resistant" not in without["coefficients"]


def test_reliability_bins_cover_every_row() -> None:
    p = np.linspace(0.01, 0.99, 100)
    y = (p > 0.5).astype(float)
    bins = reliability_bins(p, y, k=5)
    assert sum(b["n"] for b in bins) == 100
    assert len(bins) == 5
