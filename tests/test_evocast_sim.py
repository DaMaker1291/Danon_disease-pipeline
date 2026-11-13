"""
The simulator's contracts: the SSA matches its mean-field twin, resistance emerges
only from the mechanism, the estimator refuses too-few points, and no output ever
claims to be patient evidence.
"""

from __future__ import annotations

import numpy as np
import pytest

from danon.evocast_sim import (
    BUDGET,
    Params,
    calibration,
    dp_policy,
    estimate_selection,
    gillespie,
    infer_tree,
    make_params,
    replicator,
    run_patient,
    run_trial,
    schedule_trial,
    SYNTHETIC,
)


def test_the_same_seed_reproduces_a_trajectory() -> None:
    a = gillespie(Params(), lambda t: 1.0, seed=5)
    b = gillespie(Params(), lambda t: 1.0, seed=5)
    assert [s.tolist() for s in a["sizes"]] == [s.tolist() for s in b["sizes"]]


def test_a_different_seed_diverges() -> None:
    a = gillespie(Params(), lambda t: 1.0, seed=5)
    b = gillespie(Params(), lambda t: 1.0, seed=6)
    assert [s.tolist() for s in a["sizes"]] != [s.tolist() for s in b["sizes"]]


def test_state_never_goes_negative_and_the_horizon_is_respected() -> None:
    out = gillespie(Params(), lambda t: 1.0, seed=1)
    assert all(float(np.min(s)) >= 0.0 for s in out["sizes"])
    assert max(out["times"]) <= Params().horizon_days + 1e-9


def test_mutation_off_means_no_resistance_appears() -> None:
    p = make_params(mutation=0.0, initial=(100.0, 0.0, 0.0))
    out = gillespie(p, lambda t: 1.0, seed=2)
    assert all(float(s[1] + s[2]) == 0.0 for s in out["sizes"])


def test_a_killed_sensitive_population_is_released_competitively() -> None:
    """With kill on, the resistant fraction must end above where it started."""
    p = Params()
    out = gillespie(p, lambda t: 1.0, seed=3)
    first = out["sizes"][0]
    last = out["sizes"][-1]
    assert float(last[1] / last.sum()) > float(first[1] / first.sum())


def test_the_stochastic_engine_tracks_its_mean_field_twin() -> None:
    """A directional agreement, not equality: the SSA is stochastic and the ODE is not."""
    p = Params()
    ssa = gillespie(p, lambda t: 1.0, seed=7)
    ode = replicator(p, lambda t: 1.0, dt=0.5)
    ssa_end = float(ssa["sizes"][-1].sum()) / p.K
    ode_end = float(ode["sizes"][-1].sum()) / p.K
    assert abs(ssa_end - ode_end) < 0.35
    ssa_r = float(ssa["sizes"][-1][1] / max(1e-9, ssa["sizes"][-1].sum()))
    ode_r = float(ode["sizes"][-1][1] / max(1e-9, ode["sizes"][-1].sum()))
    assert abs(ssa_r - ode_r) < 0.35


# --------------------------------------------------------------------------- #
# Estimation
# --------------------------------------------------------------------------- #


def test_the_estimator_recovers_a_known_growth_rate() -> None:
    times = np.linspace(0, 60, 7)
    true_rate = 0.012
    p0 = 0.05
    fractions = 1.0 / (1.0 + np.exp(-(np.log(p0 / (1 - p0)) + true_rate * times)))
    fit = estimate_selection(times, fractions)
    assert fit["estimated"] is True
    assert abs(fit["slope_per_day"] - true_rate) < 0.002
    lo, hi = fit["interval_95"]
    assert lo <= fit["slope_per_day"] <= hi


def test_two_points_are_refused_rather_than_fitted() -> None:
    fit = estimate_selection([0.0, 30.0], [0.1, 0.3])
    assert fit["estimated"] is False
    assert "3 required" in fit["reason"]


def test_the_tree_is_an_inferred_nesting_with_one_row_per_clone() -> None:
    fractions = [[0.5, 0.4], [0.2, 0.15], [0.1, 0.05]]
    edges = infer_tree(fractions)
    assert len(edges) == 3
    assert edges[0]["parent"] is None
    assert edges[1]["parent"] == 0
    assert all(e["inferred"] is True for e in edges)


# --------------------------------------------------------------------------- #
# Control and the trial
# --------------------------------------------------------------------------- #


def test_the_policy_returns_a_binary_action_table() -> None:
    policy = dp_policy(Params(), epochs=6, epoch_days=10.0)
    actions = policy["action"]
    assert set(np.unique(actions)).issubset({0, 1})
    assert actions.shape[2] == BUDGET + 1


def test_adaptive_dosing_delivers_less_than_continuous_mtd() -> None:
    policy = dp_policy(Params())
    record = run_patient(policy, seed=0)
    assert record["arms"]["adaptive"]["dose_delivered"] <= record["arms"]["mtd"]["dose_delivered"]


def test_a_record_carries_the_five_links_and_the_synthetic_guard() -> None:
    record = run_patient(dp_policy(Params()), seed=1)
    assert record["evidence_kind"] == SYNTHETIC
    assert record["data_linkage_verified"] is False
    assert record["clinical_benefit"] == "UNKNOWN"
    assert record["baseline_profile"]["n_subclones_reported"] == 1000
    assert record["treatment_start_day"] == 0
    assert len(record["ctdna_draw_days"]) >= 2
    assert record["outcome"]["recist"] in ("PR", "SD", "PD", "CR")


def test_the_trial_reports_both_arms_and_the_velocity_target() -> None:
    trial = run_trial(12, seed=0)
    assert trial["n_patients"] == 12
    assert set(trial["arms"]) == {"mtd", "adaptive"}
    assert isinstance(trial["target_velocity_reduction_90pct_met"], bool)
    assert trial["resistance_velocity_ratio"] == trial["resistance_velocity_ratio"]  # not NaN


def test_calibration_abstains_below_the_sample_floor() -> None:
    trial = run_trial(20, seed=0)
    cal = calibration(trial)
    assert cal["abstain"] is True
    assert cal["estimated_response_probability"] is None
    assert "too small" in cal["reason"]


def test_calibration_never_claims_verified_patient_linkage() -> None:
    trial = run_trial(40, seed=0)
    cal = calibration(trial)
    assert cal["evidence_kind"] == SYNTHETIC
    assert cal["data_linkage_verified"] is False
    assert cal["clinical_benefit"] == "UNKNOWN"


def test_a_probability_is_bounded_when_one_is_emitted() -> None:
    trial = run_trial(120, seed=0)
    cal = calibration(trial)
    if cal["abstain"]:
        pytest.skip(f"abstained: {cal['reason']}")
    p = cal["estimated_response_probability"]
    lo, hi = cal["confidence_interval_95"]
    assert 0.0 < p < 1.0
    assert 0.0 < lo <= p <= hi < 1.0
    assert len(cal["bins"]) == 5
    diag = cal["diagnostics"]
    assert 0.0 <= diag["ece_10_equal_width_bins"] <= 1.0
    assert diag["log_loss"] >= 0.0
    assert np.isfinite(diag["calibration_slope"])
    assert np.isfinite(diag["calibration_intercept"])
    lo_b, hi_b = diag["brier_interval_95"]
    assert 0.0 <= lo_b <= hi_b <= 1.0
    assert diag["n_patients"] == len(trial["records"])


def test_schedule_exposure_is_time_weighted_not_sampled_at_draws() -> None:
    """A 1-in-3 pulse must report ~1/3 of MTD exposure, not 1.0."""
    out = schedule_trial(4, seed=0)
    s = out["schedules"]
    assert s["mtd_continuous"]["dose_fraction_of_mtd"] == pytest.approx(1.0)
    assert s["alternating_10d"]["dose_fraction_of_mtd"] == pytest.approx(0.5, abs=0.02)
    assert s["pulse_1in3"]["dose_fraction_of_mtd"] == pytest.approx(1 / 3, abs=0.02)
    assert s["pulse_1in3"]["dose_fraction_at_draw_days"] == pytest.approx(1.0)
