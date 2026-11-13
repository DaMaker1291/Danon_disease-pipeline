"""Contracts for the synthetic eradication benchmark.

The tests pin the distinctions that make the benchmark honest:

* exact zero is eradication; below a detection floor is not;
* a durable remission must be continuous, not merely below the floor at the end;
* a dip below the floor followed by regrowth is recurrence;
* a residual resistant population is counted even when total burden is
  subdetectable;
* the decision rule requires the same arm to achieve elimination and durability;
* the benchmark is labelled synthetic and is not clinical decision support.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from danon.eradication_benchmark import (
    ARTIFACT_STATUS,
    DEFAULT_SHAPES,
    ELIMINATION_RATE_THRESHOLD,
    SCENARIOS,
    ScenarioStrategySummary,
    _decision,
    build_strategies,
    classify_trajectory,
    run_benchmark,
)
from danon.evosteer import DETECTION_BURDEN_DENSITY


def _labels(total, resistant, **kwargs):
    return classify_trajectory(total, resistant, **kwargs)


class TestOutcomeClassification:
    def test_exact_zero_is_total_eradication_but_not_resistant_eradication(self):
        total = np.zeros(120)
        resistant = np.zeros(120)
        out = _labels(total, resistant)
        assert out["eradicated"] is True
        assert out["resistant_ever_present"] is False
        assert out["resistant_eradicated"] is False
        assert out["outcome_class"] == "ERADICATED"
        assert out["undetectable_at_horizon"] is True

    def test_resistant_eradication_requires_a_resistant_population(self):
        total = np.zeros(120)
        total[0] = 10.0
        resistant = np.zeros(120)
        resistant[0] = 10.0
        out = _labels(total, resistant)
        assert out["resistant_ever_present"] is True
        assert out["resistant_eradicated"] is True

    def test_a_zero_resistant_terminal_state_is_not_eradication(self):
        total = np.full(120, 1000.0)
        total[-1] = 0.0
        resistant = np.zeros(120)
        out = _labels(total, resistant)
        assert out["resistant_ever_present"] is False
        assert out["resistant_eradicated"] is False

    def test_continuous_below_floor_is_durable_remission(self):
        total = np.full(120, 1000.0)
        total[10:] = 5.0
        resistant = np.zeros(120)
        resistant[10:] = 1.0
        out = _labels(total, resistant)
        assert out["durable_remission"] is True
        assert out["subdetectable_residual"] is True
        assert out["residual_resistant"] is True
        assert out["outcome_class"] == "DURABLE_REMISSION"

    def test_an_intermittent_dip_is_recurrence_not_durable(self):
        total = np.full(120, 1000.0)
        total[10:20] = 5.0
        total[50:] = 1000.0
        resistant = np.full(120, 5.0)
        out = _labels(total, resistant)
        assert out["transient_regression"] is True
        assert out["recurrence_after_undetectable"] is True
        assert out["durable_remission"] is False
        assert out["outcome_class"] == "RECURRENCE_AFTER_UNDETECTABLE"

    def test_below_floor_at_end_without_a_full_window_is_unconfirmed(self):
        total = np.full(120, 1000.0)
        total[110:] = 5.0
        resistant = np.full(120, 1.0)
        out = _labels(total, resistant)
        assert out["durable_remission"] is False
        assert out["subdetectable_residual"] is True
        assert out["residual_resistant"] is True
        assert out["outcome_class"] == "SUBDETECTABLE_REMISSION_UNCONFIRMED"

    def test_never_below_floor_is_progression(self):
        total = np.full(120, 1000.0)
        resistant = np.full(120, 10.0)
        out = _labels(total, resistant)
        assert out["first_below_detection_day"] is None
        assert out["transient_regression"] is False
        assert out["outcome_class"] == "PROGRESSION_WITHOUT_UNDETECTABLE"

    def test_resistant_burden_cannot_exceed_total(self):
        with pytest.raises(ValueError):
            _labels(np.ones(10), np.full(10, 2.0))

    def test_detection_floor_is_the_engine_constant(self):
        total = np.full(120, DETECTION_BURDEN_DENSITY * 1.01)
        resistant = np.zeros(120)
        assert _labels(total, resistant)["first_below_detection_day"] is None
        total[-1] = DETECTION_BURDEN_DENSITY * 0.99
        assert _labels(total, resistant)["first_below_detection_day"] == 119


class TestStrategies:
    def test_the_grid_is_predeclared_and_matched(self):
        target, full, rule, strategies = build_strategies(365)
        assert len(strategies) == 2 + len(DEFAULT_SHAPES)
        assert sum(s.equal_toxicity for s in strategies) == len(DEFAULT_SHAPES)
        assert all(name for name in full)
        assert target > 0.0
        assert "target" in rule or "damage" in rule
        matched = [s for s in strategies if s.equal_toxicity]
        for strategy in matched:
            assert strategy.cumulative_damage == pytest.approx(target, abs=1e-4)
            assert strategy.matched_scale is not None
            assert 0.0 < strategy.matched_scale <= 1.0
        mtd = next(s for s in strategies if s.role == "full_dose")
        assert mtd.cumulative_damage > target
        no_drug = next(s for s in strategies if s.role == "control")
        assert no_drug.total_mg_m2 == 0.0
        assert no_drug.schedule.describe() == "no drug"

    def test_all_strategies_have_json_safe_descriptions(self):
        _, _, _, strategies = build_strategies(120)
        for strategy in strategies:
            payload = strategy.to_dict()
            assert payload["schedule_text"]
            assert payload["total_mg_m2"] >= 0.0
            json.dumps(payload)


def _summary(strategy, scenario, **rates):
    base = {
        "eradication": 0.0,
        "resistant_eradication": 0.0,
        "sensitive_eradication": 0.0,
        "durable_remission": 0.0,
        "transient_regression": 0.0,
        "recurrence_after_undetectable": 0.0,
        "subdetectable_residual": 0.0,
        "residual_resistant": 0.0,
        "resistant_ever_present": 1.0,
        "undetectable_at_horizon": 0.0,
        "progression": 0.0,
    }
    base.update(rates)
    return ScenarioStrategySummary(
        strategy=strategy,
        scenario=scenario,
        n_seeds=6,
        outcome_counts={},
        rates=base,
        medians={},
        per_seed=[],
    )


class TestDecisionRule:
    def test_same_arm_must_achieve_both_elimination_and_durability(self):
        control = SCENARIOS[0]
        resistant = SCENARIOS[3]
        summaries = [
            _summary("A", resistant.name, resistant_eradication=1.0),
            _summary("B", resistant.name, durable_remission=1.0),
        ]
        decision, findings = _decision(summaries, (control, resistant))
        assert findings["joint_robust_eradication_and_remission"] is False
        assert decision == "RESISTANT_ERADICATION_WITHOUT_ROBUST_DURABLE_REMISSION"

    def test_a_joint_arm_is_required_for_the_strong_claim(self):
        control = SCENARIOS[0]
        resistant = SCENARIOS[3]
        summaries = [
            _summary(
                "joint", resistant.name,
                resistant_eradication=ELIMINATION_RATE_THRESHOLD,
                durable_remission=ELIMINATION_RATE_THRESHOLD,
            ),
        ]
        decision, findings = _decision(summaries, (control, resistant))
        assert findings["joint_robust_eradication_and_remission"] is True
        assert "DURABLE_RESISTANT_ERADICATION" in decision

    def test_eradication_only_in_the_no_resistance_control_is_named(self):
        control = SCENARIOS[0]
        resistant = SCENARIOS[3]
        summaries = [
            _summary("A", control.name, eradication=1.0),
            _summary("A", resistant.name, transient_regression=1.0),
        ]
        decision, findings = _decision(summaries, (control, resistant))
        assert findings["no_resistance_control_eradicated"] is True
        assert decision == "ERADICATION_ONLY_IN_THE_NO_RESISTANCE_CONTROL"

    def test_no_elimination_and_no_transient_is_a_negative_result(self):
        control = SCENARIOS[0]
        resistant = SCENARIOS[3]
        summaries = [_summary("A", resistant.name)]
        decision, findings = _decision(summaries, (control, resistant))
        assert findings["resistant_eradication_observed"] is False
        assert decision == "NO_STRATEGY_ELIMINATES_RESISTANT_SUBCLONES"

    def test_a_zero_resistant_control_cannot_count_as_eradication(self):
        control = SCENARIOS[0]
        resistant = SCENARIOS[3]
        summaries = [
            _summary(
                "A", resistant.name,
                resistant_eradication=1.0,
                durable_remission=1.0,
                resistant_ever_present=0.0,
            ),
        ]
        decision, findings = _decision(summaries, (control, resistant))
        assert findings["resistant_eradication_observed"] is False
        assert findings["joint_robust_eradication_and_remission"] is False
        assert findings["resistant_elimination_strategies"] == []
        assert any(
            pair.endswith(" / A")
            for pair in findings["zero_resistance_strategy_arms_excluded"]
        )
        assert decision == "NO_STRATEGY_ELIMINATES_RESISTANT_SUBCLONES"

    def test_no_treatment_is_not_a_resistant_elimination_strategy(self):
        control = SCENARIOS[0]
        resistant = SCENARIOS[3]
        summaries = [
            _summary(
                "no treatment", resistant.name,
                resistant_eradication=1.0,
                durable_remission=1.0,
                resistant_ever_present=1.0,
            ),
            _summary(
                "A", resistant.name,
                resistant_eradication=1.0,
                durable_remission=1.0,
                resistant_ever_present=1.0,
            ),
        ]
        _, findings = _decision(summaries, (control, resistant))
        assert findings["resistant_elimination_strategies"] == ["A"]
        assert findings["durable_remission_strategies"] == ["A"]


class TestBenchmarkExecution:
    def test_a_small_run_is_labelled_synthetic_and_serializable(self):
        bench = run_benchmark(
            days=120,
            seeds=(0,),
            size=8,
            scenarios=(SCENARIOS[0],),
        )
        payload = bench.to_dict()
        text = json.dumps(payload)
        assert bench.status == ARTIFACT_STATUS
        assert payload["is_clinical_decision_support"] is False
        assert payload["clinical_benefit"] == "UNKNOWN"
        assert payload["no_reinforcement_learning"] is True
        assert payload["evidence_kind"] == "synthetic"
        assert payload["data_linkage_verified"] is False
        assert len(payload["summaries"]) == 2 + len(DEFAULT_SHAPES)
        assert all(s["n_seeds"] == 1 for s in payload["summaries"])
        assert payload["decision"] in {
            "AT_LEAST_ONE_STRATEGY_ACHIEVES_DURABLE_RESISTANT_ERADICATION_IN_SIMULATION",
            "RESISTANT_ERADICATION_WITHOUT_ROBUST_DURABLE_REMISSION",
            "DURABLE_REMISSION_WITHOUT_ROBUST_RESISTANT_ERADICATION",
            "RESISTANT_ERADICATION_OBSERVED_IN_A_MINORITY_OF_SEEDS",
            "ERADICATION_ONLY_IN_THE_NO_RESISTANCE_CONTROL",
            "TRANSIENT_REGRESSION_WITHOUT_RESISTANT_ERADICATION",
            "NO_STRATEGY_ELIMINATES_RESISTANT_SUBCLONES",
        }
        assert "detection_floor" in payload
        assert "is not a ctDNA assay" in payload["detection_floor"]["note"]
        assert "initial_resistant_fraction_status" in payload["scenarios"][0]
        assert text
