"""Contracts for the read-only eradication failure attribution.

The locked production artifact must not move. These tests pin the hash, the
recorded-versus-absent distinction, the failure classifications and the
refusal to turn the attribution into a clinical claim.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from danon.eradication_failure_attribution import (
    ARTIFACT_PATH,
    LOCK_PATH,
    build_attribution,
    iter_runs,
    load_locked_artifact,
    read_locked_hash,
    render_report,
    render_requirements,
    sha256_file,
    write_outputs,
)


@pytest.fixture(scope="module")
def payload():
    return load_locked_artifact(ARTIFACT_PATH, LOCK_PATH)


@pytest.fixture(scope="module")
def attribution(payload):
    return build_attribution(payload, artifact_path=ARTIFACT_PATH)


class TestLock:
    def test_artifact_hash_matches_the_lock(self):
        assert sha256_file(ARTIFACT_PATH) == read_locked_hash(LOCK_PATH)

    def test_grid_is_the_declared_immutable_grid(self, payload):
        assert payload["days"] == 365
        assert payload["size"] == 16
        assert payload["seeds"] == [0, 1, 2, 3, 4, 5]
        assert len(payload["scenarios"]) == 5
        assert len(payload["strategies"]) == 6
        assert len(list(iter_runs(payload))) == 180
        assert len(payload["summaries"]) == 30
        assert payload["decision"] == "ERADICATION_ONLY_IN_THE_NO_RESISTANCE_CONTROL"

    def test_analysis_does_not_modify_the_artifact(self, payload):
        before = sha256_file(ARTIFACT_PATH)
        build_attribution(payload, artifact_path=ARTIFACT_PATH)
        assert sha256_file(ARTIFACT_PATH) == before


class TestMissingMetrics:
    def test_absent_trajectory_fields_are_explicit_not_inferred(self, attribution):
        run = attribution["runs"][0]
        assert run["resistant_populations"]["per_clone"]["status"] == "NOT_RECORDED"
        assert run["resistant_populations"]["minimum_resistant_burden"]["status"] == "NOT_RECORDED"
        assert run["timing"]["time_to_first_resistant_expansion"]["status"] == "NOT_RECORDED"
        assert run["timing"]["exact_recurrence_day"]["status"] == "NOT_RECORDED"
        assert run["exposure"]["measured_tumour_exposure"]["status"] == "NOT_RECORDED"

    def test_recorded_aggregate_is_present(self, attribution):
        run = attribution["runs"][0]
        assert "final_burden" in run
        assert "max_resistant" in run["final_burden"]
        assert "anc_nadir_x10e9_l" in run["toxicity"]
        assert "days_below_label_floor" in run["toxicity"]


class TestFailureClassification:
    def test_persistent_resistance_is_classified(self, attribution):
        run = next(
            r for r in attribution["runs"]
            if "RESISTANT_POPULATION_NEVER_ELIMINATED" in r["failure_flags"]
        )
        assert run["final_burden"]["resistant"] > 0.0
        assert run["resistant_populations"]["aggregate"]["ever_present"] is True
        assert run["clinical_claim"] == "NONE"

    def test_toxic_total_eradication_is_not_a_success(self, attribution):
        run = next(
            r for r in attribution["runs"]
            if r["strategy"] == "full-dose MTD (continuous A)"
            and r["scenario"] == "no_resistance_control"
        )
        assert "TOTAL_ERADICATION" in run["failure_flags"]
        assert "TOXICITY_LIMITED" in run["failure_flags"]
        assert run["dominant_recorded_failure"] == "TOTAL_ERADICATION_WITH_TOXICITY"
        assert run[
            "joint_resistant_elimination_durable_remission_acceptable_toxicity"
        ] is False

    def test_joint_success_count_is_zero(self, attribution):
        assert attribution["headline"]["joint_success_runs"] == 0
        assert attribution["claims"]["clinical_claim"] == "NONE"
        assert attribution["claims"]["clinical_benefit"] == "UNKNOWN"
        assert attribution["claims"]["is_clinical_decision_support"] is False


class TestComparison:
    def test_pareto_is_multi_objective_and_has_no_composite_score(self, attribution):
        comparison = attribution["strategy_comparison"]
        assert comparison["composite_score_used"] is False
        assert comparison["pareto_global"]["frontier"]
        assert len(comparison["pareto_global"]["objectives"]) == 5
        assert comparison["pareto_global"]["composite_score_used"] is False

    def test_paired_comparison_uses_all_pairs(self, attribution):
        paired = attribution["strategy_comparison"]["paired_vs_reference"]
        assert paired["n_pairs"] == 30
        assert paired["reference"] == "standard 5/28 @ equal toxicity"
        for strategy, metrics in paired["by_strategy"].items():
            assert strategy != paired["reference"]
            assert "final_total_burden" in metrics
            assert "cumulative_damage" in metrics
            assert "pfs_day" in metrics


class TestOutputs:
    def test_reports_state_the_limits_and_refusal(self, attribution):
        report = render_report(attribution)
        requirements = render_requirements(attribution)
        assert attribution["artifact"]["sha256"] in report
        assert "NOT_RECORDED" in report
        assert "DO NOT PROMOTE" in report
        assert "No biological validation has been performed" in requirements
        assert "Prediction lock and blinding" in requirements
        assert "treatment recommendation" in requirements

    def test_write_outputs_does_not_touch_the_artifact(self, attribution, tmp_path):
        before = sha256_file(ARTIFACT_PATH)
        out = tmp_path / "attribution.json"
        report = tmp_path / "report.md"
        req = tmp_path / "requirements.md"
        write_outputs(
            attribution,
            json_path=str(out),
            report_path=str(report),
            requirements_path=str(req),
            artifact_path=ARTIFACT_PATH,
        )
        assert sha256_file(ARTIFACT_PATH) == before
        loaded = json.loads(out.read_text(encoding="utf-8"))
        assert loaded["artifact"]["sha256"] == before
        assert report.read_text(encoding="utf-8")
        assert req.read_text(encoding="utf-8")

    def test_refuses_to_overwrite_the_artifact(self, attribution):
        with pytest.raises(ValueError):
            write_outputs(
                attribution,
                json_path=ARTIFACT_PATH,
                report_path="unused_report.md",
                requirements_path="unused_requirements.md",
                artifact_path=ARTIFACT_PATH,
            )
