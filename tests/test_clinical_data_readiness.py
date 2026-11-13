"""Contracts for the clinical-data readiness validator.

The fixtures are synthetic. The tests prove that declared field names cannot
substitute for values, that a baseline sample must precede time zero, and that
complete linkage requires all four links in the same patient.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from danon.clinical_data_readiness import (
    Outcome,
    Patient,
    Sample,
    TreatmentLine,
    summarize,
    validate_cohort,
)


def _valid():
    p = Patient("P1", date(2020, 1, 1), date(2020, 2, 1))
    baseline = Sample(
        "S1", "P1", date(2020, 1, 15), "baseline",
        vaf=0.10, depth=500, assay_lod=0.01,
    )
    follow = Sample(
        "S2", "P1", date(2020, 3, 1), "followup",
        vaf=0.05, depth=500, assay_lod=0.01,
    )
    line = TreatmentLine(
        "L1", "P1", 1, "temozolomide", date(2020, 2, 1),
        dose=150.0, dose_unit="mg/m2", stop_reason="ongoing",
    )
    outcome = Outcome("P1", progression_date=date(2020, 6, 1))
    return [p], [baseline, follow], [line], [outcome]


def _codes(report):
    return {i.code for i in report.errors}


class TestValidCohort:
    def test_a_value_linked_cohort_is_ready(self):
        report = validate_cohort(*_valid())
        assert report.analysis_ready is True
        assert report.n_complete_linkage == 1
        assert report.n_baseline_molecular == 1
        assert report.n_treatment_with_start == 1
        assert report.n_followup_molecular == 1
        assert report.n_patients_with_outcome == 1
        assert not report.errors
        assert "analysis_ready: True" in summarize(report)

    def test_report_is_json_serializable(self):
        report = validate_cohort(*_valid())
        payload = report.to_dict()
        json.dumps(payload)
        assert payload["analysis_ready"] is True
        assert payload["n_complete_linkage"] == 1
        assert "linkage_rule" in payload
        assert "what_this_does_not_establish" in payload


class TestLinkage:
    def test_an_orphan_sample_blocks_readiness(self):
        p, samples, lines, outcomes = _valid()
        samples.append(
            Sample("S3", "P2", date(2020, 1, 20), "baseline", vaf=0.1)
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "ORPHAN_SAMPLE" in _codes(report)
        assert report.analysis_ready is False

    def test_an_orphan_treatment_blocks_readiness(self):
        p, samples, lines, outcomes = _valid()
        lines.append(
            TreatmentLine("L2", "P2", 1, "drug", date(2020, 2, 1))
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "ORPHAN_TREATMENT" in _codes(report)

    def test_a_sample_cannot_point_to_another_patients_line(self):
        p, samples, lines, outcomes = _valid()
        samples[1] = Sample(
            "S2", "P1", date(2020, 3, 1), "followup",
            treatment_line_id="L9", vaf=0.05,
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "ORPHAN_SAMPLE_LINE" in _codes(report)

    def test_complete_linkage_requires_a_followup_sample(self):
        p, samples, lines, outcomes = _valid()
        samples = [s for s in samples if s.timepoint != "followup"]
        report = validate_cohort(p, samples, lines, outcomes)
        assert report.n_complete_linkage == 0
        assert "NO_COMPLETE_PATIENT_LINKAGE" in _codes(report)

    def test_complete_linkage_requires_a_molecular_baseline(self):
        p, samples, lines, outcomes = _valid()
        samples[0] = Sample(
            "S1", "P1", date(2020, 1, 15), "baseline", vaf=None
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert report.n_complete_linkage == 0
        assert "NO_COMPLETE_PATIENT_LINKAGE" in _codes(report)


class TestTemporalConsistency:
    def test_baseline_must_precede_time_zero(self):
        p, samples, lines, outcomes = _valid()
        samples[0] = Sample(
            "S1", "P1", date(2020, 2, 1), "baseline", vaf=0.1
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "BASELINE_NOT_BEFORE_TIME_ZERO" in _codes(report)

    def test_followup_must_follow_time_zero(self):
        p, samples, lines, outcomes = _valid()
        samples[1] = Sample(
            "S2", "P1", date(2020, 1, 20), "followup", vaf=0.1
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "FOLLOWUP_NOT_AFTER_TIME_ZERO" in _codes(report)

    def test_treatment_cannot_end_before_it_starts(self):
        p, samples, lines, outcomes = _valid()
        lines[0] = TreatmentLine(
            "L1", "P1", 1, "temozolomide", date(2020, 3, 1),
            end_date=date(2020, 2, 1), stop_reason="progression",
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "TREATMENT_END_BEFORE_START" in _codes(report)

    def test_treatment_start_is_required(self):
        p, samples, lines, outcomes = _valid()
        lines[0] = TreatmentLine(
            "L1", "P1", 1, "temozolomide", None,
            dose=150.0, dose_unit="mg/m2",
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "MISSING_TREATMENT_START" in _codes(report)

    def test_progression_cannot_precede_time_zero(self):
        p, samples, lines, outcomes = _valid()
        outcomes[0] = Outcome("P1", progression_date=date(2020, 1, 1))
        report = validate_cohort(p, samples, lines, outcomes)
        assert "PROGRESSION_BEFORE_TIME_ZERO" in _codes(report)

    def test_death_cannot_precede_progression(self):
        p, samples, lines, outcomes = _valid()
        outcomes[0] = Outcome(
            "P1", progression_date=date(2020, 6, 1), death_date=date(2020, 5, 1)
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "DEATH_BEFORE_PROGRESSION" in _codes(report)

    def test_no_outcome_and_no_followup_is_an_error(self):
        p, samples, lines, outcomes = _valid()
        outcomes[0] = Outcome("P1")
        report = validate_cohort(p, samples, lines, outcomes)
        assert "NO_OUTCOME_OR_FOLLOWUP" in _codes(report)

    def test_a_censored_patient_needs_a_reason(self):
        p, samples, lines, outcomes = _valid()
        outcomes[0] = Outcome(
            "P1", last_follow_up_date=date(2020, 6, 1)
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "MISSING_CENSORING_REASON" in _codes(report)


class TestSchemaValues:
    def test_duplicate_patient_id_is_an_error(self):
        p, samples, lines, outcomes = _valid()
        p.append(Patient("P1", date(2020, 1, 1), date(2020, 2, 1)))
        report = validate_cohort(p, samples, lines, outcomes)
        assert "DUPLICATE_PATIENT_ID" in _codes(report)

    def test_vaf_must_be_a_fraction(self):
        p, samples, lines, outcomes = _valid()
        samples[0] = Sample(
            "S1", "P1", date(2020, 1, 15), "baseline", vaf=1.5
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "VAF_OUT_OF_RANGE" in _codes(report)

    def test_dose_needs_a_unit(self):
        p, samples, lines, outcomes = _valid()
        lines[0] = TreatmentLine(
            "L1", "P1", 1, "temozolomide", date(2020, 2, 1),
            dose=150.0, dose_unit=None, stop_reason="ongoing",
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "DOSE_WITHOUT_UNIT" in _codes(report)

    def test_duplicate_line_number_is_an_error(self):
        p, samples, lines, outcomes = _valid()
        lines.append(
            TreatmentLine(
                "L2", "P1", 1, "drug-b", date(2020, 7, 1),
                stop_reason="progression",
            )
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "DUPLICATE_LINE_NUMBER" in _codes(report)

    def test_overlapping_same_agent_is_an_error(self):
        p, samples, lines, outcomes = _valid()
        lines[0] = TreatmentLine(
            "L1", "P1", 1, "temozolomide", date(2020, 2, 1),
            end_date=date(2020, 5, 1), stop_reason="toxicity",
        )
        lines.append(
            TreatmentLine(
                "L2", "P1", 2, "temozolomide", date(2020, 4, 1),
                end_date=date(2020, 6, 1), stop_reason="progression",
            )
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "OVERLAPPING_SAME_AGENT" in _codes(report)

    def test_overlapping_different_agents_is_a_warning_not_a_pass(self):
        p, samples, lines, outcomes = _valid()
        lines[0] = TreatmentLine(
            "L1", "P1", 1, "temozolomide", date(2020, 2, 1),
            end_date=date(2020, 5, 1), stop_reason="toxicity",
        )
        lines.append(
            TreatmentLine(
                "L2", "P1", 2, "drug-b", date(2020, 4, 1),
                end_date=date(2020, 6, 1), stop_reason="progression",
            )
        )
        report = validate_cohort(p, samples, lines, outcomes)
        assert "OVERLAPPING_LINES" in {i.code for i in report.warnings}
        assert report.analysis_ready is True

    def test_empty_cohort_is_not_ready(self):
        report = validate_cohort([], [], [], [])
        assert report.analysis_ready is False
        assert "EMPTY_COHORT" in _codes(report)
        assert "NO_COMPLETE_PATIENT_LINKAGE" not in _codes(report)
