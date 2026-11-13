"""
The study's numbers and its refusals, checked against each other.

The sample size is derived here, and the protocol document is checked against
the derivation: a protocol that quotes a number the code does not produce is
the same failure mode as a README that advertises a stale claim count, and the
repository already refuses that one.
"""

from __future__ import annotations

import os

import pytest

from danon.provenance import EvidenceStatus
from danon.study_data_requirements import (
    MINIMUM_DATASET,
    PRIMARY_ENDPOINT,
    REGULATORY_PATH,
    SECONDARY_ENDPOINTS,
    design_summary,
    evidence_rungs,
    gap_ledger,
    two_proportion_sample_size,
    what_this_cannot_do,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTOCOL = os.path.join(ROOT, "danon", "decision_change_study_protocol.md")


# --------------------------------------------------------------------------- #
# The arithmetic
# --------------------------------------------------------------------------- #


def test_the_published_design_is_the_derived_one() -> None:
    base = two_proportion_sample_size(0.30, 0.20)
    assert base["per_arm"] == 294.0
    assert base["total"] == 588.0


def test_sample_size_is_symmetric_in_the_two_proportions() -> None:
    assert (
        two_proportion_sample_size(0.30, 0.20)["per_arm"]
        == two_proportion_sample_size(0.20, 0.30)["per_arm"]
    )


def test_a_smaller_effect_needs_more_patients() -> None:
    five_points = two_proportion_sample_size(0.30, 0.25)["per_arm"]
    ten_points = two_proportion_sample_size(0.30, 0.20)["per_arm"]
    assert five_points > ten_points


def test_more_power_needs_more_patients() -> None:
    eighty = two_proportion_sample_size(0.30, 0.20, power=0.80)["per_arm"]
    ninety = two_proportion_sample_size(0.30, 0.20, power=0.90)["per_arm"]
    assert ninety > eighty


@pytest.mark.parametrize(
    "p1,p2",
    [(0.0, 0.2), (1.0, 0.2), (0.3, -0.1), (0.3, 0.3)],
)
def test_degenerate_inputs_raise_rather_than_returning_a_number(p1: float, p2: float) -> None:
    with pytest.raises(ValueError):
        two_proportion_sample_size(p1, p2)


def test_the_design_applies_dropout_and_the_interim_look() -> None:
    design = design_summary()
    assert design["per_arm"] < design["per_arm_after_interim"]
    assert design["per_arm_after_interim"] < design["per_arm_enrolled"]
    assert design["total_enrolled"] == 2 * design["per_arm_enrolled"]
    assert design["interim_at"] == design["total_enrolled"] / 2


def test_the_protocol_document_quotes_the_derived_numbers() -> None:
    """The document cannot drift from the arithmetic the way a README can."""
    design = design_summary()
    with open(PROTOCOL, encoding="utf-8") as fh:
        text = fh.read()
    assert f"{int(design['per_arm'])} per arm" in text
    assert f"{int(design['total'])}" in text
    assert f"{int(design['per_arm_after_interim'])} per arm" in text
    assert f"{int(design['per_arm_enrolled'])} per arm" in text
    assert f"{int(design['total_enrolled'])} patients" in text
    assert f"after {int(design['interim_at'])} patients" in text


def test_the_protocol_states_the_disclaimer_and_a_stopping_rule() -> None:
    with open(PROTOCOL, encoding="utf-8") as fh:
        text = fh.read()
    assert "not been shown to stop or cure cancer or improve survival" in text
    assert "Stopping rule" in text or "stopping rule" in text
    assert "not_assessed" in text


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


def test_the_primary_endpoint_is_a_decision_change_not_an_outcome() -> None:
    assert "not assessed" in PRIMARY_ENDPOINT.definition
    assert "survival" not in PRIMARY_ENDPOINT.definition.lower()
    assert PRIMARY_ENDPOINT.direction == "lower is better"


def test_every_endpoint_says_how_it_is_measured() -> None:
    for endpoint in (PRIMARY_ENDPOINT,) + SECONDARY_ENDPOINTS:
        assert endpoint.measurement
        assert endpoint.minimum_effect
        assert endpoint.why_it_matters


def test_the_exploratory_endpoints_are_named_as_such() -> None:
    for endpoint in SECONDARY_ENDPOINTS:
        if endpoint.id == "treatment_change_within_90_days":
            assert "exploratory" in endpoint.direction
            assert "underpowered" in endpoint.minimum_effect


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #


def test_the_dataset_carries_the_fields_the_endpoint_needs() -> None:
    names = {field.name for field in MINIMUM_DATASET}
    for required in ("report_text", "ordered_mechanisms", "board_id", "arm", "triage_shown"):
        assert required in names, f"the primary endpoint needs {required}"


def test_refused_fields_explain_why_no_proxy_exists() -> None:
    refused = [f for f in MINIMUM_DATASET if f.kind == "refused"]
    assert refused
    for field in refused:
        assert "no" in field.why.lower() or "not" in field.why.lower()


def test_every_dataset_field_declares_an_admissible_kind() -> None:
    assert {field.kind for field in MINIMUM_DATASET} <= {"required", "proxy", "refused"}


def test_the_two_outcome_shaped_fields_are_refused() -> None:
    kinds = {field.name: field.kind for field in MINIMUM_DATASET}
    assert kinds["predicted_tumour_response"] == "refused"
    assert kinds["survival_benefit_estimate"] == "refused"


# --------------------------------------------------------------------------- #
# The regulatory route
# --------------------------------------------------------------------------- #


def test_the_evidence_ladder_is_the_regulatory_module_single_source() -> None:
    rungs = evidence_rungs()
    assert [r["rung"] for r in rungs] == [1, 2, 3, 4, 5]
    rung4 = next(r for r in rungs if r["rung"] == 4)
    assert rung4["status"] == EvidenceStatus.UNKNOWN.value
    ledger = {row["question"]: row for row in gap_ledger()}
    ordering = next(r for q, r in ledger.items() if q.startswith("Does showing the triage"))
    assert ordering["status"] == rung4["status"]
    assert "decision_change_study_protocol" in rung4["design_required"]


def test_the_route_names_the_cds_criteria_and_the_clinical_step() -> None:
    ids = {step.id for step in REGULATORY_PATH}
    assert "cds_criteria" in ids
    assert "clinical_validation" in ids
    assert "quality_system" in ids
    assert "device_route" in ids


def test_every_step_states_what_the_repository_cannot_provide() -> None:
    for step in REGULATORY_PATH:
        assert step.repo_provides
        assert step.repo_cannot_provide


def test_the_route_does_not_claim_a_clearance() -> None:
    provided = " ".join(step.repo_provides for step in REGULATORY_PATH).lower()
    assert "cleared" not in provided
    assert "approved by" not in provided
    assert "clearance letter" not in provided


# --------------------------------------------------------------------------- #
# The ledger
# --------------------------------------------------------------------------- #


def test_the_ledger_marks_the_effect_questions_unknown() -> None:
    rows = {row["question"]: row for row in gap_ledger()}
    ordering = next(r for q, r in rows.items() if q.startswith("Does showing the triage"))
    outcome = next(
        r for q, r in rows.items() if q.startswith("Does a changed order improve")
    )
    assert ordering["status"] == EvidenceStatus.UNKNOWN.value
    assert outcome["status"] == EvidenceStatus.UNKNOWN.value
    assert "prospective" in ordering["what_would_change_it"].lower()


def test_the_ledger_records_the_map_as_measured_and_incomplete() -> None:
    rows = {row["question"]: row for row in gap_ledger()}
    complete = next(r for q, r in rows.items() if q.startswith("Is the resistance map complete"))
    assert complete["status"] == EvidenceStatus.PROVEN_FAILED.value
    assert "12%" in complete["evidence_today"] or "21 of 175" in complete["evidence_today"]


def test_every_ledger_status_is_from_the_provenance_vocabulary() -> None:
    vocabulary = {status.value for status in EvidenceStatus}
    for row in gap_ledger():
        assert row["status"] in vocabulary


def test_every_ledger_row_says_why_online_data_cannot_close_it() -> None:
    for row in gap_ledger():
        assert row["why_online_data_cannot_close_it"]
        assert row["evidence_today"]
        assert row["what_would_change_it"]


def test_the_refusals_name_the_trial_and_the_dataset() -> None:
    lines = " ".join(what_this_cannot_do()).lower()
    assert "trial" in lines
    assert "dataset" in lines
    assert "survival" in lines or "outcome" in lines
