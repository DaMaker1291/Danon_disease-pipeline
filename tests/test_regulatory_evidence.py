"""
Tests for the regulatory-evidence module.

The point of these tests is not that the functions run: it is that the module
cannot quietly promote the tool. Rung 4 must stay empty, the CDS verdict must
keep naming where the line falls, and every ledger row must carry both its
record and its re-derivation.
"""

from __future__ import annotations

import os

import pytest

from danon.regulatory_evidence import (
    AUDIT_LEDGER,
    DATA_SOURCES,
    EVIDENCE_RUNGS,
    audit_ledger,
    cds_classification,
    evidence_ladder,
    REGULATORY_REFERENCES,
    outcome_field_availability,
    outcome_gap_analysis,
    regulatory_evidence_provenance,
    source_catalog,
    what_this_cannot_support,
)
from danon.provenance import EvidenceStatus

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES_RECORD = os.path.join(REPO_ROOT, "outputs_real", "regulatory_sources_probe.json")

requires_probe = pytest.mark.skipif(
    not os.path.exists(SOURCES_RECORD),
    reason="regulatory_sources_probe.json absent; run python _regulatory_sources_probe.py",
)


# --------------------------------------------------------------------------- #
# The ladder
# --------------------------------------------------------------------------- #


def test_the_ladder_has_five_rungs_in_order():
    rows = evidence_ladder()
    assert [r["rung"] for r in rows] == [1, 2, 3, 4, 5]


def test_rung_one_is_established_and_names_the_recorded_numbers():
    rung = evidence_ladder()[0]
    assert rung["status"] == EvidenceStatus.ESTABLISHED.value
    joined = rung["what_this_repo_has"]
    for token in ("2,943", "736", "88%"):
        assert token in joined, f"rung 1 no longer reports {token}"


def test_the_benefit_rung_is_empty_and_says_so():
    """Rung 4 is the only rung that can speak to benefit. It must stay unclaimed."""
    rung = evidence_ladder()[3]
    assert rung["status"] == EvidenceStatus.UNKNOWN.value
    assert "no patient has been enrolled" in rung["what_this_repo_has"]


def test_every_rung_above_one_carries_a_reason_it_is_not_higher():
    for row in evidence_ladder()[1:]:
        assert row["why_not_higher"].strip()
        assert len(row["why_not_higher"]) > 40


def test_no_rung_claims_survival_benefit():
    for row in evidence_ladder():
        if row["status"] == EvidenceStatus.ESTABLISHED.value:
            assert row["rung"] == 1, "only the occurrence rung may be ESTABLISHED here"


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #


def test_every_source_states_its_capacity_and_its_limit():
    rows = source_catalog()
    assert len(rows) == len(DATA_SOURCES) >= 5
    for row in rows:
        assert row["url"].startswith("https://")
        assert row["cannot"].strip()
        assert row["supports"], f"{row['id']} supports no rung at all"
        assert row["probe_via"] in {"cbioportal", "manual"}


def test_only_curated_or_gated_cohorts_claim_a_tool_output_validation():
    """A mutation-only cBioPortal column cannot validate the tool's reading.

    The cohorts that can carry this are the curated or licence-gated ones, and
    each of them is marked ``manual`` precisely because the probe cannot check
    them; an open panel study must never quietly acquire the claim.
    """
    capable = [s for s in DATA_SOURCES if "tool_output_validation" in s.supports]
    assert [s.id for s in capable] == [
        "genie_bpc_nsclc_v2",
        "project_data_sphere",
        "flatiron_fmi_cgdb",
    ]
    for source in capable:
        assert source.probe_via == "manual", f"{source.id} claims validation but is machine-probed"


def test_a_gated_or_non_cbioportal_source_is_not_called_machine_verified():
    access_markers = ("licence", "license", "restricted", "synapse", "agreement", "registration")
    for source in DATA_SOURCES:
        if source.probe_via != "manual":
            continue
        lowered = source.access.lower()
        assert any(m in lowered for m in access_markers), (
            f"{source.id} is marked manual but its access line does not say why "
            f"it cannot be machine-checked: {source.access!r}"
        )


@requires_probe
def test_the_catalog_still_matches_the_live_release():
    from danon.regulatory_evidence import catalog_probe_disagreements

    assert catalog_probe_disagreements() == []


@requires_probe
def test_missing_record_is_reported_as_not_probed_not_as_empty(tmp_path):
    missing = outcome_field_availability(str(tmp_path / "absent.json"))
    assert missing["status"] == "not_probed"
    assert missing["studies"] == []
    assert "run" in missing["why"]


# --------------------------------------------------------------------------- #
# The gap between coverage and outcome
# --------------------------------------------------------------------------- #


@requires_probe
def test_the_trials_endpoint_is_absent_from_every_public_cohort():
    gaps = outcome_gap_analysis()
    decision = next(
        g for g in gaps["needs"] if "which tests the board ordered" in g["what_a_trial_needs"]
    )
    assert decision["in_public_data"] is False
    assert "prospectively" in decision["note"]

    randomisation = next(
        g for g in gaps["needs"] if "randomisation" in g["what_a_trial_needs"]
    )
    assert randomisation["in_public_data"] is False


@requires_probe
def test_public_data_does_carry_an_endpoint_so_rung_two_is_not_impossible():
    gaps = outcome_gap_analysis()
    outcome = next(g for g in gaps["needs"] if "patient-important outcome" in g["what_a_trial_needs"])
    assert outcome["in_public_data"] is True


def test_the_gap_verdict_refuses_the_substitution():
    if not os.path.exists(SOURCES_RECORD):
        pytest.skip("record absent")
    verdict = outcome_gap_analysis()["verdict"]
    assert "cannot be substituted for" in verdict


# --------------------------------------------------------------------------- #
# CDS classification
# --------------------------------------------------------------------------- #


def test_the_guidance_applied_is_cited_not_paraphrased():
    assert len(REGULATORY_REFERENCES) >= 6
    for title, url in REGULATORY_REFERENCES:
        assert title.startswith("FDA --"), title
        assert url.startswith("https://www.fda.gov/"), url


def test_cds_verdict_says_the_decision_is_not_the_repositorys():
    c = cds_classification()
    assert "not a determination this repository can make" in c["verdict"]


def test_cds_lists_the_functions_that_would_leave_the_exclusion():
    exits = " ".join(cds_classification()["what_would_make_it_a_device_function"]).lower()
    for token in ("treatment directive", "improves an outcome", "variant call"):
        assert token in exits


def test_every_criterion_says_where_it_would_fail():
    for row in cds_classification()["criteria"]:
        assert row["where_it_could_fail"].strip()


def test_independent_review_is_the_property_being_protected():
    rows = cds_classification()["criteria"]
    review = next(r for r in rows if "independently review" in r["criterion"])
    assert review["meets_today"] is True
    assert "evidence" in review["how_this_tool_meets_it"]


# --------------------------------------------------------------------------- #
# Audit ledger
# --------------------------------------------------------------------------- #


def test_every_ledger_row_can_be_walked_by_a_reviewer():
    rows = audit_ledger()
    assert len(rows) == len(AUDIT_LEDGER) >= 8
    for row in rows:
        assert row["quantity"].strip()
        assert row["value"].strip()
        assert row["record"].strip()
        assert row["field"].strip()
        assert row["read_by"].strip()
        assert row["rederive"].strip()


def test_the_coverage_numbers_point_at_the_triage_record():
    for row in audit_ledger():
        if row["quantity"] in {"samples examined", "map coverage fraction"}:
            assert row["record"] == "outputs_real/triage_cohort.json"


def test_the_parser_rule_is_in_the_ledger_with_its_audit_command():
    rows = [r for r in audit_ledger() if "parser rule audit" in r["quantity"]]
    assert len(rows) == 1
    assert "report_intake_audit" in rows[0]["rederive"]


# --------------------------------------------------------------------------- #
# Honesty envelope
# --------------------------------------------------------------------------- #


def test_provenance_marks_every_outcome_claim_unclaimed():
    prov = regulatory_evidence_provenance()
    for key in (
        "triage_output_agrees_with_a_curated_endpoint",
        "triage_changes_a_decision",
        "triage_improves_an_outcome",
    ):
        assert prov[key] == EvidenceStatus.UNKNOWN, f"{key} is not UNKNOWN"
    assert prov["public_cohorts_publish_decision_change"] == EvidenceStatus.PROVEN_FAILED


def test_the_module_states_what_it_cannot_support():
    joined = " ".join(what_this_cannot_support()).lower()
    for token in ("survival benefit", "prevalence", "companion-diagnostic", "cds exemption"):
        assert token in joined


def test_nothing_in_the_module_promises_a_cure():
    """The one sentence the whole repository exists to keep out."""
    from pathlib import Path

    text = Path(__file__).resolve().parents[1] / "danon" / "regulatory_evidence.py"
    body = text.read_text(encoding="utf-8").lower()
    for phrase in ("guaranteed cure", "will cure", "ensures cure", "guarantees a cure"):
        assert phrase not in body
