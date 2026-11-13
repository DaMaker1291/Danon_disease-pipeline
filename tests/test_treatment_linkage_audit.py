"""
The audit's contracts: a field that merely mentions treatment is not a treatment
line, an unmeasured requirement is not a satisfied one, and the recorded funnel
is re-derived from the recorded per-study rows rather than trusted.

No test here touches the network: the fixture studies are dicts, and the recorded
artifact is read from ``outputs_real`` and re-counted.
"""

from __future__ import annotations

import json
import os

import pytest

from danon.provenance import EvidenceStatus
from danon.treatment_linkage_audit import (
    LINKAGE_DEPENDENT,
    LINKAGE_REQUIREMENTS,
    MODULES,
    NO_COHORT,
    ModuleStatus,
    StudyVerdict,
    attribute_inventory,
    build_report,
    calibrated_response_report,
    classify,
    derive_status,
    funnel,
    gate,
    remission_guarantee,
    what_this_audit_cannot_establish,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = os.path.join(ROOT, "outputs_real", "treatment_linkage_audit.json")
REQUIREMENT_IDS = [r.id for r in LINKAGE_REQUIREMENTS]


def study_row(study_id="x", sequenced_samples=100, n_patients=100, n_multi=2):
    return {
        "study_id": study_id,
        "sequenced_samples": sequenced_samples,
        "n_patients": n_patients,
        "n_patients_with_multiple_samples": n_multi,
        "sample_collection_attributes": ["DAYS_TO_COLLECTION"],
    }


COMPLETE = {
    "AGE",
    "SEX",
    "DAYS_TO_COLLECTION",
    "SAMPLE_TREATMENT",
    "TREATMENT_START_DATE",
    "RECIST_RESPONSE",
}


# --------------------------------------------------------------------------- #
# A field that mentions treatment is not a treatment line
# --------------------------------------------------------------------------- #


def test_the_commonest_treatment_looking_fields_are_refused() -> None:
    """These are the top matches of a loose screen over the 551 cached studies."""
    borrowed = {
        "NEW_TUMOR_EVENT_AFTER_INITIAL_TREATMENT",
        "PRIOR_TREATMENT",
        "TREATMENT_OUTCOME_FIRST_COURSE",
        "RADIATION_TREATMENT_ADJUVANT",
        "TREATMENT_STATUS",
        "HISTORY_REFLUX_DISEASE_TREATMENT",
    }
    verdict = classify(study_row(), borrowed | {"AGE", "SEX", "RECIST_RESPONSE"})
    assert not verdict.satisfies("treatment_and_timing")
    assert set(verdict.refused["treatment_and_timing"]) == borrowed


def test_an_agent_without_a_start_anchor_is_not_a_linkage() -> None:
    verdict = classify(study_row(), {"AGE", "SEX", "SAMPLE_TREATMENT", "DAYS_TO_COLLECTION"})
    assert not verdict.satisfies("treatment_and_timing")
    assert any("no treatment-start anchor" in n for n in verdict.notes)


def test_a_specimen_date_is_not_a_treatment_start() -> None:
    """DAYS_TO_COLLECTION is present in COMPLETE's shape; on its own it must not count."""
    verdict = classify(study_row(), {"AGE", "SEX", "TREATMENT", "DAYS_TO_COLLECTION"})
    assert not verdict.satisfies("treatment_and_timing")
    assert verdict.satisfies("molecular_before_treatment")


def test_agent_plus_line_start_satisfies_the_exposure_requirement() -> None:
    verdict = classify(study_row(), COMPLETE)
    assert verdict.satisfies("treatment_and_timing")
    assert verdict.satisfies("response_endpoint")
    assert verdict.satisfies("baseline_characteristics")


# --------------------------------------------------------------------------- #
# Unmeasured is not satisfied
# --------------------------------------------------------------------------- #


def test_molecular_material_without_a_collection_anchor_is_unmeasured() -> None:
    """Presence is not ordering: an undated panel cannot be placed before a line."""
    verdict = classify(
        study_row(),
        {"AGE", "SEX", "RECIST_RESPONSE", "SAMPLE_TREATMENT", "TREATMENT_START_DATE"},
    )
    assert not verdict.satisfies("molecular_before_treatment")
    assert "molecular_before_treatment" in verdict.unmeasured
    assert not verdict.all_five


def test_an_unmeasured_multi_specimen_count_is_not_a_followup() -> None:
    row = study_row(n_multi=None)
    verdict = classify(row, {"AGE", "SEX", "DAYS_TO_COLLECTION"})
    assert not verdict.satisfies("followup_molecular")
    assert any("not measured" in n for n in verdict.notes)


def test_zero_patients_with_two_specimens_is_not_a_followup() -> None:
    verdict = classify(study_row(n_multi=0), {"AGE", "SEX", "DAYS_TO_COLLECTION"})
    assert not verdict.satisfies("followup_molecular")


def test_baseline_needs_both_age_and_sex() -> None:
    assert not classify(study_row(), {"AGE"}).satisfies("baseline_characteristics")
    assert classify(study_row(), {"AGE", "SEX"}).satisfies("baseline_characteristics")
    assert classify(study_row(), {"AGE", "GENDER"}).satisfies("baseline_characteristics")


# --------------------------------------------------------------------------- #
# The funnel
# --------------------------------------------------------------------------- #


def test_the_funnel_is_cumulative_and_never_grows() -> None:
    rows = [
        classify(study_row("full"), COMPLETE),
        classify(study_row("half"), {"AGE", "SEX", "DAYS_TO_COLLECTION"}),
        classify(study_row("none"), set()),
    ]
    body = funnel(rows, REQUIREMENT_IDS)
    counts = [s["n_studies_remaining"] for s in body["stages"]]
    assert counts == sorted(counts, reverse=True)
    assert body["n_studies"] == 3
    assert body["n_studies_all_five"] == 1
    assert body["study_ids_all_five"] == ["full"]
    assert body["patients_upper_bound"] == 100


def test_no_cohort_verdict_reports_zero_as_unobserved() -> None:
    census = {"all_studies": [study_row("a"), study_row("b")]}
    report = build_report(census, {"a": {"AGE"}, "b": {"AGE"}}, generated_utc="t")
    assert report["verdict"] == NO_COHORT
    assert report["funnel"]["n_studies_all_five"] == 0
    assert "unobserved" in report["verdict_sentence"]


def test_an_assessable_absence_and_an_unmeasured_field_are_counted_apart() -> None:
    row = {"study_id": "y", "all_samples": None, "sequenced_samples": None}
    verdicts = [
        classify(row, {"AGE", "SEX"}),
        classify(study_row("z"), {"AGE", "SEX", "DAYS_TO_COLLECTION"}),
    ]
    assert "molecular_before_treatment" in verdicts[0].unmeasured
    body = funnel(verdicts, REQUIREMENT_IDS)
    assert body["stages"][0]["n_dropped_as_unmeasured"] == 1
    assert body["main_effects"][0]["n_unmeasured"] == 1


def test_the_verdict_sentence_names_the_binding_constraint() -> None:
    """With nobody surviving all five, the sentence must name what blocks it."""
    census = {"all_studies": [study_row("b")]}
    report = build_report(
        census, {"b": {"AGE", "SEX", "DAYS_TO_COLLECTION"}}, generated_utc="t"
    )
    binding = report["binding_constraint"]
    assert binding["n_satisfied"] == 0
    assert binding["requirement"] == "treatment_and_timing"
    assert binding["requirement"] in report["verdict_sentence"]
    # The named constraint must be the weakest requirement, not a chosen one.
    assert binding == min(report["funnel"]["main_effects"], key=lambda r: r["n_satisfied"])


def test_a_recurrence_free_survival_field_is_a_progression_endpoint() -> None:
    """TRACERx records RFS_MONTHS/RFS_STATUS and no PFS field; both are endpoints."""
    verdict = classify(study_row(n_multi=100), {"AGE", "SEX", "DAYS_TO_COLLECTION", "RFS_MONTHS"})
    assert verdict.satisfies("response_endpoint")
    assert classify(
        study_row(), {"AGE", "SEX", "DAYS_TO_COLLECTION", "RFS_STATUS"}
    ).satisfies("response_endpoint")


def test_a_yes_no_adjuvant_flag_is_not_an_agent_with_a_start() -> None:
    """TRACERx's ADJUVANT_TX names no agent and carries no line start."""
    verdict = classify(
        study_row(n_multi=100),
        {"AGE", "SEX", "SAMPLE_COLLECTION_TIMEPOINT", "ADJUVANT_TX", "RFS_MONTHS"},
    )
    assert not verdict.satisfies("treatment_and_timing")
    assert verdict.satisfies("followup_molecular")
    assert verdict.satisfies("response_endpoint")


def test_the_longitudinal_intersection_is_counted_from_the_recorded_rows() -> None:
    census = {"all_studies": [study_row("serial", n_multi=5), study_row("single", n_multi=0)]}
    report = build_report(
        census, {"serial": COMPLETE, "single": COMPLETE}, generated_utc="t"
    )
    block = report["longitudinal_intersection"]
    assert block["n_with_collection_anchor_and_serial_sampling"] == 1
    assert block["with_treatment_start_too"] == 1
    assert block["study_ids_with_treatment_start_too"] == ["serial"]
    assert block["patients_in_those_cohorts"] == 100


def test_an_unprobed_serial_count_is_not_counted_as_absent() -> None:
    census = {"all_studies": [study_row("unprobed", n_multi=None)]}
    report = build_report(census, {"unprobed": COMPLETE}, generated_utc="t")
    block = report["longitudinal_intersection"]
    assert block["n_with_collection_anchor_and_serial_sampling"] == 0
    assert block["n_serial_sampling_never_measured"] == 1


def test_the_patient_count_is_labelled_an_upper_bound() -> None:
    census = {"all_studies": [study_row("a")]}
    report = build_report(census, {"a": COMPLETE}, generated_utc="t")
    assert report["funnel"]["patients_upper_bound_is_an_upper_bound"] is True


# --------------------------------------------------------------------------- #
# The recorded artifact, re-derived
# --------------------------------------------------------------------------- #


def test_the_recorded_funnel_is_re_derived_from_its_own_rows() -> None:
    with open(RECORD, encoding="utf-8") as fh:
        report = json.load(fh)
    verdicts = [
        StudyVerdict(
            study_id=row["study_id"],
            n_patients=row["n_patients"],
            satisfied=tuple(row["satisfied"]),
            matched={k: tuple(v) for k, v in row["matched"].items()},
            refused={k: tuple(v) for k, v in row["refused"].items()},
            unmeasured=tuple(row["unmeasured"]),
        )
        for row in report["studies"]
    ]
    recomputed = funnel(verdicts, [r["id"] for r in report["requirements"]])
    assert recomputed == report["funnel"]


def test_the_recorded_requirements_are_the_five_the_plan_names() -> None:
    with open(RECORD, encoding="utf-8") as fh:
        report = json.load(fh)
    assert [r["id"] for r in report["requirements"]] == REQUIREMENT_IDS
    assert len(report["requirements"]) == 5
    # Every requirement must refuse at least one tempting substitute.
    for requirement in report["requirements"]:
        assert requirement["refusals"], requirement["id"]


# --------------------------------------------------------------------------- #
# The gate: a working forecast does not unlock a treatment recommendation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("forecast_passed", [False, True])
def test_treatment_response_stays_locked_either_way(forecast_passed: bool) -> None:
    decision = gate("treatment_response", forecast_passed=forecast_passed)
    assert decision.allowed is False
    assert decision.blocked_by
    if forecast_passed:
        assert any("does not unlock" in b for b in decision.blocked_by)


def test_an_unknown_module_raises_rather_than_passing() -> None:
    with pytest.raises(KeyError):
        gate("treatment_optimiser")


def test_module_statuses_are_not_the_evidence_tier_vocabulary() -> None:
    tier_names = {m.name for m in EvidenceStatus}
    module_values = {m.status.name for m in MODULES}
    assert not (module_values & tier_names)


# ---- the status is a measurement over the funnel, not a constant ---------- #


def audit_with(n_all_five: int, n_studies: int = 10, requirement: str = "treatment_and_timing"):
    return {
        "funnel": {
            "n_studies": n_studies,
            "n_studies_all_five": n_all_five,
            "patients_upper_bound": 5 * n_all_five,
        },
        "binding_constraint": {"requirement": requirement, "n_satisfied": 2, "n_unmeasured": 0},
    }


def test_the_treatment_status_is_derived_from_the_measured_funnel() -> None:
    assert derive_status("treatment_response", audit_with(0)).status is (
        ModuleStatus.BLOCKED_NO_LINKED_DATA
    )
    assert "treatment_and_timing" in derive_status("treatment_response", audit_with(0)).basis
    assert derive_status("treatment_response", audit_with(2)).status is (
        ModuleStatus.AWAITING_VALUE_LEVEL_CONFIRMATION
    )


def test_a_declared_cohort_still_does_not_unlock_the_module() -> None:
    """Field availability is not a populated value, so 2 survivors do not license a fit."""
    decision = gate("treatment_response", forecast_passed=True, audit=audit_with(2))
    assert decision.allowed is False
    assert any("declared fields are not populated values" in b for b in decision.blocked_by)
    assert any("does not unlock" in b for b in decision.blocked_by)


def test_the_causal_module_is_not_unlocked_by_linked_data_alone() -> None:
    derived = derive_status("causal_treatment_effect", audit_with(9))
    assert derived.status is ModuleStatus.BLOCKED_NO_LINKED_DATA
    assert "randomisation" in derived.basis


def test_only_the_linkage_dependent_modules_derive_their_status() -> None:
    assert set(LINKAGE_DEPENDENT) == {"treatment_response", "causal_treatment_effect"}
    with pytest.raises(KeyError):
        derive_status("molecular_state", audit_with(0))


def test_the_recorded_artifact_carries_the_status_its_funnel_earns() -> None:
    with open(RECORD, encoding="utf-8") as fh:
        report = json.load(fh)
    rows = {m["id"]: m for m in report["modules"]}
    expected = (
        ModuleStatus.BLOCKED_NO_LINKED_DATA.value
        if report["funnel"]["n_studies_all_five"] == 0
        else ModuleStatus.AWAITING_VALUE_LEVEL_CONFIRMATION.value
    )
    assert rows["treatment_response"]["derived_status"] == expected
    assert rows["treatment_response"]["derived_basis"]
    assert rows["causal_treatment_effect"]["derived_status"] == (
        ModuleStatus.BLOCKED_NO_LINKED_DATA.value
    )
    assert report["treatment_unlock"]["allowed"] is False


# ---- a guaranteed cure is refused, not promised ---------------------------- #


def test_a_guaranteed_remission_is_refused_from_the_recorded_counts() -> None:
    report = build_report(
        {"all_studies": [study_row("b")]}, {"b": {"AGE"}}, generated_utc="t"
    )
    refusal = report["remission_guarantee"]
    assert refusal["allowed"] is False
    assert any("cannot be estimated where no patient carries all five" in r for r in refusal["reasons"])
    assert any("exactly 1" in r for r in refusal["reasons"])
    assert refusal["ceiling"]


def test_the_refusal_survives_a_cohort_that_links_all_five() -> None:
    """Even with linked data, P(response)=1 and an unassigned comparison stay refused."""
    refusal = remission_guarantee(audit_with(9))
    assert refusal.allowed is False
    assert any("exactly 1" in r for r in refusal.reasons)
    assert any("not identified" in r for r in refusal.reasons)
    assert any("unseen resistant population" in r for r in refusal.reasons)
    assert any("abstain" in w for w in refusal.what_mathematics_can_do)


def test_the_recorded_artifact_refuses_a_guarantee() -> None:
    with open(RECORD, encoding="utf-8") as fh:
        report = json.load(fh)
    assert report["remission_guarantee"]["allowed"] is False
    assert report["remission_guarantee"]["reasons"]


# ---- the reportable schema: a bounded estimate, or an abstention ----------- #


def test_an_unverified_linkage_emits_no_probability() -> None:
    report = build_report(
        {"all_studies": [study_row("a")]}, {"a": COMPLETE}, generated_utc="t"
    )
    out = report["response_probability_schema"]
    assert out["estimated_response_probability"] is None
    assert out["abstain_from_ranking"] is True
    assert out["data_linkage_verified"] is False
    assert "unverified" in out["reason"] or "no cohort" in out["reason"]


def test_declared_links_alone_never_verify_a_linkage() -> None:
    out = calibrated_response_report(audit_with(9), estimate=0.82, interval=(0.74, 0.88))
    assert out["data_linkage_verified"] is False
    assert out["estimated_response_probability"] is None


def test_a_boundary_probability_is_refused_as_a_guarantee() -> None:
    for bad in (1.0, 0.0):
        with pytest.raises(ValueError, match="boundary probability"):
            calibrated_response_report(
                audit_with(9),
                estimate=bad,
                interval=(0.0, 1.0) if bad == 1.0 else (0.0, 1.0),
                linkage_verified=True,
            )


def test_an_out_of_range_or_misplaced_interval_is_refused() -> None:
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        calibrated_response_report(
            audit_with(9), estimate=0.8, interval=(0.7, 1.4), linkage_verified=True
        )
    with pytest.raises(ValueError, match="outside its own interval"):
        calibrated_response_report(
            audit_with(9), estimate=0.8, interval=(0.1, 0.5), linkage_verified=True
        )
    with pytest.raises(ValueError, match="requires an interval"):
        calibrated_response_report(audit_with(9), estimate=0.8, linkage_verified=True)


def test_a_verified_bounded_estimate_ships_with_its_interval() -> None:
    out = calibrated_response_report(
        audit_with(9), estimate=0.82, interval=(0.74, 0.88), linkage_verified=True,
        horizon_days=180, treatment="platinum doublet",
    )
    assert out["estimated_response_probability"] == 0.82
    assert out["confidence_interval_95"] == [0.74, 0.88]
    assert out["abstain_from_ranking"] is False
    assert "not a guarantee" in out["reason"]


def test_the_audit_states_what_it_cannot_establish() -> None:
    text = what_this_audit_cannot_establish()
    assert "cannot establish" in text
    assert "recommend a drug" in text


def test_the_cache_reader_skips_payloads_that_are_not_attribute_lists(tmp_path) -> None:
    (tmp_path / "attrs.json").write_text(
        json.dumps({"payload": [{"studyId": "s1", "clinicalAttributeId": "AGE"}]}),
        encoding="utf-8",
    )
    (tmp_path / "samples.json").write_text(
        json.dumps({"payload": [{"studyId": "s1", "sampleId": "p1"}]}), encoding="utf-8"
    )
    inventory = attribute_inventory(str(tmp_path))
    assert inventory == {"s1": ("AGE",)}
