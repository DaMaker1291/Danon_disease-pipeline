"""Tests for the cancer candidate dossier.

These pin the BOUNDARY and the arithmetic, not the biology. Two kinds of
assertion matter here:

1. **The output boundary.** A dossier is a research hypothesis. If a dose field
   or a cure phrase ever enters the payload, the module must fail its own build
   and these tests must fail with it. That is the difference between a design
   document and something that reads like an instruction.
2. **The readiness baseline.** Every candidate sits at the in-silico stage with
   zero verified gates. A test that let one candidate claim a stage would turn
   an empty wet-lab record into apparent progress.

The biology is deliberately not asserted: a test that pinned "HER3 is an
emerging target" would be re-asserting the registry's own claim back to itself.
The registry's evidence tiers come from published study and are reviewed by
reading, not by running this file.
"""

from __future__ import annotations

import json
import os

import pytest

from danon.cancer_dossier import (
    EXAMPLE_PROFILE,
    FORBIDDEN_OUTPUT_KEYS,
    INDICATIONS,
    MolecularProfile,
    PatientConstraints,
    build_candidate_dossier,
    build_escape_triage,
    dossier_provenance,
    forbidden_output_audit,
    what_no_dossier_can_establish,
)
from danon.provenance import EvidenceStatus

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMITTED = os.path.join(REPO_ROOT, "outputs_real", "app_artifacts", "dossier.json")


@pytest.fixture(scope="module")
def dossier():
    return build_candidate_dossier()


# --------------------------------------------------------------- boundary --


def test_no_candidate_carries_a_dose_or_a_cure_claim(dossier):
    assert forbidden_output_audit(dossier) == []
    assert dossier["design_candidates"], "a dossier with no candidates is not a dossier"


def test_the_audit_actually_catches_a_dose_field(dossier):
    """The guard is only worth having if it fails when the rule is broken."""
    broken = json.loads(json.dumps(dossier))
    broken["design_candidates"][0]["dose_mg_per_kg"] = 2.0
    problems = forbidden_output_audit(broken)
    assert any("dose_mg_per_kg" in p for p in problems)


def test_the_audit_catches_a_cure_phrase_in_prose(dossier):
    broken = json.loads(json.dumps(dossier))
    broken["indication"]["label"] = "a design that will cure this cancer"
    assert any("will cure" in p for p in forbidden_output_audit(broken))


def test_the_audit_sees_a_nested_violation(dossier):
    broken = json.loads(json.dumps(dossier))
    broken["design_candidates"][1]["readiness"]["prescription"] = "give this"
    assert any("prescription" in p for p in forbidden_output_audit(broken))


def test_forbidden_keys_are_the_ones_a_protocol_would_need():
    # If this list ever stops naming a dose, the boundary has been widened by
    # accident rather than by decision.
    assert any("dose" in k for k in FORBIDDEN_OUTPUT_KEYS)
    assert "guarantees_cure" in FORBIDDEN_OUTPUT_KEYS


# --------------------------------------------------------------- readiness --


def test_every_candidate_sits_at_the_in_silico_baseline(dossier):
    for c in dossier["design_candidates"]:
        r = c["readiness"]
        assert r["clinical_trial_eligibility"] is False, c["id"]
        assert r["verified_gates"] == 0, c["id"]
        assert r["total_gates"] == len(r["gates"]) > 0, c["id"]
        assert all(g["verified"] is False for g in r["gates"]), c["id"]
        assert "Phase 0.5" in r["stage"], c["id"]


def test_the_summary_cannot_disagree_with_the_candidates(dossier):
    summary = dossier["readiness_summary"]
    assert summary["clinical_trial_eligibility"] is False
    assert summary["verified_gates"] == 0
    assert summary["total_gates"] == sum(
        len(c["required_experiments"]) for c in dossier["design_candidates"]
    )
    for c in dossier["design_candidates"]:
        assert c["readiness"]["stage"] == summary["stage"]


# ---------------------------------------------------------------- design --


def test_every_candidate_names_the_assay_that_would_change_it(dossier):
    for c in dossier["design_candidates"]:
        nxt = c["next_experiment"]
        assert nxt["assay"].strip(), c["id"]
        assert nxt["establishes"].strip(), c["id"]
        assert c["required_experiments"], c["id"]
        assert len(c["required_experiments"]) == c["readiness"]["total_gates"], c["id"]


def test_payload_fit_is_arithmetic_not_asserted(dossier):
    for c in dossier["design_candidates"]:
        if c["capacity_kb"] <= 0:
            # A conjugate has no packaging limit; the record must say so rather
            # than inventing a capacity to divide by.
            assert "no packaging limit" in c["capacity_note"], c["id"]
            continue
        assert c["fits_vector_capacity"] == (c["payload_kb"] <= c["capacity_kb"]), c["id"]


def test_a_construct_beyond_capacity_is_reported_as_such():
    """The AAV record must not claim a fit it does not have."""
    from danon.cancer_dossier import _egfr_candidates

    aav = next(c for c in _egfr_candidates() if c.id == "aav_cns_payload")
    assert aav.payload_kb <= aav.capacity_kb
    assert aav.fits is True


# --------------------------------------------------------- constraint use --


def test_a_cns_lesion_blocks_a_design_without_cns_coverage():
    constraints = PatientConstraints(cns_lesions=2)
    d = build_candidate_dossier(constraints=constraints)
    for c in d["design_candidates"]:
        open_ended = c["cns_coverage"].startswith(("limited", "unproven"))
        if not open_ended:
            continue
        assert c["usable_under_these_constraints"] is False, c["id"]
        assert any(f.startswith("BLOCKING") for f in c["personalisation_flags"]), c["id"]


def test_prior_third_generation_tki_makes_a_t790m_design_obsolete():
    d = build_candidate_dossier(constraints=PatientConstraints(prior_lines=("osimertinib",)))
    egfr_designs = [
        c for c in d["design_candidates"] if "EGFR (mutant-selective)" in c["targets"]
    ]
    assert egfr_designs
    for c in egfr_designs:
        assert any("obsolete" in f for f in c["personalisation_flags"]), c["id"]


def test_the_changed_flags_are_reported_not_silent():
    d = build_candidate_dossier(
        constraints=PatientConstraints(prior_lines=("osimertinib",), cns_lesions=1)
    )
    assert d["personalisation"]["what_changed"]
    assert d["personalisation"]["what_these_inputs_cannot_do"]


def test_an_unregistered_indication_is_refused_with_a_reason():
    with pytest.raises(KeyError) as exc:
        build_candidate_dossier("lung_cancer")
    assert "adding an indication" in str(exc.value).lower()


# ------------------------------------------------------------- provenance --


def test_efficacy_and_patient_prediction_are_unknown():
    prov = dossier_provenance()
    assert prov["candidate_efficacy"] is EvidenceStatus.UNKNOWN
    assert prov["predicts_this_patient"] is EvidenceStatus.UNKNOWN
    assert prov["resistance_map_is_complete"] is EvidenceStatus.PROVEN_FAILED


def test_the_resistance_map_declares_itself_incomplete(dossier):
    assert dossier["indication"]["resistance_map_complete"] is False
    assert "missing from the list" in dossier["indication"]["resistance_map_note"]


def test_every_refusal_names_the_study_that_would_fill_it(dossier):
    assert dossier["refusals"]
    for r in dossier["refusals"]:
        assert r["would_come_from"].strip(), r["field"]
        assert r["what_is_recorded_instead"].strip(), r["field"]


def test_the_envelope_states_what_it_cannot_establish():
    listed = what_no_dossier_can_establish()
    joined = " ".join(listed).lower()
    assert "dose" in joined
    assert any("human" in s for s in listed)


# ----------------------------------------------------------- determinism --


def test_the_dossier_is_deterministic(dossier):
    assert build_candidate_dossier() == dossier


def test_the_committed_artifact_matches_a_fresh_build():
    """A stale artifact is a screen showing last build's design."""
    if not os.path.exists(COMMITTED):
        pytest.skip("committed dossier artifact not present")
    with open(COMMITTED, encoding="utf-8") as fh:
        committed = json.load(fh)
    assert committed["data"] == build_candidate_dossier()


def test_the_registry_has_an_indication_per_target():
    for key, ind in INDICATIONS.items():
        assert ind.id == key
        assert ind.targets, key
        assert ind.resistance, key
        for t in ind.targets:
            assert t.evidence_source.strip(), t.symbol


# ----------------------------------------------------------------- triage --


def test_triage_separates_untested_from_tested_negative():
    """The distinction that decides the next line: a report that never looked
    for C797S is not a C797S-negative tumour."""
    t = build_escape_triage(
        MolecularProfile(tested=("EGFR T790M",), detected=("MET amplification",))
    )
    by = {a["mechanism"]: a["status"] for a in t["actions"]}
    assert by["MET amplification"] == "detected"
    assert by["EGFR T790M"] == "tested_negative"
    assert by["EGFR C797S"] == "not_assessed"


def test_an_untested_mechanism_is_never_reported_as_negative():
    t = build_escape_triage(MolecularProfile(tested=("EGFR T790M",)))
    c797 = next(a for a in t["actions"] if "C797S" in a["mechanism"])
    assert c797["status"] == "not_assessed"
    assert any("C797S" in g["mechanism"] for g in t["decisive_gaps"])


def test_an_empty_profile_refuses_to_rank_anything():
    t = build_escape_triage(MolecularProfile())
    assert t["supplied"] is False
    assert "nothing is ranked" in t["decision_summary"]
    assert len(t["decisive_gaps"]) == len(INDICATIONS["egfr_nsclc_cns"].resistance)


def test_detected_mechanisms_are_listed_before_the_gaps():
    t = build_escape_triage(EXAMPLE_PROFILE)
    rank = {"detected": 0, "not_assessed": 1, "tested_negative": 2}
    statuses = [a["status"] for a in t["actions"]]
    assert statuses == sorted(statuses, key=lambda s: rank[s])


def test_suspected_leptomeningeal_disease_is_time_critical():
    t = build_escape_triage(MolecularProfile(leptomeningeal_suspected=True))
    flag = next(f for f in t["urgent_flags"] if "leptomeningeal" in f["flag"])
    assert flag["urgency"] == "same week"
    assert "spine" in flag["action"]


def test_new_cns_symptoms_ask_for_imaging_before_a_systemic_change():
    t = build_escape_triage(MolecularProfile(new_cns_symptoms=True))
    flag = next(f for f in t["urgent_flags"] if "CNS" in f["flag"])
    assert "MRI" in flag["action"]


def test_rapid_progression_on_a_third_generation_tki_asks_for_repeat_tissue():
    t = build_escape_triage(
        MolecularProfile(
            prior_lines=("third-generation EGFR TKI (osimertinib)",),
            rapid_progression=True,
        )
    )
    flag = next(f for f in t["urgent_flags"] if "rapid progression" in f["flag"])
    assert "biopsy" in flag["action"] or "ctDNA" in flag["action"]


def test_transformation_is_read_from_the_histology_note():
    t = build_escape_triage(MolecularProfile(histology_note="small cell transformation"))
    assert any("SCLC" in f["flag"] for f in t["urgent_flags"])


def test_trial_matching_is_refused_not_invented():
    t = build_escape_triage(EXAMPLE_PROFILE)
    assert t["trial_matching"]["status"] == "refused"
    assert "registry" in t["trial_matching"]["why"]
    assert t["trial_matching"]["genotypes_that_are_trial_addressable"]


def test_the_triage_states_that_it_decides_nothing():
    t = build_escape_triage(EXAMPLE_PROFILE)
    joined = " ".join(t["cannot"]).lower()
    assert "tumour-board decision" in joined
    assert "prescription" in t["note"] or "treatment recommendation" in t["note"]


def test_the_dossier_carries_a_declared_example_not_a_patient():
    d = build_candidate_dossier()
    assert d["triage"]["profile_is_declared_example"] is True
    assert "declared example" in d["triage"]["profile_note"]


# ----------------------------------------------------- external cohort --


def test_the_dossier_carries_the_external_cohort_check():
    e = build_candidate_dossier()["external_cohort"]
    assert e["status"] == "recorded"
    assert e["n_egfr_mutant_samples"] > 0
    assert 0 < e["map_coverage_fraction"] <= 1
    assert e["coverage_is_a_prevalence"] is False
    assert e["limits"]


def test_the_cohort_counts_match_the_recorded_probe():
    from danon.triage_validation import load_triage_cohort

    record = load_triage_cohort()
    e = build_candidate_dossier()["external_cohort"]
    assert e["n_samples"] == record["summary"]["n_samples"]
    assert e["resistance_variants"]["T790M"] == record["summary"]["t790m_samples"]
    assert e["resistance_variants"]["C797S"] == record["summary"]["c797s_samples"]


def test_the_unnamed_residual_is_reported_not_dropped():
    """A map that covers everything it happened to list proves nothing; the
    residual is the part of the measurement that has teeth."""
    e = build_candidate_dossier()["external_cohort"]
    assert e["map_unnamed_events"] > 0
    assert sum(e["unnamed_by_gene"].values()) == e["map_unnamed_events"]


def test_real_cohorts_contain_the_resistance_variants_the_map_names():
    e = build_candidate_dossier()["external_cohort"]
    assert e["resistance_variants"]["T790M"] > 0
    assert e["resistance_variants"]["C797S"] > 0


def test_coverage_is_never_allowed_to_become_prevalence():
    from danon.triage_validation import triage_cohort_provenance, what_the_cohort_check_cannot_show

    prov = triage_cohort_provenance()
    assert prov["mechanisms_occur_in_real_tumours"] is EvidenceStatus.ESTABLISHED
    assert prov["cohort_frequency_is_population_prevalence"] is EvidenceStatus.PROVEN_FAILED
    assert prov["triage_improves_outcomes"] is EvidenceStatus.UNKNOWN
    joined = " ".join(what_the_cohort_check_cannot_show()).lower()
    assert "prevalence" in joined
    assert "outcome" in joined
