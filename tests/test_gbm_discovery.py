"""The six-gate engine must hold or reject, never authorise clinical use."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from danon.gbm.discovery import (
    DEFAULT_SCHEMA_PATH,
    DEFAULT_TARGET_REGISTRY_PATH,
    GATE_EVIDENCE_REQUIREMENTS,
    Decision,
    DeliveryProfile,
    DiscoveryError,
    EvidenceKind,
    EvidenceRef,
    ExperimentalValidationStatus,
    Gate,
    GateAssessment,
    GateStatus,
    TargetCandidate,
    evaluate_candidate,
    load_target_registry,
    load_targetability_schema,
    target_registry_summary,
)
from danon.gbm.registry import EvidenceTier


def raw_registry() -> dict:
    return json.loads(DEFAULT_TARGET_REGISTRY_PATH.read_text(encoding="utf-8"))


def write_variant(tmp_path: Path, mutate) -> Path:
    data = raw_registry()
    mutate(data)
    path = tmp_path / "targets.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def entry_by_id(data: dict, entry_id: str) -> dict:
    return next(entry for entry in data["entries"] if entry["id"] == entry_id)


PASSING_EVIDENCE = {
    Gate.BIOLOGICAL_DEPENDENCY: EvidenceKind.FUNCTIONAL_EXPERIMENT,
    Gate.CLONAL_COVERAGE: EvidenceKind.EXPRESSION_PROFILE,
    Gate.SPATIAL_COVERAGE: EvidenceKind.DELIVERY_MEASUREMENT,
    Gate.TARGET_ENGAGEMENT: EvidenceKind.DELIVERY_MEASUREMENT,
    Gate.RESISTANCE_ESCAPE: EvidenceKind.CLINICAL_TRIAL,
    Gate.SAFETY: EvidenceKind.CLINICAL_TRIAL,
}


def passing_gates(**overrides) -> tuple[GateAssessment, ...]:
    statuses = {gate: GateStatus.PASSED for gate in Gate}
    statuses.update(overrides)
    return tuple(
        GateAssessment(
            gate=gate,
            status=statuses[gate],
            rationale="Pre-specified assessment with a named rationale.",
            evidence=(
                EvidenceRef(
                    kind=PASSING_EVIDENCE[gate],
                    reference="doi:10.0000/example-reference",
                ),
            ),
            falsifier="A pre-specified experiment would show the opposite result.",
        )
        for gate in Gate
    )


def make_candidate(**overrides) -> TargetCandidate:
    fields = dict(
        id="test_candidate",
        target="test target",
        modality="test modality",
        delivery=DeliveryProfile(
            route="systemic intravenous infusion",
            payload_or_mechanism="test payload",
            expected_tissue_exposure="Not measured in this tree.",
            measured_target_engagement="Not measured in this tree.",
            normal_tissue_exposure="Not measured in this tree.",
        ),
        normal_brain_expression="Normal brain expression is not quantified in this tree.",
        tier=EvidenceTier.PRECLINICAL_HYPOTHESIS,
        malignant_populations=("tumour cells",),
        anatomical_regions=("tumour core",),
        longitudinal_persistence="Persistence is not measured in this tree.",
        escape_mechanisms=("antigen loss",),
        gates=passing_gates(),
    )
    fields.update(overrides)
    return TargetCandidate(**fields)


def test_default_registry_loads_with_ten_candidates():
    registry = load_target_registry()
    assert len(registry.candidates) == 10
    assert all(candidate.clinical_actionability is False for candidate in registry.candidates)
    assert all(candidate.not_a_recommendation is True for candidate in registry.candidates)


def test_every_candidate_records_delivery_and_normal_brain_expression():
    for candidate in load_target_registry().candidates:
        assert candidate.delivery.route
        assert candidate.delivery.payload_or_mechanism
        assert candidate.delivery.expected_tissue_exposure
        assert candidate.delivery.measured_target_engagement
        assert candidate.delivery.normal_tissue_exposure
        assert candidate.normal_brain_expression
        assert candidate.experimental_validation_status is ExperimentalValidationStatus.NONE


def test_every_candidate_has_at_least_one_cited_source():
    for candidate in load_target_registry().candidates:
        assert any(assessment.evidence for assessment in candidate.gates), candidate.id


def test_every_candidate_has_six_gates_with_a_falsifier():
    for candidate in load_target_registry().candidates:
        assert len(candidate.gates) == 6
        assert {assessment.gate for assessment in candidate.gates} == set(Gate)
        for assessment in candidate.gates:
            assert len(assessment.falsifier) >= 20
            assert len(assessment.rationale) >= 20


def test_no_default_candidate_advances():
    decisions = load_target_registry().decisions()
    assert all(decision.decision is not Decision.ADVANCE_TO_EXPERIMENTAL_VALIDATION for decision in decisions)
    assert all(decision.clinical_use_authorised is False for decision in decisions)


def test_egfr_adc_is_rejected_by_a_failed_delivery_gate():
    registry = load_target_registry()
    candidate = next(item for item in registry.candidates if item.id == "egfr_adc")
    assert candidate.gate(Gate.SPATIAL_COVERAGE).status is GateStatus.FAILED
    decision = evaluate_candidate(candidate)
    assert decision.decision is Decision.REJECTED
    assert any("spatial_coverage" in reason for reason in decision.reasons)


def test_summary_counts_match_the_registry():
    summary = target_registry_summary()
    registry = load_target_registry()
    assert summary["candidates"] == len(registry.candidates)
    assert summary["actionable_entries"] == 0
    assert summary["clinical_use_authorised"] == 0
    assert sum(summary["by_decision"].values()) == summary["candidates"]


def test_a_fully_supported_candidate_advances_only_to_experimental_validation():
    decision = evaluate_candidate(make_candidate())
    assert decision.decision is Decision.ADVANCE_TO_EXPERIMENTAL_VALIDATION
    assert decision.clinical_use_authorised is False


def test_one_failed_gate_rejects():
    decision = evaluate_candidate(
        make_candidate(gates=passing_gates(**{Gate.SAFETY: GateStatus.FAILED}))
    )
    assert decision.decision is Decision.REJECTED


def test_one_unassessed_gate_holds():
    decision = evaluate_candidate(
        make_candidate(gates=passing_gates(**{Gate.CLONAL_COVERAGE: GateStatus.NOT_ASSESSED}))
    )
    assert decision.decision is Decision.HOLD_INSUFFICIENT_EVIDENCE


def test_an_escape_pass_without_a_named_mechanism_holds():
    decision = evaluate_candidate(make_candidate(escape_mechanisms=()))
    assert decision.decision is Decision.HOLD_INSUFFICIENT_EVIDENCE


def test_decision_enum_has_no_clinical_member():
    assert {decision.value for decision in Decision} == {
        "hold_insufficient_evidence",
        "rejected",
        "advance_to_experimental_validation",
    }


def test_schema_declares_the_same_gates_and_constants():
    schema = load_targetability_schema()
    assert schema["$schema"].endswith("2020-12/schema")
    candidate = schema["$defs"]["candidate"]
    assert set(candidate["properties"]["gates"]["required"]) == {gate.value for gate in Gate}
    assert candidate["properties"]["clinical_actionability"]["const"] is False
    assert candidate["properties"]["not_a_recommendation"]["const"] is True
    assert {"delivery", "normal_brain_expression", "experimental_validation_status"} <= set(
        candidate["required"]
    )
    gate = schema["$defs"]["gateBase"]
    assert gate["properties"]["status"]["enum"] == ["passed", "failed", "not_assessed"]


SCHEMA_GATE_DEFS = {
    Gate.BIOLOGICAL_DEPENDENCY: "dependencyGate",
    Gate.CLONAL_COVERAGE: "clonalGate",
    Gate.SPATIAL_COVERAGE: "spatialGate",
    Gate.TARGET_ENGAGEMENT: "engagementGate",
    Gate.RESISTANCE_ESCAPE: "escapeGate",
    Gate.SAFETY: "safetyGate",
}


def test_schema_encodes_the_same_evidence_rule_per_gate_as_the_loader():
    schema = load_targetability_schema()
    for gate, def_name in SCHEMA_GATE_DEFS.items():
        rule = schema["$defs"][def_name]["allOf"][1]["then"]["properties"]["evidence"]
        value = rule["contains"]["properties"]["kind"]
        declared = {value["const"]} if "const" in value else set(value["enum"])
        expected = {kind.value for kind in GATE_EVIDENCE_REQUIREMENTS[gate]}
        assert declared == expected, gate.value
        assert rule["minItems"] == 1


def test_schema_has_no_dose_or_regimen_field():
    def keys(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from keys(item)
        elif isinstance(value, list):
            for item in value:
                yield from keys(item)

    forbidden = {"dose", "dosing", "regimen", "schedule", "prescription"}
    schema = load_targetability_schema()
    assert not (set(keys(schema)) & forbidden)


def test_schema_file_exists_where_the_module_expects_it():
    assert DEFAULT_SCHEMA_PATH.is_file()


def test_a_passed_dependency_gate_on_expression_alone_is_refused(tmp_path):
    def mutate(data):
        gate = entry_by_id(data, "cdk4_6_cdkna2_loss")["gates"]["biological_dependency"]
        gate["status"] = "passed"
        gate["evidence"] = [
            {"kind": "expression_profile", "reference": "doi:10.0000/expression-only"}
        ]

    with pytest.raises(DiscoveryError, match="association is not dependency"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_a_clinically_actionable_entry_is_refused(tmp_path):
    def mutate(data):
        data["entries"][0]["clinical_actionability"] = True

    with pytest.raises(DiscoveryError, match="clinical_actionability must be false"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_a_regimen_key_is_refused(tmp_path):
    def mutate(data):
        data["entries"][0]["dose"] = "1 mg"

    with pytest.raises(DiscoveryError, match="regimen content"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_a_missing_gate_is_refused(tmp_path):
    def mutate(data):
        del data["entries"][0]["gates"]["safety"]

    with pytest.raises(DiscoveryError, match="missing gates"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_a_missing_falsifier_is_refused(tmp_path):
    def mutate(data):
        data["entries"][0]["gates"]["safety"]["falsifier"] = ""

    with pytest.raises(DiscoveryError, match="falsifier"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_duplicate_ids_are_refused(tmp_path):
    def mutate(data):
        data["entries"].append(json.loads(json.dumps(data["entries"][0])))

    with pytest.raises(DiscoveryError, match="duplicate id"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_a_registry_for_another_disease_is_refused(tmp_path):
    def mutate(data):
        data["indication"] = "pancreatic adenocarcinoma"

    with pytest.raises(DiscoveryError, match="adult-type glioblastoma"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_a_missing_in_tree_reference_is_refused(tmp_path):
    def mutate(data):
        gate = entry_by_id(data, "cdk4_6_cdkna2_loss")["gates"]["safety"]
        gate["status"] = "passed"
        gate["evidence"] = [
            {"kind": "in_tree_measured", "reference": "outputs_real/does_not_exist.json"}
        ]

    with pytest.raises(DiscoveryError, match="does not exist"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_an_unknown_evidence_kind_is_refused(tmp_path):
    def mutate(data):
        data["entries"][0]["gates"]["safety"]["evidence"] = [
            {"kind": "expert_opinion", "reference": "doi:10.0000/example"}
        ]

    with pytest.raises(DiscoveryError, match="unknown evidence kind"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_a_synthetic_mechanism_tier_is_refused(tmp_path):
    def mutate(data):
        data["entries"][0]["tier"] = "synthetic_mechanism"

    with pytest.raises(DiscoveryError, match="synthetic mechanism"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_a_missing_delivery_profile_is_refused(tmp_path):
    def mutate(data):
        del data["entries"][0]["delivery"]

    with pytest.raises(DiscoveryError, match="delivery must be an object"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_a_missing_normal_brain_expression_is_refused(tmp_path):
    def mutate(data):
        data["entries"][0]["normal_brain_expression"] = ""

    with pytest.raises(DiscoveryError, match="normal_brain_expression"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_a_candidate_without_any_cited_source_is_refused(tmp_path):
    def mutate(data):
        for gate in data["entries"][0]["gates"].values():
            gate["evidence"] = []

    with pytest.raises(DiscoveryError, match="at least one cited source"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_a_missing_escape_mechanism_list_is_refused(tmp_path):
    def mutate(data):
        data["entries"][0]["escape_mechanisms"] = []

    with pytest.raises(DiscoveryError, match="escape_mechanisms"):
        load_target_registry(write_variant(tmp_path, mutate))


def test_an_unknown_top_level_key_is_refused(tmp_path):
    def mutate(data):
        data["candidates"] = []

    with pytest.raises(DiscoveryError, match="unknown keys"):
        load_target_registry(write_variant(tmp_path, mutate))
