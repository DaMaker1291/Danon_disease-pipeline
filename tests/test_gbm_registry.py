"""The GBM hypothesis registry must not promote a hypothesis into a treatment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from danon.gbm.registry import (
    DEFAULT_REGISTRY_PATH,
    EvidenceTier,
    RegistryError,
    load_registry,
    registry_summary,
    render_registry_table,
)


def raw_registry() -> dict:
    return json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))


def write_variant(tmp_path: Path, mutate) -> Path:
    data = raw_registry()
    mutate(data)
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def entry_by_id(data: dict, entry_id: str) -> dict:
    return next(entry for entry in data["entries"] if entry["id"] == entry_id)


def test_default_registry_loads_and_covers_every_tier():
    registry = load_registry()
    assert len(registry.entries) >= 18
    assert {entry.tier for entry in registry.entries} == set(EvidenceTier)
    assert all(entry.clinical_actionability is False for entry in registry.entries)
    assert all(entry.not_a_recommendation is True for entry in registry.entries)


def test_every_entry_has_a_falsifier_and_a_required_experiment():
    for entry in load_registry().entries:
        assert entry.falsifier
        assert entry.required_experiment
        assert entry.prediction
        assert entry.delivery_limit


def test_early_phase_entries_are_reported_or_cited_not_verified_in_tree():
    early = [entry for entry in load_registry().entries if entry.tier is EvidenceTier.EARLY_PHASE_CLINICAL]
    assert {entry.id for entry in early} == {"survaxm_survive", "b7h3_cart_tx103"}
    for entry in early:
        assert entry.verification_status.value in {
            "reported_not_verified_in_tree",
            "cited_not_verified_in_tree",
        }


def test_synthetic_entry_is_pinned_to_an_artifact_that_exists():
    synthetic = [
        entry for entry in load_registry().entries if entry.tier is EvidenceTier.SYNTHETIC_MECHANISM
    ]
    assert len(synthetic) == 1
    artifact = synthetic[0].source_artifact
    assert artifact is not None
    assert (DEFAULT_REGISTRY_PATH.parent / artifact).is_file()


def test_evidence_notes_are_kept_not_dropped():
    noted = [entry for entry in load_registry().entries if entry.note]
    assert noted
    for entry in noted:
        assert entry.to_record()["evidence"]["note"] == entry.note


def test_a_non_string_note_is_refused(tmp_path):
    def mutate(data):
        data["entries"][0]["evidence"]["note"] = 42

    with pytest.raises(RegistryError, match="note must be a string"):
        load_registry(write_variant(tmp_path, mutate))


def test_summary_counts_are_derived_from_entries():
    summary = registry_summary()
    assert summary["entries"] == len(load_registry().entries)
    assert summary["actionable_entries"] == 0
    assert sum(summary["by_tier"].values()) == summary["entries"]


def test_render_table_names_every_entry():
    table = render_registry_table()
    for entry in load_registry().entries:
        assert entry.id in table


def test_a_clinically_actionable_entry_is_refused(tmp_path):
    def mutate(data):
        data["entries"][0]["clinical_actionability"] = True

    with pytest.raises(RegistryError, match="clinical_actionability must be false"):
        load_registry(write_variant(tmp_path, mutate))


def test_a_regimen_key_is_refused(tmp_path):
    def mutate(data):
        data["entries"][0]["dose"] = "150 mg/m2"

    with pytest.raises(RegistryError, match="regimen content"):
        load_registry(write_variant(tmp_path, mutate))


def test_a_missing_falsifier_is_refused(tmp_path):
    def mutate(data):
        del data["entries"][0]["falsifier"]

    with pytest.raises(RegistryError, match="falsifier"):
        load_registry(write_variant(tmp_path, mutate))


def test_a_missing_prediction_is_refused(tmp_path):
    def mutate(data):
        data["entries"][0]["prediction"] = ""

    with pytest.raises(RegistryError, match="prediction"):
        load_registry(write_variant(tmp_path, mutate))


def test_duplicate_ids_are_refused(tmp_path):
    def mutate(data):
        data["entries"].append(json.loads(json.dumps(data["entries"][0])))

    with pytest.raises(RegistryError, match="duplicate id"):
        load_registry(write_variant(tmp_path, mutate))


def test_a_synthetic_entry_with_a_missing_artifact_is_refused(tmp_path):
    def mutate(data):
        entry_by_id(data, "synthetic_r0_floor_artifact")["evidence"]["source_artifact"] = (
            "outputs_real/does_not_exist.json"
        )

    with pytest.raises(RegistryError, match="does not exist"):
        load_registry(write_variant(tmp_path, mutate))


def test_a_non_synthetic_entry_cannot_claim_in_tree_measurement(tmp_path):
    def mutate(data):
        data["entries"][0]["evidence"]["verification_status"] = "in_tree_measured"

    with pytest.raises(RegistryError, match="only a synthetic-mechanism entry"):
        load_registry(write_variant(tmp_path, mutate))


def test_an_early_phase_entry_cannot_claim_in_tree_measurement(tmp_path):
    def mutate(data):
        entry_by_id(data, "survaxm_survive")["evidence"]["verification_status"] = "in_tree_measured"

    with pytest.raises(RegistryError, match="early-phase"):
        load_registry(write_variant(tmp_path, mutate))


def test_wrong_schema_version_is_refused(tmp_path):
    def mutate(data):
        data["schema_version"] = "2.0.0"

    with pytest.raises(RegistryError, match="schema_version"):
        load_registry(write_variant(tmp_path, mutate))


def test_a_registry_for_another_disease_is_refused(tmp_path):
    def mutate(data):
        data["indication"] = "pancreatic adenocarcinoma"

    with pytest.raises(RegistryError, match="adult-type glioblastoma"):
        load_registry(write_variant(tmp_path, mutate))
