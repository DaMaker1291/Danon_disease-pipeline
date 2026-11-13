"""Contracts for the separate spatial S/R replication.

These tests pin the boundary the experiment must not cross: components are
spatial voxel clusters, not clones. The engine has no clone identity, parent
genotype or lineage event, so those fields must remain absent rather than being
invented.
"""

from __future__ import annotations

import json

import numpy as np

from danon.spatial_sr_replication import (
    ARTIFACT_STATUS,
    IDENTITY_STATUS,
    SpatialRecorder,
    _component_summary,
    render_report,
    run_spatial_replication,
    write_artifact,
)


def _field(size=5):
    return np.zeros((size, size, size), dtype=float)


class TestComponentTracking:
    def test_new_persist_split_extinct(self):
        rec = SpatialRecorder(
            run_index=0,
            scenario="synthetic",
            strategy="synthetic",
            seed=0,
            days=4,
            record_every=1,
            schedule=None,
            min_density=1e-9,
            min_component_burden=2.0,
            detection_floor=20.0,
        )
        n_s = _field()
        n_r = _field()
        n_r[1, 1, 1] = 3.0
        n_r[2, 1, 1] = 3.0
        n_r[3, 1, 1] = 3.0
        rec(0, n_s, n_r, n_s, n_s)
        assert rec.snapshots[-1]["components"][0]["lineage_event"] == "NEW"
        cid = rec.snapshots[-1]["components"][0]["component_id"]

        rec(1, n_s, n_r, n_s, n_s)
        assert rec.snapshots[-1]["components"][0]["lineage_event"] == "PERSIST"
        assert rec.snapshots[-1]["components"][0]["component_id"] == cid

        split = _field()
        split[1, 1, 1] = 3.0
        split[3, 1, 1] = 3.0
        rec(2, n_s, split, n_s, n_s)
        assert len(rec.snapshots[-1]["components"]) == 2
        assert {c["lineage_event"] for c in rec.snapshots[-1]["components"]} == {"SPLIT"}

        empty = _field()
        rec(3, n_s, empty, n_s, n_s)
        assert sum(e["event"] == "EXTINCT" for e in rec.events) == 2
        assert rec.final_fields is not None

    def test_resistant_absence_is_not_total_extinction(self):
        rec = SpatialRecorder(
            run_index=0,
            scenario="synthetic",
            strategy="synthetic",
            seed=0,
            days=1,
            record_every=1,
            schedule=None,
            min_density=1e-9,
            min_component_burden=2.0,
        )
        n_s = _field()
        n_s[2, 2, 2] = 100.0
        n_r = _field()
        rec(0, n_s, n_r, n_s, n_s)
        summary = _component_summary(rec)
        assert summary["final_resistant_status"] == "NO_RESISTANT_POPULATION"
        assert summary["final_total_status"] == "DETECTABLE_TOTAL_DISEASE"
        assert summary["final_resistant_component_status"] == "NO_RESISTANT_POPULATION"

        rec2 = SpatialRecorder(
            run_index=0,
            scenario="synthetic",
            strategy="synthetic",
            seed=0,
            days=1,
            record_every=1,
            schedule=None,
            min_density=1e-9,
            min_component_burden=2.0,
        )
        empty = _field()
        rec2(0, empty, empty, empty, empty)
        summary2 = _component_summary(rec2)
        assert summary2["final_total_status"] == "TRUE_TOTAL_EXTINCTION"
        assert summary2["final_resistant_status"] == "NO_RESISTANT_POPULATION"

    def test_every_component_is_explicitly_not_a_clone(self):
        rec = SpatialRecorder(
            run_index=0,
            scenario="synthetic",
            strategy="synthetic",
            seed=0,
            days=1,
            record_every=1,
            min_density=1e-9,
            min_component_burden=2.0,
        )
        n_s = _field()
        n_r = _field()
        n_r[2, 2, 2] = 3.0
        rec(0, n_s, n_r, n_s, n_s)
        component = rec.snapshots[-1]["components"][0]
        assert component["identity_status"] == IDENTITY_STATUS
        assert component["genetics_status"] == "NOT_RECORDED"
        assert component["resistance_mechanism"] == "S/R PHENOTYPE ONLY"
        assert "parent genotype" not in json.dumps(component)


class TestReplication:
    def test_small_run_is_separate_and_serializable(self, tmp_path):
        fields = tmp_path / "fields.npz"
        payload = run_spatial_replication(
            days=120,
            seeds=(0,),
            size=8,
            record_every=60,
            fields_path=str(fields),
        )
        assert payload["status"] == ARTIFACT_STATUS
        assert payload["is_clone_resolved"] is False
        assert payload["identity_status"] == IDENTITY_STATUS
        assert payload["findings"]["n_runs_with_clone_identity"] == 0
        assert payload["findings"]["clone_identity_status"].startswith("NOT_AVAILABLE")
        assert len(payload["runs"]) == 30
        assert payload["grid"]["n_runs"] == 30
        assert payload["grid"]["record_every_days"] == 60
        assert fields.exists()
        loaded = np.load(fields)
        assert loaded["initial_S"].shape == (30, 8, 8, 8)
        assert loaded["final_R"].shape == (30, 8, 8, 8)
        assert payload["fields_artifact"]["sha256"]
        assert json.dumps(payload)

    def test_final_status_counts_cover_all_runs(self, tmp_path):
        payload = run_spatial_replication(
            days=120,
            seeds=(0,),
            size=8,
            record_every=60,
            fields_path=str(tmp_path / "fields.npz"),
        )
        total_counts = payload["findings"]["final_total_status_counts"]
        resistant_counts = payload["findings"]["final_resistant_status_counts"]
        assert sum(total_counts.values()) == 30
        assert sum(resistant_counts.values()) == 30
        assert set(total_counts) <= {
            "TRUE_TOTAL_EXTINCTION",
            "UNDETECTABLE_TOTAL_DISEASE",
            "DETECTABLE_TOTAL_DISEASE",
        }
        assert set(resistant_counts) <= {
            "NO_RESISTANT_POPULATION",
            "SUBDETECTABLE_RESISTANT_POPULATION",
            "DETECTABLE_RESISTANT_POPULATION",
        }

    def test_report_states_the_non_claim(self, tmp_path):
        payload = run_spatial_replication(
            days=120,
            seeds=(0,),
            size=8,
            record_every=60,
            fields_path=str(tmp_path / "fields.npz"),
        )
        report = render_report(payload)
        assert "not a per-clone experiment" in report
        assert "SPATIAL_COMPONENT_NOT_CLONE" in report
        assert "DO NOT PROMOTE" in report
        assert "No clinical efficacy" in report

    def test_write_artifact_creates_separate_file(self, tmp_path):
        payload = run_spatial_replication(
            days=120,
            seeds=(0,),
            size=8,
            record_every=60,
            fields_path=str(tmp_path / "fields.npz"),
        )
        out = tmp_path / "spatial.json"
        write_artifact(payload, str(out))
        loaded = json.loads(out.read_text(encoding="utf-8"))
        assert loaded["status"] == ARTIFACT_STATUS
        assert loaded["is_clone_resolved"] is False
