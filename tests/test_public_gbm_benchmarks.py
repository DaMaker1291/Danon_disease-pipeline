"""Smoke tests for the bounded public GBM multi-modal suite.

Every test runs offline against the committed synthetic fixtures. Each one
asserts either that a contract holds or that a wall is refused, so the suite
cannot drift into a claim by prose: a ranking that becomes printable, or a
kill rate that starts claiming a transfer, fails here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from danon.benchmarks.public_gbm import adapters as A
from danon.benchmarks.public_gbm.runner import run_public_gbm_suite

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "public_gbm"


# ---------------------------------------------------------------------------
# Fixtures and hashes
# ---------------------------------------------------------------------------

def test_fixtures_match_the_committed_manifest():
    manifest = json.loads((FIXTURES / "fixtures_manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"]
    for name, entry in manifest["files"].items():
        path = FIXTURES / name
        assert path.is_file(), name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"{name} changed without regenerating the manifest"


# ---------------------------------------------------------------------------
# 1. NIfTI segmentation masks
# ---------------------------------------------------------------------------

def test_nifti_geometry_validator_accepts_both_public_formats():
    upenn = A.validate_mask(str(FIXTURES / "upenn_gbm_mask.nii.gz"), labels=A.UPENN_GBM_LABELS)
    ucsf = A.validate_mask(str(FIXTURES / "ucsf_pdgm_mask.nii.gz"), labels=A.UCSF_PDGM_LABELS)
    assert upenn.supported, upenn.problems
    assert ucsf.supported, ucsf.problems
    assert upenn.header.shape == (8, 8, 4)
    assert ucsf.header.shape == (6, 6, 3)
    assert upenn.header.spacing_mm == pytest.approx((1.0, 1.0, 2.0))
    assert ucsf.header.spacing_mm == pytest.approx((1.0, 1.0, 1.5))
    assert 0.0 < upenn.mask_fraction < 1.0


def test_initial_voxel_state_is_deterministic_and_sums_to_one():
    geometry = A.validate_mask(str(FIXTURES / "upenn_gbm_mask.nii.gz"), labels=A.UPENN_GBM_LABELS)
    first = A.initial_voxel_state(geometry, A.UPENN_GBM_LABELS)
    second = A.initial_voxel_state(geometry, A.UPENN_GBM_LABELS)
    assert first == second
    assert sum(first.values()) == pytest.approx(1.0)
    assert first["background"] > 0.0


def test_nifti_refuses_a_truncated_file_and_a_missing_magic(tmp_path):
    truncated = tmp_path / "truncated.nii"
    truncated.write_bytes(b"\x00" * 100)
    with pytest.raises(ValueError):
        A.read_nifti_header(str(truncated))

    no_magic = tmp_path / "no_magic.nii"
    header = bytearray(352)
    header[0:4] = (348).to_bytes(4, "little")
    no_magic.write_bytes(bytes(header))
    with pytest.raises(ValueError):
        A.read_nifti_header(str(no_magic))


def test_nifti_refuses_a_label_outside_the_declared_map():
    # A mask whose foreground label is not in the UPENN map must be refused,
    # not silently relabelled.
    geometry = A.validate_mask(str(FIXTURES / "upenn_gbm_mask.nii.gz"), labels={"ET": 3})
    assert not geometry.supported
    assert any("declared map" in problem for problem in geometry.problems)


# ---------------------------------------------------------------------------
# 2. GLASS paired longitudinal VAF
# ---------------------------------------------------------------------------

def test_glass_pairs_the_earliest_recurrence_and_counts_the_unpaired():
    cohort = A.read_glass_vaf(str(FIXTURES / "glass_vaf_pairs.csv"))
    summary = A.primary_recurrence_pairs(cohort)
    assert len(summary.pairs) == 4
    orders = {(primary.patient_id, recurrence.order) for primary, recurrence in summary.pairs}
    assert ("P02", 1) in orders            # the earliest recurrence, not R2
    assert summary.no_primary == 1         # P04 has only a recurrence
    assert summary.no_recurrence == 2      # P03 and P08 have no recurrence
    assert cohort.dropped["declared_vaf_without_counts"] == 1


def test_glass_vaf_is_computed_from_read_counts():
    cohort = A.read_glass_vaf(str(FIXTURES / "glass_vaf_pairs.csv"))
    for row in cohort.rows:
        assert row.depth > 0
        assert row.vaf == pytest.approx(row.alt / row.depth)


def test_enkf_update_is_deterministic_and_beats_persistence():
    cohort = A.read_glass_vaf(str(FIXTURES / "glass_vaf_pairs.csv"))
    first = A.enkf_update_benchmark(cohort, ensemble_size=64, seed=3)
    second = A.enkf_update_benchmark(cohort, ensemble_size=64, seed=3)
    assert first.mean_abs_error == second.mean_abs_error
    assert first.improvement == second.improvement
    assert first.n_pairs == 4
    assert first.improvement > 0.0
    assert first.convergence_delta < 0.05
    assert np.isfinite(first.mean_abs_error)


# ---------------------------------------------------------------------------
# 3. Spatial spot / cluster tables
# ---------------------------------------------------------------------------

def test_spatial_composition_sums_to_one():
    spots = A.read_spots(str(FIXTURES / "spatial_spots.csv"))
    composition = A.cluster_composition(spots)
    assert len(spots.spots) == 40
    assert sum(composition.values()) == pytest.approx(1.0)
    assert set(composition) == {"C1", "C2", "C3", "C4"}


def test_spatial_compartment_mapping_is_declared_not_measured():
    spots = A.read_spots(str(FIXTURES / "spatial_spots.csv"))
    mapping = A.compartment_mapping(spots)
    assert mapping["refused"] is False
    assert mapping["assumed_mapping"] is True
    assert mapping["clusters"]["C1"]["compartment"] == "tumor"
    assert mapping["clusters"]["C2"]["compartment"] == "stroma"
    assert mapping["clusters"]["C1"]["dominant_fraction"] == pytest.approx(1.0)


def test_spatial_mapping_is_refused_without_a_compartment_column(tmp_path):
    path = tmp_path / "spots.csv"
    path.write_text("spot_id,x,y,cluster\nS1,0,0,C1\nS2,1,0,C1\n", encoding="utf-8")
    spots = A.read_spots(str(path))
    mapping = A.compartment_mapping(spots)
    assert mapping["refused"] is True
    assert "no compartment column" in mapping["reason"]


# ---------------------------------------------------------------------------
# 4. Drug-response dose-viability
# ---------------------------------------------------------------------------

def test_drug_hill_fit_brackets_ec50_on_the_fixture():
    dataset = A.read_dose_viability(str(FIXTURES / "drug_viability.csv"))
    fits, refused = A.fit_dataset(dataset)
    assert not refused
    assert len(fits) == 2
    for fit in fits:
        assert fit.ec50_bracketed, fit.walls
        assert not fit.ec50_extrapolated
        assert 0.0 < fit.rms < 0.05
        assert fit.min_dose_uM <= fit.ec50_uM <= fit.max_dose_uM


def test_drug_fit_flags_an_ec50_the_testing_range_does_not_identify():
    # A flat curve: every point is near 0.9, so the EC50 is not identified.
    points = [
        A.DrugPoint("flat", "m", dose, viability, 0)
        for dose, viability in ((1.0, 0.90), (2.0, 0.895), (5.0, 0.89), (10.0, 0.885))
    ]
    fit = A.fit_hill("flat", points)
    assert fit is not None
    assert fit.ec50_bracketed is False
    assert fit.ec50_extrapolated is True
    assert any("not identified" in wall for wall in fit.walls)


def test_kill_rate_states_its_unit_and_refuses_the_pkpd_transfer():
    dataset = A.read_dose_viability(str(FIXTURES / "drug_viability.csv"))
    points = [p for p in dataset.points if p.drug == "temozolomide"]
    rate = A.in_vitro_kill_rate("temozolomide", points)
    assert rate["unit"] == "1/uM"
    assert rate["transferred_to_pkpd"] is False
    assert "no identified conversion" in rate["why_not_transferred"]


def test_combination_ranking_is_refused_without_combination_data():
    dataset = A.read_dose_viability(str(FIXTURES / "drug_viability.csv"))
    status = A.combination_ranking_status(dataset)
    assert status["status"] == "REFUSED_NO_COMBINATION_DATA"
    assert status["wetlab_candidates_csv"]["status"] == "NOT_WRITTEN"
    assert "single-agent" in status["reason"]


# ---------------------------------------------------------------------------
# The assembled suite
# ---------------------------------------------------------------------------

def test_suite_runs_offline_under_sixty_seconds(tmp_path):
    report = run_public_gbm_suite(str(FIXTURES))
    assert report["suite_status"] == "PASS", report["modalities"]
    assert report["fixtures"]["manifest_verified"] is True
    assert report["total_runtime_s"] < 60.0
    assert set(report["modalities"]) == {
        "nifti_masks", "glass_vaf", "spatial_spots", "drug_response"
    }
    refused = [c for c in report["claims"] if not c["supported"]]
    assert {c["id"] for c in refused} >= {
        "public_gbm.nifti_availability",
        "public_gbm.combination_ranking",
        "public_gbm.pkpd_calibration",
    }
    assert report["combination_ranking"]["status"] == "REFUSED_NO_COMBINATION_DATA"
    out = tmp_path / "report.json"
    out.write_text(json.dumps(report), encoding="utf-8")
    assert out.is_file()
