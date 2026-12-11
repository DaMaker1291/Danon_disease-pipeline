"""The licensed-cohort ingest: refusals tested, a real slice not claimed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from danon.benchmarks.public_gbm import adapters as A
from danon.benchmarks.public_gbm.licensed_cohort import (
    CENSUS_PATH,
    LicensedCohortError,
    census_licensed_slices,
    geometry_checks,
    ingest_licensed_slice,
    main,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "public_gbm"
FIXTURE = FIXTURES / "upenn_gbm_mask.nii.gz"


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def attestation(tmp_path, **overrides):
    payload = {
        "licence_holder": "test fixture (not a licence)",
        "licence_id": "TEST-FIXTURE-0001",
        "licence_url": "https://example.org/not-a-real-licence",
        "permits_research_use": True,
        "permits_derivatives": True,
        "confirmed_utc": "2026-12-04T00:00:00Z",
        "slice_kind": "synthetic_format_fixture",
        "applies_to_sha256": {FIXTURE.name: sha(FIXTURE)},
        "note": "synthetic format-mimic fixture; not patient data",
    }
    payload.update(overrides)
    path = tmp_path / "attestation.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_a_slice_without_an_attestation_is_refused(tmp_path):
    with pytest.raises(LicensedCohortError, match="attestation"):
        ingest_licensed_slice(str(FIXTURE), str(tmp_path / "missing.json"))


def test_a_non_research_licence_is_refused(tmp_path):
    path = attestation(tmp_path, permits_research_use=False)
    with pytest.raises(LicensedCohortError, match="permits_research_use"):
        ingest_licensed_slice(str(FIXTURE), str(path))


def test_a_non_derivative_licence_is_refused(tmp_path):
    path = attestation(tmp_path, permits_derivatives=False)
    with pytest.raises(LicensedCohortError, match="derivative"):
        ingest_licensed_slice(str(FIXTURE), str(path))


def test_a_checksum_mismatch_is_refused(tmp_path):
    path = attestation(
        tmp_path, applies_to_sha256={FIXTURE.name: "0" * 64}
    )
    with pytest.raises(LicensedCohortError, match="sha256"):
        ingest_licensed_slice(str(FIXTURE), str(path))


def test_a_fixture_runs_the_geometry_checks_as_a_format_test(tmp_path):
    record = ingest_licensed_slice(
        str(FIXTURE),
        str(attestation(tmp_path)),
        labels=A.UPENN_GBM_LABELS,
        expected_shape=(8, 8, 4),
        expected_spacing_mm=(1.0, 1.0, 2.0),
    )
    assert record.is_real_slice is False
    assert record.supported is True
    assert all(check.passed for check in record.checks)
    by_id = {check.id: check for check in record.checks}
    assert by_id["voxel_volume_mm3"].value == pytest.approx(2.0)
    assert "synthetic format-mimic fixture" in record.to_dict()["note"]


def test_a_real_kind_whose_geometry_checks_fail_is_refused(tmp_path):
    path = attestation(tmp_path, slice_kind="real_licensed")
    with pytest.raises(LicensedCohortError, match="geometry checks failed"):
        ingest_licensed_slice(
            str(FIXTURE),
            str(path),
            labels=A.UPENN_GBM_LABELS,
            expected_shape=(9, 9, 9),
            expected_spacing_mm=(1.0, 1.0, 2.0),
        )


def test_geometry_checks_report_spacing_and_volume():
    geometry = A.validate_mask(str(FIXTURE), labels=A.UPENN_GBM_LABELS)
    checks = geometry_checks(
        geometry, expected_shape=(8, 8, 4), expected_spacing_mm=(1.0, 1.0, 2.0)
    )
    by_id = {check.id: check for check in checks}
    assert by_id["shape_matches_expected"].passed is True
    assert by_id["spacing_matches_expected"].value == pytest.approx(0.0)
    assert by_id["voxel_volume_mm3"].value == pytest.approx(2.0)
    assert by_id["mask_is_partial"].passed is True


def test_the_census_counts_zero_real_slices_and_names_the_sources():
    census = census_licensed_slices()
    assert census["licensed_real_slices_with_expert_masks"] == 0
    assert census["manifest_pairs_without_images"] == 393
    assert census["patients_with_usable_pairs_without_images"] == 168
    assert census["automated_mask_patients"] == 91
    assert census["mu_glioma_post_records_from_this_machine"] == 0
    assert census["glass_files_in_tree"] == 0


def test_the_census_refuses_without_the_record(tmp_path):
    with pytest.raises(LicensedCohortError, match="census record is missing"):
        census_licensed_slices(str(tmp_path / "absent.json"))


def test_the_cli_refuses_when_no_real_slice_is_present(capsys):
    assert main(["--census", str(CENSUS_PATH)]) == 2
    out = capsys.readouterr().out
    assert "REFUSED" in out
    assert '"licensed_real_slices_with_expert_masks": 0' in out


def test_a_string_false_licence_flag_is_refused(tmp_path):
    path = attestation(tmp_path, permits_research_use="false")
    with pytest.raises(LicensedCohortError, match="boolean"):
        ingest_licensed_slice(str(FIXTURE), str(path))


def test_an_empty_licence_id_is_refused(tmp_path):
    path = attestation(tmp_path, licence_id="")
    with pytest.raises(LicensedCohortError, match="empty"):
        ingest_licensed_slice(str(FIXTURE), str(path))


def test_a_non_iso_confirmation_is_refused(tmp_path):
    path = attestation(tmp_path, confirmed_utc="not-a-date")
    with pytest.raises(LicensedCohortError, match="ISO-8601"):
        ingest_licensed_slice(str(FIXTURE), str(path))


def test_an_automated_mask_patient_is_never_credited_as_real(tmp_path):
    recorded = json.loads((ROOT / CENSUS_PATH).read_text(encoding="utf-8"))
    lumiere = recorded["repository"]["sources"]["LUMIERE"]
    lumiere["scorable_for_a_spatial_dice"] = True
    automated = tmp_path / "automated.json"
    automated.write_text(json.dumps(recorded), encoding="utf-8")
    census = census_licensed_slices(str(automated))
    assert census["licensed_real_slices_with_expert_masks"] == 0
    assert census["lumiere_masks_are_automated"] is True
    lumiere["segmentations"] = "EXPERT: co-registered masks"
    expert = tmp_path / "expert.json"
    expert.write_text(json.dumps(recorded), encoding="utf-8")
    census = census_licensed_slices(str(expert))
    assert census["licensed_real_slices_with_expert_masks"] == 91


def test_a_real_slice_without_a_declared_geometry_is_refused(tmp_path):
    path = attestation(tmp_path, slice_kind="real_licensed")
    with pytest.raises(LicensedCohortError, match="declared geometry"):
        ingest_licensed_slice(str(FIXTURE), str(path), labels=A.UPENN_GBM_LABELS)
