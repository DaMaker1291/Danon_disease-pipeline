"""Run the four public GBM adapters over the committed fixtures and record the result.

The runner never downloads anything: the fixtures are committed and hashed, so
CI and a reviewer see the same bytes. Every metric is measured here, and every
wall is recorded beside it. A modality that cannot run is reported as refused,
not skipped -- a missing fixture is a finding, not a pass.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from danon.benchmarks.public_gbm import adapters as A

REPORT_VERSION = 1
MANIFEST_NAME = "fixtures_manifest.json"

NIFTI_FIXTURES = ("upenn_gbm_mask.nii.gz", A.UPENN_GBM_LABELS)
UCSF_FIXTURES = ("ucsf_pdgm_mask.nii.gz", A.UCSF_PDGM_LABELS)
GLASS_FIXTURE = "glass_vaf_pairs.csv"
SPOTS_FIXTURE = "spatial_spots.csv"
COUNTS_FIXTURE = "spatial_counts.csv"
DRUG_FIXTURE = "drug_viability.csv"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(fixtures: Path) -> Optional[Dict[str, Any]]:
    path = fixtures / MANIFEST_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fixture_hashes(fixtures: Path) -> Dict[str, Dict[str, Any]]:
    hashes: Dict[str, Dict[str, Any]] = {}
    if not fixtures.is_dir():
        return hashes
    for name in sorted(os.listdir(fixtures)):
        path = fixtures / name
        if not path.is_file() or name == MANIFEST_NAME:
            continue
        hashes[name] = {
            "sha256": sha256_file(str(path)),
            "bytes": path.stat().st_size,
            "note": A.FIXTURE_NOTE,
        }
    return hashes


def _claim(
    claim_id: str,
    sentence: str,
    supported: bool,
    *,
    tier: str = "measured",
    substantiated_by: str = "danon/benchmarks/public_gbm/adapters.py",
    limit: str = "",
) -> Dict[str, Any]:
    return {
        "id": claim_id,
        "tier": tier,
        "sentence": sentence,
        "supported": bool(supported),
        "substantiated_by": substantiated_by,
        "limit": limit,
    }


def run_public_gbm_suite(fixtures_dir: str) -> Dict[str, Any]:
    """Run all four adapters; return a JSON-able report. Offline and bounded."""
    fixtures = Path(fixtures_dir)
    started = time.perf_counter()
    observed = _fixture_hashes(fixtures)
    manifest = _load_manifest(fixtures)
    problems: List[str] = []
    if manifest is None:
        problems.append(f"{MANIFEST_NAME} is missing; fixture hashes are unpinned")
    else:
        pinned = {k: v.get("sha256") for k, v in (manifest.get("files") or {}).items()}
        for name, entry in observed.items():
            if pinned.get(name) != entry["sha256"]:
                problems.append(f"{name}: sha256 {entry['sha256']} does not match the manifest")
        for name in pinned:
            if name not in observed:
                problems.append(f"{name}: pinned in the manifest but absent from the fixtures")
    report: Dict[str, Any] = {
        "suite": "public_gbm_multimodal_benchmark",
        "version": REPORT_VERSION,
        "scope": "ONE disease (glioblastoma), four public data modalities; no other cancer type",
        "fixtures": {
            "directory": str(fixtures),
            "note": A.FIXTURE_NOTE,
            "hashes": observed,
            "manifest_verified": not problems,
            "problems": problems,
        },
        "modalities": {},
        "claims": [],
        "combination_ranking": None,
        "not_established": [
            "that any engine output predicts a patient: the suite reads public data "
            "formats and never a patient's course",
            "that an in-vitro kill rate transfers in vivo: danon/pkpd.py is label-anchored "
            "and is not modified by this suite",
            "that a spatial cluster is a tumour compartment: the mapping is declared in "
            "the table, not measured from expression",
            "that any combination is synergistic: single-agent data cannot identify it",
            "that any schedule here is a treatment: no dosing protocol is generated",
        ],
    }

    # --- 1. TCIA NIfTI segmentation masks -----------------------------------
    nifti_started = time.perf_counter()
    geometries: List[Dict[str, Any]] = []
    nifti_walls: List[str] = []
    nifti_ok = True
    for name, labels in (NIFTI_FIXTURES, UCSF_FIXTURES):
        path = fixtures / name
        if not path.exists():
            nifti_ok = False
            geometries.append({"file": name, "supported": False, "problems": ["fixture missing"]})
            continue
        try:
            geometry = A.validate_mask(str(path), labels=labels)
            state = A.initial_voxel_state(geometry, labels) if geometry.supported else {}
            geometries.append(
                {
                    "file": name,
                    "supported": geometry.supported,
                    "shape": list(geometry.header.shape),
                    "spacing_mm": list(geometry.header.spacing_mm),
                    "datatype": geometry.header.datatype,
                    "voxels": geometry.n_voxels,
                    "mask_fraction": round(geometry.mask_fraction, 6),
                    "label_counts": [[int(v), int(c)] for v, c in geometry.label_counts],
                    "initial_state": {k: round(v, 6) for k, v in state.items()},
                    "problems": list(geometry.problems),
                }
            )
            if not geometry.supported:
                nifti_ok = False
        except (ValueError, OSError) as exc:
            nifti_ok = False
            geometries.append({"file": name, "supported": False, "problems": [str(exc)]})
    nifti_walls.append(
        "the label map (UPENN-GBM: NET=1, SNFH=2, ET=3, RC=4) is DECLARED by this "
        "repository; a caller must confirm it against the release's own document"
    )
    nifti_walls.append(
        "the repository's own TCIA probe found UPENN-GBM carries ZERO DICOM SEG series "
        "(danon/multimodal.py); a NIfTI mask must come from the release's separate "
        "segmentation download, which was not probed here"
    )
    nifti_walls.append(
        "the initial state is voxel proportions of the mask grid, not a patient's tumour "
        "composition and not a clone fraction"
    )
    report["modalities"]["nifti_masks"] = {
        "status": "PASS" if nifti_ok else "FAILED",
        "runtime_s": round(time.perf_counter() - nifti_started, 6),
        "geometry_pass_rate": round(
            sum(1 for g in geometries if g.get("supported")) / max(len(geometries), 1), 6
        ),
        "files": geometries,
        "walls": nifti_walls,
    }
    report["claims"].append(
        _claim(
            "public_gbm.nifti_geometry",
            "The NIfTI adapter accepts both public-format fixture masks and validates "
            "shape, spacing, datatype and label domains deterministically.",
            nifti_ok,
            limit=nifti_walls[0],
        )
    )
    report["claims"].append(
        _claim(
            "public_gbm.nifti_availability",
            "UPENN-GBM segmentation availability is a data-access wall: the TCIA probe "
            "reported zero DICOM SEG series.",
            False,
            tier="refused",
            limit=nifti_walls[1],
        )
    )

    # --- 2. GLASS paired longitudinal VAF ------------------------------------
    glass_started = time.perf_counter()
    glass_path = fixtures / GLASS_FIXTURE
    if not glass_path.exists():
        report["modalities"]["glass_vaf"] = {
            "status": "REFUSED_NO_FIXTURE",
            "runtime_s": round(time.perf_counter() - glass_started, 6),
            "walls": [f"{GLASS_FIXTURE} is missing"],
        }
        report["claims"].append(
            _claim(
                "public_gbm.glass_vaf_tracking",
                "GLASS VAF tracking is measurable on the paired public release.",
                False,
                tier="refused",
                limit="no fixture: the paired VAF table is not present",
            )
        )
    else:
        cohort = A.read_glass_vaf(str(glass_path))
        benchmark = A.enkf_update_benchmark(cohort, ensemble_size=128, seed=0)
        glass_status = "PASS" if benchmark.n_pairs > 0 else "REFUSED_NO_PAIRS"
        report["modalities"]["glass_vaf"] = {
            "status": glass_status,
            "runtime_s": round(time.perf_counter() - glass_started, 6),
            "n_table_rows": cohort.n_table_rows,
            "n_usable_rows": cohort.n,
            "dropped": dict(cohort.dropped),
            "n_paired_patients": benchmark.n_pairs,
            "mean_abs_error": benchmark.mean_abs_error,
            "persistence_abs_error": benchmark.persistence_abs_error,
            "improvement": benchmark.improvement,
            "convergence_delta": benchmark.convergence_delta,
            "min_prior_depth": benchmark.min_prior_depth,
            "details": list(benchmark.details),
            "walls": list(benchmark.walls) + cohort.notes,
        }
        report["claims"].append(
            _claim(
                "public_gbm.glass_vaf_tracking",
                "A read-depth EnKF update of the primary allele fraction is deterministic "
                "and its error is reported beside a persistence baseline.",
                benchmark.n_pairs > 0,
                limit=(
                    "the ensemble is a read-depth prior, not a biological ensemble; a "
                    "positive improvement is a sampling-noise calibration, not evidence "
                    "of observable evolution"
                ),
            )
        )

    # --- 3. Spatial transcriptomic spot / cluster tables ---------------------
    spots_started = time.perf_counter()
    spots_path = fixtures / SPOTS_FIXTURE
    if not spots_path.exists():
        report["modalities"]["spatial_spots"] = {
            "status": "REFUSED_NO_FIXTURE",
            "runtime_s": round(time.perf_counter() - spots_started, 6),
            "walls": [f"{SPOTS_FIXTURE} is missing"],
        }
        report["claims"].append(
            _claim(
                "public_gbm.spatial_composition",
                "Spatial spot composition is measurable on a Visium-format table.",
                False,
                tier="refused",
                limit="no fixture: the spot table is not present",
            )
        )
    else:
        spots = A.read_spots(str(spots_path))
        counts: Dict[str, Dict[str, int]] = {}
        counts_path = fixtures / COUNTS_FIXTURE
        if counts_path.exists():
            counts = A.read_counts(str(counts_path), spots)
        composition = A.cluster_composition(spots)
        mapping = A.compartment_mapping(spots)
        report["modalities"]["spatial_spots"] = {
            "status": "PASS" if spots.spots else "REFUSED_NO_SPOTS",
            "runtime_s": round(time.perf_counter() - spots_started, 6),
            "n_table_rows": spots.n_table_rows,
            "n_spots": len(spots.spots),
            "dropped": dict(spots.dropped),
            "genes_in_counts": len({g for per in counts.values() for g in per}),
            "cluster_composition": {k: round(v, 6) for k, v in composition.items()},
            "compartment_mapping": mapping,
            "walls": [
                "a cluster is a transcriptomic grouping; the compartment label is "
                "DECLARED in the table, not measured from expression",
                "no expression-based state inference, deconvolution or cluster assignment "
                "is performed here: the adapter is a format contract",
            ] + spots.notes,
        }
        report["claims"].append(
            _claim(
                "public_gbm.spatial_composition",
                "The spatial adapter reads Visium-format spots, validates coordinates and "
                "clusters, and reports composition deterministically.",
                bool(spots.spots),
                limit=(
                    "the compartment mapping is declared by the table, not derived from "
                    "expression; it is a schema contract, not biology"
                ),
            )
        )

    # --- 4. Drug-response dose-viability -------------------------------------
    drug_started = time.perf_counter()
    drug_path = fixtures / DRUG_FIXTURE
    if not drug_path.exists():
        report["modalities"]["drug_response"] = {
            "status": "REFUSED_NO_FIXTURE",
            "runtime_s": round(time.perf_counter() - drug_started, 6),
            "walls": [f"{DRUG_FIXTURE} is missing"],
        }
        report["combination_ranking"] = {
            "status": "REFUSED_NO_COMBINATION_DATA",
            "reason": "no drug-response fixture: no combination can be formed",
            "wetlab_candidates_csv": {
                "path": "outputs/wetlab_candidates.csv",
                "status": "NOT_WRITTEN",
                "reason": "a top-5 combination schedule is a dosing protocol; none is generated",
            },
        }
        report["claims"].append(
            _claim(
                "public_gbm.drug_hill_fit",
                "A Hill curve is fitted to each drug's measured dose-viability points.",
                False,
                tier="refused",
                limit="no fixture: the dose-viability table is not present",
            )
        )
    else:
        dataset = A.read_dose_viability(str(drug_path))
        fits, refused = A.fit_dataset(dataset)
        rates: List[Dict[str, object]] = []
        for fit in fits:
            points = [p for p in dataset.points if p.drug == fit.drug]
            rates.append(A.in_vitro_kill_rate(fit.drug, points))
        report["modalities"]["drug_response"] = {
            "status": "PASS" if fits else "REFUSED_NO_IDENTIFIABLE_CURVE",
            "runtime_s": round(time.perf_counter() - drug_started, 6),
            "n_table_rows": dataset.n_table_rows,
            "n_usable_rows": len(dataset.points),
            "dropped": dict(dataset.dropped),
            "fits": [
                {
                    "drug": fit.drug,
                    "ec50_uM": fit.ec50_uM,
                    "hill": fit.hill,
                    "top": fit.top,
                    "floor": fit.floor,
                    "rms": fit.rms,
                    "n": fit.n,
                    "min_dose_uM": fit.min_dose_uM,
                    "max_dose_uM": fit.max_dose_uM,
                    "kill_fraction": fit.kill_fraction,
                    "ec50_bracketed": fit.ec50_bracketed,
                    "ec50_extrapolated": fit.ec50_extrapolated,
                    "walls": list(fit.walls),
                }
                for fit in fits
            ],
            "refused_drugs": refused,
            "kill_rates": rates,
            "walls": [w for fit in fits for w in fit.walls] + [
                "every residual is a residual of a fit to this table's points; it is not "
                "a measurement of the drug in a patient",
                "the kill rate is an in-vitro viability slope with unit 1/uM; it is not "
                "written into danon/pkpd.py, whose PK is label-anchored",
            ],
            "notes": dataset.notes,
        }
        report["claims"].append(
            _claim(
                "public_gbm.drug_hill_fit",
                "A deterministic grid fit recovers a Hill curve per drug and reports its "
                "residual, the EC50's bracket, and an in-vitro kill rate with its unit.",
                bool(fits),
                limit=(
                    "in-vitro points only; the fitted EC50 is bracketed only when the "
                    "tested range crosses a quarter of the kill, and the kill rate is not "
                    "transferable to a plasma exposure"
                ),
            )
        )
        report["combination_ranking"] = A.combination_ranking_status(dataset)
        report["claims"].append(
            _claim(
                "public_gbm.combination_ranking",
                "A top-5 combination schedule can be ranked from public single-agent data.",
                False,
                tier="refused",
                limit=report["combination_ranking"]["reason"],
            )
        )

    report["claims"].append(
        _claim(
            "public_gbm.pkpd_calibration",
            "The empirical in-vitro kill rate calibrates danon/pkpd.py.",
            False,
            tier="refused",
            limit=(
                "an in-vitro viability slope has no identified conversion to a plasma "
                "exposure; pkpd.py's label-anchored PK is unmodified"
            ),
        )
    )

    report["total_runtime_s"] = round(time.perf_counter() - started, 6)
    modalities = report["modalities"]
    report["suite_status"] = (
        "PASS"
        if modalities and all(m.get("status") == "PASS" for m in modalities.values()) and not problems
        else "INCOMPLETE"
    )
    return report
