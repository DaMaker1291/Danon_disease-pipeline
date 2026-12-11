"""Licensed-cohort ingest: the door a real slice has to come through.

WHY THIS MODULE EXISTS
----------------------
The NIfTI adapter (``danon/benchmarks/public_gbm/adapters.py``) validates a
``.nii``/``.nii.gz`` file deterministically, and the suite's geometry checks
run on committed synthetic fixtures. But a fixture is a FORMAT test: it proves
the reader accepts the bytes, not that the engine can be initialised from a
patient's segmentation. This module is the ingest path between the two: a
licensed slice is admitted only with an attestation that names the licence,
permits research use and derivative work, and pins the file's SHA-256, and then
the geometry checks run against the slice it names.

WHAT IT REFUSES, AND WHY
------------------------
* A slice with no attestation. "I obtained it" is not a licence, and a slice
  ingested without one cannot be redistributed, cited, or audited.
* An attestation that does not permit research use or derivative work. A
  licence that allows reading but not a derived initial state cannot support
  a simulation.
* A SHA-256 that differs from the attested one. An attestation covers the
  bytes it names; a changed file is a different slice.
* A real slice whose geometry checks fail. A mask that the engine cannot
  initialise from is not an ingest.

WHAT IS IN THE TREE TODAY
-------------------------
Measured by ``census_licensed_slices`` from
``outputs_real/walkforward_census.json`` (the live TCIA/Figshare/cBioPortal
census recorded on 2026-10-06): **0** licensed real slices with expert masks
are present. CFB-GBM declares 393 usable pairs over 168 patients with
``images_present = false``; MU-Glioma-Post returns 0 records from this
machine; GLASS holds no files; LUMIERE's 91 patients carry AUTOMATED masks
(two U-Net tools), so a Dice against them is model-versus-model, and its
licence is ambiguous across sources. The census number is quoted, not
estimated: a missing census record raises, and a stale one moves the number.

The tests therefore run the full ingest + geometry-check path on a committed
fixture with a SYNTHETIC fixture attestation, and assert ``is_real_slice`` is
False. That is a mechanics test, not a claim that geometry checks ran on a
real slice. When a licensed, co-registered slice and its attestation exist,
:func:`ingest_licensed_slice` is the one call that admits it.

WHAT THIS DOES NOT DO
---------------------
It does not download anything, does not co-register two acquisitions, and does
not initialise a simulation. A Dice between two unregistered masks measures
registration error, not the model (``danon/walkforward.py``). The engine's
initial state is built by ``danon/benchmarks/public_gbm/adapters.py`` from the
lattice proportions of a validated mask, not from a patient's composition.

RUN
---
    python -m danon.benchmarks.public_gbm.licensed_cohort
    python -m danon.benchmarks.public_gbm.licensed_cohort \\
        --slice PATH --attestation PATH --labels-json PATH \\
        --expected-shape 8,8,4 --expected-spacing 1,1,2

The first form prints the live census and exits 2: no real slice is present.
The second admits a slice and runs the geometry checks, exiting 0 only when
every check passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from danon.benchmarks.public_gbm import adapters as A

#: The recorded census the real-slice count is read from. A count without the
#: record is not a measurement, so a missing file raises.
CENSUS_PATH = os.path.join("outputs_real", "walkforward_census.json")

#: The two slice kinds an attestation may declare. ``real_licensed`` is a
#: patient-derived slice under a licence; ``synthetic_format_fixture`` is a
#: committed format-mimic that exercises the reader and nothing else.
SLICE_KINDS: Tuple[str, ...] = ("real_licensed", "synthetic_format_fixture")

REQUIRED_ATTESTATION_FIELDS: Tuple[str, ...] = (
    "licence_holder",
    "licence_id",
    "licence_url",
    "permits_research_use",
    "permits_derivatives",
    "confirmed_utc",
    "slice_kind",
    "applies_to_sha256",
)

FIXTURE_NOTE = A.FIXTURE_NOTE


class LicensedCohortError(ValueError):
    """Raised instead of ingesting a slice that cannot be used."""


@dataclass(frozen=True)
class LicenceAttestation:
    licence_holder: str
    licence_id: str
    licence_url: str
    permits_research_use: bool
    permits_derivatives: bool
    confirmed_utc: str
    slice_kind: str
    applies_to_sha256: Mapping[str, str]
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "licence_holder": self.licence_holder,
            "licence_id": self.licence_id,
            "licence_url": self.licence_url,
            "permits_research_use": self.permits_research_use,
            "permits_derivatives": self.permits_derivatives,
            "confirmed_utc": self.confirmed_utc,
            "slice_kind": self.slice_kind,
            "applies_to_sha256": dict(self.applies_to_sha256),
            "note": self.note,
        }


@dataclass(frozen=True)
class GeometryCheck:
    """One geometry criterion, and the number that decides it."""

    id: str
    value: Optional[float]
    criterion: str
    passed: bool
    note: str = ""


@dataclass(frozen=True)
class LicensedSlice:
    path: str
    attestation: LicenceAttestation
    sha256: str
    released_bytes: int
    geometry: A.MaskGeometry
    checks: Tuple[GeometryCheck, ...]
    is_real_slice: bool

    @property
    def supported(self) -> bool:
        return self.geometry.supported and all(check.passed for check in self.checks)

    def to_dict(self) -> Dict[str, Any]:
        header = self.geometry.header
        return {
            "path": self.path,
            "sha256": self.sha256,
            "released_bytes": self.released_bytes,
            "is_real_slice": self.is_real_slice,
            "supported": self.supported,
            "licence": {
                "holder": self.attestation.licence_holder,
                "id": self.attestation.licence_id,
                "url": self.attestation.licence_url,
                "slice_kind": self.attestation.slice_kind,
                "permits_research_use": self.attestation.permits_research_use,
                "permits_derivatives": self.attestation.permits_derivatives,
            },
            "geometry": {
                "shape": list(header.shape),
                "spacing_mm": list(header.spacing_mm),
                "datatype": int(header.datatype),
                "voxels": int(self.geometry.n_voxels),
                "mask_fraction": round(float(self.geometry.mask_fraction), 6),
                "label_counts": [
                    [int(v), int(c)] for v, c in self.geometry.label_counts
                ],
                "problems": list(self.geometry.problems),
            },
            "checks": [
                {
                    "id": check.id,
                    "value": check.value,
                    "criterion": check.criterion,
                    "passed": check.passed,
                    "note": check.note,
                }
                for check in self.checks
            ],
            "note": (
                FIXTURE_NOTE
                if not self.is_real_slice
                else "a patient-derived slice under the attestation's licence"
            ),
        }


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_attestation(path: str) -> LicenceAttestation:
    """Read and validate a licence attestation. Nothing is defaulted."""
    if not os.path.isfile(path):
        raise LicensedCohortError(
            f"{path}: no licence attestation exists; a slice without an "
            f"attestation is not ingested"
        )
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError) as exc:
        raise LicensedCohortError(f"{path}: cannot be read as JSON: {exc}") from exc
    missing = [key for key in REQUIRED_ATTESTATION_FIELDS if key not in raw]
    if missing:
        raise LicensedCohortError(f"{path}: missing fields {missing}")
    for key in ("licence_holder", "licence_id"):
        if not str(raw[key]).strip():
            raise LicensedCohortError(f"{path}: {key} is empty")
    kind = str(raw["slice_kind"])
    if kind not in SLICE_KINDS:
        raise LicensedCohortError(
            f"{path}: slice_kind {kind!r} is not one of {list(SLICE_KINDS)}"
        )
    if raw["permits_research_use"] is not True:
        raise LicensedCohortError(
            f"{path}: permits_research_use must be the boolean true, not a "
            f"truthy value, so the slice cannot be ingested"
        )
    if raw["permits_derivatives"] is not True:
        raise LicensedCohortError(
            f"{path}: permits_derivatives must be the boolean true, not a "
            f"truthy value, so a derived initial state cannot be built"
        )
    url = str(raw["licence_url"])
    if not url.startswith("https://"):
        raise LicensedCohortError(
            f"{path}: licence_url {url!r} is not an https reference"
        )
    covered = raw["applies_to_sha256"]
    if not isinstance(covered, dict) or not covered:
        raise LicensedCohortError(
            f"{path}: applies_to_sha256 must map at least one file to its SHA-256"
        )
    cleaned = {}
    for name, digest in covered.items():
        if not isinstance(name, str) or not isinstance(digest, str):
            raise LicensedCohortError(
                f"{path}: applies_to_sha256 entries must be string -> string"
            )
        if len(digest) != 64 or any(
            character not in "0123456789abcdefABCDEF" for character in digest
        ):
            raise LicensedCohortError(
                f"{path}: SHA-256 for {name!r} is not a 64-character hex digest"
            )
        cleaned[name] = digest.lower()
    confirmed = str(raw["confirmed_utc"]).strip()
    if not confirmed:
        raise LicensedCohortError(f"{path}: confirmed_utc is empty")
    try:
        datetime.fromisoformat(confirmed.replace("Z", "+00:00"))
    except ValueError as exc:
        raise LicensedCohortError(
            f"{path}: confirmed_utc {confirmed!r} is not an ISO-8601 timestamp"
        ) from exc
    return LicenceAttestation(
        licence_holder=str(raw["licence_holder"]),
        licence_id=str(raw["licence_id"]),
        licence_url=url,
        permits_research_use=bool(raw["permits_research_use"]),
        permits_derivatives=bool(raw["permits_derivatives"]),
        confirmed_utc=str(raw["confirmed_utc"]),
        slice_kind=kind,
        applies_to_sha256=cleaned,
        note=str(raw.get("note", "")),
    )


def geometry_checks(
    geometry: A.MaskGeometry,
    *,
    expected_shape: Optional[Sequence[int]] = None,
    expected_spacing_mm: Optional[Sequence[float]] = None,
) -> Tuple[GeometryCheck, ...]:
    """The geometry checks a licensed slice must pass, as numbers.

    Each check carries the value that decides it, so the gate cannot pass by
    prose: a shape mismatch reports both products, a spacing mismatch reports
    the largest deviation, and a label problem reports the count.
    """
    header = geometry.header
    checks: List[GeometryCheck] = []

    if expected_shape is None:
        checks.append(
            GeometryCheck(
                id="shape_matches_expected",
                value=None,
                criterion="an expected shape declared by the cohort manifest",
                passed=False,
                note="no expected shape was supplied, so nothing was compared",
            )
        )
    else:
        expected_product = int(np.prod([int(v) for v in expected_shape]))
        checks.append(
            GeometryCheck(
                id="shape_matches_expected",
                value=float(expected_product),
                criterion=f"shape == {tuple(int(v) for v in expected_shape)}",
                passed=tuple(header.shape) == tuple(int(v) for v in expected_shape),
                note=f"read shape {tuple(header.shape)}",
            )
        )

    if expected_spacing_mm is None:
        checks.append(
            GeometryCheck(
                id="spacing_matches_expected",
                value=None,
                criterion="expected mm spacing declared by the cohort manifest",
                passed=False,
                note="no expected spacing was supplied, so nothing was compared",
            )
        )
    else:
        expected = [float(v) for v in expected_spacing_mm]
        if len(expected) != len(header.spacing_mm):
            checks.append(
                GeometryCheck(
                    id="spacing_matches_expected",
                    value=float(len(expected)),
                    criterion=f"len(spacing) == len(shape) == {len(header.shape)}",
                    passed=False,
                    note=f"read {len(header.spacing_mm)} spacing values",
                )
            )
        else:
            deviation = max(
                abs(float(actual) - declared)
                for actual, declared in zip(header.spacing_mm, expected)
            )
            checks.append(
                GeometryCheck(
                    id="spacing_matches_expected",
                    value=float(deviation),
                    criterion="max |spacing - expected| <= 1e-6 mm",
                    passed=deviation <= 1e-6,
                    note=f"read spacing {tuple(header.spacing_mm)}",
                )
            )

    checks.append(
        GeometryCheck(
            id="mask_domain_is_valid",
            value=float(len(geometry.problems)),
            criterion="0 reader problems (labels, foreground, voxels, spacing)",
            passed=not geometry.problems,
            note="; ".join(geometry.problems),
        )
    )

    checks.append(
        GeometryCheck(
            id="mask_is_partial",
            value=float(geometry.mask_fraction),
            criterion="0 < foreground fraction < 1",
            passed=0.0 < float(geometry.mask_fraction) < 1.0,
        )
    )

    voxel_volume = float(np.prod([float(v) for v in header.spacing_mm]))
    checks.append(
        GeometryCheck(
            id="voxel_volume_mm3",
            value=voxel_volume,
            criterion="finite and > 0 mm^3",
            passed=bool(np.isfinite(voxel_volume) and voxel_volume > 0.0),
        )
    )
    return tuple(checks)


def ingest_licensed_slice(
    slice_path: str,
    attestation_path: str,
    *,
    labels: Optional[Mapping[str, int]] = None,
    expected_shape: Optional[Sequence[int]] = None,
    expected_spacing_mm: Optional[Sequence[float]] = None,
) -> LicensedSlice:
    """Admit one slice through its attestation, then run the geometry checks.

    A real slice whose checks fail is refused: a mask the engine cannot
    initialise from is not an ingest. A synthetic fixture is returned with its
    failed checks so the mechanics stay visible; ``is_real_slice`` is False and
    no claim is made about a patient.
    """
    attestation = read_attestation(attestation_path)
    if not os.path.isfile(slice_path):
        raise LicensedCohortError(f"{slice_path}: the slice file does not exist")
    digest = sha256_file(slice_path)
    key = os.path.basename(slice_path)
    expected = attestation.applies_to_sha256.get(key)
    if expected is None:
        raise LicensedCohortError(
            f"{attestation_path}: the attestation does not name {key!r}; a slice "
            f"outside its scope is not covered"
        )
    if digest != expected:
        raise LicensedCohortError(
            f"{slice_path}: sha256 {digest} is not the attested {expected}; a "
            f"changed file is a different slice"
        )
    is_real = attestation.slice_kind == "real_licensed"
    if is_real:
        missing = [
            name
            for name, value in (
                ("--expected-shape", expected_shape),
                ("--expected-spacing", expected_spacing_mm),
                ("--labels-json", labels),
            )
            if value is None
        ]
        if missing:
            raise LicensedCohortError(
                f"{slice_path}: a real slice needs its declared geometry to be "
                f"checked: supply {missing}. The expected shape, spacing and label "
                f"map are declared by the cohort manifest, not guessed here"
            )
    try:
        geometry = A.validate_mask(slice_path, labels=labels)
    except (ValueError, OSError) as exc:
        raise LicensedCohortError(f"{slice_path}: {exc}") from exc
    checks = geometry_checks(
        geometry,
        expected_shape=expected_shape,
        expected_spacing_mm=expected_spacing_mm,
    )
    record = LicensedSlice(
        path=slice_path,
        attestation=attestation,
        sha256=digest,
        released_bytes=os.path.getsize(slice_path),
        geometry=geometry,
        checks=checks,
        is_real_slice=is_real,
    )
    if record.is_real_slice and not record.supported:
        problems = list(geometry.problems) + [
            f"{check.id}: value {check.value} vs {check.criterion}"
            for check in checks
            if not check.passed
        ]
        raise LicensedCohortError(
            f"{slice_path}: geometry checks failed for a real slice: {problems}"
        )
    return record


def census_licensed_slices(census_path: str = CENSUS_PATH) -> Dict[str, Any]:
    """The live count of real slices, derived from the recorded census.

    The count is read, never estimated: CFB-GBM's images are absent, LUMIERE's
    masks are automated and not scorable for the spatial Dice, MU-Glioma-Post
    returns zero records from this machine, and GLASS holds no files. A missing
    census record raises instead of reporting a remembered zero.
    """
    if not os.path.isfile(census_path):
        raise LicensedCohortError(
            f"{census_path}: the census record is missing; a count without the "
            f"record is not a measurement (re-run the census probe)"
        )
    try:
        with open(census_path, encoding="utf-8") as fh:
            recorded = json.load(fh)
    except (OSError, ValueError) as exc:
        raise LicensedCohortError(f"{census_path}: cannot be read: {exc}") from exc
    sources = (recorded.get("repository") or {}).get("sources") or {}
    cfb = sources.get("CFB-GBM") or {}
    glass = sources.get("GLASS") or {}
    lumiere = sources.get("LUMIERE") or {}
    mu = ((recorded.get("tcia") or {}).get("MU-Glioma-Post") or {}).get(
        "get_patient"
    ) or {}

    # An automated mask set is model-versus-model, so it cannot be credited as
    # an expert mask even if a future census calls it scorable.
    segmentations = str(lumiere.get("segmentations", ""))
    automated_masks = segmentations.upper().startswith("AUTOMATED")
    real = 0
    if cfb.get("images_present") is True:
        real += int(cfb.get("patients_with_usable_pair") or 0)
    if bool(lumiere.get("scorable_for_a_spatial_dice")) and not automated_masks:
        real += int(lumiere.get("patients") or 0)

    return {
        "licensed_real_slices_with_expert_masks": int(real),
        "manifest_pairs_without_images": int(cfb.get("usable_pairs_declared") or 0),
        "patients_with_usable_pairs_without_images": int(
            cfb.get("patients_with_usable_pair") or 0
        ),
        "automated_mask_patients": int(lumiere.get("patients") or 0),
        "lumiere_masks_are_automated": bool(automated_masks),
        "glass_files_in_tree": int(glass.get("files_in_tree") or 0),
        "mu_glioma_post_records_from_this_machine": int(mu.get("records") or 0),
        "recorded_on": recorded.get("recorded_on"),
        "census_path": census_path,
        "note": (
            "0 real slices is a measurement of the tree and its probes, not a "
            "claim that no licensed GBM slice exists anywhere; it is a claim "
            "that none is present here"
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Ingest a licensed glioma slice through its attestation and run the "
            "geometry checks. Without --slice it prints the live census."
        )
    )
    parser.add_argument("--census", default=CENSUS_PATH)
    parser.add_argument("--slice", dest="slice_path")
    parser.add_argument("--attestation", dest="attestation_path")
    parser.add_argument("--labels-json")
    parser.add_argument("--expected-shape", help="comma-separated, e.g. 8,8,4")
    parser.add_argument("--expected-spacing", help="comma-separated, e.g. 1,1,2")
    args = parser.parse_args(argv)

    if not args.slice_path:
        census = census_licensed_slices(args.census)
        print(json.dumps(census, indent=2, sort_keys=True))
        print(
            "REFUSED: no licensed real slice is present, so the geometry checks "
            "cannot run on a real slice; supply --slice and --attestation to "
            "admit one."
        )
        return 2

    labels = None
    if args.labels_json:
        with open(args.labels_json, encoding="utf-8") as fh:
            labels = {str(k): int(v) for k, v in json.load(fh).items()}
    expected_shape = None
    if args.expected_shape:
        expected_shape = tuple(int(v) for v in args.expected_shape.split(","))
    expected_spacing = None
    if args.expected_spacing:
        expected_spacing = tuple(float(v) for v in args.expected_spacing.split(","))

    record = ingest_licensed_slice(
        args.slice_path,
        args.attestation_path or "",
        labels=labels,
        expected_shape=expected_shape,
        expected_spacing_mm=expected_spacing,
    )
    print(json.dumps(record.to_dict(), indent=2, sort_keys=True))
    if not record.is_real_slice:
        print(
            "NOTE: this is a synthetic format fixture; the geometry checks ran "
            "as a format test, not on a real slice."
        )
    return 0 if record.supported else 1


if __name__ == "__main__":
    raise SystemExit(main())
