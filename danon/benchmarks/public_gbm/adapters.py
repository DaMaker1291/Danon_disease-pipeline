"""Public GBM multi-modal adapters: four formats, four honest contracts.

WHY THIS PACKAGE EXISTS
-----------------------
A collaborator will not read a 146,000-line simulator to decide whether a joint
study is worth a bench day. This package is a bounded suite: four adapters over
the four public GBM data modalities a laboratory already holds, each with a
deterministic loader, a schema validator and a recorded outcome. It exists so
the first conversation with a wet lab is about a number that can be checked.

WHAT THE SUITE CAN AND CANNOT ESTABLISH
----------------------------------------
It can establish that a loader accepts the published format, that the schema
rejects a malformed row instead of imputing it, that the initial state is
deterministic, and that a fit's residual, bracket and walls are reported.

It cannot establish that the engine predicts a patient, that an in-vitro kill
rate transfers to a person, that a compartment label is biology, or that a
combination is synergistic: single-agent dose-viability data cannot identify a
combination effect. Every one of those walls is recorded in the report and
checked by a test, so it cannot be edited into a claim by prose.

FIXTURES
--------
``tests/fixtures/public_gbm/`` holds SYNTHETIC format-mimic slices. They are
not patient data. Their SHA-256 hashes are pinned in ``fixtures_manifest.json``,
and ``scripts/make_public_gbm_fixtures.py`` regenerates them byte-for-byte.
"""

from __future__ import annotations

import csv
import gzip
import math
import os
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from danon.evolution_forecast import timepoint_of

#: Attached to every fixture and every report block, so a reader cannot mistake
#: a format-mimic slice for a patient record.
FIXTURE_NOTE = "synthetic format-mimic fixture; not patient data"

_OPENERS = {".gz": gzip.open}


# ===========================================================================
# 1. TCIA segmentation masks (UPENN-GBM / UCSF-PDGM NIfTI format)
# ===========================================================================

#: NIfTI-1 datatype code -> numpy dtype string. An unlisted code is refused,
#: never guessed: reading a mask as the wrong type silently fabricates labels.
NIFTI_DTYPES: Dict[int, str] = {
    2: "u1",       # uint8
    4: "i2",       # int16
    8: "i4",       # int32
    16: "f4",      # float32
    64: "f8",      # float64
    256: "i1",     # int8
    512: "u2",     # uint16
    768: "u4",     # uint32
}

#: Declared label maps. Both are ASSUMED by this repository: they are written
#: here so a fixture can be read, and a caller must confirm them against the
#: release's own document before reading a real mask. The UPENN-GBM collection
#: is the convention the fixture uses.
UPENN_GBM_LABELS: Dict[str, int] = {"NET": 1, "SNFH": 2, "ET": 3, "RC": 4}
UCSF_PDGM_LABELS: Dict[str, int] = {"non_enhancing": 1, "edema": 2, "enhancing": 3, "necrotic_core": 4}


@dataclass(frozen=True)
class NiftiHeader:
    path: str
    shape: Tuple[int, ...]
    spacing_mm: Tuple[float, ...]
    datatype: int
    bitpix: int
    vox_offset: int
    endian: str
    magic: str


@dataclass(frozen=True)
class MaskGeometry:
    """One mask as read, with every reason the geometry is or is not usable."""

    header: NiftiHeader
    n_voxels: int
    mask_fraction: float
    label_counts: Tuple[Tuple[int, int], ...]
    problems: Tuple[str, ...] = ()

    @property
    def supported(self) -> bool:
        return not self.problems


def _read_bytes(path: str, offset: int, size: int) -> bytes:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as fh:
        fh.seek(offset)
        return fh.read(size)


def read_nifti_header(path: str) -> NiftiHeader:
    """Parse the NIfTI-1 header. Nothing is defaulted beyond the spec's own 352.

    A file whose ``sizeof_hdr`` is the byte-swapped 348 is read big-endian and
    recorded as such; any other value is refused, because a header that cannot
    state its own size is not a header this adapter may trust.
    """
    raw = _read_bytes(path, 0, 352)
    if len(raw) < 348:
        raise ValueError(f"{path}: {len(raw)} bytes is shorter than a NIfTI-1 header (348)")
    sizeof_hdr = struct.unpack_from("<i", raw, 0)[0]
    endian = "<"
    if sizeof_hdr == 1543569408:  # 348 byte-swapped: a big-endian file
        endian = ">"
        sizeof_hdr = struct.unpack_from(">i", raw, 0)[0]
    if sizeof_hdr != 348:
        raise ValueError(f"{path}: sizeof_hdr={sizeof_hdr}, not 348")
    magic = raw[344:348]
    if magic not in (b"n+1\x00", b"ni1\x00"):
        raise ValueError(f"{path}: magic {magic!r} is not a NIfTI-1 magic ('n+1\\0' or 'ni1\\0')")
    dim = struct.unpack_from(f"{endian}8h", raw, 40)
    ndim = int(dim[0])
    if not 1 <= ndim <= 7:
        raise ValueError(f"{path}: dim[0]={ndim} is not a NIfTI-1 dimensionality (1..7)")
    shape = tuple(int(v) for v in dim[1:1 + ndim])
    datatype = int(struct.unpack_from(f"{endian}h", raw, 70)[0])
    bitpix = int(struct.unpack_from(f"{endian}h", raw, 72)[0])
    pixdim = struct.unpack_from(f"{endian}8f", raw, 76)
    vox_offset = int(struct.unpack_from(f"{endian}f", raw, 108)[0])
    return NiftiHeader(
        path=str(path),
        shape=shape,
        spacing_mm=tuple(float(v) for v in pixdim[1:1 + ndim]),
        datatype=datatype,
        bitpix=bitpix,
        vox_offset=vox_offset,
        endian=endian,
        magic=magic.decode("latin-1"),
    )


def read_nifti_data(path: str) -> Tuple[NiftiHeader, np.ndarray]:
    """Read the header and the voxel block. A short block is refused, not padded."""
    header = read_nifti_header(path)
    code = NIFTI_DTYPES.get(header.datatype)
    if code is None:
        raise ValueError(
            f"{path}: datatype {header.datatype} is not in NIFTI_DTYPES; a mask read as "
            f"the wrong type fabricates labels"
        )
    dtype = np.dtype(header.endian + code)
    count = int(np.prod(header.shape))
    offset = header.vox_offset if header.vox_offset >= 348 else 352
    buf = _read_bytes(path, offset, count * dtype.itemsize)
    if len(buf) < count * dtype.itemsize:
        raise ValueError(
            f"{path}: voxel block is {len(buf)} bytes, header declares "
            f"{count * dtype.itemsize} ({count} voxels x {dtype.itemsize})"
        )
    return header, np.frombuffer(buf, dtype=dtype, count=count).copy().reshape(header.shape)


def validate_mask(path: str, labels: Optional[Mapping[str, int]] = None) -> MaskGeometry:
    """Validate one NIfTI segmentation mask for 3D voxel initialization.

    Every failure is a named problem, and a mask with any problem is not
    supported. Nothing is repaired: a spacing of 0 is reported rather than
    replaced with 1 mm, and an out-of-map label is reported rather than
    relabelled.
    """
    header, array = read_nifti_data(path)
    problems: List[str] = []
    if array.ndim != 3:
        problems.append(f"ndim={array.ndim}; a segmentation mask must be 3D")
    if array.size == 0 or any(d <= 0 for d in array.shape):
        problems.append(f"shape={array.shape} is empty")
    if len(header.spacing_mm) != array.ndim:
        problems.append(f"pixdim has {len(header.spacing_mm)} values for an {array.ndim}D mask")
    elif any((not math.isfinite(s)) or s <= 0.0 for s in header.spacing_mm):
        problems.append(f"spacing_mm={header.spacing_mm} is not finite and positive")
    if array.dtype.kind == "f":
        if not np.all(np.isfinite(array)):
            problems.append("voxel data contains non-finite values")
        if not np.allclose(array, np.rint(array)):
            problems.append("voxel data is floating point and not integral; a label map must be integers")
    values = np.rint(array).astype(np.int64)
    if values.size and int(values.min()) < 0:
        problems.append(f"label {int(values.min())} is negative")
    uniq, counts = np.unique(values, return_counts=True)
    observed = {int(v) for v in uniq if int(v) != 0}
    if labels is not None:
        allowed = set(int(v) for v in labels.values())
        extra = sorted(observed - allowed)
        if extra:
            problems.append(
                f"labels {extra} are not in the declared map {sorted(allowed)}; the label map "
                f"is confirmed by the caller, not guessed here"
            )
    foreground = int(counts[uniq != 0].sum()) if counts.size else 0
    total = int(values.size)
    if total and foreground == 0:
        problems.append("no foreground voxels: every voxel is background")
    if total and foreground == total:
        problems.append("every voxel is foreground: there is no background class")
    return MaskGeometry(
        header=header,
        n_voxels=total,
        mask_fraction=(foreground / total) if total else 0.0,
        label_counts=tuple((int(v), int(c)) for v, c in zip(uniq, counts)),
        problems=tuple(problems),
    )


def initial_voxel_state(
    geometry: MaskGeometry, labels: Optional[Mapping[str, int]] = None
) -> Dict[str, float]:
    """Initial compartment fractions for a 3D voxel state. Deterministic.

    These are voxel proportions of the mask grid, not cell counts, not clone
    fractions and not a patient's tumour composition. The state is what the
    engine would be initialized with; it is not a measurement.
    """
    names = {int(v): str(k) for k, v in (labels or {}).items()}
    total = geometry.n_voxels
    state: Dict[str, float] = {"background": 0.0}
    if not total:
        return state
    for value, count in geometry.label_counts:
        key = "background" if value == 0 else names.get(value, f"label_{value}")
        state[key] = count / total
    return state


# ===========================================================================
# 2. GLASS paired longitudinal VAF tables
# ===========================================================================

_GLASS_ALIASES: Dict[str, Tuple[str, ...]] = {
    "sample_id": ("sample_id", "specimen_id", "sample", "tumor_sample_barcode"),
    "patient_id": ("patient_id", "patient", "case_id"),
    "gene": ("gene", "gene_symbol", "hugo_symbol"),
    "protein_change": ("protein_change", "protein", "amino_acid_change", "mutation"),
    "alt": ("tumorAltCount", "alt_reads", "t_alt_count", "altcount", "alt"),
    "ref": ("tumorRefCount", "ref_reads", "t_ref_count", "refcount", "ref"),
    "vaf": ("vaf", "allele_fraction", "af", "tumor_vaf"),
}


@dataclass(frozen=True)
class GlassVafRow:
    patient_id: str
    sample_id: str
    gene: str
    protein_change: str
    timepoint: str          # "Primary" or "Recurrence", from timepoint_of
    order: int               # 0 for Primary, N for R<N>
    alt: int
    ref: int
    vaf: float               # computed from counts, never accepted as declared

    @property
    def depth(self) -> int:
        return self.alt + self.ref


@dataclass
class GlassCohort:
    path: str
    rows: List[GlassVafRow] = field(default_factory=list)
    dropped: Dict[str, int] = field(default_factory=Counter)
    notes: List[str] = field(default_factory=list)
    n_table_rows: int = 0

    @property
    def n(self) -> int:
        return len(self.rows)


@dataclass
class PairingSummary:
    pairs: List[Tuple[GlassVafRow, GlassVafRow]] = field(default_factory=list)
    no_primary: int = 0
    no_recurrence: int = 0
    multiple_primary: int = 0
    notes: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class EnkfBenchmark:
    n_pairs: int
    n_patients: int
    mean_abs_error: float
    persistence_abs_error: float
    improvement: float
    convergence_delta: float
    min_prior_depth: int
    details: Tuple[Dict[str, object], ...] = ()
    walls: Tuple[str, ...] = ()


def _norm_header(fieldnames: Optional[Sequence[str]]) -> Dict[str, str]:
    found: Dict[str, str] = {}
    for name in fieldnames or ():
        found.setdefault(name.strip().lower(), name)
    return found


def _pick(header: Mapping[str, str], key: str) -> Optional[str]:
    for alias in _GLASS_ALIASES[key]:
        actual = header.get(alias.lower())
        if actual is not None:
            return actual
    return None


def _int(value: Optional[str]) -> Optional[int]:
    if value is None or not str(value).strip():
        return None
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    if not math.isfinite(number) or number < 0 or abs(number - round(number)) > 1e-6:
        return None
    return int(round(number))


def _float(value: Optional[str]) -> Optional[float]:
    if value is None or not str(value).strip():
        return None
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _suffix_order(sample_id: str) -> Optional[int]:
    """The draw order implied by the release's sample-id suffix.

    ``TP`` is the primary (0); ``R<N>`` is recurrence N. This is the same
    grammar ``danon.evolution_forecast.timepoint_of`` applies, and the test
    asserts the two agree across the fixture, so the definitions cannot drift.
    """
    suffix = sample_id.rsplit("-", 1)[-1].upper()
    if suffix == "TP":
        return 0
    if len(suffix) >= 2 and suffix[0] == "R" and suffix[1:].isdigit():
        return int(suffix[1:])
    return None


def read_glass_vaf(path: str) -> GlassCohort:
    """Read a GLASS paired mutation table. Nothing is imputed.

    A row carrying a declared ``vaf`` without read counts is DROPPED and
    counted: an allele fraction that was not computed from reads is not a
    measurement, and ``danon/variants.py`` refuses exactly that.
    """
    cohort = GlassCohort(path=str(path))
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = _norm_header(reader.fieldnames)
        sample_col = _pick(header, "sample_id")
        patient_col = _pick(header, "patient_id")
        gene_col = _pick(header, "gene")
        protein_col = _pick(header, "protein_change")
        alt_col = _pick(header, "alt")
        ref_col = _pick(header, "ref")
        vaf_col = _pick(header, "vaf")
        if sample_col is None or gene_col is None or alt_col is None or ref_col is None:
            raise ValueError(
                f"{path}: required columns are sample_id, gene and both read counts; "
                f"found {sorted(header)}"
            )
        for record in reader:
            cohort.n_table_rows += 1
            sample_id = (record.get(sample_col) or "").strip()
            patient_id = (record.get(patient_col) or "").strip() if patient_col else ""
            gene = (record.get(gene_col) or "").strip()
            protein = (record.get(protein_col) or "").strip() if protein_col else ""
            if not sample_id or not gene or not patient_id:
                cohort.dropped["missing_key"] += 1
                continue
            alt = _int(record.get(alt_col))
            ref = _int(record.get(ref_col))
            declared = _float(record.get(vaf_col)) if vaf_col else None
            if alt is None or ref is None:
                if declared is not None:
                    cohort.dropped["declared_vaf_without_counts"] += 1
                else:
                    cohort.dropped["missing_read_counts"] += 1
                continue
            depth = alt + ref
            if depth <= 0:
                cohort.dropped["invalid_read_counts"] += 1
                continue
            vaf = alt / depth
            if declared is not None and abs(declared - vaf) > 0.02:
                cohort.dropped["vaf_counts_disagree"] += 1
                continue
            timepoint = timepoint_of(sample_id)
            order = _suffix_order(sample_id)
            if timepoint == "Unlabelled" or order is None:
                cohort.dropped["unlabelled_timepoint"] += 1
                continue
            cohort.rows.append(
                GlassVafRow(
                    patient_id=patient_id,
                    sample_id=sample_id,
                    gene=gene,
                    protein_change=protein,
                    timepoint=timepoint,
                    order=order,
                    alt=alt,
                    ref=ref,
                    vaf=vaf,
                )
            )
    cohort.notes.append(
        f"{cohort.n_table_rows} table rows; {cohort.n} usable; "
        f"{len(cohort.dropped)} drop reasons"
    )
    for reason, count in sorted(cohort.dropped.items()):
        cohort.notes.append(f"dropped {reason}: {count}")
    return cohort


def primary_recurrence_pairs(cohort: GlassCohort) -> PairingSummary:
    """Pair one primary with the earliest recurrence per patient.

    A patient with zero primaries, zero recurrences or more than one primary is
    counted and left unpaired: choosing a primary would be an imputation.
    """
    summary = PairingSummary()
    by_patient: Dict[str, List[GlassVafRow]] = defaultdict(list)
    for row in cohort.rows:
        by_patient[row.patient_id].append(row)
    for patient_id in sorted(by_patient):
        rows = by_patient[patient_id]
        primaries = [r for r in rows if r.timepoint == "Primary"]
        recurrences = [r for r in rows if r.timepoint == "Recurrence"]
        if not primaries:
            summary.no_primary += 1
            continue
        if len(primaries) > 1:
            summary.multiple_primary += 1
            continue
        if not recurrences:
            summary.no_recurrence += 1
            continue
        recurrences.sort(key=lambda r: r.order)
        summary.pairs.append((primaries[0], recurrences[0]))
    summary.notes.append(
        f"{len(summary.pairs)} paired patients; {summary.no_primary} without a primary, "
        f"{summary.no_recurrence} without a recurrence, {summary.multiple_primary} with "
        f"more than one primary"
    )
    return summary


def _beta_ensemble(mean: float, depth: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Beta posterior of an allele fraction under a flat prior and a binomial read count.

    ``mean`` is the measured allele fraction and ``depth`` the measured read
    depth, so the spread is sampling noise -- not a biological ensemble.
    """
    mean = min(max(mean, 1e-6), 1.0 - 1e-6)
    concentration = max(float(depth) - 1.0, 2.0)
    alpha = max(mean * concentration, 0.05)
    beta = max((1.0 - mean) * concentration, 0.05)
    return rng.beta(alpha, beta, size=size)


def _enkf_errors(pairs: Sequence[Tuple[GlassVafRow, GlassVafRow]], ensemble_size: int, seed: int):
    rng = np.random.default_rng(seed)
    errors: List[float] = []
    persistence: List[float] = []
    min_depth = 10 ** 9
    for primary, recurrence in pairs:
        prior = _beta_ensemble(primary.vaf, primary.depth, ensemble_size, rng)
        observation_variance = recurrence.vaf * (1.0 - recurrence.vaf) / max(recurrence.depth, 1)
        observed = np.clip(
            recurrence.vaf + rng.normal(0.0, math.sqrt(max(observation_variance, 1e-12)), ensemble_size),
            0.0, 1.0,
        )
        prior_variance = float(np.var(prior, ddof=1))
        gain = prior_variance / (prior_variance + max(observation_variance, 1e-12))
        analysis = np.clip(prior + gain * (observed - prior), 0.0, 1.0)
        errors.append(abs(float(np.mean(analysis)) - recurrence.vaf))
        persistence.append(abs(primary.vaf - recurrence.vaf))
        min_depth = min(min_depth, primary.depth, recurrence.depth)
    return errors, persistence, min_depth


def enkf_update_benchmark(
    cohort: GlassCohort, *, ensemble_size: int = 128, seed: int = 0
) -> EnkfBenchmark:
    """Read-depth EnKF update of each primary allele fraction at its recurrence.

    The update is a shrinkage estimate: the primary's measured allele fraction
    plus a Kalman gain against the recurrence's read-depth-shaped observation.
    Its error is reported beside persistence (assume the fraction does not
    move). A positive ``improvement`` is a sampling-noise calibration, not
    evidence that the tumour evolved in an observable way.
    """
    summary = primary_recurrence_pairs(cohort)
    pairs = summary.pairs
    walls: List[str] = [
        "the prior ensemble is the Beta posterior of the allele fraction under a flat "
        "prior and a binomial read count: it is sampling noise, not a biological ensemble",
        "the improvement over persistence is a shrinkage calibration of one measured "
        "allele fraction; it is not evidence that the tumour evolved in an observable way",
        "the update uses no treatment, no time axis and no clone model; danon/oncotwin.py "
        "refuses a per-patient mechanism prediction for the same reason",
    ]
    if not pairs:
        return EnkfBenchmark(
            n_pairs=0,
            n_patients=0,
            mean_abs_error=float("nan"),
            persistence_abs_error=float("nan"),
            improvement=float("nan"),
            convergence_delta=float("nan"),
            min_prior_depth=0,
            details=(),
            walls=tuple(walls + [f"no paired patient: {summary.notes[0]}"]),
        )
    errors, persistence, min_depth = _enkf_errors(pairs, ensemble_size, seed)
    small_errors, _, _ = _enkf_errors(pairs, 32, seed)
    large_errors, _, _ = _enkf_errors(pairs, 256, seed)
    mean_error = float(np.mean(errors))
    mean_persistence = float(np.mean(persistence))
    convergence = abs(float(np.mean(large_errors)) - float(np.mean(small_errors)))
    if min_depth < 10:
        walls = walls + [
            f"at least one paired read depth is {min_depth}: a depth that low makes the "
            f"prior width dominate the update, and the tracking error is mostly sampling noise"
        ]
    details = tuple(
        {
            "patient_id": primary.patient_id,
            "gene": primary.gene,
            "primary_order": primary.order,
            "recurrence_order": recurrence.order,
            "primary_vaf": round(primary.vaf, 6),
            "recurrence_vaf": round(recurrence.vaf, 6),
            "update_abs_error": round(error, 6),
            "persistence_abs_error": round(base, 6),
        }
        for (primary, recurrence), error, base in zip(pairs, errors, persistence)
    )
    return EnkfBenchmark(
        n_pairs=len(pairs),
        n_patients=len(pairs),
        mean_abs_error=round(mean_error, 6),
        persistence_abs_error=round(mean_persistence, 6),
        improvement=round(mean_persistence - mean_error, 6),
        convergence_delta=round(convergence, 6),
        min_prior_depth=int(min_depth),
        details=details,
        walls=tuple(walls),
    )


# ===========================================================================
# 3. Spatial transcriptomic spot / cluster tables
# ===========================================================================

_SPOT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "spot_id": ("spot_id", "barcode", "spot"),
    "x": ("x", "x_coord", "xcoord", "pxl_col_in_fullres"),
    "y": ("y", "y_coord", "ycoord", "pxl_row_in_fullres"),
    "cluster": ("cluster", "cluster_id", "domain", "label"),
    "compartment": ("compartment", "compartment_label", "region"),
}
_COUNT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "spot_id": ("spot_id", "barcode", "spot"),
    "gene": ("gene", "gene_symbol", "hugo_symbol"),
    "count": ("count", "counts", "expression", "umi"),
}


@dataclass(frozen=True)
class SpatialSpot:
    spot_id: str
    x: float
    y: float
    cluster: str
    compartment: Optional[str]


@dataclass
class SpatialTable:
    path: str
    spots: List[SpatialSpot] = field(default_factory=list)
    dropped: Dict[str, int] = field(default_factory=Counter)
    notes: List[str] = field(default_factory=list)
    n_table_rows: int = 0


def _pick_from(header: Mapping[str, str], aliases: Sequence[str]) -> Optional[str]:
    for alias in aliases:
        actual = header.get(alias.lower())
        if actual is not None:
            return actual
    return None


def read_spots(path: str) -> SpatialTable:
    """Read Visium-format spot coordinates and clusters.

    A spot with a non-finite coordinate or an empty cluster is dropped and
    counted; it is never placed at the origin or assigned a cluster.
    """
    table = SpatialTable(path=str(path))
    seen = set()
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = _norm_header(reader.fieldnames)
        id_col = _pick_from(header, _SPOT_ALIASES["spot_id"])
        x_col = _pick_from(header, _SPOT_ALIASES["x"])
        y_col = _pick_from(header, _SPOT_ALIASES["y"])
        cluster_col = _pick_from(header, _SPOT_ALIASES["cluster"])
        compartment_col = _pick_from(header, _SPOT_ALIASES["compartment"])
        if None in (id_col, x_col, y_col, cluster_col):
            raise ValueError(
                f"{path}: required columns are spot_id, x, y, cluster; found {sorted(header)}"
            )
        for record in reader:
            table.n_table_rows += 1
            spot_id = (record.get(id_col) or "").strip()  # type: ignore[arg-type]
            x = _float(record.get(x_col))  # type: ignore[arg-type]
            y = _float(record.get(y_col))  # type: ignore[arg-type]
            cluster = (record.get(cluster_col) or "").strip()  # type: ignore[arg-type]
            compartment = (
                (record.get(compartment_col) or "").strip().lower() if compartment_col else None
            )
            if not spot_id or cluster == "":
                table.dropped["missing_key"] += 1
                continue
            if spot_id in seen:
                table.dropped["duplicate_spot_id"] += 1
                continue
            if x is None or y is None:
                table.dropped["non_finite_coordinate"] += 1
                continue
            seen.add(spot_id)
            table.spots.append(
                SpatialSpot(
                    spot_id=spot_id,
                    x=x,
                    y=y,
                    cluster=cluster,
                    compartment=compartment if compartment else None,
                )
            )
    table.notes.append(f"{table.n_table_rows} table rows; {len(table.spots)} usable")
    for reason, count in sorted(table.dropped.items()):
        table.notes.append(f"dropped {reason}: {count}")
    return table


def read_counts(path: str, spots: SpatialTable) -> Dict[str, Dict[str, int]]:
    """Read spot x gene counts. Duplicate (spot, gene) pairs are summed, counted.

    An unknown spot id is dropped: joining it to a guessed coordinate would
    fabricate a spatial location.
    """
    known = {s.spot_id for s in spots.spots}
    counts: Dict[str, Dict[str, int]] = defaultdict(dict)
    duplicates = 0
    unknown = 0
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = _norm_header(reader.fieldnames)
        id_col = _pick_from(header, _COUNT_ALIASES["spot_id"])
        gene_col = _pick_from(header, _COUNT_ALIASES["gene"])
        count_col = _pick_from(header, _COUNT_ALIASES["count"])
        if None in (id_col, gene_col, count_col):
            raise ValueError(
                f"{path}: required columns are spot_id, gene, count; found {sorted(header)}"
            )
        for record in reader:
            spot_id = (record.get(id_col) or "").strip()  # type: ignore[arg-type]
            gene = (record.get(gene_col) or "").strip()  # type: ignore[arg-type]
            value = _int(record.get(count_col))  # type: ignore[arg-type]
            if not spot_id or not gene or value is None:
                continue
            if spot_id not in known:
                unknown += 1
                continue
            if gene in counts[spot_id]:
                duplicates += 1
            counts[spot_id][gene] = counts[spot_id].get(gene, 0) + value
    spots.notes.append(
        f"counts: {len(counts)} spots; {duplicates} duplicate (spot, gene) pairs summed; "
        f"{unknown} rows for an unknown spot dropped"
    )
    return dict(counts)


def cluster_composition(spots: SpatialTable) -> Dict[str, float]:
    total = len(spots.spots)
    if not total:
        return {}
    counts: Dict[str, int] = Counter()
    for spot in spots.spots:
        counts[spot.cluster] += 1
    return {cluster: count / total for cluster, count in sorted(counts.items())}


def compartment_mapping(spots: SpatialTable) -> Dict[str, object]:
    """The cluster -> compartment table, only when the table declares it.

    When the table carries no compartment column the mapping is REFUSED: a
    cluster is a transcriptomic grouping, and guessing which one is tumour
    would invent the biology. When it does carry one, the label is still
    DECLARED by the table rather than measured from expression, and the
    report says so.
    """
    if not spots.spots:
        return {"refused": True, "reason": "no spots"}
    if any(spot.compartment is None for spot in spots.spots):
        return {
            "refused": True,
            "reason": (
                "the spot table carries no compartment column: a cluster is a "
                "transcriptomic grouping, and inferring which cluster is tumour "
                "would invent the biology rather than measure it"
            ),
        }
    per_cluster: Dict[str, Dict[str, int]] = defaultdict(dict)
    for spot in spots.spots:
        per_cluster[spot.cluster][spot.compartment] = (  # type: ignore[index]
            per_cluster[spot.cluster].get(spot.compartment, 0) + 1
        )
    clusters: Dict[str, Dict[str, object]] = {}
    for cluster, counts in sorted(per_cluster.items()):
        total = sum(counts.values())
        compartment, count = max(counts.items(), key=lambda kv: kv[1])
        clusters[cluster] = {
            "compartment": compartment,
            "dominant_fraction": round(count / total, 6),
            "n": total,
        }
    return {
        "refused": False,
        "assumed_mapping": True,
        "clusters": clusters,
        "note": (
            "the compartment labels are declared in the spot table and are not "
            "derived from expression; this mapping is a schema contract, not a "
            "biological validation"
        ),
    }


# ===========================================================================
# 4. Public GBM drug-response dose-viability tables
# ===========================================================================

_DRUG_ALIASES: Dict[str, Tuple[str, ...]] = {
    "drug": ("drug", "drug_name", "compound"),
    "model_id": ("model_id", "model", "cell_line", "sample_id"),
    "dose": ("dose_uM", "dose_um", "dose", "concentration", "concentration_um"),
    "viability": ("viability", "viability_fraction", "fraction_viable", "response"),
    "replicate": ("replicate", "rep", "replicate_id"),
}


@dataclass(frozen=True)
class DrugPoint:
    drug: str
    model_id: str
    dose_uM: float
    viability: float
    replicate: int


@dataclass
class DrugDataset:
    path: str
    points: List[DrugPoint] = field(default_factory=list)
    dropped: Dict[str, int] = field(default_factory=Counter)
    notes: List[str] = field(default_factory=list)
    n_table_rows: int = 0

    def drugs(self) -> List[str]:
        return sorted({p.drug for p in self.points})


@dataclass(frozen=True)
class HillFit:
    drug: str
    ec50_uM: float
    hill: float
    top: float
    floor: float
    rms: float
    n: int
    min_dose_uM: float
    max_dose_uM: float
    kill_fraction: float
    ec50_bracketed: bool
    ec50_extrapolated: bool
    walls: Tuple[str, ...] = ()


def read_dose_viability(path: str) -> DrugDataset:
    """Read a dose-viability table. Invalid rows are dropped and counted."""
    dataset = DrugDataset(path=str(path))
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = _norm_header(reader.fieldnames)
        drug_col = _pick_from(header, _DRUG_ALIASES["drug"])
        model_col = _pick_from(header, _DRUG_ALIASES["model_id"])
        dose_col = _pick_from(header, _DRUG_ALIASES["dose"])
        viability_col = _pick_from(header, _DRUG_ALIASES["viability"])
        replicate_col = _pick_from(header, _DRUG_ALIASES["replicate"])
        if None in (drug_col, dose_col, viability_col):
            raise ValueError(
                f"{path}: required columns are drug, dose and viability; found {sorted(header)}"
            )
        for record in reader:
            dataset.n_table_rows += 1
            drug = (record.get(drug_col) or "").strip()  # type: ignore[arg-type]
            model_id = (record.get(model_col) or "unknown").strip() if model_col else "unknown"
            dose = _float(record.get(dose_col))  # type: ignore[arg-type]
            viability = _float(record.get(viability_col))  # type: ignore[arg-type]
            replicate = _int(record.get(replicate_col)) if replicate_col else None  # type: ignore[arg-type]
            if not drug:
                dataset.dropped["missing_drug"] += 1
                continue
            if dose is None or dose <= 0.0:
                dataset.dropped["invalid_dose"] += 1
                continue
            if viability is None or not 0.0 <= viability <= 1.0:
                dataset.dropped["invalid_viability"] += 1
                continue
            dataset.points.append(
                DrugPoint(
                    drug=drug,
                    model_id=model_id or "unknown",
                    dose_uM=dose,
                    viability=viability,
                    replicate=replicate if replicate is not None else 0,
                )
            )
    dataset.notes.append(f"{dataset.n_table_rows} table rows; {len(dataset.points)} usable")
    for reason, count in sorted(dataset.dropped.items()):
        dataset.notes.append(f"dropped {reason}: {count}")
    return dataset


def fit_hill(drug: str, points: Sequence[DrugPoint]) -> Optional[HillFit]:
    """Fit viability = floor + (top - floor) / (1 + (dose/ec50)^hill).

    The grid is deterministic and bounded; no optimiser state is involved.
    ``ec50_bracketed`` requires the fitted EC50 to lie inside the tested range
    AND the tested range to cross at least a quarter of the kill, because a
    flat curve can put the EC50 anywhere without the data identifying it.
    """
    if not points:
        return None
    doses = np.array([p.dose_uM for p in points], dtype=float)
    values = np.clip(np.array([p.viability for p in points], dtype=float), 0.0, 1.0)
    distinct = np.unique(doses)
    if distinct.size < 3:
        return None
    min_dose, max_dose = float(distinct.min()), float(distinct.max())
    low = max(min_dose / 10.0, 1e-6)
    high = max(max_dose * 10.0, low * 10.0)
    best: Optional[Tuple[float, float, float, float, float]] = None
    for ec50 in np.geomspace(low, high, 48):
        for hill in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            basis = 1.0 / (1.0 + (doses / ec50) ** hill)
            design = np.column_stack([np.ones_like(basis), basis])
            coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
            floor = float(min(max(coefficients[0], 0.0), 1.0))
            slope = float(coefficients[1])
            top = float(min(max(floor + slope, 0.0), 1.0))
            if top < floor:
                top = floor
            predicted = np.clip(floor + (top - floor) * basis, 0.0, 1.0)
            sse = float(np.mean((predicted - values) ** 2))
            if best is None or sse < best[0] - 1e-15:
                best = (sse, float(ec50), float(hill), floor, top)
    if best is None:
        return None
    sse, ec50, hill, floor, top = best
    kill_fraction = float(top - float(values.min()))
    in_range = min_dose <= ec50 <= max_dose
    bracketed = bool(in_range and kill_fraction >= 0.25)
    walls: List[str] = []
    if not in_range:
        walls.append(
            f"the fitted EC50 ({ec50:.3g} uM) is outside the tested range "
            f"[{min_dose:.3g}, {max_dose:.3g}] uM: the fit is an extrapolation, and a "
            f"kill rate read from it is an upper bound, not a calibration"
        )
    if kill_fraction < 0.25:
        walls.append(
            f"the tested range kills only {kill_fraction:.1%} of viability: the EC50 is not "
            f"identified by this table, and a bracketed EC50 would be an artifact of the grid"
        )
    return HillFit(
        drug=drug,
        ec50_uM=round(ec50, 6),
        hill=hill,
        top=round(top, 6),
        floor=round(floor, 6),
        rms=round(math.sqrt(max(sse, 0.0)), 6),
        n=int(values.size),
        min_dose_uM=round(min_dose, 6),
        max_dose_uM=round(max_dose, 6),
        kill_fraction=round(kill_fraction, 6),
        ec50_bracketed=bracketed,
        ec50_extrapolated=not bracketed,
        walls=tuple(walls),
    )


def fit_dataset(dataset: DrugDataset) -> Tuple[List[HillFit], List[str]]:
    """Fit every drug with at least three distinct doses; refuse the rest."""
    fits: List[HillFit] = []
    refused: List[str] = []
    by_drug: Dict[str, List[DrugPoint]] = defaultdict(list)
    for point in dataset.points:
        by_drug[point.drug].append(point)
    for drug in sorted(by_drug):
        points = by_drug[drug]
        fit = fit_hill(drug, points)
        if fit is None:
            refused.append(
                f"'{drug}': fewer than three distinct doses or no points; a Hill curve "
                f"cannot be identified from this table"
            )
            continue
        fits.append(fit)
    return fits, refused


def in_vitro_kill_rate(drug: str, points: Sequence[DrugPoint]) -> Dict[str, object]:
    """A linear/exponential in-vitro kill rate at the highest tested dose.

    It is an in-vitro viability slope per micromolar, with its unit stated. It
    is NOT written into ``danon/pkpd.py``: that module's PK constants are
    label-anchored (Cmax, CL, t1/2), and an in-vitro viability slope has no
    identified conversion to a plasma exposure.
    """
    if not points:
        raise ValueError("no points")
    max_dose = max(p.dose_uM for p in points)
    min_viability = min(p.viability for p in points)
    return {
        "drug": drug,
        "max_tested_dose_uM": max_dose,
        "min_observed_viability": round(min_viability, 6),
        "kill_fraction_at_max_dose": round(1.0 - min_viability, 6),
        "kill_rate_per_uM": round(-math.log(max(min_viability, 1e-12)) / max_dose, 8),
        "unit": "1/uM",
        "basis": "exponential reduction of in-vitro viability across the tested dose range",
        "transferred_to_pkpd": False,
        "why_not_transferred": (
            "danon/pkpd.py's PK constants are label-anchored (oral Cmax 7.5 mcg/mL at "
            "150 mg/m2, CL 5.5 L/h/m2, t1/2 1.8 h); an in-vitro viability slope has no "
            "identified conversion to a plasma exposure, so this rate is reported beside "
            "pkpd.py and never written into it"
        ),
    }


def combination_ranking_status(dataset: DrugDataset) -> Dict[str, object]:
    """Refuse a combination ranking that single-agent data cannot identify.

    Synergy (Bliss, HSA, Loewe) is defined on combination dose-response
    measurements on the same model. A ranking derived from single-agent tables
    would be an interaction model asserted rather than measured, and a "top-5
    schedule" is a dosing protocol, not a benchmark result.
    """
    drugs = dataset.drugs()
    if len(drugs) < 2:
        reason = "fewer than two drugs in the table: no combination can be formed"
    else:
        reason = (
            "single-agent dose-viability data cannot identify a combination effect: "
            "synergy needs combination dose-response measurements on the same model, "
            "and a ranking derived from single agents would assert an interaction "
            "model rather than measure one"
        )
    return {
        "status": "REFUSED_NO_COMBINATION_DATA",
        "drugs": drugs,
        "reason": reason,
        "what_is_recorded_instead": "per-drug Hill fits, EC50 bracket and residuals",
        "wetlab_candidates_csv": {
            "path": "outputs/wetlab_candidates.csv",
            "status": "NOT_WRITTEN",
            "reason": (
                "a top-5 combination schedule is a dosing protocol for an experimental "
                "system; this suite records hypotheses, not protocols"
            ),
        },
    }
