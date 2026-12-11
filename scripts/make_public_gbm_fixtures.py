"""Write the synthetic public-GBM format fixtures and their SHA-256 manifest.

The fixtures are FORMAT MIMICS, not patient data. They are small, deterministic
and committed so CI can exercise the four adapters offline. Regenerating them
must not change a byte: the gzip member time is pinned to 0 and every CSV row
is written with an explicit newline.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "public_gbm"
NOTE = "synthetic format-mimic fixture; not patient data"


def _write_nifti(path: Path, data: np.ndarray, spacing_mm: Tuple[float, ...]) -> None:
    """A minimal little-endian NIfTI-1 single file, uint8 labels, 352-byte offset."""
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)                      # sizeof_hdr
    struct.pack_into("<8h", header, 40, 3, *data.shape, 1, 1, 1, 1)  # dim
    struct.pack_into("<h", header, 70, 2)                         # datatype: uint8
    struct.pack_into("<h", header, 72, 8)                         # bitpix
    struct.pack_into("<8f", header, 76, 1.0, *spacing_mm, 1.0, 1.0, 1.0, 1.0)  # pixdim
    struct.pack_into("<f", header, 108, 352.0)                    # vox_offset
    struct.pack_into("<h", header, 252, 0)                        # qform_code
    struct.pack_into("<h", header, 254, 1)                        # sform_code
    header[344:348] = b"n+1\x00"                                  # magic
    raw = bytes(header) + np.ascontiguousarray(data, dtype=np.uint8).tobytes()
    path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _upenn_mask() -> np.ndarray:
    mask = np.zeros((8, 8, 4), dtype=np.uint8)
    mask[1:7, 1:7, 1:3] = 2     # SNFH: edema halo
    mask[2:6, 2:6, 1:3] = 1     # NET: non-enhancing tumour
    mask[3:5, 3:5, 1:2] = 3     # ET: enhancing tumour
    mask[4, 4, 1] = 4            # RC: resection cavity
    return mask


def _ucsf_mask() -> np.ndarray:
    mask = np.zeros((6, 6, 3), dtype=np.uint8)
    mask[1:5, 1:5, 1] = 2        # edema
    mask[2:4, 2:4, 1] = 1        # non-enhancing
    mask[2:4, 2:4, 2] = 3        # enhancing
    mask[3, 3, 1] = 4             # necrotic core
    return mask


GLASS_ROWS: List[Tuple[str, str, str, str, object, object, object]] = [
    ("P01-TP", "P01", "EGFR", "p.L858R", 20, 80, ""),
    ("P01-R1", "P01", "EGFR", "p.L858R", 30, 70, ""),
    ("P02-TP", "P02", "TP53", "p.R175H", 10, 90, ""),
    ("P02-R1", "P02", "TP53", "p.R175H", 15, 85, ""),
    ("P02-R2", "P02", "TP53", "p.R175H", 40, 60, ""),
    ("P03-TP", "P03", "PTEN", "p.R130Q", 40, 60, ""),
    ("P04-R1", "P04", "NF1", "p.R1926X", 5, 95, ""),
    ("P05-TP", "P05", "RB1", "p.R455X", 60, 40, ""),
    ("P05-R1", "P05", "RB1", "p.R455X", 30, 70, ""),
    ("P06-TP", "P06", "PIK3CA", "p.H1047R", 5, 95, ""),
    ("P06-R1", "P06", "PIK3CA", "p.H1047R", 5, 95, ""),
    ("P07-TP", "P07", "BRAF", "p.V600E", "", "", 0.25),
    ("P08-TP", "P08", "IDH1", "p.R132H", 10, 90, ""),
]


def _write_spatial() -> Tuple[List[Tuple[object, ...]], List[Tuple[object, ...]]]:
    clusters = {
        0: ("C1", "tumor"),
        1: ("C1", "tumor"),
        2: ("C1", "tumor"),
        3: ("C2", "stroma"),
        4: ("C2", "stroma"),
        5: ("C3", "tumor"),
        6: ("C3", "tumor"),
        7: ("C4", "necrosis"),
    }
    spots: List[Tuple[object, ...]] = []
    counts: List[Tuple[object, ...]] = []
    genes = ["EGFR", "MKI67", "VIM", "SPARC", "PTPRC", "OLIG2"]
    for row in range(8):
        cluster, compartment = clusters[row]
        for col in range(5):
            spot_id = f"S{row}{col}"
            spots.append((spot_id, col, row, cluster, compartment))
            for gene_index, gene in enumerate(genes):
                value = (row * 7 + col * 13 + gene_index * 5) % 50
                counts.append((spot_id, gene, value))
    return spots, counts


def _write_drug() -> List[Tuple[object, ...]]:
    rows: List[Tuple[object, ...]] = []
    schedules = (
        ("temozolomide", [0.3, 1.0, 3.0, 8.0, 20.0, 60.0, 180.0, 300.0], 8.0, 1.3, 0.06, 0.96),
        ("everolimus", [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0], 0.8, 1.0, 0.05, 0.97),
    )
    for drug, doses, ec50, hill, floor, top in schedules:
        for replicate in (0, 1):
            for dose in doses:
                viability = floor + (top - floor) / (1.0 + (dose / ec50) ** hill)
                viability = min(max(viability, 0.0), 1.0)
                if replicate:
                    viability = min(max(viability + 0.004, 0.0), 1.0)
                rows.append((drug, "fixture-model", dose, round(viability, 4), replicate))
    return rows


def main() -> int:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    _write_nifti(FIXTURES / "upenn_gbm_mask.nii.gz", _upenn_mask(), (1.0, 1.0, 2.0))
    _write_nifti(FIXTURES / "ucsf_pdgm_mask.nii.gz", _ucsf_mask(), (1.0, 1.0, 1.5))
    _write_csv(
        FIXTURES / "glass_vaf_pairs.csv",
        ("sample_id", "patient_id", "gene", "protein_change", "tumorAltCount", "tumorRefCount", "vaf"),
        GLASS_ROWS,
    )
    spots, counts = _write_spatial()
    _write_csv(FIXTURES / "spatial_spots.csv", ("spot_id", "x", "y", "cluster", "compartment"), spots)
    _write_csv(FIXTURES / "spatial_counts.csv", ("spot_id", "gene", "count"), counts)
    _write_csv(
        FIXTURES / "drug_viability.csv",
        ("drug", "model_id", "dose_uM", "viability", "replicate"),
        _write_drug(),
    )

    files = {}
    for path in sorted(FIXTURES.iterdir()):
        if not path.is_file() or path.name == "fixtures_manifest.json":
            continue
        files[path.name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
            "note": NOTE,
        }
    manifest = {
        "suite": "public_gbm_multimodal_benchmark",
        "fixtures_version": 1,
        "note": NOTE,
        "generated_by": "scripts/make_public_gbm_fixtures.py",
        "files": files,
    }
    (FIXTURES / "fixtures_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(files)} fixtures under {FIXTURES}")
    for name, entry in files.items():
        print(f"  {name}: {entry['bytes']} bytes, sha256 {entry['sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
