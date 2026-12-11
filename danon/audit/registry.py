"""Load the declarative claim manifests under claims/*.yaml.

The manifests are the registry: a sentence a poster may carry, the tier behind it,
the check that substantiates it and the limit that keeps it honest. Loading is
strict on purpose -- a duplicate id, an unknown tier or a missing field is an
error, not a silently skipped row.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import yaml

from danon.audit.models import Claim
from danon.provenance import EvidenceStatus

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_DIR = ROOT / "claims"


def load_claims(directory: Optional[Path] = None) -> Tuple[Claim, ...]:
    directory = Path(directory) if directory is not None else MANIFEST_DIR
    rows: list[tuple[int, str, Optional[str], dict]] = []
    for path in sorted(directory.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if data.get("version") != 1:
            raise ValueError(f"{path.name}: unsupported manifest version {data.get('version')!r}")
        study = data.get("study")
        for index, row in enumerate(data.get("claims") or []):
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}: claim {index} is not a mapping")
            rows.append((int(row.get("order", len(rows))), path.name, study, row))

    rows.sort(key=lambda item: item[0])
    claims: list[Claim] = []
    seen: set[str] = set()
    for _order, filename, study, row in rows:
        claim_id = row.get("id")
        if not claim_id:
            raise ValueError(f"{filename}: claim without an id")
        if claim_id in seen:
            raise ValueError(f"{filename}: duplicate claim id {claim_id!r}")
        seen.add(claim_id)
        try:
            tier = EvidenceStatus[row["tier"]]
        except KeyError as exc:
            raise ValueError(f"{filename}: {claim_id} has tier {row.get('tier')!r}") from exc
        for field in ("sentence", "substantiated_by", "check", "limit"):
            if not row.get(field):
                raise ValueError(f"{filename}: {claim_id} has no {field}")
        claims.append(
            Claim(
                id=claim_id,
                sentence=row["sentence"],
                tier=tier,
                substantiated_by=row["substantiated_by"],
                check=row["check"],
                limit=row["limit"],
                study=row.get("study") or study or "tumour_twin",
            )
        )
    if not claims:
        raise ValueError(f"{directory}: no claim manifests found")
    return tuple(claims)


CLAIMS = load_claims()
