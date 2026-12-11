#!/usr/bin/env python3
"""Fail when the live claim audit and the published claims artifacts disagree.

Publication gate:
  * every live claim must pass;
  * the canonical and frontend-mirrored artifacts must be byte-identical;
  * their per-claim supported flags and counts must equal the live audit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CANONICAL = ROOT / "outputs_real" / "app_artifacts" / "claims.json"
MIRROR = ROOT / "frontend" / "public" / "artifacts" / "claims.json"


def main() -> int:
    from danon.claims import audit_claims
    from danon.audit.boundary import check_no_actuator_boundary

    boundary = check_no_actuator_boundary(ROOT)
    if not boundary.supported:
        print("NO_ACTUATOR_BOUNDARY_FAILED", boundary.detail, flush=True)
        for problem in boundary.problems:
            print(f"  {problem}", flush=True)
        return 1

    live = audit_claims()
    failed = [(a.claim.id, a.detail) for a in live if not a.supported]
    if failed:
        print("LIVE_CLAIMS_FAILED", len(failed), flush=True)
        for claim_id, detail in failed:
            print(f"  {claim_id}: {detail}", flush=True)
        return 1

    canonical_bytes = CANONICAL.read_bytes()
    mirror_bytes = MIRROR.read_bytes()
    if canonical_bytes != mirror_bytes:
        print("CLAIMS_ARTIFACTS_NOT_IDENTICAL", flush=True)
        return 1

    data = json.loads(canonical_bytes)["data"]
    expected = {a.claim.id: bool(a.supported) for a in live}
    published = {row["id"]: bool(row["supported"]) for row in data["claims"]}
    if published != expected:
        print("CLAIMS_ARTIFACT_DISAGREES_WITH_LIVE_AUDIT", flush=True)
        print("published-only:", sorted(set(published) - set(expected)), flush=True)
        print("live-only:", sorted(set(expected) - set(published)), flush=True)
        for claim_id in sorted(set(expected) & set(published)):
            if expected[claim_id] != published[claim_id]:
                print(
                    f"  {claim_id}: live={expected[claim_id]} published={published[claim_id]}",
                    flush=True,
                )
        return 1
    if data["n_claims"] != len(live) or data["n_failed"] != 0:
        print(
            f"CLAIMS_ARTIFACT_COUNTS_BAD n_claims={data['n_claims']} "
            f"n_failed={data['n_failed']} live={len(live)}",
            flush=True,
        )
        return 1

    print(
        f"CLAIMS_INTEGRITY_OK claims={len(live)} failed=0 mirror_sha256="
        f"{__import__('hashlib').sha256(canonical_bytes).hexdigest()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
