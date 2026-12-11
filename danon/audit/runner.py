"""Lightweight rule runner over the declarative claim registry.

It executes the named checks, reports a check that cannot run as a failure, and
renders the table. It contains no claim sentences and no check bodies.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from danon.audit.models import CheckResult, Claim, ClaimAudit
from danon.provenance import EvidenceStatus


def audit_claims(
    claims: Tuple[Claim, ...],
    checks: Dict[str, Callable[[], CheckResult]],
) -> List[ClaimAudit]:
    """Run every claim's check against the repository as it is right now."""
    out: List[ClaimAudit] = []
    for claim in claims:
        fn = checks.get(claim.check)
        if fn is None:
            out.append(ClaimAudit(claim, False, f"unknown check {claim.check!r}"))
            continue
        try:
            res = fn()
        except Exception as exc:  # a check that cannot run has not passed
            out.append(ClaimAudit(claim, False, f"check raised: {exc}"))
            continue
        out.append(ClaimAudit(claim, bool(res.supported), res.detail))
    return out


def render_claims_markdown(audits: Optional[List[ClaimAudit]] = None) -> str:
    """A poster-ready table. Failed checks are printed, not dropped."""
    audits = audits if audits is not None else []
    lines = [
        "| claim | tier | supported by | verified | limit |",
        "|---|---|---|---|---|",
    ]
    for a in audits:
        mark = "yes" if a.supported else "**NO**"
        lines.append(
            f"| {a.claim.sentence} | `{a.claim.tier.name}` | "
            f"`{a.claim.substantiated_by}` | {mark} | {a.claim.limit} |"
        )
    failures = [a for a in audits if not a.supported]
    lines.append("")
    if failures:
        lines.append(f"{len(failures)} of {len(audits)} claims failed their check:")
        for a in failures:
            lines.append(f"- **{a.claim.id}**: {a.detail}")
    else:
        lines.append(f"All {len(audits)} claims verified against the repository.")
    return "\n".join(lines)


def claims_provenance() -> Dict[str, EvidenceStatus]:
    return {
        "claim_matches_code": EvidenceStatus.ESTABLISHED,
        "mechanism_is_mechanistic": EvidenceStatus.ESTABLISHED,
        "parameters_are_measured": EvidenceStatus.PROVEN_FAILED,
        "engine_predicts_patients": EvidenceStatus.UNKNOWN,
        "clinical_benefit": EvidenceStatus.UNKNOWN,
    }


def what_these_claims_cannot_establish() -> List[str]:
    return [
        "that a mechanistic model is more likely to be right than a learned one: "
        "mechanism makes a model falsifiable and interpretable, not correct",
        "that any rate constant in this repository is measured: they are "
        "calibrated or assumed, and the tiers say which",
        "that passing the audit means a judge should believe the biology: the "
        "audit checks the code against its own sentences",
        "that the engine predicts a patient's course, or that any schedule here "
        "extends a life -- both require prospective trials",
    ]
