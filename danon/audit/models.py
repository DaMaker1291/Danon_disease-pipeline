"""Typed records shared by the claim registry, checks and runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from danon.provenance import EvidenceStatus


@dataclass(frozen=True)
class CheckResult:
    supported: bool
    detail: str


@dataclass(frozen=True)
class Claim:
    """One sentence a poster may carry, and what backs it."""

    id: str
    sentence: str
    tier: EvidenceStatus
    substantiated_by: str
    check: str
    limit: str
    # Which study of this repository the claim belongs to. The app routes only
    # the tumour twin, so the vector-design claims are marked and hidden from
    # its default view rather than silently presented inside an oncology tool.
    study: str = "tumour_twin"


@dataclass
class ClaimAudit:
    claim: Claim
    supported: bool
    detail: str


