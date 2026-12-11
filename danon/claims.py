"""Compatibility facade for the claims audit.

The registry is declarative (``claims/*.yaml``); the check implementations and
their monkeypatch seams are in :mod:`danon.audit.checks`; the runner is
:mod:`danon.audit.runner`. This module keeps the long-standing import path
(``danon.claims``) working for callers, tests and the publication script.
"""

from __future__ import annotations

from danon.audit.checks import *  # noqa: F401,F403
from danon.audit.checks import (
    CHECKS,
    _claim_sentence,
    _drug_units_probe_record,
    _ki67_source_probe_record,
    _read,
    _suite_function_count,
)
from danon.audit.models import CheckResult, Claim, ClaimAudit
from danon.audit.registry import CLAIMS
from danon.audit import runner as _runner


def audit_claims(claims=None):
    """Run every claim's check against the repository as it is right now."""
    return _runner.audit_claims(CLAIMS if claims is None else claims, CHECKS)


def render_claims_markdown(audits=None):
    """A poster-ready table. Failed checks are printed, not dropped."""
    return _runner.render_claims_markdown(
        audits if audits is not None else audit_claims()
    )


def claims_provenance():
    return _runner.claims_provenance()


def what_these_claims_cannot_establish():
    return _runner.what_these_claims_cannot_establish()


def __getattr__(name):
    from danon.audit import checks

    return getattr(checks, name)
