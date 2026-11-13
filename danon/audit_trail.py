"""
Every verdict, traced to the bytes that produced it.

WHY THIS MODULE EXISTS
----------------------
``danon.report_intake`` already carries a *reason* string beside each reading,
and ``parse_report`` already stores the evidence segment. Those are claims
about the trial of reasoning, made by the module that did the reasoning. This
module is the separate, checkable record: for a report the caller supplies, it
emits one trace per mechanism naming

  * the verdict,
  * the RULE that fired (``RULE_INSUFFICIENCY``, ``RULE_PANEL_LISTING``,
    ``RULE_EXPLICIT_NEGATIVE``, ...), taken from ``classify_segment`` rather
    than restated here,
  * the exact line of the supplied text the verdict came from, with its
    1-based line number,
  * the exact words inside that line that fired the rule ("not tested", "QNS",
    "genes tested", "not detected"),
  * and, when no line mentions the mechanism at all, the statement that the
    verdict is a gap *because nothing was said*, not because something was
    excluded.

So a ``detected`` verdict can be opened against the sentence that produced it,
and a ``not_assessed`` verdict can be opened against the insufficiency phrasing
(or the panel listing) that produced it -- which is a different thing from a
negative, and the trail says which.

THE SEAL
--------
``seal_trail`` writes the traces into a hash chain: each entry's digest is
taken over its own content plus the previous digest, starting from the SHA-256
of the report text. ``verify_sealed`` recomputes the chain and reports the
first index that does not match. That does not make a trail *true*; it makes a
trail *tamper-evident*, which is the property a reviewer of a recorded decision
needs, and the reason a bare JSON export is not enough.

WHAT THIS IS NOT
----------------
Not a validator. A trail shows that the parser's verdict follows from the
supplied text under a named rule; it cannot show that the report was complete,
that the assay was adequate, that the parsing rules are right for a report
format nobody has seen yet, or that acting on the verdict helps anyone. Those
are stated in ``what_a_trail_cannot_prove``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from danon.report_intake import (
    RULE_EXPLICIT_NEGATIVE,
    RULE_EXPLICIT_POSITIVE,
    RULE_INSUFFICIENCY,
    RULE_LINEAGE_CHANGE,
    RULE_PANEL_LISTING,
    STATUS_DETECTED,
    STATUS_NOT_ASSESSED,
    STATUS_TESTED_NEGATIVE,
    _GENE_TO_MECHANISM,
    _NEGATIVE,
    _PANEL_LISTING,
    _POSITIVE,
    _SCLC_POSITIVE,
    classify_segment,
    insufficiency_phrase,
    parse_report,
)

__all__ = [
    "RULE_NEVER_MENTIONED",
    "GAP_BASES",
    "VerdictTrace",
    "AuditTrail",
    "trace_report",
    "trace_file",
    "seal_trail",
    "verify_sealed",
    "trail_summary",
    "what_a_trail_cannot_prove",
]

#: The mechanism is not mentioned anywhere in the supplied text. This is a gap
#: for a different reason from an insufficiency phrase: nothing was said at all,
#: so there is no sentence to quote and the trail must say that rather than
#: invent one. Kept local: it is a property of this audit, not of the parser.
RULE_NEVER_MENTIONED = "never_mentioned"

#: The three admissible bases for a ``not_assessed`` verdict. A gap whose basis
#: is none of these is an audit failure, not a finding.
GAP_BASES: Tuple[str, ...] = (
    RULE_INSUFFICIENCY,
    RULE_PANEL_LISTING,
    RULE_NEVER_MENTIONED,
)

_RULE_PATTERNS = {
    RULE_EXPLICIT_NEGATIVE: _NEGATIVE,
    RULE_EXPLICIT_POSITIVE: _POSITIVE,
    RULE_LINEAGE_CHANGE: _SCLC_POSITIVE,
    RULE_PANEL_LISTING: _PANEL_LISTING,
}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fired_text(segment: str, rule: str) -> str:
    """The exact words inside ``segment`` that fired ``rule``, or ""."""
    if rule == RULE_INSUFFICIENCY:
        return insufficiency_phrase(segment)
    pattern = _RULE_PATTERNS.get(rule)
    if pattern is None:
        return ""
    match = pattern.search(segment)
    return match.group(0) if match else ""


@dataclass(frozen=True)
class VerdictTrace:
    """One mechanism's verdict and the text that produced it."""

    mechanism: str
    status: str
    rule: str
    source_line: str
    source_segment: str
    line_number: int
    matched_text: str
    reason: str

    @property
    def traced(self) -> bool:
        """Whether a line of the supplied text stands behind this verdict."""
        return self.line_number > 0 and bool(self.source_line)

    @property
    def basis(self) -> str:
        """For a gap, which of ``GAP_BASES`` applies; "" for a settled verdict."""
        return self.rule if self.status == STATUS_NOT_ASSESSED else ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "mechanism": self.mechanism,
            "status": self.status,
            "rule": self.rule,
            "line_number": self.line_number,
            "source_line": self.source_line,
            "source_segment": self.source_segment,
            "matched_text": self.matched_text,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class AuditTrail:
    """The traces for one supplied report, plus the flags a reviewer checks."""

    report_sha256: str
    n_lines: int
    traces: Tuple[VerdictTrace, ...]
    unread_lines: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()
    recognized: bool = False

    @property
    def detected(self) -> Tuple[VerdictTrace, ...]:
        return tuple(t for t in self.traces if t.status == STATUS_DETECTED)

    @property
    def tested_negative(self) -> Tuple[VerdictTrace, ...]:
        return tuple(t for t in self.traces if t.status == STATUS_TESTED_NEGATIVE)

    @property
    def gaps(self) -> Tuple[VerdictTrace, ...]:
        return tuple(t for t in self.traces if t.status == STATUS_NOT_ASSESSED)

    @property
    def untraced_verdicts(self) -> Tuple[VerdictTrace, ...]:
        """Settled verdicts with no line behind them. Must be empty."""
        return tuple(t for t in self.traces if t.status != STATUS_NOT_ASSESSED and not t.traced)

    @property
    def gaps_without_a_stated_basis(self) -> Tuple[VerdictTrace, ...]:
        """Gaps whose basis is neither an insufficiency phrase, a panel listing,
        nor an explicit 'never mentioned'. Must be empty."""
        return tuple(t for t in self.gaps if t.rule not in GAP_BASES)


def trace_report(text: str) -> AuditTrail:
    """Trace every mechanism in ``text`` back to the line that decided it."""
    parsed = parse_report(text)
    raw_lines = [ln for ln in (text or "").replace("\r", "\n").split("\n")]
    stripped = [ln.strip() for ln in raw_lines]

    def line_of(segment: str) -> Tuple[int, str]:
        if not segment:
            return 0, ""
        for i, line in enumerate(stripped, 1):
            if segment in line:
                return i, line
        return 0, ""

    def panel_line_for(mechanism: str) -> Tuple[int, str]:
        genes = [g for g, m in _GENE_TO_MECHANISM.items() if m == mechanism]
        for i, line in enumerate(stripped, 1):
            if not _PANEL_LISTING.search(line):
                continue
            low = line.lower()
            if any(re.search(rf"\b{re.escape(g)}\b", low) for g in genes):
                return i, line
        return 0, ""

    traces: List[VerdictTrace] = []
    for reading in parsed.readings:
        if reading.evidence:
            # classify_segment is the parser's own rule function, so the rule
            # named here cannot drift from the rule that produced the status;
            # the tests assert the two agree on every reading.
            parser_status, rule = classify_segment(reading.evidence, (reading.mechanism,))
            line_number, source_line = line_of(reading.evidence)
            matched = _fired_text(reading.evidence, rule)
            traces.append(
                VerdictTrace(
                    mechanism=reading.mechanism,
                    status=parser_status,
                    rule=rule,
                    source_line=source_line,
                    source_segment=reading.evidence,
                    line_number=line_number,
                    matched_text=matched,
                    reason=reading.reason,
                )
            )
            continue

        if reading.mechanism in parsed.assayed_but_unreported:
            line_number, source_line = panel_line_for(reading.mechanism)
            traces.append(
                VerdictTrace(
                    mechanism=reading.mechanism,
                    status=STATUS_NOT_ASSESSED,
                    rule=RULE_PANEL_LISTING,
                    source_line=source_line,
                    source_segment=source_line,
                    line_number=line_number,
                    matched_text=_fired_text(source_line, RULE_PANEL_LISTING),
                    reason=(
                        "the mechanism is named only in a panel listing, which says "
                        "what was assayed and never what it showed"
                    ),
                )
            )
            continue

        traces.append(
            VerdictTrace(
                mechanism=reading.mechanism,
                status=STATUS_NOT_ASSESSED,
                rule=RULE_NEVER_MENTIONED,
                source_line="",
                source_segment="",
                line_number=0,
                matched_text="",
                reason=(
                    "no line of the supplied text mentions this mechanism, so it is "
                    "a gap: nothing here says it was excluded"
                ),
            )
        )

    return AuditTrail(
        report_sha256=_sha256(text or ""),
        n_lines=len([ln for ln in stripped if ln]),
        traces=tuple(traces),
        unread_lines=parsed.unread_lines,
        warnings=parsed.warnings,
        recognized=parsed.recognized,
    )


def trace_file(path: str) -> AuditTrail:
    """Trace a report file's bytes, exactly as stored."""
    with open(path, encoding="utf-8") as fh:
        return trace_report(fh.read())


# --------------------------------------------------------------------------- #
# The seal
# --------------------------------------------------------------------------- #


def seal_trail(trail: AuditTrail) -> Dict[str, Any]:
    """Chain the traces into a tamper-evident record.

    Each entry's digest covers its own content and the previous digest, seeded
    with the report's SHA-256. Editing any entry, reordering entries or dropping
    one changes every digest after it, so ``verify_sealed`` names the first
    index that no longer agrees with the text it claims to describe.
    """
    previous = trail.report_sha256
    entries: List[Dict[str, Any]] = []
    for trace in trail.traces:
        body = {"prev": previous, **trace.as_dict()}
        digest = _sha256(json.dumps(body, sort_keys=True, separators=(",", ":")))
        entries.append({**body, "digest": digest})
        previous = digest
    return {
        "report_sha256": trail.report_sha256,
        "n_lines": trail.n_lines,
        "recognized": trail.recognized,
        "head": previous,
        "entries": entries,
        "unread_lines": list(trail.unread_lines),
        "warnings": list(trail.warnings),
        "seal_algorithm": "sha256(prev || canonical-json(entry)) chain, seeded with the report digest",
        "cannot_prove": what_a_trail_cannot_prove(),
    }


def verify_sealed(bundle: Dict[str, Any]) -> List[str]:
    """Recompute a sealed bundle's chain. Empty list means it verifies."""
    problems: List[str] = []
    previous = bundle.get("report_sha256")
    if not previous:
        problems.append("the bundle carries no report digest to start the chain")
        return problems
    entries = bundle.get("entries")
    if not isinstance(entries, list) or not entries:
        problems.append("the bundle carries no trace entries")
        return problems
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or "digest" not in entry:
            problems.append(f"entry {index} is not a sealed trace")
            continue
        body = {k: v for k, v in entry.items() if k != "digest"}
        if body.get("prev") != previous:
            problems.append(
                f"entry {index} does not chain to the previous digest"
            )
        expected = _sha256(json.dumps(body, sort_keys=True, separators=(",", ":")))
        if entry["digest"] != expected:
            problems.append(f"entry {index} digest does not match its content")
        previous = entry["digest"]
    if bundle.get("head") not in (None, previous):
        problems.append("the recorded head digest is not the end of the chain")
    return problems


# --------------------------------------------------------------------------- #
# Readout
# --------------------------------------------------------------------------- #


def trail_summary(trail: AuditTrail) -> Dict[str, Any]:
    """Counts a reviewer reads first, with the two invariants as booleans."""
    by_basis: Dict[str, int] = {basis: 0 for basis in GAP_BASES}
    for trace in trail.gaps:
        by_basis[trace.rule] = by_basis.get(trace.rule, 0) + 1
    return {
        "report_sha256": trail.report_sha256,
        "recognized": trail.recognized,
        "n_lines": trail.n_lines,
        "n_mechanisms": len(trail.traces),
        "n_detected": len(trail.detected),
        "n_tested_negative": len(trail.tested_negative),
        "n_gaps": len(trail.gaps),
        "gap_bases": by_basis,
        "n_unread_lines": len(trail.unread_lines),
        "n_warnings": len(trail.warnings),
        # The two properties that make the trail worth keeping.
        "every_settled_verdict_is_traced": not trail.untraced_verdicts,
        "every_gap_states_its_basis": not trail.gaps_without_a_stated_basis,
    }


def what_a_trail_cannot_prove() -> List[str]:
    return [
        "that the report was complete: a test nobody ordered is absent from the "
        "text, and no trace can point at a line that was never written",
        "that an assay was adequate: tumour fraction, limit of detection, panel "
        "breadth and allele fraction are not read, so a reported negative may be "
        "a technical one",
        "that the parsing rules are right for every report format: phrasing "
        "outside the admitted patterns lands in unread_lines and is shown, not "
        "guessed at",
        "that a traced verdict is clinically correct: the trace proves the verdict "
        "follows from the text under a named rule, not that the rule is the one a "
        "clinician would apply",
        "that acting on any verdict improves an outcome: that is a prospective "
        "trial question, and no trace, seal or hash answers it",
    ]


def _main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m danon.audit_trail <report.txt>`` prints one trail as JSON."""
    args = list(argv if argv is not None else [])
    if not args:
        print("usage: python -m danon.audit_trail <report.txt> [--seal]")
        return 2
    trail = trace_file(args[0])
    payload: Dict[str, Any] = {"summary": trail_summary(trail)}
    payload["traces"] = [t.as_dict() for t in trail.traces]
    if "--seal" in args:
        sealed = seal_trail(trail)
        payload["sealed"] = sealed
        payload["verifies"] = not verify_sealed(sealed)
    print(json.dumps(payload, indent=2))
    failures = trail.untraced_verdicts or trail.gaps_without_a_stated_basis
    return 1 if failures else 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(_main(sys.argv[1:]))
