"""
The audit trail's two invariants, stated as tests.

The trail exists so a verdict can be opened against the text that produced it:
a ``detected`` mechanism against the sentence that reports it, and a
``not_assessed`` mechanism against the insufficiency phrasing (or the panel
listing) that left it open. The tests below are the two properties that make
that worth keeping, plus the seal that makes a saved trail tamper-evident.
"""

from __future__ import annotations

import copy
import json

from danon.audit_trail import (
    GAP_BASES,
    RULE_INSUFFICIENCY,
    RULE_NEVER_MENTIONED,
    RULE_PANEL_LISTING,
    seal_trail,
    trace_report,
    trail_summary,
    verify_sealed,
    what_a_trail_cannot_prove,
)
from danon.report_intake import (
    STATUS_DETECTED,
    STATUS_NOT_ASSESSED,
    STATUS_TESTED_NEGATIVE,
    parse_report,
)

REPORT = (
    "EGFR exon 19 deletion detected.\n"
    "T790M not detected.\n"
    "EGFR C797S: not tested.\n"
    "MET amplification detected.\n"
    "PIK3CA mutation: QNS (quantity not sufficient).\n"
    "Genes tested: EGFR, MET, PIK3CA, PTEN, BRAF, KRAS, HER2.\n"
)


def trace_for(trail, mechanism: str):
    return {t.mechanism: t for t in trail.traces}[mechanism]


# --------------------------------------------------------------------------- #
# The first invariant: a settled verdict has a line behind it
# --------------------------------------------------------------------------- #


def test_every_detected_verdict_is_traced_to_a_line() -> None:
    trail = trace_report(REPORT)
    assert trail.detected, "the fixture should detect at least one mechanism"
    for trace in trail.detected:
        assert trace.traced, f"{trace.mechanism} was detected with no source line"
        assert trace.line_number >= 1
        assert trace.matched_text, f"{trace.mechanism} names no rule that fired"


def test_a_detected_verdict_quotes_the_sentence_it_came_from() -> None:
    trail = trace_report(REPORT)
    trace = trace_for(trail, "MET amplification")
    assert trace.status == STATUS_DETECTED
    assert "MET amplification detected" in trace.source_line
    assert trace.line_number == 4


def test_an_explicit_negative_is_traced_and_is_not_a_gap() -> None:
    trail = trace_report(REPORT)
    trace = trace_for(trail, "EGFR T790M")
    assert trace.status == STATUS_TESTED_NEGATIVE
    assert trace.traced
    assert trace.basis == ""
    assert trace.matched_text.lower().startswith("not detected")


def test_no_settled_verdict_is_left_untraced() -> None:
    assert trace_report(REPORT).untraced_verdicts == ()


# --------------------------------------------------------------------------- #
# The second invariant: a gap states which basis applies
# --------------------------------------------------------------------------- #


def test_an_untested_marker_traces_to_the_insufficiency_phrasing() -> None:
    trail = trace_report(REPORT)
    trace = trace_for(trail, "EGFR C797S")
    assert trace.status == STATUS_NOT_ASSESSED
    assert trace.rule == RULE_INSUFFICIENCY
    assert trace.matched_text == "not tested"
    assert trace.line_number == 3


def test_a_qns_result_traces_to_its_own_phrase() -> None:
    trail = trace_report(REPORT)
    trace = trace_for(trail, "PI3K pathway activation (PIK3CA mutation, PTEN loss)")
    assert trace.status == STATUS_NOT_ASSESSED
    assert trace.rule == RULE_INSUFFICIENCY
    assert "QNS" in trace.source_line


def test_a_panel_listing_gap_traces_to_the_listing() -> None:
    trail = trace_report("Genes tested: EGFR, MET, PIK3CA, PTEN, BRAF, KRAS, HER2.\n")
    trace = trace_for(trail, "EGFR-independent bypass (HER2, BRAF, KRAS)")
    assert trace.status == STATUS_NOT_ASSESSED
    assert trace.rule == RULE_PANEL_LISTING
    assert trace.line_number == 1
    assert "Genes tested" in trace.source_line
    assert trace.matched_text


def test_a_mechanism_never_mentioned_says_so_rather_than_inventing_a_phrase() -> None:
    trail = trace_report("MET amplification detected.\n")
    trace = trace_for(trail, "histologic transformation to SCLC")
    assert trace.status == STATUS_NOT_ASSESSED
    assert trace.rule == RULE_NEVER_MENTIONED
    assert trace.line_number == 0
    assert trace.source_line == ""
    assert trace.matched_text == ""
    assert "nothing here says it was excluded" in trace.reason


def test_every_gap_states_a_basis_and_the_basis_is_admissible() -> None:
    trail = trace_report(REPORT)
    assert trail.gaps_without_a_stated_basis == ()
    assert trail.gaps
    for trace in trail.gaps:
        assert trace.basis in GAP_BASES


def test_a_gap_is_never_recorded_as_a_settled_result() -> None:
    """The parser's own safety property, re-checked through the trail."""
    trail = trace_report(REPORT)
    c797s = trace_for(trail, "EGFR C797S")
    assert c797s.status == STATUS_NOT_ASSESSED
    assert c797s.status != STATUS_TESTED_NEGATIVE


# --------------------------------------------------------------------------- #
# The trail agrees with the parser it describes
# --------------------------------------------------------------------------- #


def test_trace_statuses_match_the_parser_readings() -> None:
    parsed = parse_report(REPORT)
    trail = trace_report(REPORT)
    assert {r.mechanism: r.status for r in parsed.readings} == {
        t.mechanism: t.status for t in trail.traces
    }


def test_tracing_is_deterministic() -> None:
    assert trace_report(REPORT).traces == trace_report(REPORT).traces


def test_the_report_digest_is_the_sha256_of_the_supplied_text() -> None:
    import hashlib

    trail = trace_report(REPORT)
    assert trail.report_sha256 == hashlib.sha256(REPORT.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# The seal
# --------------------------------------------------------------------------- #


def test_a_freshly_sealed_trail_verifies() -> None:
    sealed = seal_trail(trace_report(REPORT))
    assert verify_sealed(sealed) == []


def test_editing_a_traced_verdict_breaks_the_seal() -> None:
    sealed = seal_trail(trace_report(REPORT))
    tampered = copy.deepcopy(sealed)
    target = next(
        e for e in tampered["entries"] if e["mechanism"] == "EGFR C797S"
    )
    target["status"] = STATUS_DETECTED
    problems = verify_sealed(tampered)
    assert problems, "a changed verdict must not verify"
    assert any("digest does not match" in p for p in problems)


def test_dropping_a_trace_breaks_the_chain() -> None:
    sealed = seal_trail(trace_report(REPORT))
    tampered = copy.deepcopy(sealed)
    del tampered["entries"][1]
    problems = verify_sealed(tampered)
    assert problems
    assert any("chain" in p or "head" in p for p in problems)


def test_the_seal_records_what_it_cannot_prove() -> None:
    sealed = seal_trail(trace_report(REPORT))
    assert sealed["cannot_prove"] == what_a_trail_cannot_prove()
    assert any("survival" in line or "outcome" in line for line in sealed["cannot_prove"])


def test_a_sealed_bundle_is_json_serialisable() -> None:
    sealed = seal_trail(trace_report(REPORT))
    assert json.loads(json.dumps(sealed)) == sealed


# --------------------------------------------------------------------------- #
# The readout
# --------------------------------------------------------------------------- #


def test_the_summary_reports_both_invariants_as_booleans() -> None:
    summary = trail_summary(trace_report(REPORT))
    assert summary["every_settled_verdict_is_traced"] is True
    assert summary["every_gap_states_its_basis"] is True
    assert summary["n_gaps"] == sum(summary["gap_bases"].values())
    assert summary["n_detected"] + summary["n_tested_negative"] + summary["n_gaps"] == summary["n_mechanisms"]


def test_the_summary_counts_the_basis_of_each_gap() -> None:
    summary = trail_summary(trace_report(REPORT))
    bases = summary["gap_bases"]
    assert bases[RULE_INSUFFICIENCY] >= 1
    assert bases[RULE_PANEL_LISTING] >= 1
    assert bases[RULE_NEVER_MENTIONED] >= 1


def test_an_empty_report_still_produces_a_trail() -> None:
    trail = trace_report("")
    assert trail.recognized is False
    assert len(trail.traces) == 6
    assert trail.gaps_without_a_stated_basis == ()
    summary = trail_summary(trail)
    assert summary["every_gap_states_its_basis"] is True


# --------------------------------------------------------------------------- #
# The API payload carries the same trail
# --------------------------------------------------------------------------- #


def test_the_triage_payload_carries_a_verifiable_sealed_trail() -> None:
    """The screen must not be able to ship a trail the CLI would not produce.

    ``triage_from_report`` builds the trail itself rather than leaving it to the
    caller, so the API response and ``python -m danon.audit_trail`` are the same
    artifact. This asserts the payload verifies and that its two invariants hold.
    """
    from danon.audit_trail import verify_sealed
    from danon.report_intake import triage_from_report

    text = (
        "EGFR exon 19 deletion detected.\n"
        "T790M detected.\n"
        "C797S: not tested.\n"
        "MET amplification detected.\n"
    )
    payload = triage_from_report(text)
    audit = payload["audit"]

    assert verify_sealed(audit) == []
    assert audit["summary"]["every_settled_verdict_is_traced"] is True
    assert audit["summary"]["every_gap_states_its_basis"] is True
    # The gap with a phrase behind it names that phrase; the gap with no line
    # behind it says so rather than borrowing one.
    by_mechanism = {e["mechanism"]: e for e in audit["entries"]}
    c797s = by_mechanism["EGFR C797S"]
    assert c797s["status"] == "not_assessed"
    assert c797s["matched_text"] == "not tested"
    assert c797s["line_number"] == 3
    never = by_mechanism["histologic transformation to SCLC"]
    assert never["line_number"] == 0
    assert never["matched_text"] == ""


def test_editing_the_payload_breaks_the_seal() -> None:
    from danon.audit_trail import seal_trail, trace_report, verify_sealed

    bundle = seal_trail(trace_report("T790M detected.\nC797S: not tested.\n"))
    assert verify_sealed(bundle) == []
    bundle["entries"][0]["matched_text"] = "not detected"
    assert verify_sealed(bundle), "a tampered entry must not verify"
