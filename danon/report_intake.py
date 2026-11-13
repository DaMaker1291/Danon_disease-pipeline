"""
Reading a real molecular report, without inventing a negative.

WHY THIS MODULE EXISTS
----------------------
``danon.cancer_dossier.build_escape_triage`` takes a ``MolecularProfile`` whose
``tested`` and ``detected`` fields are separate on purpose. Until this module
existed, the only profile the repository could produce was a declared example
written by hand, so the triage could be read but not used. This is the missing
half: text in, profile out.

THE ONE RULE THAT MATTERS
-------------------------
A phrase that means *the assay did not look* must never become a negative.
"C797S not tested", "not assessed", "QNS", "insufficient tumour", "pending" and
a bare panel listing all produce ``not_assessed`` -- the gap the triage is built
to surface. Only an explicit result statement can produce ``tested_negative``.

That asymmetry is deliberate, and it is the whole safety design:

* a **positive** verdict on an ambiguous line is applied to every mechanism the
  line names, because acting on a mechanism that is actually present is the
  safe direction to be wrong in;
* a **negative** verdict on an ambiguous line is applied to *none* of them,
  because treating an untested mechanism as excluded is the direction that
  costs a line of therapy.

Nothing here is a model, a classifier or a language model. It is a regular
expression battery over lines, it makes no network call, and its output is
the same bytes every time. Where it cannot decide, it says so in
``unread_lines`` and in ``warnings`` rather than guessing.

WHAT THIS CANNOT DO
-------------------
It cannot tell whether the report is complete, whether the assay was adequate,
whether the allele fraction clears a limit of detection, or whether the
mechanism it found is the one driving progression. Those are assay and clinical
questions. The parser only reports what the text says.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from danon.cancer_dossier import (
    EGFR_NSCLC_CNS,
    INDICATIONS,
    MolecularProfile,
    build_escape_triage,
)
from danon.provenance import EvidenceStatus

__all__ = [
    "STATUS_DETECTED",
    "STATUS_NEGATIVE",
    "STATUS_NOT_ASSESSED",
    "RULE_EXPLICIT_NEGATIVE",
    "RULE_EXPLICIT_POSITIVE",
    "RULE_INSUFFICIENCY",
    "RULE_LINEAGE_CHANGE",
    "RULE_NO_RESULT_TOKEN",
    "RULE_PANEL_LISTING",
    "AliasTable",
    "classify_segment",
    "insufficiency_phrase",
    "MarkerReading",
    "ParsedReport",
    "parse_report",
    "triage_from_report",
    "report_intake_provenance",
    "what_report_intake_cannot_show",
]

STATUS_DETECTED = "detected"
STATUS_TESTED_NEGATIVE = "tested_negative"
STATUS_NOT_ASSESSED = "not_assessed"

#: Internal only: a segment named a mechanism but carried no verdict. Never
#: reaches the triage; it lands in ``unread_lines`` so a human reads the line.
_UNREAD = "unread"


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #

#: How each mechanism in the indication's resistance map is written in the wild.
#: Keyed by the map's OWN name, and a test asserts the two sets are equal: adding
#: a mechanism to ``cancer_dossier`` without teaching the parser its spellings
#: fails that test instead of silently never matching.
AliasTable = Dict[str, Tuple[str, ...]]

ALIASES: AliasTable = {
    # On-target escapes.
    "EGFR T790M": ("t790m", "t790"),
    "EGFR C797S": ("c797s", "c797", "c797s mutation"),
    # Bypass routes.
    "MET amplification": (
        "met amplification",
        "met amp",
        "met copy number",
        "met copy-number",
        "met cn",
        "met gain",
        "met amplified",
    ),
    # Lineage change.
    "histologic transformation to SCLC": (
        "sclc",
        "small cell",
        "small-cell",
        "neuroendocrine transformation",
        "lineage transformation",
        "transformation to small cell",
    ),
    # Bypass kinases.
    "EGFR-independent bypass (HER2, BRAF, KRAS)": (
        "her2",
        "erbb2",
        "braf",
        "kras",
        "nras",
        "fgfr1",
        "fgfr",
        "ccnd1",
        "cdk4",
        "cdk6",
        "ret fusion",
        "alk fusion",
        "ros1",
        "ntrk",
    ),
    # PI3K axis.
    "PI3K pathway activation (PIK3CA mutation, PTEN loss)": (
        "pik3ca",
        "pten",
        "pi3k",
    ),
}

#: Gene symbols used only to decide whether an unparsed line is worth keeping.
#: Broader than the aliases: a report line naming a gene we have no mechanism for
#: is exactly the line a reader must see, so it is kept, not dropped.
_GENE_TOKENS: Tuple[str, ...] = (
    "egfr", "met", "pik3ca", "pten", "her2", "erbb2", "braf", "kras", "nras",
    "fgfr1", "fgfr", "ccnd1", "cdk4", "cdk6", "ret", "alk", "ros1", "ntrk",
    "tp53", "rb1", "myc", "brca1", "brca2", "msh2", "mlh1", "sclc",
)

#: Driver phrases. Reported for context; the parser makes no claim that a driver
#: is targetable from the phrase alone.
_DRIVER_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("exon 19 deletion", r"exon\s*19\s*(deletion|del)\b"),
    ("exon 19 deletion", r"\be19del\b"),
    ("L858R", r"\bl858r\b"),
    ("exon 21 L858R", r"exon\s*21.{0,24}l858r|l858r.{0,24}exon\s*21"),
    ("G719X", r"\bg719[a-z]\b"),
    ("exon 20 insertion", r"exon\s*20\s*insertion"),
)

#: The assay did not look. Checked FIRST: "not tested" must never reach the
#: negated-result branch below, which would read "tested" as a result word.
_INSUFFICIENT = re.compile(
    r"\b(?:not|n't)\s+(?:been\s+)?"
    r"(?:tested|assessed|performed|done|evaluated|analy[sz]ed|reported|"
    r"available|covered|included|ordered|sent)\b"
    r"|\bq\.?n\.?s\.?\b|quantity not sufficient"
    r"|\binsufficient\b|\binadequate\b|\bpending\b|\bfailed\b"
    r"|\bnot\s+on\s+(?:the\s+)?panel\b|\boutside\s+(?:the\s+)?panel\b"
    r"|\bcannot\s+be\s+determined\b|\bno\s+result\b",
    re.IGNORECASE,
)

#: An explicit negative result.
_NEGATIVE = re.compile(
    r"\bnot\s+detected\b|\bnot\s+(?:identified|present|observed|found|seen|shown|demonstrated)\b"
    r"|\bno\s+(?:variant|mutation|amplification|copy[- ]?number|evidence|"
    r"rearrangement|fusion|pathogenic)\b"
    r"|\bwild[- ]?type\b|\bnegative\b|\babsent\b",
    re.IGNORECASE,
)

#: An explicit positive result.
_POSITIVE = re.compile(
    r"\bdetected\b|\bpositive\b|\bamplifi(?:ed|cation)\b|\bmut(?:ant|ation)\b"
    r"|\bidentified\b|\bpresent\b|\bpathogenic\b|\bgain\b|copy[- ]?number",
    re.IGNORECASE,
)

#: A line that lists what was assayed rather than what was found.
_PANEL_LISTING = re.compile(
    r"\b(?:genes?|panel|assay|markers?)\b.{0,40}\b(?:tested|assayed|analys[sz]ed|"
    r"ordered|requested|included|covered)\b"
    r"|\b(?:tested|assayed)\s+(?:for\s+)?:",
    re.IGNORECASE,
)

#: A report that names a lineage change has made the finding: there is no
#: separate "detected" token to look for, and a pathologist writes "consistent
#: with small-cell transformation", not "SCLC: positive". Applied only to the
#: SCLC mechanism, and only after the insufficiency and negative tests above.
_SCLC_POSITIVE = re.compile(
    r"transform|convert|small[- ]cell\s+(?:carcinoma|component|transformation)"
    r"|neuroendocrine\s+(?:differentiation|carcinoma)",
    re.IGNORECASE,
)

#: Which mechanism a bare gene symbol belongs to, for a panel-listing line.
#: A panel line says the gene was assayed, never what it showed, so every entry
#: here becomes ``not_assessed`` -- the reason this table is needed at all is
#: that a gene on a panel with no result is the easiest thing in a report to
#: misread as a negative.
_GENE_TO_MECHANISM: Dict[str, str] = {
    "met": "MET amplification",
    "pik3ca": "PI3K pathway activation (PIK3CA mutation, PTEN loss)",
    "pten": "PI3K pathway activation (PIK3CA mutation, PTEN loss)",
    "her2": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "erbb2": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "braf": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "kras": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "nras": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "fgfr1": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "fgfr": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "ccnd1": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "cdk4": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "cdk6": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "ret": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "alk": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "ros1": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "ntrk": "EGFR-independent bypass (HER2, BRAF, KRAS)",
}


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MarkerReading:
    """What the supplied text says about one mechanism, and why."""

    mechanism: str
    status: str
    #: The source segment this reading came from, verbatim, or "" when the
    #: mechanism was never mentioned at all.
    evidence: str
    reason: str


@dataclass(frozen=True)
class ParsedReport:
    """A supplied report, read as literally as the text allows."""

    recognized: bool
    profile: MolecularProfile
    readings: Tuple[MarkerReading, ...]
    #: Mechanisms the text names as assayed with no result reported beside them.
    assayed_but_unreported: Tuple[str, ...] = ()
    #: Every line that looked like molecular content but produced no verdict.
    unread_lines: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()
    driver_mentions: Tuple[str, ...] = ()
    #: Why the text was refused, when ``recognized`` is False.
    refusal: str = ""
    note: str = ""

    @property
    def detected(self) -> Tuple[str, ...]:
        return tuple(r.mechanism for r in self.readings if r.status == STATUS_DETECTED)

    @property
    def tested_negative(self) -> Tuple[str, ...]:
        return tuple(
            r.mechanism for r in self.readings if r.status == STATUS_TESTED_NEGATIVE
        )

    @property
    def not_assessed(self) -> Tuple[str, ...]:
        return tuple(
            r.mechanism for r in self.readings if r.status == STATUS_NOT_ASSESSED
        )


# --------------------------------------------------------------------------- #
# Segment classification
# --------------------------------------------------------------------------- #


def _mechanisms_in(segment: str) -> List[str]:
    """Every mechanism whose admitted spelling appears in the segment."""
    low = segment.lower()
    return [name for name, spellings in ALIASES.items() if any(s in low for s in spellings)]


#: The rule that produced a verdict. ``classify_segment`` returns one of these
#: beside the status so an audit trail can name the rule instead of asserting it.
RULE_PANEL_LISTING = "panel_listing"
RULE_INSUFFICIENCY = "insufficiency"
RULE_EXPLICIT_NEGATIVE = "explicit_negative"
RULE_EXPLICIT_POSITIVE = "explicit_positive"
RULE_LINEAGE_CHANGE = "lineage_change_statement"
RULE_NO_RESULT_TOKEN = "no_result_token"


def classify_segment(
    segment: str, mechanisms: Sequence[str] = ()
) -> Tuple[str, str]:
    """One segment's verdict AND the rule that produced it.

    The ordering is the safety property: insufficiency, then negation, then
    affirmation. Swapping the last two would read "not detected" as detected;
    dropping the first would read "not tested" as a negative.

    Returning the rule as well is what lets ``danon.audit_trail`` say *why* a
    mechanism came back ``not_assessed`` -- a panel listing and a "not tested"
    phrase are both gaps, and a reader checking the trail needs to know which
    one fired without reading this function.
    """
    if _PANEL_LISTING.search(segment):
        return STATUS_NOT_ASSESSED, RULE_PANEL_LISTING
    if _INSUFFICIENT.search(segment):
        return STATUS_NOT_ASSESSED, RULE_INSUFFICIENCY
    if _NEGATIVE.search(segment):
        return STATUS_TESTED_NEGATIVE, RULE_EXPLICIT_NEGATIVE
    if _POSITIVE.search(segment):
        return STATUS_DETECTED, RULE_EXPLICIT_POSITIVE
    # A named lineage change is itself the finding; there is no separate result
    # token in "consistent with small-cell transformation".
    if any("SCLC" in m for m in mechanisms) and _SCLC_POSITIVE.search(segment):
        return STATUS_DETECTED, RULE_LINEAGE_CHANGE
    return _UNREAD, RULE_NO_RESULT_TOKEN


def _classify(segment: str, mechanisms: Sequence[str] = ()) -> str:
    """The verdict alone. Kept so the parser's own call sites read as before."""
    return classify_segment(segment, mechanisms)[0]


def insufficiency_phrase(segment: str) -> str:
    """The exact phrase that made a segment a gap, or "" when none did.

    This is what a reader is shown beside a ``not_assessed`` verdict: not the
    claim that the assay did not look, but the words in the report that say so.
    """
    match = _INSUFFICIENT.search(segment)
    return match.group(0) if match else ""


def _split_segments(line: str) -> List[str]:
    """Split a report line where a second, independently-verdicted result can start.

    Only separators that reports actually use between results: a semicolon, a
    pipe, or a bracket-free comma followed by a gene-like token. A plain comma
    is left alone, because "MET amplification, high level" is one result.
    """
    parts = re.split(r"[;|]", line)
    out: List[str] = []
    for part in parts:
        out.extend(re.split(r"(?<=[a-z\)\.])\.\s+(?=[A-Z])", part))
    sentences: List[str] = []
    for part in out:
        sentences.extend(re.split(r",\s*(?=[A-Z][A-Z0-9]{1,6}\b)", part))
    return [p.strip(" \t-•*") for p in sentences if p.strip(" \t-•*")]


# --------------------------------------------------------------------------- #
# The parser
# --------------------------------------------------------------------------- #


def parse_report(
    text: str,
    *,
    prior_lines: Sequence[str] = (),
    new_cns_symptoms: bool = False,
    rapid_progression: bool = False,
    leptomeningeal_suspected: bool = False,
    indication_id: str = EGFR_NSCLC_CNS.id,
) -> ParsedReport:
    """Read report text into a ``MolecularProfile``, keeping gaps as gaps.

    The clinical flags are supplied by the caller, never inferred from the text:
    a phrase like "new symptoms" in a pathology report is not a clinical
    assessment, and inferring it would put a time-critical flag on a patient
    because of a word.
    """
    indication = INDICATIONS[indication_id]
    order = [m.name for m in indication.resistance]
    unknown = [n for n in ALIASES if n not in order]
    if unknown:  # pragma: no cover - a test pins this to the map
        raise ValueError(f"parser alias table names mechanisms the map does not: {unknown}")

    raw_lines = [ln.strip() for ln in (text or "").replace("\r", "\n").split("\n")]
    lines = [ln for ln in raw_lines if ln]
    body = " ".join(lines)

    # A real report is longer than this, but the length gate must not be the
    # thing that rejects a valid one-line result: "MET amplified." is 14
    # characters and is a complete finding. Only text too short to contain any
    # result at all is refused here; everything else is decided by recognition.
    if len(body) < 8:
        return ParsedReport(
            recognized=False,
            profile=MolecularProfile(
                prior_lines=tuple(prior_lines),
                new_cns_symptoms=new_cns_symptoms,
                rapid_progression=rapid_progression,
                leptomeningeal_suspected=leptomeningeal_suspected,
                note="no report text was supplied",
            ),
            readings=tuple(
                MarkerReading(
                    mechanism=name,
                    status=STATUS_NOT_ASSESSED,
                    evidence="",
                    reason="no report text was supplied, so nothing is known about this mechanism",
                )
                for name in order
            ),
            refusal=(
                "the supplied text is shorter than a report; nothing was parsed and "
                "nothing is ranked"
            ),
            note="no report text was supplied",
        )

    #: mechanism -> [(status, evidence segment)]
    found: Dict[str, List[Tuple[str, str]]] = {name: [] for name in order}
    unread: List[str] = []
    warnings: List[str] = []
    panel_named: List[str] = []

    for line in lines:
        low = line.lower()
        line_had_a_verdict = False

        # A panel line says what was assayed, never what it showed. It is read at
        # the line level because splitting it on commas destroys the header word
        # ("Genes tested") that identifies it as a listing rather than a result.
        if _PANEL_LISTING.search(line):
            for gene, mechanism in _GENE_TO_MECHANISM.items():
                if re.search(rf"\b{re.escape(gene)}\b", low) and mechanism not in panel_named:
                    panel_named.append(mechanism)

        for segment in _split_segments(line):
            matched = _mechanisms_in(segment)
            if not matched:
                continue
            status = _classify(segment, matched)

            if _PANEL_LISTING.search(segment):
                panel_named.extend(m for m in matched if m not in panel_named)
                continue

            if status == _UNREAD:
                continue

            if len(matched) == 1:
                found[matched[0]].append((status, segment))
                line_had_a_verdict = True
                continue

            # More than one mechanism on one segment. The asymmetry is the point:
            # a positive is attributed to each named mechanism; a negative is not.
            if status == STATUS_DETECTED:
                for m in matched:
                    found[m].append((status, segment))
                line_had_a_verdict = True
                warnings.append(
                    "one line names several mechanisms and reports a positive result; "
                    "it was applied to each of them -- confirm against the source line: "
                    f"{segment!r}"
                )
            else:
                for m in matched:
                    if not found[m]:
                        found[m].append(
                            (
                                STATUS_NOT_ASSESSED,
                                segment,
                            )
                        )
                warnings.append(
                    "one line names several mechanisms with a non-positive verdict; "
                    "the verdict was NOT attributed to any single mechanism (an "
                    f"unproven negative is not a negative): {segment!r}"
                )

        mentions_a_gene = any(
            re.search(rf"\b{re.escape(t)}\b", low) for t in _GENE_TOKENS
        )
        # A driver line is understood without being a resistance mechanism: it is
        # carried as ``driver_mentions``. Listing it as unread too would bury the
        # lines that genuinely were not read.
        is_a_driver_line = any(re.search(p, line, re.IGNORECASE) for _, p in _DRIVER_PATTERNS)
        if (
            not line_had_a_verdict
            and mentions_a_gene
            and not is_a_driver_line
            and not _PANEL_LISTING.search(line)
            and line not in unread
        ):
            unread.append(line)

    readings: List[MarkerReading] = []
    for name in order:
        entries = found[name]
        statuses = {s for s, _ in entries}
        if STATUS_DETECTED in statuses:
            evidence = next(e for s, e in entries if s == STATUS_DETECTED)
            reason = "the text reports this mechanism as present"
            if STATUS_TESTED_NEGATIVE in statuses:
                warnings.append(
                    f"the report contains both a positive and a negative statement for "
                    f"{name}; the positive is carried and the conflict must be resolved "
                    "by reading the report"
                )
            status = STATUS_DETECTED
        elif STATUS_TESTED_NEGATIVE in statuses:
            status = STATUS_TESTED_NEGATIVE
            evidence = next(e for s, e in entries if s == STATUS_TESTED_NEGATIVE)
            reason = "the text reports an explicit negative result for this mechanism"
        else:
            status = STATUS_NOT_ASSESSED
            evidence = entries[0][1] if entries else ""
            reason = (
                "the mechanism is named in the text with no result beside it -- a named "
                "test is not a negative"
                if entries
                else "the report never mentions this mechanism; nothing here says it was "
                "excluded"
            )
        readings.append(
            MarkerReading(mechanism=name, status=status, evidence=evidence, reason=reason)
        )

    tested = tuple(r.mechanism for r in readings if r.status in (STATUS_DETECTED, STATUS_TESTED_NEGATIVE))
    detected = tuple(r.mechanism for r in readings if r.status == STATUS_DETECTED)

    drivers: List[str] = []
    for label, pattern in _DRIVER_PATTERNS:
        if re.search(pattern, body, re.IGNORECASE) and label not in drivers:
            drivers.append(label)

    sclc_status = next(
        (r.status for r in readings if "SCLC" in r.mechanism), STATUS_NOT_ASSESSED
    )
    histology_note = (
        "histologic transformation to SCLC reported in the supplied text"
        if sclc_status == STATUS_DETECTED
        else ""
    )

    n_detected = len(detected)
    n_negative = sum(1 for r in readings if r.status == STATUS_TESTED_NEGATIVE)
    n_gap = sum(1 for r in readings if r.status == STATUS_NOT_ASSESSED)
    note = (
        f"parsed from the supplied report: {len(lines)} line(s) read, {n_detected} "
        f"mechanism(s) detected, {n_negative} tested and negative, {n_gap} not assessed"
    )

    # Recognised means "this text looked like a report and produced something
    # readable" -- including a report that settles nothing. A QNS result is a
    # report that was read and answered nothing, which is not the same as text
    # this module could not read at all.
    recognized = bool(drivers) or bool(panel_named) or any(found[name] for name in order)

    return ParsedReport(
        recognized=recognized,
        profile=MolecularProfile(
            tested=tested,
            detected=detected,
            prior_lines=tuple(prior_lines),
            new_cns_symptoms=new_cns_symptoms,
            rapid_progression=rapid_progression,
            leptomeningeal_suspected=leptomeningeal_suspected,
            histology_note=histology_note,
            note=note,
        ),
        readings=tuple(readings),
        assayed_but_unreported=tuple(panel_named),
        unread_lines=tuple(unread),
        warnings=tuple(dict.fromkeys(warnings)),
        driver_mentions=tuple(drivers),
        refusal=(
            ""
            if recognized
            else (
                "no EGFR-mutant non-small-cell lung cancer content was recognised in the "
                "supplied text: no driver, no resistance mechanism and no assayed panel. "
                "Nothing is ranked from text this module cannot read."
            )
        ),
        note=note,
    )


def triage_from_report(
    text: str,
    *,
    prior_lines: Sequence[str] = (),
    new_cns_symptoms: bool = False,
    rapid_progression: bool = False,
    leptomeningeal_suspected: bool = False,
    indication_id: str = EGFR_NSCLC_CNS.id,
) -> Dict[str, object]:
    """The parser plus the triage it feeds, as one JSON-safe payload.

    ``declared_example`` is False: this triage came from text the caller
    supplied, and the screen must not label it a worked example.
    """
    parsed = parse_report(
        text,
        prior_lines=prior_lines,
        new_cns_symptoms=new_cns_symptoms,
        rapid_progression=rapid_progression,
        leptomeningeal_suspected=leptomeningeal_suspected,
        indication_id=indication_id,
    )
    triage = (
        build_escape_triage(parsed.profile, indication_id=indication_id)
        if parsed.recognized
        else build_escape_triage(None, indication_id=indication_id)
    )
    if parsed.recognized and not triage["supplied"]:
        # The report WAS supplied; it simply settled nothing (all insufficiency).
        # Saying "no molecular result was supplied" would describe a different
        # situation from the one the reader is looking at.
        triage["decision_summary"] = (
            "the report was read and settles no mechanism: 0 detected, "
            f"{len(triage['decisive_gaps'])} not assessed by the text supplied"
        )
    # The sealed trail is built HERE rather than by the caller, so the API and
    # the CLI cannot ship different traces for the same text. Imported lazily:
    # ``danon.audit_trail`` imports this module, and a module-level import would
    # close the cycle.
    from danon.audit_trail import seal_trail, trace_report, trail_summary

    trail = trace_report(text)

    return {
        "recognized": parsed.recognized,
        "refusal": parsed.refusal,
        "note": parsed.note,
        "driver_mentions": list(parsed.driver_mentions),
        "assayed_but_unreported": list(parsed.assayed_but_unreported),
        "unread_lines": list(parsed.unread_lines),
        "warnings": list(parsed.warnings),
        "readings": [
            {
                "mechanism": r.mechanism,
                "status": r.status,
                "evidence": r.evidence,
                "reason": r.reason,
            }
            for r in parsed.readings
        ],
        "profile": {
            "tested": list(parsed.profile.tested),
            "detected": list(parsed.profile.detected),
            "prior_lines": list(parsed.profile.prior_lines),
            "histology_note": parsed.profile.histology_note,
            "note": parsed.profile.note,
        },
        "triage": triage,
        "audit": {**seal_trail(trail), "summary": trail_summary(trail)},
        "cannot": what_report_intake_cannot_show(),
    }


# --------------------------------------------------------------------------- #
# Honesty envelope
# --------------------------------------------------------------------------- #


#: Fixtures the audit re-runs. Each is a phrasing that has actually cost a
#: clinician time, and the status the parser must return for it.
_SELFTEST: Tuple[Tuple[str, str, Dict[str, str]], ...] = (
    (
        "untested-phrasing",
        "EGFR C797S: not tested.\nMET amplification detected.",
        {"EGFR C797S": STATUS_NOT_ASSESSED, "MET amplification": STATUS_DETECTED},
    ),
    (
        "explicit-negative",
        "EGFR T790M not detected.\nMET amplification: negative.",
        {
            "EGFR T790M": STATUS_TESTED_NEGATIVE,
            "MET amplification": STATUS_TESTED_NEGATIVE,
        },
    ),
    (
        "insufficient-material",
        "PIK3CA mutation: QNS (quantity not sufficient).\nPTEN loss: not assessed.",
        {
            "PI3K pathway activation (PIK3CA mutation, PTEN loss)": STATUS_NOT_ASSESSED,
        },
    ),
    (
        "panel-listing",
        "Genes tested: EGFR, MET, PIK3CA, PTEN, BRAF, KRAS, HER2.",
        {
            "MET amplification": STATUS_NOT_ASSESSED,
            "PI3K pathway activation (PIK3CA mutation, PTEN loss)": STATUS_NOT_ASSESSED,
            "EGFR-independent bypass (HER2, BRAF, KRAS)": STATUS_NOT_ASSESSED,
        },
    ),
    (
        "lineage-change",
        "Repeat biopsy is consistent with transformation to small cell carcinoma.",
        {"histologic transformation to SCLC": STATUS_DETECTED},
    ),
    (
        "no-content",
        "Nothing molecular was reported in this document at all.",
        {"EGFR C797S": STATUS_NOT_ASSESSED, "MET amplification": STATUS_NOT_ASSESSED},
    ),
)


def report_intake_audit() -> List[str]:
    """Re-run the phrasing battery. Empty list means every rule held.

    This is what the claims audit binds to, so the published sentence fails the
    build the moment a regex edit turns an untested marker into a negative.
    """
    problems: List[str] = []

    map_names = {m.name for m in INDICATIONS[EGFR_NSCLC_CNS.id].resistance}
    missing = sorted(map_names - set(ALIASES))
    if missing:
        problems.append(f"alias table has no spelling for: {missing}")

    for label, text, expected in _SELFTEST:
        parsed = parse_report(text)
        by_name = {r.mechanism: r.status for r in parsed.readings}
        for mechanism, want in expected.items():
            got = by_name.get(mechanism)
            if got != want:
                problems.append(f"{label}: {mechanism} expected {want}, got {got}")
        # Structural invariants, independent of the fixture.
        if not set(parsed.detected) <= set(parsed.profile.tested):
            problems.append(f"{label}: a detected mechanism is missing from `tested`")
        overlaps = set(parsed.profile.tested) & set(parsed.not_assessed)
        if overlaps:
            problems.append(f"{label}: not-assessed mechanisms were recorded as tested: {sorted(overlaps)}")
        for r in parsed.readings:
            if r.mechanism not in map_names:
                problems.append(f"{label}: reading names a mechanism outside the map: {r.mechanism}")

    # The rule this module exists for, stated as a property rather than a fixture:
    # no insufficiency phrasing may ever produce a negative.
    for phrase in (
        "not tested",
        "not assessed",
        "not performed",
        "pending",
        "QNS",
        "insufficient tumour",
        "not on panel",
    ):
        parsed = parse_report(f"EGFR C797S: {phrase}.\n")
        status = {r.mechanism: r.status for r in parsed.readings}["EGFR C797S"]
        if status == STATUS_TESTED_NEGATIVE:
            problems.append(f"{phrase!r} was read as a negative result")

    return problems


def report_intake_provenance() -> Dict[str, EvidenceStatus]:
    return {
        "text_to_profile_is_deterministic": EvidenceStatus.ESTABLISHED,
        "untested_is_never_read_as_negative": EvidenceStatus.ESTABLISHED,
        "parser_understands_every_report_format": EvidenceStatus.PROVEN_FAILED,
        "parsed_profile_matches_the_assay": EvidenceStatus.UNKNOWN,
    }


def what_report_intake_cannot_show() -> List[str]:
    return [
        "that the report is complete: a test the clinician did not order is absent from "
        "the text entirely, and this module cannot see it",
        "that an assay was adequate: limit of detection, tumour fraction, panel breadth "
        "and allele fraction are not read, so a reported negative may be a technical one",
        "that the text was read correctly in every case: phrasing outside the admitted "
        "patterns lands in unread_lines, and those lines are shown rather than guessed at",
        "that a detected mechanism is the one driving progression: co-occurrence is not "
        "causation and this module does not rank mechanisms",
        "anything about the patient: no outcome, no survival, no recommendation",
    ]
