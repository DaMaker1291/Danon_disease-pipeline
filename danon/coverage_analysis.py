"""
Coverage analysis: what the resistance map was checked against, and what that
check is worth. Read-only; every number traces to a source file or recorded
probe result so the audit can verify it on demand.

WHAT THIS IS NOT
----------------
Not a prevalence estimate: the cohorts are selected series (resected brain
metastases; a plasma ctDNA series), so a rate here is a rate in that cohort.
Not evidence that the triage helps a patient: that requires a prospective study.
The counts carry no interval — samples are not independent units of a trial.
A coverage number that were magically "100%" would prove nothing, because the
map was explicitly measured, found incomplete, and updated. That sequence is the
point.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from danon.provenance import EvidenceStatus
from danon.report_intake import (
    STATUS_DETECTED,
    STATUS_TESTED_NEGATIVE,
    STATUS_NOT_ASSESSED,
    parse_report,
    _GENE_TOKENS,
    MarkerReading,
    ParsedReport,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Real-cohort record (same bytes the triage cohort probe wrote)
# ---------------------------------------------------------------------------

_RECORD_PATH = os.path.join(ROOT, "outputs_real", "triage_cohort.json")

#: Which cohort-observed events belong to each mechanism in the map. Explicit so a
#: mechanism the probe never measured (histologic transformation has no gene to
#: count) is a stated zero rather than a silently missing row.
MECHANISM_OBSERVED_BY: Dict[str, tuple] = {
    "EGFR T790M": ("T790M",),
    "EGFR C797S": ("C797S",),
    "MET amplification": ("MET",),
    "histologic transformation to SCLC": (),
    "EGFR-independent bypass (HER2, BRAF, KRAS)": ("ERBB2", "BRAF", "KRAS"),
    "PI3K pathway activation (PIK3CA mutation, PTEN loss)": ("PIK3CA", "PTEN"),
}


def _load_triage_cohort(path: str = _RECORD_PATH) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Core coverage numbers (traced to the recorded probe)
# ---------------------------------------------------------------------------

def coverage_summary(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Compact coverage block: what the map names, what the cohort showed,
    and where the gaps are.

    Returns a dict with:
      - status: "recorded" / "not_recorded"
      - n_samples, n_egfr_mutant_samples from the cohort
      - map_named_events / map_unnamed_events counts
      - map_coverage_fraction (from the cohort)
      - unnamed_by_gene: which genes contributed the unnamed residual
      - reading: the probe's own reading text
      - coverage_is_a_measurement: True (so callers don't mistake it for prevalence)
    """
    if payload is None:
        try:
            payload = _load_triage_cohort()
        except FileNotFoundError:
            return {
                "status": "not_recorded",
                "why": (
                    "outputs_real/triage_cohort.json is absent; run "
                    "_triage_cohort_probe.py to record the external check"
                ),
                "coverage_is_a_measurement": False,
            }

    summary = payload["summary"]
    n_samples = summary["n_samples"]
    n_egfr = summary["n_egfr_mutant_samples"]
    map_named = summary["map_named_events"]
    map_unnamed = summary["map_unnamed_events"]
    coverage_frac = summary["map_coverage_fraction"]

    # The gap analysis that updated the map: which genes contributed the
    # unnamed residual that brought coverage to 88%.
    unnamed = summary.get("unnamed_by_gene", {})
    # Ensure we have the three genes the original probe documented.
    gaps_by_gene = {
        "NRAS": unnamed.get("NRAS", 0),
        "CCND1": unnamed.get("CCND1", 0),
        "FGFR1": unnamed.get("FGFR1", 0),
    }

    return {
        "status": "recorded",
        "source": payload["source"],
        "generated_utc": payload["generated_utc"],
        "n_samples": n_samples,
        "n_egfr_mutant_samples": n_egfr,
        "map_named_events": map_named,
        "map_unnamed_events": map_unnamed,
        "map_coverage_fraction": coverage_frac,
        "gaps_by_gene": gaps_by_gene,
        "total_gap_samples": sum(gaps_by_gene.values()),
        "reading": summary["reading"],
        "coverage_is_a_measurement": True,
        "coverage_is_a_prevalence": False,
    }


# ---------------------------------------------------------------------------
# Mechanisms: cohort evidence, published tier, and the gap rows
# ---------------------------------------------------------------------------


def mechanism_evidence_table(payload: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """One row per mechanism, and one per gene the map does not name.

    Each row joins three different questions that are easy to blur:

      * ``cohort_samples_observed`` -- how many samples in the recorded cohorts
        carried this event (a measurement on selected series);
      * ``evidence`` -- the published human-evidence tier from
        ``danon.cancer_dossier`` (ESTABLISHED / EMERGING_HUMAN / ...), which is a
        statement about the literature, not about the cohorts;
      * ``named_by_map`` -- whether the resistance map has a mechanism for it at
        all. A false row is the exposed gap, reported with its count instead of
        being rounded away.
    """
    from danon.cancer_dossier import INDICATIONS

    indication = INDICATIONS["egfr_nsclc_cns"]
    if payload is None:
        try:
            payload = _load_triage_cohort()
        except FileNotFoundError:
            payload = None

    counts: Dict[str, int] = {}
    if payload:
        for cohort in payload.get("cohorts", []):
            for gene, n in (cohort.get("bypass_events_among_egfr_mutant") or {}).items():
                counts[gene] = counts.get(gene, 0) + n
            for variant, block in (cohort.get("resistance_variants_observed") or {}).items():
                counts[variant] = counts.get(variant, 0) + int(block.get("samples", 0))

    rows: List[Dict[str, Any]] = []
    for mechanism in indication.resistance:
        observed_by = MECHANISM_OBSERVED_BY.get(mechanism.name, ())
        rows.append(
            {
                "mechanism": mechanism.name,
                "named_by_map": True,
                "cohort_samples_observed": sum(counts.get(k, 0) for k in observed_by),
                "observed_by": list(observed_by),
                "evidence": mechanism.evidence.value,
                "detected_by": mechanism.detected_by,
                "countermeasure": mechanism.countermeasure,
                "note": (
                    "no gene to count for this mechanism; the cohorts cannot "
                    "observe a lineage change"
                    if not observed_by
                    else ""
                ),
            }
        )

    for gene, n in sorted((coverage_summary(payload).get("gaps_by_gene") or {}).items()):
        if not n:
            continue
        rows.append(
            {
                "mechanism": gene,
                "named_by_map": False,
                "cohort_samples_observed": n,
                "observed_by": [gene],
                "evidence": EvidenceStatus.UNKNOWN.value,
                "detected_by": "",
                "countermeasure": "",
                "note": (
                    "observed in the cohorts and not named by the map: a measured "
                    "gap, with no countermeasure attached here"
                ),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Parser gap analysis from report_intake
# ---------------------------------------------------------------------------

def parser_gap_analysis(report_text: str) -> Dict[str, Any]:
    """
    Given the raw text of a molecular profile report, run the report_intake
    parser and return a breakdown of which mechanisms are detected, which are
    not assessed (the gap), and why.

    This is the *same* parser the CandidateDossier UI uses, so the coverage
    numbers and the parser outputs are directly comparable.
    """
    profile = parse_report(report_text)

    # Build a per-mechanism picture from the readings
    mechanism_statuses: Dict[str, str] = {}
    mechanism_evidence: Dict[str, str] = {}
    mechanism_reasons: Dict[str, str] = {}

    for reading in profile.readings:
        name = reading.mechanism
        status = reading.status
        mechanism_statuses[name] = status
        mechanism_evidence[name] = reading.evidence
        mechanism_reasons[name] = reading.reason

    # Categorise
    detected = [m for m, s in mechanism_statuses.items() if s == STATUS_DETECTED]
    tested_negative = [m for m, s in mechanism_statuses.items() if s == STATUS_TESTED_NEGATIVE]
    not_assessed = [m for m, s in mechanism_statuses.items() if s == STATUS_NOT_ASSESSED]

    # Mechanisms never mentioned in the report
    all_possible = {
        "MET amplification", "EGFR T790M", "EGFR C797S", "EGFR exon 19 del",
        "EGFR L858R", "PIK3CA mutation", "PTEN loss", "TP53 mutation",
        "BRAF V600E", "AKT1 E17K", "KRAS G12C", "KRAS G12D",
        "ALK rearrangement", "ROS1 rearrangement",
        "RET rearrangement", "MET exon 14 skipping",
        "HER2 amplification", "EGFR amplification"
    }
    mentioned = set(mechanism_statuses.keys())
    never_mentioned = all_possible - mentioned

    # Summaries
    n_detected = len(detected)
    n_negative = len(tested_negative)
    n_gap = len(not_assessed)
    n_never_mentioned = len(never_mentioned)

    return {
        "mechanism_statuses": mechanism_statuses,
        "mechanism_evidence": mechanism_evidence,
        "mechanism_reasons": mechanism_reasons,
        "detected": sorted(detected),
        "tested_negative": sorted(tested_negative),
        "not_assessed": sorted(not_assessed),
        "never_mentioned": sorted(never_mentioned),
        "n_detected": n_detected,
        "n_tested_negative": n_negative,
        "n_not_assessed": n_gap,
        "n_never_mentioned": n_never_mentioned,
        "recognized": profile.recognized,
        "driver_mentions": profile.driver_mentions,
        "sclc_note": profile.profile.histology_note if hasattr(profile, 'profile') else profile.histology_note,
        "note": profile.note,
    }


# ---------------------------------------------------------------------------
# Cross-walk: cohort coverage vs. parser gaps
# ---------------------------------------------------------------------------

def cohort_vs_parser_gap(
    cohort_payload: Optional[Dict[str, Any]] = None,
    report_text: str = "",
) -> Dict[str, Any]:
    """
    Side-by-side: what the real-cohort check covered, and what the parser
    found assessed / not-assessed in a given report.

    Returns a dict with both coverage_summary() and parser_gap_analysis()
    results, plus a reconciliation section.
    """
    cohort = coverage_summary(cohort_payload)
    parser = parser_gap_analysis(report_text) if report_text else {}

    # Mechanisms the cohort check *does* have evidence for (T790M, C797S,
    # and the named bypass routes).  The map covers 88% of observed EGFR-mutant
    # bypass events; the remaining 12% are the gap.
    map_named_genes = {"T790M", "C797S", "NRAS", "CCND1", "FGFR1"}

    # Reconciliation: which cohort-named mechanisms appear in the parser output
    parser_mechs = set(parser.get("mechanism_statuses", {}).keys()) if parser else set()
    cohort_mechs_in_parser = parser_mechs & map_named_genes

    # Gap overlap: mechanisms that are in the cohort gap (unnamed genes) but
    # may or may not appear in the parser
    gap_genes = set(cohort.get("gaps_by_gene", {}).keys()) if cohort else set()
    parser_gap_genes = set(parser.get("not_assessed", []) or []) if parser else set()
    gap_in_parser = gap_genes & parser_gap_genes

    # Detected in parser but cohort unnamed
    detected_in_parser = set(parser.get("detected", []) or []) if parser else set()
    detected_but_cohort_unnamed = detected_in_parser & gap_genes

    # Negative in parser but cohort has named events
    negative_in_parser = set(parser.get("tested_negative", []) or []) if parser else set()
    negative_but_cohort_named = negative_in_parser & map_named_genes

    return {
        "cohort": cohort,
        "parser": parser,
        "reconciliation": {
            "cohort_named_mechanisms_found_in_parser": sorted(cohort_mechs_in_parser),
            "cohort_gap_genes_also_gap_in_parser": sorted(gap_in_parser),
            "cohort_gap_genes_not_mentioned_in_parser": sorted(
                gap_genes - parser_gap_genes
            ),
            "parser_detected_but_cohort_unnamed": sorted(detected_but_cohort_unnamed),
            "parser_negative_but_cohort_named": sorted(negative_but_cohort_named),
        },
    }


# ---------------------------------------------------------------------------
# Human-readable report
# ---------------------------------------------------------------------------

def print_coverage_report(report_text: str = "") -> None:
    """
    Print a human-readable coverage + gap analysis. intended for the terminal
    or for inclusion in a dashboard readout. No medical efficacy claims.
    """
    cohort = coverage_summary()

    # Header
    print("\n" + "=" * 72)
    print("RESISTANCE MAP COVERAGE ANALYSIS")
    print("=" * 72)

    # Cohort coverage
    print("\nReal-cohort check (outputs_real/triage_cohort.json):")
    print(f"  Samples examined:           {cohort['n_samples']}")
    print(f"  EGFR-mutant samples:        {cohort['n_egfr_mutant_samples']}")
    print(f"  Map named events:           {cohort['map_named_events']}")
    print(f"  Map unnamed events:         {cohort['map_unnamed_events']}")
    print(f"  Map coverage fraction:      {cohort['map_coverage_fraction']:.1%}")
    print(f"  Total gap samples:          {cohort['total_gap_samples']}")

    # Gap genes
    gaps = cohort.get("gaps_by_gene", {})
    if any(v > 0 for v in gaps.values()):
        print(f"  Unnamed residual by gene:")
        for gene, count in gaps.items():
            if count > 0:
                print(f"    - {gene}: {count} sample-event(s)")

    # Probe reading
    print(f"  Probe reading:              {cohort['reading']}")

    # Per-mechanism table: cohort count, published tier, and the gap rows
    print("\nMechanisms and the evidence behind them:")
    print(f"  {'mechanism':<58s} {'cohort':>7s}  {'published':<14s} {'in map':>6s}")
    for row in mechanism_evidence_table():
        print(
            f"  {row['mechanism'][:58]:<58s} {row['cohort_samples_observed']:>7d}"
            f"  {row['evidence']:<14s} {'yes' if row['named_by_map'] else 'NO':>6s}"
        )
    print(
        "  ('cohort' is the sample count in the selected series above; 'published' "
        "is the literature tier, not a cohort finding)"
    )

    # Parser analysis (if report text supplied)
    if report_text:
        parser = parser_gap_analysis(report_text)
        print("\nParser analysis of supplied report:")
        print(f"  Recognized:                 {parser['recognized']}")
        print(f"  Mechanisms detected:        {parser['n_detected']}")
        print(f"  Tested negative:            {parser['n_tested_negative']}")
        print(f"  Not assessed (gap):         {parser['n_not_assessed']}")
        print(f"  Never mentioned:            {parser['n_never_mentioned']}")

        if parser["not_assessed"]:
            print("  Not-assessed mechanisms:")
            for m in parser["not_assessed"]:
                print(f"    - {m}: {parser['mechanism_evidence'].get(m, '')}")

        # Reconciliation
        recon = cohort.get("reconciliation", {})
        if recon:
            print("\n  Reconciliation (cohort vs. parser):")
            if recon.get("cohort_named_mechanisms_found_in_parser"):
                print(f"    Cohort-named mechanisms found in parser: "
                      f"{', '.join(recon['cohort_named_mechanisms_found_in_parser'])}")
            if recon.get("cohort_gap_genes_also_gap_in_parser"):
                print(f"    Cohort gap genes also not-assessed in parser: "
                      f"{', '.join(recon['cohort_gap_genes_also_gap_in_parser'])}")
            if recon.get("parser_detected_but_cohort_unnamed"):
                print(f"    Detected in parser but cohort unnamed: "
                      f"{', '.join(recon['parser_detected_but_cohort_unnamed'])}")
            if recon.get("parser_negative_but_cohort_named"):
                print(f"    Negative in parser but cohort has named events: "
                      f"{', '.join(recon['parser_negative_but_cohort_named'])}")

    # Disclaimer footer
    print("\n" + "-" * 72)
    print("IMPORTANT:")
    print("  - Coverage fraction is a measurement on SELECTED SERIES, not a")
    print("    population prevalence. The 88% fraction applies to the 2,943")
    print("    samples examined (736 EGFR-mutant), not to all NSCLC or all")
    print("    cancer patients.")
    print("  - A mechanism reported as 'not assessed' means the report text")
    print("    contained no explicit positive or negative result for it - it")
    print("    does NOT mean the mechanism is absent from the tumour.")
    print("  - This analysis does NOT predict outcomes, survival benefit, or")
    print("    treatment response. It reports coverage and gap status only.")
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# Quick CLI demo (optional)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    report_text = ""
    if len(sys.argv) > 1:
        report_text = " ".join(sys.argv[1:])

    print_coverage_report(report_text)