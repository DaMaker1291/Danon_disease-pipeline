"""
The coverage analysis, checked against the record it reads and the parser it
reuses -- and against the sentences it is not allowed to print.

The numbers are the recorded probe's, not a second opinion: a coverage fraction
that drifts from the artifact is the failure this test exists to catch. The
disclaimer tests are not style: a coverage number presented without its
"selected series, not prevalence" limit is a prevalence claim wearing a
measurement's clothes.
"""

from __future__ import annotations

import json
import os

import pytest

from danon import coverage_analysis
from danon.coverage_analysis import (
    cohort_vs_parser_gap,
    coverage_summary,
    mechanism_evidence_table,
    parser_gap_analysis,
    print_coverage_report,
)
from danon.provenance import EvidenceStatus

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = os.path.join(ROOT, "outputs_real", "triage_cohort.json")

REPORT = (
    "EGFR exon 19 deletion detected.\n"
    "T790M detected.\n"
    "C797S: not tested.\n"
    "MET amplification detected.\n"
)


@pytest.fixture(scope="module")
def record():
    with open(RECORD, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# The numbers are the record's
# --------------------------------------------------------------------------- #


def test_the_summary_reproduces_the_recorded_summary(record) -> None:
    summary = coverage_summary()
    recorded = record["summary"]
    assert summary["n_samples"] == recorded["n_samples"]
    assert summary["n_egfr_mutant_samples"] == recorded["n_egfr_mutant_samples"]
    assert summary["map_named_events"] == recorded["map_named_events"]
    assert summary["map_unnamed_events"] == recorded["map_unnamed_events"]
    assert summary["map_coverage_fraction"] == pytest.approx(
        recorded["map_coverage_fraction"]
    )


def test_the_gap_is_reported_by_gene_and_adds_up(record) -> None:
    summary = coverage_summary()
    assert summary["gaps_by_gene"] == record["summary"]["unnamed_by_gene"]
    assert sum(summary["gaps_by_gene"].values()) == summary["map_unnamed_events"]
    assert summary["total_gap_samples"] == summary["map_unnamed_events"]


def test_the_map_is_measured_but_not_complete() -> None:
    summary = coverage_summary()
    assert summary["coverage_is_a_measurement"] is True
    assert summary["coverage_is_a_prevalence"] is False
    assert 0.0 < summary["map_coverage_fraction"] < 1.0


def test_a_missing_record_is_reported_as_not_recorded(monkeypatch) -> None:
    def missing(*_args, **_kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(coverage_analysis, "_load_triage_cohort", missing)
    summary = coverage_summary()
    assert summary["status"] == "not_recorded"
    assert summary["coverage_is_a_measurement"] is False
    assert "triage_cohort.json" in summary["why"]


# --------------------------------------------------------------------------- #
# The per-mechanism table
# --------------------------------------------------------------------------- #


def test_the_table_has_one_row_per_map_mechanism_plus_the_gap_genes() -> None:
    rows = mechanism_evidence_table()
    named = [r for r in rows if r["named_by_map"]]
    gap = [r for r in rows if not r["named_by_map"]]
    assert len(named) == 6
    assert {r["mechanism"] for r in gap} == {"NRAS", "CCND1", "FGFR1"}


def test_named_bypass_counts_reproduce_the_recorded_total() -> None:
    rows = mechanism_evidence_table()
    resistance = {"EGFR T790M", "EGFR C797S"}
    bypass = sum(
        r["cohort_samples_observed"]
        for r in rows
        if r["named_by_map"] and r["mechanism"] not in resistance
    )
    assert bypass == 154


def test_the_gap_rows_reproduce_the_unnamed_total() -> None:
    rows = mechanism_evidence_table()
    gap = sum(r["cohort_samples_observed"] for r in rows if not r["named_by_map"])
    assert gap == 21
    counts = {r["mechanism"]: r["cohort_samples_observed"] for r in rows if not r["named_by_map"]}
    assert counts == {"NRAS": 9, "CCND1": 6, "FGFR1": 6}


def test_a_mechanism_the_probe_cannot_observe_is_a_stated_zero() -> None:
    rows = {r["mechanism"]: r for r in mechanism_evidence_table()}
    sclc = rows["histologic transformation to SCLC"]
    assert sclc["cohort_samples_observed"] == 0
    assert sclc["observed_by"] == []
    assert "no gene to count" in sclc["note"]


def test_the_published_tier_is_the_dossier_tier_not_a_cohort_finding() -> None:
    vocabulary = {status.value for status in EvidenceStatus}
    rows = mechanism_evidence_table()
    for row in rows:
        assert row["evidence"] in vocabulary
    by_name = {r["mechanism"]: r for r in rows}
    assert by_name["EGFR T790M"]["evidence"] == EvidenceStatus.ESTABLISHED.value
    assert by_name["EGFR C797S"]["evidence"] == EvidenceStatus.EMERGING_HUMAN.value


def test_a_gap_row_carries_no_countermeasure() -> None:
    for row in mechanism_evidence_table():
        if not row["named_by_map"]:
            assert row["countermeasure"] == ""
            assert row["evidence"] == EvidenceStatus.UNKNOWN.value


# --------------------------------------------------------------------------- #
# The parser side
# --------------------------------------------------------------------------- #


def test_a_gap_stays_a_gap_in_the_parser_analysis() -> None:
    analysis = parser_gap_analysis(REPORT)
    assert "EGFR C797S" in analysis["not_assessed"]
    assert "EGFR C797S" not in analysis["tested_negative"]
    assert "not tested" in analysis["mechanism_evidence"]["EGFR C797S"]


def test_detected_mechanisms_carry_their_source_line() -> None:
    analysis = parser_gap_analysis(REPORT)
    assert "EGFR T790M" in analysis["detected"]
    assert "T790M detected" in analysis["mechanism_evidence"]["EGFR T790M"]
    assert analysis["mechanism_reasons"]["EGFR T790M"]


def test_the_parser_analysis_counts_add_up() -> None:
    analysis = parser_gap_analysis(REPORT)
    assert analysis["n_detected"] == len(analysis["detected"])
    assert analysis["n_not_assessed"] == len(analysis["not_assessed"])
    assert analysis["n_tested_negative"] == len(analysis["tested_negative"])


# --------------------------------------------------------------------------- #
# The two views reconciled
# --------------------------------------------------------------------------- #


def test_the_reconciliation_names_the_gap_genes_the_report_never_mentions() -> None:
    recon = cohort_vs_parser_gap(report_text=REPORT)
    missing = set(recon["reconciliation"]["cohort_gap_genes_not_mentioned_in_parser"])
    assert {"NRAS", "CCND1", "FGFR1"} <= missing


def test_the_reconciliation_carries_both_sides() -> None:
    recon = cohort_vs_parser_gap(report_text=REPORT)
    assert recon["cohort"]["n_samples"] == 2943
    assert recon["parser"]["n_detected"] >= 1
    assert set(recon["reconciliation"]) == {
        "cohort_named_mechanisms_found_in_parser",
        "cohort_gap_genes_also_gap_in_parser",
        "cohort_gap_genes_not_mentioned_in_parser",
        "parser_detected_but_cohort_unnamed",
        "parser_negative_but_cohort_named",
    }


def test_no_report_text_means_no_parser_section() -> None:
    recon = cohort_vs_parser_gap()
    assert recon["parser"] == {}
    assert recon["cohort"]["n_samples"] == 2943


# --------------------------------------------------------------------------- #
# The printed report
# --------------------------------------------------------------------------- #


def test_the_report_prints_the_mechanism_table(capsys) -> None:
    print_coverage_report(REPORT)
    out = capsys.readouterr().out
    assert "Mechanisms and the evidence behind them" in out
    assert "histologic transformation to SCLC" in out
    assert "'published' is the literature tier" in out


def test_the_report_prints_the_gap_it_measured(capsys) -> None:
    print_coverage_report(REPORT)
    out = capsys.readouterr().out
    assert "2943" in out
    assert "NRAS: 9" in out
    assert "88.0%" in out


def test_the_report_carries_all_three_limits(capsys) -> None:
    print_coverage_report(REPORT)
    out = capsys.readouterr().out
    assert "SELECTED SERIES" in out
    assert "does NOT mean the mechanism is absent" in out
    assert "does NOT predict outcomes" in out


def test_the_report_never_prints_a_survival_or_cure_claim(capsys) -> None:
    print_coverage_report(REPORT)
    out = capsys.readouterr().out.lower()
    for forbidden in ("will cure", "guaranteed cure", "improves survival", "cure rate"):
        assert forbidden not in out


# --------------------------------------------------------------------------- #
# What the UI renders: the same table, plus the bytes behind it
# --------------------------------------------------------------------------- #


def test_the_dossier_summary_carries_the_mechanism_table() -> None:
    """The screen and the terminal must not disagree about the mechanisms.

    ``triage_cohort_summary`` is what the dossier artifact ships, so a row that
    exists only in ``mechanism_evidence_table`` would be a table a reader of the
    app never sees -- and the gap rows are the part worth seeing.
    """
    from danon.triage_validation import triage_cohort_summary

    summary = triage_cohort_summary()
    rows = summary["mechanism_rows"]
    assert rows == mechanism_evidence_table()
    assert [r["mechanism"] for r in rows if not r["named_by_map"]] == [
        "CCND1",
        "FGFR1",
        "NRAS",
    ]


def test_the_dossier_summary_names_the_bytes_behind_the_numbers() -> None:
    """A coverage number with no recorded response digests is not auditable."""
    from danon.triage_validation import pipeline_record, triage_cohort_summary

    pipeline = triage_cohort_summary()["pipeline"]
    assert pipeline["status"] == "recorded"
    # The committed record is the one-off probe's; the pipeline re-derives it.
    # A pipeline record that replaced the old numbers would hide that the two
    # paths disagreed, so the comparison is the assertion.
    assert pipeline["reproduces_committed_record"] is True
    assert pipeline["disagreements"] == []
    assert pipeline["n_requests"] == len(pipeline["requests"]) == 6
    assert all(len(r["payload_sha256"]) == 64 for r in pipeline["requests"])
    assert pipeline["n_from_network"] + pipeline["n_from_cache"] == 6


def test_a_missing_pipeline_record_is_reported_not_omitted(tmp_path) -> None:
    from danon.triage_validation import pipeline_record

    block = pipeline_record(path=str(tmp_path / "absent.json"))
    assert block["status"] == "not_recorded"
    assert "pipeline_run.json" in block["why"]


def test_a_disagreeing_pipeline_run_is_reported_as_disagreeing(tmp_path) -> None:
    """The verdict has to be able to come out 'no', or it is decoration."""
    from danon.triage_validation import pipeline_record

    run = json.load(open(os.path.join(ROOT, "outputs_real", "pipeline_run.json")))
    run["summary"]["map_named_events"] += 1
    path = tmp_path / "pipeline_run.json"
    path.write_text(json.dumps(run), encoding="utf-8")

    block = pipeline_record(path=str(path))
    assert block["reproduces_committed_record"] is False
    assert any("map_named_events" in d for d in block["disagreements"])
