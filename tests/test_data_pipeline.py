"""
The pipeline's contracts: a cache that cannot be mistaken for an empty cohort,
a measurement that is pure and testable offline, and a record that says where
each answer came from.

No test here touches the network. The transport is injected, so a fetch is a
function call over a fixture and an offline replay is the same call against
bytes the test wrote.
"""

from __future__ import annotations

import json
import os

import pytest

from danon.data_pipeline import (
    AMPLIFICATION_CODE,
    DEFAULT_PANEL,
    CacheMiss,
    CbioPortalPipeline,
    FileCache,
    RequestSpec,
    measure_from_records,
    measure_study,
    what_a_cohort_count_cannot_show,
    write_run_record,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = os.path.join(ROOT, "outputs_real", "triage_cohort.json")


def fake_transport(payload_by_url):
    """A transport that answers from a dict. Missing url raises, never returns []."""

    def _transport(spec: RequestSpec):
        if spec.url not in payload_by_url:
            raise RuntimeError(f"unexpected request {spec.url}")
        return payload_by_url[spec.url]

    return _transport


# --------------------------------------------------------------------------- #
# The panel is the map's, not a parallel table
# --------------------------------------------------------------------------- #


def test_the_panel_matches_the_recorded_cohort_query() -> None:
    with open(RECORD, encoding="utf-8") as fh:
        query = json.load(fh)["query"]
    assert DEFAULT_PANEL.entrez == query["entrez_gene_ids"]
    assert sorted(DEFAULT_PANEL.named) == sorted(query["named_by_the_map"])
    assert sorted(DEFAULT_PANEL.controls) == sorted(
        query["control_gene_not_named_by_the_map"]
    )
    assert list(DEFAULT_PANEL.resistance_variants) == query["resistance_variants_probed"]


def test_the_panel_has_a_control_gene() -> None:
    """Without a control, coverage is the fraction of the map's genes the map
    names -- a tautology rather than a measurement."""
    assert DEFAULT_PANEL.controls
    assert DEFAULT_PANEL.named
    assert not set(DEFAULT_PANEL.named) & set(DEFAULT_PANEL.controls)


# --------------------------------------------------------------------------- #
# The measurement, offline
# --------------------------------------------------------------------------- #


def _synthetic():
    samples = ["S1", "S2", "S3", "S4"]
    mutations = [
        # EGFR-mutant: S1 and S2
        {"sampleId": "S1", "entrezGeneId": 1956, "mutationType": "Missense_Mutation", "proteinChange": "T790M"},
        {"sampleId": "S2", "entrezGeneId": 1956, "mutationType": "Missense_Mutation", "proteinChange": "L858R"},
        # named bypass route: BRAF in an EGFR-mutant sample
        {"sampleId": "S1", "entrezGeneId": 673, "mutationType": "Missense_Mutation", "proteinChange": "V600E"},
        # control gene, not named by the map: NRAS in an EGFR-mutant sample
        {"sampleId": "S2", "entrezGeneId": 4893, "mutationType": "Missense_Mutation", "proteinChange": "Q61K"},
        # a silent call must not be counted as a bypass event
        {"sampleId": "S1", "entrezGeneId": 4233, "mutationType": "Silent"},
        # a non-EGFR-mutant sample's event must not enter the bypass counts
        {"sampleId": "S3", "entrezGeneId": 5290, "mutationType": "Missense_Mutation"},
    ]
    amplifications = [
        {"sampleId": "S2", "entrezGeneId": 4233, "alteration": AMPLIFICATION_CODE},
        {"sampleId": "S3", "entrezGeneId": 595, "alteration": AMPLIFICATION_CODE},
        # a gain (not an amplification) must not be counted
        {"sampleId": "S1", "entrezGeneId": 2260, "alteration": 1},
    ]
    return samples, mutations, amplifications


def test_the_measurement_splits_named_from_unnamed_events() -> None:
    samples, mutations, amplifications = _synthetic()
    out = measure_from_records(
        samples, mutations, amplifications, study_id="synthetic"
    )
    assert out["n_samples"] == 4
    assert out["n_egfr_mutant_samples"] == 2
    # named: MET (S2), BRAF (S1); unnamed: NRAS (S2)
    assert out["map_named_events"] == 2
    assert out["map_unnamed_events"] == 1
    assert out["unnamed_genes"] == ["NRAS"]
    assert out["map_coverage_fraction"] == pytest.approx(2 / 3, abs=1e-4)


def test_the_measurement_counts_only_high_level_amplifications() -> None:
    out = measure_from_records(
        ["S1", "S2"],
        [
            {"sampleId": "S1", "entrezGeneId": 1956, "mutationType": "Missense_Mutation", "proteinChange": "L858R"},
            {"sampleId": "S2", "entrezGeneId": 1956, "mutationType": "Missense_Mutation", "proteinChange": "L858R"},
        ],
        [{"sampleId": "S2", "entrezGeneId": 4233, "alteration": 1}],
    )
    assert out["bypass_events_among_egfr_mutant"] == {}
    assert out["map_named_events"] == 0


def test_silent_calls_are_dropped_before_counting() -> None:
    samples, mutations, amplifications = _synthetic()
    out = measure_from_records(samples, mutations, amplifications)
    # MET's mutation row is Silent, so MET's only contribution is the S2 amplification
    assert out["bypass_events_among_egfr_mutant"]["MET"] == 1


def test_resistance_variants_are_counted_among_egfr_mutant_samples() -> None:
    samples, mutations, amplifications = _synthetic()
    out = measure_from_records(samples, mutations, amplifications)
    assert out["resistance_variants_observed"]["T790M"]["samples"] == 1
    assert out["resistance_variants_observed"]["C797S"]["samples"] == 0


def test_the_measurement_returns_no_outcome_field() -> None:
    """Counts and coverage only. No response, benefit or survival key may appear."""
    samples, mutations, amplifications = _synthetic()
    payload = json.dumps(measure_from_records(samples, mutations, amplifications))
    for forbidden in ("survival", "response", "benefit", "hazard", "outcome"):
        assert forbidden not in payload.lower()


def test_a_cohort_with_no_events_reports_none_rather_than_zero_coverage() -> None:
    out = measure_from_records([], [], [])
    assert out["map_coverage_fraction"] is None
    assert out["n_samples"] == 0


# --------------------------------------------------------------------------- #
# The cache
# --------------------------------------------------------------------------- #


def test_a_cached_response_replays_offline(tmp_path) -> None:
    url = "https://example.invalid/sample-lists/study_all/sample-ids"
    cache_dir = str(tmp_path / "cache")

    online = CbioPortalPipeline(
        cache_dir, base="https://example.invalid", transport=fake_transport({url: ["S1", "S2"]})
    )
    assert online.sample_ids("study") == ["S1", "S2"]
    assert online.records[-1].source == "network"

    offline = CbioPortalPipeline(cache_dir, base="https://example.invalid", offline=True)
    assert offline.sample_ids("study") == ["S1", "S2"]
    assert offline.records[-1].source == "cache"


def test_offline_with_no_cache_raises_instead_of_returning_an_empty_cohort(tmp_path) -> None:
    pipeline = CbioPortalPipeline(
        str(tmp_path / "cache"), base="https://example.invalid", offline=True
    )
    with pytest.raises(CacheMiss):
        pipeline.sample_ids("study")


def test_a_network_failure_falls_back_to_the_cache_and_says_so(tmp_path) -> None:
    url = "https://example.invalid/sample-lists/study_all/sample-ids"
    cache_dir = str(tmp_path / "cache")
    CbioPortalPipeline(
        cache_dir, base="https://example.invalid", transport=fake_transport({url: ["S1"]})
    ).sample_ids("study")

    def broken(_spec):
        raise RuntimeError("connection refused")

    pipeline = CbioPortalPipeline(cache_dir, base="https://example.invalid", transport=broken)
    assert pipeline.sample_ids("study") == ["S1"]
    sources = [r.source for r in pipeline.records]
    assert any(s == "cache_fallback" for s in sources)
    assert any(s.startswith("network_failed") for s in sources)


def test_a_network_failure_with_no_cache_propagates(tmp_path) -> None:
    def broken(_spec):
        raise RuntimeError("connection refused")

    pipeline = CbioPortalPipeline(
        str(tmp_path / "cache"), base="https://example.invalid", transport=broken
    )
    with pytest.raises(RuntimeError):
        pipeline.sample_ids("study")


def test_the_cache_index_records_a_payload_digest_and_count(tmp_path) -> None:
    cache = FileCache(str(tmp_path / "cache"))
    spec = RequestSpec("https://example.invalid/x")
    cache.put(spec, [{"a": 1}, {"a": 2}])
    entry = cache.entries()[spec.key]
    assert entry["n_records"] == 2
    assert len(entry["payload_sha256"]) == 64


def test_an_empty_response_is_cached_as_empty_not_as_a_miss(tmp_path) -> None:
    cache = FileCache(str(tmp_path / "cache"))
    spec = RequestSpec("https://example.invalid/empty")
    cache.put(spec, [])
    assert cache.get(spec) == []


# --------------------------------------------------------------------------- #
# measure_study and the run record
# --------------------------------------------------------------------------- #


def test_measure_study_refuses_a_cohort_of_zero(tmp_path) -> None:
    url = "https://example.invalid/sample-lists/study_all/sample-ids"
    pipeline = CbioPortalPipeline(
        str(tmp_path / "cache"), base="https://example.invalid", transport=fake_transport({url: []})
    )
    with pytest.raises(RuntimeError, match="no sample ids"):
        measure_study("study", "label", pipeline)


def test_the_run_record_carries_provenance_and_refusals(tmp_path) -> None:
    samples, mutations, amplifications = _synthetic()
    cohort = measure_from_records(
        samples, mutations, amplifications, study_id="synthetic", label="synthetic"
    )
    pipeline = CbioPortalPipeline(str(tmp_path / "cache"))
    path = str(tmp_path / "run.json")
    payload = write_run_record(
        path, studies=(("synthetic", "synthetic"),), cohorts=[cohort], pipeline=pipeline
    )
    on_disk = json.load(open(path, encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(payload))
    assert on_disk["summary"]["n_samples"] == 4
    assert on_disk["panel"]["named_by_the_map"]
    assert on_disk["fetches"] == []
    assert on_disk["limits"]
    assert on_disk["what_this_cannot_show"] == what_a_cohort_count_cannot_show()
    assert any("survival" in line for line in on_disk["what_this_cannot_show"])
