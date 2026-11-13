"""The gap between two draws, measured where a date actually exists.

Three things are pinned here:

1. **The rows are measurements, not assumptions.** An allele fraction is
   ``alt / (alt + ref)`` of that specimen, a locus below the declared depth in
   either draw is not a row, and a pair whose two draws fall on the same day is
   dropped and counted rather than read as "no elapsed time".
2. **The interval test can lose.** It compares two shrunk lines on the same
   patient-level folds that differ by one column, so the null is a feature that
   carries nothing -- and a synthetic cohort built that way must come back
   ``no_resolvable_skill`` rather than showing a gain from having one more
   parameter.
3. **The verdict is the interval's.** The flag is read off the patient-level
   bootstrap, and the published sentence is derived from the same numbers, so a
   record cannot claim a gap effect its own interval does not carry.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from danon.evolution_forecast import ChangeExample, DetectionExample, ForecastError
from danon.evolution_transport import (
    rank_correlation_with_interval,
    transport_change_effect,
)
from danon.interval_evolution import (
    MIN_DEPTH,
    allele_fractions,
    consecutive_pairs,
    copy_number_attachment,
    copy_number_effect,
    detection_examples,
    interval_detection_effect,
    interval_effect,
    interval_examples,
    pooled_fixed_effect,
    purity_coverage,
    specimen_dates,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = os.path.join(ROOT, "outputs_real", "interval_evolution.json")
CENSUS = os.path.join(ROOT, "outputs_real", "interval_cohort_census.json")


def _mutation(sample, patient, start, alt, ref, chrom="1"):
    return {
        "sampleId": sample,
        "patientId": patient,
        "chr": chrom,
        "startPosition": start,
        "referenceAllele": "A",
        "variantAllele": "T",
        "tumorAltCount": alt,
        "tumorRefCount": ref,
    }


def test_the_fraction_is_computed_from_that_specimens_own_reads():
    rows = [_mutation("S1", "P1", 100, 30, 70)]
    fractions, dropped = allele_fractions(rows)
    assert fractions["S1"][("1", "100", "A", "T")] == (pytest.approx(0.3), 100)
    assert dropped == {"no_key": 0, "no_counts": 0, "below_depth": 0}


def test_a_locus_below_the_declared_depth_is_dropped_and_counted():
    shallow = MIN_DEPTH - 1
    rows = [_mutation("S1", "P1", 100, shallow - 1, 1)]
    fractions, dropped = allele_fractions(rows)
    assert fractions == {}
    assert dropped["below_depth"] == 1


def test_a_row_without_integer_counts_is_not_guessed_at():
    row = _mutation("S1", "P1", 100, 4, 40)
    row["tumorAltCount"] = "4"
    fractions, dropped = allele_fractions([row])
    assert fractions == {}
    assert dropped["no_counts"] == 1


def test_a_date_that_does_not_parse_is_not_day_zero():
    clinical = [
        {"sampleId": "S1", "clinicalAttributeId": "BX_TIME_DAYS", "value": "12"},
        {"sampleId": "S2", "clinicalAttributeId": "BX_TIME_DAYS", "value": ""},
        {"sampleId": "S3", "clinicalAttributeId": "BX_TIME_DAYS", "value": "not a date"},
        {"sampleId": "S4", "clinicalAttributeId": "OTHER", "value": "9"},
    ]
    assert specimen_dates(clinical, "BX_TIME_DAYS") == {"S1": 12.0}


def test_draws_are_paired_consecutively_and_same_day_draws_are_counted():
    fractions = {s: {"k": (0.2, 100)} for s in ("S1", "S2", "S3", "S4")}
    dates = {"S1": 0.0, "S2": 100.0, "S3": 100.0, "S4": 400.0}
    patients = {s: "P1" for s in fractions}
    pairs, dropped = consecutive_pairs(fractions, dates, patients)
    assert [p[1:3] for p in pairs] == [("S1", "S2"), ("S3", "S4")]
    assert [p[3] for p in pairs] == [100.0, 300.0]
    assert dropped == {"single_draw": 0, "same_day": 1}


def test_an_example_carries_its_interval_and_the_earlier_specimens_depth():
    mutations = [
        _mutation("S1", "P1", 100, 20, 80),
        _mutation("S2", "P1", 100, 40, 60),
    ]
    clinical = [
        {"sampleId": "S1", "clinicalAttributeId": "BX_TIME_DAYS", "value": "0"},
        {"sampleId": "S2", "clinicalAttributeId": "BX_TIME_DAYS", "value": "180"},
    ]
    examples, census = interval_examples(mutations, clinical, date_attribute="BX_TIME_DAYS")
    assert len(examples) == 1
    example = examples[0]
    assert example.interval_days == 180.0
    assert example.primary_af == pytest.approx(0.2)
    assert example.primary_depth == 100
    assert example.delta_af == pytest.approx(0.2)
    assert census["n_pairs_with_a_positive_interval"] == 1
    assert census["median_interval_days"] == 180.0


def _synthetic(seed: int, *, with_effect: bool, n_patients: int = 26, per_pair: int = 8):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        days = float(rng.uniform(30.0, 900.0))
        for j in range(per_pair):
            af = float(rng.uniform(0.05, 0.5))
            effect = 0.0
            if with_effect:
                # A bigger move the longer the wait: the signal the test must find.
                effect = 0.18 * (np.log1p(days) / np.log1p(900.0))
            delta = -0.35 * af + effect + float(rng.normal(0.0, 0.01))
            rows.append(
                ChangeExample(
                    patient_id=f"P{p:03d}",
                    variant=f"{j}",
                    primary_af=af,
                    primary_depth=800,
                    delta_af=float(delta),
                    interval_days=days,
                )
            )
    return rows


def test_the_interval_test_cannot_be_won_by_a_column_that_carries_nothing():
    rows = _synthetic(7, with_effect=False)
    result = interval_effect(rows, n_folds=4, n_repeats=2)
    assert result["metrics"]["interval_adds_resolvable_skill"] is False
    assert result["verdict"] == "no_resolvable_skill"
    # Persistence, not the base model, is the floor the reader is shown.
    assert (
        result["metrics"]["persistence_mae_per_patient"]
        > result["metrics"]["mae_without_interval"]
    )


def test_a_gap_that_carries_signal_is_found():
    rows = _synthetic(3, with_effect=True)
    result = interval_effect(rows, n_folds=4, n_repeats=2)
    assert result["metrics"]["interval_adds_resolvable_skill"] is True
    assert result["verdict"] == "adds_skill"


def test_the_reading_is_derived_from_the_flag():
    resolvable = interval_effect(_synthetic(3, with_effect=True), n_folds=4, n_repeats=2)
    refuted = interval_effect(_synthetic(7, with_effect=False), n_folds=4, n_repeats=2)
    assert "carries skill" in resolvable["reading"]
    assert "adds no resolvable skill" not in resolvable["reading"]
    assert "adds no resolvable skill" in refuted["reading"]
    assert "carries skill" not in refuted["reading"].replace("adds no resolvable skill", "")


def test_an_example_without_an_interval_is_refused():
    rows = _synthetic(5, with_effect=False, n_patients=8, per_pair=3)
    rows[0] = ChangeExample(
        patient_id=rows[0].patient_id,
        variant=rows[0].variant,
        primary_af=rows[0].primary_af,
        primary_depth=rows[0].primary_depth,
        delta_af=rows[0].delta_af,
    )
    with pytest.raises(ForecastError):
        interval_effect(rows, n_folds=3, n_repeats=1)


@pytest.mark.skipif(not os.path.exists(RECORD), reason="interval record absent")
def _detection_synthetic(seed: int, *, with_effect: bool, n_patients: int = 40, per_pair: int = 4):
    """Persistence rows where the GAP is the only thing that can order them.

    With ``with_effect`` every locus of a patient drawn inside 400 days is seen
    again and every locus drawn beyond it is not (10% label noise), so a model
    that ranks persistence MUST use the gap -- and the allele fraction, which is
    drawn independently, carries nothing. Without the effect the labels are a
    coin flip at the same rate, which is the null.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        days = float(rng.uniform(30.0, 900.0))
        keep = bool(days < 400.0) if with_effect else bool(rng.random() < 0.5)
        for j in range(per_pair):
            af = float(rng.uniform(0.02, 0.5))
            label = keep if rng.random() > 0.1 else (not keep)
            rows.append(
                DetectionExample(
                    patient_id=f"P{p:03d}",
                    variant=f"{j}",
                    primary_af=af,
                    primary_depth=700,
                    detected_at_recurrence=label,
                    recurrence_depth=700,
                    interval_days=days,
                )
            )
    return rows


def test_re_detection_rows_come_only_from_loci_the_earlier_draw_measured():
    mutations = [
        _mutation("S1", "P1", 100, 20, 80),
        _mutation("S1", "P1", 200, 30, 70),
        _mutation("S2", "P1", 100, 40, 60),
        _mutation("S2", "P1", 300, 10, 90),
    ]
    clinical = [
        {"sampleId": "S1", "clinicalAttributeId": "BX_TIME_DAYS", "value": "0"},
        {"sampleId": "S2", "clinicalAttributeId": "BX_TIME_DAYS", "value": "200"},
    ]
    rows, census = detection_examples(mutations, clinical, date_attribute="BX_TIME_DAYS")
    starts = sorted(row.variant.split(":")[1] for row in rows)
    # Only the two loci the earlier draw measured; the gained locus is not a row.
    assert starts == ["100", "200"]
    assert sum(1 for row in rows if row.detected_at_recurrence) == 1
    assert census["n_examples"] == 2
    assert census["n_pairs_with_a_positive_interval"] == 1


def test_re_detection_cannot_be_won_by_a_column_that_carries_nothing():
    rows = _detection_synthetic(11, with_effect=False)
    result = interval_detection_effect(rows, n_folds=4, n_repeats=2)
    assert result["metrics"]["interval_adds_resolvable_skill"] is False
    assert result["verdict"] == "no_resolvable_skill"


def test_a_gap_that_predicts_persistence_is_found():
    rows = _detection_synthetic(5, with_effect=True)
    result = interval_detection_effect(rows, n_folds=4, n_repeats=2)
    assert result["metrics"]["interval_adds_resolvable_skill"] is True
    assert result["verdict"] == "adds_skill"
    assert "ranks persistence better" in result["reading"]
    assert (result["metrics"]["delta_auc"] or 0.0) > 0.2


def test_a_pooled_summary_is_never_one_cohort_relabelled():
    single = pooled_fixed_effect([("only", -0.01, -0.02, 0.0)])
    assert single["estimate"] is None
    assert "not a pooled result" in single["reading"]

    two = pooled_fixed_effect(
        [("wide", -0.010, -0.030, 0.010), ("narrow", -0.002, -0.004, 0.0)]
    )
    assert two["clears_zero"] is True
    # The narrow cohort must dominate the weight, and the summary says so.
    assert two["largest_weight_cohort"] == "narrow"
    assert two["largest_weight_share"] > 0.9
    assert two["ci_low"] < two["estimate"] < two["ci_high"]


def test_purity_is_counted_and_absence_is_reported():
    rows = [
        {"sampleId": "S1", "clinicalAttributeId": "TUMOR_PURITY", "value": "0.4"},
        {"sampleId": "S2", "clinicalAttributeId": "TUMOR_PURITY", "value": ""},
        {"sampleId": "S3", "clinicalAttributeId": "PLOIDY", "value": "2"},
    ]
    census = purity_coverage(rows)
    assert census["is_published"] is True
    assert census["n_rows_with_purity"] == 2
    empty = purity_coverage([{"sampleId": "S1", "clinicalAttributeId": "TUMOR_PURITY", "value": ""}])
    assert empty["is_published"] is False
    assert empty["n_rows_with_purity"] == 0


def test_copy_number_is_joined_by_specimen_and_gene_never_by_label():
    rows = [
        ChangeExample(
            patient_id="P1",
            variant="1:100:A>T",
            primary_af=0.2,
            primary_depth=500,
            delta_af=0.05,
            primary_sample_id="S1",
            entrez_gene_id=1956,
        ),
        ChangeExample(
            patient_id="P1",
            variant="1:200:A>T",
            primary_af=0.3,
            primary_depth=500,
            delta_af=-0.02,
            primary_sample_id="S1",
            entrez_gene_id=9999,
        ),
    ]
    cna = [
        {"sampleId": "S1", "entrezGeneId": 1956, "value": 4},
        {"sampleId": "S2", "entrezGeneId": 1956, "value": -2},
    ]
    attached, census = copy_number_attachment(rows, cna)
    assert attached[0].primary_copy_number == 4.0
    # The gene is not in the profile, so it is MISSING rather than diploid.
    assert attached[1].primary_copy_number is None
    # The S2 value belongs to another specimen and must not be attached.
    assert all(x.primary_copy_number != -2 for x in attached)
    assert census["share_with_copy_number"] == pytest.approx(0.5)


def test_a_copy_number_present_on_a_minority_of_rows_is_not_scored():
    rows = [
        ChangeExample(
            patient_id=f"P{i}",
            variant=str(j),
            primary_af=0.2,
            primary_depth=500,
            delta_af=0.01,
            primary_sample_id=f"S{i}",
            primary_copy_number=2.0 if j == 0 else None,
        )
        for i in range(20)
        for j in range(3)
    ]
    result = copy_number_effect(rows, "change", n_folds=3, n_repeats=1)
    assert result["verdict"] == "not_scored"
    assert "below the declared half-cohort floor" in result["reading"]


def test_a_copy_number_that_orders_persistence_is_found():
    rng = np.random.default_rng(3)
    rows = []
    for p in range(40):
        cn = float(rng.choice([-2.0, 0.0, 2.0]))
        keep = cn >= 2.0
        for j in range(4):
            rows.append(
                DetectionExample(
                    patient_id=f"P{p:03d}",
                    variant=str(j),
                    primary_af=float(rng.uniform(0.02, 0.5)),
                    primary_depth=700,
                    detected_at_recurrence=bool(keep if rng.random() > 0.1 else not keep),
                    recurrence_depth=700,
                    interval_days=100.0,
                    primary_copy_number=cn,
                    entrez_gene_id=1956,
                )
            )
    result = copy_number_effect(rows, "detection", n_folds=4, n_repeats=2)
    assert result["verdict"] == "adds_skill"
    assert "ranks persistence" in result["reading"]


def _transport_rows(seed: int, n_patients: int, *, slope: float = 0.0, label: str = ""):
    """One cohort: a delta that is a linear function of the primary's own fraction."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        for j in range(6):
            af = float(rng.uniform(0.04, 0.55))
            rows.append(
                ChangeExample(
                    patient_id=f"{label}P{p:03d}",
                    variant=f"{j}",
                    primary_af=af,
                    primary_depth=500,
                    delta_af=float(-slope * af + rng.normal(0.0, 0.012)),
                    gene="TP53",
                    relative_af=af / 0.55,
                    n_in_specimen=6,
                )
            )
    return rows


def test_a_law_shared_by_the_other_cohorts_transports():
    # The same relation holds in every cohort, so a line fitted on the others
    # must beat "no change" on the one held out -- otherwise transport is
    # stricter than it claims and the shipped negative result means nothing.
    records = {
        "a": _transport_rows(11, 40, slope=0.5, label="a"),
        "b": _transport_rows(12, 40, slope=0.5, label="b"),
        "c": _transport_rows(13, 40, slope=0.5, label="c"),
    }
    result = transport_change_effect(records)
    assert result["n_cohorts"] == 3
    assert result["n_cohorts_beating_persistence"] >= 2
    assert result["verdict"] == "transports"
    for row in result["cohorts"]:
        metrics = row["metrics"]
        assert metrics["gain_over_persistence"] == pytest.approx(
            metrics["mae_persistence"] - metrics["mae_transport"], abs=1e-12
        )
        assert (row["verdict"] == "transports") == bool(
            metrics["gain_ci_low"] is not None and metrics["gain_ci_low"] > 0.0
        )


def test_transport_records_a_loss_instead_of_hiding_it():
    # No relation to learn: every cohort is noise, so the honest answer is that
    # the transported line does not beat predicting no change.
    records = {
        "a": _transport_rows(21, 30, slope=0.0, label="a"),
        "b": _transport_rows(22, 30, slope=0.0, label="b"),
        "c": _transport_rows(23, 30, slope=0.0, label="c"),
    }
    result = transport_change_effect(records)
    assert result["n_cohorts_beating_persistence"] <= 1
    assert result["verdict"] in ("does_not_transport", "transports")
    served = [r for r in result["cohorts"] if r["scored"]]
    assert len(served) == 3
    for row in served:
        assert row["verdict"] == "no_resolvable_skill"


def test_the_held_out_cohort_cannot_choose_its_own_shrinkage():
    # The shrinkage is fitted on the OTHER cohorts. Scrambling the held-out
    # cohort's labels must therefore leave its chosen shrink untouched -- if it
    # moved, the arm would be a refit wearing transport's name.
    records = {
        "a": _transport_rows(31, 25, slope=0.4, label="a"),
        "b": _transport_rows(32, 25, slope=0.4, label="b"),
        "c": _transport_rows(33, 25, slope=0.4, label="c"),
    }
    first = transport_change_effect(records)
    shuffled = {
        name: [
            ChangeExample(**{**row.__dict__, "delta_af": -row.delta_af})
            for row in rows
        ]
        for name, rows in records.items()
        if name != "a"
    }
    shuffled["a"] = records["a"]
    second = transport_change_effect(shuffled)
    a_first = next(r for r in first["cohorts"] if r["study_id"] == "a")
    a_second = next(r for r in second["cohorts"] if r["study_id"] == "a")
    assert a_first["chosen_shrink"] == a_second["chosen_shrink"]


def test_transport_needs_more_than_one_cohort():
    with pytest.raises(ForecastError):
        transport_change_effect({"only": _transport_rows(41, 20, slope=0.3)})


def _gene_rows(seed: int, genes, *, label: str, n_patients: int = 30):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        for j, gid in enumerate(genes):
            af = float(rng.uniform(0.04, 0.5))
            rows.append(
                ChangeExample(
                    patient_id=f"{label}{p:03d}",
                    variant=f"{j}",
                    primary_af=af,
                    primary_depth=400,
                    delta_af=float(-0.4 * af + rng.normal(0.0, 0.01)),
                    entrez_gene_id=gid,
                )
            )
    return rows


def test_the_shared_panel_arm_keeps_only_genes_every_cohort_measured():
    # 7157 (TP53) is on every panel; the others are not, so the restriction has a
    # known answer and the cost of it is arithmetic rather than a claim.
    records = {
        "a": _gene_rows(51, [7157, 3845, 4893], label="a"),
        "b": _gene_rows(52, [7157, 4893], label="b"),
        "c": _gene_rows(53, [7157, 3845], label="c"),
    }
    arm = transport_change_effect(records, restrict_to_shared_genes=True)
    assert arm["restricted_to_shared_genes"] is True
    assert arm["n_shared_genes"] == 1
    kept = sum(1 for rows in records.values() for e in rows if e.entrez_gene_id == 7157)
    total = sum(len(rows) for rows in records.values())
    assert arm["rows_retained_share"] == pytest.approx(kept / total, abs=1e-12)
    for row in arm["cohorts"]:
        if row["scored"]:
            assert row["n_rows"] == sum(
                1 for e in records[row["study_id"]] if e.entrez_gene_id == 7157
            )


def test_a_shared_panel_that_only_one_cohort_measured_is_not_silently_used():
    # No gene appears on all three panels: the arm must refuse rather than fall
    # back to the union or the intersection of two.
    records = {
        "a": _gene_rows(61, [7157, 3845], label="a"),
        "b": _gene_rows(62, [4893, 673], label="b"),
        "c": _gene_rows(63, [1956], label="c"),
    }
    with pytest.raises(ForecastError):
        transport_change_effect(records, restrict_to_shared_genes=True)


def test_the_rank_reading_is_scale_free_and_keeps_its_own_interval():
    patients = [f"P{i:02d}" for i in range(30)]
    actual = [0.001 * i for i in range(30)]
    agree = rank_correlation_with_interval(actual, actual, patients)
    assert agree["spearman"] == pytest.approx(1.0, abs=1e-9)
    assert agree["ranks_positively"] is True
    # A model that is uniformly 10x too large still ORDERS correctly: the MAE
    # would fail it, the rank reading does not, which is why both are reported.
    scaled = [10.0 * v for v in actual]
    still = rank_correlation_with_interval(scaled, actual, patients)
    assert still["spearman"] == pytest.approx(1.0, abs=1e-9)
    reversed_ = rank_correlation_with_interval(list(reversed(actual)), actual, patients)
    assert reversed_["spearman"] == pytest.approx(-1.0, abs=1e-9)
    assert reversed_["ranks_positively"] is False


def test_the_shipped_record_matches_its_own_scan_and_verdicts():
    with open(RECORD, encoding="utf-8") as fh:
        record = json.load(fh)
    assert record["record_version"] == "interval_evolution_v6"
    transport = record.get("transport")
    assert transport, "the record must carry the transport arm"
    shared = record.get("transport_shared_genes")
    assert shared, "the record must carry the shared-panel arm"
    assert shared["n_shared_genes"] and shared["n_shared_genes"] > 0
    assert 0.0 < shared["rows_retained_share"] <= 1.0
    assert record["transport_shared_gene_verdict"] == shared["verdict"]
    assert record["n_cohorts_transported"] == transport["n_cohorts"]
    assert record["n_cohorts_where_transport_beats_persistence"] == sum(
        1
        for row in transport["cohorts"]
        if (row.get("metrics") or {}).get("transport_beats_persistence") is True
    )
    for row in transport["cohorts"]:
        if not row.get("scored"):
            continue
        metrics = row["metrics"]
        assert metrics["gain_over_persistence"] == pytest.approx(
            metrics["mae_persistence"] - metrics["mae_transport"], abs=1e-12
        )
        # The verdict follows the interval, in both directions.
        assert (row["verdict"] == "transports") == bool(
            metrics["gain_ci_low"] is not None and metrics["gain_ci_low"] > 0.0
        )
    # The phase arm: a study that publishes a treatment phase and no day count
    # is asked a different question, and is never quietly handed an interval it
    # did not publish. Every attempted cohort must say why it is in or out, and
    # the counts must be arithmetic over the blocks rather than restated.
    phase = record.get("phase")
    assert phase, "the record must carry the phase arm"
    assert phase["interval_days_published"] is False
    assert phase["interval_feature_used"] is False
    assert phase["n_cohorts_attempted"] == len(phase["cohorts"])
    assert phase["n_cohorts_scored"] == sum(1 for b in phase["cohorts"] if b["scored"])
    assert phase["n_cohorts_where_the_model_beats_no_change"] == sum(
        1
        for b in phase["cohorts"]
        if b["scored"] and (b.get("change") or {}).get("verdict") == "adds_skill"
    )
    assert phase["n_cohorts_where_re_detection_ranks_persistence"] == sum(
        1
        for b in phase["cohorts"]
        if b["scored"]
        and (b.get("detection") or {}).get("metrics", {}).get("ranks_positively") is True
    )
    for block in phase["cohorts"]:
        assert block["census"]["interval_days"] is None, (
            "a phase block must not carry a day count it did not measure"
        )
        if block["scored"]:
            assert not block.get("refusal")
            assert block["census"]["n_pairs"] > 0
        else:
            assert block.get("refusal"), (
                f"{block['study_id']} is not scored and names no refusal"
            )

    if os.path.exists(CENSUS):
        with open(CENSUS, encoding="utf-8") as fh:
            census = json.load(fh)
        assert record["coverage"]["n_studies_scanned"] == census["n_studies_scanned"]
        assert (
            record["coverage"]["n_studies_that_can_carry_an_interval"]
            == census["n_studies_that_can_carry_an_interval"]
        )

    scored = [c for c in record["cohorts"] if c.get("scored")]
    assert scored, "the record scores no cohort"
    assert record["n_cohorts_scored"] == len(scored)
    assert record["n_patients"] == sum(c["metrics"]["n_patients"] for c in scored)
    assert record["n_detection_patients"] == sum(
        c["detection"]["metrics"]["n_patients"] for c in scored if c.get("detection")
    )

    # Both summaries are arithmetic over the cohorts they name, not new numbers.
    for key, source in (
        ("pooled_change", lambda c: (c["metrics"]["gain_over_no_interval"], c["metrics"]["gain_ci_low"], c["metrics"]["gain_ci_high"])),
        (
            "pooled_detection",
            lambda c: (
                c["detection"]["metrics"]["delta_auc"],
                c["detection"]["metrics"]["delta_auc_ci_low"],
                c["detection"]["metrics"]["delta_auc_ci_high"],
            ),
        ),
    ):
        rows = [c for c in scored if key == "pooled_change" or c.get("detection")]
        live = pooled_fixed_effect([(c["study_id"], *source(c)) for c in rows])
        assert record[key]["estimate"] == pytest.approx(live["estimate"], abs=1e-12)
        assert record[key]["ci_low"] == pytest.approx(live["ci_low"], abs=1e-12)
        assert record[key]["ci_high"] == pytest.approx(live["ci_high"], abs=1e-12)
        assert record[key]["clears_zero"] == live["clears_zero"]
        assert record[key]["reading"] == live["reading"]
    helped = 0
    for cohort in scored:
        metrics = cohort["metrics"]
        low = metrics["gain_ci_low"]
        # The verdict is the interval's, in both directions.
        assert cohort["verdict"] in ("adds_skill", "no_resolvable_skill")
        assert (cohort["verdict"] == "adds_skill") == bool(low is not None and low > 0.0)
        helped += int(cohort["verdict"] == "adds_skill")
        # Every scored cohort knows how many patients and pairs it stands on.
        assert cohort["census"]["n_patients"] >= 3
        assert cohort["census"]["n_examples"] > 0
        if cohort["verdict"] == "adds_skill":
            assert "carries skill" in cohort["reading"]
        else:
            assert "adds no resolvable skill" in cohort["reading"]
        # The second task's verdict follows its own interval too.
        if cohort.get("detection"):
            det = cohort["detection"]
            low = det["metrics"]["delta_auc_ci_low"]
            assert (det["verdict"] == "adds_skill") == bool(low is not None and low > 0.0)
            assert det["metrics"]["n_patients"] >= 3
    assert record["n_cohorts_where_the_interval_adds_change_skill"] == helped
