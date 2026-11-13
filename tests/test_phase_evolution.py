"""A treatment phase is not a day count, and this is what that costs.

Four things are pinned here, and the third is the reason the module exists:

1. **The order is declared, not guessed.** 'Pre-treatment' before 'Post-treatment'
   is a fact about the study; a parser that sorted labels alphabetically would be
   inventing the time axis it is supposed to be measuring.
2. **Only the same assay is paired.** A tumour block joined to a plasma draw
   measures the difference between two assays, so those pairs are dropped and
   counted rather than scored as evolution.
3. **A later draw with no read counts is UNMEASURED, not a loss.** This is the
   failure mode a plausible-looking implementation walks straight into: the post
   sample exists, it carries mutation rows, and every locus the earlier draw
   measured would be scored 'not detected' against a specimen that never said
   anything. The pair is refused instead, and the refusal is counted.
4. **The floors are applied before a model is fitted**, so a cohort that cannot
   carry the question returns its census instead of a verdict.
"""

from __future__ import annotations

from danon.interval_evolution import MIN_DEPTH
from danon.phase_evolution import (
    MIN_CHANGE_ROWS,
    MIN_DETECTION_ROWS,
    MIN_PATIENTS,
    phase_arm,
    phase_detection_examples,
    phase_examples,
    phase_pairs,
    phase_effect,
    specimen_class,
)

ORDER = {"pre-treatment": 0, "post-treatment": 1}
ATTRIBUTE = "SAMPLE_COLLECTION_TIMEPOINT"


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


def _phase_row(sample, label, patient=None, attribute=ATTRIBUTE):
    return {
        "sampleId": sample,
        "patientId": patient or sample.split("-")[0],
        "clinicalAttributeId": attribute,
        "value": label,
    }


def _paired_cohort(n_patients=12, n_loci=40):
    """A cohort where both draws are measured, with a planted loss of signal."""
    mutations = []
    clinical = []
    for p in range(n_patients):
        patient = f"P{p:03d}"
        early = f"{patient}-pre-cfDNA"
        late = f"{patient}-post-cfDNA"
        clinical.append(_phase_row(early, "pre-treatment", patient))
        clinical.append(_phase_row(late, "post-treatment", patient))
        for locus in range(n_loci):
            start = 1000 + locus
            mutations.append(_mutation(early, patient, start, 40, 160))
            # Two thirds of the loci are still there afterwards; the third that
            # are not is what the re-detection task has to rank.
            if locus % 3:
                mutations.append(_mutation(late, patient, start, 20, 180))
    return mutations, clinical


def test_a_specimen_class_is_read_from_the_identifier_and_defaults_to_other():
    assert specimen_class("P001-02-Pre-cfDNA") == "plasma"
    assert specimen_class("CRUK0004-Post-ctDNA") == "plasma"
    assert specimen_class("P001-01-Pre-Tumor") == "other"


def test_the_phase_order_is_the_one_declared_and_not_the_alphabet():
    fractions = {s: {"k": (0.2, 100)} for s in ("A-pre-cfDNA", "A-post-cfDNA")}
    phases = {"A-pre-cfDNA": "pre-treatment", "A-post-cfDNA": "post-treatment"}
    patients = {"A-pre-cfDNA": "A", "A-post-cfDNA": "A"}
    pairs, dropped = phase_pairs(
        fractions, phases, ORDER, patients, declared_samples=sorted(fractions)
    )
    assert [(p[1], p[2]) for p in pairs] == [("A-pre-cfDNA", "A-post-cfDNA")]
    assert dropped["single_phase"] == 0


def test_an_unmapped_label_is_counted_rather_than_put_somewhere():
    fractions = {s: {"k": (0.2, 100)} for s in ("A-pre-cfDNA", "A-mystery-cfDNA")}
    phases = {"A-pre-cfDNA": "pre-treatment", "A-mystery-cfDNA": "on a boat"}
    patients = {"A-pre-cfDNA": "A", "A-mystery-cfDNA": "A"}
    pairs, dropped = phase_pairs(
        fractions, phases, ORDER, patients, declared_samples=sorted(fractions)
    )
    assert pairs == []
    assert dropped["unmapped_label"] == 1


def test_a_tumour_block_paired_to_a_plasma_draw_is_not_an_evolution_pair():
    fractions = {s: {"k": (0.2, 100)} for s in ("A-pre-Tumor", "A-post-cfDNA")}
    phases = {"A-pre-Tumor": "pre-treatment", "A-post-cfDNA": "post-treatment"}
    patients = {"A-pre-Tumor": "A", "A-post-cfDNA": "A"}
    pairs, dropped = phase_pairs(
        fractions, phases, ORDER, patients, declared_samples=sorted(fractions)
    )
    assert pairs == []
    assert dropped["mixed_specimen_class"] == 1


def test_a_later_draw_without_read_counts_is_unmeasured_and_never_a_loss():
    """The failure mode that would otherwise look like a clean result."""
    early = "A-pre-cfDNA"
    late = "A-post-cfDNA"
    mutations = [
        _mutation(early, "A", 100, 40, 160),
        _mutation(early, "A", 200, 30, 170),
    ]
    # The later specimen exists and carries a mutation row, but no counts: its
    # allele fraction is not measured, so it cannot say a locus was lost.
    bare = _mutation(late, "A", 100, 0, 0)
    bare["tumorAltCount"] = None
    bare["tumorRefCount"] = None
    mutations.append(bare)
    clinical = [
        _phase_row(early, "pre-treatment", "A"),
        _phase_row(late, "post-treatment", "A"),
    ]
    examples, census = phase_examples(
        mutations, clinical, phase_attribute=ATTRIBUTE, phase_order=ORDER
    )
    assert examples == []
    assert census["n_pairs_declared"] == 1
    assert census["n_pairs"] == 0
    assert census["pairs_dropped"]["later_side_has_no_measured_locus"] == 1
    # And the refusal is attributed to the counts, not to the sample size.
    block = phase_arm(
        "synthetic", mutations, clinical, phase_attribute=ATTRIBUTE, phase_order=ORDER
    )
    assert block["scored"] is False
    assert block["refusal"] == "no_read_counts_on_a_side"


def test_examples_carry_no_interval_and_the_census_says_so():
    mutations, clinical = _paired_cohort(n_patients=3, n_loci=6)
    examples, census = phase_examples(
        mutations, clinical, phase_attribute=ATTRIBUTE, phase_order=ORDER
    )
    assert examples
    assert all(e.interval_days is None for e in examples)
    assert census["interval_days"] is None
    assert "NOT published" in census["note"]
    assert census["n_pairs_declared"] == census["n_pairs"] == 3


def test_the_change_task_is_below_depth_free_and_counts_shared_loci():
    mutations, clinical = _paired_cohort(n_patients=2, n_loci=4)
    examples, _ = phase_examples(
        mutations, clinical, phase_attribute=ATTRIBUTE, phase_order=ORDER
    )
    # Two patients x two shared loci (the cohort keeps locus % 3 != 0), every one
    # at a depth of 200 in the earlier draw.
    assert len(examples) == 4
    assert {e.primary_depth for e in examples} == {200}
    assert all(e.primary_depth >= MIN_DEPTH for e in examples)


def test_re_detection_rows_are_the_earlier_draws_loci_with_a_presence_vote():
    mutations, clinical = _paired_cohort(n_patients=2, n_loci=6)
    rows, census = phase_detection_examples(
        mutations, clinical, phase_attribute=ATTRIBUTE, phase_order=ORDER
    )
    assert len(rows) == 12
    assert census["n_redetected"] == 8
    assert census["redetection_rate"] == 8 / 12


def test_the_arm_refuses_a_cohort_under_the_floors_with_its_census():
    mutations, clinical = _paired_cohort(n_patients=2, n_loci=5)
    block = phase_arm(
        "synthetic", mutations, clinical, phase_attribute=ATTRIBUTE, phase_order=ORDER
    )
    assert block["scored"] is False
    assert block["refusal"] == "below_the_declared_floors"
    assert block["census"]["n_pairs"] == 2
    assert str(MIN_CHANGE_ROWS) in block["reason"]
    assert str(MIN_DETECTION_ROWS) in block["reason"]
    assert str(MIN_PATIENTS) in block["reason"]


def test_a_cohort_over_the_floors_scores_against_no_change_and_chance():
    mutations, clinical = _paired_cohort(
        n_patients=14, n_loci=max(MIN_CHANGE_ROWS, MIN_DETECTION_ROWS) // 14 + 1
    )
    block = phase_arm(
        "synthetic", mutations, clinical, phase_attribute=ATTRIBUTE, phase_order=ORDER
    )
    assert block["scored"] is True
    change = block["change"]
    detection = block["detection"]
    # Every model here carries the earlier draw only: no interval column exists.
    assert "log_interval_days" not in change["features"]
    assert "log_interval_days" not in detection["features"]
    if change["metrics"]["gain_ci_low"] is None:
        assert change["verdict"] == "not_scored"
    else:
        assert change["verdict"] == (
            "beats_persistence" if change["metrics"]["gain_ci_low"] > 0.0 else "no_resolvable_skill"
        )
    lo = detection["metrics"]["auc_ci_low"]
    if lo is not None:
        assert detection["verdict"] == (
            "ranks_persistence" if lo > 0.5 else "no_resolvable_skill"
        )


def test_the_verdict_cannot_contradict_its_own_interval():
    """A cohort where nothing moves: the size task must not claim a win."""
    mutations, clinical = _paired_cohort(n_patients=12, n_loci=20)
    examples, _ = phase_examples(
        mutations, clinical, phase_attribute=ATTRIBUTE, phase_order=ORDER
    )
    scored = phase_effect(examples, [], seed=7)
    metrics = scored["change"]["metrics"]
    if metrics["gain_ci_low"] is not None:
        claimed = scored["change"]["verdict"] == "beats_persistence"
        assert claimed == bool(metrics["gain_ci_low"] > 0.0)
