"""Where a study publishes a treatment PHASE and no day count.

WHY THIS EXISTS
---------------
`danon.interval_evolution` asks whether the gap between two draws adds skill, and
it needs a day count to do it. Eleven of the fourteen cBioPortal studies that
carry serial mutation data do not publish one: five put both draws on the same
day, six publish one dated draw per patient, and three publish a treatment
*label* instead of a date ('Pre-treatment'/'Post-treatment', 'pre'/'on'/'post').

A label still orders the draws. It does not measure how long passed, so it cannot
answer the interval question -- but it can answer a different one the record has
never asked: **once the earlier specimen's own reading is in the model, can it
predict how far a locus moves ACROSS a treatment boundary, in a cohort whose
panel and cancer it never saw?** That is the question a clinician actually
carries, and it is answerable from public data without a single wet-lab
experiment.

WHAT A LABEL COSTS, AND WHY IT IS DECLARED RATHER THAN HIDDEN
------------------------------------------------------------
No duration means no ``log_interval_days`` column: the interval feature is
absent from every model here, never imputed. Two patients whose draws are thirty
days apart and two years apart are the same row shape. Consequently:

* this arm cannot separate TIME from TREATMENT. A locus that moves after therapy
  may be moving because the therapy worked, because the clone was already
  expanding, or because more time simply passed;
* the phase labels are not a schedule. 'Post-treatment' on one study can be a
  week after the last dose and on another a year, and neither study says which;
* only the SAME assay across the boundary is admissible. A tumour block paired
  with a plasma draw measures the difference between assays, not evolution, so
  those pairs are dropped and counted rather than scored.

WHAT IT REFUSES TO DO
---------------------
A cohort below the declared row and patient floors is not scored, and its census
is returned instead. Nothing here predicts a patient's tumour size, response or
survival; the target is a measured allele fraction in a later specimen, as in
every other arm of this study.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from danon.evolution_forecast import (
    ChangeExample,
    DetectionExample,
    ForecastError,
    auc,
    bootstrap_auc_ci,
    bootstrap_mae_difference,
    calibrated_predictions,
    out_of_fold_scores,
)
from danon.interval_evolution import (
    MIN_DEPTH,
    WITHOUT_INTERVAL,
    allele_fractions,
)

#: Markers that identify a plasma specimen in the identifier alone. cBioPortal
#: studies do not publish a specimen-type column these rows can be trusted to,
#: so the class is read from the identifier and the marker list is explicit: a
#: pair is admitted only when BOTH identifiers carry one.
PLASMA_MARKERS = ("cfdna", "ctdna")

#: Declared floors, the same ones the dated arm uses, so a cohort cannot be
#: scored here on rows that would have been refused there.
MIN_CHANGE_ROWS = 200
MIN_DETECTION_ROWS = 400
MIN_PATIENTS = 10

CHANGE_TASK = "phase_change"
DETECTION_TASK = "phase_redetection"


def specimen_class(sample_id: str) -> str:
    """'plasma' when the identifier says cfDNA/ctDNA, else 'other'.

    Deliberately conservative: an identifier that does not say it is plasma is
    'other', because admitting an unknown specimen into a plasma-to-plasma arm
    would be assuming the very comparability the arm is meant to test.
    """
    low = str(sample_id).lower()
    return "plasma" if any(marker in low for marker in PLASMA_MARKERS) else "other"


def phase_pairs(
    fractions: Mapping[str, Mapping[Any, Any]],
    phases: Mapping[str, str],
    phase_order: Mapping[str, int],
    patients: Mapping[str, str],
    *,
    keep_class: Optional[str] = "plasma",
    declared_samples: Optional[Sequence[str]] = None,
) -> Tuple[List[Tuple[str, str, str, int, int]], Dict[str, int]]:
    """(patient, earlier, later, rank_earlier, rank_later) for CONSECUTIVE phases.

    Consecutive rather than all pairs, so a patient with three phases contributes
    two real steps and not three pairs that double-count the middle draw. The
    order must come from the caller's declared ``phase_order``: 'Denovo' before
    'Relapse' is a fact about AML, not about the alphabet.

    ``keep_class=None`` admits any specimen class, which is what a study whose
    specimens are all bone marrow needs. Anything else keeps only pairs where
    BOTH identifiers carry the marker, and counts the mixed pairs it refused.

    A pair is formed from the specimens the study DECLARES, not from the ones
    that happen to have a usable allele fraction. That distinction is the whole
    point of this census: a later draw with no read counts exists, it just cannot
    say what it measured, and reading its silence as 'the locus was lost' is the
    one error this arm must never make. Pairs are therefore counted in three
    buckets -- both sides measured, later side unmeasured, earlier side
    unmeasured -- and only the first enters a model.
    """
    declared = list(declared_samples) if declared_samples is not None else list(fractions)
    by_patient: Dict[str, Dict[int, List[str]]] = {}
    dropped = {
        "no_phase": 0,
        "unmapped_label": 0,
        "no_patient": 0,
        "single_phase": 0,
        "mixed_specimen_class": 0,
        "later_side_has_no_measured_locus": 0,
        "earlier_side_has_no_measured_locus": 0,
        "both_sides_unmeasured": 0,
    }
    for sample_id in declared:
        patient = patients.get(sample_id)
        if patient is None:
            dropped["no_patient"] += 1
            continue
        label = phases.get(sample_id)
        if label is None:
            dropped["no_phase"] += 1
            continue
        rank = phase_order.get(str(label))
        if rank is None:
            dropped["unmapped_label"] += 1
            continue
        by_patient.setdefault(str(patient), {}).setdefault(int(rank), []).append(
            str(sample_id)
        )

    pairs: List[Tuple[str, str, str, int, int]] = []
    for patient in sorted(by_patient):
        by_rank = by_patient[patient]
        ranks = sorted(by_rank)
        if len(ranks) < 2:
            dropped["single_phase"] += len(ranks)
            continue
        for earlier_rank, later_rank in zip(ranks, ranks[1:]):
            for earlier in sorted(by_rank[earlier_rank]):
                for later in sorted(by_rank[later_rank]):
                    if keep_class is not None and (
                        specimen_class(earlier) != keep_class
                        or specimen_class(later) != keep_class
                    ):
                        dropped["mixed_specimen_class"] += 1
                        continue
                    earlier_measured = bool(fractions.get(earlier))
                    later_measured = bool(fractions.get(later))
                    if not earlier_measured and not later_measured:
                        dropped["both_sides_unmeasured"] += 1
                        continue
                    if not earlier_measured:
                        dropped["earlier_side_has_no_measured_locus"] += 1
                        continue
                    if not later_measured:
                        # The specimen exists and carries mutation rows, but no
                        # read counts: its fraction is unmeasured, so 'the locus
                        # is gone' is not something this study can say.
                        dropped["later_side_has_no_measured_locus"] += 1
                        continue
                    pairs.append((patient, earlier, later, earlier_rank, later_rank))
    return pairs, dropped


def _entrez(mutation_rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str, str, str], Any]:
    return {
        (
            str(row.get("sampleId")),
            str(row.get("startPosition")),
            str(row.get("referenceAllele")),
            str(row.get("variantAllele")),
        ): row.get("entrezGeneId")
        for row in mutation_rows
        if isinstance(row, Mapping) and row.get("sampleId")
    }


def _tables(
    mutation_rows: Sequence[Mapping[str, Any]],
    clinical_rows: Sequence[Mapping[str, Any]],
    *,
    phase_attribute: str,
    phase_order: Mapping[str, int],
    min_depth: int,
    keep_class: Optional[str],
):
    fractions, dropped_rows = allele_fractions(mutation_rows, min_depth=min_depth)
    phases = {
        str(row["sampleId"]): str(row["value"])
        for row in clinical_rows
        if isinstance(row, Mapping)
        and row.get("clinicalAttributeId") == phase_attribute
        and row.get("sampleId")
        and row.get("value") not in (None, "")
    }
    patients = {
        str(row["sampleId"]): str(row["patientId"])
        for row in clinical_rows
        if isinstance(row, Mapping) and row.get("sampleId") and row.get("patientId")
    }
    pairs, dropped_pairs = phase_pairs(
        fractions,
        phases,
        phase_order,
        patients,
        keep_class=keep_class,
        declared_samples=sorted(phases),
    )
    return fractions, phases, pairs, dropped_rows, dropped_pairs


def phase_examples(
    mutation_rows: Sequence[Mapping[str, Any]],
    clinical_rows: Sequence[Mapping[str, Any]],
    *,
    phase_attribute: str,
    phase_order: Mapping[str, int],
    min_depth: int = MIN_DEPTH,
    keep_class: Optional[str] = "plasma",
) -> Tuple[List[ChangeExample], Dict[str, Any]]:
    """Change examples across consecutive phases, with ``interval_days`` MISSING.

    The rows are the same shape the dated arm produces, minus the day count:
    ``interval_days`` stays ``None`` because the study publishes a label, and a
    number written here would be an interval nothing measured.
    """
    fractions, phases, pairs, dropped_rows, dropped_pairs = _tables(
        mutation_rows,
        clinical_rows,
        phase_attribute=phase_attribute,
        phase_order=phase_order,
        min_depth=min_depth,
        keep_class=keep_class,
    )
    entrez = _entrez(mutation_rows)

    examples: List[ChangeExample] = []
    shared_pairs = 0
    for patient, earlier, later, rank_a, rank_b in pairs:
        first = fractions[earlier]
        second = fractions[later]
        shared = sorted(set(first) & set(second))
        if not shared:
            continue
        shared_pairs += 1
        top = max(value for value, _depth in first.values()) if first else 0.0
        for key in shared:
            chrom, start, ref, alt = key
            primary_af, primary_depth = first[key]
            examples.append(
                ChangeExample(
                    patient_id=patient,
                    variant=f"{chrom}:{start}:{ref}>{alt}",
                    primary_af=float(primary_af),
                    primary_depth=int(primary_depth),
                    delta_af=float(second[key][0]) - float(primary_af),
                    gene="",
                    relative_af=float(primary_af / top) if top > 0 else 0.0,
                    n_in_specimen=len(first),
                    primary_sample_id=earlier,
                    recurrence_sample_id=later,
                    interval_days=None,
                    entrez_gene_id=entrez.get((earlier, start, ref, alt)),
                )
            )

    unmeasured = [
        "later_side_has_no_measured_locus",
        "earlier_side_has_no_measured_locus",
        "both_sides_unmeasured",
    ]
    census = {
        "phase_attribute": phase_attribute,
        "phase_order": {str(k): int(v) for k, v in sorted(phase_order.items(), key=lambda kv: kv[1])},
        "specimen_class": keep_class,
        "n_mutation_rows": len(mutation_rows),
        "n_specimens_with_a_phase": len(phases),
        "n_specimens_with_any_measured_locus": len(fractions),
        "n_pairs_declared": len(pairs) + sum(dropped_pairs.get(k, 0) for k in unmeasured),
        "n_pairs": len(pairs),
        "n_pairs_sharing_at_least_one_locus": shared_pairs,
        "n_patients": len({e.patient_id for e in examples}),
        "n_examples": len(examples),
        "rows_dropped": dropped_rows,
        "pairs_dropped": dropped_pairs,
        "min_depth": min_depth,
        "interval_days": None,
        "note": (
            "the interval between the draws is NOT published by this study: the "
            "phase label orders the two specimens and says nothing about how "
            "long passed, so no day count is written and no interval feature is "
            "used"
        ),
    }
    return examples, census


def phase_detection_examples(
    mutation_rows: Sequence[Mapping[str, Any]],
    clinical_rows: Sequence[Mapping[str, Any]],
    *,
    phase_attribute: str,
    phase_order: Mapping[str, int],
    min_depth: int = MIN_DEPTH,
    keep_class: Optional[str] = "plasma",
) -> Tuple[List[DetectionExample], Dict[str, Any]]:
    """Which loci the earlier draw measured are still measured in the next phase."""
    fractions, phases, pairs, dropped_rows, dropped_pairs = _tables(
        mutation_rows,
        clinical_rows,
        phase_attribute=phase_attribute,
        phase_order=phase_order,
        min_depth=min_depth,
        keep_class=keep_class,
    )
    entrez = _entrez(mutation_rows)

    examples: List[DetectionExample] = []
    for patient, earlier, later, _rank_a, _rank_b in pairs:
        first = fractions[earlier]
        second = fractions[later]
        if not first:
            continue
        top = max(value for value, _depth in first.values())
        for key, (af, depth) in first.items():
            chrom, start, ref, alt = key
            present = key in second
            examples.append(
                DetectionExample(
                    patient_id=patient,
                    variant=f"{chrom}:{start}:{ref}>{alt}",
                    primary_af=float(af),
                    primary_depth=int(depth),
                    detected_at_recurrence=bool(present),
                    recurrence_depth=int(second[key][1]) if present else 0,
                    gene="",
                    relative_af=float(af / top) if top > 0 else 0.0,
                    n_in_specimen=len(first),
                    primary_sample_id=earlier,
                    recurrence_sample_id=later,
                    interval_days=None,
                    entrez_gene_id=entrez.get((earlier, start, ref, alt)),
                )
            )

    unmeasured = [
        "later_side_has_no_measured_locus",
        "earlier_side_has_no_measured_locus",
        "both_sides_unmeasured",
    ]
    census = {
        "phase_attribute": phase_attribute,
        "specimen_class": keep_class,
        "n_specimens_with_a_phase": len(phases),
        "n_pairs_declared": len(pairs) + sum(dropped_pairs.get(k, 0) for k in unmeasured),
        "n_pairs": len(pairs),
        "n_patients": len({e.patient_id for e in examples}),
        "n_examples": len(examples),
        "n_redetected": sum(1 for e in examples if e.detected_at_recurrence),
        "redetection_rate": (
            float(np.mean([e.detected_at_recurrence for e in examples])) if examples else None
        ),
        "rows_dropped": dropped_rows,
        "pairs_dropped": dropped_pairs,
        "min_depth": min_depth,
        "interval_days": None,
    }
    return examples, census


def phase_effect(
    change_examples: Sequence[ChangeExample],
    detection_rows: Sequence[DetectionExample],
    *,
    n_folds: int = 5,
    n_repeats: int = 3,
    inner_folds: int = 3,
    seed: int = 79,
) -> Dict[str, Any]:
    """Do the earlier draw's own readings predict a change ACROSS a phase?

    Two questions on the same pairs, and neither of them is the interval
    question: with no day count there is no widened model to compare against, so
    the comparison is against a floor a reader already knows -- no change at all
    for the size, chance for the ranking. A model that cannot beat "nothing
    moves" is not a model of molecular change, whatever its coefficients.
    """
    if not change_examples:
        raise ForecastError("no phase change rows to score")
    predictions = calibrated_predictions(
        change_examples,
        names=WITHOUT_INTERVAL,
        n_folds=n_folds,
        n_repeats=n_repeats,
        inner_folds=inner_folds,
        seed=seed,
    )
    patients = predictions["patients"]
    actual = np.asarray(predictions["actual"], dtype=float)
    calibrated = np.asarray(predictions["calibrated"], dtype=float)
    mae = float(np.mean(np.abs(calibrated - actual)))
    persistence_mae = float(np.mean(np.abs(actual)))
    gain = persistence_mae - mae
    lo, hi, share = bootstrap_mae_difference(
        calibrated, actual, patients, seed=seed + 5
    )
    beats = None if lo is None else bool(lo > 0.0)
    change = {
        "task": CHANGE_TASK,
        "label": "does the earlier draw predict how far a locus moves across a phase?",
        "unit": "MAE, per patient (positive gain = the model has fewer absolute errors than no change)",
        "features": list(WITHOUT_INTERVAL),
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "metrics": {
            "n_rows": len(change_examples),
            "n_patients": len(patients),
            "persistence_mae_per_patient": persistence_mae,
            "model_mae_per_patient": mae,
            "gain_over_persistence": gain,
            "gain_ci_low": lo,
            "gain_ci_high": hi,
            "gain_share_of_draws_positive": share,
            "beats_persistence": beats,
        },
        "verdict": (
            "beats_persistence" if beats else "no_resolvable_skill" if beats is False else "not_scored"
        ),
        "reading": (
            f"Across the phase boundary a shrunk line on the earlier draw's own "
            f"readings reached a per-patient MAE of {mae:.4f} against a "
            f"no-change floor of {persistence_mae:.4f} "
            f"(gain {gain:+.4f}, interval "
            f"{'not estimable' if lo is None else f'{lo:+.4f}'} to "
            f"{'not estimable' if hi is None else f'{hi:+.4f}'})"
            + (
                ": the model beats predicting no change."
                if beats
                else ": the interval includes zero, so on this cohort the earlier "
                "draw does not resolve how far a locus will move."
            )
        ),
        "notes": [
            "no day count is published by this study, so this is not the "
            "interval question and no interval feature enters any model",
            "the boundary is a treatment phase, not a controlled time window: "
            "time, therapy and the reason for the second draw are confounded",
            "the floor is 'no change at all', which is the floor a reader already "
            "understands; beating it is necessary, not sufficient, for a usable "
            "forecast",
        ],
    }

    detection: Dict[str, Any] = {
        "task": DETECTION_TASK,
        "label": "does the earlier draw predict which loci are still detected next phase?",
        "unit": "AUC (a ranking statement inside this cohort)",
        "features": list(WITHOUT_INTERVAL),
        "metrics": {"n_rows": len(detection_rows)},
        "verdict": "not_scored",
        "reading": "no re-detection rows",
        "notes": [],
    }
    if detection_rows:
        scores = out_of_fold_scores(
            detection_rows,
            "detection",
            WITHOUT_INTERVAL,
            n_folds=n_folds,
            n_repeats=n_repeats,
            seed=seed,
        )
        labels = [e.detected_at_recurrence for e in detection_rows]
        row_patients = [e.patient_id for e in detection_rows]
        auc_row = auc(scores, labels)
        lo_a, hi_a = bootstrap_auc_ci(scores, labels, row_patients, seed=seed + 9)
        prevalence = float(np.mean(labels))
        clears = None if lo_a is None else bool(lo_a > 0.5)
        detection = {
            "task": DETECTION_TASK,
            "label": "does the earlier draw predict which loci are still detected next phase?",
            "unit": "AUC (a ranking statement inside this cohort)",
            "features": list(WITHOUT_INTERVAL),
            "n_folds": n_folds,
            "n_repeats": n_repeats,
            "metrics": {
                "n_rows": len(detection_rows),
                "n_patients": len(set(row_patients)),
                "prevalence": prevalence,
                "auc": auc_row,
                "auc_ci_low": lo_a,
                "auc_ci_high": hi_a,
                "clears_chance": clears,
            },
            "verdict": (
                "ranks_persistence"
                if clears
                else "no_resolvable_skill"
                if clears is False
                else "not_scored"
            ),
            "reading": (
                f"Re-detection across the phase boundary scores AUC "
                f"{'not estimable' if auc_row is None else f'{auc_row:.3f}'} "
                f"(interval {'not estimable' if lo_a is None else f'{lo_a:.3f}'} to "
                f"{'not estimable' if hi_a is None else f'{hi_a:.3f}'}) against a "
                f"prevalence of {prevalence:.3f}"
                + (
                    ": the earlier draw ranks which loci survive."
                    if clears
                    else ": the interval includes chance, so the earlier draw does "
                    "not resolve which loci survive."
                )
            ),
            "notes": [
                "a locus is the unit and patients are resampled for the interval, "
                "because the variants of one specimen are not independent draws",
                "a locus missing from the later specimen is scored as gone, and "
                "loci seen only later are excluded: a gain is re-detected by "
                "definition",
                "detection is a function of assay depth as much as of biology, and "
                "the two draws need not have been sequenced to the same depth",
            ],
        }
    return {"change": change, "detection": detection}


def phase_arm(
    study_id: str,
    mutation_rows: Sequence[Mapping[str, Any]],
    clinical_rows: Sequence[Mapping[str, Any]],
    *,
    phase_attribute: str,
    phase_order: Mapping[str, int],
    keep_class: Optional[str] = "plasma",
    min_depth: int = MIN_DEPTH,
) -> Dict[str, Any]:
    """Score one study's phase pairs, or record why it cannot be scored.

    The floors are applied BEFORE any model is fitted, and a cohort that misses
    them returns its census with ``scored=False`` -- a small cohort reported as a
    small cohort, never as an absence of change.
    """
    change_rows, change_census = phase_examples(
        mutation_rows,
        clinical_rows,
        phase_attribute=phase_attribute,
        phase_order=phase_order,
        min_depth=min_depth,
        keep_class=keep_class,
    )
    detect_rows, detect_census = phase_detection_examples(
        mutation_rows,
        clinical_rows,
        phase_attribute=phase_attribute,
        phase_order=phase_order,
        min_depth=min_depth,
        keep_class=keep_class,
    )
    block: Dict[str, Any] = {
        "study_id": study_id,
        "phase_attribute": phase_attribute,
        "specimen_class": keep_class,
        "interval_days": None,
        "census": change_census,
        "detection_census": detect_census,
        "scored": False,
    }
    change_ok = (
        len(change_rows) >= MIN_CHANGE_ROWS
        and len({e.patient_id for e in change_rows}) >= MIN_PATIENTS
    )
    detect_ok = (
        len(detect_rows) >= MIN_DETECTION_ROWS
        and len({e.patient_id for e in detect_rows}) >= MIN_PATIENTS
    )
    if not change_ok and not detect_ok:
        dropped = change_census.get("pairs_dropped") or {}
        later = int(dropped.get("later_side_has_no_measured_locus", 0) or 0)
        earlier = int(dropped.get("earlier_side_has_no_measured_locus", 0) or 0)
        both = int(dropped.get("both_sides_unmeasured", 0) or 0)
        if both:
            cause = (
                f" {both} declared pairs were then refused because NEITHER side "
                f"publishes read counts: the mutation rows carry no "
                f"tumorAltCount/tumorRefCount, so no allele fraction exists to "
                f"predict and the specimen's silence is not read as a loss."
            )
        elif later:
            cause = (
                f" {later} declared pairs were then refused because the LATER "
                f"specimen publishes no read counts, so its allele fraction is "
                f"not measured and a locus's absence there is unmeasured rather "
                f"than a loss."
            )
        elif earlier:
            cause = (
                f" {earlier} declared pairs were then refused because the EARLIER "
                f"specimen publishes no read counts, so there is nothing to "
                f"predict from."
            )
        else:
            cause = ""
        block["refusal"] = (
            "no_read_counts_on_a_side"
            if (both or later or earlier)
            else "below_the_declared_floors"
        )
        block["reason"] = (
            f"below the declared floors: {len(change_rows)} change rows over "
            f"{len({e.patient_id for e in change_rows})} patients "
            f"(floor {MIN_CHANGE_ROWS} / {MIN_PATIENTS}) and {len(detect_rows)} "
            f"re-detection rows over {len({e.patient_id for e in detect_rows})} "
            f"patients (floor {MIN_DETECTION_ROWS} / {MIN_PATIENTS})." + cause
        )
        return block
    if not change_ok:
        block["change_reason"] = (
            f"below the declared floors for the change task: {len(change_rows)} "
            f"rows over {len({e.patient_id for e in change_rows})} patients"
        )
    if not detect_ok:
        block["detection_reason"] = (
            f"below the declared floors for re-detection: {len(detect_rows)} rows "
            f"over {len({e.patient_id for e in detect_rows})} patients"
        )
    scored = phase_effect(
        change_rows if change_ok else [],
        detect_rows if detect_ok else [],
    )
    if change_ok:
        block["change"] = scored["change"]
    if detect_ok:
        block["detection"] = scored["detection"]
    block["scored"] = bool(change_ok or detect_ok)
    return block
