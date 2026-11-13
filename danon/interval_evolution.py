"""Does the GAP between two draws predict how far an allele fraction moves?

WHY THIS EXISTS
---------------
`danon.evolution_forecast` measures a later molecular change on the paired GLASS
release and has to report one variable as *unusable*: the interval between the
two draws. That is not a modelling choice, it is a void in the release -- the
study publishes no specimen date, and `timepoint_census` counts that against its
own attribute list rather than leaving it to memory (``0 of 40`` clinical
attributes are date-like).

The void is a property of ONE cohort, not of the public record. `_interval_cohort_probe.py`
scans every cBioPortal study and finds the ones that publish a SAMPLE-level
collection time, more than one specimen per patient, and mutation read counts --
the three things an interval needs. This module takes such a cohort and asks the
only question that matters: **once the earlier specimen's own reading is in the
model, does the number of days between the draws add out-of-fold skill?**

WHAT WOULD MAKE THE ANSWER YES, AND WHAT MAKES IT NO
----------------------------------------------------
The comparison is like-for-like. Both models are lines whose magnitude is
shrunk by :func:`danon.evolution_forecast.calibrated_predictions`, both are
scored on the SAME repeated patient-level folds, and the only difference between
them is one column: ``log1p(days)``. The interval is never allowed to pick its
own shrinkage while the other model picks its own on a different split, because
that would compare two procedures rather than one feature.

The interval is missing for every GLASS row. It is therefore NOT in the default
feature set and it is imputed from the training fold's column mean when a row
lacks it -- never read as "drawn on the same day", which is what a zero would
say. A cohort that publishes a date for only some specimens keeps all of its
rows and reports how many carried the interval, so the imputation cannot hide a
mostly-missing column.

WHAT THIS STILL CANNOT SAY
--------------------------
A shorter gap predicting a bigger change is a statement about *sampling and
clonal dynamics on a time axis*, not about treatment: these studies publish no
per-patient therapy schedule joined to these specimens, so an interval effect
and a treatment effect remain confounded, and the module says so in every
reading it emits. It also cannot make the interval causal: two draws close
together can be close because the patient was biopsied twice quickly (a
progression event) rather than because less time passed.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from danon.evolution_forecast import (
    BASELINE_FEATURES,
    CONTEXT_FEATURES,
    COPY_NUMBER_FEATURES,
    INTERVAL_FEATURES,
    ChangeExample,
    DetectionExample,
    ForecastError,
    auc,
    bootstrap_auc_difference,
    bootstrap_mae_gain,
    calibrated_predictions,
    out_of_fold_scores,
)

#: Feature lists compared, in the order they are reported.
WITHOUT_INTERVAL = BASELINE_FEATURES + CONTEXT_FEATURES
WITH_INTERVAL = WITHOUT_INTERVAL + INTERVAL_FEATURES
WITH_COPY_NUMBER = WITHOUT_INTERVAL + COPY_NUMBER_FEATURES
WITH_COPY_NUMBER_AND_INTERVAL = WITH_COPY_NUMBER + INTERVAL_FEATURES

#: A locus needs this many reads in BOTH specimens before its allele fraction is
#: treated as measured. Below it a single miscalled base moves the fraction by
#: more than the changes this study is trying to predict.
MIN_DEPTH = 10

#: Two draws on the same day give an interval of zero, whose log is the same as
#: ``interval_days = 0`` -- i.e. "measuring the same specimen twice", which is not
#: a longitudinal pair. Such pairs are dropped and counted.
MIN_INTERVAL_DAYS = 1.0


def specimen_dates(
    clinical_rows: Sequence[Mapping[str, Any]], attribute: str
) -> Dict[str, float]:
    """{sampleId: days} from a SAMPLE-level clinical extract, blanks dropped.

    A value that does not parse is dropped rather than defaulted: a specimen
    with an unreadable date is not a specimen drawn on day zero.
    """
    out: Dict[str, float] = {}
    for row in clinical_rows:
        if not isinstance(row, Mapping):
            continue
        if row.get("clinicalAttributeId") != attribute:
            continue
        sample_id = row.get("sampleId")
        raw = row.get("value")
        if not sample_id or raw in (None, ""):
            continue
        try:
            days = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(days):
            out[str(sample_id)] = days
    return out


def _key(row: Mapping[str, Any]) -> Optional[Tuple[str, str, str, str]]:
    chrom = row.get("chr") or row.get("chromosome")
    start = row.get("startPosition")
    ref = row.get("referenceAllele")
    alt = row.get("variantAllele")
    if chrom is None or start is None or not ref or not alt:
        return None
    return (str(chrom), str(start), str(ref), str(alt))


def allele_fractions(
    mutation_rows: Sequence[Mapping[str, Any]], *, min_depth: int = MIN_DEPTH
) -> Tuple[
    Dict[str, Dict[Tuple[str, str, str, str], Tuple[float, int]]], Dict[str, int]
]:
    """{sampleId: {variant key: (allele fraction, depth)}} from read counts.

    The fraction is ``alt / (alt + ref)`` of THAT specimen -- no cohort-level
    normalisation, no imputation. Rows without integer counts are not guessed at,
    and a locus below ``min_depth`` is left out and counted.
    """
    fractions: Dict[str, Dict[Tuple[str, str, str, str], Tuple[float, int]]] = {}
    dropped = {"no_key": 0, "no_counts": 0, "below_depth": 0}
    for row in mutation_rows:
        if not isinstance(row, Mapping):
            dropped["no_key"] += 1
            continue
        key = _key(row)
        sample_id = row.get("sampleId")
        if key is None or not sample_id:
            dropped["no_key"] += 1
            continue
        alt = row.get("tumorAltCount")
        ref = row.get("tumorRefCount")
        if not isinstance(alt, int) or not isinstance(ref, int):
            dropped["no_counts"] += 1
            continue
        depth = alt + ref
        if depth < min_depth or alt < 0 or ref < 0:
            dropped["below_depth"] += 1
            continue
        fractions.setdefault(str(sample_id), {})[key] = (alt / depth, depth)
    return fractions, dropped


def consecutive_pairs(
    fractions: Mapping[str, Mapping[Any, Any]],
    dates: Mapping[str, float],
    patients: Mapping[str, str],
    *,
    min_days: float = MIN_INTERVAL_DAYS,
) -> Tuple[List[Tuple[str, str, str, float]], Dict[str, int]]:
    """(patient, earlier sample, later sample, days) for consecutive dated draws.

    Paired consecutively rather than first-to-last: a patient with four draws
    contributes three real intervals, and dropping to one would throw away the
    only variation in the variable under test. Splits are by patient, so the
    reused specimens cannot leak a fold.
    """
    by_patient: Dict[str, List[str]] = {}
    for sample_id in fractions:
        patient = patients.get(sample_id)
        if patient is None or sample_id not in dates:
            continue
        by_patient.setdefault(str(patient), []).append(sample_id)
    pairs: List[Tuple[str, str, str, float]] = []
    dropped = {"single_draw": 0, "same_day": 0}
    for patient in sorted(by_patient):
        samples = sorted(by_patient[patient], key=lambda s: (dates[s], s))
        if len(samples) < 2:
            dropped["single_draw"] += 1
            continue
        for earlier, later in zip(samples, samples[1:]):
            days = float(dates[later]) - float(dates[earlier])
            if days < min_days:
                dropped["same_day"] += 1
                continue
            pairs.append((patient, earlier, later, days))
    return pairs, dropped


def _tables(
    mutation_rows: Sequence[Mapping[str, Any]],
    clinical_rows: Sequence[Mapping[str, Any]],
    *,
    date_attribute: str,
    min_depth: int,
):
    """The parsed specimens, the dated pairs and the drop counts, once.

    Both tasks are built from this one pass: the change task and the re-detection
    task must stand on the SAME pairs, or their two verdicts would describe two
    different cohorts while sharing a heading.
    """
    fractions, dropped_rows = allele_fractions(mutation_rows, min_depth=min_depth)
    dates = specimen_dates(clinical_rows, date_attribute)
    patients = {
        str(row["sampleId"]): str(row["patientId"])
        for row in mutation_rows
        if isinstance(row, Mapping) and row.get("sampleId") and row.get("patientId")
    }
    pairs, dropped_pairs = consecutive_pairs(fractions, dates, patients)
    return fractions, dates, pairs, dropped_rows, dropped_pairs


def interval_examples(
    mutation_rows: Sequence[Mapping[str, Any]],
    clinical_rows: Sequence[Mapping[str, Any]],
    *,
    date_attribute: str,
    min_depth: int = MIN_DEPTH,
) -> Tuple[List[ChangeExample], Dict[str, Any]]:
    """Change examples carrying ``interval_days``, plus the census that made them.

    The census is returned beside the rows because the coverage is the finding:
    a verdict on 60 pairs and a verdict on 600 are not the same claim, and the
    builder has to print which one it got.
    """
    fractions, dates, pairs, dropped_rows, dropped_pairs = _tables(
        mutation_rows, clinical_rows, date_attribute=date_attribute, min_depth=min_depth
    )

    entrez = {
        (str(row.get("sampleId")), str(row.get("startPosition")), str(row.get("referenceAllele")), str(row.get("variantAllele"))): row.get("entrezGeneId")
        for row in mutation_rows
        if isinstance(row, Mapping) and row.get("sampleId")
    }

    examples: List[ChangeExample] = []
    shared_pairs = 0
    for patient, earlier, later, days in pairs:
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
                    interval_days=float(days),
                    entrez_gene_id=entrez.get((earlier, start, ref, alt)),
                )
            )

    census = {
        "date_attribute": date_attribute,
        "n_mutation_rows": len(mutation_rows),
        "n_specimens_with_any_measured_locus": len(fractions),
        "n_specimens_with_a_date": len(dates),
        "n_patients": len({e.patient_id for e in examples}),
        "n_pairs_with_a_positive_interval": len(pairs),
        "n_pairs_sharing_at_least_one_locus": shared_pairs,
        "n_examples": len(examples),
        "median_interval_days": (
            float(np.median([p[3] for p in pairs])) if pairs else None
        ),
        "interval_days_range": (
            [float(min(p[3] for p in pairs)), float(max(p[3] for p in pairs))]
            if pairs
            else None
        ),
        "rows_dropped": dropped_rows,
        "pairs_dropped": dropped_pairs,
        "min_depth": min_depth,
        "note": (
            "every example carries the earlier specimen's own depth at that "
            "locus, computed from its tumour/reference read counts; a locus "
            "below the declared minimum in EITHER specimen is not a row"
        ),
    }
    return examples, census


def _rank(values: Sequence[float]) -> np.ndarray:
    order = np.argsort(np.asarray(values, dtype=float), kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Rank correlation without scipy, ties broken by position."""
    if len(x) < 3 or len(x) != len(y):
        return None
    rx = _rank(x) - np.mean(_rank(x))
    ry = _rank(y) - np.mean(_rank(y))
    den = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if den == 0.0:
        return None
    return float(np.sum(rx * ry) / den)


def interval_effect(
    examples: Sequence[ChangeExample],
    *,
    n_folds: int = 5,
    n_repeats: int = 3,
    inner_folds: int = 3,
    seed: int = 71,
    base_names: Sequence[str] = WITHOUT_INTERVAL,
) -> Dict[str, Any]:
    """Does ``log1p(days)`` add out-of-fold skill beyond the earlier specimen?

    Two calibrated lines, one folds schedule, one feature added. The reported
    number is MAE(without) - MAE(with) per patient: positive means the interval
    helped. It is quoted with a patient-level interval, and the verdict follows
    the interval rather than the sign of the point estimate.
    """
    if not examples:
        raise ForecastError("no interval examples to score")
    if any(e.interval_days is None for e in examples):
        raise ForecastError("an example reached the interval model without an interval")

    base = calibrated_predictions(
        examples,
        names=base_names,
        n_folds=n_folds,
        n_repeats=n_repeats,
        inner_folds=inner_folds,
        seed=seed,
    )
    widened = calibrated_predictions(
        examples,
        names=tuple(base_names) + INTERVAL_FEATURES,
        n_folds=n_folds,
        n_repeats=n_repeats,
        inner_folds=inner_folds,
        seed=seed,
    )
    if base["patients"] != widened["patients"]:
        raise ForecastError("the two feature sets scored different patients")

    patients = base["patients"]
    y = base["actual"]
    base_mae = float(np.mean(np.abs(np.asarray(base["calibrated"]) - np.asarray(y))))
    wide_mae = float(np.mean(np.abs(np.asarray(widened["calibrated"]) - np.asarray(y))))
    persistence_mae = float(np.mean(np.abs(np.asarray(y))))
    gain = base_mae - wide_mae
    lo, hi, share = bootstrap_mae_gain(
        base["calibrated"], widened["calibrated"], y, patients, seed=seed + 5
    )
    resolvable = None if lo is None else bool(lo > 0.0)

    # Per-pair view: is a LONGER gap associated with a BIGGER move? This is the
    # question a reader actually asks, and it is answered per pair rather than
    # per patient because the interval varies within a patient.
    deltas = [abs(e.delta_af) for e in examples]
    days = [float(e.interval_days or 0.0) for e in examples]
    rho = spearman(days, deltas)
    pair_patients = [e.patient_id for e in examples]
    rho_lo = rho_hi = None
    if rho is not None:
        by_patient: Dict[str, List[int]] = {}
        for i, pid in enumerate(pair_patients):
            by_patient.setdefault(pid, []).append(i)
        keys = sorted(by_patient)
        rng = np.random.default_rng(seed + 11)
        draws: List[float] = []
        for _ in range(1000):
            pick = rng.integers(0, len(keys), size=len(keys))
            idx = [i for p in pick for i in by_patient[keys[int(p)]]]
            value = spearman([days[i] for i in idx], [deltas[i] for i in idx])
            if value is not None:
                draws.append(value)
        if len(draws) >= 20:
            arr = np.asarray(draws)
            rho_lo = float(np.percentile(arr, 2.5))
            rho_hi = float(np.percentile(arr, 97.5))

    reading = (
        f"Adding log(1+days) to the earlier specimen's own reading moved the "
        f"per-patient MAE from {base_mae:.4f} to {wide_mae:.4f} "
        f"(gain {gain:+.4f}, interval {lo:+.4f} to {hi:+.4f}) against a "
        f"persistence floor of {persistence_mae:.4f}"
        + (
            ", and the interval clears zero: on this cohort the gap between the "
            "draws carries skill the earlier specimen alone does not."
            if resolvable
            else ", and the interval still includes zero: on this cohort the gap "
            "between the draws adds no resolvable skill, so the earlier "
            "specimen's own reading stays the published model."
        )
        + (
            f" Across pairs the rank correlation between the gap and the size of "
            f"the move is {rho:+.3f}" if rho is not None else ""
        )
        + (
            f" (interval {rho_lo:+.3f} to {rho_hi:+.3f})."
            if rho_lo is not None and rho_hi is not None
            else "."
        )
    )

    return {
        "task": "allele_fraction_change_interval",
        "label": "does the gap between two draws add skill?",
        "unit": "MAE, per patient (positive gain = the interval model has fewer absolute errors)",
        "features_without_interval": list(base_names),
        "features_with_interval": list(base_names) + list(INTERVAL_FEATURES),
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "metrics": {
            "n_rows": len(examples),
            "n_patients": len(patients),
            "persistence_mae_per_patient": persistence_mae,
            "mae_without_interval": base_mae,
            "mae_with_interval": wide_mae,
            "gain_over_no_interval": gain,
            "gain_ci_low": lo,
            "gain_ci_high": hi,
            "gain_share_of_draws_positive": share,
            "interval_adds_resolvable_skill": resolvable,
            "spearman_gap_vs_absolute_move": rho,
            "spearman_ci_low": rho_lo,
            "spearman_ci_high": rho_hi,
            "median_shrink_without_interval": (
                float(np.median(base["chosen"])) if base["chosen"] else None
            ),
            "median_shrink_with_interval": (
                float(np.median(widened["chosen"])) if widened["chosen"] else None
            ),
        },
        "verdict": (
            "adds_skill"
            if resolvable
            else "no_resolvable_skill"
            if resolvable is False
            else "not_scored"
        ),
        "reading": reading,
        "notes": [
            "both models are shrunk lines on the SAME repeated patient-level "
            "folds; the only difference is one column, so the comparison is of a "
            "feature and not of two procedures",
            "the interval is imputed from the training fold's mean when a row "
            "lacks it, never from the row's own value and never as zero days",
            "a gap effect is confounded with why the second biopsy happened: a "
            "short interval often means a suspected progression, so this is not a "
            "treatment effect and not a causal claim about waiting",
            "these studies publish no per-specimen therapy schedule joined to the "
            "mutation rows, so an interval effect cannot be separated from "
            "treatment here",
            "the gain is a cohort-level statement about absolute allele-fraction "
            "error; it is not a per-patient prediction",
        ],
    }


def detection_examples(
    mutation_rows: Sequence[Mapping[str, Any]],
    clinical_rows: Sequence[Mapping[str, Any]],
    *,
    date_attribute: str,
    min_depth: int = MIN_DEPTH,
) -> Tuple[List[DetectionExample], Dict[str, Any]]:
    """Re-detection rows: loci the EARLIER draw measured, and whether they persist.

    This is the second question the same pairs can answer, and it has more rows
    and more patients than the change task because it does not need the locus to
    be measured twice -- only once, with a later specimen to look for it in. A
    locus missing from the later draw is scored as gone, which is the same
    construction `danon.evolution_forecast` declares for its task A: a variant is
    'gained' by its absence, so gains are excluded and only measured loci enter.
    """
    fractions, _dates, pairs, dropped_rows, dropped_pairs = _tables(
        mutation_rows, clinical_rows, date_attribute=date_attribute, min_depth=min_depth
    )
    entrez = {
        (
            str(row.get("sampleId")),
            str(row.get("startPosition")),
            str(row.get("referenceAllele")),
            str(row.get("variantAllele")),
        ): row.get("entrezGeneId")
        for row in mutation_rows
        if isinstance(row, Mapping) and row.get("sampleId")
    }

    examples: List[DetectionExample] = []
    for patient, earlier, later, days in pairs:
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
                    interval_days=float(days),
                    entrez_gene_id=entrez.get((earlier, start, ref, alt)),
                )
            )

    census = {
        "date_attribute": date_attribute,
        "n_mutation_rows": len(mutation_rows),
        "n_specimens_with_a_date": len(_dates),
        "n_pairs_with_a_positive_interval": len(pairs),
        "n_patients": len({e.patient_id for e in examples}),
        "n_examples": len(examples),
        "n_redetected": sum(1 for e in examples if e.detected_at_recurrence),
        "redetection_rate": (
            float(np.mean([e.detected_at_recurrence for e in examples])) if examples else None
        ),
        "rows_dropped": dropped_rows,
        "pairs_dropped": dropped_pairs,
        "min_depth": min_depth,
    }
    return examples, census


def interval_detection_effect(
    examples: Sequence[DetectionExample],
    *,
    n_folds: int = 5,
    n_repeats: int = 3,
    seed: int = 71,
    base_names: Sequence[str] = WITHOUT_INTERVAL,
) -> Dict[str, Any]:
    """Does ``log1p(days)`` rank persistence better than the earlier draw alone?

    The same two feature sets as the change task, scored on the same schedule,
    with the AUC difference resampled over patients. A model that ranks is not a
    model that can be read as a probability -- that distinction is left to
    `danon.evolution_forecast`'s calibration block on the cohort where it has
    probabilities worth reading.
    """
    if not examples:
        raise ForecastError("no interval detection rows to score")
    if any(e.interval_days is None for e in examples):
        raise ForecastError("a detection row reached the model without an interval")

    base = out_of_fold_scores(
        examples, "detection", base_names, n_folds=n_folds, n_repeats=n_repeats, seed=seed
    )
    widened = out_of_fold_scores(
        examples,
        "detection",
        tuple(base_names) + INTERVAL_FEATURES,
        n_folds=n_folds,
        n_repeats=n_repeats,
        seed=seed,
    )
    labels = [e.detected_at_recurrence for e in examples]
    patients = [e.patient_id for e in examples]
    auc_base = auc(base, labels)
    auc_wide = auc(widened, labels)
    lo, hi, share = bootstrap_auc_difference(
        base, widened, labels, patients, seed=seed + 9
    )
    resolvable = None if lo is None else bool(lo > 0.0)
    prevalence = float(np.mean(labels))
    reading = (
        f"Re-detection AUC moved from {_fmt(auc_base)} to {_fmt(auc_wide)} when "
        f"log(1+days) was added (difference {_fmt_diff(auc_wide, auc_base)}, "
        f"interval {_fmt_diff(lo, 0.0)} to {_fmt_diff(hi, 0.0)}) against a "
        f"prevalence of {prevalence:.3f}"
        + (
            ": the gap ranks persistence better than the earlier draw alone."
            if resolvable
            else ": the interval still includes chance, so the gap adds no "
            "resolvable ranking skill and the earlier draw stays the model."
        )
    )
    return {
        "task": "redetection_interval",
        "label": "does the gap between two draws predict which loci persist?",
        "unit": "AUC (the interval model's minus the base model's)",
        "features_without_interval": list(base_names),
        "features_with_interval": list(base_names) + list(INTERVAL_FEATURES),
        "n_folds": n_folds,
        "n_repeats": n_repeats,
        "metrics": {
            "n_rows": float(len(examples)),
            "n_patients": float(len({e.patient_id for e in examples})),
            "prevalence": prevalence,
            "auc_without_interval": auc_base,
            "auc_with_interval": auc_wide,
            "delta_auc": (None if auc_base is None or auc_wide is None else auc_wide - auc_base),
            "delta_auc_ci_low": lo,
            "delta_auc_ci_high": hi,
            "delta_auc_share_of_draws_positive": share,
            "interval_adds_resolvable_skill": resolvable,
        },
        "verdict": (
            "adds_skill" if resolvable else "no_resolvable_skill" if resolvable is False else "not_scored"
        ),
        "reading": reading,
        "notes": [
            "the label is whether a locus the earlier draw MEASURED is measured "
            "again later; loci seen only later are excluded, because a gain is "
            "re-detected by its definition",
            "both feature sets are scored on the same repeated patient-level "
            "folds, so the difference is a feature and not a procedure",
            "an AUC difference is a ranking statement inside this cohort, not a "
            "probability a clinician could act on, and not a patient outcome",
            "a gap effect is confounded with why the second biopsy happened and "
            "with treatment these studies do not publish per specimen",
        ],
    }


def _fmt(value: Optional[float]) -> str:
    return "not estimable" if value is None else f"{value:.3f}"


def _fmt_diff(value: Optional[float], origin: float) -> str:
    return "not estimable" if value is None else f"{value - origin:+.3f}"


def pooled_fixed_effect(entries: Sequence[Tuple[str, Optional[float], Optional[float], Optional[float]]]) -> Dict[str, Any]:
    """Inverse-variance summary of one effect per cohort, and its own interval.

    Cohorts are summarised, never concatenated: each one has its own depth
    distribution, panel and clinical setting, so pooling the ROWS would let the
    largest cohort speak for the others. The weights are therefore the widths of
    each cohort's own interval, and the summary says how much of the total weight
    the largest cohort carries -- a reader can see when one study is the answer.

    This is a fixed-effect summary by construction. It is not a random-effects
    estimate and it does not claim the cohorts share one true effect; it answers
    the narrower question "do these measurements, taken together, sit away from
    zero?" and nothing more.
    """
    usable = [
        (label, float(est), float(lo), float(hi))
        for label, est, lo, hi in entries
        if est is not None and lo is not None and hi is not None and hi > lo
    ]
    if len(usable) < 2:
        return {
            "n_cohorts": len(usable),
            "estimate": None,
            "ci_low": None,
            "ci_high": None,
            "clears_zero": None,
            "reading": (
                "fewer than two cohorts report an interval, so no summary is "
                "computed: one cohort's estimate is not a pooled result."
            ),
            "weights": {},
        }
    weights: Dict[str, float] = {}
    weighted_sum = 0.0
    for label, est, lo, hi in usable:
        # A 95% interval spans 3.92 standard errors; the width is used rather
        # than a re-derived SE so the summary can be checked by hand from the
        # record's own numbers.
        se = (hi - lo) / 3.919927969080379
        weight = 1.0 / (se * se)
        weights[label] = weight
        weighted_sum += weight * est
    total = sum(weights.values())
    pooled = weighted_sum / total
    se_pooled = (1.0 / total) ** 0.5
    lo_pooled = pooled - 1.959963984540054 * se_pooled
    hi_pooled = pooled + 1.959963984540054 * se_pooled
    shares = {label: round(w / total, 4) for label, w in sorted(weights.items())}
    largest = max(shares, key=shares.get)
    clears = bool(lo_pooled > 0.0 or hi_pooled < 0.0)
    direction = "above" if pooled > 0.0 else "below"
    reading = (
        f"{len(usable)} cohorts summarised by inverse variance: pooled effect "
        f"{pooled:+.4f} with interval {lo_pooled:+.4f} to {hi_pooled:+.4f}. "
        + (
            f"Zero is outside that interval (the effect sits {direction} it), so "
            "the summary is a resolved direction across these cohorts."
            if clears
            else "Zero is inside that interval, so across these cohorts the "
            "summary is unresolved."
        )
        + f" The largest single weight is {largest} at {shares[largest] * 100:.0f}% of "
        "the total, so this is a summary of heterogeneous cohorts rather than a "
        "pooled patient sample."
    )
    return {
        "n_cohorts": len(usable),
        "estimate": pooled,
        "ci_low": lo_pooled,
        "ci_high": hi_pooled,
        "clears_zero": clears,
        "weights": shares,
        "largest_weight_cohort": largest,
        "largest_weight_share": shares[largest],
        "reading": reading,
    }


def copy_number_attachment(
    examples: Sequence[Any], copy_number_rows: Sequence[Mapping[str, Any]]
) -> Tuple[List[Any], Dict[str, Any]]:
    """Attach each row's EARLIER-specimen copy number, and count the coverage.

    The join is by ``(sampleId, entrezGeneId)`` -- the specimen the row came from
    and the gene the locus sits in -- so a value can never be attached to a
    variant from a different draw or a different gene. Rows the study's CNA
    profile does not cover keep ``None`` and are imputed inside the training
    fold; they are never read as diploid.
    """
    by_key: Dict[Tuple[str, int], float] = {}
    for row in copy_number_rows:
        if not isinstance(row, Mapping):
            continue
        sample = row.get("sampleId")
        gene = row.get("entrezGeneId")
        value = row.get("value")
        if not sample or not isinstance(gene, int) or value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            by_key[(str(sample), int(gene))] = number

    attached: List[Any] = []
    hit = 0
    for example in examples:
        gene = getattr(example, "entrez_gene_id", None)
        number = (
            by_key.get((example.primary_sample_id, int(gene)))
            if gene is not None
            else None
        )
        if number is not None:
            hit += 1
            example = replace(example, primary_copy_number=number)
        attached.append(example)
    census = {
        "n_rows": len(examples),
        "n_rows_with_copy_number": hit,
        "share_with_copy_number": (hit / len(examples)) if examples else None,
        "n_copy_number_records": len(copy_number_rows),
        "n_genes_in_profile": len({gene for _s, gene in by_key}),
        "n_samples_in_profile": len({sample for sample, _g in by_key}),
    }
    return attached, census


def purity_coverage(
    clinical_rows: Sequence[Mapping[str, Any]], *, attribute_tokens: Sequence[str] = ("PURIT", "PLOID")
) -> Dict[str, Any]:
    """What a study publishes about tumour purity, counted from its own columns.

    Purity is the dilution factor behind every allele fraction, so a model of
    clonal change wants it. It is also the thing these cohorts most often do not
    publish -- and "not published" has to be counted rather than assumed, because
    a purity imputed from nothing would be a covariate invented by the analyst.
    """
    attributes = sorted(
        {
            str(r.get("clinicalAttributeId"))
            for r in clinical_rows
            if isinstance(r, Mapping) and r.get("clinicalAttributeId")
        }
    )
    matched = [a for a in attributes if any(t in a.upper() for t in attribute_tokens)]
    counts = {}
    for attribute in matched:
        values = [
            r.get("value")
            for r in clinical_rows
            if isinstance(r, Mapping) and r.get("clinicalAttributeId") == attribute
        ]
        numeric = 0
        for value in values:
            try:
                float(value)
                numeric += 1
            except (TypeError, ValueError):
                continue
        counts[attribute] = {"n_values": len(values), "n_numeric": numeric}
    return {
        "attributes_matched": matched,
        "n_rows_with_purity": sum(v["n_numeric"] for v in counts.values()),
        "n_specimens": len(
            {
                str(r.get("sampleId"))
                for r in clinical_rows
                if isinstance(r, Mapping) and r.get("sampleId")
            }
        ),
        "per_attribute": counts,
        "is_published": bool(matched and any(v["n_numeric"] for v in counts.values())),
    }


def copy_number_effect(
    examples: Sequence[Any],
    task: str,
    *,
    n_folds: int = 5,
    n_repeats: int = 3,
    inner_folds: int = 3,
    seed: int = 71,
) -> Dict[str, Any]:
    """Does the earlier specimen's copy number at the locus add out-of-fold skill?

    Same procedure as every other comparison in this module: two models on the
    same patient-level folds, differing by the declared copy-number columns, with
    the difference resampled over patients. A locus in four copies reads at
    twice the fraction of the same clone in two, so if copy number were doing
    work the columns would show it -- and if they do not, the reading says so.
    """
    if not examples:
        raise ForecastError("no rows to score for copy number")
    with_cn = sum(1 for e in examples if getattr(e, "primary_copy_number", None) is not None)
    coverage = with_cn / len(examples)
    metrics: Dict[str, Any] = {
        "n_rows": len(examples),
        "n_patients": len({e.patient_id for e in examples}),
        "n_rows_with_copy_number": with_cn,
        "share_with_copy_number": coverage,
    }
    if coverage < 0.5:
        return {
            "task": f"copy_number_{task}",
            "label": "does the earlier specimen's copy number add skill?",
            "unit": "not scored",
            "features_without": list(WITHOUT_INTERVAL),
            "features_with": list(WITH_COPY_NUMBER),
            "metrics": metrics,
            "verdict": "not_scored",
            "reading": (
                f"copy number covers {with_cn} of {len(examples)} rows "
                f"({coverage * 100:.0f}%), below the declared half-cohort floor, so "
                "the comparison is not scored: a covariate present on a minority of "
                "rows tests the imputation rather than the biology."
            ),
            "notes": [],
        }
    if task == "detection":
        base = out_of_fold_scores(
            examples, "detection", WITHOUT_INTERVAL, n_folds=n_folds, n_repeats=n_repeats, seed=seed
        )
        widened = out_of_fold_scores(
            examples, "detection", WITH_COPY_NUMBER, n_folds=n_folds, n_repeats=n_repeats, seed=seed
        )
        labels = [e.detected_at_recurrence for e in examples]
        patients = [e.patient_id for e in examples]
        base_score, wide_score = auc(base, labels), auc(widened, labels)
        lo, hi, share = bootstrap_auc_difference(base, widened, labels, patients, seed=seed + 4)
        point = None if base_score is None or wide_score is None else wide_score - base_score
        resolvable = None if lo is None else bool(lo > 0.0)
        metrics.update(
            {
                "auc_without_copy_number": base_score,
                "auc_with_copy_number": wide_score,
                "delta_auc": point,
                "delta_auc_ci_low": lo,
                "delta_auc_ci_high": hi,
                "delta_auc_share_of_draws_positive": share,
                "adds_resolvable_skill": resolvable,
            }
        )
        reading = (
            f"With the earlier specimen's copy number in, re-detection AUC moves "
            f"from {_fmt(base_score)} to {_fmt(wide_score)} "
            f"(difference {_fmt_diff(wide_score, base_score) if point is not None else 'not estimable'}, "
            f"interval {_fmt_diff(lo, 0.0)} to {_fmt_diff(hi, 0.0)}) on {with_cn} of "
            f"{len(examples)} rows."
            + (
                " The interval clears chance, so the locus's own copy number ranks "
                "persistence beyond what the fraction and depth already carry."
                if resolvable
                else " The interval includes chance, so copy number adds no "
                "resolvable ranking skill here."
            )
        )
    else:
        base = calibrated_predictions(
            examples, names=WITHOUT_INTERVAL, n_folds=n_folds, n_repeats=n_repeats,
            inner_folds=inner_folds, seed=seed,
        )
        widened = calibrated_predictions(
            examples, names=WITH_COPY_NUMBER, n_folds=n_folds, n_repeats=n_repeats,
            inner_folds=inner_folds, seed=seed,
        )
        y = base["actual"]
        base_mae = float(np.mean(np.abs(np.asarray(base["calibrated"]) - np.asarray(y))))
        wide_mae = float(np.mean(np.abs(np.asarray(widened["calibrated"]) - np.asarray(y))))
        gain = base_mae - wide_mae
        lo, hi, share = bootstrap_mae_gain(
            base["calibrated"], widened["calibrated"], y, base["patients"], seed=seed + 4
        )
        resolvable = None if lo is None else bool(lo > 0.0)
        metrics.update(
            {
                "mae_without_copy_number": base_mae,
                "mae_with_copy_number": wide_mae,
                "gain_over_no_copy_number": gain,
                "gain_ci_low": lo,
                "gain_ci_high": hi,
                "gain_share_of_draws_positive": share,
                "adds_resolvable_skill": resolvable,
            }
        )
        reading = (
            f"With the earlier specimen's copy number in, per-patient MAE moves "
            f"from {base_mae:.4f} to {wide_mae:.4f} (gain {gain:+.4f}, interval "
            f"{_fmt_diff(lo, 0.0)} to {_fmt_diff(hi, 0.0)}) on {with_cn} of "
            f"{len(examples)} rows."
            + (
                " The interval clears zero, so the locus's own copy number carries "
                "skill beyond the fraction and depth."
                if resolvable
                else " The interval includes zero, so copy number adds no resolvable "
                "skill here."
            )
        )
    return {
        "task": f"copy_number_{task}",
        "label": "does the earlier specimen's copy number add skill?",
        "unit": "AUC" if task == "detection" else "MAE, per patient",
        "features_without": list(WITHOUT_INTERVAL),
        "features_with": list(WITH_COPY_NUMBER),
        "metrics": metrics,
        "verdict": (
            "adds_skill" if resolvable else "no_resolvable_skill" if resolvable is False else "not_scored"
        ),
        "reading": reading,
        "notes": [
            "the copy number is the EARLIER specimen's, because the later draw's "
            "is not known when the forecast is made",
            "af_over_copy_number is af/(cn/2): the fraction a PURE sample would "
            "show at diploid copy number. It removes the amplification artefact "
            "and says nothing about dilution by normal cells",
            "a row without a copy number is imputed from the training fold, never "
            "read as diploid",
        ],
    }
