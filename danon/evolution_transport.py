"""Does the fitted model of molecular change predict a cohort it never saw?

WHY THIS EXISTS
---------------
`danon.interval_evolution` scores how far an allele fraction moves inside a
cohort and whether the gap between two draws adds anything. Every number it
publishes is a WITHIN-cohort cross-validation: the model is refitted inside the
cohort, on that cohort's own patients. That answers "is there a signal here",
and it cannot answer the question a reader actually has -- *would this forecast
work on the next cohort?* A line that only works where it was fitted is a
description of that cohort, not a model of evolution.

WHAT THIS MEASURES
------------------
For each cohort in turn: fit the line on every OTHER cohort, take the shrinkage
and the gene prior from those other cohorts alone, and predict the held-out one
with no refitting. Score it three ways on the same patients:

* transported MAE;
* predicting no change at all (the persistence floor);
* the same feature set refitted and cross-validated INSIDE the cohort -- what the
  published record reports.

A transport that loses to persistence is a negative result and is kept. The
within-cohort comparison is the honest size of what a cohort's own patients buy
the model, which is the price of transport and not a defect to be hidden.

WHAT IT CANNOT SAY
------------------
These are different cancers with different declared panels. A transport failure
can be a panel mismatch rather than a failure of the biology, and the record
cannot separate the two. Nothing here is a treatment effect, a prognosis, or a
survival claim: no therapy and no outcome is joined to these rows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from danon.evolution_forecast import (
    CALIBRATION_GRID,
    ChangeExample,
    ForecastError,
    _fit_predict_change,
    bootstrap_mae_gain,
    calibrated_predictions,
    repeated_folds,
)
from danon.interval_evolution import WITHOUT_INTERVAL, pooled_fixed_effect

#: A transport arm needs this many patients on BOTH sides before it is scored.
#: Below it a per-patient bootstrap is resampling a handful of people.
MIN_TRANSPORT_PATIENTS = 10


def shrink_on_training_cohorts(
    train: Sequence[ChangeExample],
    *,
    inner_folds: int = 3,
    grid: Optional[Sequence[float]] = None,
    seed: int = 421,
    features: Sequence[str] = WITHOUT_INTERVAL,
) -> Tuple[float, Optional[float]]:
    """Choose how much of the fitted magnitude to keep, on the TRAINING cohorts.

    The held-out cohort never touches this decision: the grid is scored by
    patient-level inner folds *inside* the training rows, exactly as
    :func:`danon.evolution_forecast.calibrated_predictions` chooses it inside its
    own training folds. A transport run that let the held-out cohort pick its own
    shrinkage would be refitting, which is the thing being tested.
    """
    grid = tuple(grid if grid is not None else CALIBRATION_GRID)
    patients = [e.patient_id for e in train]
    n_patients = len(set(patients))
    if n_patients < 3:
        return 1.0, None
    splits = repeated_folds(
        patients,
        n_folds=max(2, min(inner_folds, n_patients - 1)),
        n_repeats=1,
        seed=seed,
    )
    best_shrink, best_mae = 1.0, float("inf")
    for shrink in grid:
        preds: List[float] = []
        actual: List[float] = []
        for split in splits:
            train_ids = set(split.train_patients)
            test_ids = set(split.test_patients)
            inner_train = [e for e in train if e.patient_id in train_ids]
            inner_test = [e for e in train if e.patient_id in test_ids]
            if not inner_train or not inner_test:
                continue
            preds.extend(_fit_predict_change(inner_train, inner_test, features, shrink))
            actual.extend(e.delta_af for e in inner_test)
        if not preds:
            continue
        mae = float(np.mean(np.abs(np.asarray(preds) - np.asarray(actual))))
        if mae < best_mae:
            best_shrink, best_mae = float(shrink), mae
    return best_shrink, (None if best_mae == float("inf") else best_mae)


def rank_correlation_with_interval(
    predictions: Sequence[float],
    actual: Sequence[float],
    patients: Sequence[str],
    *,
    n_draws: int = 1000,
    seed: int = 17,
) -> Dict[str, Any]:
    """Spearman(predicted, actual) per patient, with a patient-clustered interval.

    Why this exists beside the MAE: MAE is an ABSOLUTE quantity, so a cohort
    whose changes are simply smaller or larger than the training cohorts' is
    penalised even when the model orders its patients correctly. A rank
    correlation is scale-free, and ordering is what a forecast is used for --
    which locus or patient is at higher risk of a bigger move. It is reported
    with its own interval and never substituted for the MAE: a model can rank
    perfectly and still be useless in absolute terms.
    """
    from danon.interval_evolution import spearman

    rho = spearman(predictions, actual)
    if rho is None or len(set(patients)) < 3:
        return {
            "spearman": rho,
            "ci_low": None,
            "ci_high": None,
            "share_of_draws_positive": None,
            "ranks_positively": None,
        }
    rng = np.random.default_rng(seed)
    draws: List[float] = []
    for _ in range(n_draws):
        pick = rng.integers(0, len(patients), size=len(patients))
        value = spearman([predictions[i] for i in pick], [actual[i] for i in pick])
        if value is not None:
            draws.append(value)
    if len(draws) < 20:
        return {
            "spearman": rho,
            "ci_low": None,
            "ci_high": None,
            "share_of_draws_positive": None,
            "ranks_positively": None,
        }
    arr = np.asarray(draws)
    return {
        "spearman": rho,
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "share_of_draws_positive": float(np.mean(arr > 0.0)),
        "ranks_positively": bool(np.percentile(arr, 2.5) > 0.0),
    }


def per_patient(
    examples: Sequence[ChangeExample], predictions: Sequence[float]
) -> Tuple[List[str], List[float], List[float]]:
    """One prediction and one label per patient, in sorted patient order."""
    by_prediction: Dict[str, List[float]] = {}
    by_actual: Dict[str, List[float]] = {}
    for example, value in zip(examples, predictions):
        by_prediction.setdefault(example.patient_id, []).append(float(value))
        by_actual.setdefault(example.patient_id, []).append(float(example.delta_af))
    patients = sorted(by_prediction)
    return (
        patients,
        [float(np.mean(by_prediction[p])) for p in patients],
        [float(np.mean(by_actual[p])) for p in patients],
    )


def transport_change_effect(
    records: Mapping[str, Sequence[ChangeExample]],
    *,
    n_folds: int = 5,
    n_repeats: int = 3,
    inner_folds: int = 3,
    seed: int = 71,
    restrict_to_shared_genes: bool = False,
) -> Dict[str, Any]:
    """Fit on every OTHER cohort, predict this one -- no refitting.

    Each held-out cohort is scored by a line whose coefficients, shrinkage and
    gene prior come entirely from the other cohorts. An unseen gene falls back to
    the training prior's fallback rather than to the held-out cohort's own mean,
    which is what makes this transport rather than a refit with a shared prior.

    The paired difference between transport and persistence is bootstrapped over
    patients. The difference to the within-cohort refit is bootstrapped over the
    same patients, because both predictions are scored on identical rows.
    """
    if len(records) < 2:
        raise ForecastError("transport needs at least two cohorts")

    # A panel mismatch is one of the two explanations a transport failure cannot
    # separate (the other is a difference in clonal dynamics). This arm removes
    # the first by keeping only loci in genes EVERY cohort's panel measured, so
    # a failure here cannot be blamed on a locus one panel never looked at. The
    # cost is stated rather than hidden: how many genes survived and what share
    # of the rows they keep.
    shared_genes: Optional[set] = None
    retained_share: Optional[float] = None
    genes_available: Dict[str, int] = {}
    if restrict_to_shared_genes:
        per_cohort_genes: Dict[str, set] = {}
        for cohort, rows in records.items():
            ids = {e.entrez_gene_id for e in rows if e.entrez_gene_id is not None}
            per_cohort_genes[cohort] = ids
            genes_available[cohort] = len(ids)
        shared_genes = set.intersection(*per_cohort_genes.values())
        if not shared_genes:
            raise ForecastError(
                "no gene is measured by every cohort's panel, so a shared-panel "
                "transport arm cannot be formed"
            )
        kept = sum(
            1
            for rows in records.values()
            for e in rows
            if e.entrez_gene_id in shared_genes
        )
        total = sum(len(rows) for rows in records.values())
        retained_share = kept / total if total else None
        records = {
            cohort: [e for e in rows if e.entrez_gene_id in shared_genes]
            for cohort, rows in records.items()
            if any(e.entrez_gene_id in shared_genes for e in rows)
        }
        if len(records) < 2:
            raise ForecastError(
                "the shared panel leaves fewer than two cohorts with rows"
            )

    tagged: Dict[str, List[ChangeExample]] = {}
    for cohort, rows in records.items():
        if not rows:
            continue
        tagged[cohort] = [
            ChangeExample(
                patient_id=f"{cohort}|{e.patient_id}",
                variant=e.variant,
                primary_af=e.primary_af,
                primary_depth=e.primary_depth,
                delta_af=e.delta_af,
                gene=e.gene,
                relative_af=e.relative_af,
                n_in_specimen=e.n_in_specimen,
                tmz_exposed=e.tmz_exposed,
                idh_mutant=e.idh_mutant,
                primary_sample_id=e.primary_sample_id,
                recurrence_sample_id=e.recurrence_sample_id,
                primary_purity=e.primary_purity,
                recurrence_purity=e.recurrence_purity,
                interval_days=e.interval_days,
            )
            for e in rows
        ]
    cohorts = sorted(tagged)
    if len(cohorts) < 2:
        raise ForecastError("transport needs at least two non-empty cohorts")

    rows_out: List[Dict[str, Any]] = []
    for held_out in cohorts:
        train = [e for cohort in cohorts if cohort != held_out for e in tagged[cohort]]
        test = tagged[held_out]
        n_patients = len({e.patient_id for e in test})
        n_train_patients = len({e.patient_id for e in train})
        if n_patients < MIN_TRANSPORT_PATIENTS or n_train_patients < MIN_TRANSPORT_PATIENTS:
            rows_out.append(
                {
                    "study_id": held_out,
                    "scored": False,
                    "reason": (
                        f"too few patients to transport: {n_patients} held out, "
                        f"{n_train_patients} in training (minimum "
                        f"{MIN_TRANSPORT_PATIENTS})"
                    ),
                }
            )
            continue
        shrink, shrink_mae = shrink_on_training_cohorts(
            train, inner_folds=inner_folds, seed=seed + 1
        )
        transported = _fit_predict_change(train, test, WITHOUT_INTERVAL, shrink)
        patients, predictions, actual = per_patient(test, transported)
        mae_transport = float(np.mean(np.abs(np.asarray(predictions) - np.asarray(actual))))
        mae_persistence = float(np.mean(np.abs(np.asarray(actual))))
        zero = [0.0] * len(predictions)
        lo, hi, share = bootstrap_mae_gain(
            zero, predictions, actual, patients, seed=seed + 3
        )
        ranking = rank_correlation_with_interval(
            predictions, actual, patients, seed=seed + 7
        )
        # The within-cohort reference: the same feature set, refitted inside the
        # cohort, cross-validated there. Untagged patients, because
        # ``calibrated_predictions`` groups by patient id.
        within = calibrated_predictions(
            list(records[held_out]),
            names=WITHOUT_INTERVAL,
            n_folds=n_folds,
            n_repeats=n_repeats,
            inner_folds=inner_folds,
            seed=seed,
        )
        within_by_patient = dict(zip(within["patients"], within["calibrated"]))
        index = {p: i for i, p in enumerate(patients)}
        shared = [p for p in patients if p.split("|", 1)[1] in within_by_patient]
        within_pred = [within_by_patient[p.split("|", 1)[1]] for p in shared]
        transport_pred = [predictions[index[p]] for p in shared]
        shared_actual = [actual[index[p]] for p in shared]
        mae_within = float(
            np.mean(np.abs(np.asarray(within_pred) - np.asarray(shared_actual)))
        )
        mae_transport_shared = float(
            np.mean(np.abs(np.asarray(transport_pred) - np.asarray(shared_actual)))
        )
        w_lo, w_hi, _w_share = bootstrap_mae_gain(
            transport_pred, within_pred, shared_actual, shared, seed=seed + 5
        )
        rows_out.append(
            {
                "study_id": held_out,
                "scored": True,
                "n_patients": len(patients),
                "n_rows": len(test),
                "n_training_patients": n_train_patients,
                "n_training_rows": len(train),
                "chosen_shrink": shrink,
                "chosen_shrink_inner_mae": shrink_mae,
                "metrics": {
                    "mae_transport": mae_transport,
                    "mae_persistence": mae_persistence,
                    "gain_over_persistence": mae_persistence - mae_transport,
                    "gain_ci_low": lo,
                    "gain_ci_high": hi,
                    "gain_share_of_draws_positive": share,
                    "transport_beats_persistence": None if lo is None else bool(lo > 0.0),
                    "mae_within_cohort": mae_within,
                    "transport_minus_within": mae_transport_shared - mae_within,
                    "transport_minus_within_ci_low": w_lo,
                    "transport_minus_within_ci_high": w_hi,
                    "n_patients_shared_with_within": len(shared),
                    "spearman_predicted_vs_actual": ranking["spearman"],
                    "spearman_ci_low": ranking["ci_low"],
                    "spearman_ci_high": ranking["ci_high"],
                    "ranks_positively": ranking["ranks_positively"],
                },
                "verdict": (
                    "transports"
                    if lo is not None and lo > 0.0
                    else "no_resolvable_skill"
                    if lo is not None
                    else "not_scored"
                ),
            }
        )

    scored = [r for r in rows_out if r["scored"]]
    entries = [
        (
            r["study_id"],
            r["metrics"]["gain_over_persistence"],
            r["metrics"]["gain_ci_low"],
            r["metrics"]["gain_ci_high"],
        )
        for r in scored
    ]
    pooled = pooled_fixed_effect(entries) if entries else None
    n_beats = sum(1 for r in scored if r["metrics"]["transport_beats_persistence"] is True)
    # Transport MAE minus the within-cohort MAE: positive means transporting was
    # worse, so a refit inside the cohort wins. The CI has to exclude zero in
    # that direction before the row is counted -- a positive point difference
    # whose interval contains zero is not a refit win.
    n_refit_beats = sum(
        1
        for r in scored
        if r["metrics"]["transport_minus_within_ci_low"] is not None
        and r["metrics"]["transport_minus_within_ci_low"] > 0.0
    )
    n_ranks = sum(1 for r in scored if r["metrics"]["ranks_positively"] is True)
    reading = (
        f"Each cohort was predicted by a line fitted on the other {len(cohorts) - 1}, "
        f"with its shrinkage and gene prior taken from those cohorts alone. "
        f"Transport beats persistence in {n_beats} of {len(scored)} cohorts"
        + (
            f", and the inverse-variance summary of the gain is "
            f"{pooled['estimate']:+.4f} ({pooled['ci_low']:+.4f} to "
            f"{pooled['ci_high']:+.4f})"
            if pooled
            and isinstance(pooled.get("estimate"), float)
            and isinstance(pooled.get("ci_low"), float)
            and isinstance(pooled.get("ci_high"), float)
            else ""
        )
        + (
            f". Refitting inside the cohort is better than transporting into it in "
            f"{n_refit_beats} of {len(scored)} cohorts, which is the size of what "
            f"the cohort's own patients add."
            if scored
            else "."
        )
        + (
            f" On ORDERING rather than absolute error -- a scale-free reading the "
            f"MAE cannot give -- the transported line ranks patients positively in "
            f"{n_ranks} of {len(scored)} cohorts."
            if scored
            else ""
        )
    )
    return {
        "task": "transport_change_across_cohorts",
        "label": "does a model of molecular change predict a cohort it never saw?",
        "unit": (
            "MAE, per patient (positive gain = the transported line has fewer "
            "absolute errors than predicting no change)"
        ),
        "features": list(WITHOUT_INTERVAL),
        "n_cohorts": len(scored),
        "n_cohorts_beating_persistence": n_beats,
        "n_cohorts_where_refitting_wins": n_refit_beats,
        "n_cohorts_ranking_positively": n_ranks,
        "restricted_to_shared_genes": bool(restrict_to_shared_genes),
        "n_shared_genes": len(shared_genes) if shared_genes is not None else None,
        "genes_available": genes_available or None,
        "rows_retained_share": retained_share,
        "pooled_gain_over_persistence": pooled,
        "cohorts": rows_out,
        "verdict": (
            "transports"
            if scored and n_beats >= max(2, (len(scored) + 1) // 2)
            else "does_not_transport"
            if scored
            else "not_scored"
        ),
        "reading": reading,
        "notes": [
            "the held-out cohort never picks its own shrinkage: the grid is chosen "
            "inside the training cohorts, so this is transport and not a refit",
            *(
                [
                    f"this arm keeps only loci in genes every cohort's panel "
                    f"measured ({len(shared_genes)} genes), which retains "
                    f"{retained_share:.1%} of the rows; a failure here cannot be "
                    f"blamed on a locus one panel never looked at, and the rows "
                    f"the restriction costs are counted rather than dropped "
                    f"silently"
                ]
                if restrict_to_shared_genes and shared_genes is not None and retained_share is not None
                else []
            ),
            "the rank correlation is scale-free and is reported beside the MAE, "
            "never instead of it: a line can order patients correctly and still be "
            "unusable in absolute terms",
            "the gene prior is learned on the training cohorts and applied to the "
            "held-out one; a gene it has never seen falls back to the training "
            "prior's fallback rather than to the held-out cohort's own mean",
            "the within-cohort reference is the same feature set refitted and "
            "cross-validated inside the cohort, scored on the same patients, so "
            "the difference between the two is what the cohort's own patients add",
            "these are different cancers with different declared panels: a "
            "transport that fails here may be failing because the panels share no "
            "genes, not because time or clonal dynamics differ",
            "no therapy, outcome or survival is joined to these rows, so nothing "
            "here is a treatment effect or a prognosis",
        ],
    }
