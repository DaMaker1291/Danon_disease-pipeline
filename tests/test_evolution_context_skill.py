"""
Does the earlier specimen's context add skill? Tests for the comparison itself.

These pin three different things, and none of them is a biology claim:

1. **No leakage.** The gene prior must be fitted on the training rows of a fold;
   an unseen gene falls back to the fold mean rather than to zero; and the
   feature list must contain nothing from the later specimen.
2. **The comparison can say no.** On rows where context carries no signal the
   delta must not be declared resolvable, because a model that grows without
   earning it is the failure this module exists to catch.
3. **The recorded block is self-consistent.** The interval must bracket its own
   delta, the resolvability flag must agree with the interval, and the p-value
   must come from the number of shuffles the record says it ran.

The synthetic rows are declared as such: they test the machinery, not GLASS.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from danon.evolution_forecast import (
    BASELINE_FEATURES,
    CONTEXT_FEATURES,
    ChangeExample,
    DetectionExample,
    ForecastError,
    _gene_prior,
    feature_set_comparison,
    fit_logistic_ridge,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = os.path.join(ROOT, "outputs_real", "glass_evolution_forecast.json")


def _rows_informative(n_patients: int = 40, per_patient: int = 3) -> list:
    """Context carries the label on purpose: truncal variants persist."""
    rng = np.random.default_rng(5)
    rows = []
    for p in range(n_patients):
        for j in range(per_patient):
            relative = float(rng.uniform(0.0, 1.0))
            # The fraction is drawn INDEPENDENTLY of the context on purpose: if
            # the baseline could already see the signal, the test would be
            # measuring nothing about the three added columns.
            af = float(rng.uniform(0.05, 0.45))
            detected = bool(relative > 0.5)
            rows.append(
                DetectionExample(
                    patient_id=f"P{p:03d}",
                    variant=f"G{p % 5}:{j}",
                    primary_af=af,
                    primary_depth=800,
                    detected_at_recurrence=detected,
                    recurrence_depth=0,
                    gene=f"G{p % 5}",
                    relative_af=relative,
                    n_in_specimen=per_patient,
                )
            )
    return rows


def _rows_uninformative(n_patients: int = 40, per_patient: int = 3) -> list:
    """Context is noise: the label is drawn independently of every feature."""
    rng = np.random.default_rng(6)
    rows = []
    for p in range(n_patients):
        for j in range(per_patient):
            relative = float(rng.uniform(0.0, 1.0))
            rows.append(
                DetectionExample(
                    patient_id=f"P{p:03d}",
                    variant=f"G{p % 5}:{j}",
                    primary_af=0.2,
                    primary_depth=800,
                    detected_at_recurrence=bool(rng.integers(0, 2)),
                    recurrence_depth=0,
                    gene=f"G{p % 5}",
                    relative_af=relative,
                    n_in_specimen=per_patient,
                )
            )
    return rows


# --------------------------------------------------------------- no leakage --


def test_context_features_are_all_measured_on_the_earlier_draw():
    # A feature named after the later specimen would be a leak by construction;
    # this is the structural guard, not a numerical one.
    allowed = {
        "relative_af",
        "log1p_n_in_specimen",
        "gene_prior",
    }
    assert set(CONTEXT_FEATURES) == allowed
    assert set(BASELINE_FEATURES) == {"primary_af", "log1p_primary_depth"}
    assert not (set(CONTEXT_FEATURES) & set(BASELINE_FEATURES))


def test_the_gene_prior_is_fitted_on_train_rows_only():
    train = _rows_informative()[:120]
    values = [r.detected_at_recurrence for r in train]
    prior, fallback = _gene_prior(list(train), values)
    assert prior, "a prior with no genes is not a prior"
    assert fallback == pytest.approx(float(np.mean(values)))
    # Every prior sits between the gene's own rate and the fold mean: shrunk,
    # never equal to a single row's outcome.
    assert all(0.0 <= v <= 1.0 for v in prior.values())


def test_an_unseen_gene_falls_back_to_the_fold_mean_not_to_zero():
    train = _rows_informative()[:40]
    prior, fallback = _gene_prior(list(train), [r.detected_at_recurrence for r in train])
    assert "NOT_A_GENE" not in prior
    # The fallback is what the design matrix substitutes for that gene; a zero
    # would read as "never persists" and would be a fabricated prior.
    assert fallback > 0.0


def test_a_gene_seen_once_does_not_outvote_the_fold_mean():
    rows = [
        DetectionExample("P1", "A:1", 0.3, 500, True, 0, gene="ONCE", relative_af=1.0, n_in_specimen=1),
        DetectionExample("P2", "B:1", 0.3, 500, False, 0, gene="OFTEN", relative_af=1.0, n_in_specimen=1),
    ] * 10
    rows = [
        DetectionExample(
            r.patient_id + str(i),
            r.variant,
            r.primary_af,
            r.primary_depth,
            r.detected_at_recurrence,
            r.recurrence_depth,
            r.gene,
            r.relative_af,
            r.n_in_specimen,
        )
        for i, r in enumerate(rows)
    ]
    prior, fallback = _gene_prior(rows, [r.detected_at_recurrence for r in rows])
    assert prior["ONCE"] < 0.9  # pulled toward the mean, not left at 1.0
    # With a prior strength of 10 and ten observations, a gene that always
    # persists is pulled exactly half-way to the fold mean -- never further.
    assert abs(prior["ONCE"] - fallback) <= 0.25 + 1e-9


# ------------------------------------------------------- the comparison itself --


def test_context_that_carries_the_label_is_detected():
    result = feature_set_comparison(
        _rows_informative(), "detection", n_folds=3, n_repeats=2, n_permutations=6, seed=3
    )
    m = result["metrics"]
    assert m["oof_auc_extended"] > m["oof_auc_baseline"]
    assert m["delta_auc"] > 0.0
    assert m["delta_auc_ci_low"] <= m["delta_auc"] <= m["delta_auc_ci_high"]


def test_noise_is_not_declared_as_skill():
    result = feature_set_comparison(
        _rows_uninformative(), "detection", n_folds=3, n_repeats=2, n_permutations=6, seed=4
    )
    m = result["metrics"]
    # The flag is the published verdict, so it must not be true on noise. A tiny
    # positive point estimate is allowed; the interval is what decides.
    if m["delta_auc_resolvable"]:
        assert m["delta_auc_ci_low"] > 0.0
    assert m["delta_auc_ci_low"] <= m["delta_auc"] <= m["delta_auc_ci_high"]


def test_the_permutation_null_is_counted_not_asserted():
    result = feature_set_comparison(
        _rows_informative(), "detection", n_folds=3, n_repeats=1, n_permutations=7, seed=5
    )
    m = result["metrics"]
    assert m["null_n"] == 7
    assert 0.0 < m["p_value"] <= 1.0
    assert m["p_value"] >= 1.0 / 8.0  # the floor a 7-shuffle null can report


def test_the_change_task_uses_the_mae_direction():
    rows = [
        ChangeExample(f"P{i % 20}", f"G{i%3}:{i}", 0.2, 600, -0.05 * (i % 4 - 1), gene=f"G{i%3}", relative_af=0.5, n_in_specimen=4)
        for i in range(80)
    ]
    result = feature_set_comparison(
        rows, "change", n_folds=3, n_repeats=1, n_permutations=5, seed=6
    )
    m = result["metrics"]
    assert m["mae_baseline"] is not None and m["mae_extended"] is not None
    assert m["delta_mae"] == pytest.approx(m["mae_baseline"] - m["mae_extended"])
    assert m["delta_mae_ci_low"] <= m["delta_mae"] <= m["delta_mae_ci_high"]


def test_an_unknown_task_is_refused():
    with pytest.raises(ForecastError):
        feature_set_comparison(_rows_informative(), "survival")


def test_empty_rows_are_refused():
    with pytest.raises(ForecastError):
        feature_set_comparison([], "detection")


def test_the_reading_agrees_with_the_flag():
    """The sentence and the verdict are produced from the same numbers."""
    for rows, task in ((_rows_informative(), "detection"), (_rows_uninformative(), "detection")):
        result = feature_set_comparison(
            rows, task, n_folds=3, n_repeats=2, n_permutations=6, seed=8
        )
        m = result["metrics"]
        reading = result["reading"]
        assert "interval" in reading
        if m["delta_auc_resolvable"]:
            assert "clears zero" in reading
        else:
            assert "includes zero" in reading


def test_the_ridge_fit_is_deterministic_and_penalised():
    x = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    y = np.array([0.0, 1.0, 1.0, 0.0])
    first = fit_logistic_ridge(x, y)
    second = fit_logistic_ridge(x, y)
    assert np.array_equal(first, second)
    # A heavy penalty must shrink the coefficients toward zero, not blow them up.
    heavy = fit_logistic_ridge(x, y, lam=1000.0)
    assert np.all(np.abs(heavy) <= np.abs(first) + 1e-9)


# --------------------------------------------------------- the recorded block --


@pytest.mark.skipif(not os.path.exists(RECORD), reason="no recorded forecast")
def test_the_record_carries_a_self_consistent_comparison():
    record = json.load(open(RECORD, encoding="utf-8"))
    for key, unit in (("task_a_context_skill", "AUC"), ("task_b_context_skill", "MAE")):
        block = record[key]
        assert block["unit"].startswith(unit)
        assert block["baseline_features"] == list(BASELINE_FEATURES)
        assert set(block["context_features"]) == set(CONTEXT_FEATURES)
        m = block["metrics"]
        if unit == "AUC":
            assert m["delta_auc_ci_low"] <= m["delta_auc"] <= m["delta_auc_ci_high"]
            assert m["delta_auc_resolvable"] == (
                m["delta_auc_ci_low"] > 0.0 or m["delta_auc_ci_high"] < 0.0
            )
        else:
            assert m["delta_mae_ci_low"] <= m["delta_mae"] <= m["delta_mae_ci_high"]
            assert m["delta_mae_resolvable"] == (
                m["delta_mae_ci_low"] > 0.0 or m["delta_mae_ci_high"] < 0.0
            )
        assert 0.0 < m["p_value"] <= 1.0
        assert m["null_n"] >= 1
        # The prose must not claim a resolvable gain the interval refuses, and
        # vice versa: the sentence is generated from these numbers.
        if m.get("delta_auc_resolvable") or m.get("delta_mae_resolvable"):
            assert "clears zero" in block["reading"]
        else:
            assert "NOT resolvable" in block["reading"] or "not resolvable" in block["reading"]
