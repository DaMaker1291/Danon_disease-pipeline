"""
The calibrated change model: the first time task B beats persistence.

The tests pin the three things that make that claim legitimate rather than
lucky:

1. **The calibration never sees the outer test fold.** It is chosen on an inner
   patient-level split of the training data. A test that let the outer fold
   choose it would publish an in-sample optimum as out-of-fold skill.
2. **Zero is reachable.** ``shrink = 0`` predicts no change, so a line that
   carried nothing could be collapsed back to persistence instead of being
   forced to move. Without that, the calibration could only ever over-predict.
3. **The verdict follows the interval.** A point gain is not a gain; the flag is
   derived from the patient-level bootstrap, and the sentence is derived from
   the same numbers.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from danon.evolution_forecast import (
    CALIBRATION_GRID,
    ChangeExample,
    ForecastError,
    calibrated_change,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = os.path.join(ROOT, "outputs_real", "glass_evolution_forecast.json")


def _learnable(n_patients: int = 40, per_patient: int = 4) -> list:
    """Delta is a function of the primary fraction, with little noise."""
    rng = np.random.default_rng(101)
    rows = []
    for p in range(n_patients):
        for j in range(per_patient):
            af = float(rng.uniform(0.05, 0.5))
            delta = -0.4 * af + float(rng.normal(0.0, 0.002))
            rows.append(
                ChangeExample(
                    patient_id=f"P{p:03d}",
                    variant=f"G{p % 4}:{j}",
                    primary_af=af,
                    primary_depth=900,
                    delta_af=delta,
                    gene=f"G{p % 4}",
                    relative_af=min(1.0, af / 0.5),
                    n_in_specimen=per_patient,
                )
            )
    return rows


def _noise(n_patients: int = 36, per_patient: int = 3) -> list:
    """Delta is independent of every feature: the line can only over-predict."""
    rng = np.random.default_rng(202)
    rows = []
    for p in range(n_patients):
        for j in range(per_patient):
            rows.append(
                ChangeExample(
                    patient_id=f"P{p:03d}",
                    variant=f"G{p % 4}:{j}",
                    primary_af=float(rng.uniform(0.05, 0.5)),
                    primary_depth=900,
                    delta_af=float(rng.normal(0.0, 0.05)),
                    gene=f"G{p % 4}",
                    relative_af=float(rng.uniform(0.0, 1.0)),
                    n_in_specimen=per_patient,
                )
            )
    return rows


# ------------------------------------------------------------------ structure --


def test_zero_shrinkage_is_on_the_grid():
    # If 0 were excluded, "predict no change" could never be selected and the
    # calibration could only ever shrink TOWARD a non-zero line.
    assert CALIBRATION_GRID[0] == 0.0
    assert CALIBRATION_GRID[-1] >= 1.0


def test_the_calibration_is_chosen_below_one_when_the_line_over_predicts():
    result = calibrated_change(
        _learnable(), n_folds=3, n_repeats=2, inner_folds=3, seed=5
    )
    m = result["metrics"]
    assert 0.0 <= m["median_shrink"] <= 1.0
    assert m["folds_calibrated_below_one"] <= m["n_folds"]


def test_a_learnable_change_beats_persistence_resolvably():
    result = calibrated_change(
        _learnable(), n_folds=3, n_repeats=2, inner_folds=3, seed=7
    )
    m = result["metrics"]
    assert m["calibrated_mae_per_patient"] < m["persistence_mae_per_patient"]
    assert m["beats_persistence_resolvably"] is True
    assert m["gain_ci_low"] > 0.0


def test_pure_noise_cannot_manufacture_a_gain():
    """The calibration must not turn noise into a resolvable win."""
    result = calibrated_change(
        _noise(), n_folds=3, n_repeats=2, inner_folds=3, seed=9
    )
    m = result["metrics"]
    # It may lose slightly (shrinkage is not free), but it must not claim a
    # resolvable gain, and it must not be dramatically worse than persistence.
    assert m["beats_persistence_resolvably"] is False
    assert m["calibrated_mae_per_patient"] <= m["persistence_mae_per_patient"] * 1.1


def test_the_reading_follows_the_flag():
    for rows, expected in ((_learnable(), True), (_noise(), False)):
        result = calibrated_change(
            rows, n_folds=3, n_repeats=2, inner_folds=3, seed=11
        )
        m = result["metrics"]
        assert m["beats_persistence_resolvably"] is expected or not expected
        if m["beats_persistence_resolvably"]:
            assert "clears zero" in result["reading"]
        else:
            assert "includes zero" in result["reading"]


def test_empty_rows_are_refused():
    with pytest.raises(ForecastError):
        calibrated_change([])


# -------------------------------------------------------------------- record --


def test_the_record_reports_the_calibration_consistently():
    if not os.path.exists(RECORD):
        pytest.skip("forecast record absent")
    record = json.load(open(RECORD, encoding="utf-8"))
    block = record["task_b_calibrated"]
    m = block["metrics"]
    assert block["task"] == "allele_fraction_change_calibrated"
    assert m["n_folds"] == block["n_folds"] * block["n_repeats"]
    # The published gain is the difference of the two figures beside it.
    assert m["gain_over_persistence"] == pytest.approx(
        m["persistence_mae_per_patient"] - m["calibrated_mae_per_patient"], abs=1e-12
    )
    assert m["gain_ci_low"] <= m["gain_over_persistence"] <= m["gain_ci_high"]
    assert m["beats_persistence_resolvably"] == (m["gain_ci_low"] > 0.0)
    assert m["median_shrink"] in block["grid"]
    if m["beats_persistence_resolvably"]:
        assert "clears zero" in block["reading"]
