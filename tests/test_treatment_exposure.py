"""
Treatment exposure: what the release publishes, and what may be done with it.

Three properties are pinned here, and the first is the one that matters most:

1. **Missing is not a control.** A patient whose treatment the study did not
   publish is ``None``, never ``False``. Collapsing them would put an untreated
   arm into the data by accident and every exposure comparison would be against
   a mixture of untreated and unpublished.
2. **The interval is absent by measurement, not by omission.** The census
   reports the study's own attribute list and says there is no date/day column,
   so "we cannot condition on time" is a recorded fact.
3. **The comparison cannot flatter exposure.** It is paired on the same folds,
   the null shuffles exposure between patients (not between variants of one
   patient), and the resolvability flag follows the interval.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from danon.evolution_forecast import (
    ChangeExample,
    DetectionExample,
    ForecastError,
    exposure_comparison,
)
from danon.treatment_exposure import (
    attach_exposure,
    exposure_census,
    patient_exposure,
    what_exposure_cannot_show,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = os.path.join(ROOT, "outputs_real", "glass_clinical_probe.json")

pytestmark = pytest.mark.skipif(
    not os.path.exists(RECORD), reason="clinical probe record absent"
)


# --------------------------------------------------------------- the reading --


def test_idh_is_read_from_its_own_vocabulary_not_the_yes_no_parser():
    """'IDHmut' passed through a yes/no parser would read as False."""
    flags = patient_exposure()
    values = [b["idh_mutant"] for b in flags.values() if b["idh_mutant"] is not None]
    assert values, "no IDH value was parsed from the recorded clinical data"
    assert all(isinstance(v, bool) for v in values)
    assert any(v is True for v in values), "no IDH-mutant patient survived parsing"


def test_missing_treatment_is_missing_not_unexposed():
    flags = patient_exposure()
    missing = [b for b in flags.values() if b["tmz_exposed"] is None]
    assert missing, "the fixture has no unpublished patient, so the test proves nothing"
    # The distinction that matters: None must never be counted as False.
    assert any(b["tmz_exposed"] is False for b in flags.values())


def test_the_census_records_that_the_interval_is_not_published():
    census = exposure_census()
    assert census["interval_is_published"] is False
    assert census["date_like_attributes"] == []
    assert "date" in census["interval_note"].lower() or "interval" in census["interval_note"].lower()
    # The treatment column exists and is populated, so its absence is not the
    # reason the interval is missing.
    tmz = census["attribute_coverage"]["TREATMENT_TMZ"]
    assert tmz["n_with_a_value"] and tmz["share_of_cohort"] > 0.5


def test_the_limits_are_returned_with_the_data():
    limits = what_exposure_cannot_show()
    text = " ".join(limits).lower()
    assert "interval" in text
    assert "randomis" in text or "randomiz" in text
    assert "between the two specimens" in text or "between the draws" in text


# ------------------------------------------------------------- the attachment --


def test_attach_preserves_every_measured_field():
    rows = [
        DetectionExample(
            "GLSS-19-0266",
            "G:1:2:A>T",
            0.31,
            640,
            True,
            0,
            gene="G",
            relative_af=1.0,
            n_in_specimen=7,
        )
    ]
    attached = attach_exposure(rows)[0]
    assert attached.primary_af == 0.31
    assert attached.primary_depth == 640
    assert attached.relative_af == 1.0
    assert attached.n_in_specimen == 7
    # A patient in the cohort but not in the clinical record stays missing.
    assert attached.tmz_exposed is None or isinstance(attached.tmz_exposed, bool)


def test_an_unknown_patient_is_not_given_a_default_exposure():
    row = DetectionExample("NOT-A-PATIENT", "G:1:2:A>T", 0.2, 500, True, 0)
    attached = attach_exposure([row])[0]
    assert attached.tmz_exposed is None
    assert attached.idh_mutant is None


# ------------------------------------------------------------- the comparison --


def _rows_with_exposure(n_patients: int = 36, per_patient: int = 3) -> list:
    """Exposure is made predictive on purpose: exposed tumours are re-detected."""
    rng = np.random.default_rng(77)
    rows = []
    for p in range(n_patients):
        exposed = p % 2 == 0
        for j in range(per_patient):
            # Gene is drawn at random rather than from the patient index: tying
            # it to the exposure pattern would let the CONTEXT model read the
            # label out of the gene prior, and the test would then be measuring
            # gene identity while claiming to measure exposure.
            gene = f"G{int(rng.integers(0, 4))}"
            rows.append(
                DetectionExample(
                    patient_id=f"P{p:03d}",
                    variant=f"{gene}:{j}",
                    primary_af=float(rng.uniform(0.05, 0.45)),
                    primary_depth=800,
                    detected_at_recurrence=bool(exposed),
                    recurrence_depth=0,
                    gene=gene,
                    relative_af=float(rng.uniform(0.0, 1.0)),
                    n_in_specimen=per_patient,
                    tmz_exposed=exposed,
                    idh_mutant=False,
                )
            )
    return rows


def test_exposure_that_carries_the_label_is_detected():
    result = exposure_comparison(
        _rows_with_exposure(), "detection", n_folds=3, n_repeats=2, n_permutations=5, seed=3
    )
    m = result["metrics"]
    assert m["oof_auc_extended"] > m["oof_auc_baseline"]
    assert m["delta_auc"] > 0.0
    assert m["delta_auc_ci_low"] <= m["delta_auc"] <= m["delta_auc_ci_high"]


def test_the_exposure_null_is_permuted_between_patients():
    result = exposure_comparison(
        _rows_with_exposure(), "detection", n_folds=3, n_repeats=1, n_permutations=5, seed=4
    )
    assert result["permutation_unit"] == "patient"
    assert result["added_features"] == ["tmz_exposed", "idh_mutant"]
    assert result["metrics"]["null_n"] == 5


def test_missing_exposure_is_imputed_from_the_training_fold_not_zeroed():
    """The design matrix must carry NaN for a missing flag, not 0.0."""
    from danon.evolution_forecast import _design_matrix

    rows = [
        DetectionExample("P1", "G:1", 0.2, 500, True, 0, tmz_exposed=True),
        DetectionExample("P2", "G:1", 0.2, 500, False, 0, tmz_exposed=None),
    ]
    matrix = _design_matrix(rows, ("tmz_exposed",), {}, 0.0)
    assert matrix[0, 0] == 1.0
    assert np.isnan(matrix[1, 0]), "a missing exposure was encoded as unexposed"


def test_an_unknown_task_is_refused():
    with pytest.raises(ForecastError):
        exposure_comparison(_rows_with_exposure(), "response")


def test_the_change_task_uses_the_mae_direction():
    rows = [
        ChangeExample(
            f"P{i % 18}", f"G{i%3}:{i}", 0.2, 600, -0.05 * (i % 4 - 1),
            gene=f"G{i%3}", relative_af=0.5, n_in_specimen=4,
            tmz_exposed=(i % 2 == 0), idh_mutant=False,
        )
        for i in range(72)
    ]
    result = exposure_comparison(
        rows, "change", n_folds=3, n_repeats=1, n_permutations=4, seed=5
    )
    m = result["metrics"]
    assert m["delta_mae"] == pytest.approx(m["mae_baseline"] - m["mae_extended"])
    assert m["delta_mae_ci_low"] <= m["delta_mae"] <= m["delta_mae_ci_high"]


# --------------------------------------------------------------- the record --


def test_the_record_reports_exposure_with_its_own_arithmetic():
    """The published block must agree with itself, including a negative result."""
    import json

    record_path = os.path.join(ROOT, "outputs_real", "glass_evolution_forecast.json")
    if not os.path.exists(record_path):
        pytest.skip("forecast record absent")
    record = json.load(open(record_path, encoding="utf-8"))

    assert record["exposure_census"]["interval_is_published"] is False
    for key in ("task_a_exposure_skill", "task_b_exposure_skill"):
        block = record[key]
        m = block["metrics"]
        assert block["permutation_unit"] == "patient"
        assert block["added_features"] == ["tmz_exposed", "idh_mutant"]
        if "delta_auc" in m:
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
        # A resolvable LOSS must be reported as a loss, not folded into the
        # "not resolvable" sentence -- the two are different findings.
        if m.get("delta_auc_resolvable") and m["delta_auc"] < 0:
            assert "AGAINST" in block["reading"]


# ---------------------------------------------------------------- purity --


def test_purity_is_parsed_per_specimen_and_left_missing_when_absent():
    from danon.treatment_exposure import sample_purity

    purity = sample_purity()
    values = [v for v in purity.values() if v is not None]
    assert values, "no purity value parsed from the recorded clinical data"
    assert all(0.0 < v <= 1.0 for v in values), "a purity outside (0, 1] is not a purity"
    assert any(v is None for v in purity.values()), "the fixture has no missing purity"


def test_purity_is_attached_to_both_specimens_but_only_one_is_a_feature():
    from danon.evolution_forecast import PURITY_FEATURES
    from danon.treatment_exposure import attach_purity

    assert PURITY_FEATURES == ("primary_purity",)
    # The recurrence value is attached for reporting, and must never be a
    # feature: it is not known when the forecast is made.
    assert "recurrence_purity" not in PURITY_FEATURES

    row = DetectionExample(
        "GLSS-19-0266", "G:1:2:A>T", 0.31, 640, True, 0,
        primary_sample_id="GLSS-19-0266-TP",
        recurrence_sample_id="GLSS-19-0266-R1",
    )
    attached = attach_purity([row])[0]
    assert attached.primary_af == 0.31
    assert attached.primary_purity is None or 0.0 < attached.primary_purity <= 1.0


def test_purity_comparison_is_permuted_between_specimens():
    from danon.evolution_forecast import purity_comparison

    rows = [
        ChangeExample(
            f"P{i % 24}", f"G{i%3}:{i}", 0.2, 600, -0.05 * (i % 4 - 1),
            gene=f"G{i%3}", relative_af=0.5, n_in_specimen=4,
            primary_sample_id=f"S{i % 24}", primary_purity=(0.3 if i % 4 == 0 else 0.8),
        )
        for i in range(96)
    ]
    result = purity_comparison(rows, "change", n_folds=3, n_repeats=1, n_permutations=4, seed=6)
    assert result["permutation_unit"] == "specimen"
    assert result["added_features"] == ["primary_purity"]
    m = result["metrics"]
    assert m["delta_mae_ci_low"] <= m["delta_mae"] <= m["delta_mae_ci_high"]


def test_the_record_reports_purity_with_its_coverage():
    import json

    record_path = os.path.join(ROOT, "outputs_real", "glass_evolution_forecast.json")
    if not os.path.exists(record_path):
        pytest.skip("forecast record absent")
    record = json.load(open(record_path, encoding="utf-8"))
    coverage = record["purity_coverage"]
    assert coverage["n_rows_with_primary_purity"] <= coverage["n_rows"]
    assert coverage["share"] == pytest.approx(
        coverage["n_rows_with_primary_purity"] / coverage["n_rows"], abs=1e-9
    )
    for key in ("task_a_purity_skill", "task_b_purity_skill"):
        block = record[key]
        assert block["permutation_unit"] == "specimen"
        assert block["added_features"] == ["primary_purity"]
        m = block["metrics"]
        if "delta_auc" in m:
            assert m["delta_auc_ci_low"] <= m["delta_auc"] <= m["delta_auc_ci_high"]
            assert m["delta_auc_resolvable"] == (
                m["delta_auc_ci_low"] > 0.0 or m["delta_auc_ci_high"] < 0.0
            )
        else:
            assert m["delta_mae_ci_low"] <= m["delta_mae"] <= m["delta_mae_ci_high"]
            assert m["delta_mae_resolvable"] == (
                m["delta_mae_ci_low"] > 0.0 or m["delta_mae_ci_high"] < 0.0
            )
