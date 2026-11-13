"""Tests for the declared PK/PD layer and the equal-toxicity comparison.

The load-bearing claims are:

* the PK layer reproduces the label's own Cmax and the dose/clearance AUC
  identity, and its concentration is linear in dose;
* cumulative damage rises monotonically with dose, so a target can be matched
  by bisection without extrapolation;
* every declared schedule shape can be matched to the same target, and the
  match lands within tolerance;
* equal dose is NOT equal toxicity -- continuous daily dosing is more damaging
  than the standard calendar at the same fraction of full dose;
* the incumbent acute ANC screen is unchanged;
* the engine comparison is paired on the same seeds and uses the matched
  scales.

The test horizon is short (90-120 days) where the property does not depend on
the full year; the production run uses 365 days.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from danon.dosing import Schedule
from danon.evosteer import TumorEvolutionSimulator, make_gbm_phantom
from danon.pkpd import (
    DEFAULT_SHAPES,
    LABEL_CLEARANCE_L_H_M2,
    LABEL_CMAX_ORAL_MG_L,
    LABEL_HALF_LIFE_H,
    PDParameters,
    PKParameters,
    PKPDModel,
    REFERENCE_SHAPE_NAME,
    _separating_summary,
    choose_target,
    run_efficacy_stage,
    run_toxicity_stage,
)


DAYS = 120


@pytest.fixture(scope="module")
def model() -> PKPDModel:
    return PKPDModel()


# ---------------------------------------------------------------------------
# PK: transcribed label values, derived volume, linearity
# ---------------------------------------------------------------------------


class TestPK:
    def test_label_values_are_transcribed_not_invented(self):
        pk = PKParameters()
        assert pk.clearance_l_per_h_m2 == pytest.approx(LABEL_CLEARANCE_L_H_M2)
        assert pk.half_life_h == pytest.approx(LABEL_HALF_LIFE_H)
        assert pk.volume_l_per_m2 == pytest.approx(
            LABEL_CLEARANCE_L_H_M2 / (math.log(2.0) / LABEL_HALF_LIFE_H)
        )

    def test_the_model_reproduces_the_label_cmax_and_auc(self):
        checks = PKParameters().anchor_checks()
        assert checks["passed"] is True
        assert abs(checks["cmax_relative_residual"]) <= 0.05
        assert abs(checks["auc_relative_residual"]) <= 0.01
        # The absorption half-life was declared, not fitted, so this is a
        # check rather than a restatement of a calibration.
        assert checks["predicted_cmax_mg_l"] == pytest.approx(7.64, abs=0.05)

    def test_single_dose_auc_is_dose_over_clearance(self):
        prof = PKParameters().profile(
            Schedule.continuous("A", 150.0, 1), days=2, dt_h=0.05
        )
        assert prof.auc_total_mg_h_l == pytest.approx(
            150.0 / LABEL_CLEARANCE_L_H_M2, rel=0.005
        )

    def test_concentration_scales_linearly_with_dose(self):
        pk = PKParameters()
        full = pk.profile(
            Schedule.cyclic("A", 150.0, 5, 28, 60), days=60, dt_h=0.5
        )
        half = pk.profile(
            Schedule.cyclic(
                "A", 150.0, 5, 28, 60, dose_level=0.5
            ),
            days=60, dt_h=0.5,
        )
        assert np.allclose(
            half.concentration_mg_l, 0.5 * full.concentration_mg_l,
            rtol=0.0, atol=1e-12,
        )
        assert half.cmax_mg_l == pytest.approx(
            0.5 * full.cmax_mg_l, rel=1e-12
        )

    def test_invalid_pk_parameters_are_refused(self):
        with pytest.raises(ValueError):
            PKParameters(half_life_h=0.0)
        with pytest.raises(ValueError):
            PKParameters(bioavailability=1.5)
        with pytest.raises(ValueError):
            PKParameters(absorption_half_life_h=-1.0)

    def test_label_quotes_are_carried_in_the_artifact(self):
        quotes = PKParameters().to_dict()["label_quotes"]
        assert "7.5 mcg/mL" in quotes["oral_cmax"]["quote"]
        assert "5.5 L/hr" in quotes["clearance_half_life"]["quote"]
        assert "1.8 hours" in quotes["clearance_half_life"]["quote"]


# ---------------------------------------------------------------------------
# PD and matching
# ---------------------------------------------------------------------------


class TestDamageAndMatching:
    def test_damage_is_monotone_in_dose_for_every_shape(self, model):
        for shape in DEFAULT_SHAPES:
            d1 = model.damage_final(shape, 0.25, DAYS)
            d2 = model.damage_final(shape, 0.50, DAYS)
            d3 = model.damage_final(shape, 1.00, DAYS)
            assert d1 < d2 < d3, shape.name

    def test_the_effect_is_bounded_and_zero_without_drug(self):
        pd = PDParameters()
        assert pd.effect(0.0) == 0.0
        assert 0.0 < pd.effect(1.0) < 1.0
        assert pd.effect(1e9) <= 1.0

    def test_the_same_schedule_reproduces_its_damage(self, model):
        shape = DEFAULT_SHAPES[0]
        a = model.damage_final(shape, 0.7, DAYS)
        b = model.damage_final(shape, 0.7, DAYS)
        assert a == b

    def test_every_declared_shape_can_reach_the_target(self, model):
        target, full, _ = choose_target(model, DEFAULT_SHAPES, DAYS)
        assert target <= min(full.values()) + 1e-12
        for shape in DEFAULT_SHAPES:
            match = model.match(shape, target, DAYS, dt_h=0.5)
            assert match.matched is True, (shape.name, match.reason)
            assert match.scale is not None
            assert 0.0 < match.scale <= 1.0
            assert abs(match.damage - target) <= 1e-4

    def test_an_unreachable_target_is_refused_not_extrapolated(self, model):
        match = model.match(DEFAULT_SHAPES[0], 2.0, DAYS)
        assert match.matched is False
        assert match.scale is None
        assert "exceeds damage at full intensity" in match.reason

    def test_equal_dose_is_not_equal_toxicity(self, model):
        standard = model.profile(DEFAULT_SHAPES[0], 1.0, DAYS, dt_h=1.0)
        continuous = model.profile(DEFAULT_SHAPES[3], 1.0, DAYS, dt_h=1.0)
        assert continuous.damage_final > standard.damage_final
        assert continuous.pk["dose_days"] > standard.pk["dose_days"]

    def test_matched_profile_damage_equals_the_match_target(self, model):
        target, _, _ = choose_target(model, DEFAULT_SHAPES, DAYS)
        for shape in DEFAULT_SHAPES:
            match = model.match(shape, target, DAYS, dt_h=0.5)
            profile = model.profile(shape, match.scale, DAYS, dt_h=0.5)
            assert profile.damage_final == pytest.approx(target, abs=1e-4)

    def test_severity_buckets_partition_days_below_the_floor(self, model):
        profile = model.profile(DEFAULT_SHAPES[0], 1.0, DAYS, dt_h=1.0)
        assert profile.days_below_label_floor == (
            profile.days_mild
            + profile.days_moderate
            + profile.days_severe
        )

    def test_a_shape_scales_the_engine_dose_identity(self):
        shape = DEFAULT_SHAPES[0]
        sched = shape.schedule(0.4, 60)
        assert sched.dose_on(0) == (0.4, 0.0)
        assert sched.daily_mg_m2(0) == pytest.approx(60.0)
        assert sched.dose_on(5) == (0.0, 0.0)


# ---------------------------------------------------------------------------
# The incumbent acute screen is preserved
# ---------------------------------------------------------------------------


class TestIncumbentScreen:
    def test_the_label_anchored_screen_is_unchanged(self, model):
        d = model.acute.to_dict()
        assert d["status"] == "anchored_to_fda_label_with_declared_kernel_shape"
        assert d["is_clinical_decision_support"] is False
        assert d["measured_in_this_repository"] is False
        regimen = Schedule.cyclic("A", 150.0, 5, 28, 365)
        assert model.acute.nadir(regimen, 365) == pytest.approx(1.5, abs=1e-6)

    def test_the_new_layer_does_not_replace_the_acute_screen(self):
        d = PKPDModel().to_dict()
        assert d["acute_screen"]["anc_floor"] == 1.5
        assert d["pd"]["anchored_to_measurement"] is False
        assert d["pk"]["anchor_checks"]["passed"] is True


# ---------------------------------------------------------------------------
# Full toxicity stage and artifact
# ---------------------------------------------------------------------------


class TestToxicityStage:
    def test_controls_pass_and_all_shapes_are_matched(self, model):
        tox = run_toxicity_stage(
            model, days=DAYS, include_sensitivity=False
        )
        assert tox.controls["passed"] is True
        assert tox.controls["all_shapes_matched"] is True
        assert len(tox.profiles) == len(DEFAULT_SHAPES)
        assert len(tox.matches) == len(DEFAULT_SHAPES)
        assert all(m.matched for m in tox.matches)
        assert tox.to_dict()["target_is_clinical_threshold"] is False

    def test_the_artifact_is_json_serializable_and_not_clinical(self, model):
        tox = run_toxicity_stage(
            model, days=90, include_sensitivity=False
        )
        payload = {
            "status": "DECLARED_PKPD_TOXICITY_MODEL_NOT_MEASURED_BIOLOGY",
            "is_clinical_decision_support": False,
            "clinical_benefit": "UNKNOWN",
            "toxicity_comparison": tox.to_dict(),
        }
        text = json.dumps(payload)
        assert "DECLARED_PKPD" in text
        assert payload["is_clinical_decision_support"] is False
        assert payload["toxicity_comparison"]["target_is_clinical_threshold"] is False

    def test_sensitivity_sweep_is_reproducible_and_declared(self, model):
        tox = run_toxicity_stage(
            model, days=90, include_sensitivity=True
        )
        assert len(tox.sensitivity["variants"]) == 9
        assert tox.sensitivity["decision"] in {
            "MATCHED_DOSES_STABLE_ACROSS_DECLARED_PD_ASSUMPTIONS",
            "MATCHED_DOSES_SENSITIVE_TO_DECLARED_PD_ASSUMPTIONS",
            "SENSITIVITY_INCOMPLETE",
        }
        base = tox.sensitivity["variants"][0]
        assert base["variant"] == "base"
        assert base["all_matched"] is True


# ---------------------------------------------------------------------------
# Engine comparison
# ---------------------------------------------------------------------------


class TestDecisionAggregation:
    def test_an_arm_worse_than_the_reference_still_separates(self):
        paired = {
            "worse": {
                "aubc": {"verdict": "HIGHER_THAN_REFERENCE"},
                "pfs_days": {"verdict": "LOWER_THAN_REFERENCE"},
                "dominance_day": {"verdict": "LOWER_THAN_REFERENCE"},
            }
        }
        summary = _separating_summary(paired)
        assert summary["any"] is True
        assert summary["worse"] == ["worse"]
        assert summary["better"] == []

    def test_mixed_evidence_is_reported_as_both(self):
        paired = {
            "mixed": {
                "aubc": {"verdict": "LOWER_THAN_REFERENCE"},
                "pfs_days": {"verdict": "LOWER_THAN_REFERENCE"},
                "dominance_day": {"verdict": "INDISTINGUISHABLE"},
            }
        }
        summary = _separating_summary(paired)
        assert summary["better"] == ["mixed"]
        assert summary["worse"] == ["mixed"]
        assert summary["mixed"] == ["mixed"]

    def test_all_indistinguishable_does_not_separate(self):
        paired = {
            "same": {
                "aubc": {"verdict": "INDISTINGUISHABLE"},
                "pfs_days": {"verdict": "INDISTINGUISHABLE"},
                "dominance_day": {"verdict": "INDISTINGUISHABLE"},
            }
        }
        summary = _separating_summary(paired)
        assert summary["any"] is False


class TestEfficacyStage:
    def test_the_engine_arms_use_the_matched_scales_and_same_seeds(self):
        tox = run_toxicity_stage(
            PKPDModel(), days=90, include_sensitivity=False
        )
        sim = TumorEvolutionSimulator(make_gbm_phantom(size=12, seed=12345))
        eff = run_efficacy_stage(
            tox, sim=sim, seeds=(0, 1), days=90,
        )
        assert eff.reference == REFERENCE_SHAPE_NAME
        assert eff.engine_runs == len(DEFAULT_SHAPES) * 2
        assert set(eff.arms) == {s.name for s in DEFAULT_SHAPES}
        for name, arm in eff.arms.items():
            match = next(m for m in tox.matches if m.shape == name)
            assert arm["matched_scale"] == pytest.approx(match.scale)
            assert math.isfinite(arm["median_aubc"])
            assert arm["score"]["per_seed"]["seed"] == [0, 1]
        assert set(eff.paired) == {
            s.name for s in DEFAULT_SHAPES if s.name != REFERENCE_SHAPE_NAME
        }
        assert eff.decision in {
            "AT_LEAST_ONE_ARM_SEPARATES_FROM_MATCHED_REFERENCE",
            "NO_ARM_SEPARATES_FROM_MATCHED_REFERENCE",
        }
