"""Contracts for the pharmacology parameter registry.

The tests pin the distinctions that keep a label citation from becoming a
clinical claim: tiers are explicit, transcribed parameters need a source, the
engine's undeclared concentration unit is a blocker, and cell-line potency is
not in-vivo PD.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from danon.pharmacology_registry import (
    ParameterRecord,
    ParameterTier,
    build_registry,
    summarize,
)


@pytest.fixture(scope="module")
def registry():
    return build_registry()


def _by_key(registry):
    return {p.key: p for p in registry.parameters}


class TestSchema:
    def test_registry_is_well_formed_and_serializable(self, registry):
        assert registry.validation()["passed"] is True
        assert registry.schema_valid is True
        assert len(registry.parameters) >= 25
        assert json.dumps(registry.to_dict())
        assert "parameters:" in summarize(registry)

    def test_every_parameter_has_a_tier_unit_and_source(self, registry):
        for p in registry.parameters:
            assert isinstance(p.tier, ParameterTier)
            assert p.unit.strip()
            assert p.source.strip()

    def test_transcribed_pk_values_are_the_label_values(self, registry):
        by = _by_key(registry)
        assert by["pk.clearance_l_per_h_m2"].tier is ParameterTier.TRANSCRIBED
        assert by["pk.clearance_l_per_h_m2"].value == pytest.approx(5.5)
        assert by["pk.half_life_h"].tier is ParameterTier.TRANSCRIBED
        assert by["pk.half_life_h"].value == pytest.approx(1.8)
        assert "FDA" in by["pk.clearance_l_per_h_m2"].source
        assert by["pk.volume_l_per_m2"].tier is ParameterTier.ESTIMATED

    def test_pd_values_are_assumed_not_transcribed(self, registry):
        by = _by_key(registry)
        for key in (
            "pd.effect_half_life_days",
            "pd.ec50_mg_l",
            "pd.hill",
            "pd.damage_formation_per_day",
        ):
            assert by[key].tier is ParameterTier.ASSUMED
        assert "no measured" in by["pd.ec50_mg_l"].note

    def test_acute_floor_is_transcribed_and_kernel_is_assumed(self, registry):
        by = _by_key(registry)
        assert by["acute.anc_floor"].tier is ParameterTier.TRANSCRIBED
        assert by["acute.anc_floor"].value == pytest.approx(1.5)
        assert by["acute.kernel_log_mu"].tier is ParameterTier.ASSUMED
        assert by["acute.drug_weight.B"].tier is ParameterTier.ASSUMED


class TestBlockers:
    def test_the_engine_ec50_unit_is_a_blocker_not_a_number(self, registry):
        by = _by_key(registry)
        assert by["engine.ec50"].unit == "UNDECLARED"
        blockers = registry.validation()["blockers"]
        assert any("engine.ec50" in b for b in blockers)
        assert any("OBSERVED in-vivo PD" in b for b in blockers)
        assert registry.clinical_pharmacology_ready is False
        assert "engine.ec50" in summarize(registry)

    def test_a_duplicate_key_is_a_schema_error(self, registry):
        bad = replace(
            registry,
            parameters=registry.parameters + (registry.parameters[0],),
        )
        assert bad.validation()["passed"] is False
        assert any("duplicate" in e.lower() for e in bad.validation()["errors"])

    def test_a_missing_source_is_a_schema_error(self, registry):
        first = registry.parameters[0]
        bad = replace(
            registry,
            parameters=(replace(first, source=""),),
        )
        assert bad.validation()["passed"] is False
        assert any("source" in e.lower() for e in bad.validation()["errors"])

    def test_an_invalid_tier_is_refused(self):
        with pytest.raises(ValueError):
            ParameterRecord(
                "bad", 1.0, "-", "ASSUMED", "somewhere", "test"
            )

    def test_a_unitless_parameter_is_refused(self):
        with pytest.raises(ValueError):
            ParameterRecord(
                "bad", 1.0, "", ParameterTier.ASSUMED, "somewhere", "test"
            )


class TestAssets:
    def test_cell_line_potency_is_not_in_vivo_pd(self, registry):
        asset = registry.assets["cell_line_potency"]
        assert asset["is_in_vivo_pd"] is False
        assert asset["is_patient_pd"] is False
        assert asset["tier"] == ParameterTier.OBSERVED.value
        assert asset["status"] in {"AVAILABLE_FROM_CACHE", "UNAVAILABLE"}

    def test_the_molar_comparison_is_a_scale_check_not_calibration(self, registry):
        asset = registry.assets["cell_line_potency"]
        if asset["status"] != "AVAILABLE_FROM_CACHE":
            pytest.skip("ChEMBL potency cache is unavailable in this environment")
        comparison = asset["comparison"]
        assert comparison["available"] is True
        assert comparison["scale_check_only"] is True
        assert comparison["median_ic50_over_pd_ec50"] > 1
        assert "not calibration" in comparison["warning"]
        assert comparison["label_cmax_uM"] > comparison["pd_ec50_uM"]

    def test_the_artifact_is_not_clinical_decision_support(self, registry):
        payload = registry.to_dict()
        assert payload["is_clinical_decision_support"] is False
        assert payload["clinical_benefit"] == "UNKNOWN"
        assert payload["status"] == "PHARMACOLOGY_PARAMETER_REGISTRY_NOT_VALIDATED"
        assert payload["schema_valid"] is True
        assert payload["clinical_pharmacology_ready"] is False
