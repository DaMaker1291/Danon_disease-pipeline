"""The V&V 40 ledger must stay measured: every status traces to a number.

Each test pins a measured quantity or a refusal, so the ledger cannot drift
back into a prose status list: a gate without a number, a status typed instead
of derived, a stale recorded artifact, or an exported regimen fails here.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from danon.eradication_benchmark import DETECTION_FLOOR_CELLS
from danon.provenance import EvidenceStatus
from danon.vv40 import (
    BENCHMARK_DURABLE_DAYS,
    BENCHMARK_ELIMINATION_RATE,
    ENGINE_FLOOR_CELLS,
    PROVENANCE,
    Vv40EvidenceError,
    GateStatus,
    evaluate_vv40_gates,
    measure_vv40_evidence,
    render_vv40_ledger,
)

GATE_IDS = (
    "claim_soc_failure_reproduced",
    "claim_stochastic_zero_extinction",
    "claim_off_drug_durability",
    "claim_host_toxicity_bound",
    "claim_parameter_robustness",
    "claim_adversarial_resilience",
    "vv40.deliverable_export",
)

ROOT = Path(__file__).resolve().parents[1]
RECORDED = ROOT / "outputs_real" / "eradication_benchmark.json"


@pytest.fixture(scope="module")
def ledger():
    return evaluate_vv40_gates()


@pytest.fixture(scope="module")
def evidence():
    return measure_vv40_evidence()


def test_every_declared_gate_is_evaluated_exactly_once(ledger):
    ids = [gate.id for gate in ledger.gates]
    assert ids == list(GATE_IDS)


def test_no_gate_passes_on_simulation_alone(ledger):
    assert all(gate.status is not GateStatus.PASS for gate in ledger.gates)
    assert "No gate reaches PASS" in ledger.verdict


def test_every_gate_is_backed_by_a_measured_number(ledger):
    for gate in ledger.gates:
        assert gate.checks, f"{gate.id} has no checks"
        assert gate.measurement, f"{gate.id} has no numeric measurement"
        for value in gate.measurement.values():
            assert value is not None
        numeric = [c for c in gate.checks if c.value is not None]
        assert numeric, f"{gate.id} has no numeric check"
        for check in gate.checks:
            if check.value is not None:
                assert check.value == check.value  # not NaN
        assert gate.measured, gate.id


def test_the_toxicity_status_follows_the_measured_breach(evidence):
    gate = next(
        g
        for g in evaluate_vv40_gates(
            replace(evidence, full_dose_days_below_label_floor=0.0)
        ).gates
        if g.id == "claim_host_toxicity_bound"
    )
    assert gate.status is not GateStatus.REFUSED


def test_the_extinction_status_follows_the_measured_floor_artifact(evidence):
    no_artifact = replace(
        evidence,
        subfloor_final_burden=1.0,
        subfloor_outcome_class="PROGRESSION_WITHOUT_UNDETECTABLE",
    )
    gate = next(
        g
        for g in evaluate_vv40_gates(no_artifact).gates
        if g.id == "claim_stochastic_zero_extinction"
    )
    assert gate.status is not GateStatus.REFUSED
    check = next(c for c in gate.checks if c.id == "floor_artifact_absent")
    assert check.value == 1.0 and check.passed is True


def test_the_recorded_numbers_are_reread_not_cached(tmp_path, evidence):
    recorded = json.loads(RECORDED.read_text(encoding="utf-8"))
    for row in recorded["summaries"]:
        if (
            row["strategy"] == "standard 5/28 @ equal toxicity"
            and row["scenario"] != "no_resistance_control"
        ):
            row["rates"]["eradication"] = 1.0
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(recorded), encoding="utf-8")
    fresh = measure_vv40_evidence(recorded_path=str(changed))
    assert fresh.soc_eradication_rate == pytest.approx(1.0)
    assert evidence.soc_eradication_rate == pytest.approx(0.0)
    gate = next(
        g
        for g in evaluate_vv40_gates(fresh).gates
        if g.id == "claim_soc_failure_reproduced"
    )
    assert gate.status is GateStatus.REFUSED


def test_the_live_negative_control_eradicates_and_resistance_does_not(ledger, evidence):
    assert evidence.live_control_runs >= 1
    assert evidence.live_control_eradicated == evidence.live_control_runs
    assert evidence.live_resistance_eradicated == 0
    assert evidence.live_resistance_final_resistant_min > 0.0
    gate = next(g for g in ledger.gates if g.id == "claim_soc_failure_reproduced")
    assert gate.status is GateStatus.PARTIAL
    assert f"{evidence.live_control_eradicated}/{evidence.live_control_runs}" in gate.measured
    assert f"{evidence.live_resistance_eradicated}/{evidence.live_resistance_runs}" in gate.measured


def test_the_recorded_grid_is_read_and_matches_the_engine(evidence):
    assert evidence.soc_runs == 4 * evidence.recorded_seeds
    assert evidence.mtd_control_runs == evidence.recorded_seeds
    # The recorded negative control clears and the SoC-like arm does not.
    assert evidence.mtd_control_eradication_rate == pytest.approx(1.0)
    assert evidence.soc_eradication_rate == pytest.approx(0.0)
    assert evidence.mtd_resistant_eradication_rate == pytest.approx(0.0)
    assert evidence.mutation_only_eradication_rate == pytest.approx(1.0)
    assert evidence.recorded_wall_seconds > 0.0
    assert evidence.recorded_days == 365
    assert evidence.recorded_size == 16
    assert DETECTION_FLOOR_CELLS == pytest.approx(1e8)
    assert BENCHMARK_DURABLE_DAYS == 90


def test_the_floor_artifact_is_measured_with_no_drug(ledger, evidence):
    assert evidence.subfloor_seed_cells > 0.0
    assert evidence.subfloor_final_burden == 0.0
    assert evidence.subfloor_outcome_class == "ERADICATED"
    assert ENGINE_FLOOR_CELLS > 0.0
    gate = next(g for g in ledger.gates if g.id == "claim_stochastic_zero_extinction")
    assert gate.status is GateStatus.REFUSED
    assert gate.measurement["floor_cells"] == pytest.approx(ENGINE_FLOOR_CELLS)
    assert "no drug was given" in gate.measured
    assert "birth-death" in gate.required


def test_durability_is_unverifiable_because_no_run_reached_zero(ledger, evidence):
    assert evidence.off_drug_runs >= 1
    assert evidence.off_drug_zero_before_stop == 0
    assert evidence.off_drug_relapse_after_stop == evidence.off_drug_runs
    assert evidence.drug_free_days == evidence.live_days - evidence.stop_day
    assert evidence.off_drug_at_stop_burden > 0.0
    gate = next(g for g in ledger.gates if g.id == "claim_off_drug_durability")
    assert gate.status is GateStatus.UNVERIFIABLE
    assert f"{evidence.drug_free_days} d" in gate.measured


def test_toxicity_is_the_measured_label_breach_of_the_eradicating_arm(ledger, evidence):
    assert evidence.full_dose_days_below_label_floor > 0.0
    assert evidence.full_dose_days_below_label_floor <= evidence.recorded_days
    assert evidence.equal_toxicity_days_below_label_floor == 0.0
    assert evidence.equal_toxicity_min_anc_nadir > 0.0
    gate = next(g for g in ledger.gates if g.id == "claim_host_toxicity_bound")
    assert gate.status is GateStatus.REFUSED
    assert (
        f"{evidence.full_dose_days_below_label_floor:g}"
        in gate.measured
    )


def test_robustness_and_adversarial_quote_the_provenance_and_the_census(
    ledger, evidence
):
    assert PROVENANCE["parameters_are_measured"] is EvidenceStatus.PROVEN_FAILED
    robustness = next(
        g for g in ledger.gates if g.id == "claim_parameter_robustness"
    )
    assert robustness.status is GateStatus.UNVERIFIABLE
    assert robustness.measurement["measured_parameter_posteriors"] == 0.0
    assert robustness.measurement["sobol_indices"] == 0.0

    adversarial = next(
        g for g in ledger.gates if g.id == "claim_adversarial_resilience"
    )
    assert adversarial.status is GateStatus.UNVERIFIABLE
    assert evidence.licensed_real_slices == 0
    assert evidence.manifest_pairs_without_images > 0
    assert str(evidence.manifest_pairs_without_images) in adversarial.measured
    assert str(evidence.automated_mask_patients) in adversarial.measured


def test_the_ledger_exports_no_regimen_and_renders_the_boundary(ledger):
    export = next(g for g in ledger.gates if g.id == "vv40.deliverable_export")
    assert export.status is GateStatus.REFUSED
    assert export.measurement["regimens_exported"] == 0.0
    text = render_vv40_ledger(ledger)
    assert "V&V 40 gate ledger" in text
    assert "does not establish efficacy" in text
    assert "does not search a schedule" in text
    assert "vv40.deliverable_export" in text
    assert "licensed real slice" in text
    assert BENCHMARK_ELIMINATION_RATE == pytest.approx(0.5)


def test_a_stale_recorded_artifact_is_refused(tmp_path):
    recorded = json.loads(RECORDED.read_text(encoding="utf-8"))
    recorded["days"] = 1
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps(recorded), encoding="utf-8")
    with pytest.raises(Vv40EvidenceError, match="days"):
        evaluate_vv40_gates(recorded_path=str(stale))


def test_a_missing_recorded_artifact_is_refused(tmp_path):
    with pytest.raises(Vv40EvidenceError, match="missing"):
        evaluate_vv40_gates(recorded_path=str(tmp_path / "absent.json"))


def test_the_robustness_status_follows_the_measured_inputs(evidence):
    faked = replace(
        evidence, measured_parameter_posteriors=1.0, sobol_indices=5.0
    )
    gate = next(
        g
        for g in evaluate_vv40_gates(faked).gates
        if g.id == "claim_parameter_robustness"
    )
    assert gate.status is not GateStatus.UNVERIFIABLE
    assert all(check.passed for check in gate.checks)


def test_the_adversarial_status_follows_the_census(evidence):
    faked = replace(
        evidence, licensed_real_slices=1000, dosing_jitter_models=5.0
    )
    gate = next(
        g
        for g in evaluate_vv40_gates(faked).gates
        if g.id == "claim_adversarial_resilience"
    )
    assert gate.status is not GateStatus.UNVERIFIABLE


def test_the_durability_checks_follow_the_measured_drug_stop(evidence):
    faked = replace(
        evidence, off_drug_zero_before_stop=5, off_drug_relapse_after_stop=0
    )
    gate = next(
        g
        for g in evaluate_vv40_gates(faked).gates
        if g.id == "claim_off_drug_durability"
    )
    by_id = {check.id: check for check in gate.checks}
    assert by_id["zero_before_the_drug_stop"].passed is True
    assert by_id["zero_then_relapse_measured"].passed is True
    # The engine still has no quiescence, so the gate stays unevaluable.
    assert gate.status is GateStatus.UNVERIFIABLE


def test_the_mutation_only_rate_is_quoted_in_the_soc_gate(ledger, evidence):
    gate = next(g for g in ledger.gates if g.id == "claim_soc_failure_reproduced")
    assert f"{evidence.mutation_only_eradication_rate:.2%}" in gate.measured
