"""Prediction locks and measured results must never become a clinical claim."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from danon.gbm.discovery import Decision, load_target_registry
from danon.gbm.experiment import (
    COMPARTMENT_ASSAY_RULES,
    CONTRAST_MEASUREMENTS,
    DEFAULT_LOCK_DIR,
    TISSUE_COMPARTMENTS,
    DEFAULT_RESULTS_PATH,
    MEASUREMENT_ASSAY_RULES,
    PACKAGE_REQUIREMENTS,
    EvidenceLevel,
    ExperimentError,
    ExperimentalResults,
    MeasurementClass,
    PromotionStatus,
    AssaySystem,
    ExposureCompartment,
    MEASURED_ORIGIN,
    clinically_evaluated_is_reachable_from_lab_results,
    create_lock,
    load_experimental_results,
    load_experimental_results_schema,
    load_lock,
    promote_candidate,
    promotion_summary,
    write_lock,
)
from danon.gbm.gliotrace import (
    GLIOTRACE_STATES,
    GliotraceError,
    donor_contrasts,
    summarize_track_table,
    to_result_records,
)

LOCK_PATH = DEFAULT_LOCK_DIR / "cdk4_6_dependency_exp1.json"
LOCK = load_lock(LOCK_PATH)
LOCK_HASH = LOCK.content_sha256
LOCKS = {LOCK_HASH: LOCK}
CANDIDATE = "cdk4_6_cdkna2_loss"


def valid_payload(**overrides) -> dict:
    payload = {
        "lock_version": 1,
        "candidate_id": CANDIDATE,
        "experiment_id": "exp1_dependency",
        "hypothesis": "A specific and falsifiable biological hypothesis about the target.",
        "predicted_response": "A pre-specified direction and size of response in the assay.",
        "predicted_resistant_behaviour": "A pre-specified surviving population and its behaviour.",
        "uncertainty": "moderate",
        "prediction_basis": "mechanistic_reasoning",
        "prediction_source": "A named mechanism, not an in-tree measurement.",
        "required_controls": ["Non-targeting control", "Vehicle control"],
        "failure_criterion": "A pre-specified result that would falsify the hypothesis.",
        "validation_plan": "A second site repeats the experiment with new donors and fixed analysis.",
    }
    payload.update(overrides)
    return payload


def make_record(result_id: str = "r_survival_d001", **overrides) -> dict:
    record = {
        "result_id": result_id,
        "candidate_id": CANDIDATE,
        "experiment_id": "exp1_dependency",
        "donor_id": "D001",
        "assay_system": "patient_derived_neurosphere",
        "measurement": "tumour_cell_survival",
        "value": 0.4,
        "unit": "fraction_viable_vs_vehicle",
        "control_value": 1.0,
        "replicate_count": 3,
        "batch_id": "BATCH_1",
        "measured_at": "2026-12-11T00:00:00Z",
        "origin": "measured_experiment",
        "blinded_analysis": True,
        "independent_site": False,
        "prediction_lock_sha256": LOCK_HASH,
        "compartment": None,
        "notes": "Measured result for a test.",
        "not_a_clinical_result": True,
    }
    record.update(overrides)
    return record


def write_results(tmp_path: Path, records: list[dict], status: str | None = None) -> Path:
    data = {
        "schema_version": "1.0.0",
        "indication": "adult-type glioblastoma, IDH-wildtype",
        "status": status
        or ("RESULTS_RECORDED" if records else "NO_EXPERIMENTAL_RESULTS"),
        "generated": "2026-12-11",
        "results": records,
    }
    path = tmp_path / "results.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def load_records(tmp_path: Path, records: list[dict]):
    return load_experimental_results(write_results(tmp_path, records), locks=LOCKS)


def complete_package() -> list[dict]:
    records: list[dict] = []

    def add(result_id: str, measurement: str, donor: str, **overrides) -> None:
        records.append(
            make_record(result_id=result_id, measurement=measurement, donor_id=donor, **overrides)
        )

    add("r_survival_d001", "tumour_cell_survival", "D001")
    add("r_survival_d002", "tumour_cell_survival", "D002", independent_site=True)
    add(
        "r_coverage_d001",
        "clonal_coverage",
        "D001",
        assay_system="single_cell_profiling",
        unit="fraction_of_malignant_cells",
    )
    add(
        "r_coverage_d002",
        "clonal_coverage",
        "D002",
        assay_system="single_cell_profiling",
        unit="fraction_of_malignant_cells",
    )
    add("r_engagement_d001", "target_engagement", "D001")
    add(
        "r_exposure_d001",
        "tissue_exposure",
        "D001",
        assay_system="pdx_in_vivo",
        control_value=None,
        compartment="pdx_brain_tissue",
        unit="micromolar",
    )
    add("r_persist_d001", "resistant_persistence", "D001")
    add("r_persist_d002", "resistant_persistence", "D002")
    add("r_regrow_d001", "regrowth_after_withdrawal", "D001")
    add("r_regrow_d002", "regrowth_after_withdrawal", "D002")
    add(
        "r_normal_d001",
        "normal_cell_effect",
        "D001",
        assay_system="normal_neural_coculture",
    )
    add(
        "r_normal_d002",
        "normal_cell_effect",
        "D002",
        assay_system="normal_neural_coculture",
    )
    return records


def test_default_results_file_is_empty_and_honest():
    results = load_experimental_results()
    assert results.status == "NO_EXPERIMENTAL_RESULTS"
    assert results.results == ()
    assert results.summary()["clinical_use_authorised"] == 0
    assert DEFAULT_RESULTS_PATH.is_file()


def test_the_first_prediction_lock_verifies():
    lock = load_lock(LOCK_PATH)
    assert lock.candidate_id == CANDIDATE
    assert lock.experiment_id == "exp1_dependency"
    assert len(lock.content_sha256) == 64
    assert len(lock.required_controls) >= 2
    assert lock.uncertainty.value == "moderate"


def test_a_lock_round_trips_and_covers_the_timestamp(tmp_path):
    lock = create_lock(valid_payload(), "2026-12-11T00:00:00Z")
    path = write_lock(tmp_path / "lock.json", lock)
    loaded = load_lock(path)
    assert loaded.content_sha256 == lock.content_sha256
    assert loaded.locked_at == "2026-12-11T00:00:00Z"


def test_a_tampered_prediction_is_refused(tmp_path):
    lock = create_lock(valid_payload(), "2026-12-11T00:00:00Z")
    path = write_lock(tmp_path / "lock.json", lock)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["predicted_response"] = "A different prediction written after the experiment."
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ExperimentError, match="content hash mismatch"):
        load_lock(path)


def test_a_changed_timestamp_is_refused(tmp_path):
    lock = create_lock(valid_payload(), "2026-12-11T00:00:00Z")
    path = write_lock(tmp_path / "lock.json", lock)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["locked_at"] = "2026-12-12T00:00:00Z"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ExperimentError, match="content hash mismatch"):
        load_lock(path)


def test_a_lock_is_never_overwritten(tmp_path):
    path = tmp_path / "lock.json"
    write_lock(path, create_lock(valid_payload(), "2026-12-11T00:00:00Z"))
    with pytest.raises(ExperimentError, match="already exists"):
        write_lock(path, create_lock(valid_payload(), "2026-12-11T00:01:00Z"))


def test_a_payload_cannot_carry_its_own_timestamp():
    with pytest.raises(ExperimentError, match="caller supplies locked_at"):
        create_lock(valid_payload(locked_at="2026-12-11T00:00:00Z"), "2026-12-11T00:00:00Z")


def test_a_lock_needs_at_least_two_named_controls():
    with pytest.raises(ExperimentError, match="at least two named controls"):
        create_lock(valid_payload(required_controls=["one control"]), "2026-12-11T00:00:00Z")


def test_a_lock_refuses_regimen_content():
    with pytest.raises(ExperimentError, match="regimen content"):
        create_lock(valid_payload(dose="10 mg"), "2026-12-11T00:00:00Z")


def test_a_lock_needs_a_utc_timestamp():
    with pytest.raises(ExperimentError, match="UTC timestamp"):
        create_lock(valid_payload(), "2026-12-11")


def test_a_measured_result_loads_and_is_not_clinical(tmp_path):
    results = load_records(tmp_path, [make_record()])
    assert results.status == "RESULTS_RECORDED"
    assert results.results[0].origin == MEASURED_ORIGIN
    assert results.results[0].not_a_clinical_result is True


def test_a_simulated_result_is_refused(tmp_path):
    with pytest.raises(ExperimentError, match="simulation, prediction"):
        load_records(tmp_path, [make_record(origin="simulated")])


def test_a_single_replicate_is_refused(tmp_path):
    with pytest.raises(ExperimentError, match="replicate_count"):
        load_records(tmp_path, [make_record(replicate_count=1)])


def test_tissue_exposure_requires_a_compartment(tmp_path):
    record = make_record(
        measurement="tissue_exposure", control_value=None, compartment=None
    )
    with pytest.raises(ExperimentError, match="requires an exposure compartment"):
        load_records(tmp_path, [record])


def test_a_compartment_is_refused_for_a_survival_result(tmp_path):
    with pytest.raises(ExperimentError, match="only allowed for tissue_exposure"):
        load_records(tmp_path, [make_record(compartment="culture_medium")])


def test_a_survival_result_needs_a_control_value(tmp_path):
    with pytest.raises(ExperimentError, match="control_value is required"):
        load_records(tmp_path, [make_record(control_value=None)])


def test_an_unknown_prediction_lock_is_refused(tmp_path):
    with pytest.raises(ExperimentError, match="does not match a stored prediction lock"):
        load_records(tmp_path, [make_record(prediction_lock_sha256="b" * 64)])


def test_a_lock_for_another_candidate_is_refused(tmp_path):
    with pytest.raises(ExperimentError, match="belongs to"):
        load_records(tmp_path, [make_record(candidate_id="egfrviii_cart")])


def test_a_lock_for_another_experiment_is_refused(tmp_path):
    with pytest.raises(ExperimentError, match="belongs to experiment"):
        load_records(tmp_path, [make_record(experiment_id="exp2_other")])


def test_a_candidate_outside_the_registry_is_refused(tmp_path):
    with pytest.raises(ExperimentError, match="not in the target evidence registry"):
        load_records(tmp_path, [make_record(candidate_id="not_a_candidate")])


def test_status_and_result_count_must_agree(tmp_path):
    path = write_results(tmp_path, [make_record()], status="NO_EXPERIMENTAL_RESULTS")
    with pytest.raises(ExperimentError, match="requires an empty results list"):
        load_experimental_results(path, locks=LOCKS)


def test_clonal_coverage_can_be_an_absolute_measurement(tmp_path):
    record = make_record(
        result_id="r_coverage_only",
        measurement="clonal_coverage",
        assay_system="single_cell_profiling",
        control_value=None,
        unit="fraction_of_malignant_cells",
    )
    results = load_records(tmp_path, [record])
    assert results.results[0].control_value is None


def test_survivor_single_cell_profiling_is_a_persistence_measurement(tmp_path):
    record = make_record(
        result_id="r_persist_single_cell",
        measurement="resistant_persistence",
        assay_system="single_cell_profiling",
    )
    results = load_records(tmp_path, [record])
    assert results.results[0].assay_system is AssaySystem.SINGLE_CELL_PROFILING


def test_schema_control_rule_matches_the_contrast_measurements():
    schema = load_experimental_results_schema()
    rule = next(
        rule
        for rule in schema["$defs"]["result"]["allOf"]
        if "control_value" in rule.get("then", {}).get("properties", {})
    )
    assert set(rule["if"]["properties"]["measurement"]["enum"]) == {
        measurement.value for measurement in CONTRAST_MEASUREMENTS
    }


def test_a_duplicate_result_id_is_refused(tmp_path):
    with pytest.raises(ExperimentError, match="duplicate result_id"):
        load_records(tmp_path, [make_record(), make_record()])


def test_promotion_refuses_a_hand_built_results_container():
    fabricated = ExperimentalResults(
        schema_version="1.0.0",
        indication="adult-type glioblastoma, IDH-wildtype",
        status="NO_EXPERIMENTAL_RESULTS",
        generated="2026-12-11",
        results=(),
    )
    with pytest.raises(ExperimentError, match="must come from load_experimental_results"):
        promote_candidate(CANDIDATE, fabricated)


def test_documents_quote_the_shipped_lock_digest():
    for name in ("FIRST_GBM_EXPERIMENT_PLAN.md", "PREDICTION_LOCK_PROTOCOL.md"):
        assert LOCK_HASH in Path(name).read_text(encoding="utf-8"), name


def test_promotion_holds_without_a_measured_result(tmp_path):
    results = load_records(tmp_path, [])
    decision = promote_candidate(CANDIDATE, results)
    assert decision.decision is PromotionStatus.HOLD_NO_OBSERVED_EVIDENCE
    assert decision.level is EvidenceLevel.LITERATURE_SUPPORTED
    assert decision.clinical_use_authorised is False


def test_a_normal_cell_only_result_does_not_claim_a_survival_result(tmp_path):
    record = make_record(
        result_id="r_normal_only",
        measurement="normal_cell_effect",
        assay_system="normal_neural_coculture",
    )
    results = load_records(tmp_path, [record])
    decision = promote_candidate(CANDIDATE, results)
    assert decision.decision is PromotionStatus.REPLICATION_REQUIRED
    assert any("no tumour-cell survival" in reason for reason in decision.reasons)


def test_one_observed_donor_requires_replication(tmp_path):
    results = load_records(tmp_path, [make_record()])
    decision = promote_candidate(CANDIDATE, results)
    assert decision.decision is PromotionStatus.REPLICATION_REQUIRED
    assert decision.level is EvidenceLevel.EXPERIMENTALLY_OBSERVED


def test_two_donors_without_an_independent_site_require_replication(tmp_path):
    records = [
        make_record("r_survival_d001", donor_id="D001"),
        make_record("r_survival_d002", donor_id="D002"),
    ]
    results = load_records(tmp_path, records)
    decision = promote_candidate(CANDIDATE, results)
    assert decision.decision is PromotionStatus.REPLICATION_REQUIRED


def test_a_replicated_dependency_without_delivery_evidence_is_held(tmp_path):
    records = [
        make_record("r_survival_d001", donor_id="D001"),
        make_record("r_survival_d002", donor_id="D002", independent_site=True),
        make_record("r_engagement_d001", measurement="target_engagement", donor_id="D001"),
    ]
    results = load_records(tmp_path, records)
    decision = promote_candidate(CANDIDATE, results)
    assert decision.decision is PromotionStatus.DELIVERY_EVIDENCE_REQUIRED
    assert decision.level is EvidenceLevel.INDEPENDENTLY_REPLICATED
    assert any("tissue_exposure" in reason for reason in decision.reasons)


def test_clonal_coverage_is_required_for_preclinical_validation(tmp_path):
    records = [
        record
        for record in complete_package()
        if record["measurement"] != "clonal_coverage"
    ]
    results = load_records(tmp_path, records)
    decision = promote_candidate(CANDIDATE, results)
    assert decision.decision is PromotionStatus.DELIVERY_EVIDENCE_REQUIRED
    assert any("clonal_coverage" in reason for reason in decision.reasons)


def test_survival_in_a_normal_cell_coculture_is_refused(tmp_path):
    with pytest.raises(ExperimentError, match="cannot come from"):
        load_records(
            tmp_path,
            [make_record(assay_system="normal_neural_coculture")],
        )


def test_normal_cell_effect_in_a_tumour_model_is_refused(tmp_path):
    with pytest.raises(ExperimentError, match="cannot come from"):
        load_records(
            tmp_path,
            [
                make_record(
                    result_id="r_normal_tumour",
                    measurement="normal_cell_effect",
                    assay_system="patient_derived_neurosphere",
                )
            ],
        )


def test_tissue_exposure_compartment_must_match_the_assay(tmp_path):
    record = make_record(
        result_id="r_bad_exposure",
        measurement="tissue_exposure",
        assay_system="isogenic_cell_line",
        control_value=None,
        compartment="pdx_brain_tissue",
        unit="micromolar",
    )
    with pytest.raises(ExperimentError, match="cannot"):
        load_records(tmp_path, [record])


def test_measurement_assay_rules_cover_every_class():
    assert set(MEASUREMENT_ASSAY_RULES) == set(MeasurementClass)
    assert set(COMPARTMENT_ASSAY_RULES) == set(ExposureCompartment)


def test_schema_matches_the_measurement_assay_rules():
    schema = load_experimental_results_schema()
    rules = {}
    for rule in schema["$defs"]["result"]["allOf"]:
        condition = rule.get("if", {}).get("properties", {})
        then = rule.get("then", {}).get("properties", {})
        if set(condition) == {"measurement"} and "assay_system" in then:
            rules[condition["measurement"]["const"]] = set(
                then["assay_system"]["enum"]
            )
    expected = {
        measurement.value: {assay.value for assay in allowed}
        for measurement, allowed in MEASUREMENT_ASSAY_RULES.items()
    }
    assert rules == expected


def test_schema_matches_the_compartment_assay_rules():
    schema = load_experimental_results_schema()
    rules = {}
    for rule in schema["$defs"]["result"]["allOf"]:
        condition = rule.get("if", {}).get("properties", {})
        then = rule.get("then", {}).get("properties", {})
        if (
            set(condition) == {"measurement", "compartment"}
            and condition["measurement"].get("const") == "tissue_exposure"
            and "assay_system" in then
        ):
            rules[condition["compartment"]["const"]] = set(
                then["assay_system"]["enum"]
            )
    expected = {
        compartment.value: {assay.value for assay in allowed}
        for compartment, allowed in COMPARTMENT_ASSAY_RULES.items()
    }
    assert rules == expected


def test_a_complete_package_reaches_preclinical_only(tmp_path):
    results = load_records(tmp_path, complete_package())
    decision = promote_candidate(CANDIDATE, results)
    assert decision.decision is PromotionStatus.VALIDATED_PRECLINICAL_VULNERABILITY
    assert decision.level is EvidenceLevel.INDEPENDENTLY_REPLICATED
    assert decision.clinical_use_authorised is False
    assert all("clinical" not in reason or "not clinical" in reason for reason in decision.reasons)


def test_culture_medium_is_not_a_tissue_compartment():
    assert ExposureCompartment.CULTURE_MEDIUM not in TISSUE_COMPARTMENTS
    assert ExposureCompartment.EX_VIVO_SLICE_MEDIUM in TISSUE_COMPARTMENTS
    assert ExposureCompartment.PDX_BRAIN_TISSUE in TISSUE_COMPARTMENTS
    assert ExposureCompartment.HUMAN_TUMOUR_TISSUE in TISSUE_COMPARTMENTS


def test_the_laboratory_ladder_never_returns_a_clinical_level():
    assert clinically_evaluated_is_reachable_from_lab_results() is False
    assert EvidenceLevel.CLINICALLY_EVALUATED in set(EvidenceLevel)
    assert PACKAGE_REQUIREMENTS[MeasurementClass.NORMAL_CELL_EFFECT] == 2


def test_promotion_summary_never_authorises_clinical_use(tmp_path):
    results = load_records(tmp_path, complete_package())
    summary = promotion_summary(results)
    assert summary["clinical_use_authorised"] == 0
    assert summary["by_decision"] == {"validated_preclinical_vulnerability": 1}


def test_schema_matches_the_module_enums():
    schema = load_experimental_results_schema()
    result = schema["$defs"]["result"]
    props = result["properties"]
    assert set(props["measurement"]["enum"]) == {item.value for item in MeasurementClass}
    assert set(props["assay_system"]["enum"]) == {item.value for item in AssaySystem}
    compartments = {item.value for item in ExposureCompartment}
    assert set(props["compartment"]["enum"]) == compartments | {None}
    assert props["origin"]["const"] == MEASURED_ORIGIN
    assert props["replicate_count"]["minimum"] == 2
    assert props["not_a_clinical_result"]["const"] is True
    assert set(schema["properties"]["status"]["enum"]) == {
        "NO_EXPERIMENTAL_RESULTS",
        "RESULTS_RECORDED",
    }


def test_schema_requires_the_same_result_fields_as_the_loader():
    schema = load_experimental_results_schema()
    required = set(schema["$defs"]["result"]["required"])
    assert required == {
        "result_id",
        "candidate_id",
        "experiment_id",
        "donor_id",
        "assay_system",
        "measurement",
        "value",
        "unit",
        "control_value",
        "replicate_count",
        "batch_id",
        "measured_at",
        "origin",
        "blinded_analysis",
        "independent_site",
        "prediction_lock_sha256",
        "compartment",
        "not_a_clinical_result",
    }


def test_schema_has_no_regimen_field():
    def keys(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from keys(item)
        elif isinstance(value, list):
            for item in value:
                yield from keys(item)

    forbidden = {"dose", "dosing", "regimen", "schedule", "prescription", "mg_per_m2"}
    assert not (set(keys(load_experimental_results_schema())) & forbidden)


def test_default_results_file_conforms_to_the_schema():
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(
        json.loads(DEFAULT_RESULTS_PATH.read_text(encoding="utf-8")),
        load_experimental_results_schema(),
    )


def test_a_measured_record_conforms_to_the_schema(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    data = json.loads(write_results(tmp_path, [make_record()]).read_text(encoding="utf-8"))
    jsonschema.validate(data, load_experimental_results_schema())


def test_the_schema_refuses_a_simulated_origin(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    data = json.loads(
        write_results(tmp_path, [make_record(origin="simulated")]).read_text(
            encoding="utf-8"
        )
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(data, load_experimental_results_schema())


def test_the_selected_candidate_exists_and_is_not_rejected():
    registry = load_target_registry()
    candidate = next(item for item in registry.candidates if item.id == CANDIDATE)
    assert len(registry.candidates) == 10
    decision = next(
        item for item in registry.decisions() if item.candidate_id == CANDIDATE
    )
    assert decision.decision is not Decision.REJECTED


def write_tracks(path: Path, rows: list[tuple[str, int, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cellID", "time", "state_label"])
        writer.writerows(rows)
    return path


def constant_tracks(path: Path, state: str, cells: int = 10, times: int = 3) -> Path:
    return write_tracks(
        path,
        [(f"c{cell}", time, state) for cell in range(cells) for time in range(times)],
    )


def alternating_tracks(path: Path, cells: int = 10, times: int = 3) -> Path:
    return write_tracks(
        path,
        [
            (f"c{cell}", time, "Round" if time % 2 == 0 else "Branching")
            for cell in range(cells)
            for time in range(times)
        ],
    )


def test_gliotrace_adapter_accepts_the_six_emitted_states():
    assert len(GLIOTRACE_STATES) == 6
    assert "Branching" in GLIOTRACE_STATES
    assert "Round" in GLIOTRACE_STATES


def test_a_constant_track_table_has_no_transitions(tmp_path):
    path = constant_tracks(tmp_path / "tracks.csv", "Round")
    summary = summarize_track_table(
        path,
        dataset_id="d1",
        model_id="U3013MG",
        donor_id="D001",
        condition="control",
    )
    assert summary.n_cells == 10
    assert summary.migration_fraction == 0.0
    assert summary.transition_entropy_bits == 0.0
    assert summary.n_transitions == 20


def test_an_alternating_track_table_has_one_bit_of_entropy(tmp_path):
    path = alternating_tracks(tmp_path / "tracks.csv")
    summary = summarize_track_table(
        path,
        dataset_id="d1",
        model_id="U3013MG",
        donor_id="D001",
        condition="treated",
    )
    assert summary.migration_fraction == pytest.approx(1 / 3)
    assert summary.unresolved_fraction == 0.0
    assert summary.transition_entropy_bits == pytest.approx(1.0)
    assert summary.condition.value == "treated"


def test_the_unresolved_crowded_state_is_not_counted_as_migration(tmp_path):
    rows = []
    for cell in range(10):
        rows.extend(
            [
                (f"c{cell}", 0, "Round"),
                (f"c{cell}", 1, "Branching"),
                (f"c{cell}", 2, "Crowded"),
            ]
        )
    path = write_tracks(tmp_path / "tracks.csv", rows)
    summary = summarize_track_table(
        path,
        dataset_id="d1",
        model_id="U3013MG",
        donor_id="D001",
        condition="treated",
    )
    assert summary.migration_fraction == pytest.approx(1 / 3)
    assert summary.unresolved_fraction == pytest.approx(1 / 3)
    assert summary.state_fractions["Crowded"] == pytest.approx(1 / 3)


def test_cell_identity_includes_the_experiment_and_roi(tmp_path):
    with (tmp_path / "tracks.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["exp", "roi", "cellID", "time", "state_label"])
        for exp in ("e1", "e2"):
            for cell in range(10):
                for time in range(2):
                    writer.writerow([exp, "r1", f"c{cell}", time, "Round"])
    summary = summarize_track_table(
        tmp_path / "tracks.csv",
        dataset_id="d1",
        model_id="U3013MG",
        donor_id="D001",
        condition="control",
    )
    assert summary.n_cells == 20


def test_a_duplicate_cell_time_observation_is_refused(tmp_path):
    rows = [(f"c{cell}", time, "Round") for cell in range(10) for time in range(3)]
    rows.append(("c0", 0, "Branching"))
    path = write_tracks(tmp_path / "tracks.csv", rows)
    with pytest.raises(GliotraceError, match="duplicate observation"):
        summarize_track_table(
            path,
            dataset_id="d1",
            model_id="U3013MG",
            donor_id="D001",
            condition="control",
        )


def test_an_unknown_morphology_state_is_refused(tmp_path):
    rows = [(f"c{cell}", time, "Round") for cell in range(10) for time in range(3)]
    rows[0] = ("c0", 0, "Mesenchymal")
    path = write_tracks(tmp_path / "tracks.csv", rows)
    with pytest.raises(GliotraceError, match="unknown state_label"):
        summarize_track_table(
            path,
            dataset_id="d1",
            model_id="U3013MG",
            donor_id="D001",
            condition="control",
        )


def test_fewer_than_ten_cells_is_refused(tmp_path):
    path = constant_tracks(tmp_path / "tracks.csv", "Round", cells=9)
    with pytest.raises(GliotraceError, match="fewer than ten"):
        summarize_track_table(
            path,
            dataset_id="d1",
            model_id="U3013MG",
            donor_id="D001",
            condition="control",
        )


def test_two_datasets_per_arm_are_required(tmp_path):
    control = summarize_track_table(
        constant_tracks(tmp_path / "control.csv", "Round"),
        dataset_id="c1",
        model_id="U3013MG",
        donor_id="D001",
        condition="control",
    )
    with pytest.raises(GliotraceError, match="at least two control and two treated"):
        donor_contrasts([control])


def test_gliotrace_records_load_only_with_the_matching_lock(tmp_path):
    summaries = []
    for number in range(2):
        summaries.append(
            summarize_track_table(
                constant_tracks(tmp_path / f"control_{number}.csv", "Round"),
                dataset_id=f"c{number}",
                model_id="U3013MG",
                donor_id="D001",
                condition="control",
            )
        )
        summaries.append(
            summarize_track_table(
                alternating_tracks(tmp_path / f"treated_{number}.csv"),
                dataset_id=f"t{number}",
                model_id="U3013MG",
                donor_id="D001",
                condition="treated",
            )
        )
    contrasts = donor_contrasts(summaries)
    records = to_result_records(
        contrasts,
        candidate_id=CANDIDATE,
        experiment_id="exp1_dependency",
        prediction_lock_sha256=LOCK_HASH,
        measured_at="2026-12-11T00:00:00Z",
        blinded_analysis=True,
        independent_site=False,
    )
    assert len(records) == 2
    assert {record["measurement"] for record in records} == {
        "invasion",
        "state_transition",
    }
    assert all(record["not_a_clinical_result"] is True for record in records)
    assert all(record["assay_system"] == "ex_vivo_pdcx_slice" for record in records)

    results = load_records(tmp_path, list(records))
    decision = promote_candidate(CANDIDATE, results)
    assert decision.decision is PromotionStatus.REPLICATION_REQUIRED


def test_gliotrace_adapter_refuses_an_invalid_candidate_id(tmp_path):
    summaries = []
    for number in range(2):
        summaries.append(
            summarize_track_table(
                constant_tracks(tmp_path / f"control_{number}.csv", "Round"),
                dataset_id=f"c{number}",
                model_id="U3013MG",
                donor_id="D001",
                condition="control",
            )
        )
        summaries.append(
            summarize_track_table(
                alternating_tracks(tmp_path / f"treated_{number}.csv"),
                dataset_id=f"t{number}",
                model_id="U3013MG",
                donor_id="D001",
                condition="treated",
            )
        )
    with pytest.raises(GliotraceError, match="lowercase slug"):
        to_result_records(
            donor_contrasts(summaries),
            candidate_id="Not A Slug",
            experiment_id="exp1_dependency",
            prediction_lock_sha256=LOCK_HASH,
            measured_at="2026-12-11T00:00:00Z",
            blinded_analysis=True,
            independent_site=False,
        )
