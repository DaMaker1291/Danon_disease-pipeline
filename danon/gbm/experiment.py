"""Prediction-locked experimental evidence for GBM target candidates.

Software cannot make an experiment true. This module enforces three rules:

1. A prediction is frozen before unblinding. The lock is canonical JSON with a
   SHA-256 digest and a UTC timestamp. A changed prediction is a new experiment,
   not an amendment to the old one.
2. A result is accepted only as an independently recorded measurement. There is
   no simulated origin, no predicted origin, and no imputed origin.
3. A candidate is promoted only on a complete, replicated evidence package.
   The highest promotion is ``validated_preclinical_vulnerability``. No input to
   this module can produce a clinical decision or a treatment recommendation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from danon.gbm.discovery import FORBIDDEN_KEYS, load_target_registry

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_PATH = REPO_ROOT / "GBM_EXPERIMENTAL_RESULTS.json"
DEFAULT_LOCK_DIR = REPO_ROOT / "experiments" / "prediction_locks"
DEFAULT_RESULTS_SCHEMA_PATH = REPO_ROOT / "GBM_EXPERIMENTAL_RESULTS_SCHEMA.json"
RESULTS_SCHEMA_VERSION = "1.0.0"
LOCK_VERSION = 1
_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_DONOR_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,63}$")
_BATCH_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{2,127}$")
_TIMESTAMP_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

#: A result must use exactly this origin. There is no other accepted value.
MEASURED_ORIGIN = "measured_experiment"

ALLOWED_LOCK_KEYS = frozenset(
    {
        "lock_version",
        "candidate_id",
        "experiment_id",
        "hypothesis",
        "predicted_response",
        "predicted_resistant_behaviour",
        "uncertainty",
        "prediction_basis",
        "prediction_source",
        "required_controls",
        "failure_criterion",
        "validation_plan",
        "locked_at",
        "content_sha256",
    }
)
ALLOWED_RESULTS_TOP_LEVEL = frozenset(
    {"schema_version", "indication", "status", "generated", "results"}
)
ALLOWED_RESULT_KEYS = frozenset(
    {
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
        "notes",
        "not_a_clinical_result",
    }
)


class EvidenceLevel(str, Enum):
    """The evidence ladder. A label is not a treatment effect estimate."""

    LITERATURE_SUPPORTED = "literature_supported"
    COMPUTATIONALLY_PREDICTED = "computationally_predicted"
    EXPERIMENTALLY_OBSERVED = "experimentally_observed"
    INDEPENDENTLY_REPLICATED = "independently_replicated"
    CLINICALLY_EVALUATED = "clinically_evaluated"


EVIDENCE_LEVEL_ORDER: dict[EvidenceLevel, int] = {
    EvidenceLevel.LITERATURE_SUPPORTED: 0,
    EvidenceLevel.COMPUTATIONALLY_PREDICTED: 1,
    EvidenceLevel.EXPERIMENTALLY_OBSERVED: 2,
    EvidenceLevel.INDEPENDENTLY_REPLICATED: 3,
    EvidenceLevel.CLINICALLY_EVALUATED: 4,
}


class PredictionBasis(str, Enum):
    LITERATURE = "literature"
    COMPUTATIONAL_MODEL = "computational_model"
    MECHANISTIC_REASONING = "mechanistic_reasoning"


class PredictionUncertainty(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class MeasurementClass(str, Enum):
    TUMOUR_CELL_SURVIVAL = "tumour_cell_survival"
    CLONAL_COVERAGE = "clonal_coverage"
    INVASION = "invasion"
    STATE_TRANSITION = "state_transition"
    TARGET_ENGAGEMENT = "target_engagement"
    RESISTANT_PERSISTENCE = "resistant_persistence"
    REGROWTH_AFTER_WITHDRAWAL = "regrowth_after_withdrawal"
    NORMAL_CELL_EFFECT = "normal_cell_effect"
    TISSUE_EXPOSURE = "tissue_exposure"


class AssaySystem(str, Enum):
    PATIENT_DERIVED_ORGANOID = "patient_derived_organoid"
    PATIENT_DERIVED_NEUROSPHERE = "patient_derived_neurosphere"
    EX_VIVO_PDCX_SLICE = "ex_vivo_pdcx_slice"
    EX_VIVO_PATIENT_SLICE = "ex_vivo_patient_slice"
    PDX_IN_VIVO = "pdx_in_vivo"
    ISOGENIC_CELL_LINE = "isogenic_cell_line"
    NORMAL_NEURAL_COCULTURE = "normal_neural_coculture"
    SINGLE_CELL_PROFILING = "single_cell_profiling"
    SPATIAL_PROFILING = "spatial_profiling"


class ExposureCompartment(str, Enum):
    CULTURE_MEDIUM = "culture_medium"
    EX_VIVO_SLICE_MEDIUM = "ex_vivo_slice_medium"
    PDX_BRAIN_TISSUE = "pdx_brain_tissue"
    HUMAN_TUMOUR_TISSUE = "human_tumour_tissue"
    PLASMA = "plasma"
    CEREBROSPINAL_FLUID = "cerebrospinal_fluid"


#: Compartments that measure drug in tissue rather than in a bath or plasma.
TISSUE_COMPARTMENTS = frozenset(
    {
        ExposureCompartment.EX_VIVO_SLICE_MEDIUM,
        ExposureCompartment.PDX_BRAIN_TISSUE,
        ExposureCompartment.HUMAN_TUMOUR_TISSUE,
    }
)

#: Assay systems that profile cells rather than a bulk culture.
PROFILING_ASSAYS = frozenset(
    {AssaySystem.SINGLE_CELL_PROFILING, AssaySystem.SPATIAL_PROFILING}
)

#: Assay systems that contain malignant tumour cells.
TUMOUR_ASSAYS = frozenset(
    {
        AssaySystem.PATIENT_DERIVED_ORGANOID,
        AssaySystem.PATIENT_DERIVED_NEUROSPHERE,
        AssaySystem.EX_VIVO_PDCX_SLICE,
        AssaySystem.EX_VIVO_PATIENT_SLICE,
        AssaySystem.PDX_IN_VIVO,
        AssaySystem.ISOGENIC_CELL_LINE,
    }
)

#: A measurement class is meaningful only in a compatible assay system. This
#: table stops a normal-cell viability experiment from satisfying the dependency
#: gate, and stops a tumour culture from satisfying the normal-cell safety gate.
MEASUREMENT_ASSAY_RULES: dict[MeasurementClass, frozenset[AssaySystem]] = {
    MeasurementClass.TUMOUR_CELL_SURVIVAL: TUMOUR_ASSAYS,
    MeasurementClass.CLONAL_COVERAGE: frozenset(
        {
            AssaySystem.SINGLE_CELL_PROFILING,
            AssaySystem.SPATIAL_PROFILING,
            AssaySystem.EX_VIVO_PATIENT_SLICE,
        }
    ),
    MeasurementClass.INVASION: frozenset(
        {
            AssaySystem.PATIENT_DERIVED_ORGANOID,
            AssaySystem.PATIENT_DERIVED_NEUROSPHERE,
            AssaySystem.EX_VIVO_PDCX_SLICE,
            AssaySystem.EX_VIVO_PATIENT_SLICE,
            AssaySystem.PDX_IN_VIVO,
        }
    ),
    MeasurementClass.STATE_TRANSITION: frozenset(
        {
            AssaySystem.PATIENT_DERIVED_ORGANOID,
            AssaySystem.PATIENT_DERIVED_NEUROSPHERE,
            AssaySystem.EX_VIVO_PDCX_SLICE,
            AssaySystem.EX_VIVO_PATIENT_SLICE,
        }
    ),
    MeasurementClass.TARGET_ENGAGEMENT: TUMOUR_ASSAYS,
    MeasurementClass.RESISTANT_PERSISTENCE: TUMOUR_ASSAYS | PROFILING_ASSAYS,
    MeasurementClass.REGROWTH_AFTER_WITHDRAWAL: TUMOUR_ASSAYS,
    MeasurementClass.NORMAL_CELL_EFFECT: frozenset(
        {AssaySystem.NORMAL_NEURAL_COCULTURE}
    ),
    MeasurementClass.TISSUE_EXPOSURE: frozenset(
        {
            AssaySystem.PDX_IN_VIVO,
            AssaySystem.EX_VIVO_PDCX_SLICE,
            AssaySystem.EX_VIVO_PATIENT_SLICE,
        }
    ),
}

#: A compartment is meaningful only in a compatible assay system.
COMPARTMENT_ASSAY_RULES: dict[ExposureCompartment, frozenset[AssaySystem]] = {
    ExposureCompartment.CULTURE_MEDIUM: frozenset(
        {
            AssaySystem.PATIENT_DERIVED_ORGANOID,
            AssaySystem.PATIENT_DERIVED_NEUROSPHERE,
            AssaySystem.ISOGENIC_CELL_LINE,
            AssaySystem.NORMAL_NEURAL_COCULTURE,
        }
    ),
    ExposureCompartment.EX_VIVO_SLICE_MEDIUM: frozenset(
        {AssaySystem.EX_VIVO_PDCX_SLICE, AssaySystem.EX_VIVO_PATIENT_SLICE}
    ),
    ExposureCompartment.PDX_BRAIN_TISSUE: frozenset({AssaySystem.PDX_IN_VIVO}),
    ExposureCompartment.HUMAN_TUMOUR_TISSUE: frozenset(
        {AssaySystem.EX_VIVO_PATIENT_SLICE}
    ),
    ExposureCompartment.PLASMA: frozenset({AssaySystem.PDX_IN_VIVO}),
    ExposureCompartment.CEREBROSPINAL_FLUID: frozenset({AssaySystem.PDX_IN_VIVO}),
}


class PromotionStatus(str, Enum):
    HOLD_NO_OBSERVED_EVIDENCE = "hold_no_observed_evidence"
    REPLICATION_REQUIRED = "replication_required"
    DELIVERY_EVIDENCE_REQUIRED = "delivery_evidence_required"
    VALIDATED_PRECLINICAL_VULNERABILITY = "validated_preclinical_vulnerability"


class ExperimentError(ValueError):
    """An experimental record would permit an unsupported reading."""

    def __init__(self, problems: Iterable[str]) -> None:
        self.problems = tuple(problems)
        super().__init__(
            "GBM experimental record is invalid: " + "; ".join(self.problems)
        )


@dataclass(frozen=True)
class PredictionLock:
    lock_version: int
    candidate_id: str
    experiment_id: str
    hypothesis: str
    predicted_response: str
    predicted_resistant_behaviour: str
    uncertainty: PredictionUncertainty
    prediction_basis: PredictionBasis
    prediction_source: str
    required_controls: tuple[str, ...]
    failure_criterion: str
    validation_plan: str
    locked_at: str
    content_sha256: str

    def to_record(self) -> dict[str, Any]:
        record = _lock_body(self.__dict__)
        record["content_sha256"] = self.content_sha256
        return record


@dataclass(frozen=True)
class ExperimentalResult:
    result_id: str
    candidate_id: str
    experiment_id: str
    donor_id: str
    assay_system: AssaySystem
    measurement: MeasurementClass
    value: float
    unit: str
    control_value: float | None
    replicate_count: int
    batch_id: str
    measured_at: str
    origin: str
    blinded_analysis: bool
    independent_site: bool
    prediction_lock_sha256: str
    compartment: ExposureCompartment | None
    notes: str | None
    not_a_clinical_result: bool = True

    def to_record(self) -> dict[str, Any]:
        return {
            "result_id": self.result_id,
            "candidate_id": self.candidate_id,
            "experiment_id": self.experiment_id,
            "donor_id": self.donor_id,
            "assay_system": self.assay_system.value,
            "measurement": self.measurement.value,
            "value": self.value,
            "unit": self.unit,
            "control_value": self.control_value,
            "replicate_count": self.replicate_count,
            "batch_id": self.batch_id,
            "measured_at": self.measured_at,
            "origin": self.origin,
            "blinded_analysis": self.blinded_analysis,
            "independent_site": self.independent_site,
            "prediction_lock_sha256": self.prediction_lock_sha256,
            "compartment": (
                self.compartment.value if self.compartment is not None else None
            ),
            "notes": self.notes,
            "not_a_clinical_result": self.not_a_clinical_result,
        }


#: The private seal that only this module can issue. A hand-built container
#: cannot pass it by setting a public boolean.
_SEAL = object()


@dataclass(frozen=True)
class ExperimentalResults:
    schema_version: str
    indication: str
    status: str
    generated: str
    results: tuple[ExperimentalResult, ...]
    _seal: object | None = field(default=None, repr=False, compare=False)

    def is_sealed(self) -> bool:
        """True only for a container created by ``load_experimental_results``."""

        return self._seal is _SEAL

    def by_candidate(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for result in self.results:
            counts[result.candidate_id] = counts.get(result.candidate_id, 0) + 1
        return dict(sorted(counts.items()))

    def summary(self) -> dict[str, Any]:
        return {
            "indication": self.indication,
            "status": self.status,
            "results": len(self.results),
            "by_candidate": self.by_candidate(),
            "donors": len({result.donor_id for result in self.results}),
            "clinical_use_authorised": 0,
        }


@dataclass(frozen=True)
class PromotionDecision:
    candidate_id: str
    level: EvidenceLevel
    decision: PromotionStatus
    reasons: tuple[str, ...]
    clinical_use_authorised: bool = False

    def to_record(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "level": self.level.value,
            "decision": self.decision.value,
            "reasons": list(self.reasons),
            "clinical_use_authorised": self.clinical_use_authorised,
        }


#: Measurements that are a treated-versus-control contrast. These require a
#: control value. Clonal coverage and tissue exposure are absolute measurements.
CONTRAST_MEASUREMENTS = frozenset(
    {
        MeasurementClass.TUMOUR_CELL_SURVIVAL,
        MeasurementClass.INVASION,
        MeasurementClass.STATE_TRANSITION,
        MeasurementClass.TARGET_ENGAGEMENT,
        MeasurementClass.RESISTANT_PERSISTENCE,
        MeasurementClass.REGROWTH_AFTER_WITHDRAWAL,
        MeasurementClass.NORMAL_CELL_EFFECT,
    }
)

#: What a complete preclinical package requires, and the minimum donor count
#: for each measurement class. Tumour-cell survival must also be replicated.
PACKAGE_REQUIREMENTS: dict[MeasurementClass, int] = {
    MeasurementClass.CLONAL_COVERAGE: 2,
    MeasurementClass.TARGET_ENGAGEMENT: 1,
    MeasurementClass.TISSUE_EXPOSURE: 1,
    MeasurementClass.RESISTANT_PERSISTENCE: 2,
    MeasurementClass.REGROWTH_AFTER_WITHDRAWAL: 2,
    MeasurementClass.NORMAL_CELL_EFFECT: 2,
}


def _text(
    mapping: Mapping[str, Any],
    key: str,
    where: str,
    problems: list[str],
    *,
    minimum: int = 1,
) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or len(value.strip()) < minimum:
        problems.append(
            f"{where}: '{key}' must be a string of at least {minimum} characters"
        )
        return ""
    return value.strip()


def _forbidden_keys(value: Any, path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in FORBIDDEN_KEYS:
                found.append(f"{path}{key}")
            found.extend(_forbidden_keys(item, f"{path}{key}."))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_forbidden_keys(item, f"{path}[{index}]."))
    return found


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def compute_lock_hash(record: Mapping[str, Any]) -> str:
    """Hash every field except the digest itself. The timestamp is covered."""

    body = {key: value for key, value in record.items() if key != "content_sha256"}
    return hashlib.sha256(_canonical_bytes(body)).hexdigest()


def _lock_body(fields: Mapping[str, Any]) -> dict[str, Any]:
    """The normalized, JSON-ready lock body. The digest covers exactly this."""

    return {
        "lock_version": fields["lock_version"],
        "candidate_id": fields["candidate_id"],
        "experiment_id": fields["experiment_id"],
        "hypothesis": fields["hypothesis"],
        "predicted_response": fields["predicted_response"],
        "predicted_resistant_behaviour": fields["predicted_resistant_behaviour"],
        "uncertainty": fields["uncertainty"].value,
        "prediction_basis": fields["prediction_basis"].value,
        "prediction_source": fields["prediction_source"],
        "required_controls": list(fields["required_controls"]),
        "failure_criterion": fields["failure_criterion"],
        "validation_plan": fields["validation_plan"],
        "locked_at": fields["locked_at"],
    }


def _validate_lock_payload(
    raw: Mapping[str, Any], where: str, problems: list[str]
) -> dict[str, Any]:
    unknown = set(raw) - ALLOWED_LOCK_KEYS
    if unknown:
        problems.append(f"{where}: unknown keys {sorted(unknown)}")
    forbidden = _forbidden_keys(raw)
    if forbidden:
        problems.append(f"{where}: regimen content is not allowed: {forbidden}")

    lock_version = raw.get("lock_version")
    if lock_version != LOCK_VERSION:
        problems.append(f"{where}: lock_version must be {LOCK_VERSION}")

    candidate_id = _text(raw, "candidate_id", where, problems)
    if candidate_id and not _ID_PATTERN.match(candidate_id):
        problems.append(f"{where}: candidate_id must be a lowercase slug")
    experiment_id = _text(raw, "experiment_id", where, problems)
    if experiment_id and not _ID_PATTERN.match(experiment_id):
        problems.append(f"{where}: experiment_id must be a lowercase slug")

    hypothesis = _text(raw, "hypothesis", where, problems, minimum=40)
    predicted_response = _text(
        raw, "predicted_response", where, problems, minimum=40
    )
    predicted_escape = _text(
        raw, "predicted_resistant_behaviour", where, problems, minimum=30
    )
    prediction_source = _text(
        raw, "prediction_source", where, problems, minimum=10
    )
    failure_criterion = _text(raw, "failure_criterion", where, problems, minimum=30)
    validation_plan = _text(raw, "validation_plan", where, problems, minimum=40)
    locked_at = _text(raw, "locked_at", where, problems, minimum=10)
    if locked_at and not _TIMESTAMP_PATTERN.match(locked_at):
        problems.append(
            f"{where}: locked_at must be a UTC timestamp like 2026-12-11T00:00:00Z"
        )

    uncertainty_raw = raw.get("uncertainty")
    try:
        uncertainty = PredictionUncertainty(uncertainty_raw)
    except (TypeError, ValueError):
        problems.append(f"{where}: unknown uncertainty {uncertainty_raw!r}")
        uncertainty = PredictionUncertainty.HIGH

    basis_raw = raw.get("prediction_basis")
    try:
        basis = PredictionBasis(basis_raw)
    except (TypeError, ValueError):
        problems.append(f"{where}: unknown prediction_basis {basis_raw!r}")
        basis = PredictionBasis.MECHANISTIC_REASONING

    controls_raw = raw.get("required_controls")
    controls: tuple[str, ...] = ()
    if (
        not isinstance(controls_raw, list)
        or len(controls_raw) < 2
        or not all(
            isinstance(item, str) and len(item.strip()) >= 5 for item in controls_raw
        )
    ):
        problems.append(
            f"{where}: required_controls must list at least two named controls"
        )
    else:
        controls = tuple(item.strip() for item in controls_raw)

    return {
        "lock_version": LOCK_VERSION,
        "candidate_id": candidate_id,
        "experiment_id": experiment_id,
        "hypothesis": hypothesis,
        "predicted_response": predicted_response,
        "predicted_resistant_behaviour": predicted_escape,
        "uncertainty": uncertainty,
        "prediction_basis": basis,
        "prediction_source": prediction_source,
        "required_controls": controls,
        "failure_criterion": failure_criterion,
        "validation_plan": validation_plan,
        "locked_at": locked_at,
    }


def create_lock(payload: Mapping[str, Any], locked_at: str) -> PredictionLock:
    """Freeze a prediction. The payload must not already carry a timestamp."""

    if not isinstance(payload, Mapping):
        raise ExperimentError(["prediction payload must be an object"])
    if "locked_at" in payload or "content_sha256" in payload:
        raise ExperimentError(
            ["the caller supplies locked_at; the payload cannot set it or the digest"]
        )
    raw = dict(payload)
    raw["locked_at"] = locked_at
    problems: list[str] = []
    fields = _validate_lock_payload(raw, "prediction", problems)
    if problems:
        raise ExperimentError(problems)
    fields["content_sha256"] = compute_lock_hash(_lock_body(fields))
    return PredictionLock(**fields)


def write_lock(path: str | Path, lock: PredictionLock) -> Path:
    """Write a lock once. An existing lock is never overwritten."""

    target = Path(path)
    if target.exists():
        raise ExperimentError(
            [f"{target}: a prediction lock already exists; a change is a new experiment"]
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(lock.to_record(), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return target


def load_lock(path: str | Path) -> PredictionLock:
    """Load a lock and verify its digest. Any edit raises."""

    target = Path(path)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ExperimentError([f"{target}: prediction lock not found"]) from exc
    except json.JSONDecodeError as exc:
        raise ExperimentError([f"{target}: invalid JSON: {exc}"]) from exc
    if not isinstance(raw, Mapping):
        raise ExperimentError([f"{target}: lock must be an object"])
    problems: list[str] = []
    fields = _validate_lock_payload(raw, "prediction", problems)
    stored_hash = raw.get("content_sha256")
    if not isinstance(stored_hash, str) or not _SHA256_PATTERN.match(stored_hash):
        problems.append("prediction: content_sha256 must be 64 lowercase hex characters")
    if problems:
        raise ExperimentError(problems)
    expected = compute_lock_hash(_lock_body(fields))
    if stored_hash != expected:
        raise ExperimentError(
            [
                "prediction: content hash mismatch; the prediction changed after it "
                "was locked. Do not refit it. Create a new experiment and a new lock."
            ]
        )
    fields["content_sha256"] = expected
    return PredictionLock(**fields)


def verify_lock(path: str | Path) -> PredictionLock:
    """Alias with a name that reads well at a check site."""

    return load_lock(path)


def _validate_result(
    raw: Any, index: int, seen_ids: set[str], problems: list[str]
) -> ExperimentalResult | None:
    where = f"results[{index}]"
    if not isinstance(raw, Mapping):
        problems.append(f"{where}: must be an object")
        return None

    entry_problems: list[str] = []
    unknown = set(raw) - ALLOWED_RESULT_KEYS
    if unknown:
        entry_problems.append(f"{where}: unknown keys {sorted(unknown)}")
    forbidden = _forbidden_keys(raw)
    if forbidden:
        entry_problems.append(f"{where}: regimen content is not allowed: {forbidden}")

    result_id = _text(raw, "result_id", where, entry_problems)
    if result_id and not _ID_PATTERN.match(result_id):
        entry_problems.append(f"{where}: result_id must be a lowercase slug")
    if result_id in seen_ids:
        entry_problems.append(f"{where}: duplicate result_id '{result_id}'")

    candidate_id = _text(raw, "candidate_id", where, entry_problems)
    if candidate_id and not _ID_PATTERN.match(candidate_id):
        entry_problems.append(f"{where}: candidate_id must be a lowercase slug")

    experiment_id = _text(raw, "experiment_id", where, entry_problems)
    if experiment_id and not _ID_PATTERN.match(experiment_id):
        entry_problems.append(f"{where}: experiment_id must be a lowercase slug")

    donor_id = _text(raw, "donor_id", where, entry_problems, minimum=3)
    if donor_id and not _DONOR_PATTERN.match(donor_id):
        entry_problems.append(
            f"{where}: donor_id must be a pseudonymous code, not a name"
        )

    def enum_field(key: str, enum: type[Enum], fallback: Any) -> Any:
        value_raw = raw.get(key)
        try:
            return enum(value_raw)
        except (TypeError, ValueError):
            entry_problems.append(f"{where}: unknown {key} {value_raw!r}")
            return fallback

    assay_system = enum_field("assay_system", AssaySystem, AssaySystem.ISOGENIC_CELL_LINE)
    measurement = enum_field(
        "measurement", MeasurementClass, MeasurementClass.TUMOUR_CELL_SURVIVAL
    )
    compartment_raw = raw.get("compartment")
    compartment: ExposureCompartment | None = None
    if compartment_raw is not None:
        try:
            compartment = ExposureCompartment(compartment_raw)
        except (TypeError, ValueError):
            entry_problems.append(
                f"{where}: unknown exposure compartment {compartment_raw!r}"
            )

    allowed_assays = MEASUREMENT_ASSAY_RULES[measurement]
    if assay_system not in allowed_assays:
        allowed_names = sorted(item.value for item in allowed_assays)
        entry_problems.append(
            f"{where}: {measurement.value} cannot come from {assay_system.value}; "
            f"allowed assay systems are {allowed_names}"
        )
    if compartment is not None:
        allowed_for_compartment = COMPARTMENT_ASSAY_RULES[compartment]
        if assay_system not in allowed_for_compartment:
            entry_problems.append(
                f"{where}: {compartment.value} cannot be measured in "
                f"{assay_system.value}"
            )

    value_raw = raw.get("value")
    if isinstance(value_raw, bool) or not isinstance(value_raw, (int, float)):
        entry_problems.append(f"{where}: value must be a number")
        value = 0.0
    elif not math.isfinite(float(value_raw)):
        entry_problems.append(f"{where}: value must be finite")
        value = 0.0
    else:
        value = float(value_raw)

    if "control_value" not in raw:
        entry_problems.append(f"{where}: control_value is required (null is allowed only for tissue_exposure)")
    if "compartment" not in raw:
        entry_problems.append(f"{where}: compartment is required (null for every non-exposure measurement)")

    control_raw = raw.get("control_value")
    control_value: float | None = None
    if control_raw is None:
        if measurement in CONTRAST_MEASUREMENTS:
            entry_problems.append(
                f"{where}: control_value is required for {measurement.value}"
            )
    elif isinstance(control_raw, bool) or not isinstance(control_raw, (int, float)):
        entry_problems.append(f"{where}: control_value must be a number or null")
    elif not math.isfinite(float(control_raw)):
        entry_problems.append(f"{where}: control_value must be finite")
    else:
        control_value = float(control_raw)

    unit = _text(raw, "unit", where, entry_problems, minimum=2)
    replicate_count = raw.get("replicate_count")
    if (
        isinstance(replicate_count, bool)
        or not isinstance(replicate_count, int)
        or replicate_count < 2
    ):
        entry_problems.append(
            f"{where}: replicate_count must be an integer of at least 2"
        )
        replicate_count = 2

    batch_id = _text(raw, "batch_id", where, entry_problems, minimum=3)
    if batch_id and not _BATCH_PATTERN.match(batch_id):
        entry_problems.append(f"{where}: batch_id has an invalid format")

    measured_at = _text(raw, "measured_at", where, entry_problems, minimum=20)
    if measured_at and not _TIMESTAMP_PATTERN.match(measured_at):
        entry_problems.append(
            f"{where}: measured_at must be a UTC timestamp like 2026-12-11T00:00:00Z"
        )

    origin = raw.get("origin")
    if origin != MEASURED_ORIGIN:
        entry_problems.append(
            f"{where}: origin must be {MEASURED_ORIGIN!r}; a simulation, prediction "
            "or literature value is not an experimental result"
        )

    for key in ("blinded_analysis", "independent_site"):
        if not isinstance(raw.get(key), bool):
            entry_problems.append(f"{where}: {key} must be a boolean")

    lock_hash = raw.get("prediction_lock_sha256")
    if not isinstance(lock_hash, str) or not _SHA256_PATTERN.match(lock_hash):
        entry_problems.append(
            f"{where}: prediction_lock_sha256 must be 64 lowercase hex characters"
        )

    notes_raw = raw.get("notes")
    notes: str | None = None
    if notes_raw is not None:
        if not isinstance(notes_raw, str):
            entry_problems.append(f"{where}: notes must be a string or null")
        else:
            notes = notes_raw.strip() or None

    if measurement is MeasurementClass.TISSUE_EXPOSURE:
        if compartment is None:
            entry_problems.append(
                f"{where}: tissue_exposure requires an exposure compartment"
            )
    elif compartment is not None:
        entry_problems.append(
            f"{where}: compartment is only allowed for tissue_exposure"
        )

    if raw.get("not_a_clinical_result") is not True:
        entry_problems.append(f"{where}: not_a_clinical_result must be true")

    if entry_problems:
        problems.extend(entry_problems)
        return None

    return ExperimentalResult(
        result_id=result_id,
        candidate_id=candidate_id,
        experiment_id=experiment_id,
        donor_id=donor_id,
        assay_system=assay_system,
        measurement=measurement,
        value=value,
        unit=unit,
        control_value=control_value,
        replicate_count=replicate_count,
        batch_id=batch_id,
        measured_at=measured_at,
        origin=MEASURED_ORIGIN,
        blinded_analysis=bool(raw["blinded_analysis"]),
        independent_site=bool(raw["independent_site"]),
        prediction_lock_sha256=lock_hash,
        compartment=compartment,
        notes=notes,
    )


def _known_locks(lock_dir: str | Path | None = None) -> dict[str, PredictionLock]:
    """Map every stored digest to the lock that produced it."""

    directory = Path(lock_dir) if lock_dir is not None else DEFAULT_LOCK_DIR
    if not directory.is_dir():
        return {}
    known: dict[str, PredictionLock] = {}
    for path in sorted(directory.glob("*.json")):
        lock = load_lock(path)
        known[lock.content_sha256] = lock
    return known


def load_experimental_results(
    path: str | Path | None = None,
    *,
    locks: Mapping[str, PredictionLock] | None = None,
    known_candidate_ids: Iterable[str] | None = None,
) -> ExperimentalResults:
    """Load measured results. A bad record raises; it is never skipped."""

    results_path = Path(path) if path is not None else DEFAULT_RESULTS_PATH
    try:
        raw = json.loads(results_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ExperimentError([f"{results_path}: results file not found"]) from exc
    except json.JSONDecodeError as exc:
        raise ExperimentError([f"{results_path}: invalid JSON: {exc}"]) from exc

    problems: list[str] = []
    if not isinstance(raw, Mapping):
        raise ExperimentError([f"{results_path}: top level must be an object"])
    unknown = set(raw) - ALLOWED_RESULTS_TOP_LEVEL
    if unknown:
        problems.append(f"top level: unknown keys {sorted(unknown)}")
    if raw.get("schema_version") != RESULTS_SCHEMA_VERSION:
        problems.append(f"schema_version must be {RESULTS_SCHEMA_VERSION!r}")

    indication = _text(raw, "indication", "top level", problems, minimum=10)
    if indication and (
        "glioblastoma" not in indication.lower()
        or "idh-wildtype" not in indication.lower()
    ):
        problems.append("indication must name adult-type glioblastoma, IDH-wildtype")

    status = raw.get("status")
    if status not in {"NO_EXPERIMENTAL_RESULTS", "RESULTS_RECORDED"}:
        problems.append(
            "status must be NO_EXPERIMENTAL_RESULTS or RESULTS_RECORDED"
        )
    generated = _text(raw, "generated", "top level", problems, minimum=10)
    if generated and not _DATE_PATTERN.match(generated):
        problems.append("generated must be a date like 2026-12-11")

    entries_raw = raw.get("results")
    if not isinstance(entries_raw, list):
        problems.append("results must be a list")
        entries_raw = []
    if status == "NO_EXPERIMENTAL_RESULTS" and entries_raw:
        problems.append("status NO_EXPERIMENTAL_RESULTS requires an empty results list")
    if status == "RESULTS_RECORDED" and not entries_raw:
        problems.append("status RESULTS_RECORDED requires at least one result")

    known_locks = dict(locks) if locks is not None else _known_locks()
    known_candidates = (
        set(known_candidate_ids)
        if known_candidate_ids is not None
        else {candidate.id for candidate in load_target_registry().candidates}
    )

    seen_ids: set[str] = set()
    results: list[ExperimentalResult] = []
    for index, entry_raw in enumerate(entries_raw):
        result = _validate_result(entry_raw, index, seen_ids, problems)
        if result is None:
            continue
        seen_ids.add(result.result_id)
        if result.candidate_id not in known_candidates:
            problems.append(
                f"results[{index}]: candidate_id '{result.candidate_id}' is not in "
                "the target evidence registry"
            )
        lock = known_locks.get(result.prediction_lock_sha256)
        if lock is None:
            problems.append(
                f"results[{index}]: prediction_lock_sha256 does not match a stored "
                "prediction lock"
            )
        elif lock.candidate_id != result.candidate_id:
            problems.append(
                f"results[{index}]: the prediction lock belongs to "
                f"'{lock.candidate_id}', not '{result.candidate_id}'"
            )
        elif lock.experiment_id != result.experiment_id:
            problems.append(
                f"results[{index}]: the prediction lock belongs to experiment "
                f"'{lock.experiment_id}', not '{result.experiment_id}'"
            )
        results.append(result)

    if problems:
        raise ExperimentError(problems)
    return ExperimentalResults(
        schema_version=RESULTS_SCHEMA_VERSION,
        indication=indication,
        status=str(status),
        generated=generated,
        results=tuple(results),
        _seal=_SEAL,
    )


def load_experimental_results_schema(
    path: str | Path | None = None,
) -> dict[str, Any]:
    schema_path = Path(path) if path is not None else DEFAULT_RESULTS_SCHEMA_PATH
    try:
        raw = json.loads(schema_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ExperimentError([f"{schema_path}: schema not found"]) from exc
    except json.JSONDecodeError as exc:
        raise ExperimentError([f"{schema_path}: invalid JSON: {exc}"]) from exc
    if not isinstance(raw, Mapping):
        raise ExperimentError([f"{schema_path}: schema must be an object"])
    return dict(raw)


def _donors(results: Iterable[ExperimentalResult]) -> set[str]:
    return {result.donor_id for result in results}


def _replicated(results: Iterable[ExperimentalResult]) -> bool:
    group = list(results)
    return len(_donors(group)) >= 2 and any(
        result.independent_site for result in group
    )


def promote_candidate(
    candidate_id: str,
    results: ExperimentalResults,
) -> PromotionDecision:
    """Apply the evidence ladder. No path returns a clinical decision."""

    if not results.is_sealed():
        raise ExperimentError(
            [
                "results must come from load_experimental_results; a hand-built "
                "container has not been checked against a prediction lock"
            ]
        )

    candidate_results = [
        result for result in results.results if result.candidate_id == candidate_id
    ]
    if not candidate_results:
        return PromotionDecision(
            candidate_id=candidate_id,
            level=EvidenceLevel.LITERATURE_SUPPORTED,
            decision=PromotionStatus.HOLD_NO_OBSERVED_EVIDENCE,
            reasons=(
                "no measured result is recorded for this candidate",
                "literature and computational prediction cannot promote a candidate",
            ),
        )

    by_measurement: dict[MeasurementClass, list[ExperimentalResult]] = {}
    for result in candidate_results:
        by_measurement.setdefault(result.measurement, []).append(result)

    survival = by_measurement.get(MeasurementClass.TUMOUR_CELL_SURVIVAL, [])
    if not survival:
        return PromotionDecision(
            candidate_id=candidate_id,
            level=EvidenceLevel.EXPERIMENTALLY_OBSERVED,
            decision=PromotionStatus.REPLICATION_REQUIRED,
            reasons=(
                "no tumour-cell survival result is recorded",
                "a normal-cell, invasion, coverage, or engagement result cannot "
                "establish biological dependency",
            ),
        )
    if not _replicated(survival):
        donors = len(_donors(survival))
        return PromotionDecision(
            candidate_id=candidate_id,
            level=EvidenceLevel.EXPERIMENTALLY_OBSERVED,
            decision=PromotionStatus.REPLICATION_REQUIRED,
            reasons=(
                "a tumour-cell survival result is recorded, but it is not "
                f"replicated across two donors with an independent site (donors={donors})",
                "one laboratory observation is a case, not a validated vulnerability",
            ),
        )

    missing: list[str] = []
    for measurement, minimum_donors in PACKAGE_REQUIREMENTS.items():
        candidates_for_class = by_measurement.get(measurement, [])
        if measurement is MeasurementClass.TISSUE_EXPOSURE:
            candidates_for_class = [
                result
                for result in candidates_for_class
                if result.compartment in TISSUE_COMPARTMENTS
            ]
        donor_count = len(_donors(candidates_for_class))
        if donor_count < minimum_donors:
            missing.append(
                f"{measurement.value}: {donor_count} donor(s), {minimum_donors} required"
            )

    if missing:
        return PromotionDecision(
            candidate_id=candidate_id,
            level=EvidenceLevel.INDEPENDENTLY_REPLICATED,
            decision=PromotionStatus.DELIVERY_EVIDENCE_REQUIRED,
            reasons=(
                "the dependency result is replicated across donors and sites",
                "the preclinical package is incomplete: " + "; ".join(missing),
            ),
        )

    return PromotionDecision(
        candidate_id=candidate_id,
        level=EvidenceLevel.INDEPENDENTLY_REPLICATED,
        decision=PromotionStatus.VALIDATED_PRECLINICAL_VULNERABILITY,
        reasons=(
            "dependency, engagement, tissue exposure, escape and normal-cell "
            "measurements meet the package requirements",
            "this is a preclinical finding, not clinical evidence",
        ),
    )


def promotion_summary(results: ExperimentalResults) -> dict[str, Any]:
    candidate_ids = sorted({result.candidate_id for result in results.results})
    decisions = [
        promote_candidate(candidate_id, results) for candidate_id in candidate_ids
    ]
    counts: dict[str, int] = {}
    for decision in decisions:
        key = decision.decision.value
        counts[key] = counts.get(key, 0) + 1
    return {
        "candidates_with_results": len(candidate_ids),
        "by_decision": dict(sorted(counts.items())),
        "clinical_use_authorised": sum(
            1 for decision in decisions if decision.clinical_use_authorised
        ),
        "decisions": [decision.to_record() for decision in decisions],
    }


def clinically_evaluated_is_reachable_from_lab_results() -> bool:
    """The laboratory interface never returns a clinical level."""

    return False


def unchallenged_assumptions() -> tuple[str, ...]:
    return (
        "A locked prediction is not a registered trial and does not prove quality.",
        "A measured result is not a clinical result, even when it is replicated.",
        "An organoid or slice response is not a patient response.",
        "A preclinical vulnerability is not a treatment and does not establish benefit.",
        "This module has no clinical decision, dose, schedule, regimen, or recommendation.",
    )
