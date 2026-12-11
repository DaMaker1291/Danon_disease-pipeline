"""Six-gate therapeutic discovery engine for adult-type glioblastoma.

A candidate is a *target plus a modality*, not a target alone: an excellent
target that no drug reaches is not a therapy. Each candidate carries six gate
assessments. A gate is ``PASSED``, ``FAILED`` or ``NOT_ASSESSED``; it is never a
numeric score. A gate can pass only on evidence of a declared kind, so tumour
expression alone cannot establish biological dependency.

The best decision this module can return is
``ADVANCE_TO_EXPERIMENTAL_VALIDATION``. It has no clinical decision, no dose, no
regimen, and no patient-specific output. The loader refuses a record that claims
clinical actionability or carries regimen content.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from danon.gbm.registry import EvidenceTier

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET_REGISTRY_PATH = REPO_ROOT / "GBM_TARGET_EVIDENCE_REGISTRY.json"
DEFAULT_SCHEMA_PATH = REPO_ROOT / "DELIVERY_ADJUSTED_TARGETABILITY_SCHEMA.json"
SCHEMA_VERSION = "1.0.0"
_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")

FORBIDDEN_KEYS = frozenset(
    {"dose", "dosing", "regimen", "schedule", "mg_per_m2", "prescription"}
)
ALLOWED_TOP_LEVEL = frozenset(
    {"schema_version", "indication", "status", "generated", "entries"}
)
ALLOWED_ENTRY_KEYS = frozenset(
    {
        "id",
        "target",
        "modality",
        "tier",
        "malignant_populations",
        "anatomical_regions",
        "longitudinal_persistence",
        "escape_mechanisms",
        "delivery",
        "normal_brain_expression",
        "experimental_validation_status",
        "gates",
        "clinical_actionability",
        "not_a_recommendation",
    }
)
ALLOWED_GATE_KEYS = frozenset({"status", "rationale", "evidence", "falsifier"})
ALLOWED_EVIDENCE_KEYS = frozenset({"kind", "reference"})
ALLOWED_DELIVERY_KEYS = frozenset(
    {
        "route",
        "payload_or_mechanism",
        "expected_tissue_exposure",
        "measured_target_engagement",
        "normal_tissue_exposure",
    }
)


class Gate(str, Enum):
    BIOLOGICAL_DEPENDENCY = "biological_dependency"
    CLONAL_COVERAGE = "clonal_coverage"
    SPATIAL_COVERAGE = "spatial_coverage"
    TARGET_ENGAGEMENT = "target_engagement"
    RESISTANCE_ESCAPE = "resistance_escape"
    SAFETY = "safety"


class GateStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_ASSESSED = "not_assessed"


class EvidenceKind(str, Enum):
    IN_TREE_MEASURED = "in_tree_measured"
    FUNCTIONAL_EXPERIMENT = "functional_experiment"
    CLINICAL_TRIAL = "clinical_trial"
    EXPRESSION_PROFILE = "expression_profile"
    SPATIAL_PROFILE = "spatial_profile"
    DELIVERY_MEASUREMENT = "delivery_measurement"
    LITERATURE = "literature"


#: Evidence kinds that can support a PASSED gate. Association alone never can.
GATE_EVIDENCE_REQUIREMENTS: dict[Gate, frozenset[EvidenceKind]] = {
    Gate.BIOLOGICAL_DEPENDENCY: frozenset({EvidenceKind.FUNCTIONAL_EXPERIMENT}),
    Gate.CLONAL_COVERAGE: frozenset(
        {
            EvidenceKind.EXPRESSION_PROFILE,
            EvidenceKind.SPATIAL_PROFILE,
            EvidenceKind.IN_TREE_MEASURED,
        }
    ),
    Gate.SPATIAL_COVERAGE: frozenset(
        {EvidenceKind.DELIVERY_MEASUREMENT, EvidenceKind.IN_TREE_MEASURED}
    ),
    Gate.TARGET_ENGAGEMENT: frozenset(
        {EvidenceKind.DELIVERY_MEASUREMENT, EvidenceKind.IN_TREE_MEASURED}
    ),
    Gate.RESISTANCE_ESCAPE: frozenset(
        {EvidenceKind.FUNCTIONAL_EXPERIMENT, EvidenceKind.CLINICAL_TRIAL}
    ),
    Gate.SAFETY: frozenset(
        {
            EvidenceKind.FUNCTIONAL_EXPERIMENT,
            EvidenceKind.CLINICAL_TRIAL,
            EvidenceKind.IN_TREE_MEASURED,
        }
    ),
}


class ExperimentalValidationStatus(str, Enum):
    NONE = "none"
    PLANNED = "planned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class Decision(str, Enum):
    """The only decisions this engine can make. None authorises clinical use."""

    HOLD_INSUFFICIENT_EVIDENCE = "hold_insufficient_evidence"
    REJECTED = "rejected"
    ADVANCE_TO_EXPERIMENTAL_VALIDATION = "advance_to_experimental_validation"


class DiscoveryError(ValueError):
    """A target record would permit an unsupported reading."""

    def __init__(self, problems: Iterable[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("GBM target registry is invalid: " + "; ".join(self.problems))


@dataclass(frozen=True)
class EvidenceRef:
    kind: EvidenceKind
    reference: str

    def to_record(self) -> dict[str, str]:
        return {"kind": self.kind.value, "reference": self.reference}


@dataclass(frozen=True)
class GateAssessment:
    gate: Gate
    status: GateStatus
    rationale: str
    evidence: tuple[EvidenceRef, ...]
    falsifier: str

    def supports_pass(self) -> bool:
        allowed = GATE_EVIDENCE_REQUIREMENTS[self.gate]
        return any(ref.kind in allowed for ref in self.evidence)

    def to_record(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "rationale": self.rationale,
            "evidence": [ref.to_record() for ref in self.evidence],
            "falsifier": self.falsifier,
        }


@dataclass(frozen=True)
class DeliveryProfile:
    """What the modality is, how it travels, and what exposure was measured."""

    route: str
    payload_or_mechanism: str
    expected_tissue_exposure: str
    measured_target_engagement: str
    normal_tissue_exposure: str

    def to_record(self) -> dict[str, str]:
        return {
            "route": self.route,
            "payload_or_mechanism": self.payload_or_mechanism,
            "expected_tissue_exposure": self.expected_tissue_exposure,
            "measured_target_engagement": self.measured_target_engagement,
            "normal_tissue_exposure": self.normal_tissue_exposure,
        }


@dataclass(frozen=True)
class TargetCandidate:
    id: str
    target: str
    modality: str
    delivery: DeliveryProfile
    normal_brain_expression: str
    tier: EvidenceTier
    malignant_populations: tuple[str, ...]
    anatomical_regions: tuple[str, ...]
    longitudinal_persistence: str
    escape_mechanisms: tuple[str, ...]
    gates: tuple[GateAssessment, ...]
    experimental_validation_status: ExperimentalValidationStatus = (
        ExperimentalValidationStatus.NONE
    )
    clinical_actionability: bool = False
    not_a_recommendation: bool = True

    def gate(self, gate: Gate) -> GateAssessment:
        for assessment in self.gates:
            if assessment.gate is gate:
                return assessment
        raise KeyError(gate)

    @property
    def gate_map(self) -> dict[Gate, GateAssessment]:
        return {assessment.gate: assessment for assessment in self.gates}

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "target": self.target,
            "modality": self.modality,
            "delivery": self.delivery.to_record(),
            "normal_brain_expression": self.normal_brain_expression,
            "experimental_validation_status": self.experimental_validation_status.value,
            "tier": self.tier.value,
            "malignant_populations": list(self.malignant_populations),
            "anatomical_regions": list(self.anatomical_regions),
            "longitudinal_persistence": self.longitudinal_persistence,
            "escape_mechanisms": list(self.escape_mechanisms),
            "gates": {
                assessment.gate.value: assessment.to_record()
                for assessment in self.gates
            },
            "clinical_actionability": self.clinical_actionability,
            "not_a_recommendation": self.not_a_recommendation,
        }


@dataclass(frozen=True)
class CandidateDecision:
    candidate_id: str
    decision: Decision
    reasons: tuple[str, ...]
    clinical_use_authorised: bool = False

    def to_record(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "decision": self.decision.value,
            "reasons": list(self.reasons),
            "clinical_use_authorised": self.clinical_use_authorised,
        }


@dataclass(frozen=True)
class TargetRegistry:
    schema_version: str
    indication: str
    status: str
    generated: str
    candidates: tuple[TargetCandidate, ...]

    def by_tier(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for candidate in self.candidates:
            counts[candidate.tier.value] = counts.get(candidate.tier.value, 0) + 1
        return dict(sorted(counts.items()))

    def decisions(self) -> tuple[CandidateDecision, ...]:
        return tuple(evaluate_candidate(candidate) for candidate in self.candidates)

    def by_decision(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for decision in self.decisions():
            key = decision.decision.value
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def summary(self) -> dict[str, Any]:
        return {
            "indication": self.indication,
            "status": self.status,
            "candidates": len(self.candidates),
            "by_tier": self.by_tier(),
            "by_decision": self.by_decision(),
            "actionable_entries": sum(
                1 for candidate in self.candidates if candidate.clinical_actionability
            ),
            "clinical_use_authorised": sum(
                1 for decision in self.decisions() if decision.clinical_use_authorised
            ),
            "gates_per_candidate": len(Gate),
        }


def evaluate_candidate(candidate: TargetCandidate) -> CandidateDecision:
    """Apply the six gates. FAILED rejects, NOT_ASSESSED holds, all PASSED advances."""

    gate_map = candidate.gate_map
    missing = [gate.value for gate in Gate if gate not in gate_map]
    if missing:
        raise DiscoveryError([f"{candidate.id}: missing gates {missing}"])

    failed = [
        gate.value
        for gate in Gate
        if gate_map[gate].status is GateStatus.FAILED
    ]
    unknown = [
        gate.value
        for gate in Gate
        if gate_map[gate].status is GateStatus.NOT_ASSESSED
    ]

    if failed:
        return CandidateDecision(
            candidate_id=candidate.id,
            decision=Decision.REJECTED,
            reasons=tuple(f"failed gate: {name}" for name in failed),
        )
    if unknown:
        return CandidateDecision(
            candidate_id=candidate.id,
            decision=Decision.HOLD_INSUFFICIENT_EVIDENCE,
            reasons=tuple(f"not assessed: {name}" for name in unknown),
        )

    unsupported = [
        gate.value
        for gate in Gate
        if not gate_map[gate].supports_pass()
    ]
    if unsupported:
        return CandidateDecision(
            candidate_id=candidate.id,
            decision=Decision.HOLD_INSUFFICIENT_EVIDENCE,
            reasons=tuple(
                f"passed without the required evidence kind: {name}"
                for name in unsupported
            ),
        )

    if candidate.gate(Gate.RESISTANCE_ESCAPE).status is GateStatus.PASSED and not candidate.escape_mechanisms:
        return CandidateDecision(
            candidate_id=candidate.id,
            decision=Decision.HOLD_INSUFFICIENT_EVIDENCE,
            reasons=("escape gate passed without a named escape mechanism",),
        )

    return CandidateDecision(
        candidate_id=candidate.id,
        decision=Decision.ADVANCE_TO_EXPERIMENTAL_VALIDATION,
        reasons=("all six gates passed on the required evidence kinds",),
    )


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


def _string_list(
    mapping: Mapping[str, Any], key: str, where: str, problems: list[str]
) -> tuple[str, ...]:
    value = mapping.get(key)
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item.strip() for item in value)
    ):
        problems.append(f"{where}: '{key}' must be a non-empty list of strings")
        return ()
    return tuple(item.strip() for item in value)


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


def _validate_evidence(
    raw: Any, where: str, problems: list[str]
) -> EvidenceRef | None:
    if not isinstance(raw, Mapping):
        problems.append(f"{where}: evidence item must be an object")
        return None
    unknown = set(raw) - ALLOWED_EVIDENCE_KEYS
    if unknown:
        problems.append(f"{where}: unknown evidence keys {sorted(unknown)}")
    kind_raw = raw.get("kind")
    try:
        kind = EvidenceKind(kind_raw)
    except (TypeError, ValueError):
        problems.append(f"{where}: unknown evidence kind {kind_raw!r}")
        return None
    reference = _text(raw, "reference", where, problems, minimum=6)
    if not reference:
        return None
    if kind is EvidenceKind.IN_TREE_MEASURED:
        target = (REPO_ROOT / reference).resolve()
        if not target.is_relative_to(REPO_ROOT):
            problems.append(f"{where}: in-tree reference must stay inside the repository")
        elif not target.is_file():
            problems.append(f"{where}: in-tree reference '{reference}' does not exist")
    return EvidenceRef(kind=kind, reference=reference)


def _validate_gate(
    gate: Gate, raw: Any, where: str, problems: list[str]
) -> GateAssessment | None:
    if not isinstance(raw, Mapping):
        problems.append(f"{where}: gate must be an object")
        return None
    unknown = set(raw) - ALLOWED_GATE_KEYS
    if unknown:
        problems.append(f"{where}: unknown gate keys {sorted(unknown)}")
    status_raw = raw.get("status")
    try:
        status = GateStatus(status_raw)
    except (TypeError, ValueError):
        problems.append(f"{where}: unknown status {status_raw!r}")
        return None
    rationale = _text(raw, "rationale", where, problems, minimum=20)
    falsifier = _text(raw, "falsifier", where, problems, minimum=20)
    evidence_raw = raw.get("evidence")
    if evidence_raw is None:
        evidence_raw = []
    if not isinstance(evidence_raw, list):
        problems.append(f"{where}: evidence must be a list")
        evidence_raw = []
    evidence = tuple(
        ref
        for index, item in enumerate(evidence_raw)
        if (ref := _validate_evidence(item, f"{where}.evidence[{index}]", problems))
        is not None
    )
    if status is GateStatus.PASSED:
        allowed = GATE_EVIDENCE_REQUIREMENTS[gate]
        if not any(ref.kind in allowed for ref in evidence):
            allowed_names = sorted(kind.value for kind in allowed)
            problems.append(
                f"{where}: passed without evidence of kind {allowed_names}; "
                "association is not dependency"
            )
    assessment = GateAssessment(
        gate=gate,
        status=status,
        rationale=rationale,
        evidence=evidence,
        falsifier=falsifier,
    )
    return assessment


def _validate_entry(
    raw: Any, index: int, seen_ids: set[str], problems: list[str]
) -> TargetCandidate | None:
    where = f"entries[{index}]"
    if not isinstance(raw, Mapping):
        problems.append(f"{where}: must be an object")
        return None

    entry_problems: list[str] = []
    unknown = set(raw) - ALLOWED_ENTRY_KEYS
    if unknown:
        entry_problems.append(f"{where}: unknown keys {sorted(unknown)}")
    forbidden = _forbidden_keys(raw)
    if forbidden:
        entry_problems.append(
            f"{where}: regimen content is not allowed: {forbidden}"
        )

    entry_id = _text(raw, "id", where, entry_problems)
    if entry_id and not _ID_PATTERN.match(entry_id):
        entry_problems.append(f"{where}: id '{entry_id}' is not a lowercase slug")
    if entry_id in seen_ids:
        entry_problems.append(f"{where}: duplicate id '{entry_id}'")

    target = _text(raw, "target", where, entry_problems, minimum=3)
    modality = _text(raw, "modality", where, entry_problems, minimum=3)
    persistence = _text(
        raw, "longitudinal_persistence", where, entry_problems, minimum=20
    )
    normal_brain = _text(
        raw, "normal_brain_expression", where, entry_problems, minimum=20
    )

    delivery_raw = raw.get("delivery")
    delivery: DeliveryProfile | None = None
    if not isinstance(delivery_raw, Mapping):
        entry_problems.append(f"{where}: delivery must be an object")
    else:
        unknown_delivery = set(delivery_raw) - ALLOWED_DELIVERY_KEYS
        if unknown_delivery:
            entry_problems.append(
                f"{where}.delivery: unknown keys {sorted(unknown_delivery)}"
            )
        delivery_where = f"{where}.delivery"
        delivery = DeliveryProfile(
            route=_text(delivery_raw, "route", delivery_where, entry_problems, minimum=6),
            payload_or_mechanism=_text(
                delivery_raw, "payload_or_mechanism", delivery_where, entry_problems, minimum=6
            ),
            expected_tissue_exposure=_text(
                delivery_raw,
                "expected_tissue_exposure",
                delivery_where,
                entry_problems,
                minimum=10,
            ),
            measured_target_engagement=_text(
                delivery_raw,
                "measured_target_engagement",
                delivery_where,
                entry_problems,
                minimum=10,
            ),
            normal_tissue_exposure=_text(
                delivery_raw,
                "normal_tissue_exposure",
                delivery_where,
                entry_problems,
                minimum=10,
            ),
        )

    validation_raw = raw.get("experimental_validation_status")
    try:
        validation_status = ExperimentalValidationStatus(validation_raw)
    except (TypeError, ValueError):
        entry_problems.append(
            f"{where}: unknown experimental_validation_status {validation_raw!r}"
        )
        validation_status = ExperimentalValidationStatus.NONE

    populations = _string_list(raw, "malignant_populations", where, entry_problems)
    regions = _string_list(raw, "anatomical_regions", where, entry_problems)
    escape = _string_list(raw, "escape_mechanisms", where, entry_problems)

    tier_raw = raw.get("tier")
    try:
        tier = EvidenceTier(tier_raw)
    except (TypeError, ValueError):
        entry_problems.append(f"{where}: unknown tier {tier_raw!r}")
        tier = None
    if tier is EvidenceTier.SYNTHETIC_MECHANISM:
        entry_problems.append(
            f"{where}: a synthetic mechanism cannot be a discovery target"
        )

    actionability = raw.get("clinical_actionability")
    if not isinstance(actionability, bool):
        entry_problems.append(f"{where}: clinical_actionability must be a boolean")
    elif actionability:
        entry_problems.append(
            f"{where}: clinical_actionability must be false; this registry never "
            "authorises treatment"
        )
    if raw.get("not_a_recommendation") is not True:
        entry_problems.append(f"{where}: not_a_recommendation must be true")

    gates_raw = raw.get("gates")
    gates: list[GateAssessment] = []
    if not isinstance(gates_raw, Mapping):
        entry_problems.append(f"{where}: gates must be an object")
    else:
        gate_keys = set(gates_raw)
        missing = sorted(gate.value for gate in Gate) 
        missing = [name for name in missing if name not in gate_keys]
        extra = sorted(gate_keys - {gate.value for gate in Gate})
        if missing:
            entry_problems.append(f"{where}: missing gates {missing}")
        if extra:
            entry_problems.append(f"{where}: unknown gates {extra}")
        for gate in Gate:
            gate_raw = gates_raw.get(gate.value)
            if gate_raw is None:
                continue
            assessment = _validate_gate(
                gate, gate_raw, f"{where}.gates.{gate.value}", entry_problems
            )
            if assessment is not None:
                gates.append(assessment)

    if gates and not any(assessment.evidence for assessment in gates):
        entry_problems.append(
            f"{where}: at least one cited source is required across the six gates"
        )

    if entry_problems:
        problems.extend(entry_problems)
        return None

    assert tier is not None and delivery is not None
    return TargetCandidate(
        id=entry_id,
        target=target,
        modality=modality,
        delivery=delivery,
        normal_brain_expression=normal_brain,
        tier=tier,
        malignant_populations=populations,
        anatomical_regions=regions,
        longitudinal_persistence=persistence,
        escape_mechanisms=escape,
        gates=tuple(gates),
        experimental_validation_status=validation_status,
    )


def load_target_registry(path: str | Path | None = None) -> TargetRegistry:
    """Load and validate the target registry. A bad entry raises, it is not skipped."""

    registry_path = (
        Path(path) if path is not None else DEFAULT_TARGET_REGISTRY_PATH
    )
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DiscoveryError([f"{registry_path}: registry not found"]) from exc
    except json.JSONDecodeError as exc:
        raise DiscoveryError([f"{registry_path}: invalid JSON: {exc}"]) from exc

    problems: list[str] = []
    if not isinstance(raw, Mapping):
        raise DiscoveryError([f"{registry_path}: top level must be an object"])

    unknown = set(raw) - ALLOWED_TOP_LEVEL
    if unknown:
        problems.append(f"top level: unknown keys {sorted(unknown)}")
    if raw.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version must be {SCHEMA_VERSION!r}")
    indication = _text(raw, "indication", "top level", problems, minimum=10)
    if indication and (
        "glioblastoma" not in indication.lower()
        or "idh-wildtype" not in indication.lower()
    ):
        problems.append("indication must name adult-type glioblastoma, IDH-wildtype")
    status = _text(raw, "status", "top level", problems, minimum=5)
    generated = _text(raw, "generated", "top level", problems, minimum=4)

    entries_raw = raw.get("entries")
    if not isinstance(entries_raw, list) or not entries_raw:
        problems.append("entries must be a non-empty list")
        entries_raw = []

    seen_ids: set[str] = set()
    candidates: list[TargetCandidate] = []
    for index, entry_raw in enumerate(entries_raw):
        candidate = _validate_entry(entry_raw, index, seen_ids, problems)
        if candidate is not None:
            seen_ids.add(candidate.id)
            candidates.append(candidate)

    if problems:
        raise DiscoveryError(problems)
    return TargetRegistry(
        schema_version=SCHEMA_VERSION,
        indication=indication,
        status=status,
        generated=generated,
        candidates=tuple(candidates),
    )


def target_registry_summary(path: str | Path | None = None) -> dict[str, Any]:
    return load_target_registry(path).summary()


def load_targetability_schema(path: str | Path | None = None) -> dict[str, Any]:
    """Read the JSON Schema of record. It documents the same rules the loader enforces."""

    schema_path = Path(path) if path is not None else DEFAULT_SCHEMA_PATH
    try:
        raw = json.loads(schema_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DiscoveryError([f"{schema_path}: schema not found"]) from exc
    except json.JSONDecodeError as exc:
        raise DiscoveryError([f"{schema_path}: invalid JSON: {exc}"]) from exc
    if not isinstance(raw, Mapping):
        raise DiscoveryError([f"{schema_path}: schema must be an object"])
    return dict(raw)


def unchallenged_assumptions() -> tuple[str, ...]:
    """What the six gates do not establish, regardless of a decision."""

    return (
        "A passed gate is an evidence judgement, not a measured treatment effect.",
        "Advancing to experimental validation is not a clinical recommendation.",
        "Target expression is not dependency; only a functional test can support dependency.",
        "No in-tree artifact measures human brain exposure, target engagement, or toxicity.",
        "A laboratory response is not a patient benefit and cannot establish durable remission.",
    )
