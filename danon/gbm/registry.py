"""Evidence-ranked registry for GBM resistance and treatment hypotheses.

An entry is a *research hypothesis*, never a treatment recommendation. The
registry separates four kinds of statement that are often mixed in prose:

* established clinical practice or a clinical biomarker;
* established biology that is not yet an actionable target;
* an early-phase clinical observation, reported but not verified in this tree;
* a preclinical or synthetic mechanism.

The loader refuses an entry that claims clinical actionability, carries a
regimen key, lacks a falsifier or a required experiment, or cites an in-tree
artifact that does not exist. The tier is a string in the file, but the rules
that keep a hypothesis from being read as a treatment are executable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = REPO_ROOT / "GBM_RESISTANCE_REGISTRY.json"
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
        "title",
        "tier",
        "mechanism",
        "clinical_actionability",
        "evidence",
        "falsifier",
        "required_experiment",
        "prediction",
        "known_resistance",
        "delivery_limit",
        "uncertainty",
        "not_a_recommendation",
    }
)
ALLOWED_EVIDENCE_KEYS = frozenset(
    {"source", "verification_status", "source_artifact", "note"}
)


class EvidenceTier(str, Enum):
    ESTABLISHED_STANDARD_OF_CARE = "established_standard_of_care"
    ESTABLISHED_CLINICAL_BIOMARKER = "established_clinical_biomarker"
    ESTABLISHED_BIOLOGY = "established_biology"
    EARLY_PHASE_CLINICAL = "early_phase_clinical"
    PRECLINICAL_HYPOTHESIS = "preclinical_hypothesis"
    SYNTHETIC_MECHANISM = "synthetic_mechanism"


class VerificationStatus(str, Enum):
    IN_TREE_MEASURED = "in_tree_measured"
    CITED_NOT_VERIFIED_IN_TREE = "cited_not_verified_in_tree"
    REPORTED_NOT_VERIFIED_IN_TREE = "reported_not_verified_in_tree"
    NOT_APPLICABLE = "not_applicable"


class RegistryError(ValueError):
    """The registry file would permit an unsupported reading."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("GBM registry is invalid: " + "; ".join(self.problems))


@dataclass(frozen=True)
class Hypothesis:
    id: str
    title: str
    tier: EvidenceTier
    mechanism: str
    source: str
    verification_status: VerificationStatus
    source_artifact: str | None
    note: str | None
    falsifier: str
    required_experiment: str
    prediction: str
    known_resistance: tuple[str, ...]
    delivery_limit: str
    uncertainty: str
    not_a_recommendation: bool = True
    clinical_actionability: bool = False

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "tier": self.tier.value,
            "mechanism": self.mechanism,
            "clinical_actionability": self.clinical_actionability,
            "evidence": {
                "source": self.source,
                "verification_status": self.verification_status.value,
                "source_artifact": self.source_artifact,
                "note": self.note,
            },
            "falsifier": self.falsifier,
            "required_experiment": self.required_experiment,
            "prediction": self.prediction,
            "known_resistance": list(self.known_resistance),
            "delivery_limit": self.delivery_limit,
            "uncertainty": self.uncertainty,
            "not_a_recommendation": self.not_a_recommendation,
        }


@dataclass(frozen=True)
class GbmRegistry:
    schema_version: str
    indication: str
    status: str
    generated: str
    entries: tuple[Hypothesis, ...]

    def by_tier(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.entries:
            counts[entry.tier.value] = counts.get(entry.tier.value, 0) + 1
        return dict(sorted(counts.items()))

    def summary(self) -> dict[str, Any]:
        return {
            "indication": self.indication,
            "status": self.status,
            "entries": len(self.entries),
            "by_tier": self.by_tier(),
            "actionable_entries": sum(1 for entry in self.entries if entry.clinical_actionability),
            "with_falsifier": sum(1 for entry in self.entries if entry.falsifier),
            "with_required_experiment": sum(1 for entry in self.entries if entry.required_experiment),
        }

    def render_table(self) -> str:
        lines = [
            f"# {self.indication}",
            "",
            f"Status: {self.status}",
            "",
            "| id | tier | verification | uncertainty |",
            "| --- | --- | --- | --- |",
        ]
        for entry in self.entries:
            lines.append(
                f"| `{entry.id}` | {entry.tier.value} | "
                f"{entry.verification_status.value} | {entry.uncertainty} |"
            )
        return "\n".join(lines)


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
        problems.append(f"{where}: '{key}' must be a string of at least {minimum} characters")
        return ""
    return value.strip()


def _validate_entry(
    raw: Any,
    index: int,
    seen_ids: set[str],
    problems: list[str],
) -> Hypothesis | None:
    where = f"entries[{index}]"
    if not isinstance(raw, Mapping):
        problems.append(f"{where}: must be an object")
        return None

    entry_problems: list[str] = []
    unknown = set(raw) - ALLOWED_ENTRY_KEYS
    if unknown:
        entry_problems.append(f"{where}: unknown keys {sorted(unknown)}")
    forbidden = set(raw) & FORBIDDEN_KEYS
    if forbidden:
        entry_problems.append(
            f"{where}: regimen content is not allowed in the registry: {sorted(forbidden)}"
        )

    entry_id = _text(raw, "id", where, entry_problems)
    if entry_id and not _ID_PATTERN.match(entry_id):
        entry_problems.append(f"{where}: id '{entry_id}' is not a lowercase slug")
    if entry_id in seen_ids:
        entry_problems.append(f"{where}: duplicate id '{entry_id}'")

    title = _text(raw, "title", where, entry_problems, minimum=8)
    mechanism = _text(raw, "mechanism", where, entry_problems, minimum=20)
    falsifier = _text(raw, "falsifier", where, entry_problems, minimum=20)
    required_experiment = _text(raw, "required_experiment", where, entry_problems, minimum=15)
    prediction = _text(raw, "prediction", where, entry_problems, minimum=20)
    delivery_limit = _text(raw, "delivery_limit", where, entry_problems, minimum=10)

    uncertainty = raw.get("uncertainty")
    if uncertainty not in {"low", "moderate", "high"}:
        entry_problems.append(f"{where}: uncertainty must be low, moderate or high")

    actionability = raw.get("clinical_actionability")
    if not isinstance(actionability, bool):
        entry_problems.append(f"{where}: clinical_actionability must be a boolean")
    elif actionability:
        entry_problems.append(
            f"{where}: clinical_actionability must be false; a registry entry never authorises treatment"
        )

    if raw.get("not_a_recommendation") is not True:
        entry_problems.append(f"{where}: not_a_recommendation must be true")

    tier_raw = raw.get("tier")
    tier: EvidenceTier | None = None
    try:
        tier = EvidenceTier(tier_raw)
    except (TypeError, ValueError):
        entry_problems.append(f"{where}: unknown tier {tier_raw!r}")

    evidence = raw.get("evidence")
    source = ""
    verification: VerificationStatus | None = None
    artifact: str | None = None
    note: str | None = None
    if not isinstance(evidence, Mapping):
        entry_problems.append(f"{where}: evidence must be an object")
    else:
        unknown_evidence = set(evidence) - ALLOWED_EVIDENCE_KEYS
        if unknown_evidence:
            entry_problems.append(f"{where}.evidence: unknown keys {sorted(unknown_evidence)}")
        forbidden_evidence = set(evidence) & FORBIDDEN_KEYS
        if forbidden_evidence:
            entry_problems.append(
                f"{where}.evidence: regimen content is not allowed: {sorted(forbidden_evidence)}"
            )
        source = _text(evidence, "source", f"{where}.evidence", entry_problems, minimum=8)
        verification_raw = evidence.get("verification_status")
        try:
            verification = VerificationStatus(verification_raw)
        except (TypeError, ValueError):
            entry_problems.append(
                f"{where}.evidence: unknown verification_status {verification_raw!r}"
            )
        artifact_raw = evidence.get("source_artifact")
        if artifact_raw is not None and not isinstance(artifact_raw, str):
            entry_problems.append(f"{where}.evidence: source_artifact must be a string or null")
        elif isinstance(artifact_raw, str):
            artifact = artifact_raw.strip()
            target = (REPO_ROOT / artifact).resolve()
            if not target.is_relative_to(REPO_ROOT):
                entry_problems.append(f"{where}.evidence: source_artifact must stay inside the repository")
            elif not target.is_file():
                entry_problems.append(
                    f"{where}.evidence: source_artifact '{artifact}' does not exist in this tree"
                )
        note_raw = evidence.get("note")
        if note_raw is not None and not isinstance(note_raw, str):
            entry_problems.append(f"{where}.evidence: note must be a string or null")
        elif isinstance(note_raw, str):
            note = note_raw.strip() or None

    if tier is EvidenceTier.SYNTHETIC_MECHANISM:
        if verification is not VerificationStatus.IN_TREE_MEASURED:
            entry_problems.append(
                f"{where}: a synthetic mechanism must be in_tree_measured, not {verification}"
            )
        if not artifact:
            entry_problems.append(
                f"{where}: a synthetic mechanism needs a source_artifact that exists in this tree"
            )
    if tier is EvidenceTier.EARLY_PHASE_CLINICAL and verification not in {
        VerificationStatus.REPORTED_NOT_VERIFIED_IN_TREE,
        VerificationStatus.CITED_NOT_VERIFIED_IN_TREE,
    }:
        entry_problems.append(
            f"{where}: an early-phase observation must be reported or cited, not verified in this tree"
        )
    if verification is VerificationStatus.IN_TREE_MEASURED and tier is not EvidenceTier.SYNTHETIC_MECHANISM:
        entry_problems.append(
            f"{where}: only a synthetic-mechanism entry may claim in-tree measurement"
        )

    known_resistance = raw.get("known_resistance")
    if not isinstance(known_resistance, list) or not all(
        isinstance(item, str) and item.strip() for item in known_resistance
    ):
        entry_problems.append(f"{where}: known_resistance must be a list of non-empty strings")

    if entry_problems:
        problems.extend(entry_problems)
        return None

    assert tier is not None and verification is not None
    return Hypothesis(
        id=entry_id,
        title=title,
        tier=tier,
        mechanism=mechanism,
        source=source,
        verification_status=verification,
        source_artifact=artifact,
        note=note,
        falsifier=falsifier,
        required_experiment=required_experiment,
        prediction=prediction,
        known_resistance=tuple(item.strip() for item in known_resistance),
        delivery_limit=delivery_limit,
        uncertainty=str(uncertainty),
    )


def load_registry(path: str | Path | None = None) -> GbmRegistry:
    """Load and validate the registry. A bad entry raises, it is not skipped."""

    registry_path = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RegistryError([f"{registry_path}: registry not found"]) from exc
    except json.JSONDecodeError as exc:
        raise RegistryError([f"{registry_path}: invalid JSON: {exc}"]) from exc

    problems: list[str] = []
    if not isinstance(raw, Mapping):
        raise RegistryError([f"{registry_path}: top level must be an object"])

    unknown = set(raw) - ALLOWED_TOP_LEVEL
    if unknown:
        problems.append(f"top level: unknown keys {sorted(unknown)}")
    if raw.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version must be {SCHEMA_VERSION!r}")
    indication = _text(raw, "indication", "top level", problems, minimum=10)
    if indication and (
        "glioblastoma" not in indication.lower() or "idh-wildtype" not in indication.lower()
    ):
        problems.append("indication must name adult-type glioblastoma, IDH-wildtype")
    status = _text(raw, "status", "top level", problems, minimum=5)
    generated = _text(raw, "generated", "top level", problems, minimum=4)

    entries_raw = raw.get("entries")
    if not isinstance(entries_raw, list) or not entries_raw:
        problems.append("entries must be a non-empty list")
        entries_raw = []

    seen_ids: set[str] = set()
    entries: list[Hypothesis] = []
    for index, entry_raw in enumerate(entries_raw):
        entry = _validate_entry(entry_raw, index, seen_ids, problems)
        if entry is not None:
            seen_ids.add(entry.id)
            entries.append(entry)

    if problems:
        raise RegistryError(problems)
    return GbmRegistry(
        schema_version=SCHEMA_VERSION,
        indication=indication,
        status=status,
        generated=generated,
        entries=tuple(entries),
    )


def registry_summary(path: str | Path | None = None) -> dict[str, Any]:
    return load_registry(path).summary()


def render_registry_table(path: str | Path | None = None) -> str:
    return load_registry(path).render_table()


def unchallenged_assumptions() -> tuple[str, ...]:
    """What this registry does not establish, regardless of tier."""

    return (
        "A tier is an evidence label, not a treatment effect estimate.",
        "A reported phase 2 result is not an approved therapy and is not replicated here.",
        "A mechanism being present does not make it a target, and a target does not make a drug.",
        "No entry recommends a dose, schedule, regimen, or patient-specific combination; "
        "an evidence note may cite a dose that a published trial reported.",
    )
