"""Adapter from GlioTrace track tables to Danon invasion measurements.

GlioTrace is an ex vivo imaging and analysis framework for patient-derived
glioma cell culture xenograft (PDCX) brain slices. It detects and tracks cells,
classifies morphology at each time point, and estimates state transitions with a
covariate Hidden Markov model.

This adapter does not run GlioTrace and does not read images. It reads a CSV
export of the per-cell track table that GlioTrace produces, with at least the
columns ``cellID``, ``time`` and ``state_label``. It aggregates observations at
the donor and condition level and emits records for the Danon experimental
results interface.

Hard rules:

* A morphological state is not a genetic clone. This adapter never emits a clone
  identity or a genotype.
* One movie is not a biological replicate. At least two datasets per donor and
  condition are required before a record is emitted.
* A GlioTrace result is a preclinical measurement in a mouse-hosted ex vivo
  slice. It is not a patient measurement and not a clinical prediction.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

#: State labels emitted by the GlioTrace 6-class morphology network
#: (``SOFTMAX_COLUMNS`` in ``initalize_class/defaults.py``, repository commit
#: b8a18c3). The 2026 paper describes five morphological classes; the code lists
#: six. This adapter accepts the labels as emitted and does not resolve the
#: difference. A mismatch must be handled as a version issue, not guessed.
GLIOTRACE_STATES: tuple[str, ...] = (
    "Branching",
    "Diffuse translocation",
    "Crowded",
    "Locomotion",
    "Perivascular translocation",
    "Round",
)

#: The four named migration behaviours. ``Crowded`` is excluded from the
#: migration fraction because the paper's five-class description and the code's
#: six labels disagree about it. It is reported separately, never guessed into a
#: behaviour. ``Round`` is the low-motility class.
MIGRATION_BEHAVIOURS = frozenset(
    {"Branching", "Diffuse translocation", "Locomotion", "Perivascular translocation"}
)
LOW_MOTILITY_STATE = "Round"
UNRESOLVED_STATES = frozenset({"Crowded"})
REQUIRED_COLUMNS = frozenset({"cellID", "time", "state_label"})
RESULT_UNIT_FRACTION = "fraction_of_tracked_cells"
RESULT_UNIT_ENTROPY = "bits"
_SANITIZE = re.compile(r"[^a-z0-9_]+")
_SLUG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")


class GliotraceCondition(str, Enum):
    CONTROL = "control"
    TREATED = "treated"


class GliotraceError(ValueError):
    def __init__(self, problems: Iterable[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("GlioTrace input is invalid: " + "; ".join(self.problems))


@dataclass(frozen=True)
class GliotraceSummary:
    dataset_id: str
    model_id: str
    donor_id: str
    condition: GliotraceCondition
    n_cells: int
    n_observations: int
    n_timepoints: int
    state_fractions: dict[str, float]
    migration_fraction: float
    unresolved_fraction: float
    transition_entropy_bits: float
    n_transitions: int
    mean_speed: float | None
    source_columns: tuple[str, ...]

    def to_record(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "model_id": self.model_id,
            "donor_id": self.donor_id,
            "condition": self.condition.value,
            "n_cells": self.n_cells,
            "n_observations": self.n_observations,
            "n_timepoints": self.n_timepoints,
            "state_fractions": dict(sorted(self.state_fractions.items())),
            "migration_fraction": self.migration_fraction,
            "unresolved_fraction": self.unresolved_fraction,
            "transition_entropy_bits": self.transition_entropy_bits,
            "n_transitions": self.n_transitions,
            "mean_speed": self.mean_speed,
            "source_columns": list(self.source_columns),
        }


@dataclass(frozen=True)
class DonorContrast:
    donor_id: str
    model_id: str
    control: GliotraceSummary
    treated: GliotraceSummary
    control_datasets: int
    treated_datasets: int
    control_migration_fraction_mean: float
    treated_migration_fraction_mean: float
    control_entropy_bits_mean: float
    treated_entropy_bits_mean: float

    @property
    def replication_count(self) -> int:
        return min(self.control_datasets, self.treated_datasets)


def _read_rows(path: str | Path) -> tuple[list[dict[str, str]], tuple[str, ...]]:
    try:
        with Path(path).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = [dict(row) for row in reader]
            columns = tuple(reader.fieldnames or ())
    except FileNotFoundError as exc:
        raise GliotraceError([f"{path}: track table not found"]) from exc
    if not rows:
        raise GliotraceError([f"{path}: track table has no rows"])
    missing = REQUIRED_COLUMNS - set(columns)
    if missing:
        raise GliotraceError([f"{path}: missing required columns {sorted(missing)}"])
    return rows, columns


def _entropy(counts: Mapping[tuple[str, str], int]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    value = 0.0
    for count in counts.values():
        probability = count / total
        value -= probability * math.log2(probability)
    return value


def summarize_track_table(
    path: str | Path,
    *,
    dataset_id: str,
    model_id: str,
    donor_id: str,
    condition: GliotraceCondition | str,
) -> GliotraceSummary:
    """Summarize one exported GlioTrace track table for one dataset."""

    try:
        condition_value = GliotraceCondition(condition)
    except (TypeError, ValueError) as exc:
        raise GliotraceError([f"unknown condition {condition!r}"]) from exc

    rows, columns = _read_rows(path)
    problems: list[str] = []
    states: dict[str, int] = {state: 0 for state in GLIOTRACE_STATES}
    by_cell: dict[str, list[tuple[float, str]]] = {}
    times: set[float] = set()
    seen_cell_times: set[tuple[str, float]] = set()
    speeds: list[float] = []

    for index, row in enumerate(rows):
        cell = (row.get("cellID") or "").strip()
        exp = (row.get("exp") or "").strip()
        roi = (row.get("roi") or "").strip()
        cell_key = f"{exp}|{roi}|{cell}"
        state = (row.get("state_label") or "").strip()
        time_raw = (row.get("time") or "").strip()
        if not cell:
            problems.append(f"row {index + 2}: cellID is empty")
            continue
        if state not in states:
            problems.append(
                f"row {index + 2}: unknown state_label {state!r}; expected one of "
                f"{list(GLIOTRACE_STATES)}"
            )
            continue
        try:
            time_value = float(time_raw)
        except ValueError:
            problems.append(f"row {index + 2}: time {time_raw!r} is not a number")
            continue
        if not math.isfinite(time_value):
            problems.append(f"row {index + 2}: time must be finite")
            continue
        cell_time = (cell_key, time_value)
        if cell_time in seen_cell_times:
            problems.append(
                f"row {index + 2}: duplicate observation for cell {cell!r} at time {time_value}"
            )
            continue
        seen_cell_times.add(cell_time)
        states[state] += 1
        times.add(time_value)
        by_cell.setdefault(cell_key, []).append((time_value, state))
        speed_raw = (row.get("speed") or "").strip()
        if speed_raw:
            try:
                speed = float(speed_raw)
            except ValueError:
                problems.append(f"row {index + 2}: speed {speed_raw!r} is not a number")
            else:
                if math.isfinite(speed):
                    speeds.append(speed)

    if problems:
        raise GliotraceError(problems)
    if len(by_cell) < 10:
        raise GliotraceError(["fewer than ten tracked cells; refuse to summarize"])
    if len(times) < 2:
        raise GliotraceError(["fewer than two time points; no transition can be estimated"])

    transitions: dict[tuple[str, str], int] = {}
    for observations in by_cell.values():
        ordered = sorted(observations, key=lambda item: item[0])
        for (_, first), (_, second) in zip(ordered, ordered[1:]):
            transitions[(first, second)] = transitions.get((first, second), 0) + 1

    total_observations = sum(states.values())
    state_fractions = {
        state: count / total_observations for state, count in states.items()
    }
    migration_fraction = sum(
        count for state, count in states.items() if state in MIGRATION_BEHAVIOURS
    ) / total_observations
    unresolved_fraction = sum(
        count for state, count in states.items() if state in UNRESOLVED_STATES
    ) / total_observations

    return GliotraceSummary(
        dataset_id=dataset_id,
        model_id=model_id,
        donor_id=donor_id,
        condition=condition_value,
        n_cells=len(by_cell),
        n_observations=total_observations,
        n_timepoints=len(times),
        state_fractions=state_fractions,
        migration_fraction=migration_fraction,
        unresolved_fraction=unresolved_fraction,
        transition_entropy_bits=_entropy(transitions),
        n_transitions=sum(transitions.values()),
        mean_speed=(sum(speeds) / len(speeds)) if speeds else None,
        source_columns=columns,
    )


def donor_contrasts(summaries: Iterable[GliotraceSummary]) -> tuple[DonorContrast, ...]:
    """Pair control and treated datasets per donor. Fewer than two per arm refuses."""

    grouped: dict[str, dict[GliotraceCondition, list[GliotraceSummary]]] = {}
    for summary in summaries:
        grouped.setdefault(summary.donor_id, {}).setdefault(
            summary.condition, []
        ).append(summary)

    contrasts: list[DonorContrast] = []
    for donor_id, arms in sorted(grouped.items()):
        control = arms.get(GliotraceCondition.CONTROL, [])
        treated = arms.get(GliotraceCondition.TREATED, [])
        if len(control) < 2 or len(treated) < 2:
            raise GliotraceError(
                [
                    f"donor {donor_id}: at least two control and two treated datasets "
                    f"are required (control={len(control)}, treated={len(treated)})"
                ]
            )
        model_ids = {summary.model_id for summary in control + treated}
        if len(model_ids) != 1:
            raise GliotraceError(
                [f"donor {donor_id}: datasets must share one model_id, got {sorted(model_ids)}"]
            )

        def mean(values: Iterable[float]) -> float:
            items = list(values)
            return sum(items) / len(items)

        contrasts.append(
            DonorContrast(
                donor_id=donor_id,
                model_id=model_ids.pop(),
                control=control[0],
                treated=treated[0],
                control_datasets=len(control),
                treated_datasets=len(treated),
                control_migration_fraction_mean=mean(
                    item.migration_fraction for item in control
                ),
                treated_migration_fraction_mean=mean(
                    item.migration_fraction for item in treated
                ),
                control_entropy_bits_mean=mean(
                    item.transition_entropy_bits for item in control
                ),
                treated_entropy_bits_mean=mean(
                    item.transition_entropy_bits for item in treated
                ),
            )
        )
    if not contrasts:
        raise GliotraceError(["no donor has paired control and treated datasets"])
    return tuple(contrasts)


def _slug(value: str) -> str:
    cleaned = _SANITIZE.sub("_", value.lower()).strip("_")
    return cleaned or "unknown"


def to_result_records(
    contrasts: Iterable[DonorContrast],
    *,
    candidate_id: str,
    experiment_id: str,
    prediction_lock_sha256: str,
    measured_at: str,
    blinded_analysis: bool,
    independent_site: bool,
) -> tuple[dict[str, Any], ...]:
    """Emit Danon results records. They must still pass the results loader."""

    if not _SLUG_PATTERN.match(candidate_id):
        raise GliotraceError([f"candidate_id {candidate_id!r} must be a lowercase slug"])
    if not _SLUG_PATTERN.match(experiment_id):
        raise GliotraceError([f"experiment_id {experiment_id!r} must be a lowercase slug"])

    records: list[dict[str, Any]] = []
    for contrast in contrasts:
        base = f"gliotrace_{_slug(contrast.donor_id)}_{_slug(contrast.model_id)}"
        common = {
            "candidate_id": candidate_id,
            "experiment_id": experiment_id,
            "donor_id": contrast.donor_id,
            "assay_system": "ex_vivo_pdcx_slice",
            "replicate_count": contrast.replication_count,
            "batch_id": f"gliotrace:{contrast.donor_id}:{contrast.model_id}",
            "measured_at": measured_at,
            "origin": "measured_experiment",
            "blinded_analysis": blinded_analysis,
            "independent_site": independent_site,
            "prediction_lock_sha256": prediction_lock_sha256,
            "compartment": None,
            "not_a_clinical_result": True,
        }
        records.append(
            {
                "result_id": f"{base}_invasion",
                **common,
                "measurement": "invasion",
                "value": contrast.treated_migration_fraction_mean,
                "control_value": contrast.control_migration_fraction_mean,
                "unit": RESULT_UNIT_FRACTION,
                "notes": (
                    "GlioTrace ex vivo PDCX slice. Value is the fraction of tracked "
                    "cells in one of four named migration behaviours. Crowded is "
                    "excluded and reported separately. A morphology state is not a "
                    "genetic clone."
                ),
            }
        )
        records.append(
            {
                "result_id": f"{base}_transition",
                **common,
                "measurement": "state_transition",
                "value": contrast.treated_entropy_bits_mean,
                "control_value": contrast.control_entropy_bits_mean,
                "unit": RESULT_UNIT_ENTROPY,
                "notes": (
                    "GlioTrace ex vivo PDCX slice. Value is the Shannon entropy of "
                    "observed morphology-state transitions. It is not a mutation "
                    "rate, a clone count, or a clinical prediction."
                ),
            }
        )
    return tuple(records)


def unchallenged_assumptions() -> tuple[str, ...]:
    return (
        "GlioTrace measures morphology and movement in an ex vivo mouse-hosted slice.",
        "A morphological state is not a genetic clone and not a cell lineage.",
        "Six patient-derived models cannot establish clinical utility or efficacy.",
        "The slice lacks a human adaptive immune system and the human blood-brain barrier.",
        "A treatment effect on phenotype composition is not a survival benefit.",
        "This adapter never produces a clinical prediction or a treatment recommendation.",
    )
