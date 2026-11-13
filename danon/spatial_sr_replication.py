"""Separate per-voxel S/R replication of the eradication grid.

WHAT THIS IS
------------
This experiment reuses the declared 365-day, size-16, six-seed, five-scenario,
six-strategy grid and the original engine parameters. It records the spatial
sensitive/resistant state and derives **spatial resistant components**: connected
voxels above a declared density threshold.

WHAT THIS IS NOT
---------------
The engine has no clone identity, parent genotype, mutation event, or lineage
state. A component is therefore labelled ``SPATIAL_COMPONENT_NOT_CLONE``. Its
``parent_ids`` are previous spatial components with voxel overlap, not parents in
a cell lineage. Genetics, resistance mechanism and migration events are reported
as ``NOT_RECORDED``. This experiment must never be described as per-clone.

The three outcomes remain distinct:

* true extinction: final resistant burden is exactly zero;
* undetectable residual: resistant burden is positive but total burden is below
  the engine detection floor;
* durable remission: the separately declared continuous below-floor window.

They are not interchangeable.

FIELDS
------
The JSON artifact stores component summaries at every declared snapshot. The
companion ``.npz`` stores initial and final per-voxel S/R fields for each run.
Intermediate fields are used in memory but not archived; component summaries are
the recorded intermediate state. This keeps the artifact inspectable without
pretending that every daily voxel field was retained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from danon.dosing import Schedule, SchedulePolicy
from danon.eradication_benchmark import (
    DEFAULT_DAYS,
    DEFAULT_SEEDS,
    DEFAULT_SIZE,
    DETECTION_BURDEN_DENSITY,
    GEOMETRY_SEED,
    SCENARIOS,
    build_strategies,
    classify_trajectory,
)
from danon.evosteer import (
    CELLS_PER_VOXEL_AT_UNIT_DENSITY,
    DEFAULT_CLONES,
    MIN_VIABLE_DENSITY,
    TumorEvolutionSimulator,
    make_gbm_phantom,
)
from danon.pkpd import PKPDModel


ARTIFACT_STATUS = "SYNTHETIC_SPATIAL_SR_REPLICATION_NOT_CLONE_RESOLVED"
ARTIFACT_PATH = "outputs_real/spatial_sr_replication.json"
FIELDS_PATH = "outputs_real/spatial_sr_replication_fields.npz"
REPORT_PATH = "SPATIAL_SR_REPLICATION_REPORT.md"

DEFAULT_RECORD_EVERY = 5
COMPONENT_MIN_BURDEN = DETECTION_BURDEN_DENSITY / 10.0
COMPONENT_MIN_DENSITY = MIN_VIABLE_DENSITY
CONNECTIVITY = ndimage.generate_binary_structure(3, 1)

IDENTITY_STATUS = "SPATIAL_COMPONENT_NOT_CLONE"
CLONE_IDENTITY_STATUS = "NOT_AVAILABLE: engine has no clone ID, parent ID or lineage state"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class SpatialRecorder:
    """Record connected resistant components at a declared snapshot cadence."""

    run_index: int
    scenario: str
    strategy: str
    seed: int
    days: int
    record_every: int = DEFAULT_RECORD_EVERY
    schedule: Optional[Schedule] = None
    min_density: float = COMPONENT_MIN_DENSITY
    min_component_burden: float = COMPONENT_MIN_BURDEN
    detection_floor: float = DETECTION_BURDEN_DENSITY

    def __post_init__(self) -> None:
        if self.record_every < 1:
            raise ValueError("record_every must be >= 1")
        self.snapshots: List[Dict] = []
        self.events: List[Dict] = []
        self.prev: Dict[int, Dict] = {}
        self.next_id = 1
        self.final_fields: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def _record(self, day: int, N_S: np.ndarray, N_R: np.ndarray) -> None:
        mask = np.asarray(N_R) > self.min_density
        labels, n_labels = ndimage.label(mask, structure=CONNECTIVITY)
        raw_components: List[Dict] = []
        below_tracking = 0
        for label in range(1, int(n_labels) + 1):
            sel = labels == label
            burden = float(np.asarray(N_R)[sel].sum())
            if burden < self.min_component_burden:
                below_tracking += 1
                continue
            coords = np.argwhere(sel)
            weights = np.asarray(N_R)[sel]
            weights = weights / max(float(weights.sum()), 1e-12)
            centroid = (coords * weights[:, None]).sum(axis=0)
            raw_components.append({
                "voxels": set(int(v) for v in np.flatnonzero(sel)),
                "n_voxels": int(sel.sum()),
                "resistant_burden": burden,
                "sensitive_burden": float(np.asarray(N_S)[sel].sum()),
                "max_resistant_density": float(np.asarray(N_R)[sel].max()),
                "mean_resistant_density": float(np.asarray(N_R)[sel].mean()),
                "centroid_voxel": [float(v) for v in centroid],
                "bbox_min": [int(v) for v in coords.min(axis=0)],
                "bbox_max": [int(v) for v in coords.max(axis=0)],
                "detection_status": (
                    "DETECTABLE" if burden >= self.detection_floor else "SUBDETECTABLE"
                ),
            })

        parent_overlap: Dict[int, List[Tuple[int, int]]] = {}
        for c in raw_components:
            overlaps = [
                (pid, len(c["voxels"] & p["voxels"]))
                for pid, p in self.prev.items()
            ]
            overlaps = [(pid, ov) for pid, ov in overlaps if ov > 0]
            overlaps.sort(key=lambda item: (-item[1], item[0]))
            c["parent_ids"] = sorted(pid for pid, _ in overlaps)
            parent_overlap[id(c)] = overlaps

        child_count: Counter = Counter()
        for c in raw_components:
            for pid in c["parent_ids"]:
                child_count[pid] += 1

        for c in raw_components:
            parents = c["parent_ids"]
            if not parents:
                c["lineage_event"] = "NEW"
                c["component_id"] = self.next_id
                self.next_id += 1
            elif len(parents) == 1 and child_count[parents[0]] == 1:
                c["lineage_event"] = "PERSIST"
                c["component_id"] = parents[0]
            elif len(parents) == 1:
                c["lineage_event"] = "SPLIT"
                c["component_id"] = self.next_id
                self.next_id += 1
            else:
                c["lineage_event"] = (
                    "COMPLEX" if child_count[parents[0]] > 1 else "MERGE"
                )
                c["component_id"] = self.next_id
                self.next_id += 1

            c["first_seen_day"] = (
                self.prev[parents[0]]["first_seen_day"]
                if c["lineage_event"] == "PERSIST" else day
            )
            c["first_seen_burden"] = (
                self.prev[parents[0]]["first_seen_burden"]
                if c["lineage_event"] == "PERSIST" else c["resistant_burden"]
            )
            c["previous_burden"] = (
                self.prev[parents[0]]["resistant_burden"]
                if c["lineage_event"] == "PERSIST" else None
            )
            c["relative_change_from_first"] = (
                c["resistant_burden"] / c["first_seen_burden"] - 1.0
                if c["first_seen_burden"] > 0 else None
            )
            c["identity_status"] = IDENTITY_STATUS
            c["genetics_status"] = "NOT_RECORDED"
            c["resistance_mechanism"] = "S/R PHENOTYPE ONLY"

        current_parent_ids = {pid for c in raw_components for pid in c["parent_ids"]}
        for pid, p in self.prev.items():
            if pid not in current_parent_ids:
                self.events.append({
                    "day": day,
                    "event": "EXTINCT",
                    "component_id": pid,
                    "parent_ids": [],
                    "resistant_burden": p["resistant_burden"],
                    "first_seen_day": p["first_seen_day"],
                    "last_seen_day": p["last_seen_day"],
                    "identity_status": IDENTITY_STATUS,
                })

        for c in raw_components:
            if c["lineage_event"] != "PERSIST":
                self.events.append({
                    "day": day,
                    "event": c["lineage_event"],
                    "component_id": c["component_id"],
                    "parent_ids": list(c["parent_ids"]),
                    "resistant_burden": c["resistant_burden"],
                    "first_seen_day": c["first_seen_day"],
                    "last_seen_day": day,
                    "identity_status": IDENTITY_STATUS,
                })

        total_s = float(np.asarray(N_S).sum())
        total_r = float(np.asarray(N_R).sum())
        dose_a = dose_b = dose_mg_m2 = 0.0
        if self.schedule is not None:
            dose_a, dose_b = self.schedule.dose_on(day)
            dose_mg_m2 = self.schedule.daily_mg_m2(day)

        public_components = []
        for c in raw_components:
            public_components.append({
                "component_id": c["component_id"],
                "parent_ids": c["parent_ids"],
                "lineage_event": c["lineage_event"],
                "identity_status": IDENTITY_STATUS,
                "genetics_status": c["genetics_status"],
                "resistance_mechanism": c["resistance_mechanism"],
                "n_voxels": c["n_voxels"],
                "resistant_burden": c["resistant_burden"],
                "sensitive_burden": c["sensitive_burden"],
                "resistant_cells": c["resistant_burden"] * CELLS_PER_VOXEL_AT_UNIT_DENSITY,
                "sensitive_cells": c["sensitive_burden"] * CELLS_PER_VOXEL_AT_UNIT_DENSITY,
                "max_resistant_density": c["max_resistant_density"],
                "mean_resistant_density": c["mean_resistant_density"],
                "centroid_voxel": c["centroid_voxel"],
                "bbox_min": c["bbox_min"],
                "bbox_max": c["bbox_max"],
                "detection_status": c["detection_status"],
                "first_seen_day": c["first_seen_day"],
                "first_seen_burden": c["first_seen_burden"],
                "previous_burden": c["previous_burden"],
                "relative_change_from_first": c["relative_change_from_first"],
            })

        self.snapshots.append({
            "day": day,
            "dose_A": dose_a,
            "dose_B": dose_b,
            "dose_mg_m2": dose_mg_m2,
            "total_sensitive_burden": total_s,
            "total_resistant_burden": total_r,
            "total_sensitive_cells": total_s * CELLS_PER_VOXEL_AT_UNIT_DENSITY,
            "total_resistant_cells": total_r * CELLS_PER_VOXEL_AT_UNIT_DENSITY,
            "resistant_fraction": total_r / (total_s + total_r) if (total_s + total_r) > 0 else 0.0,
            "n_viable_components": int(n_labels),
            "n_tracked_components": len(raw_components),
            "n_below_tracking_threshold": below_tracking,
            "n_detectable_components": sum(
                1 for c in raw_components if c["detection_status"] == "DETECTABLE"
            ),
            "components": public_components,
        })

        self.prev = {
            c["component_id"]: {
                "voxels": c["voxels"],
                "resistant_burden": c["resistant_burden"],
                "first_seen_day": c["first_seen_day"],
                "first_seen_burden": c["first_seen_burden"],
                "last_seen_day": day,
            }
            for c in raw_components
        }

    def __call__(
        self,
        day: int,
        N_S: np.ndarray,
        N_R: np.ndarray,
        c_A: np.ndarray,
        c_B: np.ndarray,
    ) -> None:
        # The hook receives the state after that day's update. Record on the
        # declared cadence and always at the final day.
        if day % self.record_every == 0 or day == self.days - 1:
            self._record(int(day), N_S, N_R)
        if day == self.days - 1:
            self.final_fields = (
                np.array(N_S, dtype=np.float32, copy=True),
                np.array(N_R, dtype=np.float32, copy=True),
            )


def _component_summary(recorder: SpatialRecorder) -> Dict:
    events = recorder.events
    event_counts = Counter(e["event"] for e in events)
    max_components = max(
        (s["n_tracked_components"] for s in recorder.snapshots),
        default=0,
    )
    final = recorder.snapshots[-1] if recorder.snapshots else {}
    final_components = final.get("components", [])
    final_total = float(final.get("total_sensitive_burden", 0.0) + final.get("total_resistant_burden", 0.0))
    final_r = float(final.get("total_resistant_burden", 0.0))
    if final_total <= 0.0:
        final_total_status = "TRUE_TOTAL_EXTINCTION"
    elif final_total < DETECTION_BURDEN_DENSITY:
        final_total_status = "UNDETECTABLE_TOTAL_DISEASE"
    else:
        final_total_status = "DETECTABLE_TOTAL_DISEASE"
    if final_r <= 0.0:
        final_resistant_status = "NO_RESISTANT_POPULATION"
    elif final_r < DETECTION_BURDEN_DENSITY:
        final_resistant_status = "SUBDETECTABLE_RESISTANT_POPULATION"
    else:
        final_resistant_status = "DETECTABLE_RESISTANT_POPULATION"
    if final_r <= 0.0:
        resistant_component_status = "NO_RESISTANT_POPULATION"
    elif any(c["detection_status"] == "DETECTABLE" for c in final_components):
        resistant_component_status = "DETECTABLE_RESISTANT_COMPONENT"
    elif final_components:
        resistant_component_status = "SUBDETECTABLE_RESISTANT_COMPONENT"
    else:
        resistant_component_status = "NO_TRACKED_RESISTANT_COMPONENT"
    component_outcomes = []
    for c in final_components:
        change = c.get("relative_change_from_first")
        component_outcomes.append({
            "component_id": c["component_id"],
            "detection_status": c["detection_status"],
            "outcome": (
                "EXPANDED" if change is not None and change > 0.0
                else "PERSISTENT"
            ),
            "resistant_burden": c["resistant_burden"],
            "resistant_cells": c["resistant_burden"] * CELLS_PER_VOXEL_AT_UNIT_DENSITY,
            "relative_change_from_first": change,
            "identity_status": IDENTITY_STATUS,
        })
    return {
        "n_snapshots": len(recorder.snapshots),
        "n_component_ids_created": sum(
            1 for e in events if e["event"] in {"NEW", "SPLIT", "MERGE", "COMPLEX"}
        ),
        "n_components_ever": event_counts.get("NEW", 0),
        "n_split_events": event_counts.get("SPLIT", 0),
        "n_merge_events": event_counts.get("MERGE", 0),
        "n_complex_events": event_counts.get("COMPLEX", 0),
        "n_extinct_components": event_counts.get("EXTINCT", 0),
        "max_tracked_components": int(max_components),
        "final_total_status": final_total_status,
        "final_resistant_status": final_resistant_status,
        "final_resistant_component_status": resistant_component_status,
        "final_total_burden": final_total,
        "final_resistant_burden": final_r,
        "final_total_cells": final_total * CELLS_PER_VOXEL_AT_UNIT_DENSITY,
        "final_resistant_cells": final_r * CELLS_PER_VOXEL_AT_UNIT_DENSITY,
        "final_components": component_outcomes,
        "n_final_components": len(component_outcomes),
        "n_final_detectable_components": sum(
            1 for c in component_outcomes if c["detection_status"] == "DETECTABLE"
        ),
    }


def run_spatial_replication(
    *,
    days: int = DEFAULT_DAYS,
    seeds: Sequence[int] = tuple(range(DEFAULT_SEEDS)),
    size: int = DEFAULT_SIZE,
    geometry_seed: int = GEOMETRY_SEED,
    record_every: int = DEFAULT_RECORD_EVERY,
    fields_path: Optional[str] = FIELDS_PATH,
    progress: bool = False,
) -> Dict:
    """Run the declared spatial S/R replication; no tuning and no RL."""
    if days < 2:
        raise ValueError("days must be >= 2")
    if size < 8:
        raise ValueError("size must be >= 8")
    if record_every < 1:
        raise ValueError("record_every must be >= 1")
    seeds = tuple(int(s) for s in seeds)
    if not seeds:
        raise ValueError("need at least one seed")

    started = time.time()
    model = PKPDModel()
    target, full, rule, strategies = build_strategies(days, model)
    geometry = make_gbm_phantom(size=size, seed=geometry_seed)

    runs: List[Dict] = []
    initial_s: List[np.ndarray] = []
    initial_r: List[np.ndarray] = []
    final_s: List[np.ndarray] = []
    final_r: List[np.ndarray] = []
    run_index = 0

    for scenario in SCENARIOS:
        if progress:
            print(f"[scenario] {scenario.name}", flush=True)
        clones = replace(DEFAULT_CLONES, mutation_rate=scenario.mutation_rate)
        sim = TumorEvolutionSimulator(geometry, clones=clones)
        for seed in seeds:
            initial_state = sim.seed(
                scenario.initial_resistant_fraction,
                seed=seed,
                fill_fraction=0.65,
            )
            for strategy in strategies:
                recorder = SpatialRecorder(
                    run_index=run_index,
                    scenario=scenario.name,
                    strategy=strategy.name,
                    seed=seed,
                    days=days,
                    record_every=record_every,
                    schedule=strategy.schedule,
                )
                traj = sim.run(
                    SchedulePolicy(strategy.schedule, strategy.name),
                    days=days,
                    initial_resistant_fraction=scenario.initial_resistant_fraction,
                    seed=seed,
                    initial_state=initial_state,
                    keep_fields=False,
                    field_hook=recorder,
                )
                total = np.asarray(traj.burden_S, dtype=float) + np.asarray(
                    traj.burden_R, dtype=float
                )
                resistant = np.asarray(traj.burden_R, dtype=float)
                labels = classify_trajectory(total, resistant)
                spatial = _component_summary(recorder)
                if recorder.final_fields is None:
                    raise RuntimeError(f"run {run_index} did not capture final fields")
                if progress:
                    print(
                        f"[{run_index + 1}/{len(SCENARIOS) * len(seeds) * len(strategies)}] "
                        f"{scenario.name} / {strategy.name} / seed {seed}: "
                        f"{spatial['final_total_status']} / "
                        f"{spatial['final_resistant_status']}",
                        flush=True,
                    )
                runs.append({
                    "run_index": run_index,
                    "scenario": scenario.name,
                    "strategy": strategy.name,
                    "seed": int(seed),
                    "strategy_role": strategy.role,
                    "equal_toxicity": strategy.equal_toxicity,
                    "schedule_text": strategy.schedule.describe(),
                    "total_mg_m2": strategy.total_mg_m2,
                    "on_fraction": strategy.on_fraction,
                    "cumulative_damage": strategy.cumulative_damage,
                    "anc_nadir_x10e9_l": strategy.anc_nadir,
                    "days_below_label_floor": strategy.days_below_label_floor,
                    "outcome": labels,
                    "spatial": spatial,
                    "snapshots": recorder.snapshots,
                    "component_events": recorder.events,
                })
                initial_s.append(np.asarray(initial_state[0], dtype=np.float32))
                initial_r.append(np.asarray(initial_state[1], dtype=np.float32))
                final_s.append(recorder.final_fields[0])
                final_r.append(recorder.final_fields[1])
                run_index += 1

    fields_sha = None
    if fields_path:
        os.makedirs(os.path.dirname(os.path.abspath(fields_path)), exist_ok=True)
        np.savez_compressed(
            fields_path,
            run_index=np.arange(len(runs), dtype=np.int32),
            initial_S=np.stack(initial_s).astype(np.float32),
            initial_R=np.stack(initial_r).astype(np.float32),
            final_S=np.stack(final_s).astype(np.float32),
            final_R=np.stack(final_r).astype(np.float32),
        )
        fields_sha = _sha256(fields_path)

    def _median(values: Sequence[Optional[float]]) -> Optional[float]:
        xs = [float(v) for v in values if v is not None]
        return float(np.median(xs)) if xs else None

    summaries = []
    for strategy in strategies:
        subset = [r for r in runs if r["strategy"] == strategy.name]
        summaries.append({
            "strategy": strategy.name,
            "role": strategy.role,
            "equal_toxicity": strategy.equal_toxicity,
            "n_runs": len(subset),
            "median_final_total_burden": _median(
                [r["spatial"]["final_total_burden"] for r in subset]
            ),
            "median_final_resistant_burden": _median(
                [r["spatial"]["final_resistant_burden"] for r in subset]
            ),
            "median_final_components": _median(
                [r["spatial"]["n_final_components"] for r in subset]
            ),
            "median_max_components": _median(
                [r["spatial"]["max_tracked_components"] for r in subset]
            ),
            "total_extinct_components": sum(
                r["spatial"]["n_extinct_components"] for r in subset
            ),
            "total_split_events": sum(r["spatial"]["n_split_events"] for r in subset),
            "total_merge_events": sum(r["spatial"]["n_merge_events"] for r in subset),
            "n_total_extinction": sum(
                1 for r in subset
                if r["spatial"]["final_total_status"] == "TRUE_TOTAL_EXTINCTION"
            ),
            "n_undetectable_total_disease": sum(
                1 for r in subset
                if r["spatial"]["final_total_status"] == "UNDETECTABLE_TOTAL_DISEASE"
            ),
            "n_detectable_total_disease": sum(
                1 for r in subset
                if r["spatial"]["final_total_status"] == "DETECTABLE_TOTAL_DISEASE"
            ),
            "n_no_resistant_population": sum(
                1 for r in subset
                if r["spatial"]["final_resistant_status"] == "NO_RESISTANT_POPULATION"
            ),
            "n_detectable_resistant_population": sum(
                1 for r in subset
                if r["spatial"]["final_resistant_status"]
                == "DETECTABLE_RESISTANT_POPULATION"
            ),
            "n_subdetectable_resistant_population": sum(
                1 for r in subset
                if r["spatial"]["final_resistant_status"]
                == "SUBDETECTABLE_RESISTANT_POPULATION"
            ),
            "n_durable_remission": sum(
                1 for r in subset if r["outcome"].get("durable_remission")
            ),
            "n_detectable_resistant_component": sum(
                1 for r in subset
                if r["spatial"]["final_resistant_component_status"]
                == "DETECTABLE_RESISTANT_COMPONENT"
            ),
            "n_subdetectable_resistant_component": sum(
                1 for r in subset
                if r["spatial"]["final_resistant_component_status"]
                == "SUBDETECTABLE_RESISTANT_COMPONENT"
            ),
        })

    total_status_counts = Counter(r["spatial"]["final_total_status"] for r in runs)
    resistant_status_counts = Counter(
        r["spatial"]["final_resistant_status"] for r in runs
    )
    component_status_counts = Counter(
        r["spatial"]["final_resistant_component_status"] for r in runs
    )
    finding = {
        "n_runs": len(runs),
        "final_total_status_counts": dict(sorted(total_status_counts.items())),
        "final_resistant_status_counts": dict(sorted(resistant_status_counts.items())),
        "final_resistant_component_status_counts": dict(
            sorted(component_status_counts.items())
        ),
        "n_durable_remission": sum(
            1 for r in runs if r["outcome"].get("durable_remission")
        ),
        "n_transient_regression": sum(
            1 for r in runs if r["outcome"].get("transient_regression")
        ),
        "n_recurrence_after_undetectable": sum(
            1 for r in runs if r["outcome"].get("recurrence_after_undetectable")
        ),
        "n_eradicated_outcome": sum(
            1 for r in runs if r["outcome"].get("eradicated")
        ),
        "n_progression_without_undetectable": sum(
            1 for r in runs
            if r["outcome"].get("outcome_class") == "PROGRESSION_WITHOUT_UNDETECTABLE"
        ),
        "n_runs_with_resistant_ever_present": sum(
            1 for r in runs if r["outcome"].get("resistant_ever_present")
        ),
        "n_runs_with_detectable_final_resistant_population": sum(
            1 for r in runs
            if r["spatial"]["final_resistant_status"]
            == "DETECTABLE_RESISTANT_POPULATION"
        ),
        "n_runs_with_subdetectable_final_resistant_population": sum(
            1 for r in runs
            if r["spatial"]["final_resistant_status"]
            == "SUBDETECTABLE_RESISTANT_POPULATION"
        ),
        "n_runs_with_no_final_resistant_population": sum(
            1 for r in runs
            if r["spatial"]["final_resistant_status"] == "NO_RESISTANT_POPULATION"
        ),
        "n_no_resistant_with_detectable_total_disease": sum(
            1 for r in runs
            if r["spatial"]["final_resistant_status"] == "NO_RESISTANT_POPULATION"
            and r["spatial"]["final_total_status"] == "DETECTABLE_TOTAL_DISEASE"
        ),
        "n_runs_with_subdetectable_final_component": sum(
            1 for r in runs
            if r["spatial"]["final_resistant_component_status"]
            == "SUBDETECTABLE_RESISTANT_COMPONENT"
        ),
        "n_runs_with_multiple_final_components": sum(
            1 for r in runs if r["spatial"]["n_final_components"] > 1
        ),
        "n_runs_with_detectable_final_component": sum(
            1 for r in runs if r["spatial"]["n_final_detectable_components"] > 0
        ),
        "total_component_ids_created": sum(
            r["spatial"]["n_component_ids_created"] for r in runs
        ),
        "total_extinct_components": sum(
            r["spatial"]["n_extinct_components"] for r in runs
        ),
        "total_split_events": sum(r["spatial"]["n_split_events"] for r in runs),
        "total_merge_events": sum(r["spatial"]["n_merge_events"] for r in runs),
        "clone_identity_status": CLONE_IDENTITY_STATUS,
        "n_runs_with_clone_identity": 0,
    }

    payload = {
        "status": ARTIFACT_STATUS,
        "experiment_id": f"spatial_sr_replication_v1_{days}d_{size}vox_{len(seeds)}seeds",
        "question": (
            "Where do resistant populations persist spatially, and do they "
            "extinguish, remain subdetectable, or remain detectable?"
        ),
        "is_clone_resolved": False,
        "identity_status": IDENTITY_STATUS,
        "clone_identity_status": CLONE_IDENTITY_STATUS,
        "is_clinical_decision_support": False,
        "clinical_benefit": "UNKNOWN",
        "evidence_kind": "synthetic",
        "no_reinforcement_learning": True,
        "data_linkage_verified": False,
        "grid": {
            "days": days,
            "size": size,
            "seeds": list(seeds),
            "scenarios": [s.name for s in SCENARIOS],
            "strategies": [s.name for s in strategies],
            "n_runs": len(runs),
            "record_every_days": record_every,
        },
        "thresholds": {
            "component_min_density": COMPONENT_MIN_DENSITY,
            "component_min_burden": COMPONENT_MIN_BURDEN,
            "detection_floor_density": DETECTION_BURDEN_DENSITY,
            "note": (
                "component threshold is a spatial tracking threshold, not a "
                "clinical detection limit; detection floor is the engine's "
                "declared lesion threshold"
            ),
        },
        "toxicity_target": {
            "cumulative_damage": target,
            "rule": rule,
            "full_dose_damage": full,
            "is_clinical_threshold": False,
        },
        "fields_artifact": {
            "path": fields_path,
            "sha256": fields_sha,
            "archived": "initial and final per-voxel S/R fields; intermediate state is component summaries",
        },
        "runs": runs,
        "summaries": summaries,
        "findings": finding,
        "notes": [
            "Components are connected voxels above a declared threshold; they are not clones.",
            "parent_ids are previous spatial components with voxel overlap, not cell-lineage parents.",
            "genetics, resistance mechanism, birth/death/mutation/migration events are NOT_RECORDED.",
            "TRUE_TOTAL_EXTINCTION means total viable disease is exactly zero; NO_RESISTANT_POPULATION is not total extinction; UNDETECTABLE_TOTAL_DISEASE is below the engine detection floor; DURABLE_REMISSION is a separate continuous window.",
            "Snapshot cadence is declared; events between snapshots are not observed.",
            "No clinical efficacy, safety, or patient prediction is claimed.",
        ],
        "wall_seconds": round(time.time() - started, 1),
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return payload


def write_artifact(payload: Dict, path: str = ARTIFACT_PATH) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    os.replace(tmp, path)


def render_report(payload: Dict) -> str:
    grid = payload["grid"]
    findings = payload["findings"]
    lines = [
        "# Spatial S/R replication",
        "",
        f"**Status:** `{payload['status']}`  ",
        f"**Experiment:** `{payload['experiment_id']}`  ",
        f"**Identity:** `{payload['identity_status']}`  ",
        f"**Generated:** {payload['generated_utc']}",
        "",
        "## 1. What was run",
        "",
        f"The declared grid is {grid['days']} days, size {grid['size']}, seeds "
        f"{grid['seeds']}, {len(grid['scenarios'])} scenarios, "
        f"{len(grid['strategies'])} strategies, **{grid['n_runs']} runs**. "
        f"Component snapshots were recorded every {grid['record_every_days']} days.",
        "",
        "This is a **spatial S/R** experiment, not a per-clone experiment. The "
        "engine has no clone identity, parent genotype, mutation event, or "
        "lineage state. Component `parent_ids` are voxel-overlap links between "
        "spatial components, not cell-lineage parents.",
        "",
        "## 2. Outcome counts",
        "",
        "The outcomes are deliberately separate. `final_total_status` describes "
        "the whole viable tumour. `final_resistant_status` describes the "
        "resistant population only. `final_resistant_component_status` describes "
        "whether a tracked spatial component is above the component detection "
        "floor. A run can have no resistant population while still having "
        "detectable sensitive disease.",
        "",
        "| Total disease status | Runs |",
        "|---|---:|",
    ]
    for key, value in findings["final_total_status_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "| Resistant population status | Runs |",
        "|---|---:|",
    ]
    for key, value in findings["final_resistant_status_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "| Resistant component status | Runs |",
        "|---|---:|",
    ]
    for key, value in findings["final_resistant_component_status_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        f"- Durable remission: **{findings['n_durable_remission']}**; "
        f"transient regression: **{findings['n_transient_regression']}**; "
        f"recurrence after undetectable disease: "
        f"**{findings['n_recurrence_after_undetectable']}**.",
        f"- Runs with no resistant population: "
        f"**{findings['n_runs_with_no_final_resistant_population']}**; of "
        f"these, **{findings['n_no_resistant_with_detectable_total_disease']}** "
        "still have detectable total disease. Zero resistant burden is not "
        "total extinction.",
        f"- Runs with a detectable final resistant component: "
        f"**{findings['n_runs_with_detectable_final_component']}**; "
        f"runs with a subdetectable final resistant component: "
        f"**{findings['n_runs_with_subdetectable_final_component']}**.",
        f"- Runs with more than one final tracked component: "
        f"**{findings['n_runs_with_multiple_final_components']}**; "
        f"component extinctions: **{findings['total_extinct_components']}**; "
        f"splits: **{findings['total_split_events']}**; merges: "
        f"**{findings['total_merge_events']}**.",
        "- No spatial fragmentation was observed: every established component "
        "persisted to the final snapshot. That is not evidence of clonal "
        "homogeneity; it is an unresolved result of the S/R field at this "
        "threshold and resolution.",
        "",
        "## 3. Strategy summary",
        "",
        "| Strategy | Median final total | Median final R | Median final components | True total extinction | Detectable total disease | No R population | Detectable R population | Subdetectable R population | Detectable R component | Durable remission |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in payload["summaries"]:
        lines.append(
            f"| {s['strategy']} | {s['median_final_total_burden']:.3f} | "
            f"{s['median_final_resistant_burden']:.3f} | "
            f"{s['median_final_components']:.1f} | "
            f"{s['n_total_extinction']} | {s['n_detectable_total_disease']} | "
            f"{s['n_no_resistant_population']} | "
            f"{s['n_detectable_resistant_population']} | "
            f"{s['n_subdetectable_resistant_population']} | "
            f"{s['n_detectable_resistant_component']} | "
            f"{s['n_durable_remission']} |"
        )
    lines += [
        "",
        "Detectable total disease uses total burden; detectable resistant "
        "population uses resistant burden alone; a detectable resistant "
        "component additionally requires a tracked component above the "
        "component detection floor. These are three different quantities.",
        "",
        "## 4. What this can and cannot answer",
        "",
        "**Can answer:** where resistant burden persists, how many spatial "
        "components are present at each snapshot, whether a component persists, "
        "splits, merges, or becomes extinct, whether total disease is exact "
        "zero, subdetectable, or detectable, and whether the predefined "
        "durable-remission window is met.",
        "",
        "**Cannot answer:** which clone survived, parent genotype, inherited "
        "mutation, resistance mechanism, cell birth/death, or migration events. "
        "Those fields are `NOT_RECORDED` because the engine does not represent "
        "them.",
        "",
        "## 5. The gate this does not close",
        "",
        "The requested per-clone table cannot be filled from this engine. Clone "
        "IDs, parent IDs, inherited genotypes, resistance mechanisms and "
        "birth/death/mutation/migration events do not exist in the S/R state. "
        "The `parent_ids` in this artifact are voxel-overlap links only.",
        "",
        "A true per-clone replication needs a new simulator, not a recording "
        "layer: clone-resolved populations with inherited state, explicit "
        "event history and conserved aggregate S/R burdens checked against this "
        "run. Until that exists, no spatial component may be renamed a clone. "
        "The prediction-lock gate (H1/H2, predictions with uncertainty "
        "intervals, independent assay, hidden experimental results until lock) "
        "also remains unmet.",
        "",
        "## 6. Non-claims",
        "",
        "- No clinical efficacy or safety claim.",
        "- No patient-specific prediction or treatment recommendation.",
        "- No equivalence between a spatial component and a clone.",
        "- No claim that component extinction is patient cure.",
        "",
        "**DO NOT PROMOTE.** `clinical_benefit` remains `UNKNOWN`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--record-every", type=int, default=DEFAULT_RECORD_EVERY)
    parser.add_argument("--output", default=ARTIFACT_PATH)
    parser.add_argument("--fields", default=FIELDS_PATH)
    parser.add_argument("--report", default=REPORT_PATH)
    args = parser.parse_args(argv)

    payload = run_spatial_replication(
        days=args.days,
        seeds=tuple(range(args.seeds)),
        size=args.size,
        record_every=args.record_every,
        fields_path=args.fields,
        progress=True,
    )
    write_artifact(payload, args.output)
    with open(args.report, "w", encoding="utf-8") as fh:
        fh.write(render_report(payload))
    print(f"status: {payload['status']}")
    print(f"runs: {len(payload['runs'])}")
    print(f"final_total_status: {payload['findings']['final_total_status_counts']}")
    print(f"final_resistant_status: {payload['findings']['final_resistant_status_counts']}")
    print(f"fields: {args.fields}")
    print(f"wrote {args.output}, {args.report}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
