# Project Danon — Clone Event Schema

**Status:** SPECIFICATION ONLY — no event store implementation  
**Schema version:** `danon.clone-event/1.0.0-spec`  
**Decision:** `DO NOT PROMOTE`

This document defines the canonical event ledger for the clone-resolved engine
specified in `CLONE_RESOLVED_MODEL_SPEC.md`. It is a schema, not evidence that any
biological event occurred.

The ledger must make every population transfer auditable. It must not allow a
clone, mutation, migration or extinction to appear without a corresponding
accounting entry.

---

## 1. Storage format

The canonical interchange format is **JSON Lines** (`.jsonl`): one complete event
object per line. A run has:

- an immutable run manifest;
- a JSON Lines event ledger;
- periodic clone snapshots;
- a final reconciliation record.

Recommended run layout:

```text
runs/<run_id>/
  manifest.json
  events.jsonl
  snapshots/
    day-00000.jsonl
    day-00005.jsonl
    ...
  reconciliation.json
  checksums.sha256
```

Events are append-only. A correction is a new event, never an edit of an old
event.

---

## 2. Event envelope

Every event has the following required fields.

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `schema_version` | string | yes | `danon.clone-event/1.0.0-spec` |
| `event_id` | string | yes | Stable unique ID within the run |
| `run_id` | string | yes | Simulation run identifier |
| `simulation_day` | integer | yes | Day index, starting at 0 |
| `event_type` | string | yes | One of the declared event types |
| `evidence_status` | string | yes | Provenance class, see below |
| `model_version` | string | yes | Model/spec version that produced the event |
| `clone_id` | string or null | conditional | Principal clone |
| `parent_clone_id` | string or null | conditional | Parent for creation events |
| `genotype_id` | string or null | conditional | Declared genotype state |
| `lineage_id` | string or null | conditional | Root ancestor |
| `origin_voxel` | `[int,int,int]` or null | conditional | Spatial origin |
| `destination_voxel` | `[int,int,int]` or null | conditional | Destination for migration |
| `phenotype_from` | string or null | conditional | State before transition |
| `phenotype_to` | string or null | conditional | State after transition |
| `density_delta` | number | yes | Signed density change; see sign convention |
| `absolute_cells_delta` | number | yes | `density_delta * 4.93e6` |
| `treatment` | object or null | conditional | Exposure context |
| `rng` | object or null | conditional | Reproducibility reference |
| `causal_parent_event_ids` | array of strings | no | Events that caused this one |
| `notes` | string | no | Human-readable clarification |

A null is permitted only where the event type does not require the field. A
missing required field is a schema error.

### 2.1 Sign convention

`density_delta` is signed from the perspective of the principal clone and
phenotype:

- positive: principal clone/state gains density;
- negative: principal clone/state loses density.

For a transfer, the ledger contains **paired entries** or a single transfer
object with both sides. The preferred representation is a single
`TRANSFER`-family event with explicit `from` and `to` sub-objects; the flat
envelope above is retained for indexing.

### 2.2 Evidence status

Every event must declare one of:

| Value | Meaning |
|---|---|
| `BASELINE_DECOMPOSITION` | Allocation of an existing aggregate engine update; no new biology |
| `SYNTHETIC_EXTENSION` | Mode B declared assumption; not measured |
| `OBSERVED` | Imported experimental observation; requires provenance |
| `NUMERICAL_CORRECTION` | Clipping, floor or boundary correction; not biology |
| `NOT_RECORDED` | Field not available in the current engine |

No event may be labelled `OBSERVED` without a source record and governance
reference.

---

## 3. Event types

### 3.1 `RUN_INITIALIZED`

Creates the run manifest and initial population. Required extra fields:

- `initial_S_density`;
- `initial_R_density`;
- `geometry_id`;
- `seed`;
- `parameter_set_id`;
- `scenario_id`;
- `schedule_id`.

### 3.2 `CLONE_SEEDED`

Creates a seeded computational clone. Required extra fields:

- `clone_id`;
- `parent_clone_id` (null for a root seed);
- `genotype_id`;
- `lineage_id`;
- `origin_voxel`;
- `density_delta` (positive);
- `phenotype_to` (`S` or `R`);
- `evidence_status` (`BASELINE_DECOMPOSITION` or `SYNTHETIC_EXTENSION`).

A seeded resistant patch is not evidence of a pre-existing biological clone.

### 3.3 `BIRTH`

A clone gains density through division/growth.

Required:

- `clone_id`;
- `origin_voxel`;
- `phenotype_to`;
- `density_delta > 0`;
- `birth_count` or `division_count` if the model exposes discrete events;
- `treatment`;
- `rng`.

In Mode A, `BIRTH` is a partition of aggregate growth, not an independently
simulated division.

### 3.4 `DEATH`

A clone loses density through death, drug kill, immune kill or other removal.

Required:

- `clone_id`;
- `origin_voxel`;
- `phenotype_from`;
- `density_delta < 0`;
- `death_cause` (`DRUG`, `IMMUNE`, `COMPETITION`, `OTHER`, `NOT_RECORDED`);
- `treatment`;
- `rng`.

### 3.5 `MUTATION`

A parent clone transfers density to a new child clone with an inherited genotype
plus a declared alteration.

Required:

- `parent_clone_id`;
- `clone_id` (child, new);
- `genotype_id` (child);
- `parent_genotype_id`;
- `lineage_id`;
- `origin_voxel`;
- `phenotype_from` (typically `S`);
- `phenotype_to` (typically `R`);
- `density_delta` on the child (positive) and paired parent loss;
- `mutation_id`;
- `inherited_mutations`;
- `new_mutations`;
- `rng`.

**Accounting rule:** the child gain must equal the parent loss. The mutation is a
transfer, not a birth. If the parent cannot supply the full amount, the excess is
a `NUMERICAL_CORRECTION`, not a mutation gain.

**Evidence rule:** in Mode A, this event is `BASELINE_DECOMPOSITION`; the
biological mechanism is `NOT_REPRESENTED`. In Mode B, it is
`SYNTHETIC_EXTENSION` unless the rate and effect come from an external measured
source.

### 3.6 `PHENOTYPE_TRANSITION`

A clone changes phenotype without necessarily changing genetic identity.

Required:

- `clone_id`;
- `origin_voxel`;
- `phenotype_from`;
- `phenotype_to`;
- `density_delta` paired across the two states;
- `transition_id`;
- `reversible` (boolean);
- `rng`;
- `evidence_status`.

The sum over phenotypes for that clone and voxel must be unchanged by the
transfer.

### 3.7 `MIGRATION`

A clone transfers density between voxels.

Required:

- `clone_id`;
- `phenotype_from` and `phenotype_to` (usually equal);
- `origin_voxel`;
- `destination_voxel`;
- `density_delta`;
- paired origin loss and destination gain;
- `migration_id`;
- `rng`;
- `boundary_condition` (`ZERO_FLUX` or `DECLARED_LOSS`).

Global migration must sum to zero. Boundary loss must be a separate
`BOUNDARY_LOSS` event.

### 3.8 `EXTINCTION`

A tracked clone or clone-state has reached zero viable density.

Required:

- `clone_id`;
- `origin_voxel`;
- `phenotype_from`;
- `density_delta` (negative of the last viable amount);
- `extinction_kind` (`TRUE_ZERO`, `BELOW_FLOOR`, `NOT_OBSERVED`);
- `last_positive_day`;
- `notes`.

`BELOW_FLOOR` is not the same as `TRUE_ZERO`; `NOT_OBSERVED` means the experiment
ended before extinction could be observed.

### 3.9 `NUMERICAL_CORRECTION`

A clipping, extinction-floor or boundary correction that changes density without
a biological event.

Required:

- `clone_id` or `null` for aggregate correction;
- `origin_voxel`;
- `phenotype_from`;
- `density_delta`;
- `correction_kind` (`CLIP_NEGATIVE`, `EXTINCTION_FLOOR`, `BOUNDARY_LOSS`,
  `OVERDRAW_MUTATION`);
- `source_update`;
- `notes`.

This event is mandatory whenever a correction occurs. It may not be disabled by
a logging flag.

### 3.10 `TREATMENT_EXPOSURE`

Records a treatment interval or exposure change for a clone/voxel.

Required:

- `clone_id`;
- `origin_voxel`;
- `schedule_id`;
- `dose_A`, `dose_B` in `[0,1]`;
- `concentration_A`, `concentration_B`;
- `cumulative_dose_A`, `cumulative_dose_B`;
- `start_day`, `end_day`;
- `treatment_context`.

Exposure is a context, not evidence of effect. A kill event must still be
recorded.

### 3.11 `SNAPSHOT`

A periodic state record, not a population event. Required:

- `snapshot_day`;
- `clone_states` (or a pointer to a snapshot file);
- `aggregate_S`, `aggregate_R`;
- `clone_sum_S`, `clone_sum_R`;
- `reconciliation_residual`;
- `checksum`.

### 3.12 `RUN_FINALIZED`

Closes the ledger. Required:

- `final_day`;
- `final_aggregate_S`, `final_aggregate_R`;
- `final_clone_sum_S`, `final_clone_sum_R`;
- `total_events`;
- `conservation_status` (`PASS` or `FAIL`);
- `failure_reasons`;
- `artifact_checksums`.

A run with a failed conservation gate may still be written, but must be marked
`FAIL` and excluded from promotion.

---

## 4. Transfer object

For transfer events (`MUTATION`, `PHENOTYPE_TRANSITION`, `MIGRATION`), use an
explicit paired representation:

```json
{
  "schema_version": "danon.clone-event/1.0.0-spec",
  "event_id": "evt-00000123",
  "run_id": "run-...",
  "simulation_day": 42,
  "event_type": "MUTATION",
  "evidence_status": "BASELINE_DECOMPOSITION",
  "model_version": "clone-mode-a/0.1.0",
  "mutation_id": "mut-0007",
  "from": {
    "clone_id": "clone-0001",
    "parent_clone_id": null,
    "genotype_id": "gen-0001",
    "lineage_id": "lin-0001",
    "voxel": [4, 7, 9],
    "phenotype": "S",
    "density_delta": -0.0125,
    "absolute_cells_delta": -61625.0
  },
  "to": {
    "clone_id": "clone-0002",
    "parent_clone_id": "clone-0001",
    "genotype_id": "gen-0002",
    "lineage_id": "lin-0001",
    "voxel": [4, 7, 9],
    "phenotype": "R",
    "density_delta": 0.0125,
    "absolute_cells_delta": 61625.0
  },
  "inherited_mutations": [],
  "new_mutations": ["synthetic-locus-0007"],
  "treatment": {
    "schedule_id": "standard-5-28",
    "dose_A": 1.0,
    "dose_B": 0.0,
    "concentration_A": 0.41,
    "concentration_B": 0.0
  },
  "rng": {
    "seed": 3,
    "stream": "mutation",
    "draw_index": 42
  },
  "causal_parent_event_ids": [],
  "notes": "Mode A partition of aggregate new_R; mechanism NOT_REPRESENTED."
}
```

The paired object is preferred over two unrelated flat records because it makes
the transfer identity explicit.

---

## 5. Migration example

```json
{
  "schema_version": "danon.clone-event/1.0.0-spec",
  "event_id": "evt-00000200",
  "run_id": "run-...",
  "simulation_day": 42,
  "event_type": "MIGRATION",
  "evidence_status": "BASELINE_DECOMPOSITION",
  "model_version": "clone-mode-a/0.1.0",
  "migration_id": "mig-0042-001",
  "from": {
    "clone_id": "clone-0002",
    "voxel": [4, 7, 9],
    "phenotype": "R",
    "density_delta": -0.0031,
    "absolute_cells_delta": -15283.0
  },
  "to": {
    "clone_id": "clone-0002",
    "voxel": [5, 7, 9],
    "phenotype": "R",
    "density_delta": 0.0031,
    "absolute_cells_delta": 15283.0
  },
  "boundary_condition": "ZERO_FLUX",
  "rng": {
    "seed": 3,
    "stream": "migration",
    "draw_index": 42
  },
  "causal_parent_event_ids": [],
  "notes": "Paired migration transfer; global sum must be zero."
}
```

---

## 6. Numerical correction example

```json
{
  "schema_version": "danon.clone-event/1.0.0-spec",
  "event_id": "evt-00000301",
  "run_id": "run-...",
  "simulation_day": 42,
  "event_type": "NUMERICAL_CORRECTION",
  "evidence_status": "NUMERICAL_CORRECTION",
  "model_version": "clone-mode-a/0.1.0",
  "clone_id": "clone-0002",
  "origin_voxel": [4, 7, 9],
  "phenotype_from": "R",
  "density_delta": -0.0004,
  "absolute_cells_delta": -1972.0,
  "correction_kind": "EXTINCTION_FLOOR",
  "source_update": "end_of_day_floor",
  "notes": "Density below MIN_VIABLE_DENSITY zeroed; not a biological death."
}
```

---

## 7. Invariants

The ledger validator must enforce all of the following.

### 7.1 Identity

1. `event_id` is unique within a run.
2. `clone_id` is unique and stable.
3. A child clone's `parent_clone_id` exists before the child's creation event, or
   is null for a root seed.
4. `lineage_id` is the root ancestor and never changes.
5. A clone that becomes extinct keeps its ID and cannot be reused.

### 7.2 Cell accounting

6. No live density is negative.
7. `density_delta` and `absolute_cells_delta` have the same sign and the declared
   conversion factor.
8. Mutation child gain equals parent loss for the same mutation and voxel.
9. Phenotype transition losses equal gains across the two states.
10. Migration origin loss equals destination gain, and global migration sums to
    zero.
11. Extinction events remove no more density than the clone holds.
12. Numerical corrections are explicit and never hidden in a growth or death
    event.

### 7.3 Temporal order

13. `simulation_day` is an integer and is non-decreasing within a run.
14. An event cannot cause a child to exist before its creation event.
15. A treatment exposure interval cannot kill cells before its start day.
16. A final snapshot cannot precede the last event.

### 7.4 Reconciliation

17. At every snapshot:

```text
sum_i N_{i,v,S} = aggregate_S_v
sum_i N_{i,v,R} = aggregate_R_v
```

within the tolerance frozen in `AGGREGATE_CONSERVATION_PROTOCOL.md`.

18. The daily global identity holds:

```text
N_total(t+1) = N_total(t) + B_total - D_total - X_total - C_total
```

with mutation/phenotype/migration transfers cancelled.

19. The sum of ledger events between snapshots equals the observed change in
    clone state.

### 7.5 Provenance and claims

20. Every event has an `evidence_status`.
21. No event claims a real genotype, real clone identity or clinical effect
    without a linked external source.
22. Mode A events are labelled `BASELINE_DECOMPOSITION`.
23. Mode B events are labelled `SYNTHETIC_EXTENSION` unless externally sourced.
24. `NOT_RECORDED` is used for fields the engine cannot supply, never guessed.

---

## 8. Mapping from the current aggregate engine

The current engine has no event ledger. The following mapping is therefore a
specification of what may be recorded, not a claim that it already exists.

| Aggregate process | Current representation | Clone-ledger representation |
|---|---|---|
| Initial S fill | `N_S` array from `seed()` | `CLONE_SEEDED` partition, `BASELINE_DECOMPOSITION` |
| Initial R patch | `N_R` patch from `seed()` | `CLONE_SEEDED` patch, `BASELINE_DECOMPOSITION` |
| Logistic growth | `grow_S`, `grow_R` | `BIRTH` partition, no extra RNG |
| Drug kill | `kill_S`, `kill_R` | `DEATH` partition, cause `DRUG` |
| S→R mutation | `new_R` Poisson transfer | `MUTATION` transfer, parent/child IDs |
| Phenotype change | Not represented | `PHENOTYPE_TRANSITION` only in Mode B |
| S/R migration | `motility * Laplacian` | `MIGRATION` paired transfers |
| Extinction floor | `np.copyto(..., 0)` | `NUMERICAL_CORRECTION` / `EXTINCTION` |
| Clipping at zero | `np.clip(..., 0, None)` | `NUMERICAL_CORRECTION` if mass removed |
| Treatment | `dose_A`, `dose_B`, concentrations | `TREATMENT_EXPOSURE` context; no implicit effect |
| Detection | `DETECTION_BURDEN_DENSITY` | `SNAPSHOT` classification, not an event |
| Final fields | `final_N_S`, `final_N_R` | `SNAPSHOT` + `RUN_FINALIZED` reconciliation |

In Mode A, all of these are **decompositions** of the existing aggregate update.
They do not establish that the engine contains independent biological birth,
death or mutation events.

---

## 9. Versioning

- `schema_version` changes when a required field, event type or invariant changes.
- A model version may emit only its declared schema version.
- Old ledgers remain readable; migrations are append-only.
- A change to the definition of `density_delta`, cell conversion or extinction
  floor requires a new schema version and a new conservation protocol.
- No schema change may be made after prediction lock.

---

## 10. Required validators

Before any clone-resolved run is accepted:

1. JSON Schema validation for every line.
2. Identity and parent-order validation.
3. Cell-transfer reconciliation.
4. Daily aggregate reconciliation.
5. Migration zero-sum validation.
6. Mutation overdraw detection.
7. Numerical-correction completeness.
8. Event-history reproducibility for a fixed seed.
9. Treatment-timestamp consistency.
10. Checksum verification of the run manifest and final artifact.

A failed validator produces a failed run. It does not produce a warning that can
be ignored for promotion.

---

## 11. Non-claims

This schema does not establish:

- that any event corresponds to a real biological event;
- that a genotype is real;
- that a clone is observed;
- that treatment caused a death event;
- that a conserved ledger is biologically valid.

`DO NOT PROMOTE`. `clinical_benefit` remains `UNKNOWN`.
