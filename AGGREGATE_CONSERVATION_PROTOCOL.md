# Project Danon — Aggregate Conservation Protocol

**Status:** SPECIFICATION ONLY — no conservation run has been accepted  
**Protocol version:** `danon.conservation/1.0.0-spec`  
**Date:** 2026-11-13  
**Decision:** `DO NOT PROMOTE`

This protocol defines how a clone-resolved engine must demonstrate that it
faithfully represents the existing aggregate engine in **Mode A**, and how
**Mode B** extensions must report divergence without claiming baseline
equivalence.

The protocol is deliberately frozen before implementation. No tolerance may be
changed after examining a result.

Companion documents:

- `CLONE_RESOLVED_MODEL_SPEC.md`
- `CLONE_EVENT_SCHEMA.md`
- `CLONE_VALIDATION_PLAN.md`

---

## 1. Locked baselines

The following artifacts are immutable references:

| Artifact | SHA-256 |
|---|---|
| `outputs_real/eradication_benchmark.json` | `a4ddbe2ca77baf05d82a84b99df7103c7b084e024408397bf0f6ad65b6332815` |
| `outputs_real/spatial_sr_replication.json` | `ebbb2bc81e6eaaa7881d01788d5ee90aebc6457f0b052a0416354b16563c325c` |
| `outputs_real/spatial_sr_replication_fields.npz` | `2c2850616e95e0068b8665661862ba905a879f50c3b280b0cb57252f46276c83` |

> **Hash reconciliation:** the verified spatial JSON hash is `ebbb2bc8...`.
> The earlier handoff's `ebb2bc8...` string is one character short. Use the
> verified value above; no artifact was edited during this protocol work.

The benchmark and spatial artifacts must not be overwritten. A conservation run
writes new files only.

---

## 2. Definitions

For voxel `v`, clone `i`, phenotype `z`:

```text
N_{i,v,z}(t) >= 0
S_v(t) = sum_i N_{i,v,S}(t)
R_v(t) = sum_i N_{i,v,R}(t)
T_v(t) = S_v(t) + R_v(t)
```

Absolute cells use the declared conversion:

```text
cells = density * 4.93e6
```

The conversion is for reporting; conservation tests use density units.

The event-ledger terms are:

| Symbol | Meaning |
|---|---|
| `B` | Birth/growth addition |
| `D` | Biological death or drug/immune kill |
| `T` | Phenotype transition transfer |
| `M` | Migration transfer |
| `G/L` | Mutation gain/loss between parent and child |
| `X` | Extinction-floor removal |
| `C` | Non-negative clipping correction |
| `E` | Boundary loss, if any |

---

## 3. The accounting identity

For every clone, voxel and phenotype:

```text
N(t+1) = N(t)
       + B
       - D
       + sum T_in - sum T_out
       + sum M_in - sum M_out
       + G - L
       - X
       - C
       - E
```

For the whole system:

```text
N_total(t+1) = N_total(t)
             + B_total(t)
             - D_total(t)
             - X_total(t)
             - C_total(t)
             - E_total(t)
```

Mutation, phenotype transitions and migration are internal transfers and cancel
in the global total. This is the primary conservation identity.

### 3.1 Mutation transfer

```text
parent S loss = child R gain = m
m >= 0
m <= available parent S after same-day losses
```

If `m` exceeds available parent density, the excess is a
`NUMERICAL_CORRECTION/OVERDRAW_MUTATION` event. It is not a second mutation.

### 3.2 Migration transfer

```text
M_{u->v,i,z} = M_{v->u,i,z}
```

Summed over all voxels, migration is zero. Boundary loss is a separate `E` term.

### 3.3 Extinction floor and clipping

The current engine:

- clips `N_S`, `N_R` at zero after the daily update;
- zeroes any voxel below `MIN_VIABLE_DENSITY`;
- does not record either operation.

In the clone engine:

- clip removal is `C` with `correction_kind = CLIP_NEGATIVE`;
- floor removal is `X` with `correction_kind = EXTINCTION_FLOOR`;
- neither may be merged into `D`.

A run that hides these corrections fails the protocol.

---

## 4. Audit hazards that the protocol must catch

These are properties of the current engine, not hypothetical concerns.

### 4.1 Mutation overdraw

The existing update computes `new_R` from `grow_S`, then subtracts it from `S`
and adds it to `R`. Because `S` is clipped at zero, a large `new_R` can create
resistant density that the parent cannot supply. Mode A must detect this and
record `OVERDRAW_MUTATION`; it must not silently accept the extra mass.

### 4.2 Growth and kill are not events

The aggregate engine applies continuous growth and standing-population kill. It
does not produce integer births/deaths. Mode A must decompose these increments
into clone-level ledger entries; those entries are accounting partitions, not
independent biological events.

### 4.3 Migration plus clipping

The Laplacian is zero-flux at the grid edge, but the subsequent `np.clip` can
remove mass. Mode A must reconcile the aggregate post-clip state, recording any
removed mass as `C` or `E`.

### 4.4 Extinction floor

The floor removes sub-half-cell density. It is not a biological extinction event.
It must be recorded as `X` and distinguished from `TRUE_ZERO` extinction.

### 4.5 Initial conditions are synthetic

`seed()` creates one clustered resistant patch; it does not recover a historical
clone. Mode A initial clone partitions are declared synthetic assumptions, even
when they exactly reproduce the aggregate fields.

### 4.6 `evocast_sim` expansion is not conservation evidence

The 1,000 subclones in `evocast_sim` are fixed Dirichlet weights inheriting a
three-population trajectory. They cannot be used as a conservation proof for a
clone-resolved engine.

---

## 5. Mode A — baseline-equivalent protocol

### 5.1 Purpose

Mode A must show that the clone representation can reproduce the locked aggregate
engine under an explicitly declared decomposition.

It is a **mathematical fidelity test**, not biological validation.

### 5.2 Frozen inputs

For each paired run:

- same geometry (`make_gbm_phantom`, geometry seed);
- same scenario (`initial_resistant_fraction`, `mutation_rate`);
- same strategy/schedule;
- same seed;
- same initial `N_S`, `N_R` from `seed()`;
- same `CloneParams`, `DrugParams`, `fill_fraction`, `growth_noise`;
- same daily dose sequence;
- same number of days.

### 5.3 Random-number coupling

Mode A must use the original engine's random stream in the original order:

1. growth-noise normal draw;
2. mutation Poisson draw, when `mutation_rate > 0`.

No additional random draws are allowed in Mode A. Clone allocation must be
deterministic (for example, proportional to the previous clone state with a
declared tie-break). If an additional draw is mathematically unavoidable, the
run is not pathwise Mode A and must be reported as a separate mode.

`run_batch(..., stream="per_replicate")` is the reproducible path; do not use
`stream="batched"` for pathwise equivalence.

### 5.4 Partition rule

For every aggregate update, the clone layer must allocate the aggregate delta to
clones. The initial partition and allocation rule must be written into the run
manifest before execution.

Minimum admissible rule:

- initial S: one root sensitive clone unless a `k`-partition stress test is
  declared;
- initial R: one root resistant clone unless a `k`-partition stress test is
  declared;
- growth: proportional to current clone density in the voxel;
- kill: proportional to current clone density and phenotype-specific kill;
- mutation: allocate the aggregate `new_R` to a declared child or children,
  proportional to parent S density;
- migration: allocate the aggregate Laplacian flux proportionally;
- floor/clip: allocate removals proportionally and ledger them.

Every allocation rule is `BASELINE_DECOMPOSITION`, not history.

### 5.5 Pathwise acceptance

Mode A is accepted only if all of the following hold at every simulated day.

#### A1. Per-voxel S closure

```text
abs( sum_i N_{i,v,S} - aggregate_S_v )
  <= 1e-12 * max(1.0, abs(aggregate_S_v))
```

for every tumour voxel.

#### A2. Per-voxel R closure

```text
abs( sum_i N_{i,v,R} - aggregate_R_v )
  <= 1e-12 * max(1.0, abs(aggregate_R_v))
```

for every tumour voxel.

#### A3. Global total closure

```text
abs( clone_total - aggregate_total )
  <= 1e-10 * max(1.0, abs(aggregate_total))
```

#### A4. Pathwise agreement

The clone-reconstructed aggregate trajectory must match the locked baseline
trajectory:

```text
max_day abs( clone_total(day) - baseline_total(day) ) <= 1e-10
max_day abs( clone_R(day) - baseline_R(day) ) <= 1e-10
```

in density units. These are pre-registered tolerances; they may not be relaxed
after seeing a result.

#### A5. Event reconciliation

For every day and voxel:

```text
observed_change = clone_state(t+1) - clone_state(t)
ledger_change = B - D + T_in - T_out + M_in - M_out + G - L - X - C - E
abs(observed_change - ledger_change) <= 1e-12 * max(1.0, abs(observed_change))
```

#### A6. Non-negativity

No live clone density is negative. A negative value is a failed run, not a
clipped success.

### 5.6 Distributional fallback

Pathwise equality is required whenever the aggregate engine and clone engine can
share the same random stream and arithmetic order. If a mathematically
unavoidable difference exists, the fallback must be declared **before** running:

- paired seeds 0–5;
- same schedules and initial states;
- endpoints: final total burden, final resistant burden, time to detection,
  cumulative toxicity proxy;
- equivalence margin: 1% of the baseline median for each endpoint;
- paired 95% confidence interval must lie entirely inside the margin.

The fallback is not accepted if the pathwise method was available and simply not
implemented. It is a declared exception, not a convenience.

### 5.7 Initial partition stress test

Run Mode A with `k = 1` and at least one `k > 1` neutral partition (for example,
`k = 4`) using the same aggregate state. The aggregate trajectories must be
identical; only the clone decomposition changes. This tests that the accounting
does not depend on the synthetic partition.

---

## 6. Mode B — extension divergence

Mode B introduces biological effects that can legitimately change the aggregate
trajectory. It must not claim Mode A equivalence.

### 6.1 Versioning

Each extension gets:

- a unique `model_version`;
- a parameter table with `OBSERVED`, `TRANSCRIBED`, `ESTIMATED`, `ASSUMED` or
  `SYNTHETIC` status;
- a source for every non-synthetic value;
- a predeclared hypothesis;
- a separate output directory.

### 6.2 Reference comparison

Compare Mode B against:

- Mode A with the same seed and initial state;
- the locked aggregate baseline, as a reference only.

Report:

- direction and magnitude of divergence;
- whether divergence is an intended consequence of the declared extension;
- the parameter(s) responsible;
- uncertainty across seeds.

Do not call a Mode B run "baseline-equivalent" even if it is close.

### 6.3 Acceptance

Mode B does not have a pathwise baseline gate. It must pass:

- internal clone conservation (same A1–A6 identities, excluding baseline
  agreement);
- event-schema validation;
- reproducibility;
- declared-parameter provenance;
- uncertainty reporting;
- independent validation before any biological claim.

---

## 7. Test matrix

| ID | Test | Mode A | Mode B |
|---|---|---|---|
| C01 | Per-voxel S closure | required | required |
| C02 | Per-voxel R closure | required | required |
| C03 | Global total closure | required | required |
| C04 | Pathwise aggregate agreement | required | not applicable |
| C05 | Event reconciliation | required | required |
| C06 | Non-negativity | required | required |
| C07 | Mutation parent/child transfer | required | required |
| C08 | Mutation overdraw detection | required | required |
| C09 | Phenotype transition sum | required if represented | required |
| C10 | Migration zero-sum | required | required |
| C11 | Boundary-loss accounting | required | required |
| C12 | Extinction-floor accounting | required | required |
| C13 | Initial partition invariance | required | optional |
| C14 | Seed reproducibility | required | required |
| C15 | Schema validation | required | required |
| C16 | Treatment-timestamp consistency | required | required |
| C17 | Final classification | required | required |
| C18 | Event-history checksum | required | required |

A single failed required test fails the run. Failed runs remain in the artifact
with their failure reasons.

---

## 8. Final classification

The run-level classification must distinguish:

- `TRUE_TOTAL_EXTINCTION` — total viable density exactly zero;
- `UNDETECTABLE_TOTAL_DISEASE` — positive but below the detection floor;
- `DETECTABLE_TOTAL_DISEASE` — at or above the detection floor;
- `NO_RESISTANT_POPULATION` — resistant density exactly zero;
- `SUBDETECTABLE_RESISTANT_POPULATION` — positive resistant density below the
  detection floor;
- `DETECTABLE_RESISTANT_POPULATION` — resistant density at or above the floor;
- `DURABLE_REMISSION` — a separate continuous-window criterion.

A clone-level extinction is not total extinction. A subdetectable clone is not
extinct. A phenotype transition is not a new genetic lineage.

---

## 9. Failure handling

If a test fails:

1. Record the failing day, voxel, clone, event and residual.
2. Preserve the run artifact.
3. Do not normalise the residual away.
4. Do not relax the tolerance.
5. Do not rerun with a different seed and report only the passing run.
6. Do not promote the model.

A failure may motivate a new model version. It does not retroactively validate
the old one.

---

## 10. Artifacts

A conservation run must write:

- `manifest.json` — code hash, model version, parameter set, seeds, schedules,
  initial state hash, baseline hashes;
- `events.jsonl` — canonical ledger;
- `snapshots/` — clone and aggregate snapshots;
- `reconciliation.json` — per-day and per-voxel residuals;
- `checksums.sha256`;
- `CONSERVATION_REPORT.md` — pass/fail matrix and failure analysis.

The report must state whether the run is Mode A or Mode B, and must not describe a
Mode A partition as biological reconstruction.

---

## 11. Pre-registration statement

The following are frozen for `1.0.0-spec` before any run:

- tolerance values in A1–A5;
- the one-percent distributional margin;
- the requirement for common random numbers;
- the requirement to record clipping and floor corrections;
- the requirement to preserve failed runs;
- the separation of Mode A and Mode B.

Any change requires a new protocol version and invalidates prior acceptance
claims.

---

## 12. Non-claims

A passing conservation protocol establishes only that the clone representation is
arithmetically faithful to the declared aggregate model. It does not establish:

- biological correctness of any clone;
- correctness of a genotype or mechanism;
- that a treatment effect is real;
- clinical benefit.

`DO NOT PROMOTE`. `clinical_benefit` remains `UNKNOWN`.
