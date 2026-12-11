# Project Danon — Clone-Resolved Evolution Engine

**Status:** SPECIFICATION ONLY — no simulator implementation, no parameter search, no biological validation  
**Version:** 0.1.0  
**Date:** 2026-11-13  
**Decision:** `DO NOT PROMOTE`  
**Clinical benefit:** `UNKNOWN`

This document is the formal specification for a clone-resolved stochastic cancer
evolution engine. It is deliberately written before implementation. It does not
claim that any simulated lineage corresponds to an observed cancer clone.

Companion documents:

- `CLONE_EVENT_SCHEMA.md` — canonical event ledger
- `AGGREGATE_CONSERVATION_PROTOCOL.md` — baseline-equivalence and conservation tests
- `CLONE_VALIDATION_PLAN.md` — prediction-locked validation and promotion gates

---

## 0. Milestone status and phase map

This milestone is a **specification gate**, not an implementation release. No
clone-resolved simulator, event store, conservation run, parameter search or
biological prediction has been produced. The four companion deliverables exist
and are the implementation contract for the next phase.

| Requested phase | Where it is specified | Current status |
|---|---|---|
| 1. Existing-engine audit | §2 and `CLONE_EVENT_SCHEMA.md` §8 | Complete as an audit; no code changed |
| 2. Formal clone data model | §3 and `CLONE_EVENT_SCHEMA.md` §2–4 | Complete as a schema |
| 3. Mathematical population accounting | §4 and `AGGREGATE_CONSERVATION_PROTOCOL.md` §2–4 | Complete as equations and declared terms |
| 4. Mode A / Mode B separation | §5 and `AGGREGATE_CONSERVATION_PROTOCOL.md` §5–6 | Complete as protocol; neither mode is implemented |
| 5. Conservation and replication tests | §4, §8 and `AGGREGATE_CONSERVATION_PROTOCOL.md` §7 | Test matrix frozen; no run accepted |
| 6. Clone-level output contract | §7 | Complete as an output contract |
| 7. Independent validation | `CLONE_VALIDATION_PLAN.md` §3–9 | Complete as a plan; no prediction locked |
| 8. Promotion rules | §9 and `CLONE_VALIDATION_PLAN.md` §9–10 | Complete as gates; nothing promoted |

Immediate deliverables and ownership:

- `CLONE_RESOLVED_MODEL_SPEC.md` — entities, accounting, modes, outputs and
  acceptance gates (this document).
- `CLONE_EVENT_SCHEMA.md` — append-only JSON Lines event ledger, transfer
  objects, invariants and validators.
- `AGGREGATE_CONSERVATION_PROTOCOL.md` — pre-registered Mode A tolerances and
  Mode B divergence reporting.
- `CLONE_VALIDATION_PLAN.md` — prediction lock, staged assays, external-data
  inventory and promotion rules.

The build order is deliberately narrow: schema and validators first, then Mode A
lineage decomposition, then synthetic recovery, then Mode B behind a separate
model version, and only then external calibration and a locked biological
prediction. No step in this list is evidence that a simulated clone is a real
cancer clone.

---

## 1. Scientific boundary

### 1.1 What the current engine is

The production engine in `danon/evosteer.py` is an aggregate sensitive/resistant
(S/R) density model on a three-dimensional voxel grid. It has:

- no clone identity;
- no parent identity;
- no genotype;
- no inherited mutation state;
- no per-clone birth, death, mutation or migration ledger;
- no clone-level treatment exposure.

A "resistant population" is the sum of resistant density over voxels. It is not a
set of lineages.

The latest separate spatial experiment (`outputs_real/spatial_sr_replication.json`)
reported 12 true total extinctions, 63 runs with no resistant population (51 of
which still had detectable sensitive disease), and 117 connected resistant
components — one per run in which resistance appeared. Those components are
labelled `SPATIAL_COMPONENT_NOT_CLONE`. They are not 117 biological clones.

### 1.2 What this specification may claim

This specification may claim:

- a formal representation for computational lineages;
- an explicit mapping from existing aggregate states to that representation;
- conservation identities that must hold;
- a mode that decomposes the existing aggregate dynamics without inventing
  biological history;
- a separate extension mode for biologically motivated hypotheses;
- a validation plan that can reject the model.

It may not claim:

- recovery of real historical clones from aggregate S/R data;
- that a simulated clone is an observed clone;
- that a genotype or resistance mechanism exists merely because an aggregate
  variable exists;
- clinical benefit or treatment effect.

### 1.3 Locked baselines

These artifacts are immutable inputs to the specification and must not be
overwritten:

| Artifact | SHA-256 |
|---|---|
| `outputs_real/eradication_benchmark.json` | `a4ddbe2ca77baf05d82a84b99df7103c7b084e024408397bf0f6ad65b6332815` |
| `outputs_real/spatial_sr_replication.json` | `ebbb2bc81e6eaaa7881d01788d5ee90aebc6457f0b052a0416354b16563c325c` |
| `outputs_real/spatial_sr_replication_fields.npz` | `2c2850616e95e0068b8665661862ba905a879f50c3b280b0cb57252f46276c83` |

> **Hash reconciliation:** the current spatial JSON file hashes to
> `ebbb2bc81e6eaaa7881d01788d5ee90aebc6457f0b052a0416354b16563c325c`.
> The string quoted in the earlier handoff, `ebb2bc81...`, is one character
> short. The table above records the verified file hash at specification time.
> No baseline artifact was edited during this specification work.

Preserve all existing validation failures and non-claims.

---

## 2. Audit of the existing engine

### 2.1 State and geometry

`TumorEvolutionSimulator` carries two continuous density fields:

- `N_S[v]` — sensitive density in voxel `v`;
- `N_R[v]` — resistant density in voxel `v`.

The fields are normalised so the per-voxel carrying capacity is `K = 1.0`.
`TumorGeometry` supplies:

- `tumor_mask[v]` — viable tumour region;
- `proliferative[v]` — relative proliferation in `[0,1]` (necrotic core lower);
- `vessels[v]` — drug source strength in `[0,1]`;
- `voxel_mm` — bookkeeping voxel edge.

`make_gbm_phantom` constructs a synthetic sphere with a ruffled boundary, a
hypoxic/necrotic core, penetrating vessel chords and a peripheral vessel shell.
The real-data contract is the same geometry object, but no real patient geometry
is used by the current benchmark.

Density-to-cell conversion is a declared modelling constant:

```text
CELLS_PER_VOXEL_AT_UNIT_DENSITY = 4.93e6
absolute_cells = density * 4.93e6
```

This is a conversion for reporting, not a measured cell count.

### 2.2 Initial conditions

`TumorEvolutionSimulator.seed()`:

- fills every tumour voxel with sensitive density `K * fill_fraction` (default
  `fill_fraction = 0.65`);
- if `initial_resistant_fraction > 0`, chooses a random tumour centre, computes a
  Gaussian weight over voxels, and takes the highest-weight ~2% of tumour voxels
  (minimum 9) as one resistant patch;
- places resistant density in that patch and subtracts the same density from
  `N_S`;
- if `initial_resistant_fraction == 0`, places no resistant density; resistance
  must arise from mutation.

This is one clustered resistant patch, not a clone lineage. The placement is a
synthetic initial condition.

### 2.3 Daily growth and competition

The engine uses an explicit daily Euler update. For each voxel:

```text
room_S = clip(1 - (N_S + competition * N_R) / K, 0, 1)
room_R = clip(1 - (N_S + N_R) / K, 0, 1)

grow_S = growth_S * N_S * room_S * proliferative * noise
grow_R = growth_R * N_R * room_R * proliferative * noise
```

`noise` is a shared per-voxel multiplicative draw:

```text
noise = clip(1 + Normal(0, growth_noise, shape), 0, None)
```

with `growth_noise = 0.05` by default. The same noise multiplies both S and R
growth in a voxel. Growth is logistic with asymmetric competition:

- R feels the full S density;
- S feels R at `competition` weight (default `0.6`).

### 2.4 Mutation

When `mutation_rate > 0`:

```text
new_R ~ Poisson(clip(grow_S, 0, None) * mutation_rate)
N_S <- N_S + grow_S - N_S * kill_S - new_R
N_R <- N_R + grow_R - N_R * kill_R + new_R
```

`new_R` is a density transfer from S to R, not a lineage event. It has no parent
identity, no genotype, no child identity and no timestamped event record. The
Poisson draw is per voxel per day.

**Audit warning.** Because the update clips `N_S` at zero after subtracting
`new_R` and death, a sufficiently large `new_R` can create resistant density that
is not matched by a corresponding decrease in sensitive density. The baseline
model does not log this correction. Any conservation protocol must detect and
record it; it must not silently normalise it away.

### 2.5 Drug transport and kill

Two drug concentration fields `c_A[v]`, `c_B[v]` are advanced with:

- diffusion (`diffusion` coefficient per drug);
- clearance (`clearance` per drug);
- source from `dose * source_strength * vessels`;
- optional heterogeneous diffusion or clearance patterns;
- explicit sub-stepping for stability.

Kill is saturating and applies to the standing population:

```text
kill_S = kmax_S[A] * c_A / (c_A + EC50[A])
       + kmax_S[B] * c_B / (c_B + EC50[B])

kill_R = kmax_R[A] * drug_sensitivity_scale_R * c_A / (c_A + EC50[A])
       + kmax_R[B] * c_B / (c_B + EC50[B])
```

`drug_sensitivity_scale_R` is a partial-resistance scale, not a genotype or
mechanism. The optional immune layer adds a resistance-blind, density-gated kill;
it is off by default and is a hypothesised mechanism, not evidence.

### 2.6 Migration and extinction floor

After growth, kill and mutation:

```text
N_S <- clip(N_S + motility * Laplacian(N_S), 0, None)
N_R <- clip(N_R + motility * Laplacian(N_R), 0, None)
```

The Laplacian is zero-flux at the grid edge (edge padding), so interior migration
is intended to conserve total density; clipping and the extinction floor can
remove mass.

Then, in every voxel:

```text
if N_S < MIN_VIABLE_DENSITY: N_S = 0
if N_R < MIN_VIABLE_DENSITY: N_R = 0
```

`MIN_VIABLE_DENSITY` is half a cell per voxel in density units. This is a
numerical extinction floor, not a biological death event, and it is not logged.

### 2.7 Detection and outcome reporting

`DETECTION_BURDEN_DENSITY` is the total burden below which the resistant fraction
is not treated as a clinical quantity. Final total disease, resistant absence and
durable remission are separate classifications in the spatial experiment; they
must remain separate in the clone model.

### 2.8 Randomness and reproducibility

- `seed()` creates `np.random.default_rng(seed)` for initial patch placement.
- `run()` creates a separate `np.random.default_rng(seed)`.
- Each day draws one growth-noise field, then a Poisson mutation field when
  `mutation_rate > 0`.
- `run_batch(..., stream="per_replicate")` is pinned to reproduce `run` exactly;
  `stream="batched"` is reproducible but a different realisation.

The clone engine must preserve this ordering in Mode A, or explicitly declare a
new random stream and accept loss of pathwise equivalence.

### 2.9 Existing output

`SimulationTrajectory` stores:

- daily `burden_S`, `burden_R`;
- daily `dose_A`, `dose_B`;
- PFS day and progression flag;
- initial and final resistant fraction;
- cumulative toxicity proxy;
- resistant-dominance day;
- optional final `N_S`, `N_R`, `c_A`, `c_B` when `keep_fields=True`.

It does not store clone identities, events or per-clone exposure.

### 2.10 `evocast_sim` is not a clone engine

`danon/evocast_sim.py` runs a Gillespie model over three coupled populations
(S, R1, R2) and expands the result into 1,000 subclones with fixed Dirichlet
weights. The subclones inherit the population trajectory; they are not 1,000
independently simulated species. It must not be presented as a clone-resolved
engine.

### 2.11 Conservation status of the current engine

The current engine has no event ledger. Its update is not an exact conservative
scheme because:

- growth and kill are continuous rates, not recorded birth/death events;
- mutation is a transfer but can be clipped at zero;
- migration is zero-flux internally but followed by clipping;
- the extinction floor removes density without an event.

Mode A must therefore be a **declared decomposition of the existing update**, with
all corrections recorded. It cannot claim to reconstruct the engine's missing
biological events.

---

## 3. Formal clone-resolved representation

### 3.1 Four layers

**Layer 1 — Genetic lineage.** A computational clone `i` has a stable identity, a
parent identity, a genotype identifier, inherited and acquired mutation records,
a creation time and an extinction state.

**Layer 2 — Cellular phenotype.** Phenotype is separate from genetic identity.
A clone may contain sensitive and resistant cells, and may undergo a declared
phenotype transition without changing its genetic identity. The current engine
supports only an S/R phenotype switch; reversible plasticity is a Mode B
extension.

**Layer 3 — Spatial population.** For clone `i`, voxel `v`, phenotype `z`:

```text
N_{i,v,z}(t) >= 0
```

where `z` is a declared phenotype state. The aggregate fields must be derived,
not maintained independently:

```text
S_v(t) = sum_i N_{i,v,S}(t)
R_v(t) = sum_i N_{i,v,R}(t)
T_v(t) = S_v(t) + R_v(t)
```

**Layer 4 — Event history.** Every transfer, birth, death, mutation, migration,
phenotype transition, extinction-floor removal and clipping correction is an
event with a timestamp, identity, cell count and provenance.

### 3.2 Identifiers

Required identifiers:

- `run_id` — one simulation run;
- `clone_id` — stable computational clone identity;
- `parent_clone_id` — parent at creation, or `null` for a seeded clone;
- `genotype_id` — stable identifier for a declared genotype state;
- `lineage_id` — root ancestor identifier;
- `event_id` — unique event identity;
- `seed_id` / `rng_stream` — reproducibility reference.

IDs are never reused within a run. A clone that becomes extinct retains its ID and
history.

### 3.3 Genotype abstraction

The current engine has no genotype. The clone model may use a **synthetic genotype
abstraction**:

```text
genotype = set of synthetic locus IDs
```

A mutation event adds one synthetic locus and records `NOT_REPRESENTED` for the
biological mechanism. This is a bookkeeping device, not a claim about cancer
genetics. Real gene/locus identities require external data and a separate model
version.

### 3.4 Phenotype abstraction

Minimum states:

- `S` — treatment-sensitive;
- `R` — treatment-resistant;
- `P` — declared plastic/intermediate state, only in Mode B;
- `X` — extinct/removed, represented in history but not as a live state.

Phenotype may be:

- inherited (Mode B heritable resistance);
- acquired by transition (Mode B plasticity);
- assigned by baseline decomposition (Mode A; explicitly synthetic).

A phenotype is not automatically a genetic clone.

### 3.5 Spatial representation

Each clone record carries:

- a sparse or dense map of voxel indices to density;
- absolute cells per voxel;
- region label (tumour core, rim, sanctuary, or declared region);
- centroid and bounding box for reporting;
- treatment concentration/exposure at the voxel.

No continuous 3D field may be silently interpreted as a clone.

---

## 4. Mathematical accounting

### 4.1 Per-clone, per-voxel update

For clone `i`, voxel `v`, phenotype `z`:

```text
N_{i,v,z}(t+1) =
    N_{i,v,z}(t)
  + B_{i,v,z}(t)
  - D_{i,v,z}(t)
  + sum_{z' != z} T_{i,v,z'->z}(t)
  - sum_{z' != z} T_{i,v,z->z'}(t)
  + sum_{u != v} M_{u->v,i,z}(t)
  - sum_{u != v} M_{v->u,i,z}(t)
  + G_{i,v,z}(t)          # mutation gain from a parent lineage
  - L_{i,v,z}(t)          # mutation loss to a child lineage
  - X_{i,v,z}(t)          # extinction-floor / explicit removal
  - C_{i,v,z}(t)          # non-negative clipping correction
```

Definitions:

- `B` — birth (new density);
- `D` — death (removed density);
- `T` — phenotype transition transfer;
- `M` — migration transfer;
- `G/L` — mutation transfer between a parent and child lineage;
- `X` — numerical or biological extinction removal;
- `C` — correction required by clipping at zero.

`X` and `C` are not biological deaths. They are accounting terms and must be
reported separately.

### 4.2 Mutation is a transfer, not a birth

For a parent `p`, child `c`, voxel `v`:

```text
L_{p,v,S} = m
G_{c,v,R} = m
N_{p,v,S} <- N_{p,v,S} - m
N_{c,v,R} <- N_{c,v,R} + m
```

with `m >= 0`, `m <= N_{p,v,S}` after all same-day losses. If `m` would exceed
available parent density, the excess must be recorded as `C`, not silently
created in the child.

The child inherits the parent genotype plus the declared mutation. The parent
remains alive unless its abundance reaches zero.

### 4.3 Phenotype transition is a transfer

```text
T_{i,v,S->R} = q
T_{i,v,R->S} = q'   # only if reversible plasticity is declared
```

The sum over phenotypes for clone `i` is conserved by the transition:

```text
sum_z N_{i,v,z}(t+1) = sum_z N_{i,v,z}(t) + B - D + M_in - M_out - X - C
```

### 4.4 Migration is internal

For every migration event:

```text
M_{u->v,i,z} = M_{v->u,i,z}   # paired ledger entries
```

Global migration cancels exactly. A zero-flux boundary is required; any boundary
loss must be an explicit `X`/`C` term.

### 4.5 Global conservation identity

Ignoring external boundary loss:

```text
N_total(t+1) = N_total(t)
             + B_total(t)
             - D_total(t)
             - X_total(t)
             - C_total(t)
```

Mutation, phenotype transitions and migration are internal transfers and cancel
in the global sum. This identity is the primary mathematical test.

### 4.6 Current-engine decomposition

Mode A does not invent independent birth/death/mutation processes. It takes the
aggregate engine's daily increments and partitions them:

```text
aggregate S' = S + grow_S - S*kill_S - new_R + migration_S - floor_S
aggregate R' = R + grow_R - R*kill_R + new_R + migration_R - floor_R
```

The clone layer must allocate each aggregate transfer to clones so that:

```text
sum_i N_{i,v,S} = aggregate S_v
sum_i N_{i,v,R} = aggregate R_v
```

The allocation rule is a **declared synthetic assumption**, not recovered
history. The simplest admissible rule is proportional allocation by the previous
clone state, with a deterministic tie-break. It must be frozen before execution.

### 4.7 Absolute cell accounting

Every event and every clone snapshot reports:

```text
density_units
absolute_cells = density_units * 4.93e6
```

The conversion is a declared scale, not a measurement. Cell counts are rounded
only for display; conservation tests use the density values.

---

## 5. Two simulation modes

### 5.1 Mode A — baseline-equivalent lineage decomposition

Purpose: prove the architecture can represent the locked aggregate trajectories
without changing them.

Properties:

- same initial `N_S`, `N_R`, geometry, schedules, seeds and parameters;
- same daily aggregate update;
- no independent clone-level stochasticity;
- no additional RNG draws beyond the original engine;
- declared partition of initial S/R density into computational clones;
- declared partition of each aggregate transfer;
- pathwise comparison against the locked baseline.

Mode A is a **bookkeeping decomposition**. It must be labelled
`BASELINE_DECOMPOSITION` in every event and artifact. It does not identify real
clones.

### 5.2 Mode B — biological evolution extensions

Purpose: test declared biological hypotheses that the aggregate model cannot
represent.

Possible extensions, each a separate model version:

- clone-specific birth/death fitness;
- genotype-dependent mutation effects;
- heritable resistance;
- non-genetic resistance;
- reversible phenotype plasticity;
- clone-specific migration;
- microenvironment-dependent selection;
- immune or vasculature effects.

Mode B will change aggregate trajectories when the added biology is real. It
must not claim baseline equivalence. It must be compared against Mode A and the
locked baseline as a reference, with the divergence reported.

### 5.3 No silent mixing

Mode A and Mode B outputs must have different model-version identifiers and
different artifact directories. A result from Mode B may not be described as
"the same model as the benchmark."

---

## 6. Initial clone decomposition

### 6.1 Mode A

Given initial `N_S`, `N_R`, choose a declared partition:

- one sensitive clone containing all `N_S` (default);
- one resistant clone containing the clustered `N_R` patch (default);
- optional subdivision into `k` neutral partitions for stress-testing the
  accounting, with `k` and weights declared before execution.

The subdivision is synthetic. It does not claim that the initial tumour contained
`k` real clones.

### 6.2 Mode B

Mode B may initialize multiple clones with declared genotypes and phenotypes, but
must state:

- the source of the initial frequencies;
- whether they are measured, assumed, or synthetic;
- the uncertainty on each initial frequency;
- that no historical lineage is recovered from the aggregate fields.

### 6.3 Seeded resistance scenarios

The existing scenarios (`no_resistance_control`, `mutation_only`, `seed_0.005`,
`seed_0.01`, `seed_0.05`) may be reused, but a clone model must distinguish:

- a seeded resistant clone (pre-existing);
- a resistant clone created by mutation during the run;
- a phenotype transition into resistance without a new genetic clone.

The current `seed_0.005` etc. are aggregate fractions, not clone frequencies.

---

## 7. Output contract

For every clone, at every declared reporting time:

- clone ID, parent ID, genotype ID, lineage ID;
- creation day and extinction day;
- sensitive and resistant abundance;
- absolute cells;
- spatial centroid, bounding box, voxel count and region labels;
- maximum abundance and final abundance;
- birth, death, mutation, migration and phenotype-transition counts;
- cumulative treatment exposure and exposure timestamps;
- persistence/extinction/expansion status;
- uncertainty interval for abundance or expansion timing.

The output must also include a **run-level reconciliation**:

- aggregate S/R from the original fields;
- aggregate S/R from the clone sum;
- residual and tolerance;
- event-ledger totals;
- clipping and floor corrections;
- pass/fail for every conservation test.

Terminology is fixed:

| Term | Meaning |
|---|---|
| True simulated extinction | Total viable density is exactly zero after declared floor handling |
| Undetectable population | Positive but below the declared detection floor |
| Persistent subdetectable population | Positive, below detection, and still present at the final snapshot |
| Detectable expansion | Above detection and increasing relative to a declared baseline |
| Phenotypic transition | Change of state without a necessary change of genetic identity |
| Genetic lineage divergence | New clone identity with inherited genotype plus a mutation |

A spatial component is never labelled a clone.

---

## 8. Implementation status

### 8.1 Implementable immediately, without new biological data

- Stable clone/parent/genotype/lineage IDs.
- Canonical event schema and validator.
- Per-voxel clone ledger.
- Daily aggregate-to-clone reconciliation.
- Mode A proportional partition of the locked engine.
- Common-random-number replay harness.
- Synthetic genotype abstraction.
- Synthetic event histories and lineage trees.
- Clone-level reporting and uncertainty from seed ensembles.
- Prediction-lock storage and hashing.
- Tests for conservation, inheritance, migration, extinction and reproducibility.

These can be built and tested against the locked baselines now. They establish
mathematical correctness, not biological truth.

### 8.2 Implementable only with declared model assumptions

- Phenotype transition rates.
- Clone-specific fitness costs.
- Genotype-to-phenotype mapping.
- Reversible plasticity.
- Clone-specific migration.
- Immune or microenvironment effects.

These can be implemented as Mode B hypotheses with synthetic values, but every
value must be labelled `ASSUMED` or `SYNTHETIC`. They cannot be presented as
measured biology.

### 8.3 Requires external biological parameters or experimental data

- Per-locus mutation rates.
- Fitness effects of specific alterations.
- Drug sensitivity by genotype and phenotype.
- Phenotype transition rates and reversibility.
- Cell motility and invasion parameters in real tissue.
- Immune clearance and vasculature effects.
- Patient-derived clone frequencies and longitudinal dynamics.
- Single-cell or lineage-tracing observations for validation.

No source for these is present in the repository. They require a governed
collaboration, data-use agreement and independent measurements.

### 8.4 Not possible with the current engine

- Recovering real historical clones from aggregate S/R data.
- Assigning a real genotype to a current S/R component.
- Claiming a resistance mechanism from an aggregate R label.
- Estimating clinical benefit from any mode.
- Treating a computational lineage as an observed cancer clone.

### 8.5 Recommended build order

1. Event schema and validator.
2. Mode A lineage decomposition with conservation tests.
3. Synthetic lineage-recovery tests with known ground truth.
4. Mode B behind a separate model version.
5. External parameter calibration only after Mode A and synthetic recovery pass.
6. Prediction-locked biological validation.

---

## 9. Acceptance gates

A clone-resolved model is not promotable unless all of the following hold:

1. **Mathematical correctness** — conservation identities pass at every
   timepoint and voxel.
2. **Baseline fidelity** — Mode A reproduces the locked aggregate trajectories
   under the pre-registered protocol.
3. **Reproducibility** — same seed and event history produce the same output.
4. **Synthetic recovery** — known synthetic lineages are recovered before any
   biological claim.
5. **Biological plausibility** — parameters and mechanisms are traceable to
   declared evidence, not invented.
6. **Independent validation** — predictions are locked before independent
   experimental observation.
7. **Uncertainty calibration** — intervals are predeclared and empirically
   checked.
8. **Failure analysis** — failed predictions are reported, not tuned away.

More clones, more spatial components, lower aggregate error alone, or
reproducible synthetic output are not sufficient.

---

## 10. Open decisions to freeze before implementation

These are specification decisions, not results:

- initial clone partition rule in Mode A;
- event granularity (daily transfer vs per-cell event);
- whether Mode B uses daily Euler or event-driven SSA;
- genotype abstraction and mutation-locus representation;
- phenotype transition model;
- spatial region definition;
- uncertainty method and interval level;
- exact tolerance values in `AGGREGATE_CONSERVATION_PROTOCOL.md`;
- external data sources and governance.

No tolerance may be changed after examining a result.

---

## 11. Non-claims

This specification does not establish:

- that computational clones are real clones;
- that a genotype or mechanism is correct;
- that any treatment affects a patient;
- that aggregate conservation implies biological validity;
- that a prediction is calibrated before it is tested.

`DO NOT PROMOTE`. `clinical_benefit` remains `UNKNOWN`.
