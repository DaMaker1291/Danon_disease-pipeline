# Spatial S/R replication

**Status:** `SYNTHETIC_SPATIAL_SR_REPLICATION_NOT_CLONE_RESOLVED`  
**Experiment:** `spatial_sr_replication_v1_365d_16vox_6seeds`  
**Identity:** `SPATIAL_COMPONENT_NOT_CLONE`  
**Generated:** 2026-11-13T20:28:56Z

## 1. What was run

The declared grid is 365 days, size 16, seeds [0, 1, 2, 3, 4, 5], 5 scenarios, 6 strategies, **180 runs**. Component snapshots were recorded every 5 days.

This is a **spatial S/R** experiment, not a per-clone experiment. The engine has no clone identity, parent genotype, mutation event, or lineage state. Component `parent_ids` are voxel-overlap links between spatial components, not cell-lineage parents.

## 2. Outcome counts

The outcomes are deliberately separate. `final_total_status` describes the whole viable tumour. `final_resistant_status` describes the resistant population only. `final_resistant_component_status` describes whether a tracked spatial component is above the component detection floor. A run can have no resistant population while still having detectable sensitive disease.

| Total disease status | Runs |
|---|---:|
| DETECTABLE_TOTAL_DISEASE | 168 |
| TRUE_TOTAL_EXTINCTION | 12 |

| Resistant population status | Runs |
|---|---:|
| DETECTABLE_RESISTANT_POPULATION | 101 |
| NO_RESISTANT_POPULATION | 63 |
| SUBDETECTABLE_RESISTANT_POPULATION | 16 |

| Resistant component status | Runs |
|---|---:|
| DETECTABLE_RESISTANT_COMPONENT | 101 |
| NO_RESISTANT_POPULATION | 63 |
| SUBDETECTABLE_RESISTANT_COMPONENT | 16 |

- Durable remission: **12**; transient regression: **0**; recurrence after undetectable disease: **0**.
- Runs with no resistant population: **63**; of these, **51** still have detectable total disease. Zero resistant burden is not total extinction.
- Runs with a detectable final resistant component: **101**; runs with a subdetectable final resistant component: **16**.
- Runs with more than one final tracked component: **0**; component extinctions: **0**; splits: **0**; merges: **0**.
- No spatial fragmentation was observed: every established component persisted to the final snapshot. That is not evidence of clonal homogeneity; it is an unresolved result of the S/R field at this threshold and resolution.

## 3. Strategy summary

| Strategy | Median final total | Median final R | Median final components | True total extinction | Detectable total disease | No R population | Detectable R population | Subdetectable R population | Detectable R component | Durable remission |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no treatment | 2425.299 | 7.876 | 1.0 | 0 | 30 | 12 | 6 | 12 | 6 | 0 |
| full-dose MTD (continuous A) | 1660.199 | 1660.199 | 1.0 | 12 | 18 | 12 | 18 | 0 | 18 | 12 |
| standard 5/28 @ equal toxicity | 1823.851 | 1819.726 | 1.0 | 0 | 30 | 9 | 20 | 1 | 20 | 0 |
| dose-dense 5/14 @ equal toxicity | 1875.174 | 1875.154 | 1.0 | 0 | 30 | 10 | 19 | 1 | 19 | 0 |
| weekly 1/7 @ equal toxicity | 1874.285 | 1874.274 | 1.0 | 0 | 30 | 10 | 19 | 1 | 19 | 0 |
| continuous daily @ equal toxicity | 1873.304 | 1873.303 | 1.0 | 0 | 30 | 10 | 19 | 1 | 19 | 0 |

Detectable total disease uses total burden; detectable resistant population uses resistant burden alone; a detectable resistant component additionally requires a tracked component above the component detection floor. These are three different quantities.

## 4. What this can and cannot answer

**Can answer:** where resistant burden persists, how many spatial components are present at each snapshot, whether a component persists, splits, merges, or becomes extinct, whether total disease is exact zero, subdetectable, or detectable, and whether the predefined durable-remission window is met.

**Cannot answer:** which clone survived, parent genotype, inherited mutation, resistance mechanism, cell birth/death, or migration events. Those fields are `NOT_RECORDED` because the engine does not represent them.

## 5. The gate this does not close

The requested per-clone table cannot be filled from this engine. Clone IDs, parent IDs, inherited genotypes, resistance mechanisms and birth/death/mutation/migration events do not exist in the S/R state. The `parent_ids` in this artifact are voxel-overlap links only.

A true per-clone replication needs a new simulator, not a recording layer: clone-resolved populations with inherited state, explicit event history and conserved aggregate S/R burdens checked against this run. Until that exists, no spatial component may be renamed a clone. The prediction-lock gate (H1/H2, predictions with uncertainty intervals, independent assay, hidden experimental results until lock) also remains unmet.

## 6. Non-claims

- No clinical efficacy or safety claim.
- No patient-specific prediction or treatment recommendation.
- No equivalence between a spatial component and a clone.
- No claim that component extinction is patient cure.

**DO NOT PROMOTE.** `clinical_benefit` remains `UNKNOWN`.
