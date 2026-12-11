# GBM molecular model specification

**Status:** specification only. No clone-resolved simulator is implemented.
**Scope:** the GBM-specific additions to the clone-resolved model contract.
**Decision:** `DO NOT PROMOTE`.

This document does not repeat the full clone model. The formal contract is in
`CLONE_RESOLVED_MODEL_SPEC.md`, the event ledger in `CLONE_EVENT_SCHEMA.md`, the
accounting tolerances in `AGGREGATE_CONSERVATION_PROTOCOL.md`, and the prediction
lock in `CLONE_VALIDATION_PLAN.md`. This file states what changes when the model
is restricted to adult-type glioblastoma, IDH-wildtype.

## 1. Two identities that must not be merged

A **genetic clone** is a set of cells that share inherited ancestry and genetic
events. A **cellular state** is a transcriptional or phenotypic programme that a
cell can enter and leave. The same clone can contain cells in several states, and
a state can be entered without a new mutation.

The model stores them separately:

| Object | Identity | Inherited? | Reversible? |
| --- | --- | --- | --- |
| Clone | lineage id, parent id, event history | yes | no |
| State | state id, marker programme | no | yes |
| Cell | clone id + state id + region id | both | state can change |

A simulated clone is not an observed clone. The model may claim a computational
lineage; it may not claim recovery of a patient's history from bulk data.

## 2. GBM cellular states to represent

These are candidate states from the published glioma literature, not a validated
taxonomy. Each is a declared hypothesis with a test.

| State | Marker programme (examples) | Test that would support it |
| --- | --- | --- |
| Astrocyte-like | GFAP, AQP4, S100B | State score separates from other states in held-out cells. |
| Oligodendrocyte-progenitor-like | OLIG1/2, PDGFRA | State score separates and is stable across regions. |
| Neural-progenitor-like | SOX2, DCX, STMN2 | State score separates and marks a clonogenic fraction. |
| Mesenchymal-like | CHI3L1, CD44, VIM | State score associates with a distinct microenvironment. |
| Hypoxia-associated | HIF1A targets, VEGF | State score tracks measured hypoxia, not just location. |
| Stress-associated | HSPA1A/B, JUN | State score rises after treatment and falls at recovery. |

Rules:

- A state is defined by a pre-registered score, not by one marker.
- A state can be present without a genetic clone difference.
- A state transition is an event in the ledger. It is not a mutation.
- The model must not relabel the existing S/R populations as these states. The
  S/R engine has no state dimension.

## 3. Genetic events the GBM model may carry

| Event | Representation | Required evidence |
| --- | --- | --- |
| SNV/indel | variant with gene, protein change, allele fraction, clonality | Sequencing with read counts. |
| Copy-number gain/loss | segment with chromosome, start, end, copy number | Copy-number assay. |
| EGFR amplification | focal amplification event on chromosome 7 | Copy-number or FISH. |
| +7 / -10 | arm-level event pair | Copy-number assay. |
| TERT promoter mutation | regulatory SNV | Sequencing of the promoter. |
| MGMT promoter methylation | epigenetic state, not a mutation | Methylation assay with cutoff. |
| Mismatch-repair loss | gene inactivation plus hypermutation phenotype | Sequencing plus MMR assay. |
| ecDNA | extrachromosomal circular amplification | Structural-variant or circle-seq evidence. |
| Whole-genome duplication | ploidy event | Copy-number and allele-fraction model. |

A field can be absent. Absence is recorded as `NOT_TESTED` or `NOT_DETECTED`,
not as a negative biological finding.

## 4. Selection and resistance

The model separates three mechanisms that are often merged:

1. **Pre-existing resistance.** A clone already carries the resistance
   determinant before treatment. Selection changes its fraction.
2. **Acquired genetic resistance.** A new event appears during treatment and is
   inherited. The event is in the ledger.
3. **State-mediated tolerance.** A cell enters a surviving state without a new
   mutation. The state is reversible and is not inherited.

Each mechanism has its own observable consequence. A model that produces
resistance must record which mechanism did it. A model that cannot distinguish
them must say so.

Therapy acts on a clone-state pair. The kill rate can depend on state, exposure,
and genotype. Resistance is not a single scalar unless the model declares that
simplification and tests it.

## 5. Accounting identities

For every region and day:

1. Every cell belongs to exactly one clone and one state.
2. Clone abundance equals the sum of its cell abundances across states.
3. A child clone's inherited events are a superset of its parent's events at
   the split, minus explicitly lost events.
4. A state transition conserves cell number; only birth, death, migration, and
   treatment change the total.
5. A migration event conserves total mass across regions, up to a declared
   boundary flux.
6. A treatment kill event removes cells from a named clone-state pair; it does
   not silently move them to another pair.

A run that violates an identity is rejected. It is not averaged into a result.

## 6. Identifiability and refusal

The model must refuse to report:

- a real patient phylogeny from bulk sequencing alone;
- a point clone fraction without purity and copy number;
- a state composition from bulk RNA alone;
- a resistance mechanism that the assay cannot distinguish;
- a prediction outside the support of the calibration data.

What it may report from bulk data is a bound. The repository already computes a
provable lower bound on the fraction of tumour cells carrying a variant from
paired GLASS records, because the tumour allele fraction cannot exceed the clone
fraction under a declared heterozygous-clonal assumption. That bound is a
measurement; it is not a phylogeny.

## 7. Output contract

Each simulated record states:

- model version and random seed;
- clone id, parent id, birth day, event list;
- state id and state score definition;
- region id and voxel coordinates;
- cell number or density with unit;
- treatment exposure and the kill law used;
- uncertainty or interval, and its meaning;
- whether the record is synthetic, calibrated, or fitted.

The record must be sufficient to recompute the next step. A number without its
seed, model version, and input state is not reproducible.

## 8. Acceptance tests before any biological claim

| Test | Pass condition |
| --- | --- |
| Conservation | Every identity in section 5 holds to a declared tolerance on every day. |
| Split/merge | A planted clone tree is recovered exactly in Mode A. |
| State separation | A planted state mixture is recovered within a declared interval. |
| Negative control | With no resistant clone and no mutation, treatment does not invent resistance. |
| Mutation channel | A known mutation rate produces the expected variant count in a neutral simulation. |
| Refusal | A bulk-only input returns a bound or an abstention, never a point phylogeny. |
| Prediction lock | A prediction is hashed before the held-out data are opened. |

These tests are necessary, not sufficient. Passing them does not make a lineage
biologically real.

## 9. Current implementation status

The production engine in `danon/evosteer.py` is an aggregate two-population
sensitive/resistant density model. It has:

- no clone identity, parent identity, genotype, or event ledger;
- no cellular-state dimension;
- no immune, vascular, or ECM cell types;
- no measured patient lineage.

The repository does have real paired molecular records (GLASS: 1,686 mutation
rows, 281 patients, 543 specimens, 248 primary-to-recurrence pairs) and a variant
module that computes allele fractions and lower bounds. It does not have a
clone-resolved simulator. This document is the contract for building one; it is
not evidence that one exists.
