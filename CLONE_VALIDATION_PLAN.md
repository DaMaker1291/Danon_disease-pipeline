# Project Danon — Clone Validation Plan

**Status:** SPECIFICATION ONLY — no prediction has been locked, no biological
validation has been performed  
**Version:** 0.1.0  
**Date:** 2026-11-13  
**Decision:** `DO NOT PROMOTE`  
**Clinical benefit:** `UNKNOWN`

This plan defines how a clone-resolved model may be tested without converting a
computational lineage into a biological claim. It follows
`CLONE_RESOLVED_MODEL_SPEC.md`, `CLONE_EVENT_SCHEMA.md` and
`AGGREGATE_CONSERVATION_PROTOCOL.md`.

The central rule is simple: **a prediction must be made and locked before the
outcome is known.** A post-hoc explanation is not validation.

---

## 1. What is being validated

The model must be able to produce, before an independent experiment:

- a named computational resistant lineage;
- its predicted persistence, expansion or extinction under a declared exposure;
- its predicted spatial distribution;
- its predicted phenotype and, where represented, genotype;
- an uncertainty interval for each quantitative claim;
- a declared falsification condition.

The validation question is not "does the model produce plausible clones?" It is:

> Did the pre-locked prediction correctly identify the surviving lineage and its
> behaviour in independently generated tumour material?

A simulated clone is not an observed clone. A match to an assay is evidence about
the prediction, not proof that the simulator reconstructed the patient's history.

---

## 2. Current evidence boundary

What exists now:

- a locked synthetic aggregate benchmark (`outputs_real/eradication_benchmark.json`);
- a separate per-voxel spatial S/R replication
  (`outputs_real/spatial_sr_replication.json`);
- 12 true total extinctions, 63 runs with no resistant population (51 with
  detectable sensitive disease), 117 spatial components — one per run where
  resistance appeared;
- no clone IDs, parent IDs, real genotypes, lineage events or clone-level
  exposure.

What does not exist:

- a clone-resolved simulator;
- measured clone-level parameters;
- a patient cohort linked to treatment, serial sampling and outcome;
- an independent experimental partner;
- ethics/DUA approval for patient-derived material;
- any biological validation of a clone prediction.

The spatial components are not clones and cannot be used as a validation target.

Resistant-population elimination, sensitive-population elimination and total
viable-tumour extinction are separate outcomes. A clone prediction must state
which of these it is predicting; one may occur without the others. A
detectable resistant component with no total extinction is not a total cure.

---

## 3. Hypotheses

H1 and H2 must be instantiated before the experiment. They must be specific
enough to fail.

### 3.1 H1 template

```text
H1:
In [model version / Mode B mechanism],
[computational lineage L] is predicted to persist/expand under
[exposure schedule S] because [declared mechanism M].

Prediction:
- lineage L final abundance: [value] (interval [low, high])
- relative expansion versus [reference]: [value] (interval)
- spatial localization: [region]
- phenotype: [S/R/plastic]
- genotype marker: [synthetic marker or NOT_REPRESENTED]

Falsification:
H1 is rejected if [predeclared assay] shows [predeclared threshold]
in the independent sample.
```

### 3.2 H2 template

H2 must be a competing, distinguishable prediction, not a restatement of H1.

```text
H2:
Under the same exposure, the surviving population is predicted to be
[alternative lineage/mechanism], with:
- abundance: [value] (interval)
- localization: [region]
- phenotype: [state]
- assay signature: [predeclared marker]

Falsification:
H2 is rejected if [predeclared assay] shows [predeclared threshold].
```

### 3.3 Rules

- H1/H2 are fixed before any assay result is revealed.
- The model version, parameter set, seed ensemble and interval method are fixed.
- No mechanism may be added after seeing the data.
- "The model is consistent with the data" is not a prediction.
- If the model cannot state a falsifier, it is not ready for validation.

---

## 4. Prediction lock

### 4.1 Lock contents

Before the independent experiment, write an immutable prediction package:

- model version and code commit hash;
- parameter table and provenance status;
- scenario, schedule and exposure definition;
- initial condition and seed ensemble;
- clone-level predictions;
- uncertainty intervals and method;
- expected assay readouts;
- H1/H2 and falsification thresholds;
- analysis plan;
- timestamp and SHA-256.

### 4.2 Lock procedure

1. Freeze code and data versions.
2. Generate predictions without access to the experimental result.
3. Write the package to a read-only location.
4. Compute and record the SHA-256.
5. Send the package to the independent team or a trusted timestamp service.
6. Do not modify the package after lock.
7. Record any deviation as a new, dated addendum before unblinding.

### 4.3 Blinding

- The modelling team does not see experimental results until the lock is
  confirmed.
- The experimental team does not receive the model's predicted mechanism or
  expected direction unless the protocol requires it.
- Sample identity and assay batch are coded.
- The analyst receives the locked prediction and the coded result together.
- Unblinding is documented.

### 4.4 No retrospective rescue

If the prediction fails:

- report the failure;
- do not refit the model to the same experiment and call it validation;
- do not change the endpoint, threshold or interval after unblinding;
- a revised model requires a new prediction and a new independent experiment.

---

## 5. Validation stages

### Stage 0 — mathematical and conservation validation

Internal, no biology.

Required:

- event-schema validation;
- Mode A conservation (`AGGREGATE_CONSERVATION_PROTOCOL.md`);
- mutation, migration, phenotype and extinction accounting;
- reproducibility;
- initial-partition invariance.

Passing Stage 0 says the accounting is correct. It says nothing about biology.

### Stage 1 — synthetic recovery

Generate synthetic ground truth with known clone IDs, parentage and event
history, then attempt to recover it from the model's outputs.

Required:

- known lineage tree;
- known mutation times;
- known extinction times;
- known spatial locations;
- known treatment exposure;
- hidden seeds not used for fitting.

Metrics:

- parent-child edge recovery;
- clone abundance error;
- extinction-time error;
- migration/transition event recovery;
- calibration of intervals.

Stage 1 tests the implementation, not cancer biology.

### Stage 2 — external parameter calibration

Use measured parameters where available:

- mutation rates;
- fitness costs;
- drug sensitivity;
- phenotype transition rates;
- motility;
- immune/vasculature effects.

Calibration is not validation. A model fitted to a dataset cannot be validated on
the same dataset. Report the calibration data, version and uncertainty.

### Stage 3 — prospective prediction lock

Instantiate H1/H2, generate predictions and lock them before the independent
experiment.

This is the first stage that can produce a genuine biological prediction.

### Stage 4 — independent biological replication

An independent team performs the predeclared assay on independent samples.
Replication requires:

- the same predeclared endpoint;
- an independent biological replicate, not a technical replicate;
- the same lock discipline;
- a reported effect with uncertainty.

### Stage 5 — mechanistic perturbation/rescue

If a candidate mechanism is identified, test whether perturbing it changes the
predicted response and whether rescue reverses the effect.

This is stronger than association. It still does not establish clinical benefit.

### Stage 6 — clinical translation

Only after Stage 5, with ethics/DUA approval, a prospective study may ask whether
the model improves a clinically meaningful decision. This is outside the current
project and is not authorized by any existing artifact.

---

## 6. Assays and their limits

### 6.1 Single-cell DNA/RNA sequencing

Can measure:

- clone frequencies;
- expressed states;
- some genotype markers.

Cannot automatically recover:

- full lineage history;
- parent-child timing;
- all structural variants;
- spatial context unless paired with spatial methods.

### 6.2 Longitudinal bulk genomics

Can measure:

- allele frequencies over time;
- emergence of resistant variants.

Cannot resolve:

- rare subclones below detection;
- spatial location;
- phenotype versus genotype.

### 6.3 Lineage tracing

Can measure:

- ancestry in an experimental model;
- clonal expansion under perturbation.

Cannot automatically translate:

- a mouse or organoid lineage to a patient;
- a synthetic barcode to a human genotype.

### 6.4 Organoids

Can measure:

- drug sensitivity;
- clonal competition in a controlled matrix;
- perturbation/rescue.

Cannot reproduce:

- immune system;
- vasculature;
- full tumour microenvironment;
- patient pharmacokinetics.

### 6.5 Spatial transcriptomics/imaging

Can measure:

- region-localized states;
- proximity to vessels or stroma.

Cannot establish:

- causal lineage;
- complete event history.

No single assay validates a clone-resolved model. A claim must name the assay and
the inference it supports.

---

## 7. Predeclared metrics

The following must be fixed before unblinding.

### 7.1 Lineage identification

- Did the predicted surviving computational lineage correspond to the
  predeclared assay signature?
- Match rule: [declared marker / phenotype / region / abundance rank].
- Report true positives, false positives and misses.
- A match by post-hoc redefinition is a failure.

### 7.2 Abundance prediction

- Absolute or relative abundance at predeclared timepoints.
- Error metric: [absolute error / log ratio / rank].
- Interval coverage: proportion of observations inside the predicted interval.
- Interval width: report, not just coverage.

### 7.3 Temporal prediction

- Expansion or extinction day.
- Error in days.
- Direction of change.
- Whether the predicted ordering of lineages is correct.

### 7.4 Mechanism prediction

- Predeclared assay for the proposed mechanism.
- Perturbation/rescue result.
- Distinguish association from causation.
- A mechanism label without a perturbation test remains a hypothesis.

### 7.5 Uncertainty calibration

- Empirical coverage of intervals.
- Sharpness (width).
- Calibration by clone abundance stratum.
- A 95% interval that contains 95% of observations is not automatically useful if
  it spans the whole plausible range.

### 7.6 Independent replication

- Same endpoint.
- Independent sample.
- Predeclared analysis.
- Reported effect and interval.
- No pooling with the discovery sample to claim replication.

---

## 8. Required external data

### 8.1 Parameters

| Parameter class | Required for | Current status |
|---|---|---|
| Per-locus mutation rate | Mode B mutation | Not available |
| Fitness effect per alteration | Clone selection | Not available |
| Drug sensitivity by genotype/phenotype | Kill model | Not available |
| Phenotype transition rates | Plasticity | Not available |
| Motility/invasion | Spatial migration | Not available |
| Immune clearance | Immune extension | Not available |
| Vasculature/perfusion | Drug transport | Synthetic geometry only |
| Uncertainty model | Intervals | Not calibrated |

### 8.2 Observations

| Observation | Required for | Current status |
|---|---|---|
| Patient-derived clone frequencies | Initialization/validation | No linked cohort |
| Longitudinal serial samples | Temporal validation | 0 treatment-start anchored |
| Single-cell/spatial data | Lineage/state validation | Not available |
| Lineage tracing | Ancestry validation | Not available |
| Treatment exposure/timing | Exposure-response | Not available |
| Outcome and covariates | Clinical utility | Not available |

No data-use agreement, ethics approval or partner is currently recorded in the
repository.

---

## 9. Promotion gates

A clone-resolved model may not be promoted on the basis of:

- more simulated clones;
- more spatial components;
- lower aggregate prediction error alone;
- reproducible synthetic output alone;
- a plausible-looking lineage tree.

Promotion requires all of:

1. **Mathematical correctness** — conservation and event validation pass.
2. **Baseline fidelity** — Mode A passes the pre-registered protocol.
3. **Synthetic recovery** — known lineages are recovered.
4. **Biological plausibility** — parameters and mechanisms are traceable.
5. **Independent prediction** — H1/H2 locked before observation.
6. **Independent replication** — a separate experiment reproduces the result.
7. **Uncertainty calibration** — intervals are empirically checked.
8. **Failure analysis** — failed predictions are reported and not hidden.

Even all eight do not establish clinical benefit.

---

## 10. Failure modes to guard against

### 10.1 Clone-label fabrication

Assigning a clone ID to an aggregate S/R patch and calling it a lineage.

Guard: every clone event must have a creation event and an accounting transfer;
Mode A events are labelled `BASELINE_DECOMPOSITION`.

### 10.2 Pseudo-replication

Counting many computational subclones as independent biological replicates.

Guard: independence is defined by the experimental design, not the simulator's
clone count.

### 10.3 Post-hoc mechanism

Choosing a resistance mechanism after seeing the assay.

Guard: H1/H2 and mechanism assay are locked before unblinding.

### 10.4 Tolerance drift

Relaxing conservation or prediction thresholds after seeing results.

Guard: tolerances and endpoints are frozen in the protocol version.

### 10.5 Aggregate-equivalence fallacy

Assuming that because Mode A reproduces the old aggregate trajectory, the
clone-level predictions are biologically correct.

Guard: Mode A is explicitly a bookkeeping test; biological validity requires
Mode B and independent validation.

### 10.6 Spatial-component fallacy

Treating connected voxels as clones.

Guard: `SPATIAL_COMPONENT_NOT_CLONE`; no component may be used as a clone
prediction.

### 10.7 Clinical leakage

Reporting a modeled remission as patient benefit.

Guard: `clinical_benefit = UNKNOWN`; no treatment recommendation.

---

## 11. Governance

Before any patient-derived work:

- ethics approval;
- data-use agreement;
- consent or waiver as required;
- secure data handling;
- predeclared analysis;
- independent statistical review;
- publication of negative results.

No patient data are present in this repository. No clinical claim is authorized.

---

## 12. Immediate deliverables and dependencies

### Can be implemented now

- prediction-package schema and hash lock;
- H1/H2 templates and falsification checklist;
- synthetic recovery tests;
- calibration/coverage analysis on synthetic ensembles;
- blinded analysis harness;
- artifact versioning and checksums.

### Requires external parameters

- Mode B mutation/fitness/drug-sensitivity values;
- phenotype transition rates;
- motility and microenvironment parameters;
- uncertainty model calibrated to measured variation.

### Requires experimental data and governance

- independent tumour material;
- single-cell/spatial/lineage-tracing readouts;
- treatment exposure and timing;
- replication cohort;
- ethics/DUA approval.

### Not possible now

- a real clone prediction;
- a validated resistance mechanism;
- a patient-specific treatment recommendation;
- a clinical benefit claim.

---

## 13. First genuine breakthrough criterion

The first genuine breakthrough is not a larger clone count or a lower aggregate
error. It is:

> A pre-locked prediction that a specific computational resistant lineage will
> survive and expand under a declared exposure, with an uncertainty interval,
> followed by independent experimental confirmation of its lineage, phenotype
> and mechanism.

Evidence required:

- correct lineage identification;
- correct temporal prediction;
- correct resistance mechanism;
- independent biological replication;
- honest uncertainty;
- a reported failure analysis if any part is wrong.

Until then:

`DO NOT PROMOTE`. `clinical_benefit` remains `UNKNOWN`.
