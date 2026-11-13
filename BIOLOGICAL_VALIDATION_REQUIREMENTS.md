# Biological validation requirements

This document defines what must be measured before a failure attribution can be called biological. The locked simulation artifact cannot supply these measurements.

## 1. What the simulation can and cannot establish

- It can establish that, under the declared model and grid, no tested strategy achieved joint resistant elimination, durable remission and acceptable modeled toxicity.
- It cannot establish why. Aggregate resistant burden is recorded; clone-level abundance, minimum resistant burden, first expansion day and tumour drug exposure are not.
- It cannot substitute for patient-derived experiments, patient PK/PD, toxicity data or clinical outcomes.

## 2. Hypotheses and required experiments

| ID | Hypothesis | Why the artifact cannot decide it | Required evidence |
|---|---|---|---|
| H1 | Resistance fitness cost or dominance dynamics explain persistence. | The artifact records aggregate R burden and a dominance day; it has no fitness measurements or clone competition experiment. | paired S/R competition assays with/without drug; fitness measurements. |
| H2 | A resistance mechanism missing from the engine explains failure. | The engine has a declared two-population S/R abstraction; it cannot discover an unmodeled mechanism. | longitudinal genomics/transcriptomics and functional resistance assays. |
| H3 | Spatial migration or refuge sites protect resistant cells. | The artifact has one phantom geometry and no migration/refuge measurement. | multi-region spatial profiling and migration/penetration assays. |
| H4 | Drug penetration limits tumour exposure. | Scheduled mg/m2 and on_fraction are recorded; tumour concentration is not. | patient PK plus tumour/interstitial concentration measurements. |
| H5 | The PK/PD representation is inadequate. | PD is assumed; the engine EC50 unit is undeclared; no in-vivo PD is measured. | measured potency, target engagement and exposure-response in an independent system. |
| H6 | Biological heterogeneity beyond the two-population abstraction drives failure. | The artifact aggregates resistant burden and does not record clone-level abundance. | single-cell and multi-region clonal composition with longitudinal sampling. |
| H7 | Unmodeled immune or stromal interactions change the response. | Immune and stromal state are not represented in the artifact. | immune profiling and co-culture/organoid systems with stromal components. |
| H8 | The toxicity assumptions do not represent patient toxicity. | Toxicity is a label-anchored cumulative-damage/ANC screen, not CTCAE data. | serial labs, CTCAE grades, dose modifications and stop reasons. |

## 3. Minimum experimental dataset

For each consented tumour model:

- baseline genomic and transcriptomic characterisation;
- sensitive/resistant clone composition before treatment;
- measured drug concentrations and exposure times;
- dose-response with vehicle and positive controls;
- longitudinal sampling through treatment and withdrawal;
- viability, target-engagement and resistance-marker readouts;
- assay batch, replicate, limit of detection and quality-control records.

For patient-derived systems, record the model type (organoid, explant, PDPC, PDX), passage, stromal/immune content and known representativeness limits.

## 4. Prediction lock and blinding

1. Timestamp and hash the model prediction before the assay is unblinded.
2. Lock the predicted clone trajectories, drug-response direction and resistance mechanism.
3. Give the experimental team the assay protocol, not the prediction.
4. Record the assay result independently of the prediction.
5. Compare predicted and observed direction, magnitude, rank order and resistance mechanism.
6. Preserve discordant results; do not refit the prediction after unblinding.

## 5. Negative controls

- vehicle-only and no-drug arms;
- a non-targeting drug or non-resistant comparator;
- a model with the resistance mechanism removed;
- an assay batch with a known sensitive control;
- a prediction deliberately expected to fail.

## 6. Governance

- ethics approval and consent or other lawful authority;
- data-use agreement and secure storage;
- named clinical, pathology and laboratory collaborators;
- pre-specified analysis and stopping rules;
- independent review before any clinical claim.

## 7. Stop rules

- Do not call an organoid response a patient response.
- Do not call undetectable burden eradication.
- Do not promote a model on a synthetic or single-model result.
- Do not tune the locked production artifact or its grid.
- Do not make a treatment recommendation.

## 8. Current status

**No biological validation has been performed.** The required partnerships, samples, assays and governance are absent. This is a requirements document, not a result.
