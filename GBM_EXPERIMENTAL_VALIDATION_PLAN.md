# GBM experimental validation plan

**Status:** plan only. No experimental partner, sample, assay, or result exists.
**Purpose:** define how a computational prediction is tested so that a
successful test means something and a failure is recorded.
**First candidate plan:** `FIRST_GBM_EXPERIMENT_PLAN.md`.
**Lock protocol:** `PREDICTION_LOCK_PROTOCOL.md`.
**Results interface:** `GBM_EXPERIMENTAL_RESULTS_SCHEMA.json`.

## 1. What an experiment can and cannot show

A patient-derived model can show that a mechanism operates in that model under
the assay conditions. It cannot show that a patient will benefit. An organoid
response is not a patient response. A xenograft regression is not a survival
benefit.

The plan is designed to reject a prediction. It is not designed to produce a
result that supports the program.

## 2. Models and their limits

| Model | What it can test | Known limit |
| --- | --- | --- |
| Patient-derived organoid | Drug response, state composition, clonal response | Often lacks functional vasculature, an intact blood-brain barrier, and a full immune compartment. |
| Multiregional tumour culture | Regional heterogeneity and differential response | Sampling bias; not all regions are accessible. |
| Brain organoid co-culture | Invasion and neural interaction | Immature microenvironment; not a patient brain. |
| Tumour slice | Preserved local architecture and immune cells | Short viability; limited replicate number. |
| Immune co-culture | Antigen recognition, killing, exhaustion | Missing systemic immune context. |
| Endothelial / barrier model | Transport and efflux | Not the heterogeneous human blood-tumour barrier. |
| Patient-derived xenograft | Tumour growth and treatment response in vivo | Mouse microenvironment; immune-deficient; species differences. |

Every model record states its type, passage, donors, stromal and immune content,
and the representativeness limits above. A model is not called a patient
replica.

## 3. Assays

| Question | Assay | Readout |
| --- | --- | --- |
| Does the drug reach the target? | Concentration measurement with a validated assay | Concentration with unit, time, and limit of detection |
| Does it engage the target? | Target-engagement assay | Occupancy or pathway activity |
| Do cells die? | Viability assay | Fraction viable versus vehicle, with a dose-response curve |
| Which cells survive? | Single-cell RNA and copy-number profiling | Clone and state composition before and after |
| Does antigen change? | Flow or multiplex imaging | Target-positive fraction and intensity |
| Does invasion change? | 3D invasion assay or slice | Distance and direction of invasion |
| Is there toxicity? | Neural or glial co-culture | Viability and function of non-tumour cells |

Each assay has a vehicle control, a positive control, and a batch record. A
result without a batch and a replicate count is not usable.

## 4. Prediction lock

Before the assay is unblinded:

1. The model prediction is written to a file with the model version, inputs,
   parameters, seed, and date.
2. The file's SHA-256 is recorded in a separate lock record.
3. The experimental team receives the assay protocol, not the prediction.
4. The prediction is not refitted after the result is known.
5. The result is recorded independently and then compared with the locked
   prediction.
6. Discordance is kept in the record. It is not deleted or reframed.

A prediction that changes after unblinding is not a prediction.

## 5. What is predicted

A useful prediction is specific and falsifiable:

- the direction of the response (more or less killing than the comparator);
- the rank order of two or more interventions;
- the clone or state that survives;
- the regional pattern of invasion or residual disease;
- the concentration needed for target engagement;
- the toxicity direction in a non-tumour co-culture.

A prediction of "the treatment may help" is not testable. A prediction of
"clone A expands and state B rises after exposure" is.

## 6. Metrics

| Prediction | Metric | Pre-specified pass condition |
| --- | --- | --- |
| Response direction | Sign agreement | At least a declared fraction of donors agree |
| Rank order | Spearman correlation | Positive and above a declared floor |
| Clone abundance | Absolute or relative error | Within a declared interval |
| State composition | Composition distance | Below a declared threshold |
| Resistance phenotype | Classification accuracy | Above a declared floor with a confidence interval |
| Spatial invasion | Distance or pattern agreement | Within a declared interval |
| Toxicity direction | Sign agreement in non-tumour cells | No donor shows the opposite direction without a stated explanation |

Metrics and thresholds are written before the assay. A post-hoc threshold is a
new experiment, not a validation of the old one.

## 7. Replication and sample size

- Use at least three independent donors for a direction claim, unless the plan
  states why fewer are adequate.
- Use at least two biological replicates per donor per condition.
- Report every donor, including those that did not fit the prediction.
- Do not pool donors to hide opposite directions.
- A single donor result is a case report, not a validation.

The sample size is justified for the metric, not for the number of wells.

## 8. Negative controls

- Vehicle-only and no-drug arms.
- A non-targeting intervention or a non-resistant comparator.
- A model with the proposed mechanism removed.
- A known sensitive control in each batch.
- A prediction deliberately expected to fail, to test the pipeline's ability
  to report failure.

## 9. Failure reporting

Separate three kinds of failure:

1. **Model failure.** The prediction was specific and wrong.
2. **Assay failure.** The assay did not perform; state the quality-control
   failure.
3. **Experimental failure.** The sample, logistics, or protocol failed.

Do not relabel a model failure as an assay failure. Do not drop a donor without
a recorded reason. Do not run the experiment again until the prediction passes.

## 10. Governance

- Ethics approval and consent, or another lawful basis, before sample use.
- A data-use agreement and secure storage for patient data.
- A named clinical, pathology, and laboratory collaborator.
- Biosafety approval for any viral or xenotransplant work.
- A pre-specified analysis and stopping rule.
- Independent review before a clinical claim.

## 11. Go/no-go gates

| Gate | Go | No-go |
| --- | --- | --- |
| Model ready | Prediction is specific, locked, and within the model's support | Prediction is vague, post-hoc, or outside the calibration range |
| Assay ready | Controls pass and the readout has a stated limit | Controls fail or the readout cannot distinguish the conditions |
| Result interpretable | Pre-specified metric is met or missed with an interval | Metric is changed after the result |
| Replication | At least one independent donor or site confirms the direction | Only one donor supports the claim |
| Clinical relevance | A safety and delivery question is answered | The result is a cell-line effect with no exposure measurement |

## 12. What success would mean

A successful experiment would show that a specific, pre-registered prediction
about tumour biology held in an independent patient-derived system. It would not
show clinical benefit. It would justify the next experiment, not a treatment.

The repository has no experimental partner and no assay. This plan is a contract
for the first collaboration.
