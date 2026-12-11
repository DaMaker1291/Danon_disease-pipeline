# First GBM experiment plan

**Status:** plan only. No partner, sample, assay, experiment, or result exists.
**Indication:** adult-type glioblastoma, IDH-wildtype.
**Selected candidate:** `cdk4_6_cdkna2_loss` (CDK4 and CDK6 in CDKN2A-deleted tumours).
**Prediction lock:** `experiments/prediction_locks/cdk4_6_dependency_exp1.json`,
SHA-256 `02fb6971345ea95d959a404b0eac811610c3a3c654bd44aef5febcef4c3bd769`.
**Promotion status:** `DO NOT PROMOTE`. This plan is not a treatment recommendation.

The plan exists to test one hypothesis and to make failure informative. A
positive result would justify replication. It would not show patient benefit.

## 1. Why this candidate

All ten registry candidates were reviewed against the six criteria in the task.
No candidate meets all six today: there is no partner, material-transfer agreement, sample, or assay. The model-availability column is `No` for every candidate. A `Yes` in the evidence columns means the measurement is possible in principle, not that it exists in this tree.

| Candidate | Malignant populations documented | Dependency obtainable | Patient-derived model available now | Engagement measurable | Brain delivery assessable | Normal-brain toxicity evaluable |
| --- | --- | --- | --- | --- | --- | --- |
| `egfr_adc` | Yes | Yes | No | Yes | No: delivery gate failed (INTELLANCE-1) | Yes |
| `egfrviii_cart` | Yes | Yes | No | Yes | No | Yes |
| `b7h3_cart` | Yes | Yes | No | Yes | No | Yes: broad normal expression increases risk |
| `il13ra2_cart` | Yes | Yes | No | Yes | No | Yes |
| `her2_cart` | Yes | Yes | No | Yes | No | Yes: cardiac risk |
| `cdk4_6_cdkna2_loss` | Yes | Yes | No | Yes | No: the first experiment is in vitro | Yes |
| `tert_promoter` | Yes | Yes | No | Not assessed: no selective tool | No | Yes |
| `pten_pi3k` | Yes | Yes | No | Yes | No | Yes |
| `csf1r_microglia` | No: non-malignant target | No: malignant dependency undefined | No | Yes | No | Yes |
| `atr_checkpoint` | Yes | Yes | No | Yes | No | Yes |

Reasons a candidate was not selected:

- `egfr_adc`: rejected by the failed delivery gate.
- `egfrviii_cart`, `b7h3_cart`, `il13ra2_cart`, `her2_cart`: antigen
  heterogeneity, normal-tissue risk, and no measured trafficking.
- `tert_promoter`: no selective modality, so delivery cannot be tested.
- `pten_pi3k`: no genotype-selective hypothesis; pathway redundancy makes a
  negative uninformative.
- `csf1r_microglia`: the first experiment must test a malignant-cell dependency.
- `atr_checkpoint`: selectivity against normal dividing cells is the central risk.

The selected candidate has the most tractable combination: a discrete,
pre-specified genotype, a clean comparator, and a selective perturbation.
Homozygous CDKN2A deletion
removes the main brake on CDK4/6 activity. An isogenic CDKN2A-intact pair lets
the experiment ask whether the genotype, not the cell line, predicts the
response. The readout is proximal to the target: phosphorylation of RB at
serine 807/811.

This is not a claim that CDK4/6 inhibition works in patients. It is a claim that
the dependency can be tested and falsified.

## 2. Locked hypothesis

> In adult-type IDH-wildtype glioblastoma cells with homozygous CDKN2A
> deletion, CDK4 and CDK6 activity is required for proliferation and survival,
> and this requirement is greater than in CDKN2A-intact controls.

The full prediction, required controls, failure criterion, and independent
validation plan are frozen in the lock file named above. The lock uses
`prediction_basis: mechanistic_reasoning`. The specific dependency is a
hypothesis, not an in-tree measurement.

### 2.1 Primary prediction

Dual CDK4/CDK6 knockout reduces viable cells at day 7 by at least 50% relative to
a non-targeting control in at least two of three CDKN2A-deleted donor models.
The reduction exceeds that in CDKN2A-intact controls by at least 25 percentage
points.

### 2.2 Predicted resistant behaviour

A viable fraction of at least 10% remains in every treated culture. The surviving
fraction is enriched for cells with intact CDKN2A, RB1 loss, or elevated CDK2
activity. It regrows to at least 50% of the vehicle control within 14 days after
treatment withdrawal in at least half of the donors.

This is an escape prediction. The experiment is expected to leave survivors. A
result that shows complete killing in every donor would be surprising and would
need a technical explanation before it was believed.

### 2.3 Prediction uncertainty

| Prediction | Uncertainty | Reason |
| --- | --- | --- |
| Direction of the dependency effect | Moderate | Pathway logic is strong; the magnitude in patient-derived models is not measured here. |
| Difference from CDKN2A-intact controls | Moderate | Isogenic controls reduce, but do not remove, genetic background effects. |
| Resistant population and regrowth | High | No in-tree escape measurement; the named routes are plausible, not observed. |
| Normal neural-cell sparing | High | Astrocyte and progenitor sensitivity is not measured here. |

## 3. Experiments

No experiment below has started. Each has a named falsifier.

### E0. Baseline clonal coverage

| Item | Specification |
| --- | --- |
| Question | What fraction of malignant cells carry the CDKN2A deletion and express CDK4 and CDK6? |
| Methods | Single-cell DNA and RNA profiling, or multiplex spatial profiling, on each donor before perturbation. |
| Readout | Fraction of malignant cells with the alteration and with target expression; malignant-cell fraction. |
| Falsifier | The populations that regenerate the tumour lack the deletion or the target in at least two of three donors. |
| Limit | A single-cell assay is a snapshot. It does not prove that the measured cells regenerate the tumour. |

### E1. Causal dependency test

| Item | Specification |
| --- | --- |
| Question | Does loss of CDK4 and CDK6 reduce viability more in CDKN2A-deleted cells? |
| Perturbation | Dual CRISPR knockout of CDK4 and CDK6, with a non-targeting sgRNA control. |
| Models | Three CDKN2A-deleted donor models and two CDKN2A-intact donor models. All adult-type, IDH-wildtype. Newly diagnosed and recurrent models are recorded separately and never pooled. |
| Primary readout | Fraction of viable cells at day 7 relative to the non-targeting control, measured in at least two biological replicates per donor. |
| Secondary readout | Colony formation at day 14; editing efficiency by amplicon sequencing and immunoblot. |
| Engagement check | Loss of pRB serine 807/811 at day 4. |
| Technical failure | Less than 80% loss of the intended protein in the edited population. A technical failure is not a biological negative. |
| Falsifier | The locked failure criterion is met. |

### E2. Pharmacological phenocopy

| Item | Specification |
| --- | --- |
| Question | Does a CDK4/6 inhibitor reproduce the knockout effect at assay concentrations that engage the target? |
| Perturbation | A validated CDK4/6 inhibitor tool compound, with a vehicle control. The compound is a laboratory reagent, not a therapy recommendation. |
| Models | The same donor set as E1, plus an RB1-altered control. |
| Primary readout | Viability after 72 hours across a pre-specified concentration series. The series is fixed in the assay protocol before unblinding. |
| Engagement check | pRB serine 807/811 at 24 hours. |
| Escape check | Washout at 72 hours, then regrowth to day 14. |
| Falsifier | No concentration separates CDKN2A-deleted from CDKN2A-intact cells, or engagement is absent at every tested concentration. |

### E3. Normal neural-cell comparator

| Item | Specification |
| --- | --- |
| Question | Is there a exposure window that reduces tumour-cell viability without unacceptable loss of normal neural cells? |
| Models | A normal neural co-culture of human astrocytes and neural progenitor cells. Allogeneic cells are a limitation, not a patient match. |
| Readout | Viability and metabolic activity at the same assay concentrations used in E2. |
| Falsifier | Normal-cell viability falls by 20% or more at every concentration that reduces tumour-cell viability by 50%. |

### E4. Escape characterisation

| Item | Specification |
| --- | --- |
| Question | Which cells survive, and do they regrow? |
| Methods | Single-cell RNA and DNA profiling of survivors; RB1 and CDKN2A status; CDK2 activity; regrowth after washout. |
| Readout | Composition of the surviving population and regrowth relative to vehicle. |
| Falsifier | Survivors show no enrichment for the predicted escape features and do not regrow. That result would weaken the escape prediction, not the dependency prediction. |

### E5. Independent replication

| Item | Specification |
| --- | --- |
| Site | A second laboratory that did not generate the primary result. |
| Models | Three new CDKN2A-deleted donors and two new CDKN2A-intact donors. |
| Blinding | Condition codes are hidden from the analyst until the pre-specified analysis is complete. |
| Analysis | The same metric, thresholds, exclusions, and donor list as E1. |
| Falsifier | The direction does not replicate in at least two of three new deleted donors. |

### E6. GlioTrace invasion sub-study (exploratory)

| Item | Specification |
| --- | --- |
| Question | Does CDK4/6 inhibition change the invasive phenotype or state transitions in ex vivo PDCX slices? |
| Models | Three CDKN2A-deleted PDCX models, two slices per condition. |
| Perturbation | Vehicle versus the same tool compound. |
| Readout | Fraction of tracked cells in one of the four named migration behaviours (Crowded excluded); empirical transition entropy. |
| Status | Exploratory. It cannot pass the dependency gate, the delivery gate, or a safety gate. It needs its own prediction lock before it starts. |
| Limit | A morphology state is not a genetic clone. The slice is mouse-hosted and lacks a human adaptive immune system. |

## 4. Controls

Every experiment includes:

- a non-targeting sgRNA control in the same donor and batch;
- a vehicle-only arm;
- a CDKN2A-intact isogenic or genotype-matched comparator;
- an RB1-altered or CDK4/6-insensitive control;
- a normal astrocyte or neural progenitor comparator at matched exposure;
- a batch positive control that the laboratory has already validated;
- a negative-control prediction that is expected to fail, to test the pipeline's
  ability to report failure.

## 5. Analysis plan

- The unit of analysis is the donor, not the well.
- Report every donor, including donors that contradict the prediction.
- Report the median and the full range. Do not pool donors to hide opposite
  directions.
- A direction claim needs at least two of three deleted donors.
- Do not change a threshold after unblinding. A new threshold is a new
  experiment and a new lock.
- Do not use a p-value as the only evidence. Report the effect size and the
  donor-level pattern.
- Pre-specify excluded models and the reason. Do not drop a donor after seeing
  the result.

## 6. What this plan cannot show

- It cannot show that a drug reaches infiltrating tumour in a human brain. No
  brain exposure is measured.
- It cannot show target engagement in human tumour tissue. E2 measures cells in
  culture.
- It cannot show clinical benefit, durable remission, or a cure.
- It cannot establish that CDK4/6 is a valid target for any patient.
- It cannot support a dose, schedule, regimen, combination, or patient
  selection.

The delivery gate and the clinical question remain open after a positive E1-E5.

## 7. Decision rules

| Outcome | Decision |
| --- | --- |
| Locked primary prediction met in E1 and E5 | Candidate becomes `independently_replicated`; the preclinical package still needs tissue exposure, escape, normal-cell, and recorded clonal-coverage evidence. |
| Prediction met in E1 only | Candidate stays `experimentally_observed`; replication is required. |
| Locked failure criterion met | Hypothesis falsified. Record the negative result. Do not retune the model or the threshold. A revised hypothesis is a new experiment and a new lock. |
| Technical failure | No promotion. Repeat only after the quality-control failure is corrected and recorded. |
| Normal-cell toxicity at every effective concentration | Safety gate fails. The candidate is rejected as specified. |

## 8. Governance

- Ethics approval and consent, or another lawful basis, before sample use.
- A data-use agreement and secure storage for patient data.
- A named neuro-oncology, pathology, and laboratory collaborator.
- Biosafety approval for viral and xenotransplant work.
- A pre-specified analysis and stopping rule.
- Independent review before any clinical claim.
- No clinical decision, dose, or regimen is an output of this plan.

## 9. What would make this plan real

1. A named laboratory partner and a signed material-transfer agreement.
2. Confirmed CDKN2A and IDH status for every model.
3. A pilot batch that passes the editing and assay quality controls.
4. The prediction lock filed with the independent custodian before unblinding.
5. A results file that passes `GBM_EXPERIMENTAL_RESULTS_SCHEMA.json`.

Until then, `GBM_EXPERIMENTAL_RESULTS.json` stays empty. No placeholder result is
written into it.
