# Translational validation roadmap

**Status as of 2026-11-12.** This roadmap describes the evidence required to
move from a synthetic research platform to a clinical utility claim. It is not
a timeline, a regulatory submission, or a promise of benefit. No stage may be
skipped, and a synthetic result cannot be promoted into a patient
recommendation.

## 1. The seven stages

| Stage | Required achievement | Current status | Blocking evidence |
| --- | --- | --- | --- |
| 1. Mathematical and synthetic validation | Correct implementation; pre-declared gates; negative controls | **Partial** | Biology-stress coverage 0.667 < 0.70; envelope abstention failed; model-average stress failed; promotion withheld |
| 2. Independent retrospective validation | Held-out real cohort; calibration and discrimination; no leakage | **Blocked** | 0 of 551 audited cohorts link all five; no line-level treatment/outcome cohort |
| 3. Laboratory biological validation | Blinded prediction vs patient-derived experiment | **Not started** | No organoid/explant/PDPC/PDX collaboration; no prediction-lock protocol |
| 4. Prospective silent evaluation | Consecutive patients; predictions locked before outcome; clinician oversight | **Not started** | No ethics/DUA, no site, no sponsor |
| 5. Early clinical evaluation | Usability/safety with clinician oversight; no autonomous action | **Not started** | No regulated software, no clinical workflow study |
| 6. Randomized clinical utility | Patient outcomes with vs without the tool | **Not started** | No trial, no endpoint, no sponsor |
| 7. Multi-centre replication and regulated deployment | Replication across sites/populations; lifecycle monitoring | **Not started** | No multi-site data, no regulatory pathway |

## 2. Stage 1 — mathematical and synthetic validation

### What must be true

- The engine's numerical claims are reproducible.
- Pre-declared gates are met on synthetic ground truth, including negative
  controls and out-of-envelope behavior.
- The model abstains when its assumptions fail.
- No model is promoted while a critical gate fails.

### Current evidence

- `outputs_real/evocast_validation.json`: **DO NOT PROMOTE**.
- Failed gates: biology-stress coverage 0.667 (threshold 0.70), envelope
  abstention (no acceptable configuration), model-average stress (five of ten
  rows).
- Causal benchmark: AIPW recovers a known ATE under specified assumptions; with
  unmeasured confounding every estimator is biased (+0.451 to +0.902). This is
  estimator evidence, not cancer-model evidence.
- PK/PD: label-anchored PK; assumed PD; equal-toxicity comparison is
  model-conditional; matched doses are sensitive to PD assumptions.
- Eradication benchmark: pre-declared logic and 18 tests exist; the production
  artifact reports `ERADICATION_ONLY_IN_THE_NO_RESISTANCE_CONTROL`. No
  seeded-resistance scenario eliminated resistant cells, so there is no
  resistance-overcoming hypothesis to carry forward. Synthetic ground truth,
  not biological validation.

### Exit criteria

- Every critical gate passes on a locked synthetic test, including a negative
  control that must fail.
- The abstention behavior is measured on valid and invalid inputs.
- The result is reproducible from a committed command and seed.
- The evidence is labelled synthetic and cannot promote the clinical claim.

**Stage 1 is not complete.** The failed gates remain failed.

## 3. Stage 2 — independent retrospective validation

### What must be true

- A governed cohort with patient-level linkage of pre-treatment state,
  treatment and timing, follow-up, outcome and confounders.
- A pre-registered analysis plan and a locked external split.
- Calibration and discrimination reported together; no leakage; no tuning on the
  test set.
- A negative-control outcome and a sensitivity analysis for unmeasured
  confounding.

### Current evidence

- The linkage audit found **0 of 551** cohorts with all five elements; the
  binding gap is treatment + timing (2/551).
- 44 cohorts have a collection anchor and serial sampling; **none** also has a
  treatment start.
- 493 cohorts were never probed for serial sampling; absence is not inferred.
- TCGA-GBM provides prognostic discrimination (C=0.656) but no treatment-effect
  linkage.
- GLASS provides molecular change but no treatment/outcome join.

### Exit criteria

- A cohort passes the readiness gates in
  [`CLINICAL_DATA_PROTOCOL.md`](CLINICAL_DATA_PROTOCOL.md).
- The pre-registered model is evaluated on a held-out site or period.
- The result is reproducible and the failures are reported.
- No clinical utility claim is made.

**Stage 2 is blocked.** The next step is a partnership, not a new model.

## 4. Stage 3 — laboratory biological validation

### What must be true

- Appropriately consented patient-derived samples.
- A biological system matched to the question (organoid/explant/PDPC/PDX; each
  has limitations).
- Predictions timestamped and locked **before** the experimental result is
  revealed.
- An independently designed, quality-controlled assay.
- A pre-specified comparison between predicted and observed resistance/
  response.

### What this can and cannot establish

It can test whether the model's predicted resistant populations or drug
responses appear in an experimental system. It cannot establish that an
organoid predicts a patient's response, that the tumour microenvironment is
represented, or that a clinical benefit follows.

### Current status

Not started. No samples, no assay, no collaboration, no prediction-lock
protocol.

### Exit criteria

- At least one pre-registered prediction is locked and compared with a blinded
  assay.
- The result is reported whether it confirms or refutes the prediction.
- The system's limitations (immune/stromal absence, assay variability) are
  stated.

## 5. Stage 4 — prospective silent evaluation

### What must be true

- Ethics approval, consent/waiver, data protection.
- Consecutive patients, not a convenience sample.
- Predictions locked before the outcome is known.
- Clinicians do not act on the prediction.
- Pre-specified endpoints and a monitoring/safety plan.

### Current status

Not started. No site, sponsor, protocol or approval.

### Exit criteria

- The pre-registered predictions are compared with observed outcomes.
- Calibration/discrimination and workflow feasibility are reported.
- No claim of benefit; the study is designed to detect harm and failure.

## 6. Stage 5 — early clinical evaluation

### What must be true

- A regulated/oversight-approved software configuration.
- Clinician oversight; no autonomous recommendation.
- Usability, safety, and decision-change endpoints.
- A pre-specified stop rule for harm or degraded performance.

### Current status

Not started. The repository's outputs are research artifacts, not a cleared
device or clinical decision support.

### Exit criteria

- The tool is safe and usable in the intended workflow.
- Decision changes are measured, not assumed to be beneficial.
- Patient outcomes are secondary/exploratory until a randomized utility study.

## 7. Stage 6 — randomized clinical utility

### What must be true

- A randomized comparison of care with vs without the tool.
- A patient-relevant primary endpoint (survival, progression-free survival,
  quality of life, or a justified composite).
- Adequate power, pre-registration, independent monitoring.
- Intention-to-treat and safety analyses.

### Current status

Not started. No trial, no endpoint, no sponsor.

### Exit criteria

- The trial reports a clinically meaningful benefit without unacceptable harm.
- The result replicates; a surrogate endpoint alone is not sufficient.

## 8. Stage 7 — multi-centre replication and regulated deployment

### What must be true

- Replication across sites and populations.
- Long-term performance monitoring, drift detection, and update control.
- Regulatory pathway and post-market surveillance.
- Data governance and equity monitoring.

### Current status

Not started. No multi-site data, no regulatory submission, no post-market plan.

## 9. Cross-cutting gates

| Gate | Applies to | Rule |
| --- | --- | --- |
| Evidence separation | All stages | Synthetic, retrospective, experimental and clinical evidence are stored and reported separately |
| No promotion with failed gates | 1–2 | A failed critical gate blocks the next stage |
| Prediction lock | 3–4 | Predictions are timestamped before outcomes |
| No outcome tuning | 2–3 | Model parameters are not tuned on the test outcome |
| Negative control | 1–4 | A control that should fail must fail |
| Abstention | 1–5 | Out-of-support inputs return a refusal, not a number |
| Clinical oversight | 4–6 | No autonomous treatment recommendation |
| Patient outcome | 6 | The ultimate measure is patient benefit, not model performance |

## 10. Current blockers

1. **Linkage:** 0/551 cohorts link all five; treatment + timing 2/551.
2. **Cohort:** no governed longitudinal treatment/outcome dataset.
3. **Collaborator:** no named oncology/data partner.
4. **Pharmacology:** no measured patient PK, in-vivo PD or clinical toxicity;
   label-anchored PK, assumed in-vivo PD, and cell-line potency only.
5. **Experimental bridge:** no organoid/explant/PDPC/PDX predictions.
6. **Governance:** no ethics/DUA, no prospective protocol.
7. **Clinical utility:** no prospective or randomized evaluation.
8. **Regulatory:** no device pathway, no submission, no post-market plan.

## 11. What can be done now

- Keep the synthetic bench reproducible; preserve failed gates.
- Preserve the completed eradication benchmark artifact; do not retune it.
- Build the clinical-data readiness validator and schema.
- Write the data request and partnership materials.
- Run synthetic parameter-recovery and negative-control studies for the
  pharmacology plan.
- Refuse clinical claims; report `clinical_benefit: UNKNOWN`.

## 12. What requires a partnership

- Any real cohort with treatment and outcome.
- Any measured PK/PD/toxicity data.
- Any patient-derived experimental validation.
- Any prospective or randomized evaluation.
- Any regulatory or clinical deployment.

## 13. Reporting standards

The programme should follow, as guidance rather than certification:

- **TRIPOD+AI** for prediction-model development and validation reporting.
- **DECIDE-AI** for early live clinical evaluation of AI decision support.
- **Good Machine Learning Practice** principles for representative data,
  independent testing, human-AI interaction, and lifecycle monitoring.

None of these is a substitute for a protocol, ethics approval, a sponsor, or a
regulatory pathway. Mentioning them does not establish compliance.

## 14. Success criterion

The success criterion is not a better simulation score. It is a reproducible
scientific programme that can generate a treatment hypothesis, test it against
independent biology, and then test whether acting on it improves a patient
outcome without unacceptable harm.

Until Stage 6 reports, `clinical_benefit` remains `UNKNOWN`.
