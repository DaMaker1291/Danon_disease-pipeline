# GBM known limitations

**Status as of 2026-12-11.** This file lists what the platform cannot support.
It is not a disclaimer at the end of a result; it is an input to planning.

## 1. No clinical benefit has been shown

The platform has not treated a patient, predicted an individual patient's
course, or shown that any intervention improves survival or quality of life.
`clinical_benefit` and `engine_predicts_patients` remain `UNKNOWN`.

A simulation result is not a patient result. A model that reproduces a published
median is not a validated model.

## 2. The 80% seven-year aspiration is not supported

Current evidence does not support an 80% seven-year overall survival rate in
adult-type glioblastoma. The figure is a long-term research aspiration, not a
target, a promise, or a model output.

No 84-month follow-up cohort is present in this tree. A survival estimate at 84
months from a shorter cohort is an extrapolation, and it is labelled as one.

## 3. No licensed real imaging cohort with expert masks

The census records **0** licensed real slices with expert masks. Therefore the
geometry checks run on a fixture as a format test, not on a real patient slice.

| Source | What is present | What blocks it |
| --- | --- | --- |
| CFB-GBM | Manifest with 393 pairs over 168 patients | 0 images downloaded |
| LUMIERE | 91 patients, 2,487 images, 616 expert RANO timepoints | Masks are automated, so a Dice is model-versus-model; expert asset is a response class, not a segmentation |
| MU-Glioma-Post | 203 subjects, 596 post-treatment timepoints | 0 records retrieved from this machine |
| BraTS / UPENN-GBM | Committed fixtures and benchmark artifacts | Small number of cases; not a licensed cohort |
| Ivy GAP | Not present in this tree | No local copy; access and licence not established |
| CPTAC | Not present in this tree | No local copy; access and licence not established |

The licensed-cohort adapter refuses a real slice without an attestation, a
checksum, and a declared geometry. That is the correct behaviour while no real
slice exists.

## 4. No linked treatment-outcome cohort

The TCGA-GBM clinical cohort supports a prognostic reconstruction: 617 cases,
593 with overall survival, median 427 days. It does not pair baseline biology,
treatment exposure, follow-up biology, and outcome in a way that supports a
treatment-effect estimate.

The repository-wide linkage audit finds 0 of 551 audited cohorts linking all
five components. A prognostic model is not a treatment-effect model.

## 5. The engine is not clone-resolved

`danon/evosteer.py` is a two-population sensitive/resistant density model. It
has:

- no clone identity, parent identity, genotype, or event ledger;
- no cellular-state dimension;
- no immune, vascular, ECM, or neural cell types;
- no radiotherapy or resection term;
- no measured patient lineage.

A "resistant population" is an aggregate density, not a set of clones. A spatial
connected component is not a clone.

## 6. Pharmacology is label-anchored and partly assumed

Temozolomide PK reproduces the label Cmax within 1.82% and the AUC identity
within 0.03%. That is an anchor check, not validation. The absorption half-life
is declared; the PD parameters are assumed; there is no measured brain
concentration, no efflux model, and no patient concentration.

The assumed PD EC50 is 1.0 mg/L (about 5.15 uM), which is about 26.2× below the
exact-only median of the cached cell-line IC50 set (134.97 uM). A cell-line IC50
is not an in-vivo effect-compartment EC50.

## 7. Toxicity is a declared screen, not CTCAE data

The acute ANC screen uses the temozolomide label's 1.5 x 10^9/L floor. In the
recorded eradication grid, the full-dose MTD arm spends 340 of 365 days below
that floor, with a modelled nadir of 0.0; equal-toxicity arms spend 0 days below
it. These are model outputs.

There is no CTCAE-grade dataset, no neurotoxicity model, and no measured
patient safety profile. The screen is not clinical decision support.

## 8. The grid is a measured source of error

The shipped label decimation does not implement the documented block vote:

- documented block vote: Dice 0.9310 against source occupancy, −1.22% volume;
- shipped `realdata._decimate_labels`: Dice 0.3905, 0 of 200 fully-tumour cubes
  sent to their own engine voxel;
- derived engine-ready volumes: 1 mm header over 48 mm3 voxels, understating
  physical volume by 48×;
- block-max upload path: +32.91% tumour volume.

At fixed physical diffusivity, the 3.63 mm grid shifts MTD PFS by −32.43%,
which is 0.79× that cohort's own seed-to-seed spread (41.23%), and day-365
burden by +43.5% under MTD, which is 1.62× the spread. The PFS shift alone is
below the model's noise; the burden shift is above it.

## 9. The hypothesis registry is not a treatment list

`GBM_RESISTANCE_REGISTRY.json` contains 20 research hypotheses. All 20 have
`clinical_actionability: false` and `not_a_recommendation: true`. The loader
refuses an entry that claims actionability, carries a regimen key, lacks a
falsifier, or cites a missing artifact.

The SurVaxM and B7-H3 entries are early-phase observations. SurVaxM did not meet
its primary endpoint (HR 0.75, 95% CI 0.54-1.03, p=0.076); the 65-and-under
subgroup result needs independent replication. B7-H3 CAR-T is a 15-patient phase
1 trial with serious adverse events and no randomised comparison. Neither is an
approved therapy.

**The six-gate discovery registry adds a stricter test.**
`GBM_TARGET_EVIDENCE_REGISTRY.json` holds 10 target-modality candidates. Every
`biological_dependency` gate is `not_assessed`: no in-tree functional experiment
exists. No in-tree measurement of brain exposure or target engagement exists
either, so no spatial-coverage or engagement gate passes. Nine candidates are
held for missing evidence. The EGFR antibody-drug conjugate entry is rejected
because its delivery gate failed. No candidate advances to experimental
validation. A citation is recorded as cited; it never becomes in-tree
measurement.

**The experimental layer records evidence but adds none.**
`danon/gbm/experiment.py` freezes a prediction into a SHA-256 lock, accepts only
`measured_experiment` results, and promotes through five levels. The shipped
`GBM_EXPERIMENTAL_RESULTS.json` is empty. The first candidate-specific plan is
locked at `experiments/prediction_locks/cdk4_6_dependency_exp1.json`, but there
is no partner, sample, or assay. A lock is a commitment to a test, not a result.
The promotion ceiling is `validated_preclinical_vulnerability`. That package
requires a replicated dependency, clonal coverage, target engagement, tissue
exposure, escape, and normal-cell evidence. No laboratory input can reach
`clinically_evaluated`; that label requires a governed clinical study, which
does not exist here.

**GlioTrace is audited, not installed.** `GLIOTRACE_INTEGRATION_AUDIT.md`
verifies the paper (doi:10.1038/s41467-026-78908-9) and the Apache-2.0 repository.
The adapter in `danon/gbm/gliotrace.py` reads a CSV export of the per-cell track
table, not images, and is tested only on a synthetic fixture. It does not use
the fitted Hidden Markov model, does not calibrate pixels, and cannot show human
brain exposure or clinical benefit. A morphology state is not a clone.

## 10. The 74-claim registry is unchanged by this layer

The new GBM documents and code are not added to `claims/*.yaml`. The claims gate
still audits the existing 74 claims. A statement in a GBM document is not a
claim-registry entry until a check is written for it and the gate passes.

This is a gap in integration, not a licence to quote the new documents as
audited claims.

## 11. No regulatory status

Nothing has been submitted to a regulator. The platform is not a cleared device
and is not clinical decision support. Any use that drives a clinical decision
would require a regulatory route and evidence this repository does not have.

## 12. Data governance is incomplete

There is no signed data-use agreement, no ethics approval, no named clinical
steward, and no prospective cohort. Public or de-identified data are not a
substitute for a governed cohort.

## 13. What would reduce each limitation

| Limitation | What would reduce it |
| --- | --- |
| No clinical benefit | A prospective comparative study with independent replication |
| 80% unsupported | 84-month follow-up in a defined population; no tuning |
| No real imaging cohort | A licensed cohort with expert masks at two timepoints |
| No linked cohort | A governed cohort with baseline, treatment, follow-up, outcome |
| No clone model | A conservation-tested clone simulator with a prediction lock |
| No measured brain PK | Measured concentrations and target engagement in an independent system |
| No CTCAE data | Serial labs, CTCAE grades, dose modifications, stop reasons |
| Grid error | The documented block vote, scaled spacing, and a convergence check |
| Registry is a list | A locked prediction and an experimental test for each entry |
| No functional target evidence | A controlled perturbation in two patient-derived models, with rescue |
| No measured experimental result | A locked prediction and a measured result from two donors, including an independent site |
| GlioTrace not installed | A pinned installation, a real export, and agreement with manual annotation |
| No brain exposure or engagement data | Measured tumour concentration and a pharmacodynamic readout |
| Claims not integrated | A check per new claim and a passing claims gate |
| No regulatory status | A regulatory route, only after the evidence exists |
| No governance | A data-use agreement, ethics approval, and a named steward |

## 14. What the platform refuses to do

- Recommend a dose, schedule, regimen, or patient-specific combination.
- Call a morphology state a genetic clone.
- Treat a passed software gate as treatment efficacy.
- Control a device or write to a clinical system.
- Present a simulation as a patient result.
- Call undetectable burden eradication.
- Call a model-versus-model Dice a validation.
- Pool IDH-mutant grade 4 astrocytoma or paediatric glioma with glioblastoma.
- Tune a survival model to a fixed percentage.
- Treat a registry hypothesis as an approved therapy.

## 15. Patient-facing statement

If this research is motivated by a person with glioblastoma, this platform must
not delay or replace a specialist neuro-oncology team's decisions or access to
established clinical trials. The platform is a research tool. It is not a
treatment.
