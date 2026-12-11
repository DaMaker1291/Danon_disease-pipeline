# GBM clinical data protocol

**Status:** data-readiness and target-trial protocol. Not a clinical trial
protocol, not an ethics submission, and not a statistical analysis plan for an
approved study.
**Scope:** adult-type glioblastoma, IDH-wildtype, newly diagnosed and recurrent
disease analysed separately.

This protocol builds on `CLINICAL_DATA_PROTOCOL.md` and adds the GBM-specific
rules. The field definitions are in `GBM_CLINICAL_DATA_DICTIONARY.md`; the
endpoint validation is in `GBM_SURVIVAL_VALIDATION_PROTOCOL.md`.

## 1. Purpose

The protocol answers one question:

> Can a governed cohort support a pre-specified comparison of treatment
> strategies in adult-type glioblastoma without hiding selection, confounding,
> or informative censoring?

It does not ask whether the simulator is accurate. It does not authorise a
treatment recommendation.

## 2. Target population

Eligibility follows the executable boundary:

- age 18 years or older at diagnosis;
- diffuse astrocytic glioma, IDH-wildtype;
- at least one WHO CNS5 glioblastoma-defining feature;
- no IDH-mutant grade 4 astrocytoma, H3 K27M midline glioma, or paediatric
  high-grade glioma;
- exactly one setting: newly diagnosed or recurrent.

Exclusions are pre-specified and counted. A case is never dropped silently.

## 3. Time zero

| Setting | Time zero | Baseline imaging |
| --- | --- | --- |
| Newly diagnosed | Diagnosis date, before surgery and first-line treatment | The post-radiotherapy MRI is the response baseline, per RANO 2.0 |
| Recurrent | Date that recurrence is documented | The scan that documents recurrence, with the prior scan for comparison |

Every measurement is classified as pre-treatment, on-treatment, or
post-progression relative to time zero. A cohort without a line-start anchor
cannot support a comparative analysis.

## 4. Treatment strategies

A strategy is defined by what was received and when, not by a label:

- standard first-line care: maximal safe resection, radiotherapy with
  concurrent temozolomide, maintenance temozolomide where given;
- a pre-specified experimental strategy added to, or compared with, that
  baseline;
- a recurrent-line strategy, analysed in the recurrent cohort only.

A contrast is admissible only when both strategies are observable and the
assignment mechanism can be described. "Drug A versus drug B" without the
selection reasons is a correlation, not a causal contrast.

The platform does not invent a regimen. A strategy that cannot be observed is a
research question, not an analysis.

## 5. Endpoints

**Primary:** overall survival from time zero.

**Secondary:**

- progression-free survival, using the RANO 2.0 rule and the same assessment
  schedule across strategies;
- objective response and disease control, with the RANO category and the
  confirmation rule;
- toxicity by CTCAE term and grade;
- quality of life, if a validated instrument and a completion schedule exist;
- treatment discontinuation and its reason.

A radiographic response is not a survival benefit. A biomarker change is not a
clinical benefit.

## 6. RANO 2.0 and pseudoprogression

Rules the cohort build must enforce:

1. In newly diagnosed disease, the first post-radiotherapy MRI is the baseline
   for response assessment.
2. A suspected progression in the early post-radiotherapy period needs
   confirmation. It is not automatically treatment failure.
3. A new enhancement is interpreted with the radiotherapy field, the steroid
   dose, the clinical status, and the interval from radiotherapy.
4. Pseudoprogression and radiation necrosis are recorded as suspicions with the
   evidence, not as diagnoses unless tissue confirms them.
5. The same RANO rule and the same scan schedule are used in both strategies.
6. A patient who starts a new line before confirmation is censored at the
   analysis rule stated in the plan, not at the new line by convenience.

The protocol records the RANO version and the confirmation window in the
analysis plan. It does not treat every increase in enhancement as failure.

## 7. Confounding and selection

Pre-specified adjustment candidates:

- age and performance status;
- MGMT promoter status;
- extent of resection;
- molecular features;
- treatment era and institution;
- steroid exposure;
- baseline tumour volume;
- the reason the strategy was chosen.

Time-varying confounding is recorded when treatment changes over time. A
target-trial emulation states the eligibility, treatment strategies, assignment,
time zero, follow-up, outcome, and adjustment set before estimation.

Positivity is checked: a strategy that no patient in a stratum received cannot
be compared within that stratum. The analysis reports the empty strata.

## 8. Censoring and missing data

- Overall survival is censored at last follow-up only when the patient is known
  alive.
- Progression-free survival is censored at the last adequate assessment.
- Treatment switching is recorded. A switcher is not silently kept in the
  original arm.
- Informative discontinuation is a sensitivity analysis, not a default
  censoring rule.
- Missing baseline covariates are reported. Multiple imputation is allowed only
  under a stated missing-at-random assumption, with a complete-case comparison.
- Missing imaging is not a stable-disease scan.

Every analysis reports the number of patients at risk, the number censored, and
the reason for each censoring category.

## 9. Data sources and governance

Candidate sources:

| Source | What it can provide | Current status in this tree |
| --- | --- | --- |
| GDC / TCGA-GBM | Clinical and molecular data, OS and progression | Cached clinical cohort: 617 cases; 593 with OS; median 427 days |
| GLASS | Paired primary and recurrent molecular specimens | 1,686 mutation rows, 281 patients, 543 specimens, 248 pairs; no imaging |
| BraTS / UPENN-GBM | Imaging and expert segmentation | Committed fixtures and benchmark artifacts |
| CFB-GBM | Longitudinal MRI manifest | 393 pairs over 168 patients; 0 images downloaded |
| LUMIERE | Longitudinal MRI and RANO timepoints | 91 patients; automated masks, not expert; refused as an expert-geometry cohort |
| Ivy GAP | Spatial regional expression | Not present in this tree |
| CPTAC | Proteogenomic GBM data | Not present in this tree |
| Institutional cohort | Linked treatment, imaging, outcome, toxicity | Absent; needs a data-use agreement and a named steward |

No controlled data are downloaded without a data-use agreement. Every dataset
keeps its licence, attestation, and checksum. A model trained on a synthetic
cohort is labelled synthetic, even if its inputs resemble a real cohort.

## 10. Analysis plan requirements

Before estimation, the plan states:

- the population and the setting;
- time zero and the follow-up rule;
- the strategies and the assignment mechanism;
- the primary endpoint and the effect measure;
- the adjustment set and the positivity check;
- the censoring and switching rules;
- the missing-data rule;
- the sensitivity analyses and the negative controls;
- the subgroups, limited to pre-specified strata;
- the stopping and reporting rules.

A negative control outcome and a negative control exposure are included where
the data permit. A synthetic benchmark is reported separately and is never
called real-world validation.

## 11. What this protocol cannot establish

- That a treatment causes a survival benefit without a valid design.
- That a prognostic model is a treatment-effect model.
- That a cohort is representative because it is large.
- That a registry entry is a therapy.
- That a model output is a clinical recommendation.

## 12. Current status

No governed, linked GBM cohort is present. The recorded TCGA-GBM cohort supports
prognostic reconstruction, not a treatment-effect estimate. The imaging census
finds 0 licensed real slices with expert masks. The protocol is ready for a
collaborator and a data-use agreement; it is not a study.
