# GBM clinical data dictionary

**Status:** field specification for the indication-specific cohort.
**Version:** 1.0.0 (2026-12-09).
**Rule:** a field is usable only when its provenance, unit, and missingness are
recorded. A blank field is not a zero, a normal value, or a negative result.

## 1. Conventions

- Dates use ISO-8601 (`YYYY-MM-DD`). Times use UTC when a time is recorded.
- Ages are in years at diagnosis. Survival is in months from the defined time
  zero, computed from dates, never typed as a rounded value.
- Units are explicit in the field name or the value object. No unitless dose,
  concentration, or volume is admitted.
- Core diagnosis fields are coded values, not free text. A free-text report can
  be attached, but it does not populate a coded field.
- Every field carries a provenance record: source system, extraction date,
  licence or attestation, and a checksum where a file is involved.
- Missingness uses one of: `NOT_COLLECTED`, `NOT_APPLICABLE`, `ASSAY_FAILED`,
  `BELOW_LOD`, `REDACTED`, `PENDING`.

## 2. Identity and episode

| Field | Type | Unit / values | Required | Notes |
| --- | --- | --- | --- | --- |
| `patient_id` | string | site-scoped pseudonym | yes | Never a name or medical record number in this repository. |
| `case_id` | string | unique within cohort | yes | The admission identifier. |
| `site_id` | string | registry code | yes | Needed for clustering and external validation. |
| `age_at_diagnosis_years` | number | years | yes | Admission refuses age below 18. |
| `sex_at_birth` | enum | female, male, unknown | yes | Recorded, not used as a molecular variable. |
| `diagnosis_date` | date | ISO-8601 | yes | Time zero for newly diagnosed disease. |
| `last_follow_up_date` | date | ISO-8601 | yes | Censoring date when no death is recorded. |
| `vital_status` | enum | alive, dead, unknown | yes | `unknown` is analysed as censored only with a stated rule. |
| `death_date` | date or missing | ISO-8601 | if dead | Cause of death is a separate field. |

## 3. Diagnosis and molecular entity

| Field | Type | Unit / values | Required | Notes |
| --- | --- | --- | --- | --- |
| `entity` | enum | `glioblastoma_idh_wildtype` | yes | Any other entity is outside this cohort. |
| `histology` | enum | diffuse astrocytic glioma, astrocytoma IDH-mutant, diffuse midline glioma H3 K27M, paediatric high-grade glioma, other | yes | Admission refuses all but the first. |
| `who_grade` | integer | 2, 3, 4 | yes | Grade 4 or unrecorded with a defining feature. |
| `idh_status` | enum | wildtype, mutant, not_assessed | yes | `not_assessed` is refused. |
| `idh_assay` | string | assay name/version | if assessed | Required provenance for the result. |
| `h3_k27m` | enum | positive, negative, not_tested | yes | Positive excludes the case. |
| `one_p_nineteen_q` | enum | codeleted, intact, not_tested | yes | Codeleted excludes the case. |
| `microvascular_proliferation` | boolean or missing | present/absent | recommended | One of five defining features. |
| `necrosis` | boolean or missing | present/absent | recommended | One of five defining features. |
| `tert_promoter_mutation` | enum | positive, negative, not_tested | recommended | One of five defining features. |
| `egfr_amplification` | enum | amplified, not_amplified, not_tested | recommended | One of five defining features. |
| `chr7_gain_chr10_loss` | enum | present, absent, not_tested | recommended | One of five defining features. |
| `mgmt_status` | enum | methylated, unmethylated, indeterminate | yes | A stratum, not an admission criterion. |
| `mgmt_assay` | string | method and cutoff | if known | A result without an assay is not usable. |
| `tumour_content_fraction` | number | 0-1 | if sequencing | Needed before any clone-fraction bound. |
| `central_review_status` | enum | reviewed, not_reviewed | recommended | Distinguishes a registry diagnosis from a reviewed one. |

At least one of the five defining features must be recorded for admission. The
feature fields may be `not_tested`; the admission rule needs one positive feature,
not five negative ones.

## 4. Disease setting and treatment history

| Field | Type | Unit / values | Required | Notes |
| --- | --- | --- | --- | --- |
| `setting` | enum | newly_diagnosed, recurrent | yes | A cohort has exactly one setting. |
| `prior_therapy_lines` | integer | count | yes | Zero for newly diagnosed. |
| `progression_documented` | boolean | true/false | for recurrent | A new lesion alone is not enough. |
| `progression_date` | date | ISO-8601 | for recurrent | Method of progression is a separate field. |
| `progression_method` | enum | imaging_rano, clinical, histologic, other | for recurrent | RANO assessment is defined in the protocol. |
| `surgery_date` | date | ISO-8601 | yes | First surgery for the setting. |
| `extent_of_resection` | enum | gross_total, subtotal, biopsy, unknown | yes | A pre-specified stratum. |
| `radiotherapy_start` | date | ISO-8601 | if given | Record dose, fractionation, and target. |
| `radiotherapy_dose_gy` | number | Gy | if given | Total dose, not a per-fraction value. |
| `temozolomide_start` | date | ISO-8601 | if given | Record concurrent versus maintenance. |
| `temozolomide_cycles` | integer | count | if given | A cycle definition must be recorded. |
| `ttfields_start` | date | ISO-8601 | if used | Record adherence if available. |
| `steroid_agent` | string | name | if used | Steroids change imaging and symptoms. |
| `steroid_dose_mg` | number | mg | if used | Record the dose and the date. |

Treatment fields describe what happened. They do not define a recommended
regimen, and this repository does not output one.

## 5. Imaging and response

| Field | Type | Unit / values | Required | Notes |
| --- | --- | --- | --- | --- |
| `scan_date` | date | ISO-8601 | yes | One row per scan. |
| `modality` | enum | mri_t1, mri_t1_gd, mri_t2, mri_flair, other | yes | Contrast status is explicit. |
| `timepoint` | enum | pre_op, post_op, post_rt_baseline, follow_up, suspected_progression, confirmed_progression | yes | RANO 2.0 timepoint. |
| `segmentation_source` | enum | expert, automated, mixed, none | yes | Automated masks are never credited as expert. |
| `segmentation_license` | string | licence or attestation id | yes | Required for a real slice. |
| `enhancing_volume_mm3` | number | mm3 | if segmented | Not a response category by itself. |
| `non_enhancing_volume_mm3` | number | mm3 | if segmented | Reported separately. |
| `rano_response` | enum | complete, partial, stable, progressive, not_evaluable | if assessed | Requires the protocol rules. |
| `pseudoprogression_suspected` | boolean | true/false | if applicable | A suspicion, not a diagnosis. |
| `steroid_at_scan` | boolean | true/false | recommended | Confounds volume and enhancement. |

An increase in enhancement is not automatically treatment failure. The early
post-radiotherapy period needs the confirmation rule in the clinical protocol.

## 6. Outcomes

| Field | Type | Unit / values | Required | Notes |
| --- | --- | --- | --- | --- |
| `overall_survival_months` | number | months | derived | From diagnosis to death or last follow-up. |
| `progression_free_survival_months` | number | months | derived | Uses the pre-specified progression rule. |
| `event_os` | boolean | true/false | derived | Death is the event. |
| `event_pfs` | boolean | true/false | derived | Progression or death, per protocol. |
| `cause_of_death` | enum | glioma, treatment, other, unknown | if dead | Separate from vital status. |
| `treatment_discontinued` | boolean | true/false | recommended | Reason is a separate field. |
| `discontinuation_reason` | enum | progression, toxicity, patient_choice, other | if stopped | Informative discontinuation matters. |

Overall survival is measured from diagnosis in the newly diagnosed cohort and
from the recurrence date in the recurrent cohort. The two are not pooled.

## 7. Toxicity

| Field | Type | Unit / values | Required | Notes |
| --- | --- | --- | --- | --- |
| `ctcae_term` | string | CTCAE term | per event | Use the current CTCAE version, recorded once. |
| `ctcae_grade` | integer | 1-5 | per event | Grade 5 is death. |
| `ae_start_date` | date | ISO-8601 | per event | Relation to treatment is a separate field. |
| `ae_relatedness` | enum | related, possibly, unrelated, unknown | per event | Investigator assessment. |
| `anc_nadir_1e9_l` | number | 10^9/L | if measured | A lab value, not a grade. |
| `platelet_nadir_1e9_l` | number | 10^9/L | if measured | A lab value, not a grade. |
| `neurotoxicity` | boolean | true/false | recommended | Seizure, oedema, raised intracranial pressure. |
| `dose_modification` | string | reason and action | if any | Do not infer from the grade alone. |

A toxicity model must reproduce these measured events before it can claim a
safety advantage. The repository's ANC screen is a declared threshold, not
CTCAE data.

## 8. Provenance record

Every field, or every file that carries a group of fields, carries:

- source system and custodian;
- licence, data-use agreement, or attestation identifier;
- extraction date and extractor version;
- checksum (SHA-256) for a file;
- whether the value is measured, transcribed, derived, or assumed.

A value marked assumed is not a measurement. A derived value is reproducible
from the fields named beside it.

## 9. Validation rules for a cohort build

1. Age is at least 18; entity is IDH-wildtype glioblastoma.
2. Exactly one setting; no mixed cohort.
3. Diagnosis date is before treatment start; treatment start is before
   progression; progression is before death.
4. A recurrent case has a prior line and documented progression.
5. A scan marked `post_rt_baseline` follows radiotherapy.
6. A segmentation marked expert has an attestation and a checksum.
7. Every missing value has a missingness code.
8. No outcome field is used as an input to a model that predicts that outcome.
9. No fitted parameter is tuned against the survival endpoint it will later be
   evaluated on.

These rules are checked when a cohort is built. A cohort that fails them is not
silently cleaned; it is reported with the failing field and case.

## 10. Relationship to the protocol and the code

- Cohort governance and target-trial design: `GBM_CLINICAL_DATA_PROTOCOL.md`.
- Survival endpoints and validation: `GBM_SURVIVAL_VALIDATION_PROTOCOL.md`.
- Indication admission: `GBM_INDICATION_SPEC.md`, `danon/gbm/indication.py`.
- Existing data-readiness documents: `CLINICAL_DATA_DICTIONARY.md`,
  `CLINICAL_DATA_PROTOCOL.md`, `DATA_PROVENANCE_REPORT.md`.
