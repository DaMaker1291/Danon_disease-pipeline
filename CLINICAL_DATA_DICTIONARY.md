# Clinical data dictionary

**Status:** specification only. No linked clinical treatment/outcome records
are bundled for this protocol; the repository does contain de-identified
research cohorts (TCGA-GBM, GLASS), which are inventoried separately and are
not a treatment-linked dataset. This dictionary defines the minimum
longitudinal dataset needed to test a treatment hypothesis; it does not
describe data that already exist.

The dictionary is indication-agnostic at the field level and is specialised by
the selected cohort (GBM/TMZ or mCRPC). It is designed so that a data steward can
answer "can this cohort support the analysis?" without opening free-text notes
or guessing at field semantics.

## 1. Conventions

- **Identifiers.** `study_id` and `subject_id` are pseudonymous. No names,
  medical-record numbers, addresses, dates of birth, or free-text identifiers.
  Dates may be shifted per patient; the shift must be constant within a patient
  and recorded in the provenance table.
- **Dates and times.** ISO 8601 (`YYYY-MM-DD` or with time zone). Every event
  has an event date and, where relevant, a time. Relative days are computed from
  a declared time zero, never silently substituted for a date.
- **Long format.** One row per event or measurement, not one wide row per
  patient. This preserves repeated measures and avoids losing time ordering.
- **Units.** Units are explicit and machine-readable. Dose is mg/m²/day for
  cytotoxic calendars; concentration is mg/L (equivalent to µg/mL); burden and
  lesion size use the cohort's declared unit.
- **Missingness codes.** `UNKNOWN` (not known), `NOT_COLLECTED` (field was not
  collected), `NOT_APPLICABLE` (the question does not apply), and
  `CENSORED` (follow-up ended before the event). These are different states and
  must not be collapsed into an empty string or zero.
- **Provenance tier.** Every value carries one of `OBSERVED`, `TRANSCRIBED`
  (from a published label/paper), `ESTIMATED`, `ASSUMED`, `SYNTHETIC`. A value
  without a tier is not admissible.
- **Verification.** `verification_status` is `VERIFIED` (checked against the
  source record), `UNVERIFIED` (entered but not checked), or `QUERIED` (a
  discrepancy is open). Analysis-ready data requires the fields marked
  `required` to be `VERIFIED` or explicitly handled in the missing-data plan.

## 2. Domain A — identity, linkage and baseline

| Field | Type | Required | Description | Allowed values / units | Provenance | Missingness |
| --- | --- | --- | --- | --- | --- | --- |
| `study_id` | string | yes | Cohort identifier | stable, no spaces | source system | not missing |
| `subject_id` | string | yes | Pseudonymous patient key | stable across all tables | source system | not missing |
| `site_id` | string | yes | Treating site | site code | source system | `UNKNOWN` allowed |
| `linkage_key_hash` | string | yes | Hash of the key used to join source tables | SHA-256 or equivalent | derived | not missing |
| `sex_at_birth` | enum | yes | Sex at birth | `female`, `male`, `intersex`, `UNKNOWN` | source record | `UNKNOWN` |
| `gender_identity` | enum | no | Self-reported gender, if collected | free controlled list | source record | `NOT_COLLECTED` |
| `age_at_diagnosis_years` | number | yes | Age at diagnosis | years, 0–120 | source record | `UNKNOWN` |
| `diagnosis_date` | date | yes | Initial diagnosis | ISO date | source record | `UNKNOWN` |
| `histology` | string | yes | Tumour histology | cohort-controlled vocabulary | pathology | `UNKNOWN` |
| `primary_site` | string | yes | Primary site | cohort vocabulary | source record | `UNKNOWN` |
| `stage_at_diagnosis` | string | yes | Stage | cohort vocabulary | source record | `UNKNOWN` |
| `performance_status` | enum | yes | ECOG at time zero | `0`, `1`, `2`, `3`, `4`, `UNKNOWN` | clinical record | `UNKNOWN` |
| `comorbidity_index` | number | no | Declared comorbidity score | score and version | clinical record | `NOT_COLLECTED` |
| `organ_function_baseline` | object | yes | Renal/hepatic/haematologic baseline | unit-bearing fields | labs | `UNKNOWN` |

**Why these fields.** `subject_id` is the linkage spine. Age, sex, histology,
stage and performance status are minimum adjustment variables; without them a
treatment comparison is unadjusted even if the treatment field is complete.

## 3. Domain B — molecular baseline

| Field | Type | Required | Description | Allowed values / units | Provenance | Missingness |
| --- | --- | --- | --- | --- | --- | --- |
| `specimen_id` | string | yes | Unique specimen key | stable | source | not missing |
| `specimen_type` | enum | yes | Tissue, blood, ctDNA, etc. | controlled vocabulary | pathology/lab | `UNKNOWN` |
| `collection_date` | date | yes | Specimen collection | ISO date | lab | `UNKNOWN` |
| `assay_name` | string | yes | Panel/platform | e.g. panel name, WES, WGS | lab | `UNKNOWN` |
| `assay_version` | string | no | Pipeline/panel version | version string | lab | `NOT_COLLECTED` |
| `limit_of_detection_vaf` | number | yes | Assay LoD | fraction | lab | `UNKNOWN` |
| `tumour_purity` | number | no | Pathologist/estimator purity | fraction 0–1 | pathology | `UNKNOWN` |
| `ploidy` | number | no | Copy-number ploidy | number | lab | `UNKNOWN` |
| `gene` | string | yes | Gene symbol | HGNC | lab | `UNKNOWN` |
| `variant` | string | yes | HGVS or cohort-controlled notation | text | lab | `UNKNOWN` |
| `variant_type` | enum | yes | SNV/indel/CNV/fusion/methylation | controlled | lab | `UNKNOWN` |
| `vaf` | number | yes | Variant allele fraction | fraction 0–1 | lab | `UNKNOWN` |
| `read_depth` | integer | yes | Depth at locus | reads | lab | `UNKNOWN` |
| `copy_number` | number | no | Copy number | copies | lab | `NOT_COLLECTED` |
| `clonality_call` | enum | no | Clonal/subclonal/unknown | controlled | analysis | `NOT_COLLECTED` |
| `actionability` | string | no | Declared actionability, with source | text + source | curation | `NOT_COLLECTED` |

**Rules.** A molecular result is tied to a specimen and a collection date.
A variant without depth or VAF is not usable for clone-fraction work. A
methylation or expression result is not interchangeable with a mutation.

## 4. Domain C — longitudinal molecular / ctDNA

| Field | Type | Required | Description | Allowed values / units | Provenance | Missingness |
| --- | --- | --- | --- | --- | --- | --- |
| `timepoint_id` | string | yes | Unique sample-time key | stable | source | not missing |
| `subject_id` | string | yes | Patient key | stable | source | not missing |
| `collection_date` | date | yes | Draw date | ISO date | lab | `UNKNOWN` |
| `days_from_time_zero` | integer | yes | Derived from declared time zero | days | derived | `UNKNOWN` |
| `assay_name` | string | yes | ctDNA/tissue assay | controlled | lab | `UNKNOWN` |
| `limit_of_detection_vaf` | number | yes | Assay LoD | fraction | lab | `UNKNOWN` |
| `gene` | string | yes | Gene | HGNC | lab | `UNKNOWN` |
| `variant` | string | yes | Variant | HGVS/controlled | lab | `UNKNOWN` |
| `vaf` | number | yes | Allele fraction | fraction 0–1 | lab | `UNKNOWN` |
| `read_depth` | integer | yes | Depth | reads | lab | `UNKNOWN` |
| `detected` | boolean | yes | Above assay LoD | true/false | lab | `UNKNOWN` |
| `shedding_proxy` | number | no | Tumour shedding proxy, if measured | declared unit | lab | `NOT_COLLECTED` |
| `sample_quality` | enum | yes | Pass/fail/insufficient | controlled | lab | `UNKNOWN` |

**Rules.** Undetected is not zero. A ctDNA result below the LoD is recorded as
`detected=false` with the LoD, not as `vaf=0`. A missing draw is
`NOT_COLLECTED`, not a zero. A ctDNA result is never interpreted as whole-tumour
eradication.

## 5. Domain D — imaging and response

| Field | Type | Required | Description | Allowed values / units | Provenance | Missingness |
| --- | --- | --- | --- | --- | --- | --- |
| `imaging_id` | string | yes | Unique study key | stable | source | not missing |
| `modality` | enum | yes | MRI/CT/PET/bone scan | controlled | source | `UNKNOWN` |
| `study_date` | date | yes | Scan date | ISO date | source | `UNKNOWN` |
| `lesion_id` | string | yes | Lesion key | stable | reader | `UNKNOWN` |
| `measurement_type` | enum | yes | 1D/2D/3D/volume | controlled | reader | `UNKNOWN` |
| `measurement_value` | number | yes | Lesion size/volume | mm, mm², mm³ | reader | `UNKNOWN` |
| `measurement_method` | string | yes | RANO/RECIST/other | controlled | reader | `UNKNOWN` |
| `segmentation_ref` | string | no | Mask/volume reference | file hash/path | derived | `NOT_COLLECTED` |
| `reader_id` | string | no | Reader or algorithm | pseudonymous | source | `NOT_COLLECTED` |
| `quality_flag` | enum | yes | Usable/limited/unusable | controlled | reader | `UNKNOWN` |
| `response_call` | enum | no | CR/PR/SD/PD/NE | per criteria | adjudication | `UNKNOWN` |

**Rules.** Progression requires a dated scan and a declared criterion. A
burden threshold in a simulator is not RECIST/RANO. Imaging without treatment
dates cannot be assigned to a line.

## 6. Domain E — treatment exposure

| Field | Type | Required | Description | Allowed values / units | Provenance | Missingness |
| --- | --- | --- | --- | --- | --- | --- |
| `treatment_line_id` | string | yes | Unique line key | stable | source | not missing |
| `subject_id` | string | yes | Patient key | stable | source | not missing |
| `line_number` | integer | yes | Line order | 1..n | source | `UNKNOWN` |
| `regimen_name` | string | yes | Regimen | cohort vocabulary | source | `UNKNOWN` |
| `agent_name` | string | yes | Agent(s) | RxNorm/cohort vocabulary | source | `UNKNOWN` |
| `agent_class` | string | no | Class | controlled | curation | `NOT_COLLECTED` |
| `start_date` | date | yes | Line start | ISO date | source | `UNKNOWN` |
| `end_date` | date | no | Line end | ISO date | source | `UNKNOWN` |
| `stop_reason` | enum | yes | Progression/toxicity/choice/loss | controlled | source | `UNKNOWN` |
| `dose_per_administration` | number | yes | Dose | mg, mg/m², etc. | source | `UNKNOWN` |
| `dose_unit` | string | yes | Unit | mg, mg/m² | source | `UNKNOWN` |
| `schedule_text` | string | yes | Calendar as written | text | source | `UNKNOWN` |
| `cycle_length_days` | integer | no | Cycle length | days | source | `UNKNOWN` |
| `planned_cycles` | integer | no | Planned cycles | count | source | `NOT_COLLECTED` |
| `delivered_cycles` | integer | no | Delivered cycles | count | source | `UNKNOWN` |
| `dose_reduction` | number | no | Relative reduction | fraction 0–1 | source | `NOT_COLLECTED` |
| `interruption_days` | integer | no | Days delayed | days | source | `NOT_COLLECTED` |
| `combination_flag` | boolean | yes | More than one agent | true/false | derived | not missing |
| `concurrent_medication` | string | no | Supportive/other therapy | controlled | source | `NOT_COLLECTED` |
| `treatment_selection_reason` | string | yes | Why this line was chosen | controlled + free note | clinician | `UNKNOWN` |

**Rules.** A line without a start date cannot be ordered against a specimen or
a scan. A dose without a unit is not a dose. A calendar written as "5/28" is
stored as a structured schedule, not only free text. A stop reason is required
to distinguish progression from toxicity and from patient choice.

## 7. Domain F — pharmacokinetics

| Field | Type | Required | Description | Allowed values / units | Provenance | Missingness |
| --- | --- | --- | --- | --- | --- | --- |
| `pk_sample_id` | string | yes | Unique sample | stable | lab | not missing |
| `subject_id` | string | yes | Patient key | stable | source | not missing |
| `treatment_line_id` | string | yes | Linked line | stable | source | `UNKNOWN` |
| `sample_datetime` | datetime | yes | Draw time with time zone | ISO 8601 | lab | `UNKNOWN` |
| `time_since_dose_h` | number | yes | Elapsed hours | hours | derived | `UNKNOWN` |
| `dose_given` | number | yes | Dose at that administration | mg/m² | source | `UNKNOWN` |
| `concentration` | number | yes | Measured concentration | mg/L | lab | `UNKNOWN` |
| `assay_lower_limit` | number | yes | Lower limit of quantification | mg/L | lab | `UNKNOWN` |
| `matrix` | enum | yes | Plasma/serum/tissue | controlled | lab | `UNKNOWN` |
| `metabolite` | string | no | Measured metabolite | controlled | lab | `NOT_COLLECTED` |
| `covariate_snapshot` | object | yes | Age, weight, renal/hepatic function at draw | unit-bearing | source | `UNKNOWN` |

**Rules.** A concentration without a draw time relative to a dose is not
interpretable. A below-limit result is censored, not zero. Rich and sparse
sampling are labelled separately; they support different models.

## 8. Domain G — toxicity

| Field | Type | Required | Description | Allowed values / units | Provenance | Missingness |
| --- | --- | --- | --- | --- | --- | --- |
| `toxicity_id` | string | yes | Unique event | stable | source | not missing |
| `subject_id` | string | yes | Patient key | stable | source | not missing |
| `treatment_line_id` | string | yes | Linked line | stable | source | `UNKNOWN` |
| `event_date` | date | yes | Measurement/event date | ISO date | source | `UNKNOWN` |
| `toxicity_type` | string | yes | ANC, platelets, hepatic, renal, etc. | controlled | source | `UNKNOWN` |
| `value` | number | yes | Lab value | unit-bearing | lab | `UNKNOWN` |
| `unit` | string | yes | Unit | e.g. 10^9/L | lab | `UNKNOWN` |
| `ctcae_grade` | integer | no | Grade 1–5 | 1–5 | adjudication | `UNKNOWN` |
| `attribution` | enum | no | Related/possible/unrelated | controlled | clinician | `UNKNOWN` |
| `action_taken` | enum | no | None/hold/reduce/stop | controlled | source | `NOT_COLLECTED` |
| `hospitalisation` | boolean | no | Admission associated | true/false | source | `NOT_COLLECTED` |

**Rules.** The acute ANC screen in `danon/dosing.py` uses the label's
1.5 × 10⁹/L floor; it is not a CTCAE grade and not a clinical safety
determination. A toxicity without a date cannot be assigned to a line.

## 9. Domain H — outcomes and censoring

| Field | Type | Required | Description | Allowed values / units | Provenance | Missingness |
| --- | --- | --- | --- | --- | --- | --- |
| `outcome_id` | string | yes | Unique outcome | stable | source | not missing |
| `subject_id` | string | yes | Patient key | stable | source | not missing |
| `time_zero_date` | date | yes | Index date for the analysis | ISO date | derived | `UNKNOWN` |
| `progression_date` | date | no | First progression | ISO date | adjudication | `CENSORED` |
| `progression_criterion` | string | yes | RANO/RECIST/PSA/other | controlled | protocol | `UNKNOWN` |
| `death_date` | date | no | Death | ISO date | registry | `CENSORED` |
| `last_follow_up_date` | date | yes | Last known alive/contact | ISO date | source | `UNKNOWN` |
| `censoring_reason` | enum | yes | End of follow-up/withdrawal/loss | controlled | source | `UNKNOWN` |
| `best_response` | enum | no | CR/PR/SD/PD/NE | per criteria | adjudication | `UNKNOWN` |
| `treatment_discontinued` | boolean | yes | Whether index line stopped | true/false | source | `UNKNOWN` |
| `next_line_start_date` | date | no | Subsequent therapy | ISO date | source | `NOT_APPLICABLE` |

**Rules.** A patient without progression and without a last-follow-up date is
not censored; the outcome is unknown. `last_follow_up_date` must be on or after
the last treatment and assessment. Death is not a progression substitute unless
the protocol pre-specifies it.

## 10. Domain I — treatment-selection and confounding variables

| Field | Type | Required | Description | Allowed values / units | Provenance | Missingness |
| --- | --- | --- | --- | --- | --- | --- |
| `selection_reason` | string | yes | Why this line, in the clinician's words | controlled + note | clinician | `UNKNOWN` |
| `prior_lines` | integer | yes | Number of prior systemic lines | count | derived | `UNKNOWN` |
| `prior_drug_exposure` | string | yes | Prior agents and duration | controlled | source | `UNKNOWN` |
| `disease_burden_baseline` | number | yes | Burden measure | declared unit | imaging/lab | `UNKNOWN` |
| `biomarker_selection` | string | yes | Biomarker used for selection | gene/status | lab | `UNKNOWN` |
| `time_varying_ps` | series | yes | Performance status over time | ECOG by date | clinical | `UNKNOWN` |
| `time_varying_comorbidity` | series | no | New conditions over time | controlled | clinical | `NOT_COLLECTED` |
| `concomitant_therapy` | string | no | Steroids, analgesics, etc. | controlled | source | `NOT_COLLECTED` |
| `socioeconomic_barrier` | string | no | Access/transport/financial barrier | controlled | patient/clinician | `NOT_COLLECTED` |
| `clinical_trial_participation` | boolean | no | Trial enrollment | true/false | source | `NOT_COLLECTED` |

**Rules.** Treatment selection is not random. A cohort that records the agent
but not why it was chosen cannot support an unconfounded comparison. Time-varying
performance status and disease burden are required for a target-trial emulation;
a baseline-only snapshot is not enough.

## 11. Domain J — provenance and quality

| Field | Type | Required | Description | Allowed values / units | Provenance | Missingness |
| --- | --- | --- | --- | --- | --- | --- |
| `source_system` | string | yes | EHR/registry/lab | controlled | source | not missing |
| `source_record_id` | string | no | Source key for audit | text/hash | source | `NOT_COLLECTED` |
| `extraction_date` | date | yes | When extracted | ISO date | process | not missing |
| `extractor_version` | string | yes | Pipeline/curator version | version | process | not missing |
| `curator_id` | string | no | Pseudonymous curator | code | process | `NOT_COLLECTED` |
| `verification_status` | enum | yes | Verified/unverified/queried | controlled | process | not missing |
| `missing_reason` | enum | yes | Why a value is missing | controlled | process | not missing |
| `query_hash` | string | no | Hash of the extraction query | SHA-256 | process | `NOT_COLLECTED` |
| `date_shift_days` | integer | no | Constant per-patient shift | days | process | `NOT_COLLECTED` |
| `duplicate_of` | string | no | If a record is a duplicate | record key | process | `NOT_COLLECTED` |

## 12. Linkage and temporal-consistency rules

These are the checks a readiness validator must enforce before any analysis:

1. **Unique keys.** `subject_id` is unique in the patient table;
   `specimen_id`, `treatment_line_id`, `imaging_id` and `outcome_id` are unique
   in their tables.
2. **Referential integrity.** Every sample, treatment, image and outcome points
   to a patient that exists; every sample/image used for a treatment question
   points to a treatment line when the protocol requires it.
3. **Diagnosis before event.** No sample, treatment, scan or outcome precedes
   `diagnosis_date` unless the protocol explicitly defines a pre-diagnostic
   sample.
4. **Treatment line order.** `start_date <= end_date`; line numbers are
   non-overlapping for the same agent/regimen unless a combination is declared;
   a new line starts after the prior line's end or at a documented overlap.
5. **Pre-treatment sample.** A sample labelled "baseline" must have
   `collection_date < start_date` of the index line (or a pre-specified window).
   A sample after progression must not be assigned to the prior line.
6. **Follow-up sample.** A "follow-up" sample must be after the index line start
   and have a known interval from the baseline sample.
7. **Outcome order.** `progression_date >= start_date`; `death_date >=
   progression_date` where both exist; `last_follow_up_date` is on or after the
   last treatment/assessment.
8. **Dose bounds.** Dose is positive, within the protocol's plausible range, and
   has a unit. A zero dose is a documented interruption, not a missing value.
9. **Lab bounds.** Values are within the assay's reportable range or flagged as
   below/above the limit; a grade is consistent with the value and unit.
10. **Censoring.** A patient without an event has a `last_follow_up_date` and a
    `censoring_reason`; absence of both is an error, not censoring.
11. **Unit consistency.** The same toxicity type uses one unit per cohort, or a
    conversion is recorded.
12. **No silent imputation.** An imputed value is flagged; an outcome is never
    imputed.

## 13. Minimum dataset by analysis

| Analysis | Required domains | Minimum fields | Not sufficient |
| --- | --- | --- | --- |
| Descriptive cohort | A, B, H | IDs, diagnosis, histology, stage, age, sex, last follow-up | No treatment dates |
| Evolution description | A, B, C | IDs, serial specimen dates, VAF/depth, assay LoD | No treatment dates; no outcome |
| Treatment-effect estimation | A, B, C, D, E, H, I | pre-treatment sample, treatment start/agent/dose, follow-up, outcome, confounders | Field names without values; no line start |
| Toxicity analysis | A, E, G | agent, dose/schedule, dates, labs, grade/action | Labs without units/dates |
| PK analysis | A, E, F | dose times, sample times, concentrations, covariates | Concentrations without dose-relative times |
| Clinical utility | all above + prospective decision log | assignment, exposure to tool, decisions, outcomes | Retrospective discrimination alone |

## 14. What this dictionary does not do

- It does not create patient records.
- It does not assert that any cohort contains these fields.
- It does not make a field "present" because a study declares its name.
- It does not authorize linkage of identifiable data.
- It does not turn a real-world cohort into a randomised trial.

The companion documents are [`CLINICAL_DATA_PROTOCOL.md`](CLINICAL_DATA_PROTOCOL.md),
[`DATA_PROVENANCE_REPORT.md`](DATA_PROVENANCE_REPORT.md) and
[`MISSING_DATA_ANALYSIS.md`](MISSING_DATA_ANALYSIS.md).
