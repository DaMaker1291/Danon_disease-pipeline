# Clinical data protocol

**Status:** data-readiness protocol, not a clinical trial protocol and not a
statistical analysis plan for a study that has ethics approval. It specifies
what must be true before a treatment-effect analysis may be attempted. No
linked clinical treatment/outcome records are bundled here; the existing
de-identified research cohorts are not a substitute for the governed cohort
this protocol requires.

## 1. Purpose

The protocol answers one question:

> Can a governed longitudinal cohort support a pre-specified, patient-level
> comparison of treatment strategies without hiding selection bias, informative
> censoring, or missing treatment exposure?

It does **not** ask whether the current simulator is accurate. It does not
authorize a treatment recommendation.

## 2. Objectives

| ID | Objective | Evidence required | Current status |
| --- | --- | --- | --- |
| O1 | Establish a governed longitudinal cohort for one indication | DUA/ethics, data dictionary, named steward | Not started |
| O2 | Verify patient linkage and temporal ordering | Key-level linkage report; temporal validation | Not possible: 0/551 cohorts link all five |
| O3 | Quantify treatment selection and confounding | Treatment-selection fields, prior lines, time-varying status | Not collected |
| O4 | Estimate a pre-specified comparative effect | Target-trial emulation or randomized contrast, with diagnostics | Blocked |
| O5 | Validate on an independent cohort or period | Locked external split | Not possible |
| O6 | Establish clinical utility | Prospective, clinician-supervised evaluation | Out of scope here |

## 3. Design

### 3.1 Design statement

A retrospective longitudinal cohort with a prospectively written analysis plan,
or a randomized comparison if one exists. The preferred causal design is a
**target-trial emulation**: define the eligible population, treatment strategies,
time zero, follow-up, outcome and adjustment set before looking at the effect.

### 3.2 Target population

To be fixed for the selected indication. Minimum eligibility:

- Confirmed diagnosis of the selected cancer.
- A defined index treatment line with a start date.
- Baseline molecular/clinical state before the index line.
- At least one follow-up assessment (imaging, biomarker, or clinical) after the
  index line, unless the outcome is death.
- No prior malignancy that would make the index cancer's outcome ambiguous.

Exclusions must be pre-specified and counted, not applied silently.

### 3.3 Time zero

Time zero is the **start date of the index line**. Every measurement is
classified as pre-treatment, on-treatment, or post-progression relative to that
date. A cohort with no line-start anchor cannot support this protocol.

### 3.4 Treatment strategies

Strategies must be defined by the treatment actually received and its timing,
not by a label alone. Examples (not recommendations):

- Standard calendar vs a pre-specified adaptive/dose-modulated strategy.
- Continuous vs intermittent androgen deprivation.
- First-line vs first-line plus a second agent.
- Treatment A until progression vs A followed by B at a defined trigger.

A strategy contrast is admissible only if both strategies are observable in the
cohort and the assignment mechanism can be described. "Treatment A vs treatment
B" without selection reasons is a correlation, not a causal contrast.

### 3.5 Follow-up

Follow-up starts at time zero and ends at the earliest of:

- progression (for progression-free endpoints),
- death,
- start of a new line that makes the index line no longer the treatment under
  study (for the index-line effect),
- last follow-up,
- a pre-specified administrative cut-off.

The end-of-follow-up rule must be identical across strategies and fixed before
unblinding.

## 4. Endpoints

### 4.1 Primary endpoint

One pre-specified primary endpoint, appropriate to the indication:

- **mCRPC:** time to progression by a declared PSA/imaging criterion, or
  progression-free survival.
- **GBM:** progression-free survival by RANO, with overall survival secondary.
- **Melanoma:** progression-free survival by RECIST, with response secondary.

The exact definition, assessment schedule and censoring rule are fixed in the
analysis plan. A simulator's burden threshold is not a clinical endpoint.

### 4.2 Secondary endpoints

- Overall survival.
- Best response / durable response.
- Time to next treatment.
- Toxicity (CTCAE grade, dose modification, hospitalisation).
- Patient-reported outcomes where collected.
- Molecular response (with the explicit caveat that undetectable ctDNA is not
  eradication).

### 4.3 Safety endpoint

Toxicity is a co-primary constraint, not an afterthought. The analysis must
report grade ≥3 toxicity, dose reductions, interruptions, and treatment-related
hospitalisation. The existing ANC screen is a declared model component, not a
clinical safety endpoint.

## 5. Confounding and treatment selection

### 5.1 Measured confounders

At minimum:

- age, sex, histology, stage, performance status;
- prior lines and prior drug exposure;
- baseline disease burden;
- biomarker status used for selection;
- organ function;
- comorbidity;
- time-varying performance status and disease burden;
- treatment-selection reason and stop reason.

### 5.2 Structural threats

| Threat | Why it matters | Required handling |
| --- | --- | --- |
| Confounding by indication | Sicker patients receive different lines | Adjustment set + target-trial emulation; report residual confounding |
| Immortal time bias | A patient must survive to receive a later treatment | Align time zero and treatment assignment; do not classify future exposure at baseline |
| Treatment switching | Subsequent therapy changes the outcome | Pre-specify switching handling; censor at switch or model as a time-varying strategy |
| Informative censoring | Loss to follow-up may depend on prognosis | Report reasons; sensitivity analysis; do not assume non-informative |
| Positivity violation | Some covariate strata never receive one strategy | Report overlap; do not extrapolate beyond support |
| Unmeasured confounding | The record lacks a driver of both treatment and outcome | Negative-control outcomes, E-value/tipping-point analysis, explicit refusal |
| Missing treatment dates | Exposure cannot be ordered | Exclude the line or the cohort; do not impute a start date silently |

### 5.3 Estimands

Pre-specify the estimand: population, treatment strategies, time zero, outcome,
intercurrent events, and summary measure. Do not compare "patients who received
A" with "patients who received B" without addressing assignment.

Candidate methods, in order of preference where assumptions hold:

1. Randomized contrast, if available.
2. Target-trial emulation with g-computation or IPW/marginal structural model.
3. AIPW with a correctly specified propensity and outcome model, with overlap
   diagnostics.
4. Regression adjustment only as a sensitivity analysis when the outcome model
   is plausible.
5. No effect estimate when overlap or linkage fails.

The repository's causal benchmark is evidence that AIPW can recover a known
effect under its assumptions. It is **not** evidence that the assumptions hold
in a real cohort.

## 6. Missing data

### 6.1 Mechanisms to distinguish

- Missing completely at random (MCAR): not plausible for clinical cohorts.
- Missing at random (MAR): conditional on observed variables; requires a
  model and sensitivity analysis.
- Missing not at random (MNAR): the missing value depends on the unobserved
  value (e.g. a lab not drawn because the patient was too unwell).

### 6.2 Rules

1. Outcomes are never imputed.
2. Treatment start dates are never imputed.
3. Missing baseline covariates may be multiply imputed only if the imputation
   model is pre-specified and the missingness mechanism is reported.
4. A missing follow-up measurement is not a zero and not progression.
5. Every analysis reports the number of patients and events lost at each step.
6. A complete-case analysis is a sensitivity analysis, not the primary analysis,
   unless the missingness is negligible and justified.
7. The primary analysis must be accompanied by at least one MNAR sensitivity
   analysis (delta adjustment or tipping point).

## 7. Sample size and precision

No sample size is quoted before data access. The analysis plan will use:

- the primary endpoint's expected event rate and a clinically meaningful
  difference, with a precision-based or power-based calculation;
- events per variable for the adjustment model (pre-specified minimum);
- the number of independent sites/periods for external validation;
- the minimum detectable difference given the available follow-up.

The calculation must be reproducible from a script and stored with the protocol.
A number copied from a paper is not a sample-size calculation.

## 8. Governance

| Requirement | Evidence | Status |
| --- | --- | --- |
| Ethics approval or documented waiver | Approval reference | Not started |
| Consent or lawful basis | Consent form/waiver | Not started |
| Data-use agreement | Signed DUA | Not started |
| Data protection impact assessment | DPIA | Not started |
| De-identification and key management | Key custodian, hashing, access log | Not started |
| Secure storage and transfer | Encrypted at rest/in transit; access list | Not started |
| Retention and destruction | Policy and dates | Not started |
| Patient/public involvement | Recorded input | Not started |
| Independent statistical review | Named reviewer | Not started |

No governed-cohort patient-level data should enter this repository. The
repository may hold schemas, synthetic fixtures and aggregate audit results
only; the existing committed de-identified research cohorts are inventoried
separately in [`DATA_PROVENANCE_REPORT.md`](DATA_PROVENANCE_REPORT.md).

## 9. Analysis plan (to be finalized with a statistician)

1. **Cohort flow.** Eligibility, exclusions, index line, follow-up, events.
2. **Descriptive table.** By strategy, with standardized differences; no p-values
   for baseline balance as a gate.
3. **Primary analysis.** Pre-specified estimand and method; effect with 95%
   interval; report the target population.
4. **Diagnostics.** Propensity overlap, weight distribution, covariate balance,
   censoring, event counts.
5. **Sensitivity analyses.** Alternative adjustment sets, switching handling,
   missing-data mechanisms, negative-control outcomes, unmeasured-confounding
   bias analysis.
6. **Subgroups.** Only pre-specified, with interaction tests and a statement
   about power; no data-driven subgroup claims.
7. **Validation.** Internal (bootstrap/Cross-validation), temporal, and
   external where available; calibration and discrimination reported together.
8. **Reporting.** TRIPOD+AI for prediction models; DECIDE-AI for early live
   evaluation; GMLP principles for the lifecycle. These are guidance, not a
   certification or regulatory clearance.

## 10. Readiness gates

A treatment-effect analysis may start only when every gate is met:

| Gate | Requirement | Evidence | Current status |
| --- | --- | --- | --- |
| R0 | Ethics/DUA in place | Approval and DUA | Unmet |
| R1 | Data dictionary mapped to source | Field-level mapping | Unmet |
| R2 | Patient-level linkage verified | Key-level audit, 0 orphans | Unmet: 0/551 cohorts |
| R3 | Treatment + timing present | Agent/regimen + start date for the index line | Unmet: 2/551 cohorts declare it |
| R4 | Outcome and censoring present | Progression/death/last follow-up | Unmet for linked cohort |
| R5 | Confounders present | Selection reasons, prior lines, time-varying status | Unmet |
| R6 | Missingness quantified | Domain-level missingness + mechanism | Unmet |
| R7 | Analysis pre-registered | Frozen plan and code | Unmet |
| R8 | Independent validation available | Locked external split | Unmet |

A gate may be marked "not applicable" only with a written reason approved by the
statistician and clinical lead. A failed gate blocks the analysis; it is not
averaged with a passing gate.

## 11. Stop rules

Stop or refuse the analysis if:

- the index line has no start date for a material fraction of patients;
- a patient cannot be assigned to exactly one strategy at time zero;
- the outcome is missing for a differential fraction of strategies;
- positivity is absent in clinically relevant strata;
- the primary endpoint cannot be measured consistently across sites;
- the cohort's missingness mechanism cannot be described;
- the only available comparison is a convenience sample with no assignment
  mechanism and no adjustment set.

Refusal is a result. It must be recorded, not replaced by a weaker analysis.

## 12. What this protocol cannot establish

- That the current simulator predicts patients.
- That a treatment causes a better outcome in an unmeasured population.
- That a surrogate endpoint (PSA, ctDNA, burden) is equivalent to survival.
- That an organoid response predicts a patient response.
- That a retrospective association is clinical utility.
- That a model with failed validation gates is ready for care.

## 13. Roles

| Role | Responsibility |
| --- | --- |
| Medical oncologist | Eligibility, treatment strategies, endpoint adjudication, clinical interpretation |
| Molecular pathologist / cancer biologist | Assay validity, specimen quality, resistance mechanism interpretation |
| Clinical-data scientist | Linkage, data dictionary, temporal consistency, missingness |
| Causal-inference statistician | Estimand, adjustment set, positivity, sensitivity analyses |
| Pharmacologist | PK/PD parameter provenance, exposure reconstruction, toxicity |
| Clinical-trial investigator | Prospective design, governance, regulatory route |
| Patient/public partner | Burden, acceptability, outcome priorities |
| Data steward | Access, security, retention, audit |

## 14. Relationship to the existing repository

- `danon/treatment_linkage_audit.py` measures field availability, not values.
  Its verdict `NO_COHORT_LINKS_ALL_FIVE` is the starting point; it is not a
  dataset.
- `danon/causal_benchmark.py` tests an estimator under known assumptions. It
  does not validate a real cohort.
- `danon/pkpd.py` provides a declared PK/PD layer, not population PK or
  measured in-vivo PD. `danon/pharmacology.py` carries measured cell-line
  potency, which is not a patient PD estimate.
- `danon/pharmacology_registry.py` records each parameter's tier and source;
  its engine EC50 unit blocker is preserved, not filled with a guessed unit.
- `danon/eradication_benchmark.py` is a synthetic ground-truth benchmark, not a
  clinical endpoint.
- `danon/clinical_data_readiness.py` implements the linkage and temporal
  validation checks described here. It operates on synthetic fixtures until a
  governed cohort exists; passing its checks is not evidence of clinical
  validity.

The next document is [`DATA_PROVENANCE_REPORT.md`](DATA_PROVENANCE_REPORT.md);
the gap analysis is [`MISSING_DATA_ANALYSIS.md`](MISSING_DATA_ANALYSIS.md).
