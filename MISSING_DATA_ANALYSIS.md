# Missing-data analysis

**Status as of 2026-11-12.** This is an analysis of what is missing from the
programme's evidence base, not an imputation of patient data. It separates five
different failures that are often collapsed into the word "missing":

1. a field was never collected;
2. a field exists but a value is absent;
3. a patient exists but cannot be linked across sources;
4. a timepoint was not sampled;
5. the counterfactual was never observable.

Only the first two are conventional missing data. The last three cannot be
fixed by imputation.

## 1. Evidence base

| Measurement | Value | Source |
| --- | --- | --- |
| Cohorts enumerated | 551 | `outputs_real/treatment_linkage_audit.json` |
| Cohorts linking all five elements | 0 | same |
| Patient upper bound for all five | 0 | same |
| Binding constraint | treatment + timing | same |
| Cohorts declaring treatment + timing | 2 / 551 | same |
| Cohorts with collection anchor + serial sampling | 44 | same |
| Of those, with treatment start too | 0 | same |
| Cohorts where serial sampling was never measured | 493 | same |
| Real linked treatment/outcome cohort | 0 | same |

The audit counts **declared fields**, not populated values. Every count is an
upper bound. The upper bound is zero.

## 2. Missingness taxonomy

| ID | Type | Definition | Example here | Can imputation fix it? |
| --- | --- | --- | --- | --- |
| M1 | Field not collected | The data dictionary has no field for the concept | No treatment line start in most cohorts | No |
| M2 | Value missing | The field exists; the row is blank or unknown | A lab not drawn; a dose not recorded | Sometimes, under MAR |
| M3 | Linkage missing | The patient exists in two sources but cannot be joined | Molecular specimen without a treatment key | No, without a key |
| M4 | Timepoint missing | A scheduled or needed visit did not occur | No follow-up ctDNA at progression | Sensitivity analysis only |
| M5 | Outcome censored | Follow-up ended before the event | Alive at last contact | Censoring model, not imputation |
| M6 | Selection unrecorded | The reason for treatment choice is absent | "Received drug A" with no why | No |
| M7 | Mechanism unmeasured | The biological variable was never assayed | Resistant clone fraction at diagnosis | No |
| M8 | Counterfactual unobserved | The same patient was not observed under both strategies | Usual care vs adaptive | No; requires design |

M6–M8 are **structural**. A larger cohort does not fix them; a different design
or a different measurement does.

## 3. Domain-level gaps

| Domain | What exists | What is missing | Missingness type | Impact | Can existing data fix it? |
| --- | --- | --- | --- | --- | --- |
| Baseline clinical | TCGA-GBM age/sex/histology/OS; some CGGA | Line-level performance status, comorbidity, organ function | M1/M2/M6 | Confounding and eligibility cannot be specified | No |
| Baseline molecular | GLASS variants; TCGA molecular | Pre-treatment specimen tied to index line; purity/copy number for clone size | M1/M2/M3 | Clone fraction is a bound, not a point | No |
| Longitudinal molecular | GLASS paired specimens; 44 cohorts with serial sampling | Dates/day mapping; treatment linkage; assay LoD | M3/M4/M7 | Evolution can be described, not tied to treatment | No |
| Treatment exposure | 2/551 cohorts declare agent + timing | Dose, schedule, cycles, reductions, interruptions, stop reason | M1/M2/M6 | No dose–exposure–response analysis | No |
| Pharmacokinetics | Label values; GDSC cell-line IC50 | Patient concentrations, dose-relative sampling times, covariates | M1/M2/M7 | PK is label-anchored, not population-estimated | No |
| Pharmacodynamics | Declared effect-compartment model; ChEMBL cell-line IC50 in `danon/pharmacology.py` | In-vivo/patient potency/Emax per clone; target engagement; assay-to-tumour mapping | M7 | Kill/effect parameters are assumed; cell-line potency is not in-vivo PD | No |
| Toxicity | Label-anchored ANC screen | Patient labs, CTCAE grades, actions, other organs | M1/M2/M7 | No clinical toxicity comparison | No |
| Imaging | BraTS, UPENN DSC, CGGA (no imaging link) | Dated images tied to treatment and outcome; expert masks | M3/M4 | No imaging response or progression endpoint | No |
| Outcomes | TCGA OS; some progression fields | Line-level progression, treatment discontinuation, next line | M1/M2/M5 | No treatment-effect endpoint at the line level | No |
| Confounders | Limited baseline covariates | Selection reasons, time-varying status, prior exposure | M1/M6 | Unmeasured confounding cannot be ruled out | No |
| Experimental | None | Organoid/explant/PDPC/PDX predictions and assays | M7 | No biological validation | No |

## 4. Mechanisms

### 4.1 Treatment selection is not random

Clinicians choose therapy based on disease burden, performance status,
biomarkers, prior toxicity, patient preference and access. If those variables
are not recorded, the treatment group differs from the comparison group in
unobserved ways. The causal benchmark demonstrates the consequence: with a
hidden confounder, every estimator remains biased (+0.451 to +0.902 in the
recorded negative control). That is not a reason to avoid causal methods; it is
a reason to record the selection variables and to report the residual
uncertainty.

### 4.2 Informative censoring

Patients who deteriorate may miss visits and then be censored. If censoring is
related to prognosis, a complete-case or naive survival analysis is biased.
The protocol requires censoring reasons and a sensitivity analysis, not an
assumption that censoring is non-informative.

### 4.3 Limit of detection

A ctDNA assay below its limit reports "not detected", not zero. Treating
non-detection as eradication is a measurement error with a clinical
consequence. The data dictionary requires the LoD and a `detected` flag, and the
eradication benchmark treats subdetectable residual disease as residual, not
eradicated.

### 4.4 Visit process

Follow-up imaging and ctDNA are scheduled around treatment and symptoms. A
patient with a good response may be sampled less often; a progressing patient
may be sampled more often. The observation times are therefore informative, not
missing completely at random.

### 4.5 Unmeasured resistant populations

A resistant clone that was never sampled cannot be counted. A model fitted to
measured clones cannot exclude it. This is why the eradication benchmark
sweeps the initial resistant fraction rather than assuming a measured value,
and why "undetectable" is not "eradicated".

### 4.6 Field availability is not a value

The linkage audit deliberately refuses to count declared field names as data.
A cohort that declares `PRIOR_TREATMENT` but never names an agent or a start
date cannot support exposure ordering. A cohort that declares a response field
but has no dated progression cannot support a time-to-event endpoint.

## 5. Quantitative consequences

1. **No treatment-effect estimate is currently identifiable.** With zero linked
   patients, the sample size for a patient-level effect is zero, not small.
2. **The treatment + timing bottleneck is severe.** Only 2 of 551 cohorts
   declare both an agent and a start anchor; without them, a specimen or scan
   cannot be placed before or after a line.
3. **Serial sampling alone is insufficient.** 44 cohorts have a collection
   anchor and serial sampling; none has a treatment start. Evolution can be
   described, but not attributed to treatment.
4. **Absence cannot be inferred.** 493 cohorts were never probed for serial
   sampling. Counting them as "no serial sampling" would manufacture a
   negative; the audit keeps them as unmeasured.
5. **PK/PD is not identified.** Label PK gives a population anchor; it does not
   estimate this cohort's clearance, volume, exposure or potency. The in-vivo
   PD parameters are assumed; the ChEMBL cell-line IC50 does not identify a
   tumour effect. The equal-toxicity matched doses change by up to 83% across
   the declared PD sensitivity variants.
6. **The synthetic eradication benchmark is not a patient result.** It can
   classify elimination versus subdetectable residual in the simulator; it
   cannot tell us which patients have residual resistant disease.

## 6. Minimum viable dataset

Before any treatment-effect analysis, the cohort must provide:

- a stable patient key and verified linkage across sources;
- diagnosis and index-line start dates;
- agent/regimen, dose, schedule, cycles, reductions and stop reason;
- a pre-treatment molecular/clinical state;
- at least one post-treatment follow-up measurement;
- a line-level outcome with a dated progression or censoring reason;
- treatment-selection variables and time-varying confounders;
- assay limits and units for every measurement.

The field-level specification is in
[`CLINICAL_DATA_DICTIONARY.md`](CLINICAL_DATA_DICTIONARY.md). The readiness
gates are in [`CLINICAL_DATA_PROTOCOL.md`](CLINICAL_DATA_PROTOCOL.md).

## 7. Sensitivity analyses that would be required

These are **not** performed, because the linked cohort does not exist:

| Analysis | Purpose | Minimum input |
| --- | --- | --- |
| Delta adjustment for MNAR outcome | How far could the effect move if missing outcomes differ? | Missingness by strategy, plausible delta range |
| Tipping-point analysis | How much unmeasured bias would erase the effect? | Effect estimate, variance, bias model |
| Negative-control outcome | Detect residual confounding | An outcome that should not be affected by the treatment |
| E-value / bias factor | Quantify unmeasured confounding needed to explain away the effect | Effect estimate and confounder association |
| Multiple imputation | Handle MAR covariates | Imputation model and missingness mechanism |
| Complete-case comparison | Check sensitivity to complete records | Counts and reasons for missingness |
| Overlap/positivity diagnostics | Identify strata without both strategies | Propensity model and covariate strata |

A sensitivity analysis cannot create a treatment start date, an outcome, or a
counterfactual. It can only quantify how much the answer depends on assumptions.

## 8. What cannot be fixed statistically

- A cohort with no treatment start date.
- A cohort with no line-level outcome.
- A cohort with no verified patient linkage.
- A patient who was never observed under the alternative strategy.
- A resistant population that was never assayed.
- A biological mechanism that was never measured.
- A clinical benefit that was never prospectively tested.

No imputation, matching, machine-learning model or larger simulation can turn
these into measured evidence.

## 9. Exact blockers and actions

| Blocker | Action | Owner | Status |
| --- | --- | --- | --- |
| No partner/DUA | Open one indication-specific collaboration; start with mCRPC | Principal investigator | Not started |
| No treatment start anchor | Require agent/regimen + line-start date in the data request | Clinical-data scientist | Not started |
| No outcome linkage | Require dated progression/death/last follow-up by line | Oncologist + data steward | Not started |
| No serial sampling with dates | Require specimen dates and assay LoD | Pathologist/lab | Not started |
| No measured PK | Add rich/sparse sampling to the cohort or a dedicated PK study | Pharmacologist | Not started |
| No measured in-vivo PD | Add ex vivo potency assays with target engagement; do not fit to outcome | Cancer biologist | Not started |
| No toxicity | Extract labs, grades, actions; do not infer from dose | Oncologist + pharmacist | Not started |
| No experimental bridge | Establish organoid/explant collaboration with prediction lock | Cancer biologist | Not started |
| No prospective cohort | Write protocol, ethics, sponsor, site agreements | Clinical investigator | Not started |

## 10. Decision

**No treatment-effect analysis can be run on the current evidence base.** The
correct output is an abstention with the blockers above, not a model fitted to
field names or a survival estimate imputed from a prognostic cohort.

The next step is not a new algorithm. It is a governed cohort with a treatment
start date, a line-level outcome and a verified patient key.
