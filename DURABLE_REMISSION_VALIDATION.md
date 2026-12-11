# Durable remission validation

**Status:** validation contract. No durable remission has been observed or
claimed in this project.
**Scope:** adult-type glioblastoma, IDH-wildtype. Newly diagnosed and recurrent
disease are separate programmes.
**Companions:** `GBM_SURVIVAL_VALIDATION_PROTOCOL.md` (estimation and
censoring), `EXPERIMENTAL_TRANSLATION_PROTOCOL.md` (laboratory evidence),
`THERAPEUTIC_DISCOVERY_ENGINE_SPEC.md` (candidate gates).

## 1. Why a separate document

Tumour shrinkage, undetectable imaging, and long survival are different
observations. Mixing them lets an early signal read as a cure. This document
keeps them apart and defines the evidence behind each claim.

## 2. Three disease states, reported separately

| State | Operational definition | What it requires | What it does not mean |
| --- | --- | --- | --- |
| True extinction | No viable malignant cell remains that can regrow the tumour | A functional regrowth assay with no outgrowth, plus pathology and molecular evidence where available | It is established only in a model or at autopsy; imaging cannot prove it |
| Undetectable disease | Disease is below the detection limit of the test used | A stated test, limit of detection, and time point | Not extinction; a more sensitive test or later time can find disease |
| Residual viable disease | Viable malignant cells remain, whether or not imaging detects them | Pathology, molecular, or regrowth evidence | It may coexist with a clean scan and a low ctDNA result |

Report the three states as separate columns, never as one "remission" label. A
clean MRI means "no detectable enhancement at time T", not "no disease". A low
ctDNA result means "below the assay limit", not "eradicated". A model with no
outgrowth means "no outgrowth in this model", not "cured". When the state is
unknown, write `UNKNOWN`; do not fill it with the favourable label.

## 3. Endpoints

| Endpoint | Definition | Measurement | Main limitation |
| --- | --- | --- | --- |
| Overall survival | Death from any cause from the defined time zero | Dates, censoring rule | Needs long follow-up |
| Survival at 12, 24, 36, 60, 84 months | Kaplan-Meier estimate at each horizon | At-risk table and interval | The 84-month estimate needs 84 months of follow-up |
| Durable disease-free survival | Time without recurrence or death after a defined response | Imaging and pathology schedule | Detection limits; pseudoprogression |
| Recurrence | Documented progression by the stated rule | RANO 2.0, pathology where available | Early post-radiotherapy change is not automatically progression |
| Neurological function | Measured function against baseline | Pre-specified scale | Practice effects; missing visits |
| Quality of life | Validated patient-reported instrument | Pre-specified instrument and schedule | Missing data; reporting bias |
| Treatment-related mortality | Death attributed to treatment within a stated window | Adjudicated cause | Attribution is uncertain |
| Toxicity | Adverse events by CTCAE term and grade | Structured reporting | Under-reporting; unequal follow-up |

Progression-free survival and overall survival are reported separately. A
progression-free gain is not presented as a survival gain.

## 4. Survival horizons

Report overall survival at 12, 24, 36, 60 and 84 months. For each horizon report
the estimate, a 95% confidence interval, the number at risk, the events in the
interval, and the censoring before the horizon. If the number at risk is below
the pre-specified minimum, print `NOT_ESTIMABLE` with the count. Do not
extrapolate a short curve to seven years. Report the median follow-up and its
method.

## 5. Censoring and confidence intervals

Censor at the last confirmed follow-up, not the last clinic note, and at the
administrative cut-off only when pre-specified. Test informative censoring with
a sensitivity analysis. Report treatment switching; do not keep a switcher
silently in the original arm. Use Kaplan-Meier with Greenwood variance and a
log-log interval, and a Cox model with the proportional-hazards check. Report
restricted mean survival up to 84 months when follow-up supports it. Report the
absolute difference at each horizon; a relative reduction can hide a small gain.

## 6. Why ctDNA cannot prove eradication in glioblastoma

Tumour-derived DNA in blood is often at a low concentration in glioblastoma.
Barriers to shedding and the blood-brain barrier reduce the signal. A result
below the assay limit is common and uninformative about small residual disease.

State the assay, its limit of detection, and the sample time. A low result is
not evidence of extinction. A rising result can support recurrence, but one
value is not a diagnosis. Never pair a low ctDNA result with "eradication".
Tissue or regrowth evidence is required before extinction is claimed.

## 7. Trial designs and what each can show

| Design | What it can show | What it cannot show |
| --- | --- | --- |
| Single-arm phase 2 | Safety, tolerability, and a signal worth testing | A treatment effect; comparison to a concurrent control |
| Single-arm with historical control | A signal, if the control is defendable | Protection from era, selection, and support-care confounding |
| Randomised phase 2 | A randomised signal on a pre-specified endpoint | Durable survival benefit if underpowered for survival |
| Randomised phase 3 | A treatment effect on the primary endpoint | Benefit beyond the tested population and follow-up |
| Target-trial emulation | A causal estimate under stated assumptions | The protection of randomisation |
| Prospective silent prediction | Prospective calibration of a prediction | Clinical benefit |

A single-arm response rate is not a survival benefit. A randomised phase 2 that
misses its survival endpoint does not become positive by subgroup selection
after unblinding.

## 8. Prespecified analysis

Before unblinding, state the primary endpoint and analysis population, time
zero, censoring rule, strata and adjustment set, multiplicity rule,
missing-data rule, futility and harm stopping rules, negative controls, and the
minimum follow-up for each horizon. Do not change the horizon, inclusion rule,
censoring rule, or adjustment set after seeing the result. A changed analysis is
a new study and is reported as exploratory.

## 9. Independent replication

A durable benefit claim needs replication outside the original cohort. Report
the replication site or trial; the same endpoint definition and time zero; the
effect size with an interval; whether direction and magnitude agree; and any
difference in population, treatment era, or support care. A result that
replicates in direction but not magnitude is partial replication. It is not
rounded up to "confirmed".

## 10. Claim strength levels

| Level | Evidence | What may be claimed | What may not be claimed |
| --- | --- | --- | --- |
| 0 | Synthetic simulation only | A model output was produced | Anything about patients |
| 1 | In vitro, single donor | A response in that model | A general mechanism; clinical benefit |
| 2 | In vitro, multiple donors, replicated | A model-level mechanism with donor variation | Human exposure; clinical benefit |
| 3 | In vivo model | A response in that animal model | Human survival; human toxicity |
| 4 | Independent laboratory replication | A reproducible model-level finding | Clinical benefit |
| 5 | Retrospective clinical association | An association under stated adjustment | A causal treatment effect |
| 6 | Prospective single-arm study | Safety and a signal | A survival benefit |
| 7 | Randomised comparative study | A treatment effect on the primary endpoint | Benefit beyond the tested population |
| 8 | Randomised study with independent replication | A durable treatment effect in the tested setting | A cure; benefit in untested settings |
| 9 | Clinical impact with quality-of-life and safety | An effect on survival or quality of life | A cure for all patients |

No synthetic result can rise above level 0. A registry entry stays at level 0
until independent evidence exists. A laboratory result cannot jump to level 6.

## 11. The 80% seven-year figure

The 80% seven-year survival figure is a long-term aspiration. It is not a model
target, an endpoint inside the simulator, or an inclusion rule. No parameter,
cohort, censoring rule, or analysis is tuned to approach it. The figure can only
be assessed after seven years of follow-up in a comparative study. Until then it
is a direction, not a result.

## 12. What durable remission would require

1. A pre-specified comparative design with an adequate event count.
2. A primary endpoint that separates survival from progression.
3. Mature follow-up at 60 and 84 months for the patients at risk.
4. A safety profile with treatment-related mortality and toxicity reported.
5. Neurological function and quality of life reported, not only tumour size.
6. Independent replication in a second cohort or trial.
7. A stated residual-disease status, with ctDNA and imaging limits named.
8. A published analysis that matches the pre-specified plan.

If any item is missing, the claim is downgraded in the claim-strength table. The
gap is stated, not hidden.

## 13. Reporting template

For every remission claim, report: population and setting; time zero, follow-up,
and censoring; assignment and comparator; endpoint definitions and RANO version;
survival at 12, 24, 36, 60 and 84 months with intervals and at-risk counts;
progression-free survival separately; residual-disease state; ctDNA assay and
its limit if used; neurological function, quality of life, toxicity, and
treatment-related death; replication status; claim-strength level and its
reason; and what the data cannot establish.

## 14. Current state and references

This repository has no clinical cohort with treatment outcomes, no prospective
study, no independent replication, and no long-term follow-up. It cannot support
any claim above level 0. This document keeps that boundary visible when a model
output looks promising.

SNO/EANO 2025, doi:10.1093/neuonc/noaf177; "Glioblastoma as a dynamic tumor
ecosystem", 2026, doi:10.1186/s40164-026-00854-5; Science Translational Medicine
2026, doi:10.1126/scitranslmed.aeg8772; Pharmaceutics 2026,
doi:10.3390/pharmaceutics18101299.
