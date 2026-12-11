# GBM indication specification

**Status:** specification with an executable boundary in `danon/gbm/indication.py`.
**Scope:** adult-type glioblastoma, IDH-wildtype (WHO CNS5, 2021).
**Promotion status:** `DO NOT PROMOTE`. This document defines the disease the
platform studies; it does not validate a model, a treatment, or a survival claim.

## 1. One disease, two settings

Project Danon studies one disease: adult-type glioblastoma, IDH-wildtype.
Newly diagnosed and recurrent disease are two settings of that disease. They are
separate cohorts. A single model, cohort, or survival curve must not mix them.

The long-term aspiration is a substantial improvement in durable survival.
The platform does not target a fixed percentage, and no model output may be
tuned to produce one.

## 2. Definition used by the platform

A case is inside the indication when all of these are true:

1. The patient is an adult: age at diagnosis is 18 years or older.
2. The tumour is a diffuse astrocytic glioma.
3. IDH is wildtype by a recorded assay.
4. At least one WHO CNS5 glioblastoma-defining feature is recorded:
   microvascular proliferation, necrosis, TERT promoter mutation,
   EGFR amplification, or gain of chromosome 7 with loss of chromosome 10.
5. The recorded WHO grade is 4, or the grade is not recorded and a defining
   feature is present.

The entity is written as `glioblastoma, IDH-wildtype`.

## 3. Entities that must not be pooled

| Entity | Why it is excluded |
| --- | --- |
| Astrocytoma, IDH-mutant, grade 4 | Different diffuse glioma entity with a different natural history. |
| Diffuse midline glioma, H3 K27M-mutant | Different entity; midline location and H3 K27M define it. |
| Paediatric high-grade glioma | Different patient population and tumour biology. |
| Oligodendroglioma, IDH-mutant and 1p/19q-codeleted | Different entity; not a diffuse astrocytic glioma. |
| Any other glioma or non-glioma diagnosis | Outside the indication. |

Pooling any of these entities into a glioblastoma cohort inflates or distorts
survival and is refused by the admission function.

## 4. Admission algorithm

`admit_case(case)` collects every reason a case is outside the indication, then
raises `IndicationRefusal` with a list of codes. It does not stop at the first
reason. `admit_cohort(cases)` admits a whole cohort and refuses mixed settings.

Every enum field must be the declared `Enum` member. A raw string such as
`idh_status="mutant"` is refused with a `*_TYPE` code; it is never compared as
if it were an enum. Scalar fields are type-checked too. Structural type checks
run first and stop the call, so a malformed record raises `IndicationRefusal`
with every type code found, not a Python `TypeError` or `AttributeError`. A
non-`GbmCase` argument, including `None`, is refused with `CASE_TYPE`.

| Step | Check | Refusal code |
| --- | --- | --- |
| 1 | Argument is a `GbmCase` record | `CASE_TYPE` |
| 2 | `case_id` is a non-empty string | `CASE_ID` |
| 3 | Age is finite and positive | `AGE` |
| 4 | Age is at least 18 | `PAEDIATRIC` |
| 5 | Histology is diffuse astrocytic glioma | `ENTITY` |
| 6 | IDH is wildtype, not mutant or unassessed | `IDH_MUTANT`, `IDH_NOT_ASSESSED` |
| 7 | H3 K27M is not positive | `H3_K27M` |
| 8 | 1p/19q is not codeleted | `ONE_P_NINETEEN_Q` |
| 9 | At least one defining feature is recorded | `NO_DEFINING_FEATURE` |
| 10 | Recorded WHO grade is 4, if a grade is recorded | `WHO_GRADE` |
| 11 | A newly diagnosed case has no prior systemic line | `SETTING` |
| 12 | A recurrent case has at least one prior line | `SETTING` |
| 13 | A recurrent case has documented progression | `PROGRESSION_NOT_DOCUMENTED` |
| 14 | Cohort has no duplicate case identifiers | `DUPLICATE_CASE_ID` |
| 15 | Cohort has exactly one disease setting | `MIXED_SETTING` |

## 5. Setting rules

**Newly diagnosed.** Time zero is the diagnosis date, with surgery and the
planned first-line treatment recorded. The first post-radiotherapy MRI is the
response baseline. A new or increased enhancement in the early post-radiotherapy
period is not automatically progression; see the clinical data protocol.

**Recurrent.** A recurrence record needs a prior therapy line and documented
progression. The date and method of progression are recorded. Recurrent and
newly diagnosed cases never share one analysis cohort.

## 6. Strata fixed before analysis

These labels are assigned at admission and are not chosen after seeing outcomes:

| Stratum | Values |
| --- | --- |
| Setting | `newly_diagnosed`, `recurrent` |
| MGMT promoter status | `methylated`, `unmethylated`, `indeterminate`, `not_recorded` |
| Age band | `18-64`, `65+` |
| ECOG performance status | 0-4, or `not_recorded` |

The clinical protocol may add strata (extent of resection, treatment exposure),
but they must be pre-specified in the analysis plan. `MGMT indeterminate` is a
real assay result, not a missing value to be filled in. A status that was never
recorded is carried as `not_recorded` and is never folded into `indeterminate`.

## 7. Required fields

The minimum admission record is defined by `GbmCase`:

- `case_id`, `age_years`, `histology`, `idh_status`, `who_grade`;
- `features` (a set of WHO CNS5 defining features);
- `setting`, `prior_therapy_lines`, `progression_documented`;
- `h3_k27m`, `one_p_nineteen_q` (exclusion markers, default `not_tested`);
- `mgmt_status`, `performance_status_ecog`, `extent_of_resection`.

The full study record is in `GBM_CLINICAL_DATA_DICTIONARY.md`. Admission does
not require a full study record; it requires enough to place the case in the
right disease and setting.

## 8. What admission does not prove

- It does not confirm the diagnosis. Central pathology and molecular review do.
- It does not validate the MGMT assay, its cutoff, or its predictive value.
- It does not make a cohort representative, complete, or powered.
- It does not predict survival, response, resistance, or benefit.
- It does not turn a registry hypothesis into a treatment option.

The function returns these limits in `unchallenged_assumptions()` so a caller
cannot present the boundary as a clinical judgement.

## 9. Executable checks

```bash
python -m pytest tests/test_gbm_indication.py -q
python -c "from danon.gbm.indication import SURVIVAL_HORIZONS_MONTHS; print(SURVIVAL_HORIZONS_MONTHS)"
```

The tests admit a valid adult IDH-wildtype case and refuse: a paediatric case,
an IDH-mutant grade 4 astrocytoma, an H3 K27M midline glioma, an H3 K27M-positive
astrocytic record, a 1p/19q-codeleted record, an unassessed IDH status, a case
with no defining feature, a grade 3 record, a newly diagnosed case with prior
therapy, a recurrent case without documented progression, a mixed-setting
cohort, a duplicate identifier, an empty cohort, a raw-string IDH status, a
malformed feature set, non-numeric prior-therapy lines, a non-`GbmCase`
argument, and an unhashable identifier. They also check that a missing MGMT
result is its own stratum.
