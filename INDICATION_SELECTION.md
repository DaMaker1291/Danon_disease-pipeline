# Indication selection

**Status as of 2026-11-12: no indication is selected for clinical development.**
This is a decision record, not a model output. It separates the indication the
repository can currently execute as a synthetic bench from the indication that
is the best external-first candidate once governed data and a clinical
collaborator exist.

## 1. Decision

| Role | Indication | Status | Why |
| --- | --- | --- | --- |
| Current executable synthetic bench | Glioblastoma (GBM), adjuvant temozolomide (TMZ) | **Executable, not clinically validated** | The spatial S/R engine, the label-anchored TMZ PK layer and the acute ANC screen already exist. No linked clinical dataset or collaborator exists. |
| Provisional external-first candidate | Metastatic castration-resistant prostate cancer (mCRPC) | **Provisional only; gates unmet** | Serial PSA is a practical longitudinal axis, adaptive therapy has a clinical research literature, and the engine already carries an mCRPC adaptive-vs-standard TTP anchor. The repository holds no mCRPC patient data and no mCRPC model. |
| Alternate | Metastatic melanoma | **Not selected** | Spatial/immune heterogeneity is relevant, but there is no data, model or experimental partner in this repository. |
| Alternate | EGFR-mutant NSCLC | **Not selected for treatment-effect work** | The repository has a molecular triage/coverage asset, but no linked longitudinal treatment and outcome data. |

**Decision:** do not start an mCRPC treatment model merely because mCRPC is the
preferred long-term setting. First secure the hard gates below. Until then,
GBM/TMZ remains the only executable synthetic bench, and it remains
`DO NOT PROMOTE`.

This is deliberately a "no selection" decision. Selecting an indication without
data access would convert an ambition into an unvalidated model-building
exercise, which is the failure mode this programme is trying to avoid.

## 2. Selection framework

### 2.1 Hard gates (must all be met before selection)

A candidate cannot be called selected if any gate is unmet. A gate is not a
score and cannot be traded against another gate.

| Gate | Requirement | Evidence needed | Current status |
| --- | --- | --- | --- |
| G1. Governed longitudinal cohort | Patient-level records with baseline state, serial measurements, treatment exposure and outcome | Signed data-use agreement or equivalent lawful access; ethics/consent position; data dictionary | **Unmet for every candidate** |
| G2. Clinical collaborator | Named medical oncologist and data steward accountable for the cohort | Collaboration agreement; named roles; data access route | **Unmet for every candidate** |
| G3. Linkage | At least one patient-level link between pre-treatment biology, treatment and timing, follow-up biology/imaging and outcome | Verified key-level linkage, not declared field names | **Unmet: 0 of 551 audited cohorts link all five** |
| G4. Longitudinal signal | Serial measurements that can be ordered in time and are not purely event flags | Serial PSA/ctDNA/imaging with dates and assay characteristics | **Unmet as a linked treatment cohort** |
| G5. Experimental bridge | Access to a patient-derived or equivalent system for blinded biological validation | Organoid/explant/PDPC/PDX protocol; independent assay; prediction-lock procedure | **Unmet** |

### 2.2 Comparative criteria (used only after the hard gates)

Scores are a structured judgement, not a measurement. `0` = absent/unknown,
`1` = weak/indirect, `2` = usable with material gaps, `3` = strong. They are
shown to make the reasoning auditable; they are **not** summed into a utility
score and cannot override a hard gate.

| Criterion | GBM/TMZ | mCRPC | Melanoma | EGFR NSCLC |
| --- | ---: | ---: | ---: | ---: |
| Longitudinal data quality in this repository | 2 | 1 | 0 | 1 |
| Clinical access / named collaborator | 0 | 0 | 0 | 0 |
| Unmet clinical need | 3 | 3 | 3 | 3 |
| Measurability of tumour evolution | 2 | 3 | 2 | 2 |
| Relevance of acquired resistance | 3 | 3 | 3 | 3 |
| Availability of experimental models | 2 | 2 | 2 | 2 |
| Existing treatment comparator | 3 | 3 | 2 | 2 |
| Feasibility of prospective validation | 1 | 2 | 1 | 1 |
| **Structured total (max 24)** | **16** | **17** | **13** | **14** |

The totals are close and should not be read as a ranking. The decisive facts are
the hard gates: none is met. The totals only explain why mCRPC is the preferred
external-first candidate while GBM remains the current bench.

## 3. Why GBM/TMZ is the current bench

What exists:

- `danon/evosteer.py`: a spatial two-population sensitive/resistant simulator
  with explicit assumed constants and a documented calibration history.
- `danon/dosing.py`: a temozolomide calendar layer and a label-anchored acute
  ANC screen. The screen is a declared screen, not clinical decision support.
- `danon/pkpd.py`: a one-compartment oral PK layer anchored to the FDA label's
  Cmax, clearance and half-life; a declared effect-compartment/cumulative-damage
  PD layer; and an equal-toxicity schedule comparison.
- `danon/eradication_benchmark.py`: a pre-declared synthetic benchmark for
  resistant-subclone elimination and recurrence, with a no-resistance negative
  control and a detection-floor distinction. Its 18 tests pass and the
  production artifact exists; the decision is
  `ERADICATION_ONLY_IN_THE_NO_RESISTANCE_CONTROL`, not resistant-subclone
  elimination in any seeded-resistance scenario.
- Real assets that are **not** a linked treatment cohort: TCGA-GBM prognostic
  data, GLASS paired molecular specimens, BraTS/UPENN imaging, and the
  cBioPortal field inventory.

What is missing:

- No patient-level treatment exposure linked to outcome.
- No verified pre-treatment molecular → treatment → follow-up → outcome chain.
- No measured TMZ concentrations in this repository; PK is label-anchored, not
  population-estimated.
- No measured in-vivo/patient PD potency or target engagement; cell-line ChEMBL
  potency exists, but the kill/effect parameters are assumed or calibrated.
- No organoid/explant validation.
- No ethics-approved prospective cohort.
- One synthetic phantom geometry, not a patient population.

Therefore GBM is a **methods bench**, not a selected clinical indication. Its
failed gates remain failed and its promotion status remains `DO NOT PROMOTE`.

## 4. Why mCRPC is provisional, not selected

Arguments for mCRPC:

- Serial PSA is a practical, repeated, quantitative longitudinal measurement.
- Adaptive therapy and resistance evolution have been studied clinically in
  mCRPC; the engine already carries a published adaptive-vs-standard TTP anchor
  as a dynamics-class calibration target, not as data in this repository.
- Progression and treatment changes are observable in routine records.
- A focused resistance question is well posed: why does the tumour survive
  androgen-directed therapy, and can a strategy delay or prevent that survival?

What would be required before switching:

- A governed cohort with serial PSA, treatment line, dose/schedule, imaging or
  progression, survival and toxicity.
- A named clinical collaborator and data steward.
- A new disease-specific model; the current spatial GBM engine is not an mCRPC
  model and must not be relabelled as one.
- A pre-registered analysis plan and a locked external validation split.

Until those exist, "mCRPC" is a target for partnership conversations, not a
model to build. Building it first would produce a more elaborate simulator with
the same zero linked patients.

## 5. Why not melanoma or EGFR NSCLC now

**Melanoma.** Spatial and immune heterogeneity are important, but the repository
has no melanoma cohort, no immune-model calibration against melanoma data, and
no experimental partner. The existing immune layer in the engine is a declared
hypothesis, not a validated melanoma mechanism.

**EGFR NSCLC.** The repository has a molecular triage/coverage asset and a
declared resistance map, but the coverage analysis is not a longitudinal
treatment cohort and does not link exposure to outcome. The triage question
("which resistance mechanism should be tested?") is different from the
treatment-effect question ("does acting on it improve outcome?"). The former is
a decision-support research question; the latter needs the same hard gates.

## 6. What would change the decision

The decision changes only on evidence, not on preference:

1. **mCRPC partner and data access signed.** Re-run this framework; if G1–G4
   pass, make mCRPC the selected indication and start a disease-specific model.
2. **GBM partner and linked cohort signed.** GBM becomes the selected indication;
   the existing bench is reused, but the model still needs external validation.
3. **Only a molecular cohort, no treatment/outcome.** Do not select it. Use it
   for descriptive/evolution work and state the treatment-effect question as
   unanswerable.
4. **Only retrospective imaging, no treatment.** Do not select it. Imaging
   description is not a treatment-effect dataset.
5. **A collaborator offers an experimental system but no clinical cohort.**
   Start the blinded experimental validation interface; do not claim clinical
   relevance or select an indication for patient benefit.

## 7. Exact blockers

| Blocker | Consequence | What removes it |
| --- | --- | --- |
| 0 of 551 audited cohorts link all five elements | No patient-level treatment-effect estimation | A governed cohort with verified key-level linkage |
| Treatment + timing declared in only 2 of 551 cohorts | Exposure cannot be ordered against specimens or outcomes | A cohort with an agent/regimen and a line-start anchor |
| 44 cohorts have serial sampling + a collection anchor; 0 also have treatment start | Evolution can be described, not tied to treatment | Longitudinal cohort with treatment dates |
| 493 of 551 cohorts never measured serial sampling | Absence cannot be inferred | Value-level data, not field inventories |
| No measured patient PK or in-vivo PD | Dose–exposure–effect cannot be estimated; cell-line IC50 is not a substitute | Rich/sparse PK sampling, PD assays with target engagement, toxicity labs |
| No patient-derived experimental system | Predicted resistance cannot be tested biologically | Organoid/explant/PDPC/PDX collaboration |
| No prospective cohort or ethics approval | No clinical utility claim | Prospective protocol and governance |

## 8. Non-claims

- This document does not select a cancer for clinical use.
- It does not claim that mCRPC is more likely to benefit than GBM.
- It does not claim that the existing GBM model predicts patients.
- It does not convert a structured score into evidence.
- It does not authorize a treatment recommendation.

## 9. Immediate actions

1. Use GBM/TMZ only as the synthetic methods bench; keep `DO NOT PROMOTE`.
2. Open partnership conversations for **one** indication, starting with mCRPC
   because serial PSA makes the longitudinal question concrete.
3. Ask every potential partner for the fields in
   [`CLINICAL_DATA_DICTIONARY.md`](CLINICAL_DATA_DICTIONARY.md), not for a
   generic "dataset".
4. Do not start a new disease model until G1–G4 are met.
5. Record the outcome of each conversation as a decision record; do not let a
   warm conversation become an assumed data source.
