# Decision-Change Study Protocol

## Study Objective

**Primary question**: Does showing the triage analysis (resistance map coverage gaps, named vs. unnamed mechanisms from real-cohort data) alter what molecular tests a tumor board orders for EGFR-mutant NSCLC patients?

**Secondary questions**:
1. Does the triage change the specific mechanisms tested (e.g., T790M, C797S, PIK3CA, PTEN, NRAS, CCND1, FGFR1)?
2. Does the triage reduce the number of "not assessed" mechanisms reported?
3. Is the change in test ordering sustained at follow-up?

---

## Background and Rationale

The repository's resistance map was measured against two real MSK cohorts (2,943 samples, 736 EGFR-mutant):

- **T790M** appeared in 97 samples
- **C797S** appeared in 20 samples
- **154 EGFR-mutant sample-events** carry a mechanism the map names
- **21** carry a mechanism the map does not name (the gap)
- The gap genes are **NRAS** (9 events), **CCND1** (6 events), **FGFR1** (6 events)
- **Map coverage**: 88% (154/175 named+unnamed events)

The triage system's purpose is to surface these gaps so that clinicians ordering molecular profiles are aware of what *is* and *is not* covered by the current map. The question is whether this awareness changes test-ordering behavior.

---

## Study Design

### Overview

A **randomized controlled trial** with two arms:

- **Intervention arm**: Tumor board receives the triage analysis (coverage fraction, gap analysis, named vs. unnamed mechanisms) alongside the molecular report
- **Control arm**: Tumor board receives the molecular report alone, without the triage analysis

Both arms make independent test-ordering decisions for the same set of patients.

### Setting

Multi-center tumor board conference involving NSCLC molecular tumor boards. Participants are practicing oncologists pathologists who order molecular profiling tests as part of routine clinical care.

### Eligibility

- Patients with EGFR-mutant NSCLC being considered for next-line molecular profiling
- Tumor board members who consent to participate
- Exclusion: patients already enrolled in a prospective trial of test-ordering interventions

### Sample Size

Derived by `danon/study_data_requirements.py::design_summary()`, not quoted:
`tests/test_study_data_requirements.py` fails if this section stops matching the
computed design, so the numbers below cannot drift from the arithmetic.

- Expected baseline rate of "not assessed" mechanisms: **30%** (from parser analysis of typical reports)
- Target: **20%**, an absolute reduction of **10 percentage points**
- Two-sided alpha 0.05, power 80%: **294 per arm (588 in total)**
- One interim look at an O'Brien-Fleming boundary inflates this to **297 per arm**
- Accounting for 10% dropout: **330 per arm, 660 patients** enrolled in total

A 5-point effect (30% to 25%) needs roughly four times that sample. The 10-point
effect is pre-specified because it is the smallest change that would alter a
board's ordering practice, not because it is the easiest to power.

### Randomization

- **Cluster randomization by tumor board** (not individual patients) to avoid contamination within boards
- Stratify by center and by whether the board has prior experience with the triage analysis
- 1:1 allocation (intervention vs. control)

### Timeline

- **Run-in period**: 2 months for site setup, consent, and triage integration
- **Data collection period**: 12 months (or until 660 patients accrued)
- **Follow-up analysis**: 2 months after data collection ends

---

## Intervention Details

### What the intervention arm receives

For each patient presented at tumor board, the following is provided alongside the molecular report:

1. **Cohort coverage summary**:
   - 2,943 EGFR-mutant samples examined across two real MSK cohorts
   - Map covers 88% of observed bypass events
   - 12% residual gap (NRAS 9, CCND1 6, FGFR1 6 sample-events)

2. **Named mechanisms with cohort evidence**:
   - T790M in 97 samples
   - C797S in 20 samples

3. **Gap analysis**:
   - Mechanisms the map does not name but appear in real tumours
   - NRAS, CCND1, FGFR1 with sample counts
   - Explicit statement: "These are measured gaps, not predictions of clinical actionability"

4. **Parser gap analysis** (automatically generated from the report text):
   - Which mechanisms are detected, tested negative, or not assessed in the specific report
   - Evidence text for each reading
   - Reasons why each mechanism received its status

5. **Disclaimer** (prominently displayed):
   > "This analysis has not been shown to stop or cure cancer or improve survival. Coverage fractions apply to selected MSK cohorts, not the general population. A 'not assessed' verdict means the report contained no explicit result for the mechanism — it does not mean the mechanism is absent from the tumour."

### What the control arm receives

- The molecular report alone
- No coverage summary, gap analysis, or cohort data
- No disclaimer (standard of care)

---

## Primary Endpoint

**Proportion of mechanisms ordered that are "not assessed" (i.e., the report text contained no explicit positive or negative result for them).**

- Measured per patient: for each mechanism the tumor board considers ordering, record whether the resulting report would yield a "not_assessed" status
- Primary comparison: difference in this proportion between intervention and control arms
- Direction: intervention expected to **reduce** the proportion of "not assessed" mechanisms

**Alternative primary endpoint** (if mechanism-level ordering data is not available):
- Proportion of tumor boards that order **at least one additional test** targeting a gap mechanism (NRAS, CCND1, or FGFR1) in the intervention arm vs. control

---

## Secondary Endpoints

1. **Change in specific test ordering**:
   - Proportion of boards ordering T790M testing (expected unchanged — already well-established)
   - Proportion of boards ordering C797S testing (expected modest increase in intervention arm)
   - Proportion of boards ordering gap mechanism testing (NRAS, CCND1, FGFR1; expected increase in intervention arm)

2. **Reduction in untested gaps**:
   - Change in the number of "not_assessed" mechanisms per report between arms

3. **Sustained effect**:
   - Comparison of test ordering at initial presentation vs. at follow-up (if repeat tumor board review is possible)

4. **Clinical actionability tracking** (exploratory):
   - Whether any changed test ordering led to a change in subsequent treatment decision within 90 days
   - **Not a primary endpoint** — exploratory only, underpowered for outcome claims

---

## Data Collection

### Per-patient data fields

| Field | Description |
|---|---|
| Patient ID | De-identified |
| Tumor board arm | Intervention vs. control |
| Date of review | |
| Molecular report text | Full text submitted for profiling |
| Mechanisms considered | List of mechanisms the board debated ordering testing for |
| Status of each mechanism | detected / tested_negative / not_assessed (as parsed by `parse_report`) |
| Evidence text | The specific sentence/phrase in the report that led to the status |
| Gap mechanisms identified | Whether NRAS, CCND1, or FGFR1 were noted as gaps |
| Board member ID | For clustering and random effects |

### Data sources

1. **Molecular reports**: Actual reports from clinical sequencing laboratories (de-identified)
2. **Triage output**: Generated by `coverage_summary()` and `parser_gap_analysis()` from `danon.coverage_analysis`
3. **Test ordering decisions**: Captured via tumor board questionnaire / EMR data
4. **Follow-up treatment data**: EMR review within 90 days (exploratory only)

### Data management

- All data stored on secure, de-identified server
- Link keys kept in separate, encrypted map
- Data retention: 5 years after study close
- IRB approval required before any data collection begins

---

## Statistical Analysis Plan

### Primary analysis

- **Test**: Two-sample test for proportions (intervention vs. control)
- **Metric**: Proportion of mechanisms ordered that receive "not_assessed" status
- **Model**: Logistic regression with arm as predictor, adjusting for cluster (tumor board) as random effect
- **Handling of ties**: If a board orders multiple mechanisms for one patient, count each mechanism separately (clustered robust standard errors)
- **Missing data**: Sensitivity analysis using multiple imputation; primary analysis on complete cases only

### Secondary analyses

1. **Mechanism-specific proportions**: Chi-square test for each mechanism (T790M, C797S, NRAS, CCND1, FGFR1, PIK3CA, PTEN)
2. **Gap mechanism ordering**: Fisher's exact test for NRAS/CCND1/FGFR1 ordering proportions
3. **Cluster-robust variance**: All p-values adjusted for cluster randomization
4. **Exploratory**: Logistic regression including center as covariate; interaction test for whether effect differs by center experience with triage

### Interim analysis

- **One interim look** after 330 patients (50% of target enrollment)
- **Stopping rule for futility**: if the predictive probability of reaching the 10-point target at the final analysis is <20%, continue to full accrual
- **Stopping rule for benefit**: if the posterior probability of a ≥10 percentage-point reduction is >97%, recommend early stopping
- **Alpha spending**: O'Brien-Fleming approach; final alpha = 0.048, interim alpha = 0.002

### Analysis population

- **Primary**: All patients with analyzable molecular reports and test-ordering data
- **Per-protocol**: Patients who received the full intervention (intervention arm only) and had no protocol deviations affecting triage exposure
- **Sensitivity**: Excluding patients from tumor boards with <3 months' experience

---

## Operational Details

### Triage integration workflow

1. After molecular report is available, the triage module runs automatically:
   - `coverage_summary()` → cohort coverage numbers
   - `parser_gap_analysis(report_text)` → parser-based gap analysis for that specific report
   - Both outputs are formatted and presented to the tumor board

2. **Presentation format** (to be designed with UX input):
   - One-page summary shown at the top of the tumor board agenda
   - Interactive session: board members can drill into each mechanism's status
   - Disclaimer displayed in footnotes

3. **Minimal burden**: The triage module makes no network calls; all data are from the recorded `outputs_real/triage_cohort.json` and the parser running locally on the report text. Integration should add <2 minutes to the board review.

### Integration with existing code

The following existing modules are reused without modification:

- `danon.triage_validation.load_triage_cohort()` — reads the recorded probe result
- `danon.coverage_analysis.coverage_summary()` — compact coverage block
- `danon.coverage_analysis.parser_gap_analysis()` — parser breakdown of a specific report
- `danon.coverage_analysis.cohort_vs_parser_gap()` — cross-walk between cohort and parser
- `danon.coverage_analysis.print_coverage_report()` — human-readable output

No code changes are required in the repository itself; the study is an **observational use** of the existing triage output.

### Quality control

- **Inter-rater reliability**: 20% of tumor boards have two independent reviewers classify the same mechanisms; ICC >0.8 required
- **Parser validation**: For a random subset, manually verify that `parse_report` output matches the board's reading of the report
- **Cohort record integrity**: Periodic check that `outputs_real/triage_cohort.json` has not been modified since study start

---

## Ethical and Disclaimer Considerations

### Core disclaimer (must be prominent in all presentation materials)

> "This repository has not been shown to stop or cure cancer or improve survival. The coverage fractions reported apply to selected MSK cohorts (2,943 EGFR-mutant samples), not the general population. A 'not assessed' verdict means the report contained no explicit result for the mechanism — it does not mean the mechanism is absent from the tumour. This analysis is for clinical decision support only and does not replace clinician judgment."

### Informed consent

- Tumor board members consent to participate and to de-identified data collection
- Patients are not directly enrolled; their data are de-identified before analysis
- Consent form explicitly states: "This study examines whether a decision-support tool changes test ordering; it does not test whether the tool improves patient outcomes."

### Harm mitigation

- The intervention carries **minimal risk**: it presents already-recorded cohort data and parser output
- No patient-identifiable information is shared beyond the study team
- The disclaimer ensures no false expectations of clinical efficacy
- If any tumor board member experiences distress from the material, they may withdraw from the study

### Regulatory status

- This is **not a clinical trial of a medical device or drug**
- It is a **decision-support evaluation** using existing, de-identified data
- IRB review required; likely categorized as "exempt" or "minimal risk" given de-identification

---

## Timeline and Milestones

| Milestone | Target Date |
|---|---|
| IRB approval | Month 1 |
| Site setup & triage integration | Month 2 |
| Consent and training of tumor board members | Month 3 |
| Data collection start | Month 4 |
| Interim analysis (50% enrollment) | Month 8 |
| Data collection end | Month 12 |
| Final analysis and report | Month 14 |
| Publication of results | Month 18 |

---

## Deliverables

1. **Study protocol** (this document)
2. **Statistical analysis plan** (finalized after IRB approval)
3. **Triage presentation template** (one-page summary for tumor board)
4. **Data collection toolkit** (questionnaire, data dictionary, de-identification procedures)
5. **Final report** with results, limitations, and interpretation
6. **Manuscript** for peer-reviewed publication (expected: "Does decision-support triage change test ordering in EGFR-mutant NSCLC tumor boards?")

---

## Appendix: Mapping Study Endpoints to Code

| Study endpoint | Code module | Function |
|---|---|---|
| Proportion "not assessed" | `danon.coverage_analysis.parser_gap_analysis()` | Returns `n_not_assessed` per report |
| Gap mechanism identification | `danon.coverage_analysis.cohort_vs_parser_gap()` | Reconciliation of cohort gaps vs. parser gaps |
| Cohort coverage numbers | `danon.coverage_analysis.coverage_summary()` | `map_coverage_fraction`, `total_gap_samples`, gap-by-gene breakdown |
| Mechanisms detected/tested negative | Same as above | `n_detected`, `n_tested_negative` |
| Human-readable report | `danon.coverage_analysis.print_coverage_report()` | Terminal-readable output (adapted for UI) |

These modules are used **as-is** — no code modifications are needed for the study data collection. The study simply records the outputs that the triage system already produces.

---

## Appendix: Example Workflow for One Patient

1. **Molecular report received**: "EGFR exon 19 deletion. T790M detected. C797S not tested."
2. **Parser runs** (`parse_report`): Detects T790M as `detected`, C797S as `not_assessed` (no result beside it)
3. **Cohort check runs** (`coverage_summary`): 88% coverage; gap genes NRAS, CCND1, FGFR1 noted
4. **Intervention arm**: Tumor board sees:
   - "88% of EGFR-mutant bypass events are named in the map"
   - "Gap: NRAS (9), CCND1 (6), FGFR1 (6) sample-events in real cohorts"
   - "Parser: T790M detected; C797S not assessed (no result beside it)"
   - Prominent disclaimer
5. **Control arm**: Tumor board sees only the molecular report
6. **Both arms**: Record which additional tests they would order (e.g., NRAS testing, CCND1 FISH, FGFR1 sequencing)
7. **Outcome**: Compare "not_assessed" proportions and gap mechanism ordering between arms

---

## Contact and Governance

- **Study chair**: [To be appointed]
- **Data safety monitoring board**: [To be appointed]
- **Data manager**: [To be appointed]
- **IRB protocol number**: [To be assigned]
- **Protocol version**: 1.0 (date of IRB approval)
- **Protocol amendments**: Managed by study chair with DSMB approval

---

## References (within the codebase)

- `danon/triage_validation.py` — MSK cohort provenance and what the check cannot show
- `danon/coverage_analysis.py` — coverage numbers, parser gap analysis, cohort-vs-parser reconciliation
- `danon/report_intake.py` — `parse_report`, `triage_from_report`, status classification
- `danon/cancer_dossier.py` — `MolecularProfile`, `ResistanceMechanism`, `EvidenceStatus`
- `danon/provenance.py` — `EvidenceStatus` enum (ESTABLISHED, PROVEN_FAILED, UNKNOWN, PROVEN_FAILED)
- `outputs_real/triage_cohort.json` — recorded probe result (2,943 samples, 88% coverage)
---

## Appendix C — Public data sources, and what each can actually bear

Verified on 2026-10-25 by `_regulatory_sources_probe.py`, which asks cBioPortal
for each study's own clinical-attribute list and records the answer to
`outputs_real/regulatory_sources_probe.json`. A study "has survival data" only
if the release lists a time field **and** an event field; the probe checks both.

| Study | Outcome fields the release publishes | Access |
|---|---|---|
| `bm_nsclc_mskcc_2023` (NSCLC brain mets) | `OS_MONTHS`, `OS_STATUS`, `PFS_MONTHS`, `PFS_STATUS`, `INTRACRANIAL_DISEASE_PROGRESSION` | public cBioPortal API |
| `nsclc_ctdx_msk_2022` (ctDNA) | `OS_MONTHS`, `OS_STATUS` | public cBioPortal API |
| `luad_mskimpact_2021` (LUAD) | `OS_MONTHS`, `OS_STATUS`, `DFS_MONTHS`, `DFS_STATUS` | public cBioPortal API |
| `luad_tcga_pan_can_atlas_2018` | `OS_*`, `PFS_*`, `DFS_*`, `DSS_*` | public cBioPortal; some raw data controlled |
| `msk_met_2021` (MSK-MET) | `OS_MONTHS`, `OS_STATUS` | public cBioPortal API |
| AACR GENIE BPC NSCLC v2.0 | `OS`, imaging-assessed PFS, oncologist-assessed PFS, response category | Synapse account + use terms |
| Project Data Sphere | OS/PFS/response, trial by trial | registration + data-use agreement |
| SEER (Georgia/California linkage) | OS, cause-specific survival | restricted: US institution, secure enclave |
| Flatiron–Foundation Medicine CGDB | OS, progression, tumour response | commercial licence |

**What this table changes about the protocol.** The brain-metastasis cohort does
publish PFS, which is stronger than assumed when the protocol was first written.
It still does not bind that PFS to a named treatment line or agent, so it
supports a **prognostic** association, not a treatment-effect comparison. That
distinction is what keeps rung 2 from being read as rung 4.

**What no public cohort contains:** the tests a tumour board ordered after
seeing the triage. That is the protocol's primary endpoint and it has to be
collected. `danon/regulatory_evidence.py::outcome_gap_analysis()` states this
as a table rather than a caveat.

---

## Appendix D — The evidence ladder this protocol sits on

| Rung | Question | Design that establishes it | Where this repository stands |
|---|---|---|---|
| 1 | Do the named mechanisms occur in real tumours? | Count against public cohorts, with an unnamed residual | **Established** — 2,943 samples, 88% coverage, 21-event residual |
| 2 | Does a computed score associate with survival? | Pre-specified association test, permutation null, explicit refusals | **Emerging** — GLASS OS association C=0.412, p=0.002, n=173/126, lost after adjustment |
| 3 | Does the triage's reading agree with a curated endpoint? | Score the tool against GENIE BPC's curated response/PFS | **Empty** — not wired |
| 4 | Does showing it change a decision, and does that help? | **This protocol** | **Empty** — no patient enrolled |
| 5 | Is it cleared or approved for that use? | Premarket submission on rungs 3–4 | **Empty** — no submission |

Rungs do not roll up. Rung 1 proves the map measures something real; rung 2
proves one score carries prognostic signal in one cohort; neither is evidence
that showing the triage to a tumour board helps anybody. Rung 4 is the only
rung that can carry the claim the banner refuses, and it can only be reached by
running this study.

---

## Appendix E — Audit ledger for a reviewer

Every published quantity, its bytes, and its re-derivation, from
`danon/regulatory_evidence.py::audit_ledger()`:

| Quantity | Value | Record | Field | Re-derive |
|---|---|---|---|---|
| samples examined | 2943 | `outputs_real/triage_cohort.json` | `summary.n_samples` | `python _triage_cohort_probe.py` |
| EGFR-mutant samples | 736 | same | `summary.n_egfr_mutant_samples` | same |
| map-named events | 154 | same | `summary.map_named_events` | same |
| map-unnamed events | 21 | same | `summary.map_unnamed_events` | same |
| coverage fraction | 0.88 | same | `summary.map_coverage_fraction` | same |
| T790M / C797S samples | 97 / 20 | same | `summary.t790m_samples`, `summary.c797s_samples` | same |
| residual by gene | NRAS 9, CCND1 6, FGFR1 6 | same | `summary.unnamed_by_gene` | same |
| parser verdicts | per-reading | computed | `ParsedReport.readings[].evidence` | `python -c "from danon.report_intake import parse_report; ..."` |
| parser rule audit | 0 problems | computed | `report_intake_audit()` | `python -c "... import report_intake_audit; print(report_intake_audit())"` |
| survival association | C=0.4118, p=0.002 | `outputs_real/survival_association_probe.json` | `model_score.*` | `python -u _online_survival_probe.py` |

Every parser verdict carries its **source segment verbatim** in
`MarkerReading.evidence` and its **reason** in `MarkerReading.reason`. That is
what makes the output reviewable: a reviewer can look at the sentence the
verdict came from without trusting the parser, which is also the property that
keeps a text-level function inside the non-device CDS space
(`danon/regulatory_evidence.py::cds_classification()`).

---

## Appendix F — What this protocol will *not* produce

- A claim that the software cures cancer, improves survival, or predicts
  response. Rung 4 is empty until the study runs, and the study's own result may
  be null — a null result is a result and is reported as one.
- A prevalence estimate from the coverage cohorts. Both are selected series and
  their counts carry no interval.
- A regulatory clearance. Rung 5 follows rungs 3–4; the protocol is the input to
  a submission, not a substitute for one.
- A conclusion about any individual patient. A trial estimates an effect in a
  population; it never licenses a per-person directive, which is why the
  dossier's `forbidden_output_audit` still fails the build on a dose field.
