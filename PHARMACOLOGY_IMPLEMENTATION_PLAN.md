# Pharmacology implementation plan

**Status as of 2026-11-12.** This is an implementation plan, not a validated
pharmacology engine. It separates what the repository currently implements,
what can be built and tested without a partner, and what genuinely requires
measured data. No treatment recommendation follows from any component here.

## 1. Current state

### 1.1 What exists

| Component | Implementation | Status | Evidence |
| --- | --- | --- | --- |
| Oral PK | One-compartment model with first-order absorption; F=1; CL=5.5 L/h/m²; t½=1.8 h; V derived as CL/ke; absorption t½=0.25 h declared | **Label-anchored, not population-estimated** | `danon/pkpd.py`; `outputs_real/pkpd_toxicity.json`; `outputs_real/drug_units_probe.json` |
| PK anchor check | Predicted oral Cmax 7.636 mg/L vs label 7.5 (+1.82%); AUC residual −0.0225% | **Passes its declared anchor** | same |
| PD | Effect compartment + bounded cumulative damage with repair; effect t½ 2 d, EC50 1.0 mg/L, Hill 2, damage formation 1/180/day, repair t½ 730 d | **All in-vivo PD parameters assumed** | same |
| Cell-line potency asset | ChEMBL temozolomide IC50 records on glioma lines; censoring retained; units harmonised; engine ratio refused while its EC50 unit is undeclared | **Measured in cell lines, not in-vivo PD** | `danon/pharmacology.py`; `outputs_real/pharmacology_parameter_registry.json` |
| Acute toxicity | Label-anchored ANC screen against 1.5 × 10⁹/L; marrow kernel fitted to one label nadir day | **Declared screen, not clinical safety** | `danon/dosing.py`; label quotes |
| Cumulative toxicity | Bounded damage state with slow repair; equal-toxicity matching by bisection | **Declared, not validated** | `danon/pkpd.py` |
| Spatial drug transport | Diffusion/clearance in the engine; diffusion and clearance constants assumed | **Assumed** | `danon/evosteer.py` |
| Equal-toxicity comparison | Target 0.024639; four schedules matched; sensitivity max relative scale range 0.833 | **Model-conditional result** | `outputs_real/pkpd_toxicity.json` |
| Eradication benchmark | Pre-declared synthetic elimination/recurrence benchmark | **Implemented; 18 tests pass; artifact exists; control-only decision** | `danon/eradication_benchmark.py`; `tests/test_eradication_benchmark.py`; `outputs_real/eradication_benchmark.json` |

### 1.2 What is missing

- No measured patient concentrations, dose-relative sampling times, or
  covariates.
- No population PK (inter-individual/inter-occasion variability, covariate
  effects, Bayesian individual prediction).
- Cell-line potency exists in `danon/pharmacology.py`, but there is no measured in-vivo or patient PD, target engagement, or exposure–response relationship.
- No active metabolite (MTIC) model, protein binding, blood–brain barrier
  transport, or efflux.
- No measured tumour penetration or spatial drug distribution.
- No platelet, hepatic, renal, or other healthy-tissue toxicity model.
- No measured drug-B toxicity or interaction; combination toxicity is not
  represented.
- No CTCAE-grade mapping; the ANC screen is a label-anchored threshold, not a
  grade.
- No external validation against a published pharmacological benchmark beyond
  the label anchor.
- No treatment-interruption or dose-modification event model.

### 1.3 What the PK/PD result does and does not establish

The model reproduces the label's Cmax within 1.82% and the dose/clearance AUC
identity within 0.03%. That is an **anchor check**, not validation: the
absorption half-life is declared, the in-vivo PD parameters are assumed (the
cell-line IC50 asset is not an in-vivo PD estimate), and no patient
concentration was used. The equal-toxicity comparison holds cumulative damage
fixed by construction; it does not show that the schedules are equally safe in
patients. The matched doses are sensitive to the declared PD assumptions (up to
83% relative scale range), so the ranking is conditional on those assumptions.

The measured ChEMBL asset adds a molar scale check, not a calibration. The
cached glioma-line set has 50 records (31 exact, 19 right-censored); the
exact-only median IC50 is 134.97 µM (496-fold spread; most potent 6.43 µM). The
label oral Cmax is 7.5 mg/L ≈ 38.63 µM, and the declared PD EC50 is 1.0 mg/L ≈
5.15 µM. The assumed EC50 is therefore close to the most potent cell-line value
(1.25×) but about 26.2× below the exact-only median. A cell-line viability IC50
is not an in-vivo effect-compartment EC50, so this does not validate the
assumed PD; it shows that the assumption sits at the potent edge of the measured
distribution, which is a reason to obtain in-vivo PD rather than describe the
value as measured.

## 2. Design principles

1. **Modular.** Each component has a typed interface, its own tests and its own
   provenance record.
2. **Independently testable.** A component must recover a known parameter on
   synthetic data with a negative control before it touches patient data.
3. **Traceable.** Every parameter carries `OBSERVED`, `TRANSCRIBED`,
   `ESTIMATED`, `ASSUMED` or `SYNTHETIC`, with a source or an explicit refusal.
4. **Outcome-blind calibration.** PD and toxicity parameters are calibrated
   against measured pharmacology, not against survival or a desired schedule
   ranking.
5. **No hidden extrapolation.** A model that is outside its support returns an
   abstention, not a number.
6. **No clinical recommendation.** The output is a research estimate with an
   interval and a stated assumption set.

## 3. Component plan

### P1. Population pharmacokinetics

**Question:** What concentration–time profile does a dose produce across a
population, and what explains between-patient variation?

**Current:** one-compartment oral model with label population values; no random
effects.

**Required data:** rich PK sampling (multiple times per dose) in a subset;
sparse trough/peak sampling in the cohort; dose history with exact times;
covariates (age, weight, body surface area, renal/hepatic function, concomitant
drugs); assay lower limit; sample handling.

**Method:** nonlinear mixed-effects model (or a Bayesian hierarchical model) with
inter-individual and inter-occasion variability; covariate selection pre-specified;
posterior predictive checks; visual predictive checks; bootstrap intervals.

**Validation:** parameter recovery on synthetic data with known truth; bias and
precision for AUC/Cmax; coverage of prediction intervals; external holdout by
site or period; no tuning on the locked test set.

**Acceptance:** pre-specified bias/coverage thresholds met on an external
holdout; the model abstains outside the covariate support.

**Blockers:** no measured concentrations; no partner; no assay/ sampling
protocol.

**Can existing data do it?** No. The label provides a population anchor, not
individual observations.

### P2. Individual PK variation and Bayesian updating

**Question:** Given a patient's covariates and a few concentrations, what is
their likely exposure?

**Current:** none.

**Required data:** P1 plus sparse sampling and dose times.

**Method:** empirical Bayes individual prediction from the P1 model; propagate
uncertainty; report shrinkage; refuse when the sample is uninformative.

**Validation:** individual prediction error on held-out rich profiles;
calibration of the individual interval; negative control with scrambled dose
times.

**Acceptance:** interval coverage and bias meet pre-specified thresholds; an
abstention is emitted when the individual estimate is dominated by the prior.

**Blockers:** P1 and measured data.

### P3. Pharmacodynamics and target engagement

**Question:** What biological effect does a concentration produce in sensitive
and resistant populations?

**Current:** effect-compartment model with assumed EC50/Hill; engine kill law
with an undeclared concentration unit and assumed kill maxima. Cell-line IC50
records exist in `danon/pharmacology.py`, but they are heterogeneous assay
readouts, not in-vivo PD.

**Required data:** measured potency (IC50/EC50/Emax) by cell population and
drug; target engagement or pathway readout; time-course; viability assay;
replicate and batch structure; drug-free and vehicle controls.

**Method:** fit a saturating Emax/Hill model to measured dose–response; estimate
between-model/batch variation; test identifiability of EC50 and Emax; propagate
to the engine only after the unit and scale are declared.

**Validation:** parameter recovery on synthetic dose–response; held-out drug or
cell line; prediction of an independent assay; negative control with a
non-targeting drug.

**Acceptance:** potency estimate with a confidence interval; the kill law is
identifiable at the measured scale; no fitting to patient outcome.

**Blockers:** no measured in-vivo PD; engine EC50 unit undeclared; no lab partner.

**Note:** the repository has already measured that the engine's kill law is
homogeneous of degree 0 in (concentration, EC50), so relabelling units alone
does not identify potency. A measured potency is required, not a unit change.

### P4. Exposure–response link

**Question:** How does the simulated concentration profile translate into
tumour kill and resistance selection?

**Current:** the engine applies a saturating kill to the standing population;
the link from the PK/PD model to the engine is not calibrated.

**Required data:** P1/P3 plus measured tumour response over time; ideally a
PDX/organoid exposure–response with the same drug and schedule.

**Method:** pre-specify the link function; fit on a calibration split; test on a
held-out schedule; compare against a no-link/null model; propagate PK/PD
uncertainty into the simulation.

**Validation:** held-out schedule prediction; calibration of the response;
negative control with a drug that has no target.

**Acceptance:** the link beats a no-link model on a locked external schedule;
otherwise it is reported as unsupported.

**Blockers:** P1, P3, experimental data.

### P5. Tumour penetration and spatial distribution

**Question:** What concentration reaches the tumour, and how does spatial
heterogeneity change the response?

**Current:** uniform diffusion/clearance constants; optional heterogeneous
diffusion/clearance patterns; no measured drug concentration in tumour.

**Required data:** DCE/DSC perfusion or DTI for transport; measured drug
concentration in tumour/plasma; spatial pathology; vessel density; blood–brain
barrier status for CNS tumours.

**Method:** a spatial transport model with measured or fitted D(x); validate
against concentration measurements; do not fit transport to survival.

**Validation:** predicted vs measured spatial concentration; held-out case;
sensitivity to the transport field; a null model with uniform transport.

**Acceptance:** spatial prediction error within a pre-specified tolerance; if
no concentration data, the spatial claim is refused.

**Blockers:** no tumour concentration measurements; imaging is not a drug
concentration.

### P6. Treatment interruption and dose modification

**Question:** How do delays, reductions and stop rules change exposure and
outcome?

**Current:** calendars are fixed; the engine has no event-driven dose
modification.

**Required data:** actual administration dates, dose reductions, delays,
stop reasons, toxicity events, and the rule used by the clinician.

**Method:** an event model that maps toxicity/lab values to dose actions;
separate the rule from the outcome; simulate the observed rule vs alternatives.

**Validation:** reproduce the recorded dose history on held-out patients;
compare to a no-modification model; test the rule's sensitivity.

**Acceptance:** dose-history reproduction within a pre-specified error; no
outcome-based tuning.

**Blockers:** no line-level dose history; no toxicity linkage.

### P7. Cumulative toxicity and healthy-tissue exposure

**Question:** What harm does the same exposure cause to marrow and other healthy
tissue, and how does it accumulate?

**Current:** ANC screen anchored to the label; cumulative damage state assumed;
no platelets/other organs; drug-B potency assumed.

**Required data:** serial ANC/platelets, CTCAE grades, dose actions, baseline
organ function, concomitant drugs; for other organs, the relevant labs.

**Method:** a semi-mechanistic myelosuppression model (proliferation/
maturation compartments) or a pre-specified ordinal model; cumulative damage
with repair; external validation against published benchmarks; no fitting to
efficacy.

**Validation:** nadir/day calibration against the label and an independent
cohort; grade distribution; held-out patient prediction; negative control with
a non-myelosuppressive drug.

**Acceptance:** pre-specified calibration and discrimination; the model
abstains outside its data support; it is labelled a research model, not a
clinical safety rule.

**Blockers:** no patient labs/toxicity; no drug-B data; the current screen is a
single-agent declared model.

### P8. Combination pharmacology

**Question:** Do two drugs interact pharmacokinetically or
pharmacodynamically, and how should combination toxicity be represented?

**Current:** the engine has two drugs but no interaction model; combination
toxicity is not represented.

**Required data:** single-agent and combination PK; isobologram/response
surface; overlapping toxicity; sequence-dependent effects.

**Method:** pre-specified interaction model (additive, synergistic,
antagonistic); separate PK interaction from PD interaction; test both
directions.

**Validation:** held-out combination; negative control with no interaction;
dose–response surface.

**Acceptance:** interaction estimate with an interval; no combination
recommendation from synthetic data.

**Blockers:** no combination data; no partner.

## 4. Parameter provenance

| Parameter | Current value | Tier | Source | What would upgrade it |
| --- | --- | --- | --- | --- |
| Temozolomide CL | 5.5 L/h/m² | `TRANSCRIBED` | FDA label | Population estimate with covariates |
| Temozolomide t½ | 1.8 h | `TRANSCRIBED` | FDA label | Rich sampling |
| Temozolomide Cmax (150 mg/m² oral) | 7.5 mg/L | `TRANSCRIBED` | FDA label | Measured cohort Cmax |
| Absorption t½ | 0.25 h | `ASSUMED` | declared | Measured absorption phase |
| V | CL/ke ≈ 14.28 L/m² | `ESTIMATED` | derived | Population estimate |
| PD effect t½ | 2 d | `ASSUMED` | declared | Target-engagement time course |
| PD EC50 | 1.0 mg/L | `ASSUMED` | declared | Measured in-vivo potency |
| Cell-line IC50 (ChEMBL) | heterogeneous glioma-line records | `OBSERVED` | `danon/pharmacology.py` | In-vivo PD with target engagement; declared assay/readout mapping |
| PD Hill | 2.0 | `ASSUMED` | declared | Measured dose–response |
| Damage formation | 1/180 per day | `ASSUMED` | declared | Toxicity time course |
| Damage repair t½ | 730 d | `ASSUMED` | declared | Recovery data |
| ANC floor | 1.5 × 10⁹/L | `TRANSCRIBED` | FDA label | Local protocol/cohort |
| Marrow kernel | log-normal, fitted to one nadir day | `ASSUMED` | declared | Serial ANC data |
| Drug-B toxicity | 0.7 relative weight | `ASSUMED` | engine | Measured potency |
| Engine kill maxima/EC50 | unitless | `ASSUMED`/`CALIBRATED` | `evosteer.py` | Measured PD |

## 5. Execution phases

### Phase 0 — provenance and schema (implemented)

- `danon/pharmacology_registry.py` freezes the parameter table above in a
  machine-readable artifact.
- Its schema validator rejects a parameter without a tier/source and records
  undeclared units as separate blockers.
- `tests/test_pharmacology_registry.py` covers the tier contracts, the
  duplicate/missing-source failures and the cell-line asset label.
- Synthetic parameter-recovery tests for P1/P3/P7 and the negative controls
  (wrong model, scrambled dose times, no-drug arm) remain to be added.
- No patient data are touched.

**Deliverable:** `outputs_real/pharmacology_parameter_registry.json` plus tests.
The registry is schema-valid but not clinical pharmacology: the engine EC50 unit
is undeclared and no in-vivo PD is measured.

### Phase 1 — popPK (requires data)

- Write the analysis plan and data request.
- Obtain rich/sparse PK and dose times.
- Fit, validate on a site/period holdout, freeze.
- Do not link to outcome until P1 passes.

### Phase 2 — PD calibration (requires lab)

- Obtain measured potency for sensitive/resistant populations.
- Fit, validate on an independent assay/drug.
- Propagate to the engine with uncertainty.

### Phase 3 — toxicity (requires data)

- Obtain serial labs, grades and actions.
- Fit the myelosuppression model; validate against the label and an independent
  cohort.
- Add platelet/other organ models only with data.

### Phase 4 — spatial penetration (requires imaging + concentrations)

- Obtain paired imaging and drug concentration.
- Fit/validate transport; refuse if only imaging is available.

### Phase 5 — combinations (requires interaction data)

- Add only after single-agent P1–P4 pass.

### Phase 6 — external validation

- Lock the model; test on an independent cohort; report calibration and
  decision-curve/utility only if a prospective study exists.

## 6. Gates

Treatment-strategy optimisation may not begin until:

1. P1 popPK passes an external holdout.
2. P3 PD passes an independent assay.
3. P4 exposure–response beats a no-link model on a locked schedule.
4. P7 toxicity passes calibration on an independent cohort.
5. The parameter registry has no untiered parameter and no undeclared-unit blocker.
6. The model's support and abstention rules are declared.

Even then, the output is a research hypothesis, not a prescription.

## 7. What can be done without a partner

- The parameter registry and schema (`danon/pharmacology_registry.py`).
- Synthetic parameter-recovery tests and negative controls.
- The label PK anchor and its residual.
- Sensitivity analyses over declared PD/toxicity assumptions.
- The equal-toxicity comparison, labelled model-conditional.
- The eradication benchmark's synthetic logic and tests.
- Software interfaces, provenance, and refusal behavior.

## 8. What requires a partner

- Measured concentrations and dose histories.
- Measured PD potency/target engagement.
- Serial toxicity labs and CTCAE grading.
- Tumour drug concentrations and perfusion/transport data.
- Combination interaction data.
- External validation cohorts.
- Any clinical utility or outcome claim.

## 9. Immediate next actions

1. Create the parameter registry and schema validator (Phase 0).
2. Add synthetic recovery tests for the popPK and myelosuppression components.
3. Write the data request for P1/P3/P7; do not start with outcome data.
4. Keep the current PK/PD result labelled `DECLARED`, not validated.
5. Do not use the equal-toxicity ranking to recommend a schedule.

## 10. Non-claims

- The label anchor is not a population PK model.
- The PD parameters are not measured potency.
- The ANC screen is not clinical safety.
- Equal modeled cumulative damage is not equal clinical toxicity.
- A synthetic schedule ranking is not a treatment recommendation.
- No component here establishes clinical benefit.
