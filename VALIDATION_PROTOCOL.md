# Validation protocol

The purpose is to discover whether the model predicts unseen tumour evolution, not to
demonstrate that it does. Failure is a result; abstention is a success.

## 0. Non-negotiable rules

1. **No self-marking.** Ground truth is generated and retained separately from the data
   the estimator sees (`danon/observations.py` returns `draws` and `ground_truth_vaf` as
   different keys; the forecaster's signature accepts past draws only).
2. **No retraining on test answers.** Scores are computed after the prediction is locked;
   the lock is a serialised prediction whose bytes are fixed before reveal.
3. **Patient-level separation.** One record per simulated patient; splits never divide a
   patient's timepoints across folds.
4. **Pre-declared thresholds.** Promotion gates live in `danon/validation_harness.py`
   (`DEFAULT_GATES`) and are not edited after seeing a result.
5. **Synthetic ≠ clinical.** Every artifact carries `evidence_kind: "synthetic"` and
   `clinical_benefit: "UNKNOWN"`. No summary merges the two evidence categories.

## 1. Levels implemented

### Level 1 — mathematical correctness

Six checks against closed-form or monotone expectations, all in
`level1_mathematical_checks()`:

| Check | Expectation | Result (seed 0) |
| --- | --- | --- |
| `pure_birth_matches_exponential` | Pure birth follows `N0·exp(bt)` | pass |
| `logistic_equilibrium` | Equilibrium at `K(1−d/b)` | pass |
| `higher_kill_lowers_sensitive_burden` | Kill acts monotonically on S | pass |
| `competitive_release_present` | Total burden is **not** monotone in kill | pass (release observed) |
| `replicator_matches_logistic_closed_form` | Euler twin matches the analytic logistic | pass |
| `propensities_non_negative` | Rates finite and non-negative over 200 random states | pass |

The fourth check exists because an earlier version scored "more kill lowers total
burden" as a correctness requirement. It failed — not because the arithmetic was wrong,
but because killing S releases R. That is the mechanism under study, so it is now
reported as a finding rather than graded as a bug.

### Level 2 — synthetic recovery with hidden truth

Six scenarios, 1,000 sub-clones, Dirichlet(0.4) weights, depth 800, no shedding noise,
no dropout. Proportions are estimated from noisy observations only, renormalised to
remove purity attenuation, and scored against weights the estimator never sees.

| Metric | Result |
| --- | --- |
| Mean absolute clone-proportion error (median) | 0.00116 |
| Jensen–Shannon divergence (median) | **0.417 bits** |
| Interval coverage, binomial 95% | 0.958 |

The MAE looks small only because most of 1,000 Dirichlet(0.4) proportions are tiny; JS
at 0.417 bits shows the composition estimate is substantially distorted. Both numbers
are reported for that reason.

### Level 3 — blind forecasting

Protocol: fit on draws up to day 90 (4 draws), lock the prediction, reveal days 120 and
150, score. Forecasts are scoped to clones the assay **detected**; scoring all 1,000
would measure binomial dropout rather than forecasting.

The forecast target is **total tumour-derived VAF aggregated over sub-clones**, because
that is the quantity the assay resolves: a single sub-clone of a 1,000-way Dirichlet
split contributes less than one expected alternate read per draw.

| Metric | Result (pooled) |
| --- | --- |
| Patients scored / forecasts | 9 / 18 |
| MAE (all horizons) | 0.0534 |
| RMSE | 0.0558 |
| Interval coverage | 1.00 |
| Mean interval width | 0.278 |
| Coverage at 120 d | 1.00 |
| Coverage at 150 d | 1.00 |
| Per-clone forecasts | **abstained** (not identifiable) |

Two caveats are part of the result. Coverage of 1.00 on 18 forecasts from 9 patients is
not strong evidence, and the mean interval width (0.278) is roughly twice the aggregate
VAF being predicted (~0.13), so the intervals are conservative. They are, however,
constructed correctly: a quasi-binomial GLM on counts with Pearson dispersion and a
Student-t multiplier, replacing a z-interval on clipped logit ratios. The old transform
mapped 0/800 reads to −13.8 logit units and produced half-widths of 8.3 logit units;
its 0.672/0.586 coverage figures are withdrawn as artefacts.

### Pooling across patients — tested and rejected

A hierarchical variant shrinks each patient's slope toward a cohort prior estimated on a
disjoint training half (patient-level split, 24 patients). It narrowed intervals by
98.7% (width 0.0041 vs 0.327) but coverage collapsed to **0.042** against 0.958,
because the prior mean is biased: aggregate VAF is curved on the logit scale, and a
slope fitted over days 0–90 does not extrapolate to day 150. The slight MAE improvement
(0.0385 vs 0.0605) is variance reduction around a biased centre.

Decision: pooling is **rejected** under the rule declared before the run (accept only if
coverage is within 0.05 of the unpooled model *and* width is lower). The unpooled
conservative forecaster remains the validated model. This is the intended behaviour of
the harness: a narrower interval is not an improvement if it stops containing the truth.

### Mechanistic extrapolation — tested and not adopted

The pooling failure was traced to curvature: a linear trend in logit space cannot
represent saturating growth, so a prior fitted over days 0–90 is biased at day 150. The
proposed fix was to forecast logistic growth, `y(t) = 1/(b0 + b1·exp(−r·t))`, with `r`
chosen by weighted least squares and optionally pooled across patients.

| Arm | MAE | Coverage | Width |
| --- | --- | --- | --- |
| linear logit (incumbent) | **0.0605** | **0.958** | 0.327 |
| logistic | 0.1015 | 0.750 | 0.426 |
| logistic, pooled growth rate | 0.1117 | 0.750 | 0.416 |

Decision: **ADOPT_LINEAR_LOGIT**. The logistic arm is worse on every metric.

The reason is a property of this generator, not of tumours: burden in the simulator is a
linear ramp (`0.2 + 0.6·t/180`), so imposing a saturating curve is a misspecification and
extrapolates badly. The test therefore rejects the *model class for this generator*, not
mechanistic forecasting in general. On a generator (or dataset) with genuinely saturating
growth the ranking could reverse, and that has not been tested.

### Biology stress — the operating envelope

The forecaster was validated on one burden shape. It was then scored on five growth laws
it was never fitted to, at two depths (12 patients each, 120 scored trajectories). The
threshold — coverage ≥ 0.70 in **every** scenario — was fixed before the run.

| Scenario | Depth 800 | Depth 2,000 |
| --- | --- | --- |
| linear ramp | 1.000 | 0.958 |
| exponential | 1.000 | 1.000 |
| logistic | 0.792 | **0.667** |
| saturating | 1.000 | 1.000 |
| slow linear | 1.000 | 1.000 |

Result: **FAIL** at logistic growth, depth 2,000. This is the most informative failure in
the programme so far. Coverage is *worse* with more data: intervals narrow with depth
while the model's bias under saturation does not shrink, so a better assay makes an
over-confident, wrong forecast more likely to exclude the truth. The pass on the
saturating scenario is bought with mean widths of 0.59–0.69, not with accuracy.

The failure is an incorrect-assumption failure, not a data-insufficiency failure: at
depth 800 the same bias is hidden by wide intervals. Reporting "coverage 1.00" from the
single linear cohort would have concealed it.

### Envelope-aware abstention — tested and not usable

If the forecaster fails on saturating growth, it should refuse those inputs rather than
extrapolate. The candidate check fits the linear-logit model to the past draws, holds out
each interior draw in turn, and abstains when a standardised residual exceeds a threshold.
Thresholds and the in/out scenario lists were declared before scoring; the development
seed (0) and a confirmation seed (100) were kept separate.

| Sampling | Threshold | Appropriate abstention | False abstention |
| --- | --- | --- | --- |
| 30 d (4 draws) | 2.0 | 0.58 | 0.39 |
| 30 d | 2.5 | 0.40 | 0.25 |
| 15 d | 2.0 | 0.92 | 0.94 |
| 15 d | 2.5 | 0.73 | 0.86 |
| 10 d | 2.0 | 1.00 | 1.00 |

No configuration met the gate (appropriate ≥ 0.75, false ≤ 0.10) on either seed, so the
check is **not adopted**.

The failure is diagnostic, not incidental. A standardised-residual test asks whether the
model *fits the draws it has seen*, not whether it will *extrapolate* correctly. At
monthly sampling it lacks power to separate curvature from binomial noise; as sampling
tightens, it becomes powerful enough to detect the mild misspecification present even in
accepted trajectories and abstains on almost everything. "The model is detectably
imperfect" and "the forecast is unsafe" are different questions, and this check conflates
them.

### Growth-model averaging — tested and rejected

The proposed replacement for hard abstention was a mixture: fit logit-linear, logistic and
linear-VAF growth to the same past draws, weight them by AIC, and add the between-model
spread to the predictive variance. The adoption rule was fixed before the run: coverage
≥ 0.70 in every scenario and width no more than 1.5× the single-model width.

| Scenario | Depth | Single coverage | Mixture coverage | Width ratio |
| --- | --- | --- | --- | --- |
| linear | 2,000 | 0.958 | **0.667** | 0.83 |
| exponential | 800 | 1.000 | 0.750 | 1.51 |
| exponential | 2,000 | 1.000 | 0.875 | 2.38 |
| logistic | 2,000 | 0.667 | 0.667 | 0.85 |
| slow linear | 2,000 | 1.000 | 0.833 | 1.69 |

Decision: **MODEL_AVERAGE_REJECTED** — five of ten rows fail.

Two failure modes are worth separating. On linear data the mixture *loses* coverage
(0.958 → 0.667) because AIC weights from four noisy draws favour the logistic and
linear-VAF components, so the mean is biased and the variance does not compensate. On
exponential data the interval widens to 2.38× without improving coverage. At this sample
size the model weights are not identifiable, and averaging inherits the bias of the
wrongly favoured model.

### Sampling density — no information threshold

Holding the observation window at days 0–90 and varying only the number of draws isolates
information density from follow-up length. Success was declared as every scenario reaching
0.70 coverage at some density.

| Draws (interval) | linear | exponential | logistic | saturating | slow linear |
| --- | --- | --- | --- | --- | --- |
| 4 (30 d) | 0.875 | 0.917 | 0.542 | 1.000 | 1.000 |
| 6 (18 d) | 0.650 | 0.750 | 0.025 | 0.375 | 0.850 |
| 8 (12.9 d) | 0.375 | 0.661 | 0.018 | 0.143 | 0.857 |
| 10 (10 d) | 0.278 | 0.542 | 0.000 | 0.056 | 0.833 |
| 12 (8.2 d) | 0.193 | 0.375 | 0.000 | 0.011 | 0.841 |

Depth 2,000, 8 patients per cell. No density passes: `NO_DENSITY_UP_TO_MAX`.

Coverage *falls* as sampling tightens. This is the depth effect generalised: intervals
narrow with information while the bias from the logit-linear misspecification does not, so
a richer assay makes the model more confidently wrong. The incumbent's coverage of 1.00 on
the original cohort is therefore a low-information artefact, not evidence that the model
tracks the trajectory. No sampling schedule repairs a misspecified observation model; the
next fix must be to that model, not to the data collection rate.

### Rolling-origin benchmark — no model passes all horizons

Three model classes were scored at origins of 60, 90 and 120 days and horizons of 30 and
60 days, on all five growth laws. Each target is a later draw the model never saw; a model
passes only if coverage holds at every origin, horizon and scenario.

| Model | Min coverage | Mean MAE | Mean width | Verdict |
| --- | --- | --- | --- | --- |
| logit-linear (incumbent) | 0.000 | 0.0936 | 0.379 | fail |
| linear VAF | 0.000 | 0.0777 | 0.199 | fail |
| logistic | 0.500 | 0.0557 | 0.320 | fail |

Incumbent coverage by origin and horizon (range across scenarios):

| Origin | 30-day horizon | 60-day horizon |
| --- | --- | --- |
| 60 d | 1.000 | 1.000 |
| 90 d | 0.667–1.000 | 0.333–1.000 |
| 120 d | 0.667–1.000 | 0.000–1.000 |

Decision: `NO_MODEL_PASSES_ALL_HORIZONS`. The model is calibrated at the earliest origin
and degrades as the origin advances and the horizon lengthens. The logistic model has the
best mean MAE (0.0557) and still fails coverage; the linear-VAF model has the narrowest
intervals with zero minimum coverage. Point accuracy and calibration continue to diverge.
No single link function repairs this benchmark, so the fix is not merely replacing logit
with identity.

### Causal treatment-effect benchmark — a real effect can be recovered, confounding cannot be fixed

The estimator benchmark asks a question the forecast cannot: given randomised or
confounded treatment assignment, can an analysis recover a known average treatment
effect? Both potential outcomes are generated and retained; the estimator sees only the
factual one, the observed covariates and the treatment.

| Scenario | Estimator | Bias | Coverage (95%) | Verdict |
| --- | --- | --- | --- | --- |
| randomised | naive | +0.001 | 0.94 | recovers |
| confounded, linear | naive | +0.560 | 0.00 | biased |
| confounded, linear | regression | −0.013 | 0.95 | recovers |
| confounded, linear | AIPW | −0.003 | 0.95 | recovers |
| confounded, nonlinear | regression | −0.036 | 0.94 | biased |
| confounded, nonlinear | AIPW | +0.013 | 0.93 | recovers |
| near positivity | IPW | +0.205 | 0.66 | biased |
| unmeasured confounding | AIPW | +0.469 | 0.00 | biased |

Decision: `AIPW_RECOVERS_ATE_UNDER_ASSUMPTIONS`, from 200 replicates of 400 patients
per scenario, true ATE −0.15, bias tolerance 0.02 and coverage floor 0.90.

Two negative results carry as much weight as the pass. The unmeasured-confounder arm
biases every estimator by at least 0.45, so recovering the effect there would mean the
benchmark, not the method, is broken; the negative control passed. The near-positivity
arm drives IPW bias to 0.205 with 0.66 coverage, so weighting is not a substitute for
overlap. Linear adjustment fails the nonlinear outcome (−0.036) while AIPW survives on
the correct propensity: double robustness is measured, not asserted.

This is evidence about the estimator, not about the cancer model. It is graded as
`causal_estimator_validity` and cannot promote the forecaster or justify a treatment
recommendation.

### PK/PD, equal toxicity and eradication — declared capabilities, not promotion evidence

The PK layer is anchored to the temozolomide label: predicted oral Cmax 7.636 mg/L
against 7.5 (+1.82%), and the dose/clearance AUC identity within 0.03%. The in-vivo PD layer
(effect compartment, saturating effect, bounded cumulative damage with repair) is
**assumed**; ChEMBL cell-line potency exists but is not in-vivo PD. The
equal-toxicity target 0.024639 is a relative modeling target,
not a clinical threshold. Four schedules can be matched to it (54.8, 37.4, 97.6 and
16.4 mg/m2/day); all are acutely feasible under the label-anchored screen. The matched
doses move by up to 83% across the declared PD sensitivity variants, so the comparison
is conditional on those assumptions. At equal modeled damage, the paired engine
comparison separates the standard 5/28 arm from the other three on burden, PFS and
dominance; that is a simulation result, not evidence of clinical benefit.

The eradication benchmark asks a different question: does a strategy eliminate the
resistant population or only drive total burden below an engine detection floor? It is
implemented with 18 tests, paired seeds, a no-resistance negative control, and explicit
transient-regression, subdetectable-residual and recurrence labels. Its production
artifact exists and reports `ERADICATION_ONLY_IN_THE_NO_RESISTANCE_CONTROL`: no
seeded-resistance scenario eliminated resistant cells. Full-dose MTD's total
remission occurs only in the no-resistance control and is toxic (ANC nadir 0.00 for
340 days), so it is not a candidate. It is **not** a ctDNA assay, a patient prediction
or a cure claim.

None of these is a promotion gate. The forecaster remains **DO NOT PROMOTE** with the
three failed gates unchanged. The clinical-readiness layer (`INDICATION_SELECTION.md`,
`CLINICAL_DATA_PROTOCOL.md`, `danon/clinical_data_readiness.py`) blocks any
treatment-effect analysis until a governed cohort and a named partner exist.

### Adversarial stress and abstention

Six assay conditions, four deliberately outside the operating range. Abstention
behaviour is scored against whether the input was valid:

| Metric | Result |
| --- | --- |
| Appropriate abstention (invalid inputs) | 1.00 |
| False abstention (valid inputs) | 0.00 |

An earlier gate used overall abstention rate and therefore *punished correct refusal*.
It was replaced: only refusing a valid input counts against the model.

## 2. Promotion gates (pre-declared)

| Gate | Threshold | Basis |
| --- | --- | --- |
| Level-1 mathematics | all pass | correctness is not negotiable |
| Clone MAE | ≤ 0.02 | composition recovery |
| Interval coverage | ≥ 0.75 | nominal 95% must not collapse |
| Forecast MAE | ≤ 0.10 | one-year VAF error |
| Forecast coverage | ≥ 0.70 | interval honesty |
| False abstention | ≤ 0.10 | refusal must be earned |
| Appropriate abstention | ≥ 0.75 | out-of-range inputs must be refused |
| Forecast sample size | ≥ 10 forecasts | a gate graded on a handful of numbers is not a gate |
| Biology stress coverage | ≥ 0.70 in every scenario | the model must not only work on the shape it was fitted to |
| Envelope abstention | appropriate ≥ 0.75, false ≤ 0.10 | refusal must be earned, not universal |
| Model-average stress | coverage ≥ 0.70 every scenario, width ≤ 1.5× single | uncertainty inflation must not be bought with width |

Current verdict: **DO NOT PROMOTE**. Three gates fail: biology-stress coverage (logistic
growth, depth 2,000, 0.667), envelope abstention (no configuration met its pre-declared
thresholds), and model-average stress (five of ten rows). The sampling-density sweep adds
decisive supporting evidence: coverage falls from 0.542 to 0.000 as draws increase, so the
1.00 figure on the original cohort was bought by low information. The rolling-origin
benchmark extends the failure to every candidate model class: logit and linear-VAF reach
minimum coverage 0.000 while logistic reaches 0.500, and none passes all horizons. The
incumbent remains the
validated baseline only inside its tested envelope; it is withheld as a general
forecaster and has no validated mechanism for refusing out-of-envelope inputs. This is a
pass against synthetic ground truth inside one simulator for near-linear and exponential
growth, and it is not clinical validity.

## 3. Levels not implemented

| Level | Why it cannot be built here |
| --- | --- |
| 4. Independent hospital validation | Requires governed multi-site cohorts; none reachable |
| 5. Historical treatment comparison | Requires real treatment/outcome records; the linkage audit found none linking all five components |
| 6. Prospective silent testing | Requires consecutive patients, ethics approval, clinical sponsor |
| 7. Controlled clinical evaluation | Requires a prospective comparative trial and regulatory oversight |

These are declared in `levels_not_implemented()` and appear in every validation report,
so no reader has to infer their absence.

## 4. Reproducing

```bash
python -m pytest tests/test_observations.py tests/test_validation_harness.py \
    tests/test_validation.py -q
python -m danon.validation_harness        # writes outputs_real/evocast_validation.json
python -m pytest tests/test_evocast_sim.py -q
python -m danon.evocast_sim               # trial + calibration + experiment log
```

Seeds are fixed (trial 0, held-out selection 1000, validation 0). The full repository
test suite was not run: it spans unrelated domains and takes far longer than the
simulation itself. That is a stated limitation, not a claim of full coverage.

## 5. What would move a milestone

- Milestone 1 (evolution prediction) needs forecast coverage ≥ 0.70 across horizons and a
  held-out cohort, not a single trajectory.
- Milestone 2 needs a calibrated resistance-emergence model scored with Brier/AUC on
  patients the model never saw.
- Milestone 3 needs a controller that beats the best fixed schedule on the stochastic
  engine under equal exposure — currently the fixed alternating schedule wins.
- Milestone 4 requires all of the above plus prospective clinical evaluation. No amount
  of simulation substitutes for it.
