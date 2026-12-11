# Known limitations

Ordered by how much they matter. Each item states the evidence.

## Measured failures

1. **The adaptive controller loses to continuous dosing on the stochastic engine.**
   Median TTP 60 d vs 180 d; win rate 0.18; dose 2.94 vs 18.0 epochs. The DP is optimal
   for its mean-field model, which says four well-timed doses hold the tumour; the SSA
   disagrees because progression is a threshold crossing sensitive to early control.

2. **A hand-written schedule beats the learned one.** Alternating 10-day dosing reaches
   median TTP 180 d at 50% of MTD exposure, on the same engine and seeds. Pulse 1-in-3
   also reaches 180 d at 33% exposure. Any claim that the controller is useful must
   first beat these.

3. **The 90% velocity-reduction target is unreachable by any schedule in this model.**
   Measured ratio 0.765 (23.5% reduction). The drug kills S only, so resistant burden
   grows at R's own net rate (~0.04/day) independent of dose: over 180 days resistant
   burden goes 4.3 → 237.6 under continuous dosing versus 4.3 → 55.8 untreated. A 90%
   reduction requires not treating, which forfeits all TTP. The target and TTP
   maximisation are in direct conflict here; that conflict is a finding, not a bug.

4. **Aggregate forecast intervals are conservative, and per-clone forecasting is not
   identifiable.** The aggregate (total tumour-derived VAF) reaches coverage 1.00 over
   18 forecasts from 9 patients, but the mean interval width (0.278) is about twice the
   signal (~0.13), so the pass is partly bought with width. Per-clone forecasts abstain
   entirely: a 1,000-way Dirichlet split gives each sub-clone less than one expected
   alternate read per draw. The earlier 0.672/0.586 coverage figures were an artefact of
   a z-interval on clipped logit ratios and have been withdrawn.

5. **Composition recovery is weak in relative terms.** Clone MAE 0.00116 looks small
   only because most of 1,000 proportions are tiny; Jensen–Shannon divergence is
   0.417 bits, i.e. the estimated composition is substantially distorted.

6. **More kill does not lower total burden.** Level-1 checking exposed competitive
   release: total burden at day 180 is not monotone in kill rate. This is biologically
   meaningful and mathematically correct, but it invalidates any intuition that
   "more drug = smaller tumour" in this model.

## No model class passes the rolling-origin benchmark

At origins 60/90/120 days and horizons 30/60 days across five growth laws, no model passed:
logit-linear minimum coverage 0.000 (mean MAE 0.0936), linear-VAF 0.000 (0.0777), logistic
0.500 (0.0557). The incumbent is calibrated only at the earliest origin (coverage 1.00) and
degrades to 0.000 in some scenarios at day 150 from a day-120 origin. The best-MAE model
fails coverage, and the narrowest model has zero minimum coverage, so point accuracy is not
a proxy for calibration. Replacing the link alone does not fix this.

## A causal effect cannot be recovered under unmeasured confounding

The causal benchmark's negative control biases every estimator: naive +0.902,
regression +0.451, IPW +0.477, AIPW +0.469 on a true effect of −0.15, with 95% interval
coverage 0.00–0.06. No estimator available here repairs that, and the benchmark cannot
detect the hidden variable in real data — it fails only because the generator kept it.
Near positivity also breaks IPW (+0.205 bias, 0.66 coverage) while the same estimator is
adequate under overlap, so weighting is not a substitute for overlap either.

## No sampling density rescues the forecaster

With the observation window fixed at days 0–90, coverage falls as draws increase: logistic
growth goes from 0.542 at four draws to 0.000 at ten, linear from 0.875 to 0.193, and no
density up to twelve reaches 0.70 in every scenario. Intervals narrow with information
while the misspecification does not, so richer sampling makes the model more confidently
wrong. The original coverage of 1.00 was a low-information artefact. The verified mismatch
is the logit link itself: the aggregate trajectory is linear in time on the observed VAF
scale, so logit(VAF) is curved. Fixing this needs a model on the observation scale, with
purity handled explicitly — not more data.

## Growth-model averaging (rejected)

Weighting three growth laws by AIC on four draws and adding the between-model spread was
tested as a replacement for abstention. It failed the pre-declared rule in five of ten
scenario/depth rows: coverage fell from 0.958 to 0.667 on linear data at depth 2,000, and
width rose to 2.38× on exponential data without a coverage gain. With four draws the
weights are not identifiable, so averaging inherits the bias of the wrongly favoured
model. Neither hard abstention nor model averaging currently provides a validated refusal
rule.

## Envelope-aware abstention (not usable)

A leave-one-out residual check was tested as a gate: abstain when past draws are
inconsistent with the fitted growth model. Across sampling every 30, 15 and 10 days and
thresholds 2.0–3.0, it never met the pre-declared criteria (appropriate ≥ 0.75, false
≤ 0.10). At monthly sampling it has too little power (appropriate 0.40–0.58, false
0.15–0.39); at 10-day sampling it flags nearly everything (false 0.97–1.00). The check
measures goodness of fit, not extrapolation risk, so it cannot decide when to refuse. The
model therefore has no validated mechanism for declining out-of-envelope inputs.

## Operating envelope of the forecaster (stress failure)

Across five growth laws at two depths, the aggregate forecaster passes every scenario
except logistic growth at depth 2,000 (coverage 0.667 against a 0.70 gate). Coverage
falls as depth rises because intervals narrow while the linear-logit bias under
saturation does not, so a better assay makes the over-confidence worse. Its intervals are
therefore valid only near the growth shapes tested (linear, exponential, slow linear),
not as a general claim; the saturating scenario passes coverage only with mean widths of
0.59–0.69.

## Pooling experiment (rejected)

Cross-patient partial pooling was implemented and failed: width fell 98.7% while
coverage fell from 0.958 to 0.042, because the prior slope estimated on training
patients does not extrapolate to later horizons (the logit-scale aggregate trajectory is
curved). MAE improved slightly (0.0385 vs 0.0605), which is exactly the trap of judging
a probabilistic model by a point metric: variance was reduced around a biased centre.
The pooled model is not adopted; the unpooled conservative forecaster remains.

## Mechanistic forecast (rejected for this generator)

Logistic growth extrapolation was tested blind against the linear-logit model on the same
patient split: MAE 0.1015 vs 0.0605, coverage 0.750 vs 0.958, width 0.426 vs 0.327. It
was not adopted. The simulator's burden trajectory is a linear ramp, so a saturating
curve is misspecified here; the result says nothing about which model class is right for
real tumours. Any future claim that mechanistic extrapolation helps needs a generator or
dataset whose growth is actually saturating.

## Structural limitations

7. **1,000 sub-clones are an expansion, not a simulation.** Three populations carry the
   dynamics; the sub-clone matrix is Dirichlet weights inheriting one trajectory.
   `n_subclones_reported: 1000` must never be read as 1,000 independently simulated clones.

8. **No spatial structure, migration or microenvironment.** Region-specific dynamics are
   absent, which is exactly where clinical resistance often appears.

9. **PK is label-anchored; in-vivo PD and cumulative toxicity are declared, not measured.**
   The one-compartment PK layer reproduces the label Cmax within 1.82% and the
   dose/clearance AUC identity within 0.03%, but no patient concentration is used.
   The effect-compartment and cumulative-damage parameters are assumed. Cell-line
   ChEMBL potency exists in `danon/pharmacology.py`, but it is heterogeneous assay
   data, not an in-vivo PD estimate. Its exact-only median (134.97 µM) is ~26×
   the assumed PD EC50 (5.15 µM), while the most potent line (6.43 µM) is close;
   the assumption is not calibrated to the measured distribution. The
   equal-toxicity target (0.024639) is a relative modeling target, not a clinical
   threshold; the matched doses move by up to 83% across the declared PD sensitivity
   variants. The acute ANC screen remains a label-anchored screen, not clinical safety.

10. **Resistance has no fitness cost.** Adaptive dosing is denied the mechanism most
    often proposed for its benefit (withdrawal restoring sensitivity).

11. **No probabilistic phylogeny.** `infer_tree` is a nesting heuristic that cannot
    detect a disappeared parent and does not use mutation identity. It is labelled
    inferred and must not be read as a reconstructed ancestry.

12. **Progression is a burden threshold, not RECIST.** `0.6 × K` is a modelling device;
    real progression is imaging- and symptom-based.

13. **No external validation and no linked treatment-effect cohort.** The five-point
    audit found 551 cohorts, 0 linking all five, and a patient upper bound of 0; the
    binding gap is treatment + timing (2/551). 44 cohorts have a collection anchor and
    serial sampling, but 0 of those also have a treatment start; serial sampling was
    never measured in 493. `data_linkage_verified` is `false` everywhere, and levels
    4–7 of the validation protocol remain unimplemented.

## Process limitations

14. **The calibration split standardises features outside the fold.** Scaling statistics
    cross folds. This cannot leak outcomes (X contains no y information), but it is not
    strictly fold-local preprocessing and is recorded rather than hidden.

15. **The full suite is now five named CI stages; the historical local pass was
    partitioned.** The stage membership is explicit in `scripts/ci_stages.py` (91 test
    files) and `python scripts/run_ci_stage.py --check` enforces total, disjoint
    assignment. The recorded 2,262-passed figure is the historical local five-partition
    run (538 + 572 + 504 + 524 + 124), not a per-stage count; the two are not
    interchangeable. CI runs the stages, and it has not been executed on GitHub Actions
    from this local environment. Locally, `tier1-math-invariants` passed
    (**365 passed in 197.91 s**), the claims gate passed
    (`CLAIMS_INTEGRITY_OK claims=74 failed=0`), the claims pytest passed
    (**124 passed in 487.46 s**), and the no-actuator boundary and
    five-stage inventory passed; `tier2`–`tier4` remain unexecuted here.

16. **This cycle overwrote an uncommitted working-tree edit to `danon/validation.py`.**
    The file was restored from HEAD, whose stale `danon.cure` import was repaired first
    to `danon.cardio.cure` and now to `danon.provenance` after the cardiac package was
    quarantined; `import danon` works and `tests/test_validation.py` passes 28. The
    original uncommitted change was not recovered, so content beyond the import repair
    is lost and must be re-done. The same accident hit `tests/test_validation.py`; its
    stale import is repaired and its 28 tests pass again.

## Additional structural limitation

17. **The eradication benchmark is synthetic ground truth, not biological or clinical
    evidence.** It uses one phantom geometry, an initial resistant fraction that is
    unmeasured in this repository and therefore swept, and a detection floor that is an
    engine burden threshold, not a ctDNA assay. Its 18 tests pass and the production
    artifact exists. The corrected decision is
    `ERADICATION_ONLY_IN_THE_NO_RESISTANCE_CONTROL`: no seeded-resistance scenario
    eliminated resistant cells. Full-dose MTD's total eradication occurs only where no
    resistant cells exist, with ANC nadir 0.00 for 340 days; it is a toxic control, not
    a candidate. The benchmark can distinguish eradication from subdetectable residual
    disease inside the simulator; it cannot identify a patient's residual disease or
    establish a cure.

## Calibration-specific caveat

The response model is over-confident across the whole probability range, not just at
the top. ECE is 0.1011 over ten equal-width bins and the calibration slope is 0.777
(below 1 means predictions are too extreme); the intercept is −0.291. The Brier score
still beats the base rate (0.1382 vs 0.1539, bootstrap interval 0.0967–0.1855), but the
optimisation rule watches only top-bin drift (0.0188), so it did **not** fire and the
l2 penalty stayed at 1.0. A global over-confidence of this size is invisible to a
single-bin drift trigger. Any calibration claim here should therefore be read as
"beats the base rate", not "is calibrated".

## What must not be claimed

- No guarantee of remission, response or survival benefit.
- No per-patient prediction, dose recommendation or treatment plan.
- No clinical evidence. Every metric here is a synthetic benchmark.
- No equivalence between a simulated optimum and a clinical one.
