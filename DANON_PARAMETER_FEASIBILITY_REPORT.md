# DANON parameter feasibility report (Piece 38)

**Status: DO NOT PROMOTE.** This is an in-silico feasibility and value-of-information analysis. It is not a cure, not clinical efficacy, and not clinical decision support. Clinical benefit is unknown.

**Verdict: NO_SUPPORTED_ERADICATION_STRATEGY.** No biologically supported parameter region permits simulated eradication.

## Headline numbers

- Piece 37 nominal baseline (reused read-only): **0/792** true extinctions (0.0%), 124/792 recurrences.
- Global plausible-range uncertainty (all 22 strategies, new paired runs, 32 Latin-hypercube samples x 3 virtual tumours per design): independent design **1/2112** true extinctions; correlated design **19/2112**. All isolated sampled extinctions are labelled **HYPOTHETICAL_UNSUPPORTED** (independent 1 and correlated 19 also within preset toxicity limits; no measurement support). Invalid simulation attempts: 166/4224 (recorded and counted separately, never called outcomes).
- Experimentally anchored probe (only measured FDA-label plasma PK and the literature reference radiation schedule varied; all assumption/hypothetical parameters at nominal): **0/132** true extinctions. No biologically supported parameter region permits simulated eradication. No run using only measured or literature-derived parameter ranges, with all assumption and hypothetical parameters at nominal, reached TRUE_EXTINCTION.
- Hypothetical favourable bracket (reused Piece 37 bracket, all 22 strategies, new runs): **12/66** simulated extinctions; 12 of those 12 extinction runs also stayed within preset toxicity limits. Every such combination is labelled **HYPOTHETICAL_UNSUPPORTED**.
- Hypothetical unfavourable bracket: **0/66** simulated extinctions.
- Top measurement by combined VOI: **normal_brain_toxicity** (9.99% combined variance explained; final burden 3.64%, toxicity 16.34%).

## Phase 1: freeze and new-run declaration

Frozen Piece 37 commit: `0f4767592f68657697faa347a267ef365e0987ba`. Model version: grid 9x9x9, cycle 28 days, follow-up 92 cycles, detection threshold 20 virtual cells, 22 strategies, 792 nominal runs, 12 nominal virtual patients across 3 architectures.

Seeds: {"global_correlated_lhs_seed": 3802, "global_independent_lhs_seed": 3801, "new_run_simulation_seed": 101, "nominal_simulation_seeds": [101, 202, 303], "patient_cohort_seed": 3700, "piece37_stress_seeds": [101, 202], "sobol_seed": 3803}.

All 29 protected files matched their recorded SHA-256 hashes (Piece 37 code, results JSON and reports; Piece 36 files; frozen benchmark files, Table S4; Piece 33/34/35 locks). Piece 37 SHA-256 hashes:

```
danon/gbm/virtual_tumour.py  81f90804f692957ed812b32c7169e93af86bd180528a8b3becd7ebd6b48b662d
danon/gbm/eradication_engine.py  8212c8c5f5f65917008a70652d0e55917956b143e164b006fdb720dda3ea90b4
danon/gbm/therapy_mechanisms.py  4f3a09077b4d5b09f9ac9b4a569967e2e7367fece973615d98d11c1f5bda0501
danon/gbm/brain_pharmacology.py  74888aba60346f26f42441284609a741ae142de40e6999a845915414dc7025c7
danon/gbm/eradication_optimizer.py  9a4fe56048481475df27c1bb0b85c5fe1c2b282055572c16aa53e0b1a07f6055
tests/test_gbm_virtual_eradication.py  8d3946837c9d063f4f273b3b01851ae03b6770ba71676f03bcab09d12e2c4d3b
outputs_real/gbm_virtual_eradication_results.json  63164e83b5ae66ac86061894d4b8798fe291a2e1937e5464afe1b5cde3c01618
GBM_VIRTUAL_ERADICATION_REPORT.md  98792fdfd57ae28d9be4f8edeb7cf93d7fefae0bc59794ca3e7ba44dfca8bad4
GBM_TREATMENT_FAILURE_ANALYSIS.md  159f1bfb251ec5133fa02af8faf6b51c059203abed6e12cbcd5d24c0a333caf1
GBM_PARAMETER_UNCERTAINTY.md  0874841d07017f5d8decb54df9f61fdf2a7f322a66b81fefe02b7a4c5bd1b072
GBM_MODEL_LIMITATIONS.md  149de33561d92ed62e34cdcf4faabeccb8df02c9c13a5e298307eaad9ec266aa
```

New runs were needed and are declared: Piece 37 evaluated nominal runs for all 22 strategies and two uncertainty brackets for 5 selected strategies only. Piece 38 needs parameter uncertainty across all 22 strategies in 7 domains, global sensitivity with interactions, correlation-assumption testing and within-range feasibility probes. These new runs use the same frozen simulator, strategy set, virtual patients, cycle/schedule definitions and simulation seed 101; they are new runs, not re-analyses of nominal outcomes. Selected paired virtual tumours: 3 (one per architecture, frozen cohort seed 3700, simulation seed 101). New-run counts: global independent LHS 2112 attempts, correlated LHS 2112 attempts, Sobol 640 parameter sets, feasibility probes 726 runs planned. The 792 Piece 37 nominal outcomes were reused read-only as the baseline. No piece 37 biological parameter was changed to force a success.

### Four evidence classes

Every one of the 221 Piece 37 registry entries is assigned one class. Sampled analysis uses the 96 non-design simulator dataclass parameters; 125 design/geometry/affinity/schedule entries stay fixed at frozen values.

| Class | All registry specs | Sampled in this analysis | Definition |
|---|---|---|---|
| measured | 4 | 4 | Transcribed FDA-label plasma pharmacokinetic constants in the Piece 37 registry; measured human plasma PK only, not tumour exposure. |
| literature_derived_estimate | 1 | 1 | Derived from a named public/literature schedule value; in this registry radiation_total_gy 60 Gy in 30 fractions is the reference schedule, and its range is a planning box, not a measured GBM kill parameter. |
| assumption | 203 | 78 | Model assumption or synthetic model design with a plausible range; not a measurement. |
| hypothetical | 13 | 13 | Abstract bacterial-derived hypothesis parameter (Ewingella americana or Bacillus atrophaeus); no GBM data, never assumed safe. |

## Phase 2: uncertainty map for all 22 strategies and 7 domains

Method: independent Latin-hypercube sample of 32 parameter sets strictly inside the registered Piece 37 ranges, crossed with all 22 pre-declared strategies on the same 3 paired virtual tumours (one per architecture). Design: 96 parameters; ranges and all sample rows are in the JSON artifact. A second 32-sample design declares positive within-block correlation (rho=0.6) to test the independence assumption. For each strategy and domain, samples are split at the domain hostility-index median into a favourable (low-hostility) half and an unfavourable (high-hostility) half.

Per-strategy overall uncertainty propagation:

| Strategy | Extinction indep (valid) | Extinction correlated (valid) | Recurrence indep | Toxicity-ok indep | Median final virtual cells indep | Invalid runs | Attempted runs |
|---|---|---|---|---|---|---|---|
| no_treatment | 0/96 | 0/96 | 0/96 | 96/96 | 895 | 0 | 96 |
| surgery_alone | 0/96 | 0/96 | 0/96 | 96/96 | 463 | 0 | 96 |
| tmz_mono | 0/82 | 0/75 | 0/82 | 49/82 | 2386 | 14 | 96 |
| rt_mono | 0/95 | 1/94 | 7/95 | 91/95 | 368 | 1 | 96 |
| targeted_mono | 0/95 | 0/92 | 0/95 | 81/95 | 1216 | 1 | 96 |
| radiosens_mono | 0/71 | 0/68 | 0/71 | 52/71 | 2833 | 25 | 96 |
| immune_mono | 0/90 | 0/90 | 0/90 | 76/90 | 1833 | 6 | 96 |
| bacteria_e_mono | 0/88 | 0/87 | 0/88 | 0/88 | 2427 | 8 | 96 |
| bacteria_b_mono | 0/77 | 0/76 | 0/77 | 0/77 | 2697 | 19 | 96 |
| standard_tmz_rt | 0/96 | 0/96 | 9/96 | 33/96 | 354 | 0 | 96 |
| standard_surgery_tmz_rt | 0/96 | 2/96 | 15/96 | 33/96 | 135 | 0 | 96 |
| standard_plus_targeted | 0/96 | 2/96 | 24/96 | 11/96 | 62 | 0 | 96 |
| standard_plus_radiosens | 1/96 | 4/96 | 15/96 | 4/96 | 47 | 0 | 96 |
| standard_plus_immune | 0/96 | 0/95 | 19/96 | 14/96 | 71 | 0 | 96 |
| standard_plus_targeted_immune | 0/96 | 3/96 | 33/96 | 3/96 | 35 | 0 | 96 |
| standard_plus_radiosens_immune | 0/96 | 3/96 | 29/96 | 1/96 | 30 | 0 | 96 |
| standard_plus_targeted_radiosens_immune | 0/96 | 4/96 | 48/96 | 0/96 | 24 | 0 | 96 |
| standard_plus_bacteria_e | 0/96 | 0/96 | 11/96 | 0/96 | 94 | 0 | 96 |
| standard_plus_bacteria_b | 0/96 | 0/96 | 13/96 | 0/96 | 132 | 0 | 96 |
| standard_all_plus_bacteria_e | 0/96 | 0/96 | 33/96 | 0/96 | 24 | 0 | 96 |
| standard_all_plus_bacteria_b | 0/96 | 0/95 | 41/96 | 0/96 | 23 | 0 | 96 |
| targeted_radiosens_immune_no_tmz | 0/96 | 0/96 | 2/96 | 11/96 | 322 | 0 | 96 |

Per-strategy uncertainty across the seven domains. Each cell shows `E low/high; T low/high`, where E is simulated true-extinction count and T is runs within preset toxicity limits, in the favourable (low-hostility) vs unfavourable (high-hostility) half of that domain's parameter uncertainty. Attempted runs per strategy are 96 in each design; valid counts (fewer when a within-range draw hits the recorded simulator numerical error) are in the table. The JSON holds full counts, recurrence and health metrics.

| Strategy | tumour_cell_killing | normal_neural_toxicity | brain_and_tumour_delivery | immune_mediated_tumour_response | resistant_population_survival | spatial_infiltration | phenotypic_adaptation |
|---|---|---|---|---|---|---|---|
| no_treatment | E 0/0; T 48/48 | E 0/0; T 48/48 | E 0/0; T 48/48 | E 0/0; T 48/48 | E 0/0; T 48/48 | E 0/0; T 48/48 | E 0/0; T 48/48 |
| surgery_alone | E 0/0; T 48/48 | E 0/0; T 48/48 | E 0/0; T 48/48 | E 0/0; T 48/48 | E 0/0; T 48/48 | E 0/0; T 48/48 | E 0/0; T 48/48 |
| tmz_mono | E 0/0; T 19/30 | E 0/0; T 26/23 | E 0/0; T 30/19 | E 0/0; T 25/24 | E 0/0; T 27/22 | E 0/0; T 27/22 | E 0/0; T 25/24 |
| rt_mono | E 0/0; T 46/45 | E 0/0; T 47/44 | E 0/0; T 47/44 | E 0/0; T 45/46 | E 0/0; T 46/45 | E 0/0; T 46/45 | E 0/0; T 45/46 |
| targeted_mono | E 0/0; T 41/40 | E 0/0; T 42/39 | E 0/0; T 41/40 | E 0/0; T 38/43 | E 0/0; T 43/38 | E 0/0; T 40/41 | E 0/0; T 39/42 |
| radiosens_mono | E 0/0; T 24/28 | E 0/0; T 21/31 | E 0/0; T 22/30 | E 0/0; T 16/36 | E 0/0; T 30/22 | E 0/0; T 24/28 | E 0/0; T 24/28 |
| immune_mono | E 0/0; T 34/42 | E 0/0; T 39/37 | E 0/0; T 36/40 | E 0/0; T 38/38 | E 0/0; T 39/37 | E 0/0; T 38/38 | E 0/0; T 39/37 |
| bacteria_e_mono | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 |
| bacteria_b_mono | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 |
| standard_tmz_rt | E 0/0; T 14/19 | E 0/0; T 22/11 | E 0/0; T 24/9 | E 0/0; T 19/14 | E 0/0; T 16/17 | E 0/0; T 16/17 | E 0/0; T 17/16 |
| standard_surgery_tmz_rt | E 0/0; T 14/19 | E 0/0; T 22/11 | E 0/0; T 24/9 | E 0/0; T 19/14 | E 0/0; T 16/17 | E 0/0; T 16/17 | E 0/0; T 17/16 |
| standard_plus_targeted | E 0/0; T 1/10 | E 0/0; T 7/4 | E 0/0; T 8/3 | E 0/0; T 4/7 | E 0/0; T 4/7 | E 0/0; T 5/6 | E 0/0; T 3/8 |
| standard_plus_radiosens | E 0/1; T 2/2 | E 0/1; T 3/1 | E 0/1; T 1/3 | E 0/1; T 2/2 | E 1/0; T 4/0 | E 0/1; T 1/3 | E 0/1; T 2/2 |
| standard_plus_immune | E 0/0; T 5/9 | E 0/0; T 11/3 | E 0/0; T 11/3 | E 0/0; T 9/5 | E 0/0; T 7/7 | E 0/0; T 7/7 | E 0/0; T 8/6 |
| standard_plus_targeted_immune | E 0/0; T 0/3 | E 0/0; T 2/1 | E 0/0; T 3/0 | E 0/0; T 1/2 | E 0/0; T 1/2 | E 0/0; T 2/1 | E 0/0; T 1/2 |
| standard_plus_radiosens_immune | E 0/0; T 1/0 | E 0/0; T 1/0 | E 0/0; T 0/1 | E 0/0; T 1/0 | E 0/0; T 1/0 | E 0/0; T 0/1 | E 0/0; T 1/0 |
| standard_plus_targeted_radiosens_immune | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 |
| standard_plus_bacteria_e | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 |
| standard_plus_bacteria_b | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 |
| standard_all_plus_bacteria_e | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 |
| standard_all_plus_bacteria_b | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 | E 0/0; T 0/0 |
| targeted_radiosens_immune_no_tmz | E 0/0; T 3/8 | E 0/0; T 8/3 | E 0/0; T 6/5 | E 0/0; T 5/6 | E 0/0; T 9/2 | E 0/0; T 7/4 | E 0/0; T 2/9 |

Pooled domain summary (mean rank-correlation R^2 across strategies is the variance-share proxy used for VOI; it is not a causal effect estimate):

| Domain | Parameters | Provenance classes | Extinction fav vs unfav (valid) | Extinction shift | Toxicity-ok fav vs unfav (valid) | Mean R2 final burden | Mean R2 toxicity |
|---|---|---|---|---|---|---|---|
| tumour_cell_killing | 25 | assumption=20, hypothetical=4, literature_derived_estimate=1 | 0/1014 vs 1/1024 | +0.10 pp | 300/1014 vs 351/1024 | 12.5% | 3.3% |
| normal_neural_toxicity | 20 | assumption=14, hypothetical=6 | 0/1004 vs 1/1034 | +0.10 pp | 347/1004 vs 304/1034 | 3.6% | 16.3% |
| brain_and_tumour_delivery | 13 | assumption=7, hypothetical=2, measured=4 | 0/1013 vs 1/1025 | +0.10 pp | 349/1013 vs 302/1025 | 11.7% | 3.3% |
| immune_mediated_tumour_response | 5 | assumption=5 | 0/999 vs 1/1039 | +0.10 pp | 318/999 vs 333/1039 | 2.4% | 2.0% |
| resistant_population_survival | 12 | assumption=11, hypothetical=1 | 1/1031 vs 0/1007 | -0.10 pp | 339/1031 vs 312/1007 | 18.0% | 3.9% |
| spatial_infiltration | 2 | assumption=2 | 0/1015 vs 1/1023 | +0.10 pp | 325/1015 vs 326/1023 | 4.1% | 2.5% |
| phenotypic_adaptation | 19 | assumption=19 | 0/1012 vs 1/1026 | +0.10 pp | 319/1012 vs 332/1026 | 1.3% | 1.8% |

## Phase 3: feasibility conditions

### Which parameters most strongly influence outcomes

Global variance-based Sobol analysis (Saltelli/Jansen design, 64 base samples, 640 parameter sets, 1920 valid virtual-tumour runs, 0 invalid attempts recorded; pre-declared strategy standard_plus_targeted_radiosens_immune with 3 virtual tumours per set): The Sobol design uses the pre-declared best nominal strategy standard_plus_targeted_radiosens_immune and 3 virtual tumours per parameter set to bound runtime; indices describe that pre-declared strategy output. The global Latin-hypercube designs cover all 22 strategies. First-order S1 estimators have finite-sample noise and can be negative; negative values should be read as approximately zero. Total-order ST and ST-S1 interaction share are the primary global sensitivity outputs. Sum ST greater than 1 indicates higher-order interactions combined with finite-sample noise; individual estimates must be read with the bootstrap interval shown.

Outcome: log10(final virtual cells + 1):

| Parameter | First-order S1 | Total-order ST | Interaction ST-S1 | ST bootstrap 5-95% |
|---|---|---|---|---|
| kill_max_tmz | 0.165 | 0.434 | 0.269 | 0.282 to 0.654 |
| radiosens_enhancement | 0.002 | 0.722 | 0.719 | 0.444 to 1.207 |
| tmz_normal_hazard_per_cycle | -0.136 | 0.077 | 0.213 | 0.015 to 0.160 |
| tmz_bbb_fraction | 0.131 | 0.356 | 0.225 | 0.143 to 0.612 |
| kill_max_immune_boost | 0.134 | 0.296 | 0.162 | 0.162 to 0.480 |
| resistance_radio | 0.000 | 0.000 | 0.000 | 0.000 to 0.000 |
| migration_rate | -0.152 | 0.608 | 0.760 | 0.325 to 0.911 |
| dormant_reactivation | -0.034 | 1.065 | 1.099 | 0.521 to 1.919 |

Outcome: healthy-tissue loss fraction:

| Parameter | First-order S1 | Total-order ST | Interaction ST-S1 | ST bootstrap 5-95% |
|---|---|---|---|---|
| kill_max_tmz | 0.001 | 0.000 | -0.001 | 0.000 to 0.000 |
| radiosens_enhancement | -0.001 | 0.000 | 0.002 | 0.000 to 0.001 |
| tmz_normal_hazard_per_cycle | 0.951 | 0.953 | 0.001 | 0.735 to 1.130 |
| tmz_bbb_fraction | -0.000 | 0.000 | 0.000 | 0.000 to 0.000 |
| kill_max_immune_boost | -0.005 | 0.000 | 0.005 | 0.000 to 0.000 |
| resistance_radio | 0.000 | 0.000 | 0.000 | 0.000 to 0.000 |
| migration_rate | 0.001 | 0.000 | -0.000 | 0.000 to 0.000 |
| dormant_reactivation | -0.000 | 0.000 | 0.000 | 0.000 to 0.000 |

Top parameters from the global independent Latin-hypercube sample (mean R^2 across 22 strategies; max across strategies):

Top final-burden parameters:

| Parameter | Mean R2 | Max R2 | Strategies R2 > 0.10 |
|---|---|---|---|
| radio_alpha_tumour | 0.250 | 0.482 | 13 |
| state_dormant_radio | 0.179 | 0.363 | 13 |
| radiosens_bbb_fraction | 0.155 | 0.312 | 13 |
| growth_tolerant | 0.142 | 0.370 | 14 |
| hypoxia_growth_factor | 0.126 | 0.257 | 11 |
| immune_infiltrate_fraction | 0.108 | 0.218 | 11 |
| kill_max_targeted | 0.107 | 0.404 | 8 |
| dormant_reactivation | 0.107 | 0.246 | 10 |
| tmz_dose_mg_m2 | 0.101 | 0.206 | 13 |
| growth_proliferating | 0.090 | 0.388 | 5 |

Top toxicity parameters:

| Parameter | Mean R2 | Max R2 | Strategies R2 > 0.10 |
|---|---|---|---|
| tmz_normal_hazard_per_cycle | 0.312 | 0.959 | 12 |
| immune_normal_hazard_per_cycle | 0.220 | 0.998 | 9 |
| radiosens_normal_hazard_per_cycle | 0.146 | 0.951 | 6 |
| bacteria_b_normal_hazard_per_cycle | 0.142 | 0.978 | 3 |
| targeted_normal_hazard_per_cycle | 0.135 | 0.999 | 7 |
| bacteria_e_normal_hazard_per_cycle | 0.130 | 0.937 | 3 |
| bacteria_e_bbb_fraction | 0.097 | 0.235 | 9 |
| radio_alpha_normal | 0.093 | 0.773 | 5 |
| dormant_induction_stress | 0.093 | 0.198 | 10 |
| resistance_chemo | 0.085 | 0.289 | 8 |

### Which combinations lead to failure

The frozen nominal outcome is failure in all 792 runs. In the hypothetical unfavourable bracket, true extinction was **0/66** and toxicity-ok runs were 20/66. This bracket lowers kill ceilings and delivery, raises growth, resistance, dormancy/tolerance and normal-tissue hazards together (details of every overridden value are in the JSON). The failure signature is multi-domain: low tumour killing, poor brain/tumour delivery, resistant and dormant/tolerant survival, spatial escape, and normal-tissue toxicity acting together; no single domain accounts for failure.

Domain ablation of the hypothetical favourable bracket shows which favourable assumptions are necessary for its simulated extinctions:

| Domain reset to nominal | Favourable overrides removed | Extinctions after reset | Runs | Extinctions lost vs favourable baseline | Toxicity-ok runs |
|---|---|---|---|---|---|
| tumour_cell_killing | 10 | 1 | 66 | 11 | 47 |
| normal_neural_toxicity | 8 | 7 | 66 | 5 | 40 |
| brain_and_tumour_delivery | 9 | 9 | 66 | 3 | 47 |
| immune_mediated_tumour_response | 3 | 12 | 66 | 0 | 47 |
| resistant_population_survival | 9 | 8 | 66 | 4 | 46 |
| spatial_infiltration | 1 | 12 | 66 | 0 | 46 |
| phenotypic_adaptation | 10 | 1 | 66 | 11 | 46 |

Necessary domains ranked by extinction loss when reset to nominal: tumour_cell_killing, phenotypic_adaptation, normal_neural_toxicity, resistant_population_survival, brain_and_tumour_delivery.

### Which hypothetical combinations permit simulated eradication

Pre-declared label rule: Any parameter combination that permits simulated eradication is labelled HYPOTHETICAL_UNSUPPORTED unless a real measurement supports it. The favourable bracket changes **50** parameters from nominal; their classes are measured=0, literature_derived_estimate=0, assumption=42, hypothetical=8. Measured/literature-derived parameters changed: **0**. Experimental support: **NONE**.

| Strategy | Label | Simulated extinction (valid) | Extinction with toxicity within limits | Experimental support |
|---|---|---|---|---|
| standard_surgery_tmz_rt | HYPOTHETICAL_UNSUPPORTED | 2/3 | 2/2 | NONE: only assumption/hypothetical parameters were changed from nominal |
| standard_plus_targeted | HYPOTHETICAL_UNSUPPORTED | 2/3 | 2/2 | NONE: only assumption/hypothetical parameters were changed from nominal |
| standard_plus_radiosens | HYPOTHETICAL_UNSUPPORTED | 2/3 | 2/2 | NONE: only assumption/hypothetical parameters were changed from nominal |
| standard_plus_targeted_immune | HYPOTHETICAL_UNSUPPORTED | 2/3 | 2/2 | NONE: only assumption/hypothetical parameters were changed from nominal |
| standard_plus_radiosens_immune | HYPOTHETICAL_UNSUPPORTED | 2/3 | 2/2 | NONE: only assumption/hypothetical parameters were changed from nominal |
| standard_plus_targeted_radiosens_immune | HYPOTHETICAL_UNSUPPORTED | 2/3 | 2/2 | NONE: only assumption/hypothetical parameters were changed from nominal |

Number of parameters changed in the unfavourable bracket: 52. The global plausible-range designs found 1/2112 (independent) and 19/2112 (correlated) simulated true extinctions across all 22 strategies. Those isolated sampled runs are also labelled HYPOTHETICAL_UNSUPPORTED: they depend on unmeasured assumption values, never occurred in every run or in every strategy, and the correlated design (positive within-block correlation) increased their count. Under the unfavourable bracket or the experimentally anchored probe the count is zero. Thus hypothetical success requires several unmeasured assumption values to move together; it does not survive plausible-range uncertainty as a supported strategy.

Experimentally anchored probe: No biologically supported parameter region permits simulated eradication. No run using only measured or literature-derived parameter ranges, with all assumption and hypothetical parameters at nominal, reached TRUE_EXTINCTION. True extinction in the anchored probe was **0/132** (overridden keys: radiation_total_gy, tmz_clearance_l_h_m2, tmz_cmax_mg_l, tmz_dose_mg_m2, tmz_half_life_h). Therefore **no biologically supported parameter region permits simulated eradication** in this model.

### Healthy-tissue toxicity

Healthy cell loss, ANC nadir, neuroinflammation index, infection risk and treatment-related death are separate model measures with preset limits (10% healthy loss, ANC >= 1.5 x10^9/L, neuroinflammation <= 1.0, infection risk <= 0.05). Across the independent plausible-range design, 651/2038 valid runs stayed within all toxicity limits (pooled across strategies and samples); treatment-related deaths: 91. In the hypothetical favourable bracket, 12 of 12 extinction runs also stayed within the toxicity limits, but that bracket simultaneously assumes lower normal-tissue hazards; those hazard values are unmeasured assumptions, so this is not experimental support. The unfavourable bracket has 20/66 toxicity-ok runs.

## Phase 4: sensitivity, uncertainty propagation and interactions

The Sobol tables above report first-order S1, total-order ST and their difference (interaction share). Sum S1 (final burden) = 0.110; sum ST = 3.558; interaction share sum(ST-S1) = 3.447. For healthy loss: sum S1 = 0.947, sum ST = 0.954, interaction share = 0.008. A positive interaction share means single-parameter sensitivity understates combined effects; no parameter acts alone.

Correlation assumption test: Positive Spearman-like equicorrelation rho=0.6 within declared blocks; other parameters independent Latin hypercube. This is an assumption because no paired biological measurements exist.

| Quantity | Independent LHS | Correlated LHS | Comparison |
|---|---|---|---|
| Pooled true-extinction count | 1 | 19 | both no supported strategy; simulated extinctions labelled HYPOTHETICAL_UNSUPPORTED |
| Extinction runs also within toxicity limits | 1 | 19 | does not add experimental support |
| Invalid simulation attempts | 74 | 92 | recorded, not outcomes |
| Pooled median final virtual cells | 230 | 248 | descriptive |
| Top measurement category | normal_brain_toxicity | normal_brain_toxicity | rank correlation reported below |
| Spearman rank correlation of group VOI ranks |  |  | 0.643 |
| Spearman rank correlation of strategy median final-cell ranks |  |  | 0.998 |

Conclusion: Both designs still find no supported eradication strategy: no strategy reached TRUE_EXTINCTION in every run. Positive correlation increased the number of isolated hypothetical TRUE_EXTINCTION runs from 1 (independent) to 19 (correlated), all with toxicity within limits (1 and 19); every sampled extinction combination is labelled HYPOTHETICAL_UNSUPPORTED because it depends on unmeasured assumption parameter values drawn within their registered ranges. Group VOI rank shifts between designs: {"immune_mediated_response": 2, "normal_brain_toxicity": 0, "patient_derived_tumour_killing": 1, "regrowth_after_treatment_withdrawal": 0, "resistant_cell_persistence": -2, "spatial_brain_exposure": 1, "target_engagement": -2}.

Apparent-success check: the only simulated extinctions appeared in the favourable bracket and in isolated hypothetical sampled cases; they depend on 50 parameter values moved together in the favourable bracket, require 5 domain(s) at favourable assumptions for the bracket, and vanish in the experimentally anchored probe. The correlated plausible-range design produced 19/2112 isolated hypothetical extinctions versus 1/2112 in the independent design, showing that the correlation assumption moves hypothetical extinction counts but does not make a strategy supported. No finite-success run is presented as proof of 100% eradication.

This analysis used independent parameters as the primary assumption (no paired biological measurements exist to estimate correlations) and then tested declared positive correlation blocks. Correlation changed some sensitivity ranks but not the feasibility answer.

## Phase 5: measurement prioritisation and value of information

VOI proxy: percentage of variance in sample-level outcome explained by the measurement group's hostility index (mean across 22 strategies; R^2 of rank correlation), separately for log final burden and healthy-tissue loss. Combined VOI is their average. This is a variance-share proxy for expected value of perfect information on that group, not a monetary value and not clinical utility. Extinction shifts are pooled over strategies between unfavourable and favourable halves. **Tie note:** `normal_brain_toxicity` and `resistant_cell_persistence` are effectively tied on combined VOI (9.99% each; difference 0.0001 percentage point). Rank 1 uses the top single-parameter VOI tie-break (`tmz_normal_hazard_per_cycle` 31.23% vs `growth_tolerant` 14.24%); treat both as first priority. The seven measurement categories and their minimal datasets:

| Rank | Measurement category | Parameters | Provenance classes | VOI final burden | VOI toxicity | VOI combined | Extinction shift unfav-fav | Toxicity-ok shift unfav-fav | Top parameter |
|---|---|---|---|---|---|---|---|---|---|
| 1 | normal_brain_toxicity | 20 | assumption=14; hypothetical=6 | 3.64% | 16.34% | 9.99% | 0.10 pp | -5.16 pp | tmz_normal_hazard_per_cycle |
| 2 | resistant_cell_persistence | 14 | assumption=13; hypothetical=1 | 16.56% | 3.41% | 9.99% | -0.10 pp | -1.37 pp | growth_tolerant |
| 3 | patient_derived_tumour_killing | 19 | literature_derived_estimate=1; assumption=16; hypothetical=2 | 15.43% | 2.30% | 8.86% | 0.10 pp | 3.64 pp | radio_alpha_tumour |
| 4 | spatial_brain_exposure | 13 | measured=4; assumption=7; hypothetical=2 | 11.69% | 3.33% | 7.51% | 0.10 pp | -4.99 pp | radiosens_bbb_fraction |
| 5 | target_engagement | 7 | assumption=5; hypothetical=2 | 1.68% | 3.64% | 2.66% | 0.10 pp | 1.45 pp | ec50_targeted_norm |
| 6 | regrowth_after_treatment_withdrawal | 19 | assumption=19 | 1.31% | 1.79% | 1.55% | 0.10 pp | 0.84 pp | state_dormant_radio |
| 7 | immune_mediated_response | 4 | assumption=4 | 1.48% | 1.49% | 1.48% | 0.10 pp | 4.21 pp | hypoxia_immune |

Smallest scientifically meaningful experimental dataset for each measurement:

| Rank | Measurement category | Smallest scientifically meaningful dataset | Do not infer |
|---|---|---|---|
| 1 | normal_brain_toxicity | Normal human neural cells or brain organoids exposed at the measured tumour and normal-brain exposure levels for each mechanism, with viability and separate inflammatory markers; include a radiation-only control and report normal-tissue injury separately from tumour killing. | Do not convert an in-vitro normal-cell viability threshold directly into a clinical toxicity limit. |
| 2 | resistant_cell_persistence | Treat patient-derived GBM organoids or orthotopic tumours with each mechanism at measured exposure, then measure surviving cell fraction, resistance marker/trait inheritance and re-challenge response across >=3 independent models. | Do not assume a resistant subpopulation does not exist when it is below the detection threshold. |
| 3 | patient_derived_tumour_killing | At least 3 authenticated patient-derived GBM organoid or neurosphere lines, with matched normal neural/organoid controls, exposed to each named agent or radiation schedule at >=5 concentrations or doses with vehicle controls and replicate viability assays; report maximal killing and dose-response, not a single IC50. | Do not infer in-vivo patient response, blood-brain barrier delivery, or clinical benefit from organoid killing. |
| 4 | spatial_brain_exposure | Paired plasma and tumour/brain interstitial exposure time courses after one dose in an orthotopic model (>=3 animals per time point), or paired patient plasma plus resected tumour/CSF where available, with a spatial penetration map of parent drug. | Do not treat plasma Cmax or CSF concentration as equal to tumour-cell exposure. |
| 5 | target_engagement | A quantitative target-engagement or pharmacodynamic biomarker assay in tumour tissue or patient-derived organoids over a matching exposure range, with an inactive control and a normal-tissue control; report the exposure-response curve rather than a single point. | Do not assume a target-engagement biomarker proves tumour killing or clinical benefit. |
| 6 | regrowth_after_treatment_withdrawal | After treatment stops, follow residual cells or organoids/orthotopic tumours with time-to-regrowth measurements in >=3 independent replicates, including a dormant/residual-cell assay and a no-treatment control. | Do not call below-detection residual disease eradication or infer patient durability from a short withdrawal assay. |
| 7 | immune_mediated_response | Autologous or matched immune-cell co-culture with patient-derived GBM organoids or tumoroids (>=3 donors), measuring tumour viability and immune activation/escape markers over time, with an immune-free control. | Do not infer clinical immunotherapy efficacy from a co-culture assay or from CARE composition fractions. |

Top measurement to run first: **normal_brain_toxicity**. Smallest scientifically meaningful dataset: Normal human neural cells or brain organoids exposed at the measured tumour and normal-brain exposure levels for each mechanism, with viability and separate inflammatory markers; include a radiation-only control and report normal-tissue injury separately from tumour killing. Do not infer: Do not convert an in-vitro normal-cell viability threshold directly into a clinical toxicity limit.

## Limitations and interpretation

- This is a model-based feasibility and value-of-information analysis, not a cure, not clinical efficacy, not a treatment recommendation and not clinical decision support.
- Only the 4 FDA-label plasma PK constants are measured; plasma exposure is not tumour exposure. The 1 literature-derived radiation schedule reference is not a measured GBM kill parameter. All remaining 91 sampled parameters are assumptions or bacterial hypotheses.
- The 3 virtual tumours cover one patient per architecture; patient-level variation is represented by the frozen 12-patient cohort baseline and not re-sampled in the global design. Finite Monte Carlo sample sizes make sensitivity estimates approximate.
- Within-range parameter draws can trigger an internal capacity-sampling ValueError in the frozen Piece 37 simulator. Invalid attempts are recorded, counted and excluded only from outcome denominators; they are never silently dropped or treated as successes.
- The hypothetical favourable bracket is not experimental evidence and must never be presented as a cure or a clinical strategy.
- Laboratory measurements are still needed; the priority table names designs, not results. A model interface that accepts lab measurements does not prove the engine is calibrated for them; calibration itself must be validated.

**Bottom line: NO_SUPPORTED_ERADICATION_STRATEGY.** DO NOT PROMOTE. No biologically supported parameter region permits simulated eradication. The analysis identifies which measurements should come first, not a working treatment.
