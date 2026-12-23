# DANON model identifiability report (Piece 38)

**Status: DO NOT PROMOTE.** This report is an in-silico identifiability audit of the frozen Piece 37 model. It is not a cure, not clinical efficacy and not clinical decision support.

## Bottom line

Of the 221 parameter entries in the frozen Piece 37 registry, **4 are measured** (FDA-label temozolomide plasma PK constants) and **1 is a literature-derived schedule reference** (60 Gy in 30 fractions). **No tumour-cell killing, normal-brain toxicity, brain delivery, target-engagement, immune-response, resistant-cell persistence, spatial-infiltration or regrowth kinetic parameter is pinned down by the current data.** Current public datasets (CARE, Ivy GAP, GBM-Space, TCGA-GBM) were used as context/priors in Piece 37 and are not intervention-response calibration data.

**Important statement:** A model interface that accepts lab measurements does not prove the engine is calibrated for them; calibration itself must be validated. Entering a measured value into a dataclass field only shows where a number can go. It does not show that the model reproduces that measurement, that the parameter is separately identifiable, or that predictions transfer to a patient.

## What the current data can pin down

The 4 measured entries are transcribed from the FDA temozolomide label through `danon.pkpd`. They describe population plasma PK, not patient-specific values and not tumour exposure:

| Measured key | Value | Registered range | Unit | Source |
|---|---|---|---|---|
| tmz_half_life_h | 1.80000 | 1.00000-3.00000 | h | FDA temozolomide label section 12.3, transcribed in danon.pkpd (PKParameters.half_life_h); range is a population uncertainty box |
| tmz_clearance_l_h_m2 | 5.50000 | 3.50000-8.00000 | L/h/m2 | FDA temozolomide label section 12.3, transcribed in danon.pkpd (PKParameters.clearance_l_per_h_m2); range is a population uncertainty box |
| tmz_cmax_mg_l | 7.50000 | 5.00000-10.00000 | mg/L | FDA temozolomide label section 12.3, transcribed in danon.pkpd (LABEL_CMAX_ORAL_MG_L = 7.5) |
| tmz_dose_mg_m2 | 150.00000 | 75.00000-200.00000 | mg/m2 | FDA temozolomide label section 12.3, transcribed in danon.pkpd: standard 150 mg/m2 on days 1-5 of each 28-day cycle |

The 1 literature-derived entry is a standard radiotherapy schedule reference; it is not a measured GBM radiosensitivity parameter:

| Literature-derived key | Value | Registered range | Unit | Source |
|---|---|---|---|---|
| radiation_total_gy | 60.000 | 30.000-75.000 | Gy | Stated reference schedule is 60 Gy in 30 fractions (standard GBM dose); range is a planning uncertainty box |

Even these values are held inside broad population uncertainty boxes in the registry. None is a direct measurement of tumour-cell killing or normal-brain toxicity.

## What the current data cannot pin down

- Sampled parameters: 96 total. The 78 class **assumption** parameters (unvalidated model values or synthetic design) and 13 class **hypothetical** parameters (bacterial-derived *Ewingella americana* / *Bacillus atrophaeus* hypotheses) are not directly measured. The remaining sampled entries are the 4 measured label PK constants and 1 literature schedule reference.
- Fixed design/geometry/affinity/schedule entries: 125 registry entries are model design and were not varied (they are not biological measurements either).
- Parameter classes over all 221 registry entries: measured=4, literature_derived_estimate=1, assumption=203, hypothetical=13.

### Domain-level identifiability

| Domain | Parameters | Classes | Mean R2 final | Mean R2 toxicity | Identifiability with current data |
|---|---|---|---|---|---|
| tumour_cell_killing | 25 | assumption=20, hypothetical=4, literature_derived_estimate=1 | 0.125 | 0.033 | NOT identifiable from current data |
| normal_neural_toxicity | 20 | assumption=14, hypothetical=6 | 0.036 | 0.163 | NOT identifiable from current data |
| brain_and_tumour_delivery | 13 | assumption=7, hypothetical=2, measured=4 | 0.117 | 0.033 | NOT identifiable from current data |
| immune_mediated_tumour_response | 5 | assumption=5 | 0.024 | 0.020 | NOT identifiable from current data |
| resistant_population_survival | 12 | assumption=11, hypothetical=1 | 0.180 | 0.039 | NOT identifiable from current data |
| spatial_infiltration | 2 | assumption=2 | 0.041 | 0.025 | NOT identifiable from current data |
| phenotypic_adaptation | 19 | assumption=19 | 0.013 | 0.018 | NOT identifiable from current data |

No domain has a measured intervention-response calibration dataset. The mean R^2 values describe how much outcome variance the domain's parameters can move in the plausible-range design; they are not evidence that the parameters are known.

### Outcome sensitivity versus identifiability

A parameter can be influential and still not identifiable: sensitivity only says that changing it changes the model output; it does not say current data can estimate it. In this analysis:

- 15 sampled parameter(s) have mean rank-correlation R^2 >= 0.10 on at least one endpoint across strategies (high influence, not identified by data).
- 1 sampled parameter(s) have mean R^2 < 0.01 on both endpoints (practically unidentifiable from these outputs at the tested ranges, either because their effect is small or masked by other parameters).

Top final-burden parameters from the global independent design:

| Parameter | Mean R2 final | Max R2 final | Class | Domain |
|---|---|---|---|---|
| radio_alpha_tumour | 0.250 | 0.482 | assumption | tumour_cell_killing |
| state_dormant_radio | 0.179 | 0.363 | assumption | phenotypic_adaptation |
| radiosens_bbb_fraction | 0.155 | 0.312 | assumption | brain_and_tumour_delivery |
| growth_tolerant | 0.142 | 0.370 | assumption | resistant_population_survival |
| hypoxia_growth_factor | 0.126 | 0.257 | assumption | resistant_population_survival |
| immune_infiltrate_fraction | 0.108 | 0.218 | assumption | brain_and_tumour_delivery |
| kill_max_targeted | 0.107 | 0.404 | assumption | tumour_cell_killing |
| dormant_reactivation | 0.107 | 0.246 | assumption | phenotypic_adaptation |
| tmz_dose_mg_m2 | 0.101 | 0.206 | measured | brain_and_tumour_delivery |
| growth_proliferating | 0.090 | 0.388 | assumption | resistant_population_survival |

Top toxicity parameters:

| Parameter | Mean R2 toxicity | Max R2 toxicity | Class | Domain |
|---|---|---|---|---|
| tmz_normal_hazard_per_cycle | 0.312 | 0.959 | assumption | normal_neural_toxicity |
| immune_normal_hazard_per_cycle | 0.220 | 0.998 | assumption | normal_neural_toxicity |
| radiosens_normal_hazard_per_cycle | 0.146 | 0.951 | assumption | normal_neural_toxicity |
| bacteria_b_normal_hazard_per_cycle | 0.142 | 0.978 | hypothetical | normal_neural_toxicity |
| targeted_normal_hazard_per_cycle | 0.135 | 0.999 | assumption | normal_neural_toxicity |
| bacteria_e_normal_hazard_per_cycle | 0.130 | 0.937 | hypothetical | normal_neural_toxicity |
| bacteria_e_bbb_fraction | 0.097 | 0.235 | hypothetical | brain_and_tumour_delivery |
| radio_alpha_normal | 0.093 | 0.773 | assumption | normal_neural_toxicity |
| dormant_induction_stress | 0.093 | 0.198 | assumption | phenotypic_adaptation |
| resistance_chemo | 0.085 | 0.289 | assumption | resistant_population_survival |

Sobol first-order and total-order indices in `outputs_real/danon_feasibility_mapping.json` confirm that outcome variance is shared across parameters and interactions. For final burden, sum S1 = 0.110 and sum ST = 3.558; the interaction share sum(ST-S1) = 3.447. For healthy loss, sum S1 = 0.947, sum ST = 0.954, interaction share = 0.008.

### Structural non-identifiability: products and correlations

Several mechanisms enter the simulator only as products or combined fields. For example, temozolomide kill depends on `kill_max_tmz` multiplied by plasma exposure, `tmz_bbb_fraction`, the spatial penetration field, a target-engagement Hill function of `ec50_tmz_mg_l` and `hill`, clone resistance, state sensitivity and hypoxia protection. Without separate measurements of plasma PK, tumour exposure, target engagement and intrinsic killing, only their product can be constrained; many parameter combinations give the same simulated outcome. The same confounding applies to normal-brain toxicity (normal hazard x frailty x schedule), immune kill (immune context x kill ceiling x escape x access) and regrowth (dormant/tolerant transition rates x state sensitivities x growth).

The correlation test in the feasibility report also checks the independence assumption: positive within-block correlation changed some sensitivity ranks but not the feasibility conclusion (group VOI rank correlation 0.643; strategy median final-cell rank correlation 0.998).

## Calibration interface versus calibration validity

The simulator can accept measured parameter values through its frozen dataclasses; that is only an interface. It does not prove the engine is calibrated for those measurements. Calibration itself must be validated: independent held-out data, pre-declared fit criteria, calibration slope/intercept, uncertainty propagation, and a prospective test that was not used to fit the parameter. No intervention kill parameter was fitted to its own test outcome in Piece 37 or this piece. No laboratory results were invented here.

## What would make the model more identifiable

1. Direct measurements of the high-influence killing, exposure, target-engagement and normal-toxicity parameters listed in the priority CSV.
2. Paired plasma and tumour/brain exposure measurements to separate delivery from intrinsic potency.
3. Matched tumour and normal-tissue experiments to separate efficacy from toxicity.
4. Withdrawal/regrowth time-course data to estimate dormant/tolerant transition and reactivation rates.
5. Independent validation data kept out of calibration; until then, all intervention outcomes remain simulation hypotheses.

**Bottom line: NO_SUPPORTED_ERADICATION_STRATEGY.** DO NOT PROMOTE. The model interface is not calibration, and a model that accepts laboratory numbers has not been validated against them. Calibration itself must be validated before any biological or clinical claim.
