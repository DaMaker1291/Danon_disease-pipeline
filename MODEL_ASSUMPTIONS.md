# Model assumptions

Every assumption here is a place the model can be wrong. Each row states what is
assumed, why, and what would break it. Parameters marked *assumed* have no external
source and must not be presented as biological fact.

## 1. Population structure

| Assumption | Rationale | Breaks if |
| --- | --- | --- |
| Three coupled populations (S, R1, R2) capture the dynamics | An exact SSA over 1,000 species is intractable at this scale, and within-population structure is not identifiable from VAF | Resistance is polygenic or continuous, or two resistant clones interact |
| The 1,000-sub-clone VAF matrix is a Dirichlet **expansion** | Provides a realistic-looking report surface without claiming 1,000 simulated species | Anyone reads `n_subclones_reported: 1000` as 1,000 independently simulated clones |
| Well-mixed tumour, no spatial structure | Region and migration terms are not implemented | Spatial heterogeneity drives resistance, which is the usual clinical case |
| Shared carrying capacity `K = 400` cells | Keeps event counts tractable | Absolute cell numbers matter (they do not here, but they would for dosing) |

## 2. Dynamics

| Assumption | Rationale | Breaks if |
| --- | --- | --- |
| Birth `b = (0.070, 0.060, 0.062)` /day, death `d = (0.020, 0.020, 0.022)` /day | *Assumed*; chosen so untreated burden reaches the progression threshold near the horizon | Real growth rates differ by orders of magnitude across tumour types |
| Drug kills only S (`dose_kill = (0.050, 0.002, 0.000)`) | The mechanism the study is about | A drug has meaningful activity against resistant cells, or resistance costs fitness in the absence of drug |
| Resistance arises by mutation S→R1 at 0.05 per S birth | Simplest heritable mechanism | Resistance is pre-existing, epigenetic or acquired by copy-number change |
| Resistance has no fitness cost | Keeps the model unfavourable to adaptive dosing | A cost exists; then adaptive dosing could suppress R by withdrawing drug |
| Progression = total burden crossing `0.6 × K` | An absolute threshold shared by controller and evaluator | Progression is defined by imaging, symptoms or a per-patient baseline ratio |
| Horizon 180 days, 18 epochs of 10 days | Bounded experiment | Dynamics on other timescales matter |

## 3. Control

| Assumption | Rationale | Breaks if |
| --- | --- | --- |
| The DP is optimal for the **mean-field** transition | Dynamic programming needs a deterministic, cheap transition | The mean-field optimum is not the stochastic optimum — **measured**: 60 vs 180 days TTP |
| Value is read bilinearly between grid points | Snapping to bin centres granted free burden reductions and made the controller unusable | Grid is so coarse that interpolation is meaningless (it was at 15×8) |
| Dose budget is 10 of 18 epochs | Models a real exposure limit | The constraint binds behaviour — **measured**: raising it to 18 changed nothing, dose stayed 2.94–4.35 |
| Reward = survival − λ·resistant fraction − dose cost | Makes competitive release explicit | Toxicity, cost or feasibility matter; none are modelled |

## 4. Measurement

| Assumption | Rationale | Breaks if |
| --- | --- | --- |
| Purity 0.70, 10% normal contamination, depth 500, shedding CV 0.35, 5% dropout | *Plausible, not measured* | Real assays differ, and the operating envelope in `should_abstain` is wrong |
| VAF attenuation is a single multiplicative factor | Standard tumour-content correction | Copy-number alteration changes the expected allele fraction per clone |
| Observation noise is binomial at an effective depth | Correct for read sampling | Library preparation bias, capture bias or allelic dropout dominates |
| Draws are independent given the trajectory | Simplest model | Batch effects or longitudinal correlation exist |

## 5. Statistical

| Assumption | Rationale | Breaks if |
| --- | --- | --- |
| Five-fold out-of-fold scoring gives 100 predictions from 100 patients | No patient is scored by a model that saw them | Folds leak because records share a patient — they do not, one record per patient |
| Ridge penalty after standardisation | Unstandardised 1e-3 features made l2 = 1.0 a ~1000× penalty and zeroed the coefficients | Standardisation is fitted inside the fold; it is not, so scaling information crosses folds (no outcome leaks) |
| Brier score is the primary calibration metric | Proper scoring rule with a base-rate comparator | The decision problem needs utility weighting, which is not modelled |
| The bootstrap interval describes prediction spread | Cheap and honest about spread | It is read as a posterior or a confidence interval for a treatment effect |

## 6. What the model is not allowed to claim

- It does not estimate a treatment effect in humans.
- It does not predict an individual patient's course.
- It does not recommend a dose, schedule or drug combination.
- It does not convert a simulated optimum into a prescription.

The guards `evidence_kind: "synthetic"`, `data_linkage_verified: false` and
`clinical_benefit: "UNKNOWN"` are written into every artifact record for this reason.

## 7. PK/PD and translational evidence status

- Temozolomide PK is **transcribed** from the FDA label (Cmax 7.5 mg/L, CL 5.5
  L/h/m², t½ 1.8 h); the absorption half-life (0.25 h) is **declared**. The model
  reproduces the label Cmax within 1.82% but has no patient concentration.
- In-vivo PD (effect compartment, EC50, Hill, damage formation, repair) is
  **assumed**; cell-line ChEMBL potency exists in `danon/pharmacology.py`, but no
  measured in-vivo potency or target engagement exists here.
- `danon/pharmacology_registry.py` records every parameter's tier and source. It
  is schema-valid with two blockers: the engine EC50 concentration unit is
  undeclared, and there is no OBSERVED in-vivo PD parameter.
- Cumulative toxicity is a **declared** bounded-damage model; the acute ANC screen is
  **label-anchored**, not clinical safety. Equal modeled damage is not equal clinical
  toxicity.
- `INDICATION_SELECTION.md` records that no clinical indication is selected; mCRPC is
  provisional and GBM/TMZ is the current synthetic bench.
- `CLINICAL_DATA_PROTOCOL.md` and `danon/clinical_data_readiness.py` block a
  treatment-effect analysis until a governed cohort links treatment + timing, follow-up
  and outcome. The linkage audit is 0/551, with treatment + timing in 2/551.
- `PHARMACOLOGY_IMPLEMENTATION_PLAN.md` lists the measured data required to upgrade
  each assumption. No assumption above is promoted by a synthetic result.
