# Candidate promotion report

**Status as of 2026-12-11.** Research registry, not a treatment list.
**Promotion status:** `DO NOT PROMOTE`.
**Clinical benefit:** `UNKNOWN`.
**Measured results in this tree:** 0.

## 1. Headline

| Count | Value |
| --- | --- |
| Target-modality candidates | 10 |
| Held for insufficient evidence | 9 |
| Rejected by a failed gate | 1 |
| Candidates with a measured experimental result | 0 |
| Experimentally observed vulnerabilities | 0 |
| Independently replicated vulnerabilities | 0 |
| Validated preclinical vulnerabilities | 0 |
| Clinically evaluated interventions | 0 |
| Clinical use authorised | 0 |

The registry did not change in this increment. The promotion layer is new. It
does not promote anything, because no measured result exists.

## 2. The evidence ladder

A label describes the strongest evidence that exists. It is not a score and it
is not a treatment effect estimate.

| Level | Meaning | What it can support |
| --- | --- | --- |
| `literature_supported` | A mechanism or association is reported in the literature. | A rationale for an experiment. Nothing else. |
| `computationally_predicted` | A model or mechanistic inference predicts the effect. | A testable hypothesis with a lock. Nothing else. |
| `experimentally_observed` | At least one measured result exists in a patient-derived system. | A case report. Replication is required. |
| `independently_replicated` | The primary result repeats across donors and at an independent site. | A preclinical finding. Not clinical evidence. |
| `clinically_evaluated` | A governed clinical study reports an outcome. | A clinical research result. It is not produced by this software. |

`clinically_evaluated` is in the vocabulary because a real programme needs the
distinction. It is unreachable from the laboratory results interface. The
function `clinically_evaluated_is_reachable_from_lab_results()` returns `False`,
and no promotion path returns that level.

## 3. Current level of every candidate

The level is the strongest evidence recorded in this tree, not the registry
tier. A rejected candidate keeps its literature label but cannot advance.

| Candidate | Discovery decision | Highest evidence level | Measured results |
| --- | --- | --- | --- |
| `egfr_adc` | `rejected` | `literature_supported` | 0 |
| `egfrviii_cart` | `hold_insufficient_evidence` | `literature_supported` | 0 |
| `b7h3_cart` | `hold_insufficient_evidence` | `literature_supported` | 0 |
| `il13ra2_cart` | `hold_insufficient_evidence` | `literature_supported` | 0 |
| `her2_cart` | `hold_insufficient_evidence` | `literature_supported` | 0 |
| `cdk4_6_cdkna2_loss` | `hold_insufficient_evidence` | `literature_supported` | 0 |
| `tert_promoter` | `hold_insufficient_evidence` | `literature_supported` | 0 |
| `pten_pi3k` | `hold_insufficient_evidence` | `literature_supported` | 0 |
| `csf1r_microglia` | `hold_insufficient_evidence` | `literature_supported` | 0 |
| `atr_checkpoint` | `hold_insufficient_evidence` | `literature_supported` | 0 |

No candidate is `computationally_predicted` in this tree. The project has models,
but none produced a locked, candidate-specific prediction that was entered into
this registry. Do not label a model output as a prediction unless it was frozen
before a test.

## 4. Audit and selection

The full audit is in `FIRST_GBM_EXPERIMENT_PLAN.md`.

| Candidate | Selected | Reason |
| --- | --- | --- |
| `cdk4_6_cdkna2_loss` | Yes | Discrete genotype, isogenic comparator, proximal `pRB` readout, normal-cell comparator. |
| `atr_checkpoint` | No | Selectivity against normal dividing cells is the central risk. Second wave. |
| `pten_pi3k` | No | No genotype-selective hypothesis; pathway redundancy makes a negative uninformative. |
| `egfrviii_cart`, `b7h3_cart`, `il13ra2_cart`, `her2_cart` | No | Antigen heterogeneity, normal-tissue risk, and no measured trafficking. |
| `tert_promoter` | No | No selective modality, so delivery cannot be tested. |
| `csf1r_microglia` | No | The first experiment must test a malignant-cell dependency. |
| `egfr_adc` | No | Rejected by the failed spatial-coverage gate. |

Selection is not an endorsement. It is a choice of the test that can fail most
clearly.

## 5. Promotion rules

A candidate can advance only when the specified evidence exists. The table is
executable in `PACKAGE_REQUIREMENTS` and `promote_candidate`.

| Measurement | Gate it informs | Minimum donors | Independent site | Notes |
| --- | --- | --- | --- | --- |
| `tumour_cell_survival` | Biological dependency | 2 | Yes | The core result. One donor is a case, not a validation. |
| `clonal_coverage` | Clonal coverage | 2 | No | Single-cell or spatial evidence that the target is present in the malignant populations. |
| `target_engagement` | Target engagement | 1 | No | Proximal pharmacodynamic readout. |
| `tissue_exposure` | Spatial coverage | 1 | No | Must be a tissue compartment. Culture medium does not count. |
| `resistant_persistence` | Resistance escape | 2 | No | Survivors must be characterised. |
| `regrowth_after_withdrawal` | Resistance escape | 2 | No | Regrowth is the escape test. |
| `normal_cell_effect` | Safety | 2 | No | Normal neural cells at matched exposure. |

`invasion` and `state_transition` are measured and recorded, but they do not
promote a candidate by themselves. A phenotype change is not a dependency and
not a survival benefit.

### 5.1 Decision rules

| Status | Meaning |
| --- | --- |
| `hold_no_observed_evidence` | No measured result. Literature and models cannot promote. |
| `replication_required` | A survival result exists, but it lacks two donors or an independent site. |
| `delivery_evidence_required` | The dependency is replicated, but the preclinical package is incomplete. |
| `validated_preclinical_vulnerability` | Every package requirement is met. Still not clinical evidence. |

The maximum promotion is `validated_preclinical_vulnerability`. There is no
clinical promotion path in the laboratory interface.

## 6. The first experiment's reachable status

The first experiment is planned, not run. Its prediction is locked at
`experiments/prediction_locks/cdk4_6_dependency_exp1.json`.

| After | Reachable level | Decision | Why it stops there |
| --- | --- | --- | --- |
| E0 and E1 only, one site | `experimentally_observed` | `replication_required` | One site and one donor set cannot validate. |
| E0, E1, and E5, two sites | `independently_replicated` | `delivery_evidence_required` | No engagement result, tissue exposure, escape package, or normal-cell package. |
| E0 to E5 | At most `independently_replicated` | `delivery_evidence_required` | The experiment is in vitro. It cannot measure tumour tissue exposure. |
| Add a tissue-exposure study | `independently_replicated` | Possibly `validated_preclinical_vulnerability` | Only if every package row is met. |

A positive first experiment is a reason to run the next experiment. It is not a
reason to call the target a therapy.

## 7. What clinical evaluation would require

Clinical evaluation is outside this software and outside the first experiment.

It would require:

- a governed clinical protocol with a pre-specified endpoint;
- regulatory and ethics approvals;
- an independent sponsor and safety monitoring;
- measured exposure in human tumour tissue;
- a comparative design with a clinically meaningful endpoint;
- independent replication of the clinical result;
- reporting of harms and quality of life.

Passing a software gate never establishes treatment efficacy. A registry entry is
not an approved therapy. A laboratory result is not a patient benefit.

## 8. Negative results

A negative result is a finding, not a failure of the programme.

- If the locked failure criterion is met, the hypothesis is falsified.
- The candidate is rejected as specified. The negative result stays in the
  record.
- The model, threshold, or donor list is not changed to make the result look
  positive.
- A revised hypothesis is a new experiment with a new lock.
- A technical failure is recorded as a technical failure. It is not relabelled
  as a biological negative.

This policy is the main protection against a discovery engine that flatters its
own predictions.

## 9. What would change the counts

| Count | What would change it |
| --- | --- |
| Experimentally observed | One measured, locked, donor-level survival result. |
| Independently replicated | Two donors and an independent site confirm the direction. |
| Validated preclinical vulnerability | The full package: dependency, engagement, tissue exposure, escape, and normal-cell safety. |
| Clinically evaluated | A governed clinical study, not this interface. |
| Clinical use authorised | Nothing in this repository. The field does not exist. |

## 10. Checks

```bash
python -m pytest tests/test_gbm_indication.py tests/test_gbm_registry.py tests/test_gbm_discovery.py tests/test_gbm_experiment.py -q
python -c "from danon.gbm.experiment import load_experimental_results, promotion_summary; print(promotion_summary(load_experimental_results()))"
python -c "from danon.gbm.discovery import target_registry_summary; print(target_registry_summary())"
```

Expected now:

- experimental results: 0;
- candidates with results: 0;
- promotion decisions: none;
- clinical use authorised: 0;
- target registry: 10 candidates, 9 hold, 1 rejected, 0 advanced.

`DO NOT PROMOTE` remains in force.
