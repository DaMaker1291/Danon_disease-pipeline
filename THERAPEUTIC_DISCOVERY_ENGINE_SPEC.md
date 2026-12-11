# Therapeutic discovery engine specification

**Status:** executable six-gate engine (`danon/gbm/discovery.py`), a ten-candidate
registry, a JSON Schema of record, and a prediction-locked experimental evidence
layer (`danon/gbm/experiment.py`). No experimental result exists.
**Scope:** adult-type glioblastoma, IDH-wildtype (WHO CNS5, 2021).
**Promotion status:** `DO NOT PROMOTE`. This engine advances a candidate to
experimental validation at most. It never authorises clinical use.

## 1. The question the engine exists to answer

> Can we identify a vulnerability shared by the malignant cells responsible for
> recurrence, reach those cells throughout the tumour, disable that vulnerability
> without unacceptable damage to healthy brain, and demonstrate durable tumour
> control?

The engine does not answer that question. It makes the question testable, gate by
gate, and it refuses to skip a gate.

Three connected causes of failure in glioblastoma are the design basis: the wrong
biological target, insufficient delivery, and adaptation under treatment pressure
(see the 2026 review, doi:10.1186/s40164-026-00854-5). A fourth cause is added
here because a target that is reached and blocked can still fail through normal-
tissue toxicity.

## 2. Six questions, six gates

A candidate is a **target plus a modality**. The registry never stores a target
alone. An excellent target that no drug reaches is not a therapy.

| Gate | Question | A gate can pass only on |
| --- | --- | --- |
| `biological_dependency` | Do the malignant cells actually require this target to survive or regrow? | A functional experiment (knockout, knockdown, degron, rescue, isogenic comparison). Expression is not enough. |
| `clonal_coverage` | Is the target present in the malignant populations that regenerate the tumour, including populations that do not express it? | A single-cell, spatial, or in-tree measurement. |
| `spatial_coverage` | Does the modality reach the relevant regions, including infiltrating margin, at an effective exposure? | A delivery measurement or an in-tree exposure measurement. |
| `target_engagement` | Does the modality change the intended mechanism in tumour tissue at a tolerated exposure? | A delivery or pharmacodynamic measurement. |
| `resistance_escape` | Can surviving cells bypass the intervention and regrow? | A functional experiment or a clinical trial that tests regrowth or bypass. |
| `safety` | Can the modality spare normal brain and systemic tissue at the exposure needed for tumour effect? | A functional, clinical, or in-tree toxicity measurement. |

Each gate carries a **falsifier**, written before the assessment. A gate without a
falsifier is refused by the loader. A gate is `passed`, `failed` or
`not_assessed`; there is no numeric score and no weighted composite.

## 3. Decision states

| Decision | Rule | Meaning |
| --- | --- | --- |
| `REJECTED` | At least one gate failed. | Do not spend more on this target-modality pair as specified. |
| `HOLD_INSUFFICIENT_EVIDENCE` | No gate failed, at least one is not assessed, or a passed gate lacks the required evidence kind. | The record is honest but incomplete. |
| `ADVANCE_TO_EXPERIMENTAL_VALIDATION` | All six gates passed on the required evidence kinds, and at least one escape mechanism is named. | Run the blinded experimental protocol. This is not a clinical recommendation. |

`evaluate_candidate` applies the rules. `CandidateDecision.clinical_use_authorised`
is always `false`. The enum has no clinical member to select.

## 4. Executable surface

### 4.1 Module

`danon/gbm/discovery.py` exports:

- `Gate`, `GateStatus`, `EvidenceKind`, `Decision`;
- `EvidenceRef`, `GateAssessment`, `TargetCandidate`, `CandidateDecision`;
- `TargetRegistry`, `load_target_registry`, `target_registry_summary`;
- `load_targetability_schema`, `evaluate_candidate`, `unchallenged_assumptions`;
- `GATE_EVIDENCE_REQUIREMENTS`, the table that decides which evidence kind can
  support which gate.

### 4.2 Registry

`GBM_TARGET_EVIDENCE_REGISTRY.json` holds ten candidate records across three
tiers. Every entry has:

- the target and the modality;
- the malignant populations and anatomical regions it must cover;
- a longitudinal-persistence statement;
- a delivery profile: route, payload or mechanism, expected tissue exposure,
  measured target engagement, and normal-tissue exposure;
- normal-brain expression and whether it was quantified;
- an experimental-validation status (`none`, `planned`, `in_progress`, `completed`);
- at least one cited source across the gates;
- named escape mechanisms;
- all six gate assessments, each with a rationale, evidence list, and falsifier;
- `clinical_actionability: false` and `not_a_recommendation: true`.

The registry is not a ranked wish list. Its purpose is to show what is missing,
not to imply that any candidate is close to a therapy.

Current state: all six gates are not assessed for nine candidates. The EGFR
antibody-drug conjugate entry has a failed spatial-coverage gate, because
INTELLANCE-1 did not show an overall survival benefit and poor brain penetration
is a named contributor (doi:10.1093/neuonc/noaf177). That entry is rejected as
specified. The other nine are held. None advances.

### 4.3 Schema

`DELIVERY_ADJUSTED_TARGETABILITY_SCHEMA.json` is a draft 2020-12 JSON Schema. It
mirrors the loader: fixed gate names, fixed evidence kinds, `clinical_actionability`
constant `false`, and no field for a dose or regimen. Each gate has its own
`if passed, then evidence must contain` rule, so the schema encodes the same
evidence-kind table as `GATE_EVIDENCE_REQUIREMENTS`. A test compares the two, so
they cannot drift in silence. The loader also requires one cited source across
the six gates.

## 5. Loader refusals

`load_target_registry` raises `DiscoveryError` with every problem found. It
refuses:

1. a wrong schema version or a non-glioblastoma indication;
2. unknown keys at any level;
3. a regimen or dose key anywhere in the record;
4. a duplicate or malformed id;
5. `clinical_actionability: true` or a missing `not_a_recommendation: true`;
6. a missing or extra gate;
7. a missing rationale or falsifier;
8. a passed gate with no evidence of an allowed kind;
9. an `in_tree_measured` reference that does not exist in this tree;
10. a synthetic-mechanism tier, because a synthetic artefact is not a target.

## 6. What the engine is not

- It does not rank patients, choose a therapy, or suggest a combination.
- It does not convert a passed gate into an efficacy claim.
- It does not treat a cited result as verified in this tree.
- It does not let expression stand in for dependency.
- It does not use the 80% seven-year survival figure as a target or a parameter.
- It does not replace the indication boundary in `danon/gbm/indication.py`; every
  candidate is still inside one disease and one setting.

## 7. Audit of existing components

| Component | State | Consequence for this engine |
| --- | --- | --- |
| Indication boundary | Executable; refuses IDH-mutant grade 4, H3 K27M, 1p/19q-codeleted, paediatric, and mixed-setting cohorts | Supplies the disease frame. No gate may widen it. |
| Clone-resolved model | Specification only; production engine is a two-population aggregate model | Clonal coverage cannot be measured in-tree; the gate stays not assessed. |
| Spatial model | 3D voxel diffusion, no immune, vascular, or ECM cells | Cannot supply delivery or infiltration measurements. |
| Pharmacology | One-compartment temozolomide model; no measured brain exposure, no efflux | Cannot support spatial coverage or engagement for any registry candidate. |
| Resistance registry | 20 hypotheses, tiered, no actionable entry | Supplies biology and escape language; it is not a target registry. |
| Imaging and RANO | Specification only; no classifier, no licensed masked cohort | No imaging endpoint can be produced here. |
| Survival model | TCGA-GBM Cox model and Kaplan-Meier reconstruction; prognostic only | Cannot estimate a treatment effect. |
| Experimental interface | Prediction lock and measured-results layer are executable; no partner, sample, assay, or result | No gate can be passed on in-tree functional evidence today. |
| Clinical validation | Absent | No clinical claim can be made. |

The audit result is deliberate: the engine is complete as a gate structure, but
every candidate is held because the tree lacks the measurements the gates
require. That is the correct state, not a defect to hide.

## 8. Data flow

```
case record -> indication boundary -> setting-specific cohort
                                         |
candidate target + modality -> six gate assessments -> decision
                                         |
                 HOLD / REJECTED / ADVANCE_TO_EXPERIMENTAL_VALIDATION
                                         |
                    prediction lock -> measured results
                                         |
              promotion ceiling: validated preclinical vulnerability
```

A candidate that reaches `ADVANCE_TO_EXPERIMENTAL_VALIDATION` goes to
`EXPERIMENTAL_TRANSLATION_PROTOCOL.md` and `FIRST_GBM_EXPERIMENT_PLAN.md`. It
does not go to a patient.

### 8.1 Prediction lock and measured results

`danon/gbm/experiment.py` binds a prediction to a result:

- `create_lock` freezes the hypothesis, predicted response, predicted resistant
  behaviour, uncertainty, controls, failure criterion, validation plan, and UTC
  timestamp into a SHA-256 digest. `write_lock` refuses to overwrite a lock.
  `load_lock` recomputes the digest; an edited prediction raises.
- `GBM_EXPERIMENTAL_RESULTS.json` accepts only `origin: measured_experiment`.
  A simulated, predicted, imputed, or literature value is refused. A result
  must carry the digest of a stored lock for the same candidate.
- `promote_candidate` applies the evidence ladder. Literature and a model
  prediction cannot promote. One donor requires replication. A replicated
  dependency without clonal coverage, tissue exposure, escape, and normal-cell
  evidence is held at `delivery_evidence_required`. The maximum is
  `validated_preclinical_vulnerability`.
- `clinically_evaluated_is_reachable_from_lab_results()` returns `False`.

The shipped results file is empty. The first plan is `FIRST_GBM_EXPERIMENT_PLAN.md`;
its prediction is locked at
`experiments/prediction_locks/cdk4_6_dependency_exp1.json`. No experiment has
started.

## 9. Evidence rules

1. **Association is not dependency.** Expression, amplification, and spatial
   correlation are coverage evidence, never dependency evidence.
2. **Cited is not verified.** A DOI or trial identifier is labelled as cited. It
   does not become in-tree measurement.
3. **A failed gate is informative.** Keep it in the registry. Do not delete a
   rejected candidate to make the registry look stronger.
4. **A negative trial can fail for delivery, not for biology.** Record which gate
   the failure informs. The EGFR entry fails spatial coverage, not dependency.
5. **A laboratory response is not a patient benefit.** Only a comparative clinical
   study with independent replication can support a clinical claim.

## 10. Non-goals

- No autonomous combination or dosing engine.
- No patient-specific output.
- No survival target tuning.
- No claim that a gate score predicts response.
- No replacement for a neuro-oncology team.

## 11. Acceptance checks

```bash
python -m pytest tests/test_gbm_indication.py tests/test_gbm_registry.py tests/test_gbm_discovery.py tests/test_gbm_experiment.py -q
python -c "from danon.gbm.discovery import target_registry_summary; print(target_registry_summary())"
python -c "from danon.gbm.experiment import load_experimental_results, promotion_summary; print(promotion_summary(load_experimental_results()))"
python scripts/check_no_actuator_boundary.py
```

The tests must show that a passed dependency gate on expression-only evidence is
refused, that a failed gate rejects, that an unassessed gate holds, that a fully
supported candidate advances only to experimental validation, and that no record
can claim clinical actionability.

## 12. References

- SNO/EANO consensus review, Neuro-Oncology 2025, doi:10.1093/neuonc/noaf177.
- Glioblastoma as a dynamic tumor ecosystem, Experimental Hematology & Oncology
  2026, doi:10.1186/s40164-026-00854-5.
- Overcoming biological and delivery barriers, Science Translational Medicine
  2026, doi:10.1126/scitranslmed.aeg8772.
- From target discovery to spatial delivery, Pharmaceutics 2026,
  doi:10.3390/pharmaceutics18101299.
- GlioTrace, Nature Communications 2026, doi:10.1038/s41467-026-78908-9,
  PMID 42971997. The integration audit is `GLIOTRACE_INTEGRATION_AUDIT.md`.

Citations are recorded, not re-verified in this tree.
