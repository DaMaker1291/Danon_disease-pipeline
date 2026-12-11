# Project Danon GBM research roadmap

**Status as of 2026-12-11.** Research engine, not a clinical product.
**Promotion status:** `DO NOT PROMOTE`.
**Clinical benefit:** `UNKNOWN`.

Project Danon is now a glioblastoma-specific therapeutic discovery platform. The
general cancer simulator and the vector-design layer remain in the repository,
but they are not the routed research programme. This roadmap states what exists,
what is only a specification, and what is absent.

## 1. Mission and the 80% statement

The mission is to discover and test interventions that could improve durable
remission and long-term survival in adult-type glioblastoma, IDH-wildtype.

An 80% seven-year overall survival rate is a long-term research aspiration. It is
not a model target, a promise, or an established possibility. Current evidence
does not support that claim. No survival curve, inclusion rule, censoring rule,
or parameter may be tuned to produce a fixed percentage. Only independently
observed patient outcomes can establish whether an intervention improves
long-term survival.

## 2. Phase 0: engineering and scientific integrity

The existing audit findings were reviewed before new GBM work. Their live status:

| Finding | Status | Evidence in this tree |
| --- | --- | --- |
| Missing SciPy API dependency | Resolved | `scipy>=1.11.0` in `requirements.txt`, `requirements-api.txt`, `pyproject.toml`; `scipy==1.17.1` in `requirements-api.lock`; clean-install verifier in `scripts/verify_api_install.py`; `DEPENDENCY_AUDIT.md` |
| Synthetic-seed versus independent-patient terminology | Contained | New GBM code uses `case` for a patient record and `replicate` for a simulation run. Existing documents are not relabelled wholesale; a terminology sweep remains a documentation task. |
| Live claims audit versus published artifacts | Passing at the last recorded baseline | 74 claims; `scripts/check_claims_artifact.py`; the new GBM files do not add or edit a claim. |
| Reproducible version-controlled baseline | Present, uncommitted | The repository has git history and locked artifacts. This phase changed files without a commit; a commit is a separate user decision. |
| Outstanding test suite | Extended | 147 GBM tests pass; the existing suites are run as named CI stages. |
| Python and clean API installation CI | Present | Three workflows under `.github/workflows/`; the release-integrity workflow includes a clean API install job. |
| Authentication, rate limiting, upload-size vulnerabilities | Remediated for the local-first API | `SECURITY_REMEDIATION_REPORT.md`: bearer token for non-loopback, allowlist CORS, 120 requests/60 s, bounded jobs, chunked upload caps; `tests/test_api_security.py` 7/7. |
| Locked benchmark artifacts and hashes | Present | `LOCKED_ARTIFACTS.sha256` pins three artifacts; the eradication benchmark is also hashed beside itself. |

Phase 0 is a precondition, not a result. Passing it does not validate a model.

## 3. Phase 1: the exact disease

| Deliverable | Status | Where |
| --- | --- | --- |
| Indication specification | Written and executable | `GBM_INDICATION_SPEC.md`, `danon/gbm/indication.py` |
| Clinical data dictionary | Written | `GBM_CLINICAL_DATA_DICTIONARY.md` |
| Molecular classification | Written | `GBM_MOLECULAR_CLASSIFICATION.md` |
| Newly diagnosed versus recurrent separation | Enforced | `admit_cohort` refuses a mixed setting |
| MGMT, age, performance-status strata | Enforced or specified | `MgmtStatus`, age band, ECOG in the admission record |
| IDH-mutant grade 4 and paediatric entities excluded | Enforced | `Histology`, `IdhStatus` refusals |

Phase 1 is complete as a specification and a boundary. It is not a validated
classifier: admission does not confirm a diagnosis.

## 4. Phase 2 to 12: honest status

| Phase | What it requires | Current status |
| --- | --- | --- |
| 2. GBM data platform | Verified interfaces to GLASS, Ivy GAP, GDC/TCGA, CPTAC, single-cell, spatial, clinical cohorts; provenance and licensing | Partial. TCGA-GBM clinical data, GLASS paired molecular records, BraTS/UPENN imaging, cBioPortal cache and GDSC are present. Ivy GAP and CPTAC are not in this tree. No licensed real imaging cohort with expert masks: census 0. |
| 3. Clone-resolved evolution | Genetic clones, ancestry, acquired mutations, copy-number and ecDNA, epigenetic plasticity, stem-like states, selection | Specification only. The production engine is a two-population S/R density model with no clone identity. See `CLONE_RESOLVED_MODEL_SPEC.md`, `CLONE_EVENT_SCHEMA.md`, `AGGREGATE_CONSERVATION_PROTOCOL.md`, `CLONE_VALIDATION_PLAN.md`. |
| 4. Three-dimensional brain model | Core, margin, perivascular, hypoxic, necrotic, ECM, endothelial, astrocyte, microglia, macrophage, T cell, neural interactions | Partial. A 3D voxel diffusion model exists; it has no immune, vascular, ECM, or neural cell types. |
| 5. BBB and pharmacology | Plasma PK, barrier transport, efflux, spatial exposure, target engagement, PD, radiotherapy, toxicity | Partial. Temozolomide one-compartment PK is label-anchored; PD is assumed; there is no measured brain concentration, no efflux model, and no radiotherapy term. |
| 6. Resistance and immune evolution | Pre-existing clones, therapy-induced alterations, MMR, MGMT, EGFR, PI3K/AKT, damage repair, hypoxia, immune evasion, antigen loss, exhaustion, myeloid suppression, state transitions | Partial as a registry (`GBM_RESISTANCE_REGISTRY.json`); model mechanisms are absent. The registry separates established biology from preclinical hypotheses. |
| 7. Imaging and RANO 2.0 | MRI segmentation, volumes, pseudoprogression, radiation necrosis, steroids, longitudinal uncertainty | Specification only. A NIfTI reader and mask validation exist; no RANO classifier exists. |
| 8. Therapeutic discovery | Evidence-based strategy evaluation; hypothesis registry with rationale, evidence, resistance, delivery limits, uncertainty, required experiments | Partial. The resistance registry and the six-gate discovery engine are executable. The target registry holds 10 target-modality candidates; none advances because the functional and delivery measurements do not exist. No autonomous combination or dosing engine. |
| 9. Causal treatment effects | Target-trial specification, confounding, censoring, switching, positivity, negative controls | A causal benchmark exists on synthetic data; no patient-level treatment-effect estimate exists. |
| 10. Experimental validation | Organoids, slices, co-cultures, barrier models, blinded prediction lock | Plan plus an executable lock and measured-results layer. No experimental partner, sample, or assay is present. |
| 11. Survival modelling | OS from diagnosis, 12/24/36/60/84 months, censoring, intervals, calibration, strata | Partial. A TCGA-GBM Cox model and Kaplan-Meier reconstruction exist; they are prognostic, not a treatment-effect model, and no 7-year follow-up is available. |
| 12. Clinical validation | Independent retrospective, prospective silent prediction, biological validation, feasibility, impact trial, replication | Absent. No ethics approval, sponsor, or clinical collaborator is recorded. |

## 5. What is genuinely new in this increment

1. **An executable indication boundary.** `danon/gbm/indication.py` admits adult
   IDH-wildtype glioblastoma and refuses IDH-mutant grade 4 astrocytoma,
   H3 K27M midline glioma, paediatric high-grade glioma, unassessed IDH, and
   mixed newly diagnosed/recurrent cohorts. 37 tests.
2. **An evidence-ranked registry.** `GBM_RESISTANCE_REGISTRY.json` with 20
   entries across six tiers, each with a falsifier, a required experiment, a
   prediction, a delivery limit, and an uncertainty label. The rank is the tier
   label, not a numeric score; most sources are cited in prose, not by DOI or
   PMID. The loader refuses a clinically actionable entry, a regimen key, a
   missing falsifier, a duplicate id, and an in-tree artifact that does not
   exist. 18 tests.
3. **The specification set.** The GBM documents named in the delivery list, with
   honest status labels and links to the existing deeper specifications.
4. **A six-gate discovery engine.** `danon/gbm/discovery.py` assesses a target
   and a modality together: biological dependency, clonal coverage, spatial
   coverage, target engagement, resistance escape, and safety. A gate is passed,
   failed, or not assessed; there is no score. Expression cannot pass the
   dependency gate. `GBM_TARGET_EVIDENCE_REGISTRY.json` holds 10 candidates:
   9 are held for missing evidence and 1 is rejected by a failed delivery gate.
   No candidate advances. The JSON Schema of record is
   `DELIVERY_ADJUSTED_TARGETABILITY_SCHEMA.json`. 31 tests.
5. **A prediction-locked experimental evidence layer.** `danon/gbm/experiment.py`
   freezes a hypothesis and failure criterion into a SHA-256 lock, accepts only
   measured results, and applies a five-level evidence ladder. The maximum
   promotion is `validated_preclinical_vulnerability`; no laboratory input can
   reach `clinically_evaluated`. `danon/gbm/gliotrace.py` adapts exported
   GlioTrace track tables to invasion and state-transition records. The shipped
   results file is empty. The first plan is `FIRST_GBM_EXPERIMENT_PLAN.md`, with
   a locked prediction at `experiments/prediction_locks/cdk4_6_dependency_exp1.json`.
   61 tests.

What is not new: no simulator, no patient cohort, no efficacy result, no
survival improvement, and no clinical recommendation.

## 6. Milestones and required proof

| Milestone | Required proof | Current status |
| --- | --- | --- |
| 1. GBM understanding | Reconstruct and validate tumour composition and regional heterogeneity | Not met. The engine has two aggregate populations; the registry is a list, not a reconstruction. |
| 2. Resistance prediction | Predict independently observed resistance or recurrence mechanisms | Not met. The recorded grid predicts its own model; no patient-level resistance prediction is validated. |
| 3. Biological discovery | Validate a predicted mechanism in patient-derived models | Not met. A locked experiment plan exists; no partner, sample, or assay. |
| 4. Therapeutic discovery | Show experimentally that an intervention changes tumour biology without unacceptable harm | Not met. No intervention has been tested here. |
| 5. Clinical benefit | Show improved overall survival in prospective comparative studies | Not met. No prospective study exists. |

Model accuracy is not the endpoint. Patient survival and quality of life are.

## 7. Next 30 days

**Week 1: foundation.** Re-run the claims gate, the no-actuator boundary, the
clean API install, and the new GBM tests. Record the results in one baseline
file or commit (the commit is a user decision). Do not change a locked artifact.

**Week 2: data.** Build the molecularly defined cohort specification against
GLASS, GDC/TCGA, and any accessible Ivy GAP or CPTAC release. Record licence,
missingness, and assay coverage. Do not download controlled data without a data
use agreement. The current census is 0 licensed real slices with expert masks.

**Week 3: model specification.** Write the clone-resolved, spatial, and BBB
specifications as testable contracts. For each mechanism, name the experiment
that could falsify it. Add no parameter without a provenance tier.

**Week 4: external validation path.** Prepare a collaboration proposal for one
neuro-oncology group: the question, the data required, the blinded prediction
lock, the negative controls, and the stopping rule. A collaboration is not a
result.

## 8. What this programme will not do

- It will not author a regimen, dose, or patient-specific combination.
- It will not control a device or write to a clinical system.
- It will not present a simulation as a patient result.
- It will not tune a survival model to 80%.
- It will not pool IDH-mutant grade 4 astrocytoma or paediatric glioma with GBM.
- It will not treat a registry hypothesis as an approved therapy.

## 9. Checks to run

```bash
python -m pytest tests/test_gbm_indication.py tests/test_gbm_registry.py tests/test_gbm_discovery.py tests/test_gbm_experiment.py -q
python -c "from danon.gbm.registry import registry_summary; print(registry_summary())"
python -c "from danon.gbm.discovery import target_registry_summary; print(target_registry_summary())"
python -c "from danon.gbm.experiment import load_experimental_results, promotion_summary; print(promotion_summary(load_experimental_results()))"
python scripts/check_claims_artifact.py
python scripts/check_no_actuator_boundary.py
```

If this research is motivated by a person with glioblastoma, this platform must
not delay or replace a specialist neuro-oncology team's decisions or access to
established clinical trials.
