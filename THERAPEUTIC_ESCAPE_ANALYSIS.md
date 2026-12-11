# Therapeutic escape analysis

**Status:** specification. Escape mechanisms are named; none is measured in this tree.
**Scope:** adult-type glioblastoma, IDH-wildtype.
**Promotion status:** `DO NOT PROMOTE`. This document defines how escape is
tested. It does not contain an escape result or a treatment strategy.

## 1. The question

A treatment can shrink a tumour and still fail. The cells that survive can
regrow the tumour. The discovery engine asks: after the intervention, can the
remaining malignant cells restore the disease, and by which route?

A kill percentage does not answer this question. A model that kills most cells
and leaves a small population able to regenerate the tumour has not shown
escape prevention. It has shown a smaller starting population.

## 2. Why a kill percentage is not enough

Cell counts mix several different outcomes:

- **True extinction:** no malignant cell remains that can regrow the tumour.
- **Undetectable disease:** the assay cannot see residual cells, but they exist.
- **Residual viable disease:** the assay sees surviving cells, and they can grow.

Only the first is extinction. The second is a detection limit. The third is
treatment failure. A low signal from a liquid biopsy is a detection result, not
proof of eradication. Regrowth separates these outcomes: take the cells that
remain after treatment, put them in a permissive environment, and measure
whether a tumour forms again.

## 3. Escape taxonomy

| Mechanism | What changes | How to measure it | Falsifier |
| --- | --- | --- | --- |
| Genetic resistance | A mutation or copy-number change lowers target dependence | Sequencing before and after treatment; clonal fitness assay | No resistance variant is enriched in survivors |
| Epigenetic or transcriptional | Target expression or state changes without a DNA change | RNA and chromatin assays before and after treatment | Target expression and state are unchanged in survivors |
| Antigen loss | The epitope or antigen is absent from survivors | Protein and single-cell expression in residual tumour | Survivors express the antigen at the pretreatment level |
| Lineage plasticity | Cells switch to a state that does not need the target | State markers and lineage tracing | Survivors stay in the target-dependent state |
| Pathway rewiring | A parallel pathway restores the survival signal | Phospho-protein and pathway perturbation assays | No bypass pathway is active in survivors |
| Spatial sanctuary | Drug does not reach a region | Spatial drug measurement with imaging or mass spectrometry | Exposure is uniform across tumour regions |
| Immune evasion | Effector cells are excluded or suppressed | Immune profiling in tumour and margin | Immune activity is preserved in survivors |
| Microenvironment support | Non-malignant cells sustain survivors | Co-culture and depletion experiments | Removing support does not change survival |

## 4. Regrowth assay

The regrowth assay is the central escape experiment. The design is fixed before
the treatment is tested.

1. Treat the patient-derived model with the candidate modality.
2. Measure the immediate effect: death, growth arrest, and target engagement.
3. Remove the treatment and collect the surviving cells.
4. Count the survivors and test whether they still express the target.
5. Re-plate the survivors in a permissive environment.
6. Measure whether they form a tumour or a colony again.
7. Repeat with an independent model and an independent replicate.

Minimum controls: untreated cells carried through the same handling; vehicle
control; non-targeting perturbation control; normal cell control; and a
target-negative control when one exists. Use at least two independent
patient-derived models and three biological replicates per condition. Report
the number of survivors tested, not only the number that regrew.

## 5. How escape maps to the six gates

In `danon/gbm/discovery.py`, escape is the `resistance_escape` gate.

- `not_assessed`: no regrowth or resistance experiment exists.
- `failed`: survivors regrow the tumour, or a bypass pathway is active.
- `passed`: a functional experiment or a clinical trial supports the claim that
  escape was tested and blocked, and at least one escape mechanism is named and
  tested.

A `passed` escape gate needs evidence of kind `functional_experiment` or
`clinical_trial`. A list of possible mechanisms is not evidence. The loader
refuses a passed gate that has no such evidence. The engine also refuses a
candidate whose escape gate passes while `escape_mechanisms` is empty.

Each candidate in `GBM_TARGET_EVIDENCE_REGISTRY.json` names its escape routes.
Every `resistance_escape` gate is currently `not_assessed`.

## 6. Combinations are not automatically better

A combination can add toxicity, cost, and complexity without blocking escape.
Before a combination is tested, each component needs its own dependency and
delivery evidence, and the combination needs its own escape experiment. Reasons
a combination can fail:

- **Shared escape route.** Both agents act on the same pathway, so one resistance
  event defeats both.
- **Pre-existing resistance.** A subpopulation is already resistant before the
  second agent is added.
- **Overlapping toxicity.** Two agents damage the same normal tissue.
- **Delivery mismatch.** One agent reaches the tumour and the other does not.
- **Antagonism.** One agent changes the state of the cell so the other is less
  effective.

The platform does not design treatment combinations and does not select a
regimen. A combination is a research hypothesis that needs the same six gates as
a single agent.

## 7. Spatial escape

A tumour region can act as a sanctuary. The drug may reach the enhancing tumour
and not the infiltrating margin, or the reverse. Spatial escape is measured with
tissue-level drug concentration, not with a plasma level.

The `spatial_coverage` gate requires evidence of kind `delivery_measurement` or
`in_tree_measured`. A plasma concentration is not a tumour concentration. A
radiological response is not evidence of whole-tumour exposure.

## 8. Current state in this tree

No escape experiment exists here. The glioblastoma engine has two aggregate
populations; it has no clone identity and no immune or vascular cells. A
simulated regrowth in that engine is a model output, not an experimental escape
result. The registry lists escape mechanisms from the published literature.
Those lists guide the experiment design; they do not change a gate status.

## 9. Promotion rule

A candidate is not advanced if surviving cells regenerate the tumour. That is a
failed escape gate, and the decision is `rejected`. A candidate is not advanced
on a kill percentage alone. It needs the regrowth assay, the named escape
mechanisms, the controls, and an independent replicate. Even then, advancement
means `advance_to_experimental_validation`; it does not mean clinical use.

## 10. References

- SNO/EANO consensus review 2025, doi:10.1093/neuonc/noaf177.
- Glioblastoma as a dynamic tumor ecosystem, 2026,
  doi:10.1186/s40164-026-00854-5.
- Science Translational Medicine 2026, doi:10.1126/scitranslmed.aeg8772.
- Pharmaceutics 2026, doi:10.3390/pharmaceutics18101299.

These sources are cited, not re-verified in this tree.
