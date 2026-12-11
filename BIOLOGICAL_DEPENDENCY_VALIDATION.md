# Biological dependency validation

**Status:** specification. No functional dependency experiment exists in this tree.
**Scope:** adult-type glioblastoma, IDH-wildtype.
**Promotion status:** `DO NOT PROMOTE`. Defines how a dependency claim is
tested; contains no dependency result.

## 1. The question

A target is not a target because it is present. The engine asks: do the
malignant cells that must be eliminated need this mechanism to survive or
regrow the tumour? Three statements are often mixed:

- **Association:** the target is more abundant in tumour than in normal tissue.
- **Correlation:** target abundance tracks a clinical feature or an outcome.
- **Dependency:** disabling the mechanism reduces survival or regrowth more than it harms relevant normal cells.

Only the third statement supports the `biological_dependency` gate. The gate
cannot pass on expression, amplification, or a published correlation. In
`danon/gbm/discovery.py`, the gate requires evidence of kind
`functional_experiment`; the loader refuses a `passed` gate without it.

## 2. Evidence hierarchy

Record each claim at the highest level it reaches, not the level the authors
hope for.

| Level | Evidence | What it can show | What it cannot show |
| --- | --- | --- | --- |
| 1 | Expression or amplification | The target is present in some cells | That the cells need it |
| 2 | Spatial correlation | The target is near a feature of interest | Causation |
| 3 | Perturbation in a model | Loss of the target changes a phenotype | That the effect is on-target and not toxic in general |
| 4 | Rescue | Re-expression restores the phenotype | That the mechanism works in patients |
| 5 | Patient-derived functional dependence | Primary tumour cells need the target | That normal brain is spared |
| 6 | Independent replication | A second laboratory or model set reproduces the result | Clinical benefit |

Level 3 without rescue is weak; level 5 without replication stays local. No
level is a treatment effect.

## 3. Required experiments

Each claim names the experiment, model, control, and readout before the
experiment starts.

| Experiment | Purpose | Minimum control |
| --- | --- | --- |
| CRISPR knockout | Permanent loss of function | Non-targeting guide RNA in the same model |
| RNAi knockdown | Partial and reversible loss | Scrambled sequence |
| Degron or inducible system | Time-controlled loss | Uninduced isogenic line |
| ORF or cDNA rescue | Tests on-target specificity | Empty vector |
| Base editing | Tests a specific residue or codon | Editing-inactive enzyme |

The readout separates death from growth arrest. A viability assay cannot. Report
colony formation, population doubling, and an apoptosis marker together.

## 4. Controls that a result needs

- **Non-targeting control** in the same cell model and the same experiment.
- **Isogenic line** with and without the alteration for a mutation or copy-number target.
- **Normal brain cells.** Adult astrocytes or neural progenitors; selectivity is
  part of dependency.
- **Multiple models.** At least two independent patient-derived models.
- **Proliferation versus death.** Report both. A slower cycle is not death.
- **Off-target check.** At least two independent guides or hairpins per phenotype.

## 5. Dependency is not drug sensitivity

A drug can kill for reasons unrelated to the target. A cell can depend on a
target yet resist the drug through poor delivery, efflux, or partial engagement.

Record these as separate fields:

- **Dependency:** the functional result from perturbation.
- **Drug sensitivity:** the response to a molecule in a specific model.
- **Exposure:** the concentration reached at the target for the time needed.

A candidate that is sensitive but not dependent is not target-led. A candidate
that is dependent but not reachable is a delivery problem.

## 6. How a result is recorded

Every dependency record in `GBM_TARGET_EVIDENCE_REGISTRY.json` carries:

- the gate status: `passed`, `failed`, or `not_assessed`;
- a rationale naming the model and readout, with typed evidence references;
- a falsifier written before the assessment.

A `passed` gate needs one functional experiment; a `failed` gate needs a
contradicting result. `not_assessed` is the honest default.

## 7. Current state in this tree

The registry holds ten candidates, and every `biological_dependency` gate is
`not_assessed`. This tree has no CRISPR, RNAi, degron, rescue, or patient-derived
functional experiment. Published sources describe biology or delivery failures;
they do not replace an in-tree experiment.

## 8. Failure modes

| Failure mode | What it looks like | Control that catches it |
| --- | --- | --- |
| Off-target effect | Two guides give different phenotypes | Multiple guides or hairpins |
| General toxicity | Normal cells die at the same rate | Normal brain and isogenic cells |
| Clonal artefact | One cell line drives the result | Multiple patient-derived models |
| Compensatory adaptation | Pathway reactivates after loss | Time course and pathway readout |
| Expression without requirement | High target, no phenotype on loss | Perturbation, not correlation |
| Selection artefact | Edited cells were already resistant | Early and late readouts, rescue |

## 9. What passes and what does not

| Claim | Passes dependency gate? |
| --- | --- |
| Target mRNA is higher in tumour than in normal brain | No |
| Target protein correlates with poor survival | No |
| CRISPR knockout reduces colony formation in two patient-derived models | Yes, if controls and rescue support it |
| RNAi reduces viability in one cell line | No, not until replicated and controlled |
| Drug kills cells that express the target | No; this is drug sensitivity |
| Knockout kills tumour cells but also normal astrocytes | No; selectivity is missing |

## 10. Falsifiers and stopping rules

Each claim needs a result that would end it:

- Knockout does not reduce viability or clonogenicity against a control.
- The phenotype disappears when the target is re-expressed.
- Normal brain cells show the same loss of viability as tumour cells.
- A second independent model does not reproduce the result.

An observed falsifier makes the gate `failed`; the candidate is rejected, not
re-labelled.

## 11. References

- SNO/EANO consensus review 2025, doi:10.1093/neuonc/noaf177.
- Glioblastoma as a dynamic tumor ecosystem, 2026, doi:10.1186/s40164-026-00854-5.
- Science Translational Medicine 2026, doi:10.1126/scitranslmed.aeg8772.
- Pharmaceutics 2026, doi:10.3390/pharmaceutics18101299.

Cited, not re-verified here; none supplies the in-tree functional experiment the
gate requires.
