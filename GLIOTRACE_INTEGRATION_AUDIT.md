# GlioTrace integration audit

**Status:** audit complete. Adapter built. GlioTrace is not installed in this
tree, no example data were downloaded, and no real GlioTrace output has been
processed.
**Date of audit:** 2026-12-11.
**Decision:** integrate GlioTrace as an exploratory invasion-measurement layer.
Do not use it for a dependency gate, a delivery gate, or a clinical claim.

## 1. What was verified

| Item | Verified fact |
| --- | --- |
| Paper | Mangukiya HB, Skeppås M, Lasses Armatowski A, and others. "Reconstructing the single-cell spatiotemporal dynamics of glioblastoma invasion." *Nature Communications* 17, 11245 (2026). |
| DOI | `10.1038/s41467-026-78908-9` |
| Publication date | 2026-11-02 |
| PMID / PMCID | 42971997 / PMC13728213 |
| Code repository | `https://github.com/Gliomethods/GlioTrace` |
| Licence | Apache-2.0 |
| Repository state at audit | Default branch `main`, 80 commits, tree `b8a18c3`, created 2026-02-06 |
| Example data | `https://huggingface.co/datasets/shipsauce/gliotrace_example_data` |
| Language and runtime | Python 3.11 to 3.13 |
| Main dependencies | `torch`, `opencv-python`, `scikit-image`, `scikit-learn`, `scipy`, `tifffile`, `imageio`, `pandas`, `joblib` |
| Model weights in the repository | About 78 MB across three `.pth` files |
| Documented demo runtime | About 3.5 hours on a 16 GB M2 Mac |
| Imaging | Whole-specimen confocal time-lapse of patient-derived glioma cell culture xenograft (PDCX) brain slices, up to six days, at intervals of no more than two hours. A university press release says up to five days; the README says up to six. The difference is not resolved here. |
| Models in the paper | Six patient-derived models from the HGCC collection |
| Analysis | Cell detection, tracking, CNN morphology classification, covariate Hidden Markov model of state transitions, treatment-effect summaries |

The paper, the repository, and the example dataset exist. The audit did not
reproduce the paper and did not install the package.

## 2. What GlioTrace measures

GlioTrace does not measure a patient. It measures cells in a living slice of a
mouse brain that was engrafted with a patient-derived tumour and then removed
from the animal.

The pipeline has four parts:

1. **Stabilisation and preprocessing.** Registers drift and prepares the image
   stack.
2. **Detection and tracking.** Detects candidate cells, links them across time
   with a Kalman filter, and joins fragmented tracks.
3. **Morphology classification.** A CNN assigns a morphology class to each
   detected cell at each time point.
4. **State-transition modelling.** A covariate Hidden Markov model estimates how
   cells move between morphology states, with local features such as vascular
   distance and treatment as covariates.

The paper reports that invasion plasticity is patient-specific, spatially
organised, and modulated by vascular proximity and microglial interaction. It
reports that standard-of-care treatment enriched a highly motile, branching
state. These are model-level findings from six models. They are not clinical
predictions.

## 3. Installation assessment

| Requirement | Assessment |
| --- | --- |
| Operating system | Linux, Windows and macOS are claimed; the repository says it was tested on macOS. Windows is claimed but not demonstrated in the README. |
| Python | 3.11 to 3.13. This project requires 3.11 or later, so the range is compatible. |
| Package installation | `pip install .` in a virtual environment. A virtual environment is recommended because the dependency versions can conflict with an existing environment. |
| Disk | The repository plus about 78 MB of weights plus the example data. The example data size is not stated in the README. |
| Memory | A 16 GB machine completed the demo in about 3.5 hours. Less memory is not documented. |
| GPU | Not required by the README. The demo machine is an M2 Mac. No CPU timing is published. |
| Conflict risk | `torch`, `opencv-python`, `numpy>=2.0`, and `scikit-image` can conflict with this project's research extras. Install in an isolated environment. |

**Installation was not performed.** The audit did not download the weights or
the example data, and it did not run the pipeline. This is a paper-and-code
review, not a reproduction.

## 4. Data compatibility

| Danon need | GlioTrace provides | Status |
| --- | --- | --- |
| Per-cell position over time | Track table with cell identity, time, position, speed, and morphology | Compatible through an adapter. |
| Morphology state | CNN class per cell per time point | Compatible, with a version check. |
| State transitions | HMM transition probabilities and observed transitions | Partly compatible. The adapter uses observed transitions, not the fitted HMM parameters. |
| Treatment contrast | Control and treated metadata | Compatible. |
| Donor-level measurement | One model per donor/slice set | Compatible after aggregation, with at least two datasets per arm. |
| Genetic clone identity | None | Not available. Never inferred from morphology. |
| Human brain delivery | None | Not available. The slice is ex vivo and mouse-hosted. |
| Human immune context | None | Not available. The xenograft host is immunodeficient. |
| Clinical outcome | None | Not available. |

### 4.1 Input format

The repository example uses `.npz` image stacks and a metadata table with
`experiment_id`, `delta_t`, `set`, `perturbation`, `dose`, and `unit`. The
default channels are green for tumour cells and red for vasculature.

The Danon adapter does not read images and does not import GlioTrace metadata.
It reads a CSV export of the per-cell track table. This keeps the heavy imaging
stack out of the research repository and keeps the measurement boundary clear.

### 4.2 Output format

The tracking function returns a track-wise `pandas.DataFrame` with positions,
track identifiers, time indices, and per-frame properties, plus an embedding
table. The exact columns are produced by `build_track_dataframes`; the adapter
requires only `cellID`, `time`, and `state_label`, and accepts optional `speed`,
`exp`, `roi`, `track_id`, `x`, and `y`. When `exp` and `roi` are present, the
adapter includes them in the cell identity.

The morphology network emits six score columns in the repository:
`Branching`, `Diffuse translocation`, `Crowded`, `Locomotion`,
`Perivascular translocation`, and `Round`.

**Unresolved discrepancy:** the paper abstract describes five morphological
classes (four migration behaviours and one low-motility phenotype). The
repository lists six labels: the four behaviours, `Round`, and `Crowded`. The
audit does not resolve where `Crowded` belongs. The adapter accepts the six
labels as emitted, excludes `Crowded` from the migration fraction, and reports
`unresolved_fraction` separately. It never assigns `Crowded` to a behaviour. A
future GlioTrace release that changes the label set must be handled as a version
change, not silently mapped.

## 5. Adapter

`danon/gbm/gliotrace.py` is the integration boundary.

### 5.1 What it does

- Reads a CSV track table with `cellID`, `time`, `state_label`.
- Checks that every state label is one of the six emitted labels.
- Computes state fractions and the fraction of observations in one of four
  named migration behaviours. `Crowded` is excluded and reported separately;
  `Round` is the low-motility class. This is a descriptive invasion proxy, not
  a distance or a speed.
- Computes the Shannon entropy of observed state transitions in bits.
- Includes `exp` and `roi` in the cell identity when those columns are present,
  so a multi-run export cannot merge cells with the same `cellID`.
- Aggregates at the donor and condition level.
- Requires at least two datasets per donor per condition. One movie is not a
  replicate.
- Emits `invasion` and `state_transition` records for
  `GBM_EXPERIMENTAL_RESULTS_SCHEMA.json`.
- Requires an experiment identifier, a prediction-lock digest, a timestamp, a
  blinding flag, and an independent-site flag.

### 5.2 What it refuses

- An unknown morphology label.
- Fewer than ten tracked cells.
- Fewer than two time points.
- Fewer than two datasets per donor per condition.
- Pooling across models or donors.
- A clone identity, a genotype, or a lineage call.
- A clinical prediction, a dose, a regimen, or a treatment recommendation.
- A result without a stored prediction lock for the same candidate.

### 5.3 Why the adapter is justified

The paper's output is a per-cell table. Danon's evidence layer needs
donor-level measurements with a control, a replicate count, a timestamp, and a
lock. The adapter is the smallest bridge between those two formats. It does not
reimplement tracking, classification, or the HMM.

### 5.4 What the adapter does not do

- It does not use the fitted HMM transition matrix. It uses empirical transition
  counts. A future adapter can consume the HMM output if that output is
  exported in a documented table.
- It does not calibrate pixels to micrometres. Speed is reported only if the
  source table already carries a calibrated `speed` column.
- It does not correct for track length or selection bias.
- It does not validate the CNN classifier.

## 6. Independent validation limits

| Limit | Consequence |
| --- | --- |
| Six patient-derived models | Model-specific findings cannot establish a population-level or clinical claim. |
| One research group | No independent replication in this tree. |
| Mouse-hosted xenograft | The host is immunodeficient; human adaptive immunity is absent. |
| Ex vivo slice | No blood-brain barrier, no systemic pharmacokinetics, no human whole-brain context. |
| Short culture window | Up to six days; slower invasion and late adaptation are not observed. |
| Morphology classifier | A morphology class is not a genetic clone, a cell state defined by transcriptome, or a lineage. |
| HMM covariates | Transition estimates are conditional on the fitted features and the model specification. |
| Treatment metadata | A phenotype change is not a survival benefit and not a clinical response. |
| No clinical outcomes | The method cannot predict patient survival, response, or benefit. |
| Label-set discrepancy | Five classes in the paper versus six labels in the code is unresolved. |
| No human exposure | The slice cannot establish that a drug reaches infiltrating tumour in a patient. |

The Uppsala University press release states that GlioTrace is a research method
and that further studies are needed before it could guide treatment decisions.
That statement is consistent with this audit.

## 7. Integration decision

| Question | Decision |
| --- | --- |
| Use GlioTrace for the first dependency experiment? | No. The first experiment is a controlled perturbation with a proximal molecular readout. |
| Use GlioTrace as an exploratory invasion sub-study? | Yes, after a separate prediction lock. |
| Use a morphology state as a clone? | No, never. |
| Use GlioTrace to pass the delivery gate? | No. It has no human brain exposure measurement. |
| Use GlioTrace to support a clinical claim? | No. It has no clinical outcome. |
| Install it now? | No. There is no real dataset to process. Install in an isolated environment when a partner provides an export. |

## 8. Validation steps before the adapter is trusted

1. Install GlioTrace in an isolated environment from a pinned commit.
2. Run the example dataset and record runtime, memory, and any failure.
3. Export the track table and confirm the required columns.
4. Compare the adapter's state fractions and transition entropy with
   GlioTrace's own summary on the same table.
5. Manually annotate a random sample of cells and report agreement with the CNN
   labels.
6. Confirm that the label set matches the adapter. If it does not, version the
   adapter; do not remap silently.
7. Process a second dataset from a different laboratory or model collection.
8. Record every discrepancy, including failed runs.

Steps 1 to 8 are not done. The adapter is tested only on a synthetic fixture
that mimics the documented columns.

## 9. What this integration adds and does not add

**Adds:** a way to record measured invasion and morphology-transition behaviour
from living tumour tissue, with donor-level aggregation and a lock.

**Does not add:** a cure, a clinical predictor, a delivery measurement, a clone
call, an immune-competent model, a patient result, or evidence of efficacy.

The six-gate engine's spatial-coverage gate remains `not_assessed` for every
candidate. GlioTrace does not change that.
