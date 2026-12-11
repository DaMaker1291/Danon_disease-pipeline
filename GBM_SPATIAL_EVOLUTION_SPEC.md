# GBM spatial evolution specification

**Status:** specification. The current engine has a 3D voxel diffusion model but
none of the cell types, regions, or validation below.
**Decision:** `DO NOT PROMOTE`.

## 1. What the spatial model must answer

A spatial model is useful only if it changes a decision. The questions are:

1. Which regions retain viable tumour cells after a treatment that clears the
   enhancing core?
2. Does a drug reach those regions at an effective concentration?
3. Does a regional environment select a resistant clone or a surviving state?
4. Does a proposed intervention change regional control without damaging
   healthy brain tissue?

A model that cannot answer one of these is a visualization, not a spatial model.

## 2. Regions and cell types

| Region | Defining feature | Why it matters |
| --- | --- | --- |
| Tumour core | Enhancing mass, high cellularity | Most imaging-visible disease; not the whole tumour. |
| Enhancing rim | Contrast enhancement boundary | Resection and radiotherapy target. |
| Infiltrative margin | Tumour cells beyond enhancement | The usual reason local therapy fails. |
| Perivascular niche | Adjacent to vessels | Survival signals and a route for invasion. |
| Hypoxic region | Low oxygen | State selection and reduced drug effect. |
| Necrotic region | Dead tissue | Barrier to delivery; imaging confounder. |
| White-matter tract | Myelinated fibre bundle | Preferred invasion route. |
| Cortex | Grey matter | Functional tissue that must be spared. |

| Cell type | Role | Current engine |
| --- | --- | --- |
| Tumour cell in state s | Proliferation, death, migration, treatment response | Only S/R aggregate |
| Endothelial cell | Vessel wall, barrier, perfusion | Absent |
| Astrocyte | Homeostatic and reactive interaction | Absent |
| Microglia / macrophage | Immune suppression and phagocytosis | Absent |
| T cell | Antigen-specific killing and exhaustion | Absent |
| Neural cell | Activity-dependent signalling | Absent |
| Fibroblast / ECM | Matrix barrier and stiffness | Absent |

## 3. State variables

For each voxel and day, the model records:

- tumour density by clone and state, with a unit (cells per mm3 or fraction of
  carrying capacity);
- oxygen tension or a declared hypoxia proxy;
- vessel density and perfusion;
- extracellular matrix density;
- immune cell density by type and activation state;
- drug concentration in extracellular and intracellular compartments;
- radiation dose deposition, if radiotherapy is modelled;
- a region label and a tissue-class label.

A field that is not measured or modelled is `NOT_REPRESENTED`, not zero.

## 4. Processes

| Process | Form | Constraint |
| --- | --- | --- |
| Proliferation | logistic or resource-limited growth by state | Carrying capacity is declared per region. |
| Death | baseline plus treatment-induced | No negative density. |
| Mutation | birth-linked event with a declared rate | Event is recorded in the ledger. |
| State transition | reversible rate matrix | Conserves cell number. |
| Migration | diffusion plus haptotaxis along white matter | Conserves mass up to boundary flux. |
| Competition | Lotka-Volterra or resource competition | Coefficients declared, not hidden. |
| Immune killing | contact-dependent kill with exhaustion | Requires an immune cell type and a target. |
| Drug kill | exposure-dependent kill law | Requires a measured or declared exposure. |
| Radiotherapy | dose-dependent DNA damage and repair | Not currently modelled. |

Each process has a parameter with a provenance tier. A process with no measured
parameter is a sensitivity analysis, not a calibrated model.

## 5. Grid and geometry

The engine currently uses a uniform voxel grid. The grid is a measured source of
error, not a neutral choice:

- The documented axis-aligned block majority vote is volume-faithful at the
  shipped grid (Dice 0.9310 against the source occupancy; −1.22% volume).
- The shipped `realdata._decimate_labels` does **not** implement that vote: it
  agrees at Dice 0.3905 and misplaces 200/200 fully-tumour cubes. The committed
  engine-ready volumes carry the wrong partition and a 1 mm header over 48 mm3
  voxels, understating physical volume by 48×.
- The block-max path used for oversize uploads adds 32.91% tumour volume.

At fixed physical diffusivity, the 3.63 mm grid shifts MTD PFS by −32.43%,
which is 0.79× that cohort's own seed-to-seed spread (41.23%), and day-365
burden by +43.5% under MTD, which is 1.62× the spread. The PFS shift alone is
below the model's noise; the burden shift is above it. A spatial result must
state which grid and which resampling rule produced it. A grid change is a
model change.

The GBM spatial model should support:

- a declared physical voxel size in mm;
- an explicit tissue-class map with a source;
- a resampling rule that is tested against a known occupancy;
- a boundary condition that conserves mass or reports the flux;
- a convergence check on at least one analytic solution.

## 6. Output contract

A spatial run reports:

- model version, grid, voxel size, seed, and geometry source;
- per-region tumour burden by clone and state, with units;
- the exposure map and the fraction of tumour above a target-engagement
  threshold;
- the invasion distance beyond the enhancing margin;
- the healthy-tissue dose or exposure in each region;
- uncertainty from seeds and from parameters, reported separately;
- the list of fields that are not represented.

A single aggregate burden is not a spatial result.

## 7. Validation ladder

1. **Analytic checks.** Diffusion and reaction terms recover a known solution;
   mass is conserved in a closed domain.
2. **Grid convergence.** Refining the grid changes the endpoint by less than a
   declared tolerance, or the change is reported.
3. **Planted geometry.** A known tumour shape and a known resistant patch are
   recovered from the input.
4. **Ablation.** Removing a mechanism moves the endpoint by a measured amount;
   a mechanism that moves nothing is not credited.
5. **Real geometry.** A licensed, expert-segmented scan with a declared
   resampling rule; a failed geometry check refuses the slice.
6. **Longitudinal imaging.** A predicted spatial change is compared with an
   observed expert mask at a later timepoint, under a prediction lock.

Steps 1, 2, 4 and 5 exist in part in the repository. Step 6 is absent because
the census finds 0 licensed real slices with expert masks. The CFB-GBM manifest
has 393 pairs over 168 patients with no images; LUMIERE has 91 patients with
automated masks, which are not expert; MU-Glioma-Post has 0 records from this
machine.

## 8. What the model must not claim

- That an enhancing margin is the whole tumour.
- That a resection clears microscopic disease.
- That a spatial voxel is a cell.
- That a simulated invasion pattern is a patient's invasion pattern.
- That a regional drug concentration was measured when it was predicted.
- That a spatial result is better because it has more dimensions.

## 9. Current status

The engine has a 3D reaction-diffusion model for two aggregate populations. It
has no vascular, immune, ECM, or neural cell types; no radiotherapy term; no
resection term; and no licensed real-geometry cohort. Its grid artifact is
measured and stated above. This specification is the build contract, not a
result.
