# Public GBM multi-modal benchmark suite — PI technical brief

**Scope.** One disease (glioblastoma), four public data modalities, no other
cancer type. The suite is a bounded set of adapters, not a new model: it reads
the formats a GBM collaborator already holds, validates them, and records what
each one can and cannot support.

**Status at this commit.** `suite_status: PASS`; all four modality contracts
pass; fixture hashes match the committed manifest; the full suite runs offline
in **0.054 s** on the development machine (CI timing will differ). Evidence:
`outputs/public_gbm_benchmark.json`, `tests/fixtures/public_gbm/fixtures_manifest.json`,
`tests/test_public_gbm_benchmarks.py` (**16 passed**).

**What the fixtures are.** `tests/fixtures/public_gbm/` holds **synthetic
format-mimic slices**, not patient data. They exist so the adapters and CI run
offline and byte-for-byte deterministically (`scripts/make_public_gbm_fixtures.py`
regenerates them; gzip member time is pinned to 0). **No real public slice was
downloaded or read for this run**, so the adapters' acceptance of the real
releases is *unverified* — that is the first thing a PI's files would test.

---

## 1. TCIA segmentation masks (UPENN-GBM / UCSF-PDGM NIfTI format)

| Fixture | Shape | Spacing (mm) | Voxels | Foreground | Geometry |
|---|---|---|---|---|---|
| UPENN-GBM format | 8×8×4 | 1×1×2 | 256 | 28.1% | PASS |
| UCSF-PDGM format | 6×6×3 | 1×1×1.5 | 108 | 18.5% | PASS |

- **Geometry pass rate: 1.000 (2/2).** Parsed from the NIfTI-1 header: shape,
  positive finite spacing, uint8 datatype, integral label values, foreground
  present and background present.
- **Initial 3D voxel state** is deterministic and sums to 1. For the UPENN
  fixture: background 0.719, NET 0.109, SNFH 0.156, ET 0.012, RC 0.004.
  These are **voxel proportions of the mask grid**, not a patient's tumour
  composition and not clone fractions.
- **Walls.**
  - The label map (UPENN-GBM: NET=1, SNFH=2, ET=3, RC=4) is **DECLARED by this
    repository**; the caller must confirm it against the release's own document.
    A label outside the map makes the mask **unsupported**, which a test pins.
  - The repository's own TCIA probe (`danon/multimodal.py`) found **UPENN-GBM
    carries zero DICOM SEG series**. A NIfTI mask therefore has to come from the
    release's separate segmentation download — which was **not probed here**.
  - A truncated file, a missing magic, or an unknown datatype code is refused,
    never padded or guessed.

**What a PI would need to supply:** a real NIfTI segmentation from the
UPENN-GBM or UCSF-PDGM segmentation download, plus that release's own label
map. Until then, the geometry numbers above are fixture numbers.

## 2. GLASS paired longitudinal VAF (EnKF update benchmark)

| Metric | Measured on fixture |
|---|---|
| Table rows / usable | 13 / 12 |
| Dropped | 1 (`declared_vaf_without_counts`) |
| Paired patients | 4 (P01, P02, P05, P06) |
| Mean absolute update error | **0.053478** |
| Persistence baseline error | **0.112500** |
| Improvement | **0.059022** |
| Ensemble-size convergence (32 vs 256) | **0.005585** |
| Minimum prior read depth | 100 |

- **Pairing rule.** A patient is paired only when there is exactly one primary
  and at least one recurrence; the recurrence is the **earliest** one (P02's R1,
  not R2). Patients with no primary, no recurrence, or more than one primary
  are counted and left unpaired, not imputed. The timepoint rule is the
  release's own (`danon.evolution_forecast.timepoint_of`).
- **Allele fractions are computed from read counts**, never accepted as
  declared: a row carrying a `vaf` field without counts is dropped and counted
  (exactly what `danon/variants.py` refuses).
- **The update.** The prior ensemble is the Beta posterior of the allele
  fraction under a flat prior and a binomial read count; the observation
  variance comes from the recurrence's read depth. This is a **read-depth
  sampling model, not a biological ensemble**.
- **Per-pair honesty.** The mean improvement is positive, but it is not uniform:
  P01 0.057 vs 0.100, P02 0.029 vs 0.050, P05 0.127 vs 0.300, and **P06 is
  worse than persistence** (0.0005 vs 0.000 — the update adds noise when the
  fraction does not move). The per-pair table is the claim; the mean alone is
  not.
- **Walls.** The improvement is a shrinkage calibration of one measured allele
  fraction, **not evidence that the tumour evolved in an observable way**. No
  treatment, time axis or clone model is used; `danon/oncotwin.py` refuses a
  per-patient mechanism prediction for the same reason.

**What a PI would need to supply:** the paired GLASS mutation table with
`tumorAltCount`/`tumorRefCount` per specimen and the sample-id suffix
convention. The adapters accept the column aliases; the repository's cached
release is the target.

## 3. Spatial transcriptomic spots (Visium format)

| Metric | Measured on fixture |
|---|---|
| Spots / table rows | 40 / 40 |
| Clusters | C1 37.5%, C2 25.0%, C3 25.0%, C4 12.5% |
| Counts | 40 spots × 6 genes |
| Compartment mapping | C1 tumour, C2 stroma, C3 tumour, C4 necrosis (declared) |

- **Composition is measured from the spot table.** A non-finite coordinate, an
  empty cluster, a duplicate spot id, or a count for an unknown spot is dropped
  and counted — never placed at the origin or joined to a guessed location.
- **The compartment mapping is DECLARED by the table** (`assumed_mapping: true`)
  and is a schema contract, not a biological validation. Without a compartment
  column the mapping is **refused**: a cluster is a transcriptomic grouping,
  and inferring which one is tumour would invent the biology.
- **Wall.** No expression-based state inference, deconvolution or cluster
  assignment is performed here.

**What a PI would need to supply:** a Visium spots table with coordinates and
clusters, and — if a compartment question matters — the compartment annotation
that the table itself carries. The suite will not invent it.

## 4. Drug-response dose-viability (Hill fit + in-vitro kill rate)

| Drug | EC50 (µM) | Hill | RMS residual | Bracketed? | Kill at max dose | In-vitro rate |
|---|---|---|---|---|---|---|
| everolimus | 0.819 | 1.0 | 0.002659 | yes | 92.6% at 30 µM | 0.08683 /µM |
| temozolomide | 8.393 | 1.5 | 0.011934 | yes | 93.2% at 300 µM | 0.00896 /µM |

- **32 points, 2 drugs, 16 points per drug.** The fit is a deterministic grid
  over EC50 and Hill; no optimiser state. The residual is reported beside the
  fit, not hidden.
- **An EC50 is called bracketed only when** it lies inside the tested range
  **and** the range crosses at least a quarter of the kill. A flat curve — where
  any EC50 fits equally well — is **refused** as unidentifiable, which a test
  pins.
- **The kill rate is an in-vitro viability slope with unit `1/uM`.** It is
  **not written into `danon/pkpd.py`**: that module's PK constants are
  label-anchored (oral Cmax 7.5 µg/mL at 150 mg/m², CL 5.5 L/h/m², t½ 1.8 h),
  and an in-vitro viability slope has no identified conversion to a plasma
  exposure.
- **The top-5 combination schedule is REFUSED — `outputs/wetlab_candidates.csv`
  is not written.** Two independent reasons: (a) single-agent dose-viability
  data cannot identify a combination effect — synergy needs combination
  dose-response measurements on the same model, and a ranking derived from
  single agents would assert an interaction model rather than measure one; and
  (b) a "schedule" is a dosing protocol for an experimental system, which this
  suite does not author. The report records
  `REFUSED_NO_COMBINATION_DATA` with what is recorded instead (per-drug fits,
  EC50 bracket, residuals).

**What a PI would need to supply:** a dose-viability table with the units
declared, and — if combination synergy is the question — a **combination**
dose-response matrix on the same models (GBMdrug1000/organoid format). The
single-agent table in this suite cannot answer it.

---

## Claims recorded

The report carries the metrics in the claims schema (`id`, `tier`, `sentence`,
`supported`, `substantiated_by`, `limit`):

| Claim | Tier | Supported |
|---|---|---|
| `public_gbm.nifti_geometry` | measured | yes |
| `public_gbm.nifti_availability` | refused | **no** |
| `public_gbm.glass_vaf_tracking` | measured | yes |
| `public_gbm.spatial_composition` | measured | yes |
| `public_gbm.drug_hill_fit` | measured | yes |
| `public_gbm.combination_ranking` | refused | **no** |
| `public_gbm.pkpd_calibration` | refused | **no** |

These records live in `outputs/public_gbm_benchmark.json`. They are **not yet
in the live claims registry** (`claims/*.yaml`, 74 claims): the registry has a
byte-identical frontend mirror and a pinned count, so promoting them is a
mechanical follow-up that must rebuild the mirror and the count in one change.
Recording them in a separate, claims-shaped report keeps the existing integrity
gate (74/74) intact until that rebuild is done.

## What the suite does not establish

- That any engine output predicts a patient. The suite reads public data
  formats and never a patient's course.
- That any in-vitro kill rate transfers in vivo, or calibrates `pkpd.py`.
- That a spatial cluster is a tumour compartment, or that the mapping is
  measured rather than declared.
- That any combination is synergistic, or that any schedule is a treatment.
- That the adapters accept the **real** public releases: the fixtures are
  synthetic, and no real slice was downloaded or read for this run.

## Running it

```bash
python scripts/make_public_gbm_fixtures.py          # regenerate fixtures + manifest
python scripts/run_public_gbm_benchmark.py          # write outputs/public_gbm_benchmark.json
python -m pytest tests/test_public_gbm_benchmarks.py -q   # 16 passed, offline
```

A missing fixture is reported as `REFUSED_NO_FIXTURE`, never skipped; a fixture
that changes without a regenerated manifest fails the hash check and the suite
is `INCOMPLETE`.

## Next step before contacting a PI

Replace each synthetic fixture with one **real** slice the PI shares (under a
data-use agreement): a real UPENN-GBM/UCSF-PDGM segmentation plus its label
map, the paired GLASS rows with read counts, and a Visium spot table. The
adapters and the report are the contract the real slice is tested against; the
numbers above are the contract's own fixture values, not public-data results.
