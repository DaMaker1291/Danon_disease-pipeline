# GBM molecular classification

**Status:** specification for the disease boundary and the molecular strata.
**Primary source:** WHO Classification of Tumours of the Central Nervous System,
5th edition (2021). Clinical context: the 2025 SNO/EANO consensus review.
**Rule:** a marker is not a target. A diagnosis is not a treatment.

## 1. Decision tree used by the platform

The starting point is an adult patient with a diffuse glioma. The first branch
is IDH status, not histology.

```
Adult diffuse glioma
├── IDH-mutant
│   ├── 1p/19q codeleted  -> oligodendroglioma, IDH-mutant
│   └── 1p/19q intact     -> astrocytoma, IDH-mutant (grade 2, 3, or 4)
│                            NOT glioblastoma
└── IDH-wildtype
    ├── H3 K27M mutation  -> diffuse midline glioma, H3 K27M-mutant
    └── diffuse astrocytic glioma with at least one of:
        microvascular proliferation
        necrosis
        TERT promoter mutation
        EGFR amplification
        +7 / -10 copy-number pattern
        -> glioblastoma, IDH-wildtype (grade 4)
```

An IDH-wildtype diffuse astrocytic glioma with none of the five features is not
admitted as glioblastoma by this platform. It is held as unclassified until a
review resolves it.

## 2. What each marker is used for

| Marker | Role in this platform | What it does not establish |
| --- | --- | --- |
| IDH wildtype | Entity boundary. Required for admission. | That the tumour is aggressive enough on its own; the defining feature is still required. |
| Microvascular proliferation | Histologic defining feature. | A target, a grade, or a treatment response. |
| Necrosis | Histologic defining feature. | A target or a prognosis for one patient. |
| TERT promoter mutation | Molecular defining feature. | An actionable dependency. |
| EGFR amplification | Molecular defining feature; candidate driver. | That an EGFR inhibitor helps. EGFR-directed agents have not established an overall-survival benefit in unselected glioblastoma. |
| +7 / -10 | Molecular defining feature; copy-number pattern. | A specific gene target. |
| MGMT promoter methylation | Prognostic and predictive stratum. | A diagnosis, a guarantee of temozolomide benefit, or an assay this repository validates. |
| H3 K27M | Exclusion marker for diffuse midline glioma. | A glioblastoma subtype. |

## 3. MGMT promoter status

MGMT promoter methylation is a separate biomarker. It is not part of the entity
definition. The platform records it because temozolomide response and prognosis
differ by status, and because the 2025 consensus review reports that difference.

Rules:

- Record the assay method, the cutoff, and the result. A result without an assay
  is not a usable stratum.
- `indeterminate` is allowed and analysed as its own stratum. Do not impute it.
- Do not call a case MGMT-methylated from a histology report alone.
- Do not use MGMT status to exclude a case from the indication.
- The repository has not validated an MGMT assay. It records the result and the
  assay's provenance.

## 4. Molecular data the platform can accept

| Assay | What it can support | What it cannot support alone |
| --- | --- | --- |
| Whole-exome or whole-genome sequencing | Variant calls, mutational burden, copy-number estimates. | Clone identity, RNA state, or drug exposure. |
| Targeted panel | Named variants and hot-spot markers. | Genome-wide burden or unmeasured genes. |
| RNA sequencing | Expression and cell-state scores. | Genetic lineage or protein activity. |
| DNA methylation array | MGMT promoter status and methylation class. | A diagnosis without pathology and IDH. |
| Copy-number array or sequencing | EGFR amplification and +7/-10. | A clone phylogeny. |
| Single-cell RNA sequencing | Cell-state composition within sampled cells. | Spatial position or full tumour composition. |
| Spatial transcriptomics | State composition by region. | Temporal evolution or treatment response. |
| Multiplex protein imaging | Cell types and antigen expression by region. | Genetic lineage. |

Missing modalities are recorded as missing. They are not imputed into existence.
The platform reports missingness and assay variability before it reports a
molecular summary.

## 5. What this repository can and cannot infer from bulk data

The repository already reads paired GLASS mutation records: 1,686 mutation rows
over 281 patients and 543 specimens, with 248 primary-to-recurrence pairs. It
computes each variant's allele fraction from that specimen's own read counts.

From those records it can publish a **lower bound** on the fraction of tumour
cells carrying a variant: the tumour allele fraction is at most the clone
fraction when a variant is heterozygous and clonal. It cannot publish a point
clone fraction or an upper bound without purity and copy number. It cannot turn
a bulk allele-fraction spectrum into the engine's two-bin sensitive/resistant
state, and it does not label a spatial component as a clone.

This is a limit of the measurement, not a bug to work around.

## 6. Assay quality and missingness

Every molecular field carries:

- the assay name, version, and laboratory;
- the specimen identifier, collection date, and tumour content;
- the result, the unit, and the limit of detection;
- a missingness code when no result exists: `NOT_COLLECTED`, `ASSAY_FAILED`,
  `BELOW_LOD`, `NOT_APPLICABLE`, or `REDACTED`.

A result without these fields is not admitted to a molecular stratum. A cohort's
missingness table is reported before any stratified survival estimate.

## 7. What would change this classification

- A WHO revision that changes the entity definition or the defining features.
- A validated assay that reclassifies IDH-wildtype tumours into a distinct
  entity with a different natural history.
- Evidence that a marker used here does not identify the entity or does not
  associate with its outcome.

The classification is versioned. A change in the WHO definition is a new version
of this document and a new run of the admission tests; it is not an edit to make
an old cohort fit.

## 8. Executable mapping

| Concept | Code |
| --- | --- |
| Entity | `WHO_ENTITY` in `danon/gbm/indication.py` |
| Histology | `Histology` enum |
| IDH status | `IdhStatus` enum |
| Defining features | `GbmFeature` enum |
| MGMT stratum | `MgmtStatus` enum |
| Admission | `admit_case`, `admit_cohort` |
| Tests | `tests/test_gbm_indication.py` |

The registry of resistance and treatment hypotheses is separate:
`GBM_RESISTANCE_REGISTRY.json`, loaded and validated by `danon/gbm/registry.py`.
