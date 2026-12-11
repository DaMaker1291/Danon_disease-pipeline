# Experimental translation protocol

**Status:** protocol and template. No experimental partner, sample, assay, or
result exists in this repository.
**Scope:** adult-type glioblastoma, IDH-wildtype; newly diagnosed and recurrent
disease analysed separately.
**Companions:** `GBM_EXPERIMENTAL_VALIDATION_PLAN.md` (model limits),
`THERAPEUTIC_DISCOVERY_ENGINE_SPEC.md` (six gates),
`DURABLE_REMISSION_VALIDATION.md` (clinical endpoints).

This protocol defines how a locked computational prediction is compared with a
patient-derived experiment. Its purpose is to make the prediction refutable. It
is not a route to a treatment recommendation.

## 1. What a laboratory result can establish

A patient-derived experiment can show that a mechanism operates in that model,
for those donors, under those assay conditions. It cannot show that a patient
will benefit, that a drug reaches all tumour regions, or that remission is
durable. Every report says: "This is a model result, not a clinical result."

## 2. The blinded prediction lock

No assay is unblinded until the prediction is locked.

1. **Write the prediction.** State the model version, inputs, parameters, seed,
   date, and expected result. Name the metric and pass condition. A prediction
   that cannot fail is rejected.
2. **Hash it.** Compute the SHA-256 of the prediction file. Record the digest,
   file name, author, and UTC timestamp in a separate lock record.
3. **Separate the teams.** The experimental team receives the assay protocol and
   sample identifiers, not the prediction or its expected direction.
4. **Run the assay.** Record the batch, controls, raw readout, and every
   protocol deviation.
5. **Unblind once.** Compare the locked prediction with the result. Do not
   refit, rethreshold, or rewrite the prediction.
6. **Keep the record.** A discordant result stays with its original prediction.
   It is not deleted, relabelled, or replaced.

A prediction changed after unblinding is not a prediction. It is a new
hypothesis and needs a new lock and a new experiment.

## 3. Models and what each can show

| Model | Can show | Cannot show |
| --- | --- | --- |
| Patient-derived organoid | Response of one donor's malignant cells; state and clone composition; response direction | Human brain exposure; immune clearance; whole-tumour coverage |
| Multiregional organoid panel | Regional differences within one tumour | That every region was sampled |
| Tumour slice | Local architecture, myeloid cells, short-term response | Long-term regrowth; systemic immunity; repeated exposure |
| Tumour-immune co-culture | Antigen-specific killing, exhaustion, myeloid suppression | Trafficking; systemic immunity; brain toxicity |
| Brain organoid co-culture | Invasion and neural interaction | An adult human microenvironment |
| Blood-brain barrier on-chip | Transport and efflux direction across a barrier model | The heterogeneous human blood-tumour barrier; human tumour exposure |
| Patient-derived xenograft | Growth and response in vivo | A human immune system; human brain pharmacology; patient survival |

A model record states its type, donor count, passage, stromal and immune
content, and the limits above. A model is never called a patient replica.

## 4. The six-step comparison

Every experiment compares the same six objects, in order:

1. **Original tumour.** Baseline histology, molecular features, and malignant
   populations before treatment.
2. **Cellular populations.** Clone and state composition, including populations
   that do not express the target.
3. **Microenvironment.** Myeloid, lymphoid, vascular, and extracellular
   components the model preserves.
4. **Response.** Viability, target engagement, pathway activity, and direction
   of change against the comparator.
5. **Survivors.** Composition after treatment, with the target status of each
   survivor.
6. **Regrowth.** Whether survivors re-establish the tumour, and with what
   composition.

A result that reports only step 4 is incomplete. A treatment that kills most
cells but leaves a regrowing population has not shown eradication.

## 5. Controls and replication

**Every batch:** vehicle or no-intervention control; positive control with a
known response in the same model type; negative control that should not respond;
a non-targeting construct or mechanism-removed model where possible; a donor
without the proposed mechanism.

**Replication:** at least three independent donors for a direction claim, unless
the plan justifies fewer; at least two biological replicates per donor per
condition; at least one independent site for a confirmatory claim. Report every
donor, including those that contradict the prediction. Do not pool donors to
hide opposite directions. A single-donor result is a case report, not a
validation.

## 6. Predefined analysis and stopping rules

The analysis plan is written before the assay. It states the primary metric and
pass condition, the direction and rank-order predictions, donor inclusion and
exclusion rules, outlier handling fixed in advance, the donor and replicate
number with its justification, the futility and assay-failure stopping rules,
and the multiplicity rule.

Stop and report if controls fail in two consecutive batches, the readout cannot
separate the arms, the model loses the population the prediction concerns, or
the mechanism is absent from all donors. Do not add donors after seeing the
result to reach a threshold. Do not change the metric. Do not remove a donor
without a recorded, pre-specified reason.

## 7. Recording results and failures

Every prediction gets one row, whether it passed or failed. The two rows below
are format examples only. They are not results, and no experiment has produced
them.

| Prediction id | Model | Endpoint | Blinded | Replicate count | Result | Falsified (yes/no) | Independent replication (yes/no) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P-001 (placeholder) | Organoid, donors 1-3 | Viability versus vehicle | yes | 3 donors x 2 | Illustrative format only | no | no |
| P-002 (placeholder) | Tumour slice | Target-positive fraction | yes | 2 donors x 3 | Illustrative format only | yes | no |

Failure categories are reported separately: **model failure** (the prediction
was specific and wrong), **assay failure** (quality control failed), and
**experimental failure** (sample, logistics, or protocol). A model failure is not
relabelled as an assay failure. A failed prediction is a result. It is not
deleted and not retried until it passes.

## 8. From experiment to clinical claim

```
locked prediction
  -> patient-derived experiment
    -> independent replication
      -> delivery and safety measurement
        -> prospective comparative clinical study
```

No step may be skipped. A laboratory response is not clinical benefit. A
xenograft regression is not a survival benefit. Target engagement in a model is
not human brain exposure. A successful replication justifies the next
experiment, not a treatment. No laboratory result advances a candidate past
`ADVANCE_TO_EXPERIMENTAL_VALIDATION` in the discovery engine.

## 9. Governance and records

Require ethics approval and consent, or another lawful basis, before sample use;
a data-use agreement and secure storage; named clinical, pathology, and
laboratory collaborators; biosafety approval for viral or xenotransplant work;
a pre-specified analysis filed with the lock; retention of raw data, controls,
and deviations; and independent review before any clinical-relevance claim.

## 10. Consistency with the discovery engine

An experiment supplies evidence for a gate in `danon/gbm/discovery.py`. A
functional experiment can support biological dependency. A delivery measurement
can support spatial coverage and target engagement. An expression profile cannot
support dependency. A candidate reaches experimental validation only when all
six gates pass. A positive result does not promote it to a clinical
recommendation; it supplies evidence for the next gate review.

## 11. Current state

The repository has no experimental partner, sample, assay result, or locked
prediction. This document is a contract for the first collaboration, not a
report of one.

## 12. References

SNO/EANO 2025, doi:10.1093/neuonc/noaf177; "Glioblastoma as a dynamic tumor
ecosystem", 2026, doi:10.1186/s40164-026-00854-5; Science Translational Medicine
2026, doi:10.1126/scitranslmed.aeg8772; Pharmaceutics 2026,
doi:10.3390/pharmaceutics18101299.
