# Prediction lock protocol

**Status:** executable. The protocol is implemented in
`danon/gbm/experiment.py` and is in force for the first GBM experiment.
**Scope:** every experiment that claims to test a Danon GBM prediction.
**Rule:** a prediction that changes after unblinding is not a prediction.

## 1. Purpose

A prediction lock fixes what was expected before the result was known. It does
not make the prediction correct. It makes the comparison honest.

The lock exists because a result can be reframed after the fact. A model can be
refitted, a threshold can move, a donor can be dropped, or a failed prediction
can be called an assay failure. The lock removes those options from the record.

## 2. What is locked

| Field | Meaning |
| --- | --- |
| `candidate_id` | The registry candidate under test. |
| `experiment_id` | A unique identifier for this experiment. |
| `hypothesis` | The biological claim, written to be falsifiable. |
| `predicted_response` | The direction, size, and donor pattern expected. |
| `predicted_resistant_behaviour` | Which cells are expected to survive and what they do. |
| `uncertainty` | `low`, `moderate`, or `high`, with the reason stated in the plan. |
| `prediction_basis` | `literature`, `computational_model`, or `mechanistic_reasoning`. |
| `prediction_source` | The named source or mechanism. It is not an in-tree measurement unless it says so. |
| `required_controls` | At least two named control observations. |
| `failure_criterion` | The result that would falsify the hypothesis. |
| `validation_plan` | The independent replication plan, including donors and site. |
| `locked_at` | The UTC timestamp of the freeze. |
| `content_sha256` | The digest of every field above. |

The lock refuses a payload with a regimen key (`dose`, `dosing`, `regimen`,
`schedule`, `prescription`, `mg_per_m2`). A prediction is not a treatment order.

## 3. Canonical form and digest

The digest is SHA-256 over the UTF-8 encoding of the canonical JSON body:

- all fields except `content_sha256`;
- keys sorted;
- no insignificant whitespace: `(",", ":")` separators;
- ASCII escapes enabled;
- the timestamp is included.

The body is normalised before hashing. Enumerations become their string values
and the control list becomes a JSON array. This prevents a hash that depends on
Python object representation.

`create_lock` computes the digest. `load_lock` recomputes it. A mismatch raises
an error. The error says the prediction changed after it was locked, and it says
to create a new experiment and a new lock. It does not offer a repair function.

## 4. Timestamp

- Format: `YYYY-MM-DDTHH:MM:SSZ`.
- Time zone: UTC only. No offsets and no local time.
- Source: the system clock of the custodian, checked against a trusted time
  source on the day of the lock.
- One timestamp per lock. The timestamp is part of the hashed body, so it cannot
  be edited later.
- The lock is written once. `write_lock` refuses to overwrite an existing file.

The shipped example uses `2026-12-11T00:00:00Z` as the plan-freeze time. That is
the date this framework was written, not the date an experiment started.

## 5. Custody and blinding

1. The analysis custodian writes the lock before the assay is unblinded.
2. The experimental team receives the assay protocol, not the prediction.
3. The lock file is stored in `experiments/prediction_locks/` and its digest is
   recorded in the experiment record.
4. The experimental team records results without access to the prediction.
5. The custodian releases the lock after the results are recorded.
6. The comparison is made against the locked prediction, not a revised one.

A single person may hold both roles only in a dry run that cannot produce a
promotion. For a real experiment, the roles are separate.

## 6. Lifecycle

| Stage | Action | Evidence required |
| --- | --- | --- |
| Draft | Write the hypothesis, controls, failure criterion, and validation plan. | A named candidate and a feasible assay. |
| Freeze | Call `create_lock` and `write_lock`. | A UTC timestamp, a digest, and a custodian. |
| Run | Execute the protocol. | Batch records, quality controls, and a deviation log. |
| Record | Write measured results to `GBM_EXPERIMENTAL_RESULTS.json`. | The lock digest on every result. |
| Unblind | Release the prediction. | A dated release record. |
| Compare | Apply the pre-specified analysis. | The locked metric and threshold. |
| Report | Record pass, fail, or technical failure. | Every donor, including contradictions. |
| Replicate | Run the independent validation plan. | A second site and new donors. |

## 7. Amendments and deviations

- **A change to the prediction is a new experiment.** Use a new `experiment_id`
  and a new lock. Keep the old lock and its result. Do not edit the old file.
- **A change to the protocol after the lock** is a deviation. Record it with the
  date, the reason, and the person who approved it. If the change affects the
  primary readout, the experiment cannot support the locked prediction.
- **A change to the analysis threshold after unblinding** is not allowed. The
  result is reported against the locked threshold. A new threshold is an
  exploratory analysis and is labelled as one.
- **A failed assay** is recorded as an assay failure. It is not converted into a
  biological negative and it is not deleted.
- **A contradiction between donors** is reported. It is not averaged away.

## 8. Binding results to the lock

Every result record carries `prediction_lock_sha256` and `experiment_id`. The
results loader checks:

1. the digest matches a stored lock;
2. the lock belongs to the same `candidate_id` as the result;
3. the lock belongs to the same `experiment_id` as the result.

A result with an unknown digest, or with a lock for another candidate or another
experiment, is refused. This prevents a result from being attached to a
prediction after the fact.

The result also carries `origin: measured_experiment`. There is no accepted
`simulated`, `predicted`, `imputed`, or `literature` origin.

## 9. What the lock does not prove

- It is not a clinical trial registration.
- It is not peer review.
- It does not prove that the assay is valid.
- It does not prove that the result is true.
- It does not convert a laboratory result into a patient benefit.
- It does not authorise a dose, schedule, regimen, or patient selection.
- A locked and replicated preclinical result is still not clinical evidence.

## 10. Commands

Verify the shipped lock:

```bash
python -c "from danon.gbm.experiment import load_lock; lock=load_lock('experiments/prediction_locks/cdk4_6_dependency_exp1.json'); print(lock.content_sha256, lock.candidate_id)"
```

Verify the empty results file:

```bash
python -c "from danon.gbm.experiment import load_experimental_results; print(load_experimental_results().summary())"
```

Run the lock and results tests:

```bash
python -m pytest tests/test_gbm_experiment.py -q
```

## 11. First lock record

| Field | Value |
| --- | --- |
| Candidate | `cdk4_6_cdkna2_loss` |
| Experiment | `exp1_dependency` |
| Lock file | `experiments/prediction_locks/cdk4_6_dependency_exp1.json` |
| Digest | `02fb6971345ea95d959a404b0eac811610c3a3c654bd44aef5febcef4c3bd769` |
| Locked at | `2026-12-11T00:00:00Z` |
| Prediction basis | `mechanistic_reasoning` |
| Uncertainty | `moderate` |
| Status | Locked. No experiment has started. No result exists. |

The lock is a commitment to a test, not evidence that the test passed.
