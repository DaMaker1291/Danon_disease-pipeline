# Claims Integrity Report

**Project:** Project Danon  
**Baseline:** `release-hardening-2026-11-13` at `4f30c51804b15f4036e7072d43983f8c9e12c346`  
**Date:** 2026-11-13  
**Verdict:** 74 live claims, 74 supported, 0 failed; both mirrors byte-identical. No clinical validation is claimed.

## Defect

The audit identified two distinct defects:

1. The live audit could disagree with the published artifact, while the artifact continued to advertise a passing count.
2. Synthetic seed runs and clone observations were in places described as independent patients or used as if they were independent sample units.

The second defect is scientifically material: a model evaluated on thousands of simulated clone observations does not thereby have thousands of independent human patients behind it.

## Corrections

### Live audit and publication gate

- `audit_claims()` is the live authority.
- Both mirror artifacts are rebuilt only from the successful live audit:
  - `outputs_real/app_artifacts/claims.json`
  - `frontend/public/artifacts/claims.json`
- `scripts/check_claims_artifact.py` fails when:
  - any live claim fails;
  - the two mirrors are not byte-identical;
  - the published supported flags disagree with the live audit;
  - the published `n_claims`/`n_failed` counts disagree.
- `danon/app_artifacts.py::write_app_artifacts` refuses to publish a claims payload containing a failed live claim.
- `tests/test_claims.py` caches the live audit within a test session and compares the live verdict with the published artifact. This prevents a stale artifact from passing while also preventing repeated 3-minute audits from making the test suite unusable.

### Independent-unit accounting

The validation harness now distinguishes these quantities explicitly:

| Quantity | Field | Meaning |
|---|---|---|
| Independent synthetic simulation replicates | `n_synthetic_runs` | Independent seeded engine runs; the statistical unit for the synthetic forecast gate |
| Independent statistical units | `n_independent_units` | Units that may be treated as independent for the gate; equal to scored synthetic runs in the current blind-cohort design |
| Scored forecast values / clone observations | `n_forecast_values` | Repeated measurements and clone-level forecast values; **not** independent patients |
| Prediction horizons | `by_horizon` entries | Repeated evaluations of the same run; not independent units |
| Real patients | `n_patients` only on real-data structures | Human records where the code genuinely reads patient-level data |

The promotion gate `forecast_sample_size` now reads `n_independent_units`, not `n_forecast_values` or `n_forecasts`. The minimum is 10 independent synthetic runs. A single trajectory with many clone draws cannot satisfy the gate.

The trial-design disclosure was rewritten to remove the ambiguous phrase “independent patients: 3 seeds…” and to state plainly:

> The 27 paired replicates are NESTED, not a sample of 27 patients: 3 seeds within each of 9 configurations … so at most 9 independent units stand behind the pooled interval … No synthetic seed run or clone draw is counted as a patient.

The existing `[NESTED REPLICATES - NOT INDEPENDENT SAMPLES]` flag remains on the trial-design surface.

### Backup removal

Two tracked legacy backups and a destructive one-off rebuild script were removed after confirming no shipped code imports them:

- `claims_orig.py` (old 3,040-line copy)
- `danon/claims.py.bak` (old 5,457-line copy)
- `rebuild_claims.py` (referenced `claims_orig.py` and would overwrite the current claims module)

Their history remains in Git. No test or package module referenced them. Removing them prevents an old “patients” vocabulary from being mistaken for current source.

## Evidence

| Check | Result |
|---|---|
| Live claim audit | **74 total, 74 supported, 0 failed** |
| Canonical artifact | `outputs_real/app_artifacts/claims.json` |
| Frontend mirror | `frontend/public/artifacts/claims.json` |
| Mirror equality | Byte-identical |
| Claim rows in artifact | 74 |
| Failed rows in artifact | 0 |
| Claims artifact SHA-256 | `835c6c0b95806e19aad1cd2eaf3cb70447dc2421e9ed1a0baede2fa0bd16c359` |
| Claims test module | 124 passed (10:50) |
| `scripts/check_claims_artifact.py` | `CLAIMS_INTEGRITY_OK claims=74 failed=0 mirror_sha256=835c6c0b95806e19aad1cd2eaf3cb70447dc2421e9ed1a0baede2fa0bd16c359` |
| Validation-harness tests | 25 passed |
| Locked synthetic artifacts | 3/3 hashes unchanged |

The locked artifacts are **not** the claims artifact. They remain:

- `outputs_real/eradication_benchmark.json` — `a4ddbe2ca77baf05d82a84b99df7103c7b084e024408397bf0f6ad65b6332815`
- `outputs_real/spatial_sr_replication.json` — `ebbb2bc81e6eaaa7881d01788d5ee90aebc6457f0b052a0416354b16563c325c`
- `outputs_real/spatial_sr_replication_fields.npz` — `2c2850616e95e0068b8665661862ba905a879f50c3b280b0cb57252f46276c83`

## What the claims do not establish

- No clinical benefit is demonstrated. `clinical_benefit` remains **UNKNOWN**.
- No synthetic seed, clone draw or repeated forecast value is a patient.
- The synthetic forecast gate is evidence about the simulation’s internal arithmetic, not external validity.
- The real-patient measurements that exist are reported with their own limitations; they do not establish treatment efficacy.
- The project remains **DO NOT PROMOTE**.

## Verdict

**Claims artifact and live audit agree; the independent-unit defect is corrected in the audited paths.** The remaining limitations are scientific and data-related, not publication-bookkeeping defects. Public or clinical promotion is still prohibited.
