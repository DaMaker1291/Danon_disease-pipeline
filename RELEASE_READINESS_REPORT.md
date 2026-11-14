# Release Readiness Report

**Project:** Project Danon  
**Branch:** `release-hardening-2026-11-13`  
**Baseline commit:** `4f30c51804b15f4036e7072d43983f8c9e12c346`  
**Baseline date:** 2026-11-13  
**Verdict:** **RELEASE-HARDENING CHECKS COMPLETE — DO NOT PROMOTE**  
**Clinical benefit:** **UNKNOWN**

This report records what was actually executed. It does not convert a partial run into a pass, and it does not claim clinical validation.

## Scope

This phase paused new oncology modelling and addressed the release blockers in the audit:

1. API deployment dependencies.
2. Scientific claims audit and artifact agreement.
3. Independent-unit counting.
4. Versioned repository baseline.
5. Full CI definitions.
6. API security.
7. Packaging and documentation.
8. Final verification evidence.

No biological parameters, treatment strategies, or new cancer simulation capabilities were added.

## 1. API deployment — PASS

- `requirements-api.txt` now declares `scipy>=1.11.0`, the missing import used by `danon.vector_design.cell_simulator`.
- `scripts/verify_api_install.py` creates a fresh virtual environment, installs `requirements-api.txt`, imports `api_server`, runs `pip check`, and verifies the app has routes.
- Final recorded result: `CLEAN_API_INSTALL_OK`, 21 routes, clean `pip check`.
- `requirements-api.lock` pins the verified API environment.
- `pyproject.toml` replaces the broken legacy `setup.py`.
- Wheel build passed: `danon-0.2.0-py3-none-any.whl` and sdist.
- Installed-wheel import returned `IMPORT_OK`; `danon-reproduce --help` exited 0.
- The final isolated rerun completed with `CLEAN_API_INSTALL_OK`; the target environment's `pip check` was clean and the import reported 21 routes.

## 2. Claims integrity — PASS

- Live audit: **74 claims, 74 supported, 0 failed**.
- Canonical artifact: `outputs_real/app_artifacts/claims.json`.
- Mirror: `frontend/public/artifacts/claims.json`.
- Mirrors are byte-identical.
- Claims artifact SHA-256: `835c6c0b95806e19aad1cd2eaf3cb70447dc2421e9ed1a0baede2fa0bd16c359`.
- `scripts/check_claims_artifact.py` is the publication gate; it fails on any live failure, mirror mismatch, or published/live disagreement. Final run: `CLAIMS_INTEGRITY_OK claims=74 failed=0 mirror_sha256=835c6c0b95806e19aad1cd2eaf3cb70447dc2421e9ed1a0baede2fa0bd16c359`.
- `write_app_artifacts` refuses to publish a claims payload with failed live checks.
- The former ambiguous “independent patients: 3 seeds…” wording was removed; the disclosure now says “not a sample of 27 patients” and “no synthetic seed run or clone draw is counted as a patient.”
- Legacy backups `claims_orig.py`, `danon/claims.py.bak` and the destructive `rebuild_claims.py` were removed after confirming no shipped code references them. Git history retains them.

## 3. Independent-unit counting — PASS (for audited code paths)

The validation harness distinguishes:

- `n_synthetic_runs` — independent seeded simulation runs;
- `n_independent_units` — units allowed to satisfy the sample-size gate (currently equal to scored synthetic runs);
- `n_forecast_values` — scored forecast values/clone observations, which are repeated measurements and **never** independent patients;
- `by_horizon` — repeated predictions of the same run;
- `n_patients` — used only on real-patient data structures.

The promotion gate `forecast_sample_size` reads `n_independent_units`, not `n_forecast_values` or `n_forecasts`. `tests/test_validation_harness.py` passes **25/25** and includes the regression check that the gate uses the independent unit.

### Scientific caveat

This is a code-level and reporting correction. It does not create external validation, does not make synthetic runs patients, and does not establish clinical benefit.

## 4. Repository baseline — PASS

- A release-hardening branch was created.
- Baseline commit: `4f30c51804b15f4036e7072d43983f8c9e12c346`.
- The baseline commit captured **226 files**: 104 modified tracked files, 109 untracked path entries before directory expansion, 2 deletions, and 1 rename plus related modifications.
- The working tree was inventoried. Runtime caches under cBioPortal/GLASS clinical-cache paths are deliberately ignored; the intended source, tests, scripts, CI workflow, docs, and output artifacts are version-controlled.
- Locked synthetic benchmark hashes are unchanged.
- No commit was pushed.

## 5. CI — DEFINED, LOCALLY PARTIALLY EXECUTED

`.github/workflows/release-integrity.yml` defines separate jobs for:

1. locked-artifact integrity;
2. clean API install/import;
3. live claims audit and mirror consistency;
4. scientific validation harness;
5. full Python suite;
6. package build and console entry point;
7. frontend production build.

The workflow has not been executed on GitHub Actions from this local environment. Local execution is recorded below.

## 6. Full Python suite — LOCAL EVIDENCE

The suite was partitioned into four groups plus the claims module, because the complete single-process run and the claims module are long-running. All groups were executed to completion.

| Partition | Result | Count | Recorded pytest duration |
|---|---|---:|---:|
| Group 1 | PASS | 538 passed | 15:03 |
| Group 2 | PASS | 572 passed | 9:57 |
| Group 3 (final, includes added API test) | PASS | 504 passed | 4:47 |
| Group 4 | PASS | 524 passed | 33,060 s wall (environment interruption; pytest reports 9:11:00) |
| Claims module | PASS | 124 passed | 10:50 |
| Collected inventory | 2,262 | 2,262 passed across partitions | — |

Group 4's wall-clock duration is not a clean benchmark: the local runner was interrupted and resumed during the run. The test result itself is `524 passed`. The long duration is reported rather than hidden.

Group 3 was rerun after the added API security test and passed **504**. The four groups account for **2,138** passing tests; the claims module adds **124**, for **2,262 passed**. `pytest --collect-only` independently reports **2,262 collected** tests. The full suite is partitioned, not a single pytest invocation, but every partition completed and the collected count reconciles exactly.

**Full-suite result: PASS — 2,262 collected, 2,262 passed, 0 failed.** The suite was not labelled passed while partially executed; the final partitioned run is the evidence.

## 7. API security — LOCAL CONTRACT TESTS PASS; PUBLIC DEPLOYMENT NOT CERTIFIED

Implemented:

- local-first `127.0.0.1` bind;
- non-loopback startup refused without `DANON_API_TOKEN`;
- remote clients without a token rejected;
- optional bearer auth with constant-time comparison;
- CORS allowlist, no wildcard;
- per-client rate limit;
- concurrent expensive-job semaphore;
- streaming chunked upload bounds (16 MiB legacy, 64 MiB twin), rejecting as soon as the cap is crossed;
- legacy `/api/clinical` and vector-design routes quarantined by default with `410`;
- public `render.yaml` removed.

`tests/test_api_security.py`: **7 passed**.

Not certified: TLS, multi-process rate limiting, per-user identity, upload malware scanning, penetration testing, or any public-network deployment. Public deployment remains unsupported until an operator provides those controls and verifies them.

## 8. Packaging and documentation — PASS

- Modern `pyproject.toml` with core, `api`, `research` and `test` groups.
- `requirements-api.lock` pins the verified API environment.
- `requirements-ci.txt` defines the curated test environment.
- Console entry point verified from an installed wheel.
- README installation command corrected.
- README test-count/deployment references updated.
- `CHANGELOG.md` records the remediation.
- Obsolete backup files removed.

## 9. Locked artifacts — PASS

`python scripts/check_locked_artifacts.py` returned `LOCKED_ARTIFACTS_OK checked=3`.

| Artifact | SHA-256 |
|---|---|
| `outputs_real/eradication_benchmark.json` | `a4ddbe2ca77baf05d82a84b99df7103c7b084e024408397bf0f6ad65b6332815` |
| `outputs_real/spatial_sr_replication.json` | `ebbb2bc81e6eaaa7881d01788d5ee90aebc6457f0b052a0416354b16563c325c` |
| `outputs_real/spatial_sr_replication_fields.npz` | `2c2850616e95e0068b8665661862ba905a879f50c3b280b0cb57252f46276c83` |

No locked artifact was modified.

## 10. Environment

| Item | Value |
|---|---|
| OS | Windows (win32), local enrolled computer |
| Python | 3.11.9 |
| pytest | 9.0.2 |
| CI target | Ubuntu, Python 3.11 |
| Frontend build | Vite/React production build passed (1,257 modules; main JS 1,756.94 kB warning; 41.59 s) |
| Global `pip check` | Fails due unrelated globally installed packages; not the project environment |
| Clean API environment | `pip check` passed; final `CLEAN_API_INSTALL_OK` |

## 11. Remaining limitations

- The full suite was partitioned across five invocations; this is recorded rather than presented as one continuous run.
- CI definitions have not run on GitHub Actions.
- Public API deployment is not safe or certified; local-first is the supported mode.
- Research/HPC dependencies are not a universal fully locked environment.
- No external clinical validation or patient outcome evidence is claimed.
- The full suite has no local `pytest-timeout` plugin; CI uses `--timeout=900`.
- The group-4 wall time was affected by runner interruption.
- `DO NOT PROMOTE` remains in force.

## Reproduce

```bash
python scripts/check_locked_artifacts.py
python scripts/verify_api_install.py
python scripts/check_claims_artifact.py
python -m pytest tests/test_validation_harness.py -q
python -m pytest tests/test_api_security.py -q
python -m pytest tests/test_claims.py -q
python -m pytest tests/ danon/cardio/multiagent/ -q
cd frontend && npm ci && npm run build
```

## Final status

**Release-hardening checks complete; not a clinical release.** All 2,262 collected tests passed across the partitioned suite. The API is local-first, the claims mirrors agree at 74/74, the independent-unit defect is corrected in the audited path, and the locked synthetic benchmarks are unchanged. **Do not promote or publicly deploy.** `clinical_benefit` remains **UNKNOWN**. Public deployment is not certified; local-first remains the supported mode.
