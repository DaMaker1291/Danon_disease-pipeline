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

## 5. CI — DEFINED, LOCALLY EXECUTED (tier1, claims gate, boundary, inventory)

`.github/workflows/release-integrity.yml` defines separate jobs for:

1. the static no-actuator research boundary;
2. locked-artifact integrity;
3. clean API install/import;
4. live claims audit and mirror consistency;
5. scientific validation harness;
6. five named Python test stages (`tier1`–`tier4` plus `claims-live-audit`);
7. the test-stage inventory check;
8. package build and console entry point;
9. frontend production build.

The workflow itself has not been executed on GitHub Actions. Locally executed: `tier1-math-invariants` (**365 passed in 197.91 s**), the claims integrity gate (`CLAIMS_INTEGRITY_OK claims=74 failed=0`, mirror SHA-256 `97d3e103...`), the claims pytest (**124 passed in 487.46 s**), the no-actuator boundary, and the five-stage inventory (5 stages / 91 test files). Not executed: `tier2`–`tier4`, the package/frontend builds, and the GitHub runner.

## 6. Full Python suite — LOCAL EVIDENCE

The suite was partitioned into four groups plus the claims module, because the complete single-process run and the claims module are long-running. All groups were executed to completion.

The historical local run was partitioned into four runtime groups plus the claims module: **538 + 572 + 504 + 524 + 124 = 2,262 passed**, with 2,262 collected. Those partitions were a runtime workaround, not a checked partition.

CI now runs **five named, deterministic stages** whose membership is the explicit file lists in `scripts/ci_stages.py`: **19 + 27 + 16 + 28 + 1 = 91 test files**. `python scripts/run_ci_stage.py --check` fails if a test file is added without a stage or assigned twice, so the stage split is total and disjoint. The historical partition counts are not the stage counts, and this report does not present them as if they were.

The historical Group 4 wall-clock duration was not a clean benchmark: the local runner was interrupted and resumed during the run. The historical test result itself was `524 passed`. The long duration is reported rather than hidden.

**Full-suite result: PASS — 2,262 collected, 2,262 passed, 0 failed.** This is the historical five-partition local evidence; the five named stages are the deterministic CI partition, and their per-stage counts are recorded by `scripts/run_ci_stage.py` rather than inferred from the historical groups.

The Phase-1 local evidence is separate: `tier1` is 365 passed, the claims gate is 74/74 and the claims pytest is 124 passed. None is a re-run of the historical 2,262-test suite.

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

- The local full-suite evidence is the historical five-partition run (2,262 passed); CI now runs five named stages, whose membership is checked by `scripts/run_ci_stage.py --check`. The stage file counts are not the historical partition counts.
- The static no-actuator boundary is checked in CI and by the publication gate; it is a code invariant, not evidence of clinical safety.
- CI definitions have not run on GitHub Actions. Locally, `tier1`, the claims gate, the claims pytest (**124 passed**), the boundary check and the stage inventory have run; `tier2`–`tier4` have not.
- Public API deployment is not safe or certified; local-first is the supported mode.
- Research/HPC dependencies are not a universal fully locked environment.
- No external clinical validation or patient outcome evidence is claimed.
- Local runs have no `pytest-timeout` plugin. CI exports `DANON_PYTEST_TIMEOUT=900` for the stage runner and keeps `--timeout=900`; that does not change the historical 1,192-second run.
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
python scripts/run_ci_stage.py --all
cd frontend && npm ci && npm run build
```

## Final status

**Phase-1 hygiene complete; not a clinical release.** In the historical five-partition run, all 2,262 collected tests passed. Phase-1 local evidence is separate: tier1 365 passed, the claims gate 74/74 and the claims pytest 124 passed. The API is local-first, the claims mirrors agree at 74/74, the independent-unit defect is corrected in the audited path, and the locked synthetic benchmarks are unchanged. **Do not promote or publicly deploy.** `clinical_benefit` remains **UNKNOWN**. Public deployment is not certified; local-first remains the supported mode.
