# Dependency Audit

**Project:** Project Danon  
**Release-hardening baseline:** `release-hardening-2026-11-13` at `4f30c51804b15f4036e7072d43983f8c9e12c346`  
**Date:** 2026-11-13  
**Status:** API dependency and packaging checks pass in isolated environments. The global developer environment is not a supported dependency set.

## Finding

`api_server.py` imports SciPy through `danon.vector_design.cell_simulator` and related simulation modules, but `requirements-api.txt` did not declare SciPy. A clean API installation therefore failed at import time with `ModuleNotFoundError: No module named 'scipy'`.

The audit's diagnosis was correct. The defect was a runtime dependency declaration failure, not a code defect in the simulator.

## Remediation

- Added `scipy>=1.11.0` to `requirements-api.txt`.
- Added `requirements-api.lock`, generated from a clean Python 3.11 API environment, with pinned versions for reproducible deployment.
- Added `scripts/verify_api_install.py`, which:
  1. creates a fresh virtual environment;
  2. installs `requirements-api.txt` with `--no-input`;
  3. imports `api_server`;
  4. runs `pip check`;
  5. opens the FastAPI application and counts its routes;
  6. exits non-zero on any failure.
- Corrected the README installation command to `pip install -r requirements-api.txt`.
- Added the clean installation to `.github/workflows/release-integrity.yml` as the `api-clean-install` job.
- Replaced the broken legacy `setup.py` with `pyproject.toml`, with separate `api`, `research` and `test` optional dependency groups.
- Added a `danon-reproduce` console entry point and verified it from an installed wheel.

## Evidence

| Check | Result |
|---|---|
| Clean API installation (final rerun) | `CLEAN_API_INSTALL_OK` |
| `api_server` import | Passed in the clean environment |
| `pip check` in the clean API environment | Passed |
| Route inventory | 21 routes |
| Lock file | `requirements-api.lock` |
| Wheel build | Passed: `danon-0.2.0-py3-none-any.whl` and `danon-0.2.0.tar.gz` |
| Wheel import | `IMPORT_OK` |
| `danon-reproduce --help` | Exit 0 |
| Current targeted API security tests | 6 passed |

The clean-environment verifier is the authoritative API installation test. The developer machine's global environment is not: it contains unrelated packages with conflicting pins. A local `pip check` reports conflicts from globally installed packages such as `alpaca-trade-api`, `browser-use`, `crewai`, `google-*`, `opencv-python`, `paddlex` and `streamlit`. Those packages are not part of Project Danon's API or CI environment and are not evidence against the project lock.

## Dependency groups

| Surface | File / mechanism | Purpose |
|---|---|---|
| API runtime | `requirements-api.txt` | Minimal FastAPI, Uvicorn, NumPy, SciPy, Pydantic and multipart runtime |
| API lock | `requirements-api.lock` | Pinned versions from the verified clean environment |
| CI and tests | `requirements-ci.txt` | API requirements plus test, data-science and research imports used by the suite |
| Package core | `pyproject.toml` `dependencies` | NumPy, SciPy, pandas, Pydantic, PyYAML, tqdm, h5py |
| Package API extra | `pyproject.toml` `[project.optional-dependencies].api` | FastAPI, Uvicorn, python-multipart |
| Package research extra | `pyproject.toml` `[project.optional-dependencies].research` | Torch, ESM, Transformers, RDKit, Biopython, scikit-learn, matplotlib |
| Package test extra | `pyproject.toml` `[project.optional-dependencies].test` | pytest and coverage tooling |

## Remaining limitations

- The full research/HPC dependency set (`requirements.txt`) is not a single fully pinned universal lock; it still contains platform-specific and heavyweight optional packages. CI installs the curated `requirements-ci.txt` rather than asserting every research/HPC extra in one universal environment.
- The clean API verifier installs the declared range, not `requirements-api.lock`; the lock is the reproducible pin set and should be used where exact reproduction matters.
- No public deployment manifest remains in the repository. A deployment must install `requirements-api.txt` (or the lock) in its own clean environment and pass `scripts/verify_api_install.py`.
- This audit does not certify native wheels or GPU-specific packages across every OS. The recorded clean environment is Python 3.11 on Windows x64; CI is defined for Ubuntu with Python 3.11.

## Verdict

**API dependency release blocker: resolved.** The API now declares its required runtime dependencies and has a clean, automated installation gate. The repository is not clinically validated and is still marked **DO NOT PROMOTE**.
