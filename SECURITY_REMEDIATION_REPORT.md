# Security Remediation Report

**Project:** Project Danon  
**Baseline:** `release-hardening-2026-11-13` at `4f30c51804b15f4036e7072d43983f8c9e12c346`  
**Date:** 2026-11-13  
**Deployment intent:** local-first research API; no public backend deployment is shipped or certified.

## Finding

The previous API posture was unsafe for an untrusted network:

- unrestricted wildcard CORS;
- expensive simulation routes callable without authentication;
- no request-rate or concurrent-job bound;
- legacy upload handling that read an unbounded payload before enforcing a size check;
- legacy clinical/vector-design surfaces exposed by default;
- a public deployment manifest (`render.yaml`) implying a public service.

The API was not authenticated by default and had no supported public deployment story.

## Decision

Project Danon's API is **local-first and private by default**. Public deployment is an explicit operator decision, not a supported default. The public `render.yaml` was deleted. The application now binds `127.0.0.1` unless `HOST` is set explicitly.

## Implemented controls

### Network and authentication

- Default bind is `127.0.0.1:8000`; `HOST` is an explicit opt-in.
- Non-loopback startup without `DANON_API_TOKEN` raises an error and refuses to start.
- When a bearer token is configured, every `/api/*` route except `/api/health` requires `Authorization: Bearer <token>`, compared with `secrets.compare_digest`.
- With no token, requests from a non-loopback client are rejected with `401`; loopback/test clients remain usable for local development.
- `WWW-Authenticate: Bearer` is returned on authentication failures.
- No credentials are stored in the repository. The token is read only from the process environment.

### CORS

- Wildcard CORS is removed.
- The default allowlist is `http://localhost:6006`, `http://127.0.0.1:6006`, `http://localhost:5173`, `http://127.0.0.1:5173`.
- An operator can set `DANON_CORS_ORIGINS` to a comma-separated explicit list. No wildcard is accepted by the default configuration.
- Only `GET`, `POST`, `OPTIONS` and the `Content-Type`/`Authorization` headers are allowed.

### Resource limits

- Per-client sliding-window rate limit: 120 requests per 60 seconds by default, configurable with `DANON_RATE_LIMIT_REQUESTS`.
- Concurrent expensive jobs are bounded by `DANON_MAX_CONCURRENT_JOBS` (default 2) using a process-local semaphore.
- Expensive routes covered by the job semaphore: `/api/run-pipeline`, `/api/dosing/plan`, `/api/twin/plan`.
- Exhausted job capacity returns `429` rather than queueing unbounded work.
- The dosing search grid and day horizon are capped; the report-triage text is capped at 20,000 characters.

### Upload handling

- Legacy `/api/upload` is capped at 16 MiB.
- `/api/twin/plan` is capped at 64 MiB.
- Both readers now consume the upload in 64 KiB chunks and abort with `413` as soon as the cap is crossed. The limit is enforced while reading, not only after a full buffer has been assembled.
- NIfTI validation and the total-voxel check occur before expensive planning.
- Upload parsing failures return explicit `4xx` errors rather than running the pipeline.

### Legacy quarantine

The following routes return `410 Gone` by default:

- `/api/run-pipeline`
- `/api/electrostatics`
- `/api/microfluidics`
- `/api/clinical`
- `/api/upload`
- all `/api/esm/*`
- all `/api/phase/*`

They are enabled only when `DANON_ENABLE_LEGACY_VECTOR_API=1` is explicitly set. The clinical route is hard-coded synthetic output and must not be represented as observed patient evidence. The tumour-twin and dossier routes remain available under the same local-first policy.

## Verification

`tests/test_api_security.py` passes **7/7**:

- CORS is an allowlist, not a wildcard.
- `/api/clinical` is quarantined by default.
- Legacy upload is bounded before parsing.
- Bearer authentication is enforced when configured.
- Dosing search input is bounded.
- Local health/route behavior remains available.
- A remote client without a token receives `401`; the wildcard-bind startup guard refuses to start without `DANON_API_TOKEN`.

The clean API installation is separately verified by `scripts/verify_api_install.py`; it reports `CLEAN_API_INSTALL_OK` with 21 routes and a clean `pip check` in the isolated environment.

## Explicitly not certified

This report does **not** claim that public deployment is safe. The following remain operator responsibilities or unresolved risks:

- **No TLS termination is provided here.** Public exposure requires a TLS reverse proxy or platform with a valid certificate.
- The rate limiter is **per process and in-memory**. Multiple workers or replicas require a shared limiter or upstream gateway rate limiting.
- The job semaphore is also **per process**; it does not bound aggregate work across replicas.
- Authentication is a single static bearer token, not per-user identity, rotation, expiry or audit logging.
- There is no malware scanning, content disarm, or streaming-to-disk quarantine for uploads; validated uploads are still held in memory within the declared cap.
- A reverse proxy can make all clients appear loopback; operators must enforce authentication at the proxy or configure a token.
- No penetration test, fuzzing campaign, or public-network load test was performed.
- `/api/health` is intentionally unauthenticated and can disclose service liveness.
- The clinical output remains synthetic and must not be used as patient evidence.

## Verdict

**Local-first API security posture: implemented and tested.** The prior wildcard/unbounded public exposure is removed. **Public deployment is not certified**; the repository remains **DO NOT PROMOTE** and `clinical_benefit` remains **UNKNOWN**.
