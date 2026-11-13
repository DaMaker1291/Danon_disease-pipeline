"""Security and deployment-boundary tests for the research API.

These are contract tests, not a penetration test. They pin the decisions that
matter for release: the app imports, CORS is not a wildcard, legacy endpoints
are quarantined by default, uploads are bounded before parsing, and an optional
bearer token is enforced when configured.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

import api_server


def _client() -> TestClient:
    return TestClient(api_server.app)


def test_api_imports_and_exposes_the_twin_route() -> None:
    assert api_server.app is not None
    assert any(getattr(route, "path", "") == "/api/twin/plan" for route in api_server.app.routes)


def test_cors_is_an_allowlist_not_a_wildcard() -> None:
    client = _client()
    local = client.get(
        "/api/health",
        headers={"Origin": "http://localhost:6006"},
    )
    assert local.headers.get("access-control-allow-origin") in {
        "http://localhost:6006",
        "http://127.0.0.1:6006",
    }
    foreign = client.get(
        "/api/health",
        headers={"Origin": "https://example.invalid"},
    )
    assert foreign.headers.get("access-control-allow-origin") != "*"
    assert foreign.headers.get("access-control-allow-origin") != "https://example.invalid"


def test_legacy_clinical_endpoint_is_quarantined_by_default(monkeypatch) -> None:
    monkeypatch.setattr(api_server, "LEGACY_API_ENABLED", False)
    response = _client().get("/api/clinical")
    assert response.status_code == 410
    assert "quarantined" in response.json()["detail"]


def test_legacy_upload_is_bounded_before_parsing(monkeypatch) -> None:
    monkeypatch.setattr(api_server, "LEGACY_API_ENABLED", True)
    monkeypatch.setattr(api_server, "MAX_LEGACY_UPLOAD_BYTES", 4)
    response = _client().post(
        "/api/upload",
        files={"file": ("too-big.txt", b"abcdef")},
    )
    assert response.status_code == 413


def test_bearer_token_is_required_when_configured(monkeypatch) -> None:
    monkeypatch.setattr(api_server, "API_TOKEN", "test-token")
    client = _client()
    unauthenticated = client.post("/api/twin/plan")
    assert unauthenticated.status_code == 401
    authenticated = client.post(
        "/api/twin/plan",
        headers={"Authorization": "Bearer test-token"},
    )
    assert authenticated.status_code == 422


def test_dosing_search_grid_is_bounded(monkeypatch) -> None:
    monkeypatch.setattr(api_server, "API_TOKEN", "")
    response = _client().post(
        "/api/dosing/plan",
        json={
            "mode": "search",
            "on_days_grid": list(range(1, 20)),
            "cycle_days_grid": list(range(1, 20)),
            "dose_levels_grid": [0.2, 0.4, 0.6, 0.8],
        },
    )
    assert response.status_code == 422
    assert "resource limit" in response.json()["detail"]
