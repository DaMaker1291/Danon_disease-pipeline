"""The research-only boundary is a static invariant, not a promise.

The check is worth having only if its absence is detectable, so each failure is
exercised against a doctored surface rather than trusted to notice.
"""

from __future__ import annotations

from pathlib import Path

from danon.audit.boundary import check_no_actuator_boundary


def _fake_root(tmp_path: Path, api: str, frontend: str | None = None) -> Path:
    (tmp_path / "api_server.py").write_text(api, encoding="utf-8")
    src = tmp_path / "frontend" / "src"
    src.mkdir(parents=True)
    (src / "Panel.tsx").write_text(
        frontend if frontend is not None else "export const Panel = () => null;\n",
        encoding="utf-8",
    )
    return tmp_path


def test_the_real_tree_has_no_actuator_boundary_violation():
    result = check_no_actuator_boundary()
    assert result.supported, result.detail
    assert "can advise, not actuate" in result.detail


def test_an_actuation_route_fails(tmp_path):
    root = _fake_root(
        tmp_path,
        "from fastapi import FastAPI\napp = FastAPI()\n"
        "@app.post('/api/dose')\ndef dose():\n    return {'dose': 1}\n",
    )
    result = check_no_actuator_boundary(root)
    assert result.supported is False
    assert any("actuation path" in problem for problem in result.problems)


def test_a_device_protocol_import_fails(tmp_path):
    root = _fake_root(
        tmp_path,
        "import serial\nfrom fastapi import FastAPI\napp = FastAPI()\n",
    )
    result = check_no_actuator_boundary(root)
    assert result.supported is False
    assert any("imports serial" in problem for problem in result.problems)


def test_web_serial_in_the_frontend_fails(tmp_path):
    root = _fake_root(
        tmp_path,
        "from fastapi import FastAPI\napp = FastAPI()\n",
        "const port = await navigator.serial.requestPort();\n",
    )
    result = check_no_actuator_boundary(root)
    assert result.supported is False
    assert any("navigator.serial" in problem for problem in result.problems)
