"""Static no-actuator / research-only boundary invariant.

The repository is a research simulator. It may *describe* a dose, but it must
never be able to write one to a patient-connected device. This check enforces
that boundary statically on the two surfaces that could grow an actuator:

  * ``api_server.py`` -- no device-protocol imports and no HTTP route whose
    path is an actuation verb (dose / pump / actuate / infuse / dispense /
    administer / deliver / device);
  * ``frontend/src`` -- no Web Serial / Web Bluetooth access and no
    device-actuation call.

It is deliberately narrow. A benign mention of "dose" in a chart label is not
an actuator; an import of ``serial`` or a route ``POST /api/dose`` is. The
check fails closed: a missing surface is reported, not skipped.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

#: Modules that speak to physical hardware. None of them belongs in a research
#: web app, and importing one is how a simulator becomes an actuator.
FORBIDDEN_PYTHON_IMPORTS = frozenset(
    {
        "serial",
        "paho",
        "pymodbus",
        "gpiozero",
        "RPi",
        "bleak",
        "usb",
        "pyvesc",
        "can",
        "smbus",
        "spidev",
    }
)

#: Route segments that would turn an endpoint into a device command.
#: ``dosing/plan`` is a simulation plan and is deliberately allowed: the
#: dangerous shape is a route that writes a dose (``/api/dose``, a pump command,
#: an infusion or a dispense), not the noun "dosing" itself.
FORBIDDEN_ROUTE_SEGMENT = re.compile(
    r"(?:^|/)(?:dose|pump|actuat\w*|infus\w*|dispens\w*|administer\w*|deliver\w*|device\w*)(?:/|$)",
    re.IGNORECASE,
)

#: Frontend capabilities that reach a device from the browser.
FORBIDDEN_FRONTEND_TOKENS: Tuple[str, ...] = (
    "navigator.serial",
    "navigator.bluetooth",
    "WebSerial",
    "requestPort",
    "startInfusion",
    "sendDose",
    "dispenseDose",
    "actuateDevice",
)

_FRONTEND_SUFFIXES = frozenset({".ts", ".tsx", ".js", ".jsx"})


@dataclass(frozen=True)
class BoundaryResult:
    supported: bool
    detail: str
    problems: Tuple[str, ...] = ()


def _scan_api(path: Path) -> list[str]:
    problems: list[str] = []
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in FORBIDDEN_PYTHON_IMPORTS:
                    problems.append(f"{path.name}: imports {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in FORBIDDEN_PYTHON_IMPORTS:
                problems.append(f"{path.name}: imports from {node.module}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if not isinstance(fn, ast.Attribute):
                continue
            if fn.attr not in {"get", "post", "put", "delete", "patch", "websocket"}:
                continue
            if not node.args or not isinstance(node.args[0], ast.Constant):
                continue
            route = node.args[0].value
            if isinstance(route, str) and FORBIDDEN_ROUTE_SEGMENT.search(route):
                problems.append(f"{path.name}: route {route!r} is an actuation path")
    return problems


def _scan_frontend(directory: Path) -> list[str]:
    problems: list[str] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix not in _FRONTEND_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_FRONTEND_TOKENS:
            if token in text:
                problems.append(f"{path.relative_to(directory.parent.parent)}: {token}")
    return problems


def check_no_actuator_boundary(root: Optional[Path] = None) -> BoundaryResult:
    """Fail if the API or frontend can reach a physical actuator."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    problems: list[str] = []

    api = root / "api_server.py"
    if not api.exists():
        problems.append("api_server.py is missing; the boundary cannot be checked")
    else:
        try:
            problems.extend(_scan_api(api))
        except SyntaxError as exc:
            problems.append(f"api_server.py is not parseable: {exc}")

    frontend = root / "frontend" / "src"
    if not frontend.is_dir():
        problems.append("frontend/src is missing; the boundary cannot be checked")
    else:
        problems.extend(_scan_frontend(frontend))

    if problems:
        return BoundaryResult(
            supported=False,
            detail=(
                "the research-only boundary is broken: the API or frontend can "
                "reach a physical actuator"
            ),
            problems=tuple(problems),
        )
    return BoundaryResult(
        supported=True,
        detail=(
            "no device-protocol imports, no actuation route, and no Web Serial / "
            "Web Bluetooth access in api_server.py or frontend/src; the app can "
            "advise, not actuate"
        ),
    )
