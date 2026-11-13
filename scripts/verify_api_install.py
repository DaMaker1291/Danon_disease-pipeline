#!/usr/bin/env python3
"""Build a throwaway environment from requirements-api.txt and import the API.

This is deliberately a deployment test rather than a test of the developer's
current environment. It catches the failure mode where the API works locally
because a package was installed ad hoc but a clean Render/GitHub runner cannot
import it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS = ROOT / "requirements-api.txt"


def _run(cmd: list[str], *, cwd: Path = ROOT) -> None:
    print("+", " ".join(str(part) for part in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def _python(env_dir: Path) -> Path:
    if os.name == "nt":
        return env_dir / "Scripts" / "python.exe"
    return env_dir / "bin" / "python"


def main() -> int:
    if not REQUIREMENTS.is_file():
        raise SystemExit(f"missing {REQUIREMENTS}")

    with tempfile.TemporaryDirectory(prefix="danon-api-clean-") as tmp:
        env_dir = Path(tmp) / "venv"
        print(f"creating clean environment at {env_dir}", flush=True)
        venv.EnvBuilder(with_pip=True, clear=True).create(env_dir)
        python = _python(env_dir)

        _run([str(python), "-m", "pip", "install", "--upgrade", "pip"])
        _run([str(python), "-m", "pip", "install", "-r", str(REQUIREMENTS)])
        _run([str(python), "-m", "pip", "check"])
        _run(
            [
                str(python),
                "-c",
                "import api_server; "
                "assert api_server.app is not None; "
                "assert len(api_server.app.routes) > 0; "
                "print('API_IMPORT_OK', len(api_server.app.routes))",
            ]
        )
    print("CLEAN_API_INSTALL_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
