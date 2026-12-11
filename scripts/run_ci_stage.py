#!/usr/bin/env python3
"""Run one named CI stage, or verify the stage inventory.

    python scripts/run_ci_stage.py --list
    python scripts/run_ci_stage.py --check
    python scripts/run_ci_stage.py tier1-math-invariants
    python scripts/run_ci_stage.py --all

The stages are explicit file lists in scripts/ci_stages.py, so a result is
reproducible across machines rather than dependent on a shard hash. ``--check``
fails if a test file is added without a stage, assigned twice, or if a stage is
empty.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from ci_stages import STAGES  # noqa: E402


def _test_files() -> list[str]:
    return sorted(path.name for path in (ROOT / "tests").glob("test_*.py"))


def check_inventory() -> int:
    assigned = [Path(path).name for paths in STAGES.values() for path in paths]
    counts = Counter(assigned)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    missing = sorted(set(_test_files()) - set(assigned))
    unknown = sorted(set(assigned) - set(_test_files()))
    empty = sorted(name for name, paths in STAGES.items() if not paths)
    if duplicates or missing or unknown or empty:
        print("CI_STAGE_INVENTORY_FAILED", flush=True)
        if duplicates:
            print(f"  assigned more than once: {duplicates}", flush=True)
        if missing:
            print(f"  missing from every stage: {missing}", flush=True)
        if unknown:
            print(f"  named but absent: {unknown}", flush=True)
        if empty:
            print(f"  empty stage: {empty}", flush=True)
        return 1
    print(
        f"CI_STAGE_INVENTORY_OK stages={len(STAGES)} files={len(assigned)}",
        flush=True,
    )
    return 0


def run_stage(stage: str) -> int:
    files = STAGES.get(stage)
    if files is None:
        print(f"unknown stage {stage!r}; use --list", flush=True)
        return 2
    cmd = [sys.executable, "-m", "pytest", *files, "-q"]
    # Local runs have no pytest-timeout plugin; CI sets this so a hung stage
    # fails rather than running until the job timeout.
    timeout = os.environ.get("DANON_PYTEST_TIMEOUT")
    if timeout:
        cmd.extend(["--timeout", timeout])
    print(f"{stage}: {' '.join(files)}", flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main(argv: list[str]) -> int:
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__, flush=True)
        return 0
    if argv[0] == "--list":
        for name, files in STAGES.items():
            print(f"{name}: {len(files)}", flush=True)
        return 0
    if argv[0] == "--check":
        return check_inventory()
    if argv[0] == "--all":
        failures = [name for name in STAGES if run_stage(name) != 0]
        if failures:
            print(f"CI_STAGES_FAILED {failures}", flush=True)
            return 1
        print("CI_STAGES_OK", flush=True)
        return 0
    return run_stage(argv[0])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
