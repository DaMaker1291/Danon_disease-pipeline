#!/usr/bin/env python3
"""Verify the locked synthetic artifacts have not changed.

The manifest is the release lock. Do not edit it to accommodate a changed
artifact; investigate the change and obtain an explicit scientific decision.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "LOCKED_ARTIFACTS.sha256"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    problems: list[str] = []
    checked = 0
    for raw in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split(None, 1)
        path = ROOT / rel.strip()
        if not path.is_file():
            problems.append(f"missing: {rel}")
            continue
        actual = sha256(path)
        checked += 1
        if actual != expected:
            problems.append(f"changed: {rel} expected={expected} actual={actual}")
    if problems:
        print("LOCKED_ARTIFACTS_FAILED", flush=True)
        for problem in problems:
            print("  " + problem, flush=True)
        return 1
    print(f"LOCKED_ARTIFACTS_OK checked={checked}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
