#!/usr/bin/env python3
"""Fail when the API or frontend can reach a physical actuator.

    python scripts/check_no_actuator_boundary.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from danon.audit.boundary import check_no_actuator_boundary  # noqa: E402


def main() -> int:
    result = check_no_actuator_boundary(ROOT)
    if not result.supported:
        print("NO_ACTUATOR_BOUNDARY_FAILED", flush=True)
        for problem in result.problems:
            print(f"  {problem}", flush=True)
        return 1
    print(f"NO_ACTUATOR_BOUNDARY_OK {result.detail}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
