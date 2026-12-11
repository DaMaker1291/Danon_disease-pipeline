"""Run the bounded public GBM multi-modal suite and write the JSON report.

    python scripts/run_public_gbm_benchmark.py
    python scripts/run_public_gbm_benchmark.py --fixtures tests/fixtures/public_gbm

Exit code is 0 only when every modality passes and the fixture hashes match the
committed manifest. A refused modality is reported, never silently skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from danon.benchmarks.public_gbm.runner import run_public_gbm_suite  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Public GBM multi-modal benchmark suite")
    parser.add_argument("--fixtures", default="tests/fixtures/public_gbm")
    parser.add_argument("--out", default="outputs/public_gbm_benchmark.json")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    report = run_public_gbm_suite(args.fixtures)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    if not args.quiet:
        print(f"suite_status={report['suite_status']} total_runtime_s={report['total_runtime_s']}")
        print(f"fixtures.manifest_verified={report['fixtures']['manifest_verified']}")
        for name, modality in report["modalities"].items():
            print(
                f"  {name}: {modality['status']} "
                f"({modality['runtime_s']:.4f} s)"
            )
        for claim in report["claims"]:
            mark = "PASS" if claim["supported"] else "REFUSED"
            print(f"  [{mark}] {claim['id']}")
        print(f"wrote {out}")
    return 0 if report["suite_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
