"""Check, live, which outcome fields each candidate cohort actually publishes.

The catalog in ``danon/regulatory_evidence.py`` says a study "supports an
association". That is only true if the study publishes an endpoint. This probe
asks cBioPortal for every study's clinical-attribute list and records which
outcome fields are present, so the claim is checked against the release rather
than remembered from a paper.

It records, per study: the attribute list size, every attribute whose id or
display name looks like an outcome (survival, progression, response), and the
exact URL each answer came from. A study that fails to answer is recorded as
``fetched: false`` with its status, never silently dropped.

Run:  python -u _regulatory_sources_probe.py
Writes: outputs_real/regulatory_sources_probe.json
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

API = "https://www.cbioportal.org/api"

#: The studies the catalog makes a capacity claim about.
STUDIES = [
    "bm_nsclc_mskcc_2023",
    "nsclc_ctdx_msk_2022",
    "luad_mskimpact_2021",
    "luad_tcga_pan_can_atlas_2018",
    "msk_met_2021",
]

#: Field-name fragments that mark a clinical attribute as an endpoint. Kept
#: deliberately narrow: `OS_` and `PFS_`-prefixed ids, plus explicit words.
#: Anything else is left out rather than lumped in, so the presence list is a
#: measurement and not a guess.
OUTCOME_MARKERS = (
    "OS_",
    "OS_MONTHS",
    "OS_STATUS",
    "PFS_",
    "DFS_",
    "DSS_",
    "PFI",
    "SURVIVAL",
    "PROGRESSION",
    "RESPONSE",
)

TIMEOUT = 60
RETRIES = 3


def get(url: str):
    """GET JSON with a bounded retry; returns (status, payload_or_text)."""
    last = None
    for attempt in range(RETRIES):
        req = urllib.request.Request(
            url, headers={"Accept": "application/json", "User-Agent": "danon-regulatory-probe"}
        )
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            last = f"HTTP {exc.code}: {body}"
            if exc.code in (400, 404):
                return exc.code, body  # not transient; a wrong study id
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(1.5 * (attempt + 1))
    return 0, last or "unknown failure"


def probe_study(study_id: str) -> dict:
    url = f"{API}/studies/{study_id}/clinical-attributes"
    status, payload = get(url)
    entry = {
        "study_id": study_id,
        "url": url,
        "fetched": status == 200 and isinstance(payload, list),
        "http_status": status,
        "n_attributes": 0,
        "outcome_fields_present": [],
        "outcome_fields_absent_but_expected": [],
        "supports_association": False,
    }
    if not entry["fetched"]:
        entry["error"] = str(payload)[:300]
        return entry

    attrs = [a.get("clinicalAttributeId", "") for a in payload if isinstance(a, dict)]
    entry["n_attributes"] = len(attrs)

    present = []
    for attr in attrs:
        up = attr.upper()
        if any(marker in up for marker in OUTCOME_MARKERS):
            present.append(attr)
    entry["outcome_fields_present"] = sorted(dict.fromkeys(present))

    # What an association needs at minimum: a time and an event field.
    has_time = any(
        any(k in a.upper() for k in ("_MONTHS", "_DAYS", "_YEARS"))
        and ("OS" in a.upper() or "PFS" in a.upper() or "SURVIVAL" in a.upper())
        for a in attrs
    )
    has_event = any(
        "STATUS" in a.upper() and ("OS" in a.upper() or "PFS" in a.upper() or "SURVIVAL" in a.upper())
        for a in attrs
    )
    entry["has_time_field"] = has_time
    entry["has_event_field"] = has_event
    entry["supports_association"] = bool(has_time and has_event)

    missing = []
    if not has_time:
        missing.append("a survival time field (OS_MONTHS/OS_DAYS)")
    if not has_event:
        missing.append("a survival event field (OS_STATUS)")
    entry["outcome_fields_absent_but_expected"] = missing
    return entry


def main() -> int:
    print(f"probing {len(STUDIES)} studies at {API}\n")
    studies = []
    for study_id in STUDIES:
        entry = probe_study(study_id)
        studies.append(entry)
        if entry["fetched"]:
            print(
                f"  {study_id}: {entry['n_attributes']} attributes, "
                f"{len(entry['outcome_fields_present'])} outcome field(s), "
                f"association-capable={entry['supports_association']}"
            )
            for field in entry["outcome_fields_present"][:8]:
                print(f"      - {field}")
        else:
            print(f"  {study_id}: FAILED ({entry.get('error', '')[:90]})")

    summary = {
        "n_probed": len(studies),
        "n_fetched": sum(1 for s in studies if s["fetched"]),
        "n_association_capable": sum(1 for s in studies if s["supports_association"]),
        "studies_with_endpoint_fields": [
            s["study_id"] for s in studies if s["supports_association"]
        ],
    }

    record = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "api": API,
        "source": (
            "cBioPortal REST API v2 -- /studies/{id}/clinical-attributes for each "
            "candidate cohort; records the attribute list each release publishes, "
            "not what its paper discusses"
        ),
        "outcome_markers": list(OUTCOME_MARKERS),
        "studies": studies,
        "outcome_field_summary": summary,
        "limits": [
            "an attribute being listed means the study declares the field; it does "
            "not mean the field is populated for every patient, and missingness "
            "must be read from data_clinical_patient before any model uses it",
            "a field name matching a marker is not a validation of its time origin: "
            "MSK releases can measure OS from sequencing rather than diagnosis",
            "study-level listing is not a licence to redistribute: the access "
            "column in danon.regulatory_evidence.DATA_SOURCES governs use",
            "nothing here tests whether the triage changes a decision or an outcome",
        ],
        "what_this_cannot_show": [
            "that any cohort contains the triage's own output",
            "that an association found in these cohorts would be causal",
            "that a listed endpoint is complete enough for a pre-specified analysis",
            "anything about a patient",
        ],
    }

    with open("outputs_real/regulatory_sources_probe.json", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
        fh.write("\n")

    print(f"\n{summary['n_fetched']}/{summary['n_probed']} studies answered; "
          f"{summary['n_association_capable']} publish a time+event endpoint")
    print("wrote outputs_real/regulatory_sources_probe.json")
    return 0 if summary["n_fetched"] else 1


if __name__ == "__main__":
    sys.exit(main())
