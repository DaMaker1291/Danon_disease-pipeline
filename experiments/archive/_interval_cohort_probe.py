"""
Which public cohorts can even TEST the interval between two draws?

WHY THIS EXISTS
---------------
The paired GLASS release has no date column, so the single strongest covariate
for how far a fraction moves -- how long the two draws were apart -- cannot be a
feature there. That is a fact about one release, and on its own it says nothing
about the field. This probe asks the wider question across every study cBioPortal
exposes:

  1. does the study publish a DATE / DAY / TIME / INTERVAL clinical attribute?
  2. does it sequence more than one specimen per patient (so a pair exists)?
  3. does its mutation data carry read counts (so an allele fraction can be
     computed rather than inferred from a stated VAF)?

All three are required. A cohort with dates but one specimen per patient has no
interval; a cohort with pairs but no read counts cannot be scored by the
forecast's own definition of an allele fraction.

Every response is cached and digested, so the census is replayable and the
shipping module can read it without the network. The probe REPORTS what exists;
it does not claim that a qualifying cohort would produce a positive result.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone

BASE = "https://www.cbioportal.org/api"
CACHE = os.path.join("data", "cbioportal_interval_cache")
OUT = os.path.join("outputs_real", "interval_cohort_census.json")

DATE_TOKENS = ("DATE", "DAYS", "TIME", "INTERVAL", "MONTH")

#: A collection date is the only date that can bound an interval. The first
#: pass counted any date-like attribute and marked studies with OS_MONTHS or
#: AGE_IN_DAYS as candidates -- survival and age are not specimen dates, and a
#: census that conflated them would report hundreds of "qualifying" cohorts that
#: cannot carry an interval at all.
COLLECTION_TOKENS = ("COLLECTION", "SPECIMEN", "SAMPLE", "BIOPSY", "RESECTION")
NOT_A_COLLECTION = (
    "FOLLOWUP",
    "FOLLOW_UP",
    "DEATH",
    "EVENT",
    "AGE",
    "DIAGNOSIS",
    "SURGERY",
    "TREATMENT",
    "RECURRENCE",
    "PROGRESSION",
    "DFS",
    "OS_",
)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _get(path: str, *, optional: bool = False) -> tuple[object, dict]:
    url = f"{BASE}{path}"
    os.makedirs(CACHE, exist_ok=True)
    key = _digest(url)
    cached_path = os.path.join(CACHE, f"{key}.json")
    if os.path.exists(cached_path):
        with open(cached_path, encoding="utf-8") as fh:
            cached = json.load(fh)
        return cached["payload"], {
            "url": url,
            "source": "cache",
            "payload_sha256": cached["payload_sha256"],
            "n_records": cached["n_records"],
        }
    request = urllib.request.Request(url, headers={"accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read().decode("utf-8")
    except urllib.error.URLError as exc:
        if optional:
            body = "[]"
        else:
            raise SystemExit(f"fetch failed for {url}: {exc}") from exc
    payload = json.loads(body)
    record = {
        "payload": payload,
        "payload_sha256": _digest(body),
        "n_records": len(payload) if isinstance(payload, list) else 1,
    }
    with open(cached_path, "w", encoding="utf-8") as fh:
        json.dump(record, fh)
    return payload, {
        "url": url,
        "source": "network",
        "payload_sha256": record["payload_sha256"],
        "n_records": record["n_records"],
    }


def _date_like(attribute_ids) -> list:
    return sorted(
        a for a in attribute_ids if any(t in str(a).upper() for t in DATE_TOKENS)
    )


def _collection_like(attributes) -> list:
    """SAMPLE-level attributes that name a specimen's collection time.

    Tight on purpose: a study that publishes overall survival in months is not a
    study that publishes when a specimen was taken, and the difference decides
    whether an interval can be computed at all.
    """
    out = []
    for attribute in attributes:
        if not isinstance(attribute, dict) or attribute.get("patientAttribute"):
            continue
        name = str(attribute.get("clinicalAttributeId") or "").upper()
        if not any(t in name for t in DATE_TOKENS):
            continue
        if not any(t in name for t in COLLECTION_TOKENS):
            continue
        if any(t in name for t in NOT_A_COLLECTION):
            continue
        out.append(attribute.get("clinicalAttributeId"))
    return sorted(out)


def main() -> dict:
    studies, studies_record = _get("/studies")
    fetches = [studies_record]
    studies = [s for s in studies if isinstance(s, dict)]
    print(f"studies listed: {len(studies)}", flush=True)

    rows = []
    for index, study in enumerate(studies, 1):
        study_id = study.get("studyId")
        if not study_id:
            continue
        attrs, attr_record = _get(f"/studies/{study_id}/clinical-attributes", optional=True)
        fetches.append(attr_record)
        ids = [a.get("clinicalAttributeId") for a in attrs if isinstance(a, dict)]
        dated = _date_like(ids)
        rows.append(
            {
                "study_id": study_id,
                "name": study.get("name"),
                "cancer_type": study.get("cancerTypeId"),
                "sequenced_samples": study.get("sequencedSampleCount"),
                "all_samples": study.get("allSampleCount"),
                "n_attributes": len(ids),
                "date_like_attributes": dated,
                "sample_collection_attributes": _collection_like(attrs),
                "patient_level_dates": [
                    a.get("clinicalAttributeId")
                    for a in attrs
                    if isinstance(a, dict)
                    and a.get("patientAttribute")
                    and a.get("clinicalAttributeId") in set(dated)
                ],
            }
        )
        if index % 40 == 0:
            print(f"  scanned {index}/{len(studies)}", flush=True)

    dated_studies = [r for r in rows if r["date_like_attributes"]]
    # The stricter test: a SAMPLE-level collection time. Only these are probed
    # further, because only these can put two draws on a time axis.
    collection_studies = [r for r in rows if r["sample_collection_attributes"]]
    print(
        f"studies with a date-like attribute: {len(dated_studies)}; "
        f"with a SAMPLE-level collection time: {len(collection_studies)}",
        flush=True,
    )
    dated_studies = collection_studies

    # Only the studies that could carry an interval are probed further: more
    # specimens than patients, and mutation read counts.
    candidates = []
    for row in dated_studies:
        study_id = row["study_id"]
        samples, sample_record = _get(f"/studies/{study_id}/samples", optional=True)
        fetches.append(sample_record)
        by_patient = {}
        for sample in samples if isinstance(samples, list) else []:
            if isinstance(sample, dict):
                by_patient.setdefault(sample.get("patientId"), []).append(sample.get("sampleId"))
        multi = {p: s for p, s in by_patient.items() if len(s) > 1}
        row["n_patients"] = len(by_patient)
        row["n_patients_with_multiple_samples"] = len(multi)
        row["max_samples_per_patient"] = max((len(s) for s in by_patient.values()), default=0)

        profiles, profile_record = _get(
            f"/studies/{study_id}/molecular-profiles", optional=True
        )
        fetches.append(profile_record)
        mutation_profiles = [
            p.get("molecularProfileId")
            for p in profiles
            if isinstance(p, dict) and p.get("molecularAlterationType") == "MUTATION_EXTENDED"
        ]
        row["mutation_profiles"] = mutation_profiles[:3]

        read_counts = None
        # Only probe the mutation table when the study could plausibly supply an
        # evaluable number of pairs. READ-COUNT AVAILABILITY is a property of
        # the study's upload, not of one patient, so it is read off a handful of
        # specimens rather than the whole study projection: some of those are
        # tens of megabytes, and a truncated 19 MB download is not evidence that
        # a study lacks read counts. The probe sample is fixed (the first three
        # multi-sample patients in id order) so the answer is reproducible.
        if mutation_profiles and row["n_patients_with_multiple_samples"] >= 20:
            profile = mutation_profiles[0]
            probe_samples = [
                sample_id
                for patient in sorted(multi)[:3]
                for sample_id in sorted(s for s in multi[patient] if s)
            ]
            body = json.dumps({"sampleIds": probe_samples}).encode("utf-8")
            url = f"{BASE}/molecular-profiles/{profile}/mutations/fetch?projection=SUMMARY"
            key = _digest(url + body.decode("utf-8"))
            path = os.path.join(CACHE, f"{key}.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    cached = json.load(fh)
                mutations = cached["payload"]
                source = "cache"
                payload_digest = cached["payload_sha256"]
            else:
                request = urllib.request.Request(
                    url,
                    data=body,
                    headers={"accept": "application/json", "Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(request, timeout=90) as response:
                        raw_body = response.read().decode("utf-8")
                    mutations = json.loads(raw_body)
                    source = "network"
                    payload_digest = _digest(raw_body)
                    with open(path, "w", encoding="utf-8") as fh:
                        json.dump(
                            {
                                "payload": mutations,
                                "payload_sha256": payload_digest,
                                "n_records": len(mutations),
                            },
                            fh,
                        )
                except (urllib.error.URLError, http.client.HTTPException, ValueError) as exc:
                    # A failed FETCH is not an empty cohort: it is recorded as
                    # failed and the study stays unqualified rather than being
                    # scored as if it had published no read counts.
                    print(f"    mutation probe failed for {study_id}: {type(exc).__name__}", flush=True)
                    mutations = []
                    source = f"failed:{type(exc).__name__}"
                    payload_digest = ""
            fetches.append(
                {
                    "url": url,
                    "source": source,
                    "payload_sha256": payload_digest,
                    "n_records": len(mutations) if isinstance(mutations, list) else 0,
                }
            )
            counted = sum(
                1
                for m in (mutations if isinstance(mutations, list) else [])
                if isinstance(m, dict)
                and isinstance(m.get("tumorAltCount"), int)
                and isinstance(m.get("tumorRefCount"), int)
            )
            read_counts = {
                "probe_sample_ids": probe_samples,
                "n_mutation_rows": len(mutations) if isinstance(mutations, list) else 0,
                "n_rows_with_read_counts": counted,
                "share_with_read_counts": (
                    counted / len(mutations) if isinstance(mutations, list) and mutations else None
                ),
            }
        row["read_counts"] = read_counts
        row["can_carry_an_interval"] = bool(
            row["n_patients_with_multiple_samples"] > 0
            and read_counts
            and read_counts["share_with_read_counts"]
            and row["date_like_attributes"]
        )
        candidates.append(row)
        print(
            f"  {study_id}: {row['n_patients']} patients, "
            f"{row['n_patients_with_multiple_samples']} with >1 sample, "
            f"reads={read_counts and round(read_counts['share_with_read_counts'] or 0, 2)}, "
            f"dated={row['date_like_attributes'][:2]}",
            flush=True,
        )

    record = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": f"cBioPortal REST API v2 ({BASE}); one digested request per resource",
        "n_studies_scanned": len(rows),
        "n_studies_with_date_like_attribute": len(dated_studies),
        "requirement": (
            "a SAMPLE-level collection date, more than one specimen per "
            "patient, and mutation read counts: all three, or an interval "
            "cannot be computed from the public record"
        ),
        "n_studies_probed_further": len(candidates),
        "n_studies_that_can_carry_an_interval": sum(
            1 for c in candidates if c["can_carry_an_interval"]
        ),
        "candidates": candidates,
        "all_studies": rows,
        "date_tokens": list(DATE_TOKENS),
        "limits": [
            "a date-like attribute is not necessarily a specimen collection date: "
            "it may be diagnosis, surgery, treatment start or last follow-up",
            "multiple samples per patient does not mean two specimens with "
            "mutation data, and a sample list may include normal or derived samples",
            "read counts in the mutation projection are what an allele fraction "
            "needs; a study that only publishes a stated VAF cannot be scored here",
            "qualifying would mean the interval CAN be tested, not that it helps",
        ],
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    with open(os.path.join(CACHE, "fetches.json"), "w", encoding="utf-8") as fh:
        json.dump(fetches, fh)

    print(
        f"\n{record['n_studies_with_date_like_attribute']} dated studies; "
        f"{record['n_studies_that_can_carry_an_interval']} can carry an interval",
        flush=True,
    )
    print(f"wrote {OUT}")
    return record


if __name__ == "__main__":
    main()
