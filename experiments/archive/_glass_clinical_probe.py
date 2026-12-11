"""
Fetch GLASS clinical attributes once, with digests, and record what they cover.

WHY THIS EXISTS
---------------
The evolution forecast predicts what a later specimen looks like from an earlier
one. Two features would move that prediction most: how long the interval was,
and what treatment the tumour was under. Neither is in the mutation cache, so
before claiming the forecast is as good as the data allows, the clinical side of
the same public study has to be read rather than assumed.

This probe answers three questions and writes them down:

  * which clinical attributes the study PUBLISHES at all (so the absence of a
    collection-date column is a recorded fact, not an oversight);
  * how many patients carry a value for each attribute -- a column that exists
    but is empty is not a covariate;
  * which patients are matched to the paired-spectimen cohort the forecast is
    scored on, and how many of those have an evaluable exposure flag.

Every request is digested and cached, so the record can be replayed offline,
and the shipping module reads the record rather than the network.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

BASE = "https://www.cbioportal.org/api"
STUDY = "difg_glass"
CACHE_DIR = os.path.join("data", "glass_paired", "clinical_cache")
OUT = os.path.join("outputs_real", "glass_clinical_probe.json")

#: Patient-level attributes that could inform a forecast, and why each is here.
#: A column that turns out to be mostly empty is reported with its coverage, not
#: dropped: "the study publishes it and 4% of patients carry a value" is a
#: different fact from "the study does not publish it".
PATIENT_ATTRIBUTES = {
    "TREATMENT_TMZ": "temozolomide exposure: the mutagenic pressure a glioma evolves under",
    "TREATMENT_TMZ_CYCLES": "how many cycles: dose-dependence of that pressure",
    "TREATMENT_CONCURRENT_TMZ": "concurrent chemoradiation",
    "TREATMENT_RADIOTHERAPY": "radiotherapy exposure",
    "TREATMENT_RADIATION_DOSE_GY": "radiation dose in Gy",
    "ALKYLATING_AGENT_TX": "alkylating chemotherapy other than TMZ",
    "IDH_STATUS": "IDH status: the dominant molecular axis in glioma",
    "MGMT_METHYLATION": "MGMT promoter methylation: predicts TMZ response",
    "OS_MONTHS": "survival from diagnosis",
    "TUMOR_GRADE": "grade at diagnosis",
}

#: Sample-level attributes. Purity matters because an allele fraction is a
#: mixture of tumour and normal reads, so the same biology reads differently at
#: different purity -- which is the confounder the forecast cannot currently see.
SAMPLE_ATTRIBUTES = {
    "PURITY": "tumour purity of that specimen",
    "MUTATION_COUNT": "mutations called in that specimen",
}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _get(url: str) -> tuple[object, dict]:
    """GET with a content-addressed cache; the record says where bytes came from."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = _digest(url)
    path = os.path.join(CACHE_DIR, f"{key}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            cached = json.load(fh)
        return cached["payload"], {
            "url": url,
            "source": "cache",
            "payload_sha256": cached["payload_sha256"],
            "n_records": len(cached["payload"]) if isinstance(cached["payload"], list) else 1,
            "fetched_utc": cached["fetched_utc"],
        }
    request = urllib.request.Request(url, headers={"accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read().decode("utf-8")
    except urllib.error.URLError as exc:  # pragma: no cover - network path
        raise SystemExit(f"fetch failed for {url}: {exc}") from exc
    payload = json.loads(body)
    fetched = datetime.now(timezone.utc).isoformat()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(
            {"payload": payload, "payload_sha256": _digest(body), "fetched_utc": fetched},
            fh,
        )
    return payload, {
        "url": url,
        "source": "network",
        "payload_sha256": _digest(body),
        "n_records": len(payload) if isinstance(payload, list) else 1,
        "fetched_utc": fetched,
    }


def _clinical(attribute: str, kind: str) -> tuple[list, dict]:
    url = (
        f"{BASE}/studies/{STUDY}/clinical-data?"
        + urllib.parse.urlencode({"clinicalDataType": kind, "attributeId": attribute})
    )
    payload, record = _get(url)
    return payload if isinstance(payload, list) else [], record


def main() -> dict:
    with open(os.path.join("data", "glass_paired", "glass_mutations.json"), encoding="utf-8") as fh:
        mutations = json.load(fh)
    cohort_patients = {r["patientId"] for r in mutations.get("records", [])}
    cohort_samples = {r["sampleId"] for r in mutations.get("records", [])}
    # The specimen -> patient map comes from the mutation cache the forecast is
    # actually scored on, not from string surgery on the identifier: two
    # definitions of "which patient is this specimen" would let the clinical
    # join and the forecast disagree about the cohort.
    sample_to_patient = {
        str(s.get("sampleId")): str(s.get("patientId"))
        for s in mutations.get("samples", [])
        if isinstance(s, dict)
    }

    declarations, declaration_record = _get(f"{BASE}/studies/{STUDY}/clinical-attributes")
    declared_ids = sorted(
        a.get("clinicalAttributeId", "") for a in declarations if isinstance(a, dict)
    )

    # The interval question, answered from the study's own attribute list rather
    # than from memory: a specimen date column would be the strongest single
    # predictor of how far a fraction moves.
    date_like = [
        i for i in declared_ids
        if any(token in i.upper() for token in ("DATE", "DAYS", "TIME", "INTERVAL"))
    ]

    # Which level each attribute is recorded at is the STUDY's declaration, not
    # this script's guess. Asking for TREATMENT_TMZ as a patient attribute
    # returns an empty list even though the column is populated, because the
    # study declares it at SAMPLE level -- so a hard-coded level would have
    # produced a false "the study publishes no treatment data" reading.
    declared_level = {
        a.get("clinicalAttributeId"): bool(a.get("patientAttribute"))
        for a in declarations
        if isinstance(a, dict)
    }

    patient_values: dict[str, dict[str, str]] = {}
    patient_coverage: dict[str, dict] = {}
    sample_values: dict[str, dict[str, str]] = {}
    sample_coverage: dict[str, dict] = {}
    fetches = [declaration_record]
    wanted = {**PATIENT_ATTRIBUTES, **SAMPLE_ATTRIBUTES}
    for attribute, why in wanted.items():
        is_patient_level = declared_level.get(attribute, True)
        rows, record = _clinical(attribute, "PATIENT" if is_patient_level else "SAMPLE")
        fetches.append(record)
        values = {
            ("patient" if is_patient_level else "sample", str(
                r.get("patientId") if is_patient_level else r.get("sampleId")
            )): str(r.get("value"))
            for r in rows
            if isinstance(r, dict) and r.get("value") not in (None, "", "NA")
        }
        if is_patient_level:
            for (_level, key), value in values.items():
                patient_values.setdefault(key, {})[attribute] = value
            patients_with = {key for (_level, key) in values}
            patient_coverage[attribute] = {
                "why": why,
                "recorded_at": "patient",
                "n_patients_with_a_value": len(patients_with),
                "share_of_cohort": (
                    len(patients_with & cohort_patients) / len(cohort_patients)
                    if cohort_patients
                    else None
                ),
                "example_values": sorted({v for v in values.values()})[:6],
            }
        else:
            for (_level, key), value in values.items():
                sample_values.setdefault(key, {})[attribute] = value
            samples_with = {key for (_level, key) in values}
            # Roll sample-level values up to the patient, because the forecast's
            # unit is the tumour, and record that the roll-up happened: a
            # patient-level "exposed" derived from one specimen's annotation is
            # weaker than a patient-level field would have been.
            for sample_id, block in sample_values.items():
                patient_id = sample_to_patient.get(sample_id, "")
                if not patient_id:
                    continue
                for name, value in block.items():
                    patient_values.setdefault(patient_id, {}).setdefault(name, value)
            sample_coverage[attribute] = {
                "why": why,
                "recorded_at": "sample",
                "roll_up": "first non-missing value across that patient's specimens",
                "n_samples_with_a_value": len(samples_with),
                "share_of_cohort": (
                    len(samples_with & cohort_samples) / len(cohort_samples)
                    if cohort_samples
                    else None
                ),
                "example_values": sorted({v for v in values.values()})[:6],
            }

    evaluable = {
        patient_id: block["TREATMENT_TMZ"]
        for patient_id, block in patient_values.items()
        if "TREATMENT_TMZ" in block and patient_id in cohort_patients
    }
    record = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": STUDY,
        "source": f"cBioPortal REST API v2 ({BASE}); clinical attributes, digested per request",
        "declared_attribute_ids": declared_ids,
        "n_declared_attributes": len(declared_ids),
        "declared_levels": {
            a.get("clinicalAttributeId"): ("patient" if a.get("patientAttribute") else "sample")
            for a in declarations
            if isinstance(a, dict)
        },
        "date_like_attributes": date_like,
        "interval_is_published": bool(date_like),
        "interval_note": (
            "no specimen-collection or interval column is published for this study, "
            "so the interval between two draws cannot be a feature; that is a fact "
            "about the release, recorded here rather than worked around"
            if not date_like
            else "the study publishes date-like attributes; the interval could be a feature"
        ),
        "patient_coverage": patient_coverage,
        "sample_coverage": sample_coverage,
        "cohort": {
            "n_patients_in_mutation_cohort": len(cohort_patients),
            "n_samples_in_mutation_cohort": len(cohort_samples),
            "n_patients_with_tmz_status": len(evaluable),
            "share_patients_with_tmz_status": (
                len(evaluable) / len(cohort_patients) if cohort_patients else None
            ),
            "tmz_value_counts": {
                value: sum(1 for v in evaluable.values() if v == value)
                for value in sorted(set(evaluable.values()))
            },
        },
        "patient_values": patient_values,
        "sample_values": sample_values,
        "fetches": fetches,
        "limits": [
            "treatment is recorded per PATIENT, not per interval: it says a patient "
            "was exposed, not that the exposure fell between the two draws",
            "exposure is not randomized, so a difference by exposure is confounded "
            "by indication, grade and survival time",
            "a clinical value of 'NA' means the study did not publish it for that "
            "patient; it is counted as missing, never imputed",
        ],
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)

    print(f"declared attributes: {len(declared_ids)}")
    print(f"date-like attributes: {date_like or 'NONE'}")
    for attribute, block in {**patient_coverage, **sample_coverage}.items():
        n = block.get("n_patients_with_a_value") or block.get("n_samples_with_a_value")
        print(
            f"  {attribute:<28s} {block['recorded_at']:<6s} {n:>5d} rows"
            f"  {block['share_of_cohort'] or 0:6.1%} of cohort"
        )
    print("tmz:", record["cohort"]["tmz_value_counts"])
    print(f"wrote {OUT}")
    return record


if __name__ == "__main__":
    main()
