"""
The audit's own next step: are the declared fields actually populated?

WHY THIS EXISTS
---------------
``danon/treatment_linkage_audit.py`` classifies studies from their **declared
attribute inventory**. Its top candidate, ``lung_msk_mind_2020``, declares four of
the five links, and the audit refuses to call that a linked cohort because a
declared field is not a populated value. This probe opens that one study's
clinical rows and measures the difference.

WHAT IT MEASURES, AND WHAT IT REFUSES TO CLAIM
----------------------------------------------
For every patient it asks, from the values alone:

  1. is there a specimen whose collection time is KNOWN and strictly before a
     treatment start (molecular profile before treatment)?
  2. does a field name an agent or regimen AND is a start time populated?
  3. is there a SECOND specimen with its own collection time, so an interval
     exists?
  4. is a response / progression value populated?
  5. are age and sex/gender populated?

A patient counts only when the VALUE is there, not when the field is. A value that
cannot be placed on a time axis (a non-numeric, unparseable date) is counted as
unmeasured, never as ordered.

This probe cannot establish that a patient responded, that a treatment caused a
response, or that one line beats another. One cohort, one measurement, and a
response field that is populated is still not a validated endpoint.

Requests are digest-cached like the interval census, so a re-run reads disk.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime

from _interval_cohort_probe import _get
from danon.treatment_linkage_audit import (
    _RESPONSE,
    _SPECIMEN_DATE,
    _agent_fields,
    _start_fields,
    classify,
)

STUDY = sys.argv[1] if len(sys.argv) > 1 else "lung_msk_mind_2020"
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs_real", f"linkage_value_probe_{STUDY}.json")

EMPTY = {"", "NA", "N/A", "NAN", "UNKNOWN", "NOT AVAILABLE", "NULL", "[NOT AVAILABLE]"}


def _present(value) -> bool:
    return isinstance(value, str) and value.strip().upper() not in EMPTY


def _as_day(value):
    """A value on a common time axis, or ``None`` when it cannot be placed.

    cBioPortal mixes ISO dates, US dates and integer day offsets in one column, so
    each value is tried as a number first and as a date second. ``None`` means
    unmeasured -- never 'ordered'.
    """
    if not _present(value):
        return None
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%d-%b-%y", "%b-%d-%Y"):
        try:
            return float(datetime.strptime(text, fmt).toordinal())
        except ValueError:
            continue
    return None


def main() -> int:
    attributes, _ = _get(f"/studies/{STUDY}/clinical-attributes")
    patient_rows, _ = _get(f"/studies/{STUDY}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY")
    sample_rows, _ = _get(f"/studies/{STUDY}/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY")

    patient_attrs = [a for a in attributes if isinstance(a, dict) and a.get("patientAttribute")]
    sample_attrs = [a for a in attributes if isinstance(a, dict) and not a.get("patientAttribute")]
    all_ids = [a.get("clinicalAttributeId") for a in attributes if isinstance(a, dict)]

    agents, refused_agents = _agent_fields(all_ids)
    starts = _start_fields(all_ids)
    specimen = [a for a in all_ids if a and _SPECIMEN_DATE.search(a)]
    # Only SAMPLE-level collection times can be ordered against a treatment start;
    # a patient-level date is a summary, not a timepoint.
    specimen_sample_level = [
        a.get("clinicalAttributeId")
        for a in sample_attrs
        if a.get("clinicalAttributeId") and _SPECIMEN_DATE.search(a.get("clinicalAttributeId"))
    ]

    values = {}  # (patientId, attr) -> [values]; (patientId, sampleId, attr) -> [values]
    patients = set()
    for row in patient_rows if isinstance(patient_rows, list) else []:
        if not isinstance(row, dict):
            continue
        pid = row.get("patientId")
        patients.add(pid)
        values.setdefault((pid, None, row.get("clinicalAttributeId")), []).append(row.get("value"))
    by_sample = {}
    for row in sample_rows if isinstance(sample_rows, list) else []:
        if not isinstance(row, dict):
            continue
        pid, sid = row.get("patientId"), row.get("sampleId")
        patients.add(pid)
        by_sample.setdefault(pid, set()).add(sid)
        values.setdefault((pid, sid, row.get("clinicalAttributeId")), []).append(row.get("value"))

    def patient_values(pid, attr):
        return [v for v in values.get((pid, None, attr), []) if _present(v)]

    def sample_values(pid, sid, attr):
        return [v for v in values.get((pid, sid, attr), []) if _present(v)]

    per_patient = []
    for pid in sorted(p for p in patients if p):
        samples = sorted(by_sample.get(pid, ()))

        # 1 + 3. Specimen times, and whether a second one exists.
        collection = {}
        for sid in samples:
            for attr in specimen_sample_level:
                for v in sample_values(pid, sid, attr):
                    day = _as_day(v)
                    if day is not None:
                        collection[sid] = day
                        break
                if sid in collection:
                    break
        # A patient-level date is used only when no sample carries one, and it is
        # then flagged as sample-level-unverified.
        if not collection:
            for attr in specimen:
                for v in patient_values(pid, attr):
                    day = _as_day(v)
                    if day is not None:
                        collection["(patient-level)"] = day
                        break

        starts_day = []
        for attr in starts:
            for v in patient_values(pid, attr):
                day = _as_day(v)
                if day is not None:
                    starts_day.append((attr, day))
            for sid in samples:
                for v in sample_values(pid, sid, attr):
                    day = _as_day(v)
                    if day is not None:
                        starts_day.append((attr, day))
        agent_named = any(
            patient_values(pid, a) or any(sample_values(pid, s, a) for s in samples) for a in agents
        )

        # An ordinal timepoint ("primary", "relapse") orders two specimens against
        # each other without dating either. That is enough for "can these two be
        # ordered?"; it is never enough for "was this before the line?", so it is
        # carried in its own field and never feeds the date comparison below.
        timepoints = {
            v
            for attr in specimen_sample_level
            if "TIMEPOINT" in attr.upper()
            for sid in samples
            for v in sample_values(pid, sid, attr)
        }

        before = any(day < start for day in collection.values() for _, start in starts_day)
        second = sum(1 for sid in collection if sid != "(patient-level)") >= 2

        # The module's own response screen, not a narrower copy: an earlier version
        # of this probe matched only RESPONSE/RECIST/PROGRESSION/_PFS and reported
        # 0 responses on a cohort whose BOR and PFS_MONTHS are populated.
        response_attrs = [a for a in all_ids if a and _RESPONSE.search(a)]
        responses = [
            v
            for a in response_attrs
            for v in patient_values(pid, a) + [v for s in samples for v in sample_values(pid, s, a)]
        ]
        age = any(patient_values(pid, a) for a in all_ids if a and a.upper().startswith("AGE"))
        sex = any(
            patient_values(pid, a) for a in all_ids
            if a and (a.upper().startswith("SEX") or a.upper().startswith("GENDER"))
        )

        row = {
            "patient_id": pid,
            "n_samples": len(samples),
            "n_samples_with_collection_time": len([s for s in collection if s != "(patient-level)"]),
            "agent_named": bool(agent_named),
            "start_time_parsed": bool(starts_day),
            "molecular_before_treatment": bool(before),
            "second_specimen_with_time": bool(second),
            "distinct_collection_timepoints": len(timepoints),
            "second_specimen_orderable_without_dates": len(timepoints) >= 2,
            "response_value": bool(responses),
            "baseline_age_and_sex": bool(age and sex),
        }
        row["all_five"] = all(
            row[k]
            for k in (
                "molecular_before_treatment",
                "second_specimen_with_time",
                "response_value",
                "baseline_age_and_sex",
            )
        ) and row["agent_named"] and row["start_time_parsed"]
        per_patient.append(row)

    counts = {
        key: sum(1 for r in per_patient if r[key])
        for key in (
            "molecular_before_treatment",
            "agent_named",
            "start_time_parsed",
            "second_specimen_with_time",
            "second_specimen_orderable_without_dates",
            "response_value",
            "baseline_age_and_sex",
            "all_five",
        )
    }
    record = {
        "study_id": STUDY,
        "published_specimen_collection_attribute": bool(specimen or specimen_sample_level),
        "patients_with_more_than_one_sample": sum(
            1 for r in per_patient if r["n_samples"] > 1
        ),
        "n_patients": len(per_patient),
        "n_samples_level_attributes": len(sample_attrs),
        "n_patient_level_attributes": len(patient_attrs),
        "fields": {
            "agent_candidates": agents,
            "agent_candidates_refused": refused_agents,
            "start_fields": starts,
            "specimen_time_attributes": specimen,
            "specimen_time_sample_level": specimen_sample_level,
        },
        "counts": counts,
        "patients": per_patient,
        "limits": [
            "one cohort, one measurement: this is a count of populated, parseable "
            "values, not evidence that any link is clinically correct",
            "a populated response field is not a validated endpoint; RECIST-coded "
            "strings are read as recorded and not re-graded here",
            "specimen times are taken from SAMPLE-level collection attributes; a "
            "patient-level fallback is flagged by the 'n_samples_with_collection_time' "
            "field being 0 for that patient",
            "ordering uses the parsed times only: a value that could not be placed on "
            "the axis counts as unmeasured, never as ordered",
        ],
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    field_level = classify({"study_id": STUDY, "sequenced_samples": 1, "n_patients": len(per_patient)}, all_ids)
    print(f"{STUDY}: {len(per_patient)} patients, {len(all_ids)} attributes")
    print(f"  field-level verdict (audit): {sorted(field_level.satisfied)}")
    for key, n in counts.items():
        print(f"  {n:5d}  {key}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
