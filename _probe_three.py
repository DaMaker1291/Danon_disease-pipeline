"""Why do nsclc_tracerx_2017, aml_ohsu_2018 and breast_alpelisib_2020 fail?

The cohort runner reports them as "fetch failed: ValueError", which is a lie
about where the error came from: a ValueError anywhere in _score lands in the
same except clause. This probe repeats _score step by step, printing progress
and a traceback, so the actual failing statement is named rather than guessed.
"""
import importlib.util
import json
import sys
import time
import traceback

spec = importlib.util.spec_from_file_location("coh", "_interval_evolution_cohort.py")
coh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coh)

STUDIES = ("nsclc_tracerx_2017", "aml_ohsu_2018", "breast_alpelisib_2020")


def step(label):
    def run(fn):
        t0 = time.time()
        try:
            out = fn()
        except Exception:
            print(f"  {label}: EXCEPTION after {time.time() - t0:.1f}s", flush=True)
            traceback.print_exc()
            raise
        print(f"  {label}: ok in {time.time() - t0:.1f}s", flush=True)
        return out

    return run


for study_id in STUDIES:
    print(f"=== {study_id}", flush=True)
    try:
        profiles = step("profiles")(lambda: coh._get(f"/studies/{study_id}/molecular-profiles"))
        payload = profiles[0]
        print("   n profiles", len(payload), flush=True)
        mutation_profiles = [
            p.get("molecularProfileId")
            for p in payload
            if p.get("molecularAlterationType") == "MUTATION_EXTENDED"
        ]
        print("   mutation profiles", mutation_profiles[:4], flush=True)
        if not mutation_profiles:
            continue
        profile = mutation_profiles[0]
        clinical = step("clinical")(
            lambda: coh._get(f"/studies/{study_id}/clinical-data?clinicalDataType=SAMPLE")[0]
        )
        date_attribute, problem = coh._date_attribute(clinical, None)
        print("   date attribute", date_attribute, "problem", problem, flush=True)
        if date_attribute is None:
            continue
        mutations = step("mutations")(
            lambda: coh._post(
                f"/molecular-profiles/{profile}/mutations/fetch?projection=SUMMARY",
                {"sampleListId": f"{study_id}_all"},
            )[0]
        )
        print("   n mutation rows", len(mutations), flush=True)
        change_rows, change_census = step("interval_examples")(
            lambda: coh.interval_examples(
                mutations, clinical, date_attribute=date_attribute
            )
        )
        print(
            "   change rows", len(change_rows),
            "patients", len({e.patient_id for e in change_rows}),
            "census", json.dumps(change_census)[:300],
            flush=True,
        )
        detect_rows, detect_census = step("detection_examples")(
            lambda: coh.detection_examples(
                mutations, clinical, date_attribute=date_attribute
            )
        )
        print("   detection rows", len(detect_rows), flush=True)
        if len(change_rows) >= 200 and len({e.patient_id for e in change_rows}) >= 10:
            res = step("interval_effect")(lambda: coh.interval_effect(change_rows))
            print("   change verdict", res.get("verdict"), flush=True)
    except Exception as exc:
        print(f"=== {study_id}: FAILED {type(exc).__name__}: {exc}", flush=True)
        continue

print("done", flush=True)
