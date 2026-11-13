"""Can a treatment-phase cohort carry a change task?

Three cBioPortal studies publish a treatment PHASE rather than a collection
day: TRACERx ('Pre-treatment'/'Post-treatment'), aml_ohsu_2018 ('Denovo'/
'Relapse') and breast_alpelisib_2020 ('pre'/'on'/'post-treatment'). This probe
asks the question the record would have to answer before any of them may be
scored: how many ordered pairs, how many shared loci, and does the pair compare
the same assay to the same assay (plasma to plasma) or a tumour to a blood draw?

It writes nothing. It is a measurement, run against the same cached payloads the
cohort runner uses.
"""
import collections
import importlib.util
import json

spec = importlib.util.spec_from_file_location("coh", "_interval_evolution_cohort.py")
coh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coh)

PHASE_ORDER = {
    "breast_alpelisib_2020": {
        "SAMPLE_COLLECTION_TIMEPOINT": {
            "pre-treatment": 0,
            "on-treatment": 1,
            "post-treatment": 2,
        }
    },
    "aml_ohsu_2018": {
        "SAMPLE_TIMEPOINT": {
            "Denovo": 0,
            "After or at the time transformation from another heme malignancy": 1,
            "Relapse": 2,
            "Transformation from another heme malignancy and Relapse": 2,
        }
    },
    "nsclc_tracerx_2017": {
        "SAMPLE_COLLECTION_TIMEPOINT": {
            "Pre-treatment": 0,
            "Post-treatment": 1,
        }
    },
}


def specimen_kind(sample_id: str) -> str:
    low = sample_id.lower()
    if "cfdna" in low or "ctdna" in low:
        return "plasma"
    if "-t" in low or "tum" in low:
        return "tissue"
    return "other"


for study_id, spec_by_attr in PHASE_ORDER.items():
    print(f"=== {study_id}", flush=True)
    profiles, _ = coh._get(f"/studies/{study_id}/molecular-profiles")
    mutation_profiles = [
        p["molecularProfileId"]
        for p in profiles
        if p.get("molecularAlterationType") == "MUTATION_EXTENDED"
    ]
    profile = mutation_profiles[0]
    clinical, _ = coh._get(f"/studies/{study_id}/clinical-data?clinicalDataType=SAMPLE")
    mutations, _ = coh._post(
        f"/molecular-profiles/{profile}/mutations/fetch?projection=SUMMARY",
        {"sampleListId": f"{study_id}_all"},
    )
    print("  mutation rows", len(mutations), "clinical rows", len(clinical), flush=True)
    attr, mapping = next(iter(spec_by_attr.items()))
    phase = {
        r["sampleId"]: r["value"]
        for r in clinical
        if r.get("clinicalAttributeId") == attr and r.get("sampleId")
    }
    print("  samples with a phase", len(phase), "distinct phases",
          sorted(collections.Counter(phase.values()).items()), flush=True)
    per_patient = collections.defaultdict(set)
    kinds = collections.defaultdict(collections.Counter)
    for sample_id, value in phase.items():
        patient = sample_id.split("-R")[0].split("-T")[0].split("-IM")[0]
        per_patient[patient].add(value)
        kinds[patient][specimen_kind(sample_id)] += 1
    multi = {p: v for p, v in per_patient.items() if len(v) > 1}
    print("  patients with >1 phase", len(multi), "/", len(per_patient), flush=True)
    print("  examples", list(multi.items())[:6], flush=True)
    print("  specimen-kind mix",
          collections.Counter(
              (specimen_kind(s), phase.get(s)) for s in phase
          ).most_common(8), flush=True)
    # Which samples actually carry mutation rows?
    with_rows = collections.Counter(m.get("sampleId") for m in mutations)
    print("  samples with mutation rows", len(with_rows), flush=True)
    print("  of those with a phase",
          sum(1 for s in with_rows if s in phase), flush=True)
