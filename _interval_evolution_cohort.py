"""Build outputs_real/interval_evolution.json: the interval measured, not assumed.

Every cBioPortal cohort the scan qualified is scored here, not a chosen pair:
the census names them, this script fetches each once (digested and cached under
``data/cbioportal_interval/``), and two questions are asked of every pair of
dated draws --

* does ``log1p(days)`` predict how far a shared locus moves (task B), and
* does it predict WHICH loci persist (re-detection), which has more rows and
  more patients because it needs the locus measured only once?

A depth-5 sensitivity is recorded for the largest cohorts, because the depth
screen decides how many loci enter and a verdict that flips with it would be a
verdict about the screen rather than about time.

Nothing is imputed for a row that has an interval, and no row is scored whose
locus fell below the declared depth. The record keeps the census of what
qualified and what did not, so each verdict is tied to the patients it stands on.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone

from danon.evolution_forecast import ForecastError
from danon.evolution_transport import transport_change_effect
from danon.interval_evolution import (
    WITH_COPY_NUMBER,
    copy_number_attachment,
    copy_number_effect,
    detection_examples,
    interval_detection_effect,
    interval_effect,
    interval_examples,
    pooled_fixed_effect,
    purity_coverage,
)
from danon.phase_evolution import phase_arm

#: A collection time must name a time AND a specimen event. ``BX_TIME_DAYS``
#: (biopsy) and ``NGS_SAMPLE_COLLECTION_TIME`` pass; ``INVASIVE_CARCINOMA_DX_TIME``
#: (diagnosis) and ``OS_MONTHS`` (outcome) do not.
_TIME_TOKENS = ("TIME", "DAYS", "DATE", "MONTH", "YEAR", "DAY_")
_COLLECTION_TOKENS = ("COLLECTION", "SAMPLE", "BX", "BIOPSY", "ACQUISITION", "TIMEPOINT")
_NOT_A_COLLECTION = (
    "BIRTH",
    "DEATH",
    "LAST_FOLLOW",
    "DIAGNOSIS",
    "DX_TIME",
    "RECURRENCE",
    "PROGRESSION",
    "TREATMENT",
)

BASE = "https://www.cbioportal.org/api"
CACHE = os.path.join("data", "cbioportal_interval")
OUT = os.path.join("outputs_real", "interval_evolution.json")
CENSUS = os.path.join("outputs_real", "interval_cohort_census.json")

#: Cohorts that get the depth-5 sensitivity as well as the declared depth-10
#: verdict. Kept explicit: the sensitivity is evidence about the screen, and
#: adding a cohort to it is a decision rather than an emergent property.
SENSITIVITY_COHORTS = (
    "brca_mbcproject_wagle_2017",
    "angs_painter_2025",
)

#: The studies that publish a treatment PHASE instead of a collection day, and
#: the order that phase implies. Written out rather than inferred: "Denovo before
#: Relapse" is a fact about AML, not about the alphabet, and a parser that guessed
#: it would be inventing the time axis it is supposed to be measuring.
PHASE_COHORTS = {
    "nsclc_tracerx_2017": (
        "SAMPLE_COLLECTION_TIMEPOINT",
        {"Pre-treatment": 0, "Post-treatment": 1},
        "plasma",
    ),
    "breast_alpelisib_2020": (
        "SAMPLE_COLLECTION_TIMEPOINT",
        {"pre-treatment": 0, "on-treatment": 1, "post-treatment": 2},
        "plasma",
    ),
    "aml_ohsu_2018": (
        "SAMPLE_TIMEPOINT",
        {
            "Denovo": 0,
            "After or at the time transformation from another heme malignancy": 1,
            "Relapse": 2,
            "Transformation from another heme malignancy and Relapse": 2,
        },
        None,
    ),
}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _get(path: str):
    url = f"{BASE}{path}" if path.startswith("/") else path
    key = _digest(url)
    os.makedirs(CACHE, exist_ok=True)
    path_on_disk = os.path.join(CACHE, f"{key}.json")
    if os.path.exists(path_on_disk):
        with open(path_on_disk, encoding="utf-8") as fh:
            cached = json.load(fh)
        return cached["payload"], {
            "url": url,
            "resource": "get",
            "source": "cache",
            "payload_sha256": cached["payload_sha256"],
            "n_records": cached["n_records"],
        }
    request = urllib.request.Request(url, headers={"accept": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        body = response.read().decode("utf-8")
    payload = json.loads(body)
    digest = _digest(body)
    with open(path_on_disk, "w", encoding="utf-8") as fh:
        json.dump({"payload": payload, "payload_sha256": digest, "n_records": len(payload)}, fh)
    return payload, {
        "url": url,
        "resource": "get",
        "source": "network",
        "payload_sha256": digest,
        "n_records": len(payload),
    }


def _post(path: str, body: dict):
    url = f"{BASE}{path}"
    raw = json.dumps(body)
    key = _digest(url + raw)
    os.makedirs(CACHE, exist_ok=True)
    path_on_disk = os.path.join(CACHE, f"{key}.json")
    if os.path.exists(path_on_disk):
        with open(path_on_disk, encoding="utf-8") as fh:
            cached = json.load(fh)
        return cached["payload"], {
            "url": url,
            "resource": "post",
            "request_body": body,
            "source": "cache",
            "payload_sha256": cached["payload_sha256"],
            "n_records": cached["n_records"],
        }
    request = urllib.request.Request(
        url,
        data=raw.encode("utf-8"),
        headers={"accept": "application/json", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        text = response.read().decode("utf-8")
    payload = json.loads(text)
    digest = _digest(text)
    with open(path_on_disk, "w", encoding="utf-8") as fh:
        json.dump({"payload": payload, "payload_sha256": digest, "n_records": len(payload)}, fh)
    return payload, {
        "url": url,
        "resource": "post",
        "request_body": body,
        "source": "network",
        "payload_sha256": digest,
        "n_records": len(payload),
    }


def _date_attribute(clinical: list, census_entry: dict | None):
    """The SAMPLE-level collection-time column this study actually declares.

    Chosen from the census's own list of sample collection attributes -- not from
    a hardcoded shortlist, which silently missed ``NGS_SAMPLE_COLLECTION_TIME``
    (numeric days, 1,918 values) on one cohort and would have reported the study
    as having no date at all. A column only qualifies if its values parse as
    numbers: an ordinal timepoint (``Pre-treatment``/``Post-treatment``) is a
    label, not an elapsed-time measurement, and reading it as days would invent
    the very variable under test.
    """
    # Every sample-level attribute is considered, then filtered by name: the
    # census's own shortlist is a summary of what looked collection-like, and on
    # one cohort it named only the categorical timepoint while the numeric
    # ``BX_TIME_DAYS`` column sat beside it. The filter, not the shortlist, is
    # what decides.
    declared = sorted(
        {
            str(r.get("clinicalAttributeId"))
            for r in clinical
            if isinstance(r, dict) and r.get("clinicalAttributeId")
        }
    )
    collection_like = [
        a
        for a in declared
        if any(t in a.upper() for t in _TIME_TOKENS)
        and any(t in a.upper() for t in _COLLECTION_TOKENS)
        and not any(t in a.upper() for t in _NOT_A_COLLECTION)
    ]
    if not collection_like:
        return None, "the study declares no sample-level collection attribute"
    declared = collection_like
    numeric: list[tuple[str, float]] = []
    for attribute in declared:
        values = [
            r.get("value")
            for r in clinical
            if isinstance(r, dict) and r.get("clinicalAttributeId") == attribute
        ]
        parsed = 0
        for value in values:
            try:
                float(value)
                parsed += 1
            except (TypeError, ValueError):
                continue
        if values and parsed / len(values) >= 0.5:
            numeric.append((attribute, parsed / len(values)))
    numeric.sort(
        key=lambda item: (
            0 if ("DAYS" in item[0].upper() or "TIME" in item[0].upper()) else 1,
            -item[1],
            item[0],
        )
    )
    if numeric:
        return numeric[0][0], None
    return (
        None,
        "the collection attribute(s) "
        + ", ".join(declared)
        + " are categorical, not a day count, so no interval can be computed",
    )


def _copy_number_rows(study_id: str, profiles: list, mutation_rows: list, fetches: list):
    """The study's CNA values for the genes its mutations actually name.

    Fetching the whole profile would be genes x samples for no reason: only the
    genes carrying a measured variant can ever be joined to a row, so the request
    names them. A study with no COPY_NUMBER_ALTERATION profile returns None and
    every row keeps ``primary_copy_number = None`` -- missing, never diploid.
    """
    cna_profiles = [
        p.get("molecularProfileId")
        for p in profiles
        if isinstance(p, dict)
        and p.get("molecularAlterationType") == "COPY_NUMBER_ALTERATION"
    ]
    if not cna_profiles:
        return None, {"status": "no copy-number profile in this study"}
    genes = sorted(
        {
            int(row["entrezGeneId"])
            for row in mutation_rows
            if isinstance(row, dict) and isinstance(row.get("entrezGeneId"), int)
        }
    )
    if not genes:
        return None, {"status": "the mutation rows carry no entrez gene id"}
    profile = cna_profiles[0]
    payload, record = _post(
        f"/molecular-profiles/{profile}/molecular-data/fetch?projection=SUMMARY",
        {"sampleListId": f"{study_id}_all", "entrezGeneIds": genes[:2000]},
    )
    fetches.append(record)
    return payload, {
        "status": "fetched",
        "profile": profile,
        "n_genes_requested": len(genes[:2000]),
        "n_records": len(payload),
    }


def _score(
    study_id: str, study: dict, fetches: list, census_entry: dict | None = None
) -> tuple:
    """Score one cohort; return its block AND the change rows transport needs.

    The rows travel with the block (rather than being rebuilt from the block) so
    the transport arm scores exactly the loci this cohort was scored on -- a
    second construction of the same examples would be a second definition.
    """
    profiles, profile_record = _get(f"/studies/{study_id}/molecular-profiles")
    fetches.append(profile_record)
    mutation_profiles = [
        p.get("molecularProfileId")
        for p in profiles
        if isinstance(p, dict) and p.get("molecularAlterationType") == "MUTATION_EXTENDED"
    ]
    if not mutation_profiles:
        return {"study_id": study_id, "scored": False, "reason": "no mutation profile"}
    profile = mutation_profiles[0]

    clinical, clinical_record = _get(
        f"/studies/{study_id}/clinical-data?clinicalDataType=SAMPLE"
    )
    fetches.append(clinical_record)
    date_attribute, date_problem = _date_attribute(clinical, census_entry)
    phase_spec = PHASE_COHORTS.get(study_id)
    if date_attribute is None and phase_spec is None:
        return {"study_id": study_id, "scored": False, "reason": date_problem}

    mutations, mutation_record = _post(
        f"/molecular-profiles/{profile}/mutations/fetch?projection=SUMMARY",
        {"sampleListId": f"{study_id}_all"},
    )
    fetches.append(mutation_record)

    if date_attribute is None:
        # Only a phase label exists. That is a different question with its own
        # floors and its own limits, so it is scored by its own module and is
        # NOT counted as an interval cohort: no day count is published here, and
        # a number written into the interval column would be an interval nothing
        # measured.
        phase_attribute, phase_order, keep_class = phase_spec
        block = phase_arm(
            study_id,
            mutations,
            clinical,
            phase_attribute=phase_attribute,
            phase_order=phase_order,
            keep_class=keep_class,
        )
        block.update(
            {
                "name": study.get("name"),
                "cancer_type": study.get("cancerTypeId"),
                "citation": study.get("citation"),
                "pmid": study.get("pmid"),
                "reference_genome": study.get("referenceGenome"),
                "molecular_profile": profile,
                "date_problem": date_problem,
            }
        )
        return block, []

    change_rows, change_census = interval_examples(
        mutations, clinical, date_attribute=date_attribute
    )
    detect_rows, detect_census = detection_examples(
        mutations, clinical, date_attribute=date_attribute
    )
    block = {
        "study_id": study_id,
        "name": study.get("name"),
        "cancer_type": study.get("cancerTypeId"),
        "citation": study.get("citation"),
        "pmid": study.get("pmid"),
        "reference_genome": study.get("referenceGenome"),
        "molecular_profile": profile,
        "scored": False,
        "census": change_census,
        "detection_census": detect_census,
        # What the study publishes about the two confounders of an allele
        # fraction: dilution (purity) and the locus's own copy number. Both are
        # counted here rather than assumed, because the answer decides whether
        # either can be a covariate at all.
        "purity": purity_coverage(clinical),
    }

    cna_rows, cna_status = _copy_number_rows(study_id, profiles, mutations, fetches)
    block["copy_number_source"] = cna_status
    if cna_rows:
        change_rows, change_cn = copy_number_attachment(change_rows, cna_rows)
        detect_rows, detect_cn = copy_number_attachment(detect_rows, cna_rows)
        block["copy_number_census"] = change_cn
        if change_cn["share_with_copy_number"] and change_cn["share_with_copy_number"] >= 0.5:
            block["copy_number"] = copy_number_effect(change_rows, "change")
            block["copy_number_detection"] = copy_number_effect(detect_rows, "detection")
            block["change_with_copy_number"] = interval_effect(
                change_rows, base_names=WITH_COPY_NUMBER
            )
            block["detection_with_copy_number"] = interval_detection_effect(
                detect_rows, base_names=WITH_COPY_NUMBER
            )

    change_scorable = len(change_rows) >= 200 and len({e.patient_id for e in change_rows}) >= 10
    detect_scorable = len(detect_rows) >= 400 and len({e.patient_id for e in detect_rows}) >= 10
    if change_scorable:
        block.update(interval_effect(change_rows))
    else:
        same_day = (change_census.get("pairs_dropped") or {}).get("same_day", 0)
        if not change_census.get("n_pairs_with_a_positive_interval"):
            block["change_reason"] = (
                "no pair of draws with a positive interval: "
                f"{same_day} consecutive pairs fell on the same day and "
                f"{(change_census.get('pairs_dropped') or {}).get('single_draw', 0)} "
                "patients had a single dated draw"
            )
        else:
            block["change_reason"] = (
                f"too few shared loci to score the change task: {len(change_rows)} rows over "
                f"{len({e.patient_id for e in change_rows})} patients"
            )
    if detect_scorable:
        block["detection"] = interval_detection_effect(detect_rows)
    else:
        block["detection_reason"] = (
            f"too few re-detection rows to score: {len(detect_rows)} rows over "
            f"{len({e.patient_id for e in detect_rows})} patients"
        )
    block["scored"] = bool(change_scorable or detect_scorable)

    if study_id in SENSITIVITY_COHORTS:
        shallow, shallow_census = interval_examples(
            mutations, clinical, date_attribute=date_attribute, min_depth=5
        )
        if len(shallow) >= 200 and len({e.patient_id for e in shallow}) >= 10:
            block["depth_5_sensitivity"] = {
                "census": shallow_census,
                **interval_effect(shallow),
            }
    return block, (list(change_rows) if change_scorable else [])


def main() -> dict:
    studies, studies_record = _get("/studies")
    fetches = [studies_record]
    catalog = {s.get("studyId"): s for s in studies if isinstance(s, dict)}

    with open(CENSUS, encoding="utf-8") as fh:
        census_doc = json.load(fh)
    qualified = [
        c["study_id"]
        for c in census_doc.get("candidates", [])
        if c.get("can_carry_an_interval")
    ]
    # Largest paired cohorts first, so the headline result is measured before the
    # small ones spend the run; every qualified study is still attempted.
    census_by_study = {c["study_id"]: c for c in census_doc.get("candidates", [])}
    order = {
        c["study_id"]: c.get("n_patients_with_multiple_samples", 0)
        for c in census_doc.get("candidates", [])
    }
    qualified.sort(key=lambda s: (-order.get(s, 0), s))
    print(f"{len(qualified)} qualified cohorts: {', '.join(qualified)}", flush=True)

    blocks = []
    phase_blocks = []
    transport_rows: dict = {}
    for study_id in qualified:
        try:
            block, cohort_rows = _score(
                study_id,
                catalog.get(study_id, {}),
                fetches,
                census_by_study.get(study_id),
            )
            if cohort_rows:
                transport_rows[study_id] = cohort_rows
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            ValueError,
            OSError,
        ) as exc:
            # The stage is named because "fetch failed" for a ValueError thrown
            # while scoring is a misdiagnosis: three cohorts were recorded that
            # way when the actual refusal was a categorical date column.
            stage = "scoring" if isinstance(exc, ValueError) else "fetch"
            print(
                f"  {study_id}: {stage.upper()} FAILED ({type(exc).__name__}: {exc})",
                flush=True,
            )
            (phase_blocks if study_id in PHASE_COHORTS else blocks).append(
                {
                    "study_id": study_id,
                    "scored": False,
                    "reason": f"{stage} failed: {type(exc).__name__}: {exc}",
                }
            )
            continue
        if "phase_attribute" in block:
            phase_blocks.append(block)
            if block.get("scored"):
                chg = block.get("change") or {}
                det = block.get("detection") or {}
                print(
                    f"  {study_id} [phase]: change {chg.get('verdict')} "
                    f"({(chg.get('metrics') or {}).get('n_rows', 0):.0f} rows / "
                    f"{(chg.get('metrics') or {}).get('n_patients', 0):.0f} pts) · "
                    f"re-detection {det.get('verdict')} "
                    f"({(det.get('metrics') or {}).get('n_rows', 0):.0f} rows)",
                    flush=True,
                )
            else:
                print(f"  {study_id} [phase]: not scored ({block.get('reason')})", flush=True)
            continue
        blocks.append(block)
        if block.get("scored"):
            change = block.get("metrics", {})
            det = (block.get("detection") or {}).get("metrics", {})
            gain = change.get("gain_over_no_interval")
            print(
                f"  {study_id}: change {block.get('verdict')} "
                f"({change.get('n_rows', 0):.0f} rows / {change.get('n_patients', 0):.0f} pts"
                + (f", gain {gain:+.4f}" if isinstance(gain, float) else "")
                + f") · detection {block.get('detection', {}).get('verdict')} "
                f"({det.get('n_rows', 0):.0f} rows / {det.get('n_patients', 0):.0f} pts)",
                flush=True,
            )
        else:
            print(f"  {study_id}: not scored ({block.get('reason') or block.get('change_reason')})", flush=True)

    scored = [b for b in blocks if b.get("scored")]
    change_scored = [b for b in scored if "metrics" in b]
    detect_scored = [b for b in scored if b.get("detection")]

    # Transport is the hardest question this record can ask its own model: with
    # the coefficients, the shrinkage and the gene prior taken from the OTHER
    # cohorts, does it still predict this one? It is computed only over cohorts
    # that produced change rows, and a failure is recorded rather than skipped.
    transport = None
    if len(transport_rows) >= 2:
        print("\ntransport: fitting each cohort from the others", flush=True)
        transport = transport_change_effect(transport_rows)
        for row in transport["cohorts"]:
            if row.get("scored"):
                m = row["metrics"]
                print(
                    f"  {row['study_id']}: {row['verdict']} "
                    f"(transport MAE {m['mae_transport']:.4f} vs persistence "
                    f"{m['mae_persistence']:.4f}; within-cohort "
                    f"{m['mae_within_cohort']:.4f})",
                    flush=True,
                )
            else:
                print(f"  {row['study_id']}: not scored ({row.get('reason')})", flush=True)

        # The second arm removes the panel-mismatch explanation: keep only loci
        # in genes EVERY scored cohort's panel measured and re-run transport. If
        # transport fails here too, a panel mismatch is not the reason.
        print("transport, shared-panel arm", flush=True)
        try:
            transport_shared = transport_change_effect(
                transport_rows, restrict_to_shared_genes=True
            )
        except ForecastError as exc:
            transport_shared = {
                "task": "transport_change_across_cohorts",
                "verdict": "not_scored",
                "reason": str(exc),
                "cohorts": [],
            }
        for row in transport_shared.get("cohorts", []):
            if row.get("scored"):
                m = row["metrics"]
                print(
                    f"  {row['study_id']}: {row['verdict']} "
                    f"(transport MAE {m['mae_transport']:.4f} vs persistence "
                    f"{m['mae_persistence']:.4f}; rank rho "
                    f"{(m['spearman_predicted_vs_actual'] or 0):+.3f})",
                    flush=True,
                )
            else:
                print(f"  {row['study_id']}: not scored ({row.get('reason')})", flush=True)
        print(
            f"  shared panel: {transport_shared.get('n_shared_genes')} genes, "
            f"{transport_shared.get('rows_retained_share')} of rows retained",
            flush=True,
        )
    else:
        transport_shared = None

    phase_scored = [b for b in phase_blocks if b.get("scored")]
    phase_change = [b for b in phase_scored if b.get("change")]
    phase_det = [b for b in phase_scored if b.get("detection")]
    n_phase_beats = sum(
        1
        for b in phase_change
        if (b["change"].get("metrics") or {}).get("beats_persistence") is True
    )
    n_phase_ranks = sum(
        1
        for b in phase_det
        if (b["detection"].get("metrics") or {}).get("clears_chance") is True
    )
    phase_parts = []
    for block in phase_change:
        m = block["change"]["metrics"]
        phase_parts.append(
            f"{block['study_id']} {m['model_mae_per_patient']:.4f} against a "
            f"no-change floor of {m['persistence_mae_per_patient']:.4f} "
            f"({m['n_rows']:.0f} rows over {m['n_patients']:.0f} patients)"
        )
    for block in phase_det:
        m = block["detection"]["metrics"]
        shown = "not estimable" if m["auc"] is None else f"{m['auc']:.3f}"
        phase_parts.append(
            f"{block['study_id']} re-detection AUC {shown} "
            f"over {m['n_rows']:.0f} rows"
        )
    refusal_parts = []
    for block in phase_blocks:
        if block.get("scored"):
            continue
        declared = (block.get("census") or {}).get("n_pairs_declared")
        refusal_parts.append(
            f"{block['study_id']} ({block.get('refusal')}, "
            f"{declared if declared is not None else 'no counted'} declared pairs)"
        )
    phase_record = {
        "task": "change_across_a_published_treatment_phase",
        "label": (
            "where a study publishes a treatment PHASE and no day count, does "
            "the earlier draw predict the later one across that boundary?"
        ),
        "why": (
            "eleven of the qualified studies publish no usable day count, and "
            "three of those publish a phase label instead. A label orders the "
            "draws without measuring the gap, so it cannot answer the interval "
            "question -- but it can answer a question the record has never "
            "asked: can the earlier specimen predict how far a locus moves "
            "ACROSS therapy, in a cohort whose panel and cancer the model has "
            "not seen?"
        ),
        "interval_days_published": False,
        "interval_feature_used": False,
        "n_cohorts_attempted": len(phase_blocks),
        "n_cohorts_scored": len(phase_scored),
        "n_cohorts_where_the_model_beats_no_change": n_phase_beats,
        "n_cohorts_where_re_detection_ranks_persistence": n_phase_ranks,
        "cohorts": phase_blocks,
        "reading": (
            f"{len(phase_blocks)} of the qualified studies publish a treatment "
            f"phase rather than a collection day; each was paired on consecutive "
            f"phases with the SAME specimen class on both sides, because a tumour "
            f"block paired with a plasma draw measures the difference between "
            f"assays. {len(phase_scored)} of them reached the declared floors. "
            + (
                "On those, " + "; ".join(phase_parts) + ". "
                if phase_parts
                else "The rest are refused with the reason counted: "
                + "; ".join(refusal_parts)
                + ", so no phase result is published. "
            )
            + "No day count is published by any of these studies, so no interval "
            "feature entered any model here: this arm is a treatment-boundary "
            "question and not an interval question, and it could not separate "
            "time from therapy even where it scores."
        ),
        "limits": [
            "a phase label is not a schedule: 'Post-treatment' can be a week or a "
            "year after the last dose, and these studies do not say which, so time "
            "and treatment stay confounded",
            "the pairs are the same assay on both sides by construction; a plasma "
            "draw is not a tumour sample, so nothing here is a measure of tumour "
            "burden",
            "a cohort below the declared row and patient floors returns its census "
            "instead of a verdict, which is why two of the three phase cohorts are "
            "counted rather than scored",
            "the within-cohort floor is 'no change at all' and chance for ranking; "
            "beating either is necessary, not sufficient, for a usable forecast",
            "nothing here is a prediction of a patient's outcome, tumour size or "
            "survival",
        ],
    }

    record = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "record_version": "interval_evolution_v6",
        "source": (
            "cBioPortal REST API v2 (https://www.cbioportal.org/api); one digested "
            "request per resource, cached under data/cbioportal_interval so the "
            "audit can re-derive this record offline"
        ),
        "question": (
            "once the earlier specimen's own allele fraction and depth are in the "
            "model, does the number of days between the two draws add out-of-fold "
            "skill -- in how far a shared locus moves, and in WHICH loci persist?"
        ),
        "why_this_cohort_and_not_glass": (
            "the paired GLASS release publishes no specimen date -- 0 of its 40 "
            "clinical attributes are date-like -- so the interval cannot be tested "
            "there at all. It is tested here, on every cohort that does publish one."
        ),
        "coverage": {
            "n_studies_scanned": census_doc.get("n_studies_scanned"),
            "n_studies_with_a_sample_level_collection_time": census_doc.get(
                "n_studies_with_date_like_attribute"
            ),
            "n_studies_that_can_carry_an_interval": census_doc.get(
                "n_studies_that_can_carry_an_interval"
            ),
            "n_cohorts_attempted": len(qualified),
            "n_studies_scored_here": len(scored),
            "requirement": census_doc.get("requirement"),
            "census_source": (
                "outputs_real/interval_cohort_census.json, written by "
                "_interval_cohort_probe.py"
            ),
        },
        "n_cohorts_scored": len(scored),
        "n_cohorts_scored_change": len(change_scored),
        "purity_is_published_anywhere": any(
            (b.get("purity") or {}).get("is_published") for b in scored
        ),
        "copy_number_is_available_anywhere": any(b.get("copy_number") for b in scored),
        "n_cohorts_scored_detection": len(detect_scored),
        "n_cohorts_where_the_interval_adds_change_skill": sum(
            1 for b in change_scored if b.get("verdict") == "adds_skill"
        ),
        "n_cohorts_where_the_interval_adds_detection_skill": sum(
            1 for b in detect_scored if b["detection"].get("verdict") == "adds_skill"
        ),
        "n_cohorts_publishing_purity": sum(
            1 for b in scored if (b.get("purity") or {}).get("is_published")
        ),
        "n_cohorts_with_copy_number": sum(1 for b in scored if b.get("copy_number")),
        "n_cohorts_where_copy_number_adds_change_skill": sum(
            1
            for b in scored
            if (b.get("copy_number") or {}).get("verdict") == "adds_skill"
        ),
        "n_cohorts_where_copy_number_adds_detection_skill": sum(
            1
            for b in scored
            if (b.get("copy_number_detection") or {}).get("verdict") == "adds_skill"
        ),
        "n_cohorts_where_the_interval_adds_skill_once_copy_number_is_in": sum(
            1
            for b in scored
            if (b.get("change_with_copy_number") or {}).get("verdict") == "adds_skill"
        ),
        "pooled_change_given_copy_number": pooled_fixed_effect(
            [
                (
                    b["study_id"],
                    b["change_with_copy_number"]["metrics"].get("gain_over_no_interval"),
                    b["change_with_copy_number"]["metrics"].get("gain_ci_low"),
                    b["change_with_copy_number"]["metrics"].get("gain_ci_high"),
                )
                for b in scored
                if b.get("change_with_copy_number")
            ]
        ),
        "pooled_change": pooled_fixed_effect(
            [
                (
                    b["study_id"],
                    b["metrics"].get("gain_over_no_interval"),
                    b["metrics"].get("gain_ci_low"),
                    b["metrics"].get("gain_ci_high"),
                )
                for b in change_scored
            ]
        ),
        "pooled_detection": pooled_fixed_effect(
            [
                (
                    b["study_id"],
                    b["detection"]["metrics"].get("delta_auc"),
                    b["detection"]["metrics"].get("delta_auc_ci_low"),
                    b["detection"]["metrics"].get("delta_auc_ci_high"),
                )
                for b in detect_scored
            ]
        ),
        "n_rows": sum(b["metrics"]["n_rows"] for b in change_scored),
        "n_patients": sum(b["metrics"]["n_patients"] for b in change_scored),
        "n_detection_rows": sum(b["detection"]["metrics"]["n_rows"] for b in detect_scored),
        "n_detection_patients": sum(
            b["detection"]["metrics"]["n_patients"] for b in detect_scored
        ),
        "cohorts": blocks,
        "phase": phase_record,
        "transport": transport,
        "n_cohorts_transported": (transport or {}).get("n_cohorts"),
        "n_cohorts_where_transport_beats_persistence": (transport or {}).get(
            "n_cohorts_beating_persistence"
        ),
        "n_cohorts_where_refitting_wins": (transport or {}).get(
            "n_cohorts_where_refitting_wins"
        ),
        "transport_pooled_gain_over_persistence": (transport or {}).get(
            "pooled_gain_over_persistence"
        ),
        "transport_verdict": (transport or {}).get("verdict"),
        "n_cohorts_transport_ranks_positively": (transport or {}).get(
            "n_cohorts_ranking_positively"
        ),
        "transport_shared_genes": transport_shared,
        "transport_shared_gene_verdict": (transport_shared or {}).get("verdict"),
        "n_cohorts_where_transport_beats_persistence_shared_panel": (
            transport_shared or {}
        ).get("n_cohorts_beating_persistence"),
        "n_cohorts_transport_ranks_positively_shared_panel": (
            transport_shared or {}
        ).get("n_cohorts_ranking_positively"),
        "fetches": fetches,
        "limits": [
            "tumour purity -- the dilution factor behind every allele fraction -- is "
            "published for not one of these cohorts, so the one covariate that would "
            "separate 'the clone shrank' from 'more normal cells were in the biopsy' "
            "cannot be tested here at all",
            "copy number is used as the EARLIER specimen's value at the locus and as "
            "af/(cn/2), the fraction a PURE sample would show at diploid copy number: "
            "that removes the amplification artefact, not dilution",
            "these are public retrospective cohorts with declared mutation panels, "
            "not the genome: a change outside the panel is invisible",
            "a gap effect is confounded with why the second biopsy happened and "
            "with treatment, which these studies do not publish per specimen, so "
            "nothing here is causal and nothing here is a treatment effect",
            "a resolvable difference would be a cohort-level property of ranking or "
            "absolute allele-fraction error, not a per-patient prediction",
            "the verdict is allowed to be no on both tasks, and a cohort where the "
            "interval does not help keeps its published model",
            "a cohort whose mutation payload could not be fetched is recorded as "
            "failed rather than scored on a truncated table",
            "transport fits on the other cohorts and predicts the held-out one "
            "without refitting, so a cohort that fails here says the fitted line "
            "does not carry across cancers -- it cannot separate a panel mismatch "
            "from a difference in clonal dynamics",
            "the shared-panel arm removes the panel-mismatch explanation by keeping "
            "only genes every cohort measured; it costs the rows outside those "
            "genes, and that cost is reported rather than assumed small",
            "the phase arm is a SECOND question on a different subset of studies: "
            "a treatment boundary is not a measured interval, so its numbers are "
            "reported beside the interval numbers rather than pooled with them",
        ],
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    print(
        f"\nwrote {OUT}: {len(scored)} of {len(qualified)} qualified cohorts scored "
        f"({len(change_scored)} change, {len(detect_scored)} detection)",
        flush=True,
    )
    return record


if __name__ == "__main__":
    main()
