"""
What the resistance map was checked against, and what that check is worth.

Two public MSK cohorts were queried once by ``_triage_cohort_probe.py`` and the
result was recorded to ``outputs_real/triage_cohort.json``. This module reads
that record. It makes no network call, so the claims audit and the UI can use
real-cohort numbers offline and reproducibly.

WHAT THE RECORD SHOWED
----------------------
In 2,943 samples (736 EGFR-mutant), the mechanisms the map names occur in real
tumours: T790M in 97, C797S in 20, and 154 EGFR-mutant sample-events carrying a
named bypass route. The same run found a gap the map did not name -- PIK3CA and
PTEN together accounted for 31 events -- which was then added to the map. A
second run named the residual (NRAS, CCND1 amplification, FGFR1 amplification)
and coverage settled at 88%.

That sequence is the point: the map was measured, found incomplete, and changed.
A map that had covered everything it happened to list would have proved nothing.

WHAT THIS IS NOT
----------------
Not a prevalence estimate: both cohorts are selected series (resected brain
metastases; a plasma ctDNA series), so a rate here is a rate in that cohort.
Not evidence that the triage helps a patient: that requires a prospective study.
The counts carry no interval -- samples are not independent units of a trial.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from danon.provenance import EvidenceStatus

__all__ = [
    "load_triage_cohort",
    "triage_cohort_summary",
    "triage_cohort_provenance",
    "pipeline_record",
    "what_the_cohort_check_cannot_show",
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The recorded probe result. Committed with the repository so the UI and the
#: audit read the same bytes; regenerating it needs network access.
RECORD = os.path.join(ROOT, "outputs_real", "triage_cohort.json")

#: The pipeline re-derivation of the same numbers, with the digest of every
#: response it read. Absent in a clone that has never run the pipeline; the
#: summary then says so instead of implying the bytes were digested.
PIPELINE_RECORD = os.path.join(ROOT, "outputs_real", "pipeline_run.json")


def load_triage_cohort(path: str = RECORD) -> Dict[str, Any]:
    """Read the recorded probe result. Raises if it is absent."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def triage_cohort_summary(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The compact block the dossier carries and the screen renders.

    A missing record is reported as ``status: not_recorded`` rather than
    omitted: a dossier that silently dropped its external check would look
    identical to one that passed it.
    """
    if payload is None:
        try:
            payload = load_triage_cohort()
        except FileNotFoundError:
            return {
                "status": "not_recorded",
                "why": (
                    "outputs_real/triage_cohort.json is absent; run "
                    "_triage_cohort_probe.py to record the external check"
                ),
                "coverage_is_a_measurement": False,
            }

    summary = payload["summary"]
    return {
        "status": "recorded",
        "source": payload["source"],
        "generated_utc": payload["generated_utc"],
        "n_samples": summary["n_samples"],
        "n_egfr_mutant_samples": summary["n_egfr_mutant_samples"],
        "resistance_variants": {
            "T790M": summary["t790m_samples"],
            "C797S": summary["c797s_samples"],
        },
        "map_named_events": summary["map_named_events"],
        "map_unnamed_events": summary["map_unnamed_events"],
        "map_coverage_fraction": summary["map_coverage_fraction"],
        "unnamed_by_gene": summary.get("unnamed_by_gene", {}),
        "reading": summary["reading"],
        "cohorts": [
            {
                "study_id": c["study_id"],
                "label": c["label"],
                "n_samples": c["n_samples"],
                "n_egfr_mutant_samples": c["n_egfr_mutant_samples"],
                "resistance_variants": c["resistance_variants_observed"],
                "bypass_events_among_egfr_mutant": c["bypass_events_among_egfr_mutant"],
                "map_coverage_fraction": c["map_coverage_fraction"],
            }
            for c in payload["cohorts"]
        ],
        "limits": payload["limits"],
        "mechanism_rows": _mechanism_rows(payload),
        "pipeline": pipeline_record(payload),
        "cannot_show": what_the_cohort_check_cannot_show(),
        "coverage_is_a_measurement": True,
        "coverage_is_a_prevalence": False,
    }


def _mechanism_rows(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Per-mechanism rows, joined lazily to avoid a module-level import cycle.

    ``danon.coverage_analysis`` imports ``danon.cancer_dossier`` inside its own
    function for the same reason; importing it here at module scope would close
    the loop through the dossier, which imports this module.
    """
    from danon.coverage_analysis import mechanism_evidence_table

    return mechanism_evidence_table(payload)


def pipeline_record(
    cohort_payload: Optional[Dict[str, Any]] = None,
    path: str = PIPELINE_RECORD,
) -> Dict[str, Any]:
    """Which bytes the coverage numbers came from, and whether they reproduce.

    The committed ``triage_cohort.json`` was written by the one-off probe. The
    pipeline re-derives the same summary from digested cBioPortal responses, so
    a reader can see two independent paths to the same number rather than one
    undated JSON. This function reports both: the run, the source of every
    answer (network / cache / cache_fallback), the payload digest behind each
    one, and whether the run's summary agrees with the committed record.

    A missing pipeline record is ``status: not_recorded`` -- not an empty fetch
    list, which would read as "zero requests, zero problems".
    """
    try:
        with open(path, encoding="utf-8") as fh:
            run = json.load(fh)
    except FileNotFoundError:
        return {
            "status": "not_recorded",
            "why": (
                "outputs_real/pipeline_run.json is absent; the committed "
                "triage_cohort.json stands on its own, but no response digests "
                "have been recorded for it"
            ),
        }

    fetches = run.get("fetches") or []
    sources = [f.get("source", "unknown") for f in fetches]

    if cohort_payload is None:
        try:
            cohort_payload = load_triage_cohort()
        except FileNotFoundError:
            cohort_payload = None

    disagreements: List[str] = []
    compared = False
    if cohort_payload is not None:
        run_summary = run.get("summary") or {}
        committed = cohort_payload.get("summary") or {}
        fields = (
            "n_samples",
            "n_egfr_mutant_samples",
            "map_named_events",
            "map_unnamed_events",
        )
        compared = True
        for field in fields:
            if run_summary.get(field) != committed.get(field):
                disagreements.append(
                    f"{field}: pipeline {run_summary.get(field)!r} vs committed "
                    f"{committed.get(field)!r}"
                )
        run_cov = run_summary.get("map_coverage_fraction")
        committed_cov = committed.get("map_coverage_fraction")
        if run_cov is None or committed_cov is None or abs(run_cov - committed_cov) > 1e-9:
            disagreements.append(
                f"map_coverage_fraction: pipeline {run_cov!r} vs committed "
                f"{committed_cov!r}"
            )

    return {
        "status": "recorded",
        "generated_utc": run["generated_utc"],
        "offline": bool(run.get("offline")),
        "source": run.get("source"),
        "n_requests": len(fetches),
        "n_from_network": sources.count("network"),
        "n_from_cache": sources.count("cache"),
        "n_cache_fallback": sources.count("cache_fallback"),
        "requests": [
            {
                "url": f.get("url", ""),
                "source": f.get("source", "unknown"),
                "payload_sha256": f.get("payload_sha256", ""),
                "n_records": f.get("n_records"),
            }
            for f in fetches
        ],
        "reproduces_committed_record": (None if not compared else not disagreements),
        "disagreements": disagreements,
    }


def triage_cohort_provenance() -> Dict[str, EvidenceStatus]:
    """Three different questions, three different answers.

    The mechanisms existing in real tumours is measured here. The frequency of
    anything in the disease is not: these are selected cohorts. Whether the
    triage changes an outcome is untested.
    """
    return {
        "mechanisms_occur_in_real_tumours": EvidenceStatus.ESTABLISHED,
        "cohort_frequency_is_population_prevalence": EvidenceStatus.PROVEN_FAILED,
        "resistance_map_is_complete": EvidenceStatus.PROVEN_FAILED,
        "triage_improves_outcomes": EvidenceStatus.UNKNOWN,
    }


def what_the_cohort_check_cannot_show() -> List[str]:
    return [
        "that the triage improves survival, time-to-right-treatment or any outcome: "
        "it was checked for coverage against a cohort, not for benefit",
        "that a mechanism is present in a particular patient: a cohort count says "
        "nothing about one tumour",
        "the prevalence of any mechanism in the disease: both cohorts are selected "
        "series, and the counts carry no interval",
        "that the map is complete: 12% of the observed bypass events are still "
        "unnamed, and that residual is recorded rather than rounded away",
        "that a named mechanism has an effective countermeasure: the countermeasure "
        "column is a mechanism class, not a result",
    ]
