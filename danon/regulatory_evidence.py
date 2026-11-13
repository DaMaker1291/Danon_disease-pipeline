"""
What evidence a regulator would ask for, which public sources can carry it, and
which rung this repository actually stands on.

WHY THIS MODULE EXISTS
----------------------
The repository's banner says the software has not been shown to stop or cure
cancer or improve survival. That sentence is easy to state and hard to *use*:
a reader who wants to close the gap needs to know what the gap is made of, which
public data can narrow it, and which cannot narrow it at all no matter how much
of it is downloaded.

This module answers three questions with records rather than prose:

1. **The evidence ladder.** Five rungs from "the map names mechanisms that occur
   in real tumours" to "using the tool improves a patient outcome". Each rung
   names the design that would establish it. The repository has a measured
   answer on rung 1, a measured *prognostic association* on rung 2, and nothing
   on rungs 3-5. The rungs are not interchangeable, and no amount of rung-1 or
   rung-2 data rolls up into rung 4.

2. **Source capacity.** For each public cohort, what molecular data it holds and
   which outcome fields it *actually publishes* -- checked against the study's
   own clinical-attribute list by ``_regulatory_sources_probe.py`` and recorded
   in ``outputs_real/regulatory_sources_probe.json``, not remembered. A cohort
   that publishes mutations and no endpoint cannot support an association no
   matter how large it is.

3. **The audit ledger.** For every number this project publishes about coverage,
   the source file, the exact field, the function that reads it, and the command
   that re-derives it. That is the part a reviewer can check without trusting
   this docstring.

WHAT THIS MODULE IS NOT
-----------------------
It is not regulatory advice. The CDS classification below applies the four
statutory criteria in FD&C Act 520(o)(1)(E) to what the code does today and
states where the line falls; which side of it a product sits on is a
determination for FDA and counsel, made on the intended use, not a claim this
repository can make for itself.

It is also not a substitute for the trial. Nothing here can promote the tool:
the ladder has a rung for "a prospective study showed the decision changed and
the outcome improved", and this module reports that rung as empty rather than
letting a lower rung be read as if it were that one.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from danon.provenance import EvidenceStatus

__all__ = [
    "DataSource",
    "DATA_SOURCES",
    "EVIDENCE_RUNGS",
    "AUDIT_LEDGER",
    "source_catalog",
    "evidence_ladder",
    "audit_ledger",
    "outcome_field_availability",
    "outcome_gap_analysis",
    "catalog_probe_disagreements",
    "cds_classification",
    "REGULATORY_REFERENCES",
    "regulatory_references",
    "regulatory_evidence_provenance",
    "what_this_cannot_support",
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Written by ``_regulatory_sources_probe.py``; absent until the probe is run.
SOURCES_RECORD = os.path.join(ROOT, "outputs_real", "regulatory_sources_probe.json")

#: Written by ``_triage_cohort_probe.py``; the coverage numbers live here.
TRIAGE_RECORD = os.path.join(ROOT, "outputs_real", "triage_cohort.json")

#: Written by ``_online_survival_probe.py``; the one association measured here.
SURVIVAL_RECORD = os.path.join(ROOT, "outputs_real", "survival_association_probe.json")


# --------------------------------------------------------------------------- #
# Source capacity
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DataSource:
    """One public cohort, and precisely what it can and cannot bear.

    ``outcomes`` lists the ENDPOINT fields the study publishes, not what its
    paper discusses. ``supports`` lists the ladder rungs its data can enter;
    a cohort with mutations but no endpoint supports none of them beyond raw
    frequency counting.
    """

    id: str
    label: str
    url: str
    citation: str
    molecular: str
    outcomes: Tuple[str, ...]
    access: str
    supports: Tuple[str, ...]
    cannot: str
    #: ``cbioportal`` if ``_regulatory_sources_probe.py`` can check this study's
    #: clinical attributes live; ``manual`` if access is gated or the platform is
    #: not cBioPortal, in which case the catalog row is a citation and is not
    #: machine-verifiable here. Recording which is which keeps the probe from
    #: reporting a gated source as a failed fetch.
    probe_via: str = "cbioportal"


#: Verified against each study's published clinical-attribute list and its
#: data-access terms. ``_regulatory_sources_probe.py`` re-checks the outcome
#: fields live, so a study that changes its release fails the probe rather
#: than silently ageing into a stale claim here.
DATA_SOURCES: Tuple[DataSource, ...] = (
    DataSource(
        id="bm_nsclc_mskcc_2023",
        label="NSCLC brain metastases (MSK, Nat Commun 2023)",
        url="https://www.cbioportal.org/study/summary?id=bm_nsclc_mskcc_2023",
        citation=(
            "MSK-IMPACT sequencing of NSCLC brain metastases and matched "
            "primaries; public processed release on cBioPortal."
        ),
        molecular="MSK-IMPACT targeted panel: mutations and discrete copy number",
        outcomes=(
            "OS_MONTHS",
            "OS_STATUS",
            "PFS_MONTHS",
            "PFS_STATUS",
            "INTRACRANIAL_DISEASE_PROGRESSION",
        ),
        access="public cBioPortal API, no account",
        supports=("coverage", "association"),
        cannot=(
            "PFS is published but is not bound to a named treatment line or "
            "agent in the public release, so it cannot support a "
            "treatment-effect comparison -- only a prognostic one"
        ),
    ),
    DataSource(
        id="nsclc_ctdx_msk_2022",
        label="Metastatic NSCLC ctDNA (MSK, Nat Med 2022)",
        url="https://www.cbioportal.org/study/summary?id=nsclc_ctdx_msk_2022",
        citation=(
            "Prospective plasma ctDNA cohort in advanced NSCLC; public "
            "processed release on cBioPortal."
        ),
        molecular="ctDNA targeted panel: mutations and discrete copy number",
        outcomes=("OS_MONTHS", "OS_STATUS"),
        access="public cBioPortal API, no account",
        supports=("coverage", "association"),
        cannot=(
            "a plasma series is not a tissue series: absence of a call is "
            "shedding and panel breadth as much as tumour biology, and the "
            "cohort is not paired pre/post-treatment"
        ),
    ),
    DataSource(
        id="luad_mskimpact_2021",
        label="Lung adenocarcinoma (MSK-IMPACT, 2021)",
        url="https://www.cbioportal.org/study/clinicalData?id=luad_mskimpact_2021",
        citation="MSK-IMPACT lung adenocarcinoma cohort with clinical annotation.",
        molecular="MSK-IMPACT targeted panel",
        outcomes=("OS_MONTHS", "OS_STATUS", "DFS_MONTHS", "DFS_STATUS", "CRDB_SURVIVAL_STATUS"),
        access="public cBioPortal API, no account",
        supports=("coverage", "association"),
        cannot=(
            "OS is measured from sequencing in some MSK releases and can be "
            "zero for deaths before sequencing, so its time origin must be "
            "read in the clinical file before any survival model uses it"
        ),
    ),
    DataSource(
        id="luad_tcga_pan_can_atlas_2018",
        label="TCGA lung adenocarcinoma (PanCancer Atlas)",
        url="https://www.cbioportal.org/study/summary?id=luad_tcga_pan_can_atlas_2018",
        citation=(
            "TCGA Pan-Cancer Clinical Data Resource defines OS, PFI, DFI and "
            "DSS for the TCGA cohorts."
        ),
        molecular="Whole-exome/RNA sequencing, copy number, methylation",
        outcomes=("OS_MONTHS", "OS_STATUS", "PFS_MONTHS", "PFS_STATUS"),
        access="public cBioPortal; some raw data types are controlled-access",
        supports=("coverage", "association"),
        cannot=(
            "TCGA was built to characterise tumours, not to record treatment: "
            "PFI is a disease-course interval, not trial-style "
            "treatment-specific PFS, and treatment histories are sparse"
        ),
    ),
    DataSource(
        id="msk_met_2021",
        label="MSK-MET pan-cancer metastatic cohort",
        url="https://www.cbioportal.org/study?id=msk_met_2021",
        citation="Pan-cancer MSK cohort with metastatic-site and outcome annotation.",
        molecular="MSK-IMPACT targeted panel",
        outcomes=("OS_MONTHS", "OS_STATUS"),
        access="public cBioPortal API, no account",
        supports=("coverage", "association"),
        cannot=(
            "'clinical outcome data' here means survival and metastatic "
            "pattern, not a curated response endpoint"
        ),
    ),
    DataSource(
        id="genie_bpc_nsclc_v2",
        label="AACR Project GENIE BPC NSCLC v2.0-public",
        url="https://aacrprojectgenie.org/data/bpc-nsclc-v2-0-public/",
        citation=(
            "Choudhury et al. AACR Project GENIE Biopharma Collaborative "
            "NSCLC cohort: curated treatment, imaging assessment and OS."
        ),
        molecular="Clinical-grade NGS plus biomarker data including PD-L1",
        outcomes=(
            "OS",
            "PFS_IMAGING",
            "PFS_MEDICAL_ONCOLOGY",
            "RESPONSE_CATEGORY",
        ),
        access="public via Synapse account and cBioPortal subset; use terms apply",
        supports=("coverage", "association", "tool_output_validation"),
        cannot=(
            "investigational drugs are masked and no dosing is supplied, so it "
            "can validate whether a tool's reading tracks a curated endpoint "
            "but cannot establish that acting on the tool changes that endpoint"
        ),
        probe_via="manual",
    ),
    DataSource(
        id="project_data_sphere",
        label="Project Data Sphere (trial-level patient data)",
        url="https://data.projectdatasphere.org/",
        citation="De-identified oncology trial data contributed by sponsors and NCTN.",
        molecular="none as a platform rule; check each trial for biomarker linkage",
        outcomes=("OS", "PFS", "RESPONSE"),
        access="registration plus data-use agreement; NCTN data needs an NCI agreement",
        supports=("association", "tool_output_validation"),
        cannot=(
            "not a paired genomics-plus-outcomes resource: without molecular "
            "files it cannot speak to a molecular triage at all"
        ),
        probe_via="manual",
    ),
    DataSource(
        id="seer",
        label="SEER and SEER-linked genetic testing",
        url="https://seer.cancer.gov/data/specialized/available-databases/genetic-testing-ga-ca-request/",
        citation="NCI population-based cancer registry with specialised linkages.",
        molecular=(
            "standard SEER has none; the Georgia/California linkage carries "
            "germline-style gene-level categorical results for ~100 genes"
        ),
        outcomes=("OS", "CAUSE_SPECIFIC_SURVIVAL"),
        access=(
            "restricted: US institution, SEER Research Plus access, study plan, "
            "IRB documentation, secure enclave"
        ),
        supports=("association",),
        cannot=(
            "population registry, not a somatic tumour-sequencing cohort: it "
            "cannot support a claim about resistance mechanisms"
        ),
        probe_via="manual",
    ),
    DataSource(
        id="flatiron_fmi_cgdb",
        label="Flatiron Health-Foundation Medicine clinico-genomic database",
        url="https://resources.flatiron.com/real-world-evidence/our-journey-to-integrating-real-world-clinical-outcomes-and-genomics",
        citation="Foundation Medicine CGP joined to Flatiron longitudinal EHR data.",
        molecular="Foundation Medicine comprehensive genomic profiling",
        outcomes=("OS", "PROGRESSION", "TUMOUR_RESPONSE"),
        access="commercial licence; not an open download",
        supports=("association", "tool_output_validation"),
        cannot=(
            "licence-gated, so nothing derived from it can be published as an "
            "open, re-derivable number in this repository"
        ),
        probe_via="manual",
    ),
)


def source_catalog() -> List[Dict[str, Any]]:
    """Every catalogued source as a JSON-safe row, with its capacity stated."""
    return [
        {
            "id": s.id,
            "label": s.label,
            "url": s.url,
            "citation": s.citation,
            "molecular": s.molecular,
            "outcomes": list(s.outcomes),
            "access": s.access,
            "supports": list(s.supports),
            "cannot": s.cannot,
            "probe_via": s.probe_via,
        }
        for s in DATA_SOURCES
    ]


# --------------------------------------------------------------------------- #
# The evidence ladder
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EvidenceRung:
    """One rung, the design that establishes it, and where this repo stands."""

    rung: int
    question: str
    design_required: str
    what_this_repo_has: str
    status: EvidenceStatus
    why_not_higher: str


#: The ladder. Rung 1 and 2 are measured here; 3-5 are not, and the module says
#: so in the same structure rather than in a footnote.
EVIDENCE_RUNGS: Tuple[EvidenceRung, ...] = (
    EvidenceRung(
        rung=1,
        question="Do the mechanisms the resistance map names occur in real tumours?",
        design_required=(
            "Count each named mechanism in public sequenced cohorts; compare "
            "against mechanisms the map does NOT name."
        ),
        what_this_repo_has=(
            "2,943 samples / 736 EGFR-mutant across two public MSK cohorts: "
            "154 named events, 21 unnamed (NRAS 9, CCND1 6, FGFR1 6), 88% "
            "coverage. Recorded in outputs_real/triage_cohort.json."
        ),
        status=EvidenceStatus.ESTABLISHED,
        why_not_higher=(
            "this measures that mechanisms occur and that the map has a "
            "measured residual; it says nothing about any patient's outcome"
        ),
    ),
    EvidenceRung(
        rung=2,
        question="Does a score this repository computes associate with survival?",
        design_required=(
            "A pre-specified association test on a public cohort with a "
            "published endpoint, with a permutation null and explicit refusals."
        ),
        what_this_repo_has=(
            "One tested: the GLASS re-detection score against OS (Harrell's C "
            "0.412, 1,000-shuffle two-sided p=0.002, n=173/126 events), which "
            "crosses 1 once age and IDH are adjusted for. Recorded in "
            "outputs_real/survival_association_probe.json."
        ),
        status=EvidenceStatus.EMERGING_HUMAN,
        why_not_higher=(
            "a prognostic association in one cohort is not a treatment effect, "
            "is not causal, and does not survive adjustment -- it is grounds "
            "for a hypothesis, not for a claim"
        ),
    ),
    EvidenceRung(
        rung=3,
        question="Does the triage's reading agree with a curated clinical endpoint?",
        design_required=(
            "Compute the tool's output on a cohort with curated treatment and "
            "response (GENIE BPC NSCLC), pre-specify concordance against the "
            "curated endpoint, and report agreement and disagreement."
        ),
        what_this_repo_has="nothing: no tool output has been scored against a curated endpoint",
        status=EvidenceStatus.UNKNOWN,
        why_not_higher=(
            "GENIE BPC is the cohort that could carry this, and it is not "
            "wired here; a single-cohort concordance would still not be "
            "clinical utility"
        ),
    ),
    EvidenceRung(
        rung=4,
        question="Does showing the triage change what a tumour board orders, and does that help?",
        design_required=(
            "A prospective randomised decision-change study with a patient- "
            "important endpoint (see danon/decision_change_study_protocol.md)."
        ),
        what_this_repo_has="nothing: the protocol is written; no patient has been enrolled",
        status=EvidenceStatus.UNKNOWN,
        why_not_higher=(
            "this is the only rung that can speak to benefit, and it requires "
            "a trial this repository cannot run"
        ),
    ),
    EvidenceRung(
        rung=5,
        question="Is the tool cleared or approved for that use?",
        design_required=(
            "Premarket submission on the strength of rungs 3-4, with the "
            "intended use exactly matching what was demonstrated."
        ),
        what_this_repo_has="nothing: no submission, no Q-Sub, no cleared predicate",
        status=EvidenceStatus.UNKNOWN,
        why_not_higher=(
            "regulatory status follows evidence; it cannot be asserted ahead "
            "of it, and the tool's current function is not one that claims "
            "outcome benefit"
        ),
    ),
)


def evidence_ladder() -> List[Dict[str, Any]]:
    """The ladder as JSON-safe rows, each with its honest standing."""
    return [
        {
            "rung": r.rung,
            "question": r.question,
            "design_required": r.design_required,
            "what_this_repo_has": r.what_this_repo_has,
            "status": r.status.value,
            "why_not_higher": r.why_not_higher,
        }
        for r in EVIDENCE_RUNGS
    ]


# --------------------------------------------------------------------------- #
# Audit ledger: every published number, and how to re-derive it
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LedgerEntry:
    """One published quantity, bound to its bytes and its re-derivation."""

    quantity: str
    value: str
    record: str
    field: str
    read_by: str
    rederive: str


AUDIT_LEDGER: Tuple[LedgerEntry, ...] = (
    LedgerEntry(
        quantity="samples examined",
        value="2943",
        record="outputs_real/triage_cohort.json",
        field="summary.n_samples",
        read_by="danon.triage_validation.load_triage_cohort",
        rederive="python _triage_cohort_probe.py  (needs network; rewrites the record)",
    ),
    LedgerEntry(
        quantity="EGFR-mutant samples",
        value="736",
        record="outputs_real/triage_cohort.json",
        field="summary.n_egfr_mutant_samples",
        read_by="danon.triage_validation.triage_cohort_summary",
        rederive="python _triage_cohort_probe.py",
    ),
    LedgerEntry(
        quantity="map-named bypass events",
        value="154",
        record="outputs_real/triage_cohort.json",
        field="summary.map_named_events",
        read_by="danon.coverage_analysis.coverage_summary",
        rederive="python _triage_cohort_probe.py",
    ),
    LedgerEntry(
        quantity="map-unnamed bypass events",
        value="21",
        record="outputs_real/triage_cohort.json",
        field="summary.map_unnamed_events",
        read_by="danon.coverage_analysis.coverage_summary",
        rederive="python _triage_cohort_probe.py",
    ),
    LedgerEntry(
        quantity="map coverage fraction",
        value="0.88",
        record="outputs_real/triage_cohort.json",
        field="summary.map_coverage_fraction",
        read_by="danon.coverage_analysis.coverage_summary",
        rederive="python _triage_cohort_probe.py",
    ),
    LedgerEntry(
        quantity="T790M samples",
        value="97",
        record="outputs_real/triage_cohort.json",
        field="summary.t790m_samples",
        read_by="danon.triage_validation.triage_cohort_summary",
        rederive="python _triage_cohort_probe.py",
    ),
    LedgerEntry(
        quantity="C797S samples",
        value="20",
        record="outputs_real/triage_cohort.json",
        field="summary.c797s_samples",
        read_by="danon.triage_validation.triage_cohort_summary",
        rederive="python _triage_cohort_probe.py",
    ),
    LedgerEntry(
        quantity="unnamed residual by gene",
        value="NRAS 9, CCND1 6, FGFR1 6",
        record="outputs_real/triage_cohort.json",
        field="summary.unnamed_by_gene",
        read_by="danon.coverage_analysis.coverage_summary",
        rederive="python _triage_cohort_probe.py",
    ),
    LedgerEntry(
        quantity="parser verdicts on a supplied report",
        value="per-reading detected / tested_negative / not_assessed",
        record="(computed, no record)",
        field="ParsedReport.readings[].evidence",
        read_by="danon.report_intake.parse_report",
        rederive="python -c \"from danon.report_intake import parse_report; print(parse_report(TEXT).readings)\"",
    ),
    LedgerEntry(
        quantity="parser rule audit (untested never reads as negative)",
        value="0 problems",
        record="(computed, no record)",
        field="report_intake_audit() -> list",
        read_by="danon.report_intake.report_intake_audit",
        rederive="python -c \"from danon.report_intake import report_intake_audit; print(report_intake_audit())\"",
    ),
    LedgerEntry(
        quantity="survival association C-index",
        value="0.4118, p=0.002, n=173/126 events",
        record="outputs_real/survival_association_probe.json",
        field="model_score.observed_c_index / p_two_sided",
        read_by="(record only; generated by _online_survival_probe.py)",
        rederive="python -u _online_survival_probe.py  (needs network)",
    ),
)


def audit_ledger() -> List[Dict[str, str]]:
    """The ledger as rows a reviewer can walk without executing anything."""
    return [
        {
            "quantity": e.quantity,
            "value": e.value,
            "record": e.record,
            "field": e.field,
            "read_by": e.read_by,
            "rederive": e.rederive,
        }
        for e in AUDIT_LEDGER
    ]


# --------------------------------------------------------------------------- #
# Live source check: which endpoints a study actually publishes
# --------------------------------------------------------------------------- #


def _load_sources_record(path: str = SOURCES_RECORD) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None


def outcome_field_availability(
    path: str = SOURCES_RECORD,
) -> Dict[str, Any]:
    """What each probed study actually publishes, or that it was never probed.

    A missing record is reported as ``status: not_probed`` rather than as an
    empty result, because "no study has an endpoint" and "nobody looked" are
    different statements and only one of them is true here.
    """
    record = _load_sources_record(path)
    if record is None:
        return {
            "status": "not_probed",
            "why": (
                "outputs_real/regulatory_sources_probe.json is absent; run "
                "python _regulatory_sources_probe.py to check each study's "
                "published clinical attributes"
            ),
            "studies": [],
        }

    return {
        "status": "probed",
        "generated_utc": record.get("generated_utc"),
        "api": record.get("api"),
        "studies": record.get("studies", []),
        "outcome_field_summary": record.get("outcome_field_summary", {}),
        "limits": record.get("limits", []),
    }


def catalog_probe_disagreements(path: str = SOURCES_RECORD) -> List[str]:
    """Where the catalog and the live release disagree, as strings.

    Empty means every catalogued outcome field is still published. A non-empty
    list means the catalog has aged: a study changed its release, or a field
    name moved. The disagreement is reported rather than resolved silently,
    because a capacity claim that outlives its evidence is exactly the failure
    mode this module exists to prevent.
    """
    record = _load_sources_record(path)
    if record is None:
        return ["no probe record: run python _regulatory_sources_probe.py"]

    probed = {
        s.get("study_id"): s for s in record.get("studies", []) if s.get("fetched")
    }
    problems: List[str] = []
    for source in DATA_SOURCES:
        if source.probe_via != "cbioportal":
            # Gated or non-cBioPortal: the row is a citation, not a fetch. Not
            # a failure -- but it must still be labelled, so a reader knows the
            # capacity claim was not machine-checked.
            continue
        entry = probed.get(source.id)
        if entry is None:
            problems.append(f"{source.id}: catalogued but not probed (or fetch failed)")
            continue
        present = {f.upper() for f in entry.get("outcome_fields_present", [])}
        for field in source.outcomes:
            if field.upper() not in present:
                problems.append(
                    f"{source.id}: catalog says {field} is published; the release "
                    f"does not list it"
                )
    return problems


def outcome_gap_analysis(path: str = SOURCES_RECORD) -> Dict[str, Any]:
    """What a decision-change trial needs, against what public data provides.

    The point of the table is that the trial's endpoint does not exist in any
    public cohort: no downloaded file contains "did the board order a different
    test after seeing the triage". That column has to be collected.
    """
    availability = outcome_field_availability(path)
    have = {}
    if availability["status"] == "probed":
        for study in availability["studies"]:
            for field in study.get("outcome_fields_present", []):
                have.setdefault(field, []).append(study.get("study_id"))

    needed = [
        {
            "what_a_trial_needs": "which tests the board ordered, before and after seeing the triage",
            "in_public_data": False,
            "note": (
                "this is the study's own primary endpoint and no public cohort "
                "records it; it must be collected prospectively"
            ),
        },
        {
            "what_a_trial_needs": "a patient-important outcome (OS, PFS, time to right treatment)",
            "in_public_data": bool(have),
            "note": (
                f"published in {len(have)} probed endpoint field(s): "
                f"{sorted(have)}" if have else "no probed study publishes an endpoint"
            ),
        },
        {
            "what_a_trial_needs": "treatment line and agent per patient",
            "in_public_data": "PARTIAL",
            "note": (
                "GENIE BPC carries curated lines; MSK and TCGA releases do not "
                "uniformly, and GENIE's main registry does not"
            ),
        },
        {
            "what_a_trial_needs": "the triage's own output, computed on the same patients",
            "in_public_data": False,
            "note": (
                "computed locally by danon.coverage_analysis from report text; "
                "no public cohort ships the report text this parser reads"
            ),
        },
        {
            "what_a_trial_needs": "randomisation and a contemporaneous control arm",
            "in_public_data": False,
            "note": "by definition unavailable in any retrospective cohort",
        },
    ]
    return {
        "needs": needed,
        "public_endpoint_fields_by_study": {k: sorted(set(v)) for k, v in have.items()},
        "verdict": (
            "public data can support rungs 1-3; the trial's endpoint (decision "
            "change under randomisation) exists in no public cohort and cannot "
            "be substituted for"
        ),
    }


# --------------------------------------------------------------------------- #
# Device / CDS classification, applied to what the code does today
# --------------------------------------------------------------------------- #

#: The documents the classification below is applied from. Kept as data so a
#: reviewer can read the source rather than take this module's word for it, and
#: so a superseded guidance is replaced in one place.
REGULATORY_REFERENCES: Tuple[Tuple[str, str], ...] = (
    (
        "FDA -- Clinical Decision Support Software (device-software function step 6)",
        "https://www.fda.gov/medical-devices/digital-health-center-excellence/"
        "step-6-software-function-intended-provide-clinical-decision-support",
    ),
    (
        "FDA -- Clinical Decision Support Software FAQ",
        "https://www.fda.gov/medical-devices/software-medical-device-samd/"
        "clinical-decision-support-software-frequently-asked-questions-faqs",
    ),
    (
        "FDA -- 510(k) premarket notification",
        "https://www.fda.gov/medical-devices/premarket-submissions-selecting-and-preparing-correct-submission/"
        "premarket-notification-510k",
    ),
    (
        "FDA -- De Novo classification request",
        "https://www.fda.gov/medical-devices/premarket-submissions-selecting-and-preparing-correct-submission/"
        "de-novo-classification-request",
    ),
    (
        "FDA -- Content of premarket submissions for device software functions",
        "https://www.fda.gov/regulatory-information/search-fda-guidance-documents/"
        "content-premarket-submissions-device-software-functions",
    ),
    (
        "FDA -- Global approach to Software as a Medical Device (IMDRF risk framework)",
        "https://www.fda.gov/medical-devices/software-medical-device-samd/"
        "global-approach-software-medical-device",
    ),
    (
        "FDA -- In vitro companion diagnostic devices",
        "https://www.fda.gov/regulatory-information/search-fda-guidance-documents/"
        "in-vitro-companion-diagnostic-devices",
    ),
    (
        "FDA -- Oncology companion diagnostic group/class labeling",
        "https://www.fda.gov/regulatory-information/search-fda-guidance-documents/"
        "developing-and-labeling-in-vitro-companion-diagnostic-devices-specific-group-oncology-therapeutic",
    ),
)


#: FD&C Act 520(o)(1)(E): all four must hold for a health-professional CDS
#: function to be excluded from the device definition.
CDS_CRITERIA: Tuple[Tuple[str, str, str, bool], ...] = (
    (
        "1. Does not acquire, process or analyse a medical image or an IVD signal",
        "The parser reads report TEXT, not raw sequencing signal: it tokenises "
        "sentences into detected / tested_negative / not_assessed. It never "
        "interprets a variant call or a read count.",
        "holds for the text-level function; the moment it scores raw signal or "
        "variant significance it would fail this criterion",
        True,
    ),
    (
        "2. Displays, analyses or prints medical information about a patient",
        "coverage_summary / parser_gap_analysis display cohort coverage and the "
        "readings of the supplied report.",
        "holds",
        True,
    ),
    (
        "3. Supports a professional's recommendation rather than directing it",
        "The output is a gap list and a status per mechanism. There is no dose "
        "field, no treatment directive and no ranked recommendation; "
        "forbidden_output_audit fails the build if one is added.",
        "holds today; adding a treatment recommendation would break it",
        True,
    ),
    (
        "4. Enables the professional to independently review the basis",
        "Every reading carries `evidence` (the source segment, verbatim) and "
        "`reason`; the cohort numbers carry their record, field and re-derive "
        "command in AUDIT_LEDGER.",
        "holds, and is the property to protect: if a verdict stops carrying "
        "its source segment, this criterion is lost",
        True,
    ),
)


def regulatory_references() -> List[Dict[str, str]]:
    """The guidance documents the classification is applied from."""
    return [
        {"title": title, "url": url} for title, url in REGULATORY_REFERENCES
    ]


def cds_classification() -> Dict[str, Any]:
    """Apply the four statutory criteria to the tool as it exists today.

    The verdict is deliberately narrow: it says the CURRENT functions sit in
    the space the statute excludes, that the determination is FDA's and
    counsel's to make, and that every function that would claim outcome
    benefit falls outside it.
    """
    rows = [
        {
            "criterion": c,
            "how_this_tool_meets_it": how,
            "where_it_could_fail": risk,
            "meets_today": ok,
        }
        for c, how, risk, ok in CDS_CRITERIA
    ]
    return {
        "criteria": rows,
        "all_met_today": all(r["meets_today"] for r in rows),
        "verdict": (
            "The functions present today plausibly fall within the "
            "non-device CDS exclusion, because they display information, make "
            "no directive, and expose their basis. That is not a determination "
            "this repository can make: intended use is set by the product, and "
            "FDA and counsel decide. What can be said plainly is the converse: "
            "any function that predicts response, recommends a treatment, or "
            "claims outcome benefit leaves that space and becomes a device "
            "function requiring premarket evidence the repository does not have."
        ),
        "what_would_make_it_a_device_function": [
            "interpreting a variant call or allele fraction for clinical significance",
            "emitting a patient-specific treatment directive or ranked therapy",
            "claiming that following its output improves an outcome",
            "timing a recommendation to a critical clinical decision without independent review",
        ],
    }


# --------------------------------------------------------------------------- #
# Honesty envelope
# --------------------------------------------------------------------------- #


def regulatory_evidence_provenance() -> Dict[str, EvidenceStatus]:
    return {
        "coverage_numbers_are_traced_to_a_recorded_probe": EvidenceStatus.ESTABLISHED,
        "public_cohorts_publish_survival_endpoints": EvidenceStatus.ESTABLISHED,
        "public_cohorts_publish_decision_change": EvidenceStatus.PROVEN_FAILED,
        "triage_output_agrees_with_a_curated_endpoint": EvidenceStatus.UNKNOWN,
        "triage_changes_a_decision": EvidenceStatus.UNKNOWN,
        "triage_improves_an_outcome": EvidenceStatus.UNKNOWN,
        "tool_holds_a_regulatory_clearance": EvidenceStatus.PROVEN_FAILED,
    }


def what_this_cannot_support() -> List[str]:
    return [
        "a claim of survival benefit: rung 4 is empty and no public dataset "
        "records the trial's endpoint",
        "a prevalence estimate: every catalogued cohort is a selected series "
        "whose counts carry no interval",
        "substitution of downloaded data for a prospective trial: decision "
        "change under randomisation exists in no public file",
        "a companion-diagnostic role: the parser reads report text and makes "
        "no analytical validation claim about any assay",
        "a claim of CDS exemption: classification is FDA's and counsel's "
        "determination on the product's intended use, not a repository's",
        "that a single-cohort concordance would be clinical utility: rung 3 "
        "is agreement with an endpoint, not benefit from acting on it",
    ]
