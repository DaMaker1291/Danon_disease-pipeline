"""
The milestone before the treatment optimiser: does any cohort link all five?

WHY THIS EXISTS
---------------
The research plan asks one narrow question before any treatment-response code is
written:

    Which public cohort carries, per patient, (1) a molecular profile before
    treatment, (2) the treatment actually received and its timing, (3) a
    follow-up molecular measurement, (4) a clinical response or progression
    endpoint, and (5) the baseline characteristics? And how many patients
    survive all five?

That question is answerable mechanically from a cohort's *declared clinical
attribute inventory* -- the field list a study publishes -- and this module
answers it for every cBioPortal study the interval census already fetched.

The reason it needs a module rather than a grep: a substring screen over field
names is wrong in a specific, flattering direction. Measured on the 551 studies
in ``data/cbioportal_interval_cache``, a loose screen for a treatment field
matches 258 studies, and the commonest three matches are

    NEW_TUMOR_EVENT_AFTER_INITIAL_TREATMENT   (69 studies)
    PRIOR_TREATMENT                           (41)
    RADIATION_TREATMENT_ADJUVANT              (38)

none of which names an agent, a line, or a start date. ``TREATMENT_OUTCOME_FIRST_COURSE``
is an outcome, not an exposure; ``DAYS_TO_COLLECTION`` dates a specimen, not a
treatment. A screen that counted those would report a cohort that can support
treatment-response learning. It cannot. So every requirement below is stated
twice -- what satisfies it, and which fields that *look* like they satisfy it are
refused -- and the refusals are data, carried in the report next to the counts.

WHAT THIS MEASURES, AND WHAT IT DOES NOT
----------------------------------------
It measures **field availability**, and it measures it conservatively: an
attribute being declared is not the same as its values being populated, and a
populated value is not the same as a valid date. So the patient count this
audit reports is labelled ``upper_bound`` everywhere it appears: it is the
number of patients who would survive all five requirements *if every declared
field were complete and correctly timed*. The real count is at most that, and
the audit cannot tell you how much less.

The verdict it can defend is the negative one. If no study declares a
treatment-start anchor, then no amount of value cleaning makes that study able
to order a specimen against a treatment line, and treatment-response prediction
cannot be trained on it. ``verdict`` is therefore ``NO_COHORT_LINKS_ALL_FIVE``
or ``CANDIDATE_COHORTS_EXIST``, and the second is an invitation to open the
clinical data, not evidence that it is complete.

WHAT THIS IS NOT
----------------
Not a substitute for reading the cohort's data dictionary and its supplementary
methods. Not a claim that a patient-level linked dataset does not exist in the
world -- only that none of the studies enumerated here declares one. And not
permission to start the treatment optimiser: ``gate()`` refuses that unlock even
when a forecast module has been shown to work, because predicting evolution and
predicting which treatment helps are different claims with different data.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "Requirement",
    "LINKAGE_REQUIREMENTS",
    "PRIMARY_OBJECTIVE",
    "OBJECTIVES",
    "ModuleStatus",
    "EvoCastModule",
    "MODULES",
    "GateDecision",
    "derive_status",
    "DerivedStatus",
    "LINKAGE_DEPENDENT",
    "gate",
    "remission_guarantee",
    "GuaranteeRefusal",
    "CURE_GUARANTEE",
    "calibrated_response_report",
    "StudyVerdict",
    "classify",
    "funnel",
    "longitudinal_intersection",
    "build_report",
    "attribute_inventory",
    "render_report",
    "what_this_audit_cannot_establish",
]


# --------------------------------------------------------------------------- #
# The objective, stated so it cannot drift into "fastest shrinkage"
# --------------------------------------------------------------------------- #


PRIMARY_OBJECTIVE = (
    "Maximise the probability of a durable clinical response within a clinically "
    "relevant time horizon, subject to acceptable safety constraints."
)


@dataclass(frozen=True)
class Objective:
    """One dimension the comparison may expose. None of them is a score."""

    id: str
    question: str
    direction: str


OBJECTIVES: Tuple[Objective, ...] = (
    Objective("speed", "how quickly is a response expected?", "earlier is better, secondary"),
    Objective("depth", "how much is the tumour expected to respond?", "deeper is better"),
    Objective("durability", "how likely is the response to persist?", "longer is better, primary"),
    Objective("progression", "when, and how likely, is progression?", "later is better"),
    Objective("resistance", "how likely are resistant populations to expand?", "lower is better"),
    Objective("safety", "how likely and how severe are adverse effects?", "lower is better, a constraint"),
    Objective("quality_of_life", "what is the expected effect on wellbeing?", "higher is better"),
)


# --------------------------------------------------------------------------- #
# The five linkage requirements, each with the fields it refuses
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Requirement:
    """One link a treatment-response dataset must carry, stated two ways."""

    id: str
    label: str
    demands: str
    #: Fields that look like this requirement and are refused, with the reason.
    refusals: Tuple[Tuple[str, str], ...] = ()


LINKAGE_REQUIREMENTS: Tuple[Requirement, ...] = (
    Requirement(
        id="molecular_before_treatment",
        label="Molecular profile before treatment",
        demands=(
            "a sequenced specimen whose collection can be placed strictly before "
            "the treatment line under study"
        ),
        refusals=(
            ("any sequenced sample", "presence is not ordering: without a collection "
             "anchor the specimen may be on-treatment or after progression"),
        ),
    ),
    Requirement(
        id="treatment_and_timing",
        label="Treatment received, with its timing",
        demands=(
            "a field that can name the agent or regimen, plus an anchor for when "
            "that line started"
        ),
        refusals=(
            ("NEW_TUMOR_EVENT_AFTER_INITIAL_TREATMENT", "an event flag, not an exposure"),
            ("TREATMENT_OUTCOME_FIRST_COURSE", "an outcome, not an exposure"),
            ("PRIOR_TREATMENT", "yes/no for an unnamed earlier line"),
            ("TREATMENT_STATUS", "current status of an unnamed treatment"),
            ("RADIATION_TREATMENT_ADJUVANT", "a modality flag, not an agent"),
            ("BRACHYTHERAPY_TYPE", "a modality detail, not a systemic agent"),
            ("HISTORY_*_TREATMENT", "a comorbidity treatment, not the cancer line"),
            ("DAYS_TO_COLLECTION", "dates a specimen, not a treatment"),
            ("FORM_COMPLETION_DATE", "dates the form, not the treatment"),
            ("DAYS_TO_INITIAL_PATHOLOGIC_DIAGNOSIS", "dates the diagnosis, not the line"),
        ),
    ),
    Requirement(
        id="followup_molecular",
        label="Follow-up molecular measurement",
        demands=(
            "at least one further sequenced specimen per patient, with a collection "
            "anchor that can be ordered against the first"
        ),
        refusals=(
            ("a second timepoint without dates", "two specimens that cannot be "
             "ordered carry no interval and no direction"),
        ),
    ),
    Requirement(
        id="response_endpoint",
        label="Clinical response and progression",
        demands="a declared response, best-response, RECIST, benefit or progression field",
        refusals=(
            ("TIME_TO_NED alone", "a surgical outcome, not a response to a line"),
        ),
    ),
    Requirement(
        id="baseline_characteristics",
        label="Relevant patient characteristics",
        demands="at minimum age and sex/gender, alongside the cancer type",
        refusals=(("age alone", "no sex/gender, so baseline adjustment is incomplete"),),
    ),
)


# --------------------------------------------------------------------------- #
# Field-name screens. Refusals are checked before acceptance.
# --------------------------------------------------------------------------- #

_AGENT = re.compile(
    r"^(?:DRUG|AGENT)(?:$|_)|_(?:DRUG|AGENT)(?:$|_)|^CHEMO|_CHEMO(?:$|_)|"
    r"^CHEMOTHERAPY$|^TREATMENT$|^TREATMENT_TYPE$|^TREATMENT_AGENT|"
    r"^(?:TARGETED_MOLECULAR|HORMONE|ENDOCRINE|IMMUNE|IMMUNO)\w*THERAPY$|"
    r"_THERAPY_TYPE$|^REGIMEN|^SAMPLE_TREATMENT$"
)

_REFUSED_AGENT = re.compile(
    r"_AFTER_INITIAL_TREATMENT$|^NEW_TUMOR_EVENT|^TREATMENT_OUTCOME|"
    r"^PRIOR_TREATMENT$|^TREATMENT_STATUS$|^HISTORY_|^RADIATION_|^BRACHYTHERAPY|"
    r"^RADIATION_TREATMENT|_REASON_NOT|_DOSE|_FRACTIONS|_INDICATOR$|_TYPE_OTHER$"
)

#: A treatment *line* anchor: the moment a named line starts. Specimen dates,
#: diagnosis dates and form dates are deliberately absent.
_TREATMENT_START = re.compile(
    r"(?:TREATMENT|THERAPY|AGENT|DRUG|REGIMEN|LINE)S?_(?:START|INITIATION)|"
    r"(?:START|INITIATION)_(?:DATE|DAYS)|"
    r"^DAYS_TO_(?:TREATMENT|THERAPY|AGENT|DRUG)$|^DAYS_TO_(?:TREATMENT|THERAPY)_START$"
)

_SPECIMEN_DATE = re.compile(r"COLLECTION|_DAYS_TO_SPECIMEN|BIOPSY_TIME|SAMPLE_TIMEPOINT")

_RESPONSE = re.compile(
    r"RESPONSE|RECIST|BENEFIT|PROGRESSION|PFS|RFS|DFS|EFS|RECURRENCE|^TUMOR_RESPONSE$"
)

_AGE = re.compile(r"^AGE($|_)|_AGE$|^AGE_AT_")
_SEX = re.compile(r"^(SEX|GENDER)")


def _agent_fields(attributes: Iterable[str]) -> Tuple[List[str], List[str]]:
    accepted, refused = [], []
    for a in sorted(attributes):
        if _REFUSED_AGENT.search(a):
            refused.append(a)
        elif _AGENT.search(a):
            accepted.append(a)
    return accepted, refused


def _start_fields(attributes: Iterable[str]) -> List[str]:
    return sorted(a for a in attributes if _TREATMENT_START.search(a))


def _molecular_evidence(study: Mapping[str, object]) -> Optional[str]:
    """The strongest molecular-material evidence the census recorded, or ``None``.

    The census counted sequenced samples only for the studies it probed further, so
    a study it never probed falls back to its raw sample count and the evidence
    string says so. ``None`` means unmeasured, which ``classify`` keeps apart from
    absent.
    """
    sequenced = study.get("sequenced_samples")
    if isinstance(sequenced, int) and sequenced > 0:
        return f"sequenced_samples={sequenced}"
    if isinstance(sequenced, (list, tuple)) and sequenced:
        return f"sequenced_samples={len(sequenced)}"
    profiles = study.get("mutation_profiles")
    if isinstance(profiles, int) and profiles > 0:
        return f"mutation_profiles={profiles}"
    if isinstance(profiles, (list, tuple)) and profiles:
        return f"mutation_profiles={len(profiles)}"
    samples = study.get("all_samples")
    if isinstance(samples, int) and samples > 0:
        return f"all_samples={samples} (sequencing unverified)"
    return None


# --------------------------------------------------------------------------- #
# Per-study classification
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StudyVerdict:
    """What one study's declared inventory can and cannot support."""

    study_id: str
    n_patients: Optional[int]
    satisfied: Tuple[str, ...]
    matched: Mapping[str, Tuple[str, ...]]
    refused: Mapping[str, Tuple[str, ...]]
    notes: Tuple[str, ...] = ()
    #: Requirements this study's inventory could not assess at all. Kept apart
    #: from ``satisfied`` so a missing measurement is never reported as an absence.
    unmeasured: Tuple[str, ...] = ()

    def satisfies(self, requirement_id: str) -> bool:
        return requirement_id in self.satisfied

    @property
    def all_five(self) -> bool:
        return len(self.satisfied) == len(LINKAGE_REQUIREMENTS)

    def as_row(self) -> Dict[str, object]:
        return {
            "study_id": self.study_id,
            "n_patients": self.n_patients,
            "satisfied": list(self.satisfied),
            "matched": {k: list(v) for k, v in self.matched.items()},
            "refused": {k: list(v) for k, v in self.refused.items()},
            "unmeasured": list(self.unmeasured),
        }


def classify(study: Mapping[str, object], attributes: Iterable[str]) -> StudyVerdict:
    """Decide each of the five requirements from one study's declared fields.

    ``study`` is a row of the interval census (``study_id``, ``n_patients``,
    ``sample_collection_attributes``, ``n_patients_with_multiple_samples``, ...);
    ``attributes`` is the study's clinical attribute id list.
    """
    attrs = set(attributes)
    matched: Dict[str, List[str]] = {r.id: [] for r in LINKAGE_REQUIREMENTS}
    refused: Dict[str, List[str]] = {r.id: [] for r in LINKAGE_REQUIREMENTS}
    notes: List[str] = []
    unmeasured: List[str] = []

    # 1. Molecular before treatment: molecular material *and* a specimen anchor.
    # Sequencing is claimed only where the census counted it; otherwise the count is
    # carried with its weakness in the evidence string rather than upgraded silently.
    specimen_dates = [a for a in sorted(attrs) if _SPECIMEN_DATE.search(a)]
    molecular = _molecular_evidence(study)
    if molecular is None:
        unmeasured.append("molecular_before_treatment")
        notes.append("no sample or profile count recorded, so molecular material is unmeasured")
    elif not specimen_dates:
        # The requirement is a specimen that can be PLACED before the line, and its
        # own refusal list says "presence is not ordering". A study with molecular
        # material and no collection anchor cannot place anything, so it is
        # unmeasured, not satisfied. Counting it satisfied is how an undated single
        # biopsy reads as "molecular profile before treatment" -- measured on
        # lung_msk_mind_2020, which declares IMPACT panel results and no collection
        # date anywhere in its 75 attributes.
        unmeasured.append("molecular_before_treatment")
        notes.append(
            f"molecular material declared ({molecular}) with no specimen collection "
            "anchor, so 'before treatment' cannot be established and the requirement "
            "is unmeasured rather than absent"
        )
    else:
        matched["molecular_before_treatment"].append(molecular)
        matched["molecular_before_treatment"].extend(specimen_dates[:2])

    # 2. Treatment and timing: an agent field and a line-start anchor, both required.
    agents, refused_agents = _agent_fields(attrs)
    starts = _start_fields(attrs)
    refused["treatment_and_timing"].extend(refused_agents)
    if agents and starts:
        matched["treatment_and_timing"] = agents[:2] + starts[:2]
    elif agents:
        notes.append(
            "agent field(s) present but no treatment-start anchor, so exposure cannot "
            "be placed before a specimen or a scan"
        )
    elif starts:
        notes.append("treatment-start anchor present but no field that names an agent")

    # 3. Follow-up molecular: a second specimen, orderable.
    n_multi = study.get("n_patients_with_multiple_samples")
    if specimen_dates and isinstance(n_multi, int) and n_multi > 0:
        matched["followup_molecular"] = specimen_dates[:2] + [f"patients_with_multiple_samples={n_multi}"]
    elif n_multi is None:
        unmeasured.append("followup_molecular")
        notes.append("multiple specimens per patient not measured for this study")
    elif isinstance(n_multi, int) and n_multi == 0:
        notes.append("no patient carries more than one specimen")

    # 4. Response endpoint: a declared response / progression field.
    responses = sorted(a for a in attrs if _RESPONSE.search(a))
    if responses:
        matched["response_endpoint"] = responses[:3]

    # 5. Baseline: age and sex/gender are both required.
    age = sorted(a for a in attrs if _AGE.search(a))
    sex = sorted(a for a in attrs if _SEX.search(a))
    if age and sex:
        matched["baseline_characteristics"] = [age[0], sex[0]]
    elif age:
        refused["baseline_characteristics"].extend(age[:2])

    satisfied = tuple(r.id for r in LINKAGE_REQUIREMENTS if matched[r.id])
    n_patients = study.get("n_patients")
    return StudyVerdict(
        study_id=str(study.get("study_id", "")),
        n_patients=n_patients if isinstance(n_patients, int) else None,
        satisfied=satisfied,
        matched={k: tuple(v) for k, v in matched.items() if v},
        refused={k: tuple(v) for k, v in refused.items() if v},
        notes=tuple(notes),
        unmeasured=tuple(unmeasured),
    )


# --------------------------------------------------------------------------- #
# The funnel
# --------------------------------------------------------------------------- #


def funnel(
    verdicts: Sequence[StudyVerdict],
    requirement_ids: Sequence[str] = tuple(r.id for r in LINKAGE_REQUIREMENTS),
) -> Dict[str, object]:
    """Cumulative counts: studies surviving requirements 1..k, plus the upper bound.

    ``patients_upper_bound`` sums ``n_patients`` over studies satisfying all five
    and is labelled an upper bound because the audit sees declared fields, not
    populated values.
    """
    stages = []
    for k in range(1, len(requirement_ids) + 1):
        prefix = requirement_ids[:k]
        remaining = [v for v in verdicts if all(v.satisfies(r) for r in prefix)]
        unmeasured = [
            v
            for v in verdicts
            if not all(v.satisfies(r) for r in prefix)
            and any(r in v.unmeasured for r in prefix)
        ]
        stages.append(
            {
                "requirement": prefix[-1],
                "n_studies_remaining": len(remaining),
                "n_dropped_as_unmeasured": len(unmeasured),
                "study_ids": [v.study_id for v in remaining][:25],
            }
        )
    survivors = [v for v in verdicts if all(v.satisfies(r) for r in requirement_ids)]
    main_effects = [
        {
            "requirement": r,
            "n_satisfied": sum(1 for v in verdicts if v.satisfies(r)),
            "n_unmeasured": sum(1 for v in verdicts if r in v.unmeasured),
        }
        for r in requirement_ids
    ]
    return {
        "n_studies": len(verdicts),
        "stages": stages,
        "main_effects": main_effects,
        "n_studies_all_five": len(survivors),
        "study_ids_all_five": [v.study_id for v in survivors],
        "patients_upper_bound": sum(v.n_patients or 0 for v in survivors),
        "patients_upper_bound_is_an_upper_bound": True,
    }


def longitudinal_intersection(
    census: Mapping[str, object],
    verdicts: Sequence[StudyVerdict],
) -> Dict[str, object]:
    """Which cohorts combine a specimen-time anchor with serial sampling.

    The plan's question is longitudinal: a cohort that cannot order two specimens
    against each other cannot support evolution forecasting, whatever else it
    declares. Three states are kept apart -- serial sampling MEASURED and present,
    MEASURED and absent, and never measured -- because counting an unprobed study
    as having no serial sampling would manufacture a negative.
    """
    rows = {
        str(r.get("study_id")): r
        for r in (census.get("all_studies") or [])
        if isinstance(r, Mapping)
    }
    serial_ids: List[str] = []
    serial_patients = 0
    with_tx: List[str] = []
    unmeasured = 0
    for v in verdicts:
        row = rows.get(v.study_id, {})
        anchor = bool(row.get("sample_collection_attributes")) or v.satisfies(
            "molecular_before_treatment"
        )
        n_multi = row.get("n_patients_with_multiple_samples")
        if not isinstance(n_multi, int):
            unmeasured += 1
            continue
        if not (anchor and n_multi > 0):
            continue
        serial_ids.append(v.study_id)
        n_patients = row.get("n_patients")
        serial_patients += n_patients if isinstance(n_patients, int) else 0
        if v.satisfies("treatment_and_timing"):
            with_tx.append(v.study_id)
    return {
        "n_studies": len(verdicts),
        "n_with_serial_sampling_measured": sum(
            1
            for v in verdicts
            if isinstance(rows.get(v.study_id, {}).get("n_patients_with_multiple_samples"), int)
        ),
        "n_with_collection_anchor_and_serial_sampling": len(serial_ids),
        "patients_in_those_cohorts": serial_patients,
        "study_ids": serial_ids,
        "with_treatment_start_too": len(with_tx),
        "study_ids_with_treatment_start_too": with_tx,
        "n_serial_sampling_never_measured": unmeasured,
        "limit": (
            "serial sampling is counted only where the interval census probed it; a "
            "cohort whose multiple-specimen count was never taken is counted in "
            "n_serial_sampling_never_measured, never as having no second specimen"
        ),
    }


# --------------------------------------------------------------------------- #
# Reading the declared inventories out of the interval census cache
# --------------------------------------------------------------------------- #


def attribute_inventory(cache_dir: str) -> Dict[str, Tuple[str, ...]]:
    """Study id -> clinical attribute ids, from cached ``clinical-attributes`` payloads.

    The cache is the interval census's own store, keyed by request digest, so this
    reads bytes already on disk and makes no request. Payloads that are not
    attribute lists (profiles, samples) are skipped rather than guessed at.
    """
    inventory: Dict[str, set] = {}
    if not os.path.isdir(cache_dir):
        raise FileNotFoundError(f"no interval cache at {cache_dir}")
    for name in sorted(os.listdir(cache_dir)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(cache_dir, name), encoding="utf-8") as fh:
            try:
                record = json.load(fh)
            except json.JSONDecodeError:
                continue
        payload = record.get("payload") if isinstance(record, dict) else record
        if not isinstance(payload, list) or not payload:
            continue
        first = payload[0]
        if not (isinstance(first, dict) and "clinicalAttributeId" in first):
            continue
        for attr in payload:
            study_id = attr.get("studyId")
            if study_id:
                inventory.setdefault(study_id, set()).add(attr["clinicalAttributeId"])
    return {k: tuple(sorted(v)) for k, v in inventory.items()}


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #

NO_COHORT = "NO_COHORT_LINKS_ALL_FIVE"
CANDIDATES = "CANDIDATE_COHORTS_EXIST"


def build_report(
    census: Mapping[str, object],
    inventory: Mapping[str, Iterable[str]],
    generated_utc: str,
    limits: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Assemble the audit artifact from a census row set and an attribute inventory."""
    rows = census.get("all_studies") or []
    verdicts = [
        classify(row, inventory.get(str(row.get("study_id", "")), ()))
        for row in rows
        if isinstance(row, Mapping)
    ]
    requirement_ids = [r.id for r in LINKAGE_REQUIREMENTS]
    funnel_body = funnel(verdicts, requirement_ids)
    verdict = NO_COHORT if funnel_body["n_studies_all_five"] == 0 else CANDIDATES
    binding = min(funnel_body["main_effects"], key=lambda row: row["n_satisfied"])
    if verdict == NO_COHORT:
        sentence = (
            f"None of the {funnel_body['n_studies']} enumerated studies declares all "
            "five links, so no patient in this source can be carried into a "
            "treatment-response model: the count of patients satisfying all five is 0. "
            f"The binding constraint is '{binding['requirement']}', which "
            f"{binding['n_satisfied']} of {funnel_body['n_studies']} studies declare; "
            f"{binding['n_unmeasured']} studies could not be assessed for it at all. "
            "The 0 states that a link is unobserved, not that patients were filtered "
            "out for their values."
        )
    else:
        sentence = (
            f"{funnel_body['n_studies_all_five']} study/studies declare all five links "
            f"for at most {funnel_body['patients_upper_bound']} patients (an upper "
            "bound on declared fields). Opening the clinical data is the next step; "
            "it is not yet evidence that the links are complete or correctly timed."
        )
    intersection = longitudinal_intersection(census, verdicts)
    audit_view: Dict[str, object] = {"funnel": funnel_body, "binding_constraint": binding}
    module_rows: List[Dict[str, object]] = []
    for m in MODULES:
        row: Dict[str, object] = {
            "id": m.id,
            "responsibility": m.responsibility,
            "status": m.status.value,
            "frozen_evaluation": m.frozen_evaluation,
            "input_manifest": m.input_manifest,
            "refusal": m.refusal,
        }
        if m.id in LINKAGE_DEPENDENT:
            derived = derive_status(m.id, audit_view)
            row["derived_status"] = derived.status.value
            row["derived_basis"] = derived.basis
        module_rows.append(row)
    decision = gate("treatment_response", forecast_passed=True, audit=audit_view)
    guarantee = remission_guarantee(audit_view)
    return {
        "generated_utc": generated_utc,
        "source": "cBioPortal clinical attribute inventories, via the interval census cache",
        "primary_objective": PRIMARY_OBJECTIVE,
        "objectives": [
            {"id": o.id, "question": o.question, "direction": o.direction}
            for o in OBJECTIVES
        ],
        "requirements": [
            {
                "id": r.id,
                "label": r.label,
                "demands": r.demands,
                "refusals": [{"field": f, "why": w} for f, w in r.refusals],
            }
            for r in LINKAGE_REQUIREMENTS
        ],
        "verdict": verdict,
        "verdict_sentence": sentence,
        "binding_constraint": binding,
        "funnel": funnel_body,
        "longitudinal_intersection": intersection,
        "modules": module_rows,
        "response_probability_schema": calibrated_response_report(audit_view),
        "remission_guarantee": {
            "requested": guarantee.requested,
            "allowed": guarantee.allowed,
            "reasons": list(guarantee.reasons),
            "what_mathematics_can_do": list(guarantee.what_mathematics_can_do),
            "ceiling": guarantee.ceiling,
        },
        "treatment_unlock": {
            "allowed": decision.allowed,
            "reason": decision.reason,
            "blocked_by": list(decision.blocked_by),
        },
        "refusals": {
            "field_presence_is_not_a_populated_value": (
                "an attribute being declared does not mean its values are complete or "
                "correctly dated; every patient count here is an upper bound"
            ),
            "no_patient_level_filtering_applied": (
                "this audit stops at field availability; it does not open clinical "
                "data rows, so it cannot report a per-patient intersection of values"
            ),
            "peac_deposit_not_in_this_repository": (
                "the 24-patient PEACE deposit the plan names is not present in this "
                "repository, so its treatment and timing fields are not audited here"
            ),
        },
        "limits": list(limits or DEFAULT_LIMITS),
        "studies": [v.as_row() for v in verdicts],
    }


DEFAULT_LIMITS = (
    "The inventory is the study's declared clinical attributes; molecular profiles "
    "are counted only as 'some sequenced sample' because the census did not enumerate "
    "per-study profile subtypes.",
    "Multiple-specimen counts exist only for the studies the interval census probed "
    "further; for the rest, requirement 3 reads as unmeasured, not as absent.",
    "A study that passes here has declared fields that could link; whether the rows "
    "are populated is a separate measurement against clinical data.",
)


def render_report(report: Mapping[str, object]) -> str:
    """A short human-readable summary; the JSON artifact is the record."""
    lines = [f"verdict: {report['verdict']}", str(report["verdict_sentence"]), ""]
    for stage in report["funnel"]["stages"]:
        lines.append(f"  {stage['n_studies_remaining']:4d}  after {stage['requirement']}")
    unlock = report["treatment_unlock"]
    lines.append("")
    lines.append(f"treatment_response unlocked: {unlock['allowed']} -- {unlock['reason']}")
    return "\n".join(lines)


CURE_GUARANTEE = "100%_REMISSION"


@dataclass(frozen=True)
class GuaranteeRefusal:
    """Why a guaranteed-remission output is refused, and what may be produced instead."""

    requested: str
    allowed: bool
    reasons: Tuple[str, ...]
    what_mathematics_can_do: Tuple[str, ...]
    ceiling: str


def remission_guarantee(audit: Optional[Mapping[str, object]] = None) -> GuaranteeRefusal:
    """Refuse a 100%-remission guarantee, from the record rather than from taste.

    The first reason is measured: the audit counts how many cohorts link the five
    elements, and a response probability cannot be estimated where no patient carries
    all five. The remaining three are structural and hold even if that count were large
    -- a probability estimate does not attain 1 on a finite sample, an observational
    record does not identify a between-treatment difference without an assignment
    mechanism, and an unseen resistant population is not bounded by any fit to
    measured clones.

    This function exists so the refusal is a value the artifact carries, not a
    sentence a screen can drop. A surface that presents a guaranteed cure fails
    against it.
    """
    funnel_body = (audit or {}).get("funnel") or {}
    if not isinstance(funnel_body, Mapping):
        raise TypeError("audit['funnel'] must be the mapping build_report records")
    n_all = int(funnel_body.get("n_studies_all_five") or 0)
    patients = funnel_body.get("patients_upper_bound")
    patients = patients if isinstance(patients, int) else 0
    reasons = (
        f"{n_all} cohort(s) in this audit link a pre-treatment molecular profile, the "
        f"treatment received and its timing, a follow-up measurement, an outcome and "
        f"baseline characteristics -- for at most {patients} patient(s); a response "
        "probability cannot be estimated where no patient carries all five",
        "a guarantee is the statement P(response) = 1 for every patient, and no finite "
        "sample estimates a probability at exactly 1: the upper confidence bound "
        "approaches 1 as the sample grows and never attains it",
        "even a complete cohort measures association under the treatments that were "
        "actually given; without randomised or comparability-adjusted assignment a "
        "difference between two lines is not identified, so 'the best treatment plan' "
        "is not estimable from this record",
        "resistance arises in populations that were not sampled, so a model fitted to "
        "measured clones cannot exclude an unseen resistant population",
    )
    return GuaranteeRefusal(
        requested=CURE_GUARANTEE,
        allowed=False,
        reasons=reasons,
        what_mathematics_can_do=(
            "estimate a calibrated probability of response by a stated horizon, with an "
            "interval, for a stated treatment and a stated population",
            "report a between-treatment difference only where assignment is identified, "
            "and only conditional on the covariates actually measured",
            "abstain when two strategies are not distinguishable at the recorded precision",
            "name the measurement that would narrow the interval",
        ),
        ceiling=(
            "the strongest defensible output is a probability with an interval and an "
            "abstention rule -- never a guarantee; clinical benefit stays UNKNOWN until a "
            "prospective evaluation"
        ),
    )


def calibrated_response_report(
    audit: Optional[Mapping[str, object]],
    *,
    estimate: Optional[float] = None,
    interval: Optional[Sequence[float]] = None,
    horizon_days: Optional[int] = None,
    treatment: Optional[str] = None,
    abstained_because: Optional[str] = None,
    linkage_verified: bool = False,
) -> Dict[str, object]:
    """Either a bounded probability with an interval, or an abstention with a reason.

    Two failure modes are refused rather than emitted. A number when the linkage is
    unverified would be a fit to field names, so the function abstains instead -- and
    ``linkage_verified`` is False by default, because this audit measures declared
    fields and never opened the clinical rows. A boundary probability of 1 or 0 is a
    guarantee or an impossibility, and neither is estimable from a finite sample, so
    it raises instead of shipping.

    This is the schema a fitted model must fill once a linked cohort exists; today it
    documents the shape of the abstention.
    """
    funnel_body = (audit or {}).get("funnel") or {}
    if not isinstance(funnel_body, Mapping):
        raise TypeError("audit['funnel'] must be the mapping build_report records")
    linked = int(funnel_body.get("n_studies_all_five") or 0)
    verified = bool(linkage_verified and linked > 0)
    base: Dict[str, object] = {
        "estimated_response_probability": None,
        "confidence_interval_95": [None, None],
        "horizon_days": horizon_days,
        "treatment": treatment,
        "abstain_from_ranking": True,
        "data_linkage_verified": verified,
    }
    if not verified:
        why = (
            "no cohort in this audit links all five elements, so no response "
            "probability is estimable; this is an abstention, not a zero"
            if linked == 0
            else (
                f"{linked} cohort(s) declare all five links, but this audit reads "
                "declared fields and not clinical rows, so the linkage is unverified "
                "and no probability is emitted"
            )
        )
        return {**base, "reason": why}
    if estimate is None:
        return {
            **base,
            "reason": abstained_because
            or "the record supports a fit but no estimate was supplied",
        }
    if interval is None:
        raise ValueError(
            "an estimate requires an interval: a point probability is not reportable"
        )
    p = float(estimate)
    lo, hi = float(interval[0]), float(interval[1])
    for name, value in (("estimate", p), ("interval lower", lo), ("interval upper", hi)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} {value} lies outside [0, 1]")
        if value in (0.0, 1.0):
            raise ValueError(
                f"{name} {value} is a boundary probability: 1 is a guarantee and 0 an "
                "impossibility, and neither is estimable from a finite sample"
            )
    if not lo <= p <= hi:
        raise ValueError(f"estimate {p} lies outside its own interval [{lo}, {hi}]")
    return {
        **base,
        "estimated_response_probability": p,
        "confidence_interval_95": [lo, hi],
        "abstain_from_ranking": False,
        "reason": "bounded estimate with an interval; not a guarantee",
    }


def what_this_audit_cannot_establish() -> str:
    return (
        "This audit cannot establish that a patient responded, that a treatment "
        "caused a response, or that one treatment beats another. It counts declared "
        "fields, which is enough to refuse a dataset and not enough to recommend a "
        "drug: no cohort here is shown to link exposure to outcome at the patient "
        "level."
    )


# --------------------------------------------------------------------------- #
# Six modules, each with its own status, frozen evaluation, manifest and refusal
# --------------------------------------------------------------------------- #


class ModuleStatus(str, Enum):
    """Data readiness, deliberately NOT ``danon.provenance.EvidenceStatus``.

    ``EvidenceStatus`` grades how well a mechanism is supported in humans. A module
    can be perfectly implemented and still have no linked data, and conflating the
    two vocabularies is how "the forecast works" becomes "the recommendation is
    supported".
    """

    AVAILABLE = "available"
    MEASURED_NOT_BETTER = "measured_not_better_than_baseline"
    #: Declared by a cohort, values never opened. This is what a passing audit
    #: earns -- not AVAILABLE, because a declared field is not a populated value.
    AWAITING_VALUE_LEVEL_CONFIRMATION = "awaiting_value_level_confirmation"
    BLOCKED_NO_LINKED_DATA = "blocked_no_linked_data"
    NOT_STARTED = "not_started"


@dataclass(frozen=True)
class EvoCastModule:
    id: str
    responsibility: str
    status: ModuleStatus
    frozen_evaluation: str
    input_manifest: Tuple[str, ...]
    refusal: str


MODULES: Tuple[EvoCastModule, ...] = (
    EvoCastModule(
        id="molecular_state",
        responsibility="characterise measured tumour features",
        status=ModuleStatus.AVAILABLE,
        frozen_evaluation="a fixed variant panel re-identified from a later specimen",
        input_manifest=("somatic mutations", "copy number", "purity/ploidy (where published)"),
        refusal="a missing modality stays missing; it is never imputed into a state",
    ),
    EvoCastModule(
        id="clonal_dynamics",
        responsibility="reconstruct and forecast tumour populations",
        status=ModuleStatus.NOT_STARTED,
        frozen_evaluation="clone frequencies predicted from one specimen only",
        input_manifest=("per-specimen clone table", "specimen collection dates"),
        refusal=(
            "clone identities reconstructed from the complete specimen collection "
            "cannot be used as though an earlier specimen alone identified them"
        ),
    ),
    EvoCastModule(
        id="evolution_forecast",
        responsibility="predict later tumour states with uncertainty",
        status=ModuleStatus.MEASURED_NOT_BETTER,
        frozen_evaluation="predict the later specimen from the earlier one, versus persistence",
        input_manifest=("paired specimens", "collection dates", "read depth"),
        refusal=(
            "the recorded comparison does not beat persistence, so this module may not "
            "be described as predictive"
        ),
    ),
    EvoCastModule(
        id="treatment_response",
        responsibility="estimate outcomes under specified treatments",
        status=ModuleStatus.BLOCKED_NO_LINKED_DATA,
        frozen_evaluation="held-out response at a predefined horizon, per treatment line",
        input_manifest=(
            "agent or regimen", "line start date", "response/progression endpoint",
            "baseline characteristics", "pre-treatment molecular profile",
        ),
        refusal=(
            "no cohort enumerated by this audit links exposure to outcome, so no "
            "treatment-response model can be fitted or validated here"
        ),
    ),
    EvoCastModule(
        id="causal_treatment_effect",
        responsibility="estimate comparative treatment benefit",
        status=ModuleStatus.BLOCKED_NO_LINKED_DATA,
        frozen_evaluation="held-out effect difference between two lines, pre-specified",
        input_manifest=("randomised or comparability-adjusted assignment", "outcome", "covariates"),
        refusal=(
            "a treatment that correlates with a good outcome is not a treatment that "
            "causes it; absent randomisation or a defensible adjustment set, no "
            "difference is estimated"
        ),
    ),
    EvoCastModule(
        id="clinical_utility",
        responsibility="establish whether predictions change decisions or outcomes",
        status=ModuleStatus.NOT_STARTED,
        frozen_evaluation="prospective, supervised comparison against current practice",
        input_manifest=("prospective cohort", "decision log", "patient outcomes"),
        refusal="retrospective discrimination is not clinical utility",
    ),
)


#: The two modules whose gate is the five-link requirement itself. Their status
#: is computed from the audit's funnel, not written down, so it moves when the
#: record moves -- the same convention the repository uses for every other
#: refusal that is allowed to flip (``no_spatial_agreement_result``).
LINKAGE_DEPENDENT: Tuple[str, ...] = ("treatment_response", "causal_treatment_effect")


@dataclass(frozen=True)
class DerivedStatus:
    """A module status that came from a measurement, with the count behind it."""

    module_id: str
    status: ModuleStatus
    basis: str


def derive_status(module_id: str, audit: Mapping[str, object]) -> DerivedStatus:
    """Read a linkage-dependent module's status out of an audit report.

    ``audit`` is a report body (``build_report``'s return value) or the subset
    ``{"funnel", "binding_constraint"}``. Nothing here consults the network: the
    numbers are the ones already recorded.
    """
    if module_id not in LINKAGE_DEPENDENT:
        known = ", ".join(LINKAGE_DEPENDENT)
        raise KeyError(f"{module_id!r} is not linkage-dependent; derived here: {known}")
    funnel_body = audit.get("funnel") or {}
    if not isinstance(funnel_body, Mapping):
        raise TypeError("audit['funnel'] must be the mapping build_report records")
    n_studies = int(funnel_body.get("n_studies") or 0)
    n_all = int(funnel_body.get("n_studies_all_five") or 0)
    patients = funnel_body.get("patients_upper_bound")
    binding = audit.get("binding_constraint") or {}
    binding = binding if isinstance(binding, Mapping) else {}
    requirement = binding.get("requirement", "unknown")
    n_requirement = binding.get("n_satisfied")

    if module_id == "causal_treatment_effect":
        # Linked data cannot flip this one: an audit that counts exposure fields
        # measures no assignment mechanism, and without one a difference between
        # two treatments is a correlation with a good outcome.
        return DerivedStatus(
            module_id,
            ModuleStatus.BLOCKED_NO_LINKED_DATA,
            "a linked cohort is necessary and not sufficient: this audit measures no "
            "randomisation and no comparability-adjusted assignment, so no "
            "between-treatment difference can be estimated from its records",
        )
    if n_all == 0:
        return DerivedStatus(
            module_id,
            ModuleStatus.BLOCKED_NO_LINKED_DATA,
            f"0 of {n_studies} enumerated studies declares all five links; the binding "
            f"requirement is '{requirement}' ({n_requirement} of {n_studies})",
        )
    return DerivedStatus(
        module_id,
        ModuleStatus.AWAITING_VALUE_LEVEL_CONFIRMATION,
        f"{n_all} study/studies declare all five links, for at most {patients} patients "
        "on declared fields -- the audit does not open clinical rows, so no value is "
        "verified complete or correctly ordered",
    )


@dataclass(frozen=True)
class GateDecision:
    """Whether a module may be presented as available, and why not."""

    module_id: str
    allowed: bool
    reason: str
    blocked_by: Tuple[str, ...] = ()


def gate(
    module_id: str,
    forecast_passed: bool = False,
    audit: Optional[Mapping[str, object]] = None,
) -> GateDecision:
    """A module is available only if its own inputs exist and its own test passed.

    ``forecast_passed`` is accepted deliberately and used for nothing: a forecast
    that predicts evolution is not evidence that a treatment will help, so it
    cannot unlock ``treatment_response``. Passing it in documents that the caller
    tried.

    ``audit`` switches a linkage-dependent module from its declared status to the
    one the recorded funnel earns. A declared cohort still does not unlock the
    module: field availability is not a populated, correctly ordered value.
    """
    module = next((m for m in MODULES if m.id == module_id), None)
    if module is None:
        known = ", ".join(m.id for m in MODULES)
        raise KeyError(f"unknown module {module_id!r}; known: {known}")
    if audit is not None and module.id in LINKAGE_DEPENDENT:
        derived = derive_status(module.id, audit)
        why = [derived.basis]
        if derived.status is ModuleStatus.AWAITING_VALUE_LEVEL_CONFIRMATION:
            why.append("declared fields are not populated values")
        if forecast_passed:
            why.append("a passing evolution forecast does not unlock this module")
        return GateDecision(
            module.id,
            False,
            f"{module.id} is {derived.status.value} on this audit's own counts",
            blocked_by=tuple(why),
        )
    if module.status is ModuleStatus.AVAILABLE:
        return GateDecision(module.id, True, f"{module.id} is available for measured inputs")
    if module.status is ModuleStatus.MEASURED_NOT_BETTER:
        return GateDecision(
            module.id, False,
            f"{module.id} is measured and did not beat the simple baseline",
            blocked_by=("no measured advantage over persistence",),
        )
    if module.status is ModuleStatus.BLOCKED_NO_LINKED_DATA:
        why = list(_unmet_inputs(module))
        if forecast_passed:
            why.append("a passing evolution forecast does not unlock this module")
        return GateDecision(
            module.id, False,
            f"{module.id} has no linked data to fit or validate against",
            blocked_by=tuple(why),
        )
    if module.status is ModuleStatus.AWAITING_VALUE_LEVEL_CONFIRMATION:
        return GateDecision(
            module.id, False,
            f"{module.id} is declared by a cohort and not verified",
            blocked_by=("declared fields are not populated values",),
        )
    return GateDecision(
        module.id, False,
        f"{module.id} has not been started and cannot be evaluated",
        blocked_by=module.input_manifest,
    )


def _unmet_inputs(module: EvoCastModule) -> Tuple[str, ...]:
    return module.input_manifest


# --------------------------------------------------------------------------- #
# CLI: measure from the cache on disk and write the artifact
# --------------------------------------------------------------------------- #

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--census",
        default=os.path.join(ROOT, "outputs_real", "interval_cohort_census.json"),
    )
    parser.add_argument(
        "--cache", default=os.path.join(ROOT, "data", "cbioportal_interval_cache")
    )
    parser.add_argument(
        "--out", default=os.path.join(ROOT, "outputs_real", "treatment_linkage_audit.json")
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print, per cohort, which links are missing and which were never measured",
    )
    args = parser.parse_args(argv)

    with open(args.census, encoding="utf-8") as fh:
        census = json.load(fh)
    inventory = attribute_inventory(args.cache)
    report = build_report(
        census,
        inventory,
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, sort_keys=False)
        fh.write("\n")
    print(render_report(report))
    if args.verbose:
        requirement_ids = [r["id"] for r in report["requirements"]]
        rows = [row for row in report["studies"] if row["satisfied"]]
        rows.sort(key=lambda row: (-len(row["satisfied"]), row["study_id"]))
        print(f"\nper-cohort diagnosis ({len(rows)} studies with at least one link):")
        for row in rows:
            missing = [r for r in requirement_ids if r not in row["satisfied"]]
            unmeasured = row.get("unmeasured") or []
            print(
                f"  {row['study_id']}: {len(row['satisfied'])}/5; "
                f"missing={missing or 'none'}; unmeasured={unmeasured or 'none'}"
            )
        binding = report["binding_constraint"]
        print(
            f"\nbinding constraint: {binding['requirement']} "
            f"({binding['n_satisfied']} of {report['funnel']['n_studies']} cohorts)"
        )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
