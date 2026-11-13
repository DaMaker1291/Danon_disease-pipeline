"""Linkage and temporal-consistency checks for a governed clinical cohort.

WHAT THIS IS
------------
A readiness gate, not an analysis. It takes the minimum record types described
in ``CLINICAL_DATA_DICTIONARY.md`` and answers two questions before any
treatment-effect code runs:

1. Does every record point to a real patient, and does every patient have the
   keys needed to join baseline state, treatment, follow-up and outcome?
2. Are the dates ordered in a way that makes the treatment question meaningful
   (diagnosis <= time zero <= treatment <= progression, with baseline samples
   before the index line and follow-up after it)?

It counts a patient as **completely linked** only when values exist for all
four links: a pre-treatment molecular sample (VAF present), a treatment line
with a start date and an agent, a post-treatment molecular follow-up, and an
outcome date. A declared field name is not accepted as a substitute.

WHAT THIS IS NOT
----------------
* It does not read or bundle patient data.
* It does not replace a data dictionary, a statistician, or an ethics review.
* It does not test whether a treatment works.
* It does not infer missing dates, doses, outcomes, or linkages.
* It does not turn a passing record set into clinical evidence.

The schemas here are deliberately minimal. A real cohort will carry more
fields; the validator checks the invariants that, if violated, make a
treatment-effect analysis uninterpretable.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


ERROR = "ERROR"
WARNING = "WARNING"
SEVERITIES = (ERROR, WARNING)


@dataclass(frozen=True)
class Patient:
    subject_id: str
    diagnosis_date: Optional[date]
    time_zero_date: Optional[date]


@dataclass(frozen=True)
class TreatmentLine:
    line_id: str
    subject_id: str
    line_number: int
    agent: str
    start_date: Optional[date]
    end_date: Optional[date] = None
    dose: Optional[float] = None
    dose_unit: Optional[str] = None
    stop_reason: Optional[str] = None


@dataclass(frozen=True)
class Sample:
    sample_id: str
    subject_id: str
    collection_date: Optional[date]
    timepoint: str  # "baseline", "followup", "other"
    treatment_line_id: Optional[str] = None
    vaf: Optional[float] = None
    depth: Optional[int] = None
    assay_lod: Optional[float] = None


@dataclass(frozen=True)
class Outcome:
    subject_id: str
    progression_date: Optional[date] = None
    death_date: Optional[date] = None
    last_follow_up_date: Optional[date] = None
    censoring_reason: Optional[str] = None


@dataclass(frozen=True)
class ReadinessIssue:
    code: str
    severity: str
    domain: str
    record_id: str
    message: str

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}")

    def to_dict(self) -> Dict:
        return {
            "code": self.code,
            "severity": self.severity,
            "domain": self.domain,
            "record_id": self.record_id,
            "message": self.message,
        }


@dataclass
class ReadinessReport:
    n_patients: int
    n_samples: int
    n_treatments: int
    n_outcomes: int
    n_complete_linkage: int
    n_baseline_molecular: int
    n_treatment_with_start: int
    n_followup_molecular: int
    n_patients_with_outcome: int
    issues: Tuple[ReadinessIssue, ...]

    @property
    def errors(self) -> Tuple[ReadinessIssue, ...]:
        return tuple(i for i in self.issues if i.severity == ERROR)

    @property
    def warnings(self) -> Tuple[ReadinessIssue, ...]:
        return tuple(i for i in self.issues if i.severity == WARNING)

    @property
    def analysis_ready(self) -> bool:
        return not self.errors

    @property
    def blocker_codes(self) -> Tuple[str, ...]:
        return tuple(sorted({i.code for i in self.errors}))

    def to_dict(self) -> Dict:
        return {
            "analysis_ready": self.analysis_ready,
            "n_patients": self.n_patients,
            "n_samples": self.n_samples,
            "n_treatments": self.n_treatments,
            "n_outcomes": self.n_outcomes,
            "n_complete_linkage": self.n_complete_linkage,
            "n_baseline_molecular": self.n_baseline_molecular,
            "n_treatment_with_start": self.n_treatment_with_start,
            "n_followup_molecular": self.n_followup_molecular,
            "n_patients_with_outcome": self.n_patients_with_outcome,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "blocker_codes": list(self.blocker_codes),
            "issues": [i.to_dict() for i in self.issues],
            "linkage_rule": (
                "complete = baseline molecular sample before time zero + "
                "treatment line with agent and start date + molecular follow-up "
                "after time zero + a progression, death or last-follow-up date"
            ),
            "what_this_does_not_establish": (
                "that the values are true, that treatment caused an outcome, or "
                "that the cohort is powered or representative"
            ),
        }


def _blank(value: Optional[str]) -> bool:
    return value is None or not str(value).strip()


def _date_order(
    earlier: Optional[date], later: Optional[date]
) -> Optional[bool]:
    if earlier is None or later is None:
        return None
    return earlier <= later


def validate_cohort(
    patients: Sequence[Patient],
    samples: Sequence[Sample],
    treatments: Sequence[TreatmentLine],
    outcomes: Sequence[Outcome],
) -> ReadinessReport:
    """Validate the minimum linkage and temporal invariants of one cohort.

    The function is intentionally strict: every error blocks readiness, while
    warnings identify ambiguities that a data steward must resolve but that do
    not by themselves make the record unusable. The caller decides whether to
    proceed after reading the issues; this module never treats a warning as a
    pass for a claim it cannot support.
    """
    issues: List[ReadinessIssue] = []

    def add(code: str, severity: str, domain: str, record_id: str, message: str):
        issues.append(ReadinessIssue(code, severity, domain, record_id, message))

    if not patients:
        add(
            "EMPTY_COHORT", ERROR, "patient", "-",
            "no patient records; a treatment-effect cohort cannot be empty",
        )

    patient_by_id: Dict[str, Patient] = {}
    for p in patients:
        if _blank(p.subject_id):
            add("BLANK_PATIENT_ID", ERROR, "patient", "<blank>",
                "every patient requires a stable pseudonymous identifier")
            continue
        if p.subject_id in patient_by_id:
            add("DUPLICATE_PATIENT_ID", ERROR, "patient", p.subject_id,
                f"patient {p.subject_id!r} appears more than once")
            continue
        patient_by_id[p.subject_id] = p
        if p.diagnosis_date is None:
            add("MISSING_DIAGNOSIS_DATE", ERROR, "patient", p.subject_id,
                "diagnosis date is required to order baseline events")
        if p.time_zero_date is None:
            add("MISSING_TIME_ZERO", ERROR, "patient", p.subject_id,
                "time zero (index-line start) is required for treatment ordering")
        elif p.diagnosis_date is not None and p.time_zero_date < p.diagnosis_date:
            add("TIME_ZERO_BEFORE_DIAGNOSIS", ERROR, "patient", p.subject_id,
                "time zero precedes the diagnosis date")

    sample_by_id: Dict[str, Sample] = {}
    for s in samples:
        if _blank(s.sample_id):
            add("BLANK_SAMPLE_ID", ERROR, "sample", "<blank>",
                "every sample requires a stable identifier")
            continue
        if s.sample_id in sample_by_id:
            add("DUPLICATE_SAMPLE_ID", ERROR, "sample", s.sample_id,
                f"sample {s.sample_id!r} appears more than once")
            continue
        sample_by_id[s.sample_id] = s
        if s.subject_id not in patient_by_id:
            add("ORPHAN_SAMPLE", ERROR, "sample", s.sample_id,
                f"sample points to unknown patient {s.subject_id!r}")
            continue
        if s.timepoint not in ("baseline", "followup", "other"):
            add("INVALID_TIMEPOINT", ERROR, "sample", s.sample_id,
                f"timepoint must be baseline/followup/other, got {s.timepoint!r}")
        if s.collection_date is None:
            add("MISSING_COLLECTION_DATE", ERROR, "sample", s.sample_id,
                "sample collection date is required for temporal ordering")
            continue
        p = patient_by_id[s.subject_id]
        if p.diagnosis_date is not None and s.collection_date < p.diagnosis_date:
            add("SAMPLE_BEFORE_DIAGNOSIS", ERROR, "sample", s.sample_id,
                "sample collection precedes the diagnosis date")
        if p.time_zero_date is not None:
            if s.timepoint == "baseline" and s.collection_date >= p.time_zero_date:
                add("BASELINE_NOT_BEFORE_TIME_ZERO", ERROR, "sample", s.sample_id,
                    "a baseline sample must be collected before time zero")
            if s.timepoint == "followup" and s.collection_date <= p.time_zero_date:
                add("FOLLOWUP_NOT_AFTER_TIME_ZERO", ERROR, "sample", s.sample_id,
                    "a follow-up sample must be collected after time zero")
        if s.treatment_line_id is not None:
            linked = next(
                (t for t in treatments if t.line_id == s.treatment_line_id),
                None,
            )
            if linked is None:
                add("ORPHAN_SAMPLE_LINE", ERROR, "sample", s.sample_id,
                    f"sample points to unknown treatment line {s.treatment_line_id!r}")
            elif linked.subject_id != s.subject_id:
                add("SAMPLE_LINE_PATIENT_MISMATCH", ERROR, "sample", s.sample_id,
                    "sample and its treatment line belong to different patients")
        if s.vaf is not None and not 0.0 <= s.vaf <= 1.0:
            add("VAF_OUT_OF_RANGE", ERROR, "sample", s.sample_id,
                f"VAF {s.vaf} is outside [0, 1]")
        if s.depth is not None and s.depth <= 0:
            add("DEPTH_NOT_POSITIVE", ERROR, "sample", s.sample_id,
                f"read depth {s.depth} must be positive")
        if s.assay_lod is not None and s.assay_lod <= 0:
            add("LOD_NOT_POSITIVE", ERROR, "sample", s.sample_id,
                f"assay LoD {s.assay_lod} must be positive")

    line_by_id: Dict[str, TreatmentLine] = {}
    lines_by_subject: Dict[str, List[TreatmentLine]] = {}
    for t in treatments:
        if _blank(t.line_id):
            add("BLANK_LINE_ID", ERROR, "treatment", "<blank>",
                "every treatment line requires a stable identifier")
            continue
        if t.line_id in line_by_id:
            add("DUPLICATE_LINE_ID", ERROR, "treatment", t.line_id,
                f"treatment line {t.line_id!r} appears more than once")
            continue
        line_by_id[t.line_id] = t
        if t.subject_id not in patient_by_id:
            add("ORPHAN_TREATMENT", ERROR, "treatment", t.line_id,
                f"treatment points to unknown patient {t.subject_id!r}")
            continue
        p = patient_by_id[t.subject_id]
        lines_by_subject.setdefault(t.subject_id, []).append(t)
        if _blank(t.agent):
            add("MISSING_AGENT", ERROR, "treatment", t.line_id,
                "treatment line has no named agent or regimen")
        if t.start_date is None:
            add("MISSING_TREATMENT_START", ERROR, "treatment", t.line_id,
                "treatment start date is required to order exposure")
        else:
            if p.diagnosis_date is not None and t.start_date < p.diagnosis_date:
                add("TREATMENT_BEFORE_DIAGNOSIS", ERROR, "treatment", t.line_id,
                    "treatment start precedes the diagnosis date")
            if t.end_date is not None and t.end_date < t.start_date:
                add("TREATMENT_END_BEFORE_START", ERROR, "treatment", t.line_id,
                    "treatment end precedes its start")
        if t.dose is not None and t.dose <= 0:
            add("DOSE_NOT_POSITIVE", ERROR, "treatment", t.line_id,
                f"dose {t.dose} must be positive")
        if t.dose is not None and _blank(t.dose_unit):
            add("DOSE_WITHOUT_UNIT", ERROR, "treatment", t.line_id,
                "a dose without a unit is not a dose")
        if t.end_date is not None and _blank(t.stop_reason):
            add("STOP_REASON_MISSING", WARNING, "treatment", t.line_id,
                "line has an end date but no stop reason")
        if t.end_date is None and _blank(t.stop_reason):
            add("ONGOING_LINE_NO_REASON", WARNING, "treatment", t.line_id,
                "open-ended line has no declared status/reason")

    for subject_id, lines in lines_by_subject.items():
        numbers = [t.line_number for t in lines]
        if len(numbers) != len(set(numbers)):
            add("DUPLICATE_LINE_NUMBER", ERROR, "treatment", subject_id,
                "two treatment lines share a line number for the same patient")
        ordered = sorted(
            lines, key=lambda t: (t.start_date or date.max, t.line_id)
        )
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                if a.start_date is None or b.start_date is None:
                    continue
                a_end = a.end_date or date.max
                if b.start_date < a_end:
                    same = a.agent == b.agent
                    add(
                        "OVERLAPPING_SAME_AGENT" if same else "OVERLAPPING_LINES",
                        ERROR if same else WARNING,
                        "treatment",
                        f"{a.line_id}/{b.line_id}",
                        (
                            "two lines of the same agent overlap; the exposure "
                            "is ambiguous"
                            if same
                            else "lines overlap; if this is a combination, it "
                            "must be declared as one line, not two"
                        ),
                    )

    outcome_by_subject: Dict[str, Outcome] = {}
    for o in outcomes:
        if o.subject_id not in patient_by_id:
            add("ORPHAN_OUTCOME", ERROR, "outcome", o.subject_id,
                f"outcome points to unknown patient {o.subject_id!r}")
            continue
        if o.subject_id in outcome_by_subject:
            add("DUPLICATE_OUTCOME", ERROR, "outcome", o.subject_id,
                "one outcome row per patient is required by this schema")
            continue
        outcome_by_subject[o.subject_id] = o
        p = patient_by_id[o.subject_id]
        if o.progression_date is None and o.death_date is None:
            if o.last_follow_up_date is None:
                add("NO_OUTCOME_OR_FOLLOWUP", ERROR, "outcome", o.subject_id,
                    "no progression, death, or last follow-up date")
            elif _blank(o.censoring_reason):
                add("MISSING_CENSORING_REASON", ERROR, "outcome", o.subject_id,
                    "censored patient has no censoring reason")
        if p.time_zero_date is not None:
            for name, d in (
                ("progression", o.progression_date),
                ("death", o.death_date),
                ("last follow-up", o.last_follow_up_date),
            ):
                if d is not None and d < p.time_zero_date:
                    add(f"{name.upper().replace(' ', '_')}_BEFORE_TIME_ZERO",
                        ERROR, "outcome", o.subject_id,
                        f"{name} date precedes time zero")
        if (
            o.progression_date is not None
            and o.death_date is not None
            and o.death_date < o.progression_date
        ):
            add("DEATH_BEFORE_PROGRESSION", ERROR, "outcome", o.subject_id,
                "death date precedes progression date")
        if (
            o.progression_date is not None
            and o.last_follow_up_date is not None
            and o.last_follow_up_date < o.progression_date
        ):
            add("FOLLOWUP_BEFORE_PROGRESSION", ERROR, "outcome", o.subject_id,
                "last follow-up precedes progression")

    n_baseline = 0
    n_treatment = 0
    n_followup = 0
    n_outcome = 0
    n_complete = 0
    for p in patient_by_id.values():
        baseline = any(
            s.subject_id == p.subject_id
            and s.timepoint == "baseline"
            and s.vaf is not None
            and s.collection_date is not None
            and (
                p.time_zero_date is None
                or s.collection_date < p.time_zero_date
            )
            for s in samples
        )
        treatment = any(
            t.subject_id == p.subject_id
            and not _blank(t.agent)
            and t.start_date is not None
            for t in treatments
        )
        followup = any(
            s.subject_id == p.subject_id
            and s.timepoint == "followup"
            and s.vaf is not None
            and s.collection_date is not None
            and (
                p.time_zero_date is None
                or s.collection_date > p.time_zero_date
            )
            for s in samples
        )
        outcome = p.subject_id in outcome_by_subject and any(
            d is not None
            for d in (
                outcome_by_subject[p.subject_id].progression_date,
                outcome_by_subject[p.subject_id].death_date,
                outcome_by_subject[p.subject_id].last_follow_up_date,
            )
        )
        n_baseline += int(baseline)
        n_treatment += int(treatment)
        n_followup += int(followup)
        n_outcome += int(outcome)
        if baseline and treatment and followup and outcome:
            n_complete += 1

    if patient_by_id and n_complete == 0:
        add("NO_COMPLETE_PATIENT_LINKAGE", ERROR, "linkage", "-",
            "no patient has a baseline molecular sample, a treatment start, a "
            "molecular follow-up and an outcome; a treatment-effect analysis "
            "cannot be run")

    return ReadinessReport(
        n_patients=len(patient_by_id),
        n_samples=len(sample_by_id),
        n_treatments=len(line_by_id),
        n_outcomes=len(outcome_by_subject),
        n_complete_linkage=n_complete,
        n_baseline_molecular=n_baseline,
        n_treatment_with_start=n_treatment,
        n_followup_molecular=n_followup,
        n_patients_with_outcome=n_outcome,
        issues=tuple(issues),
    )


def summarize(report: ReadinessReport) -> str:
    """A one-screen summary; the JSON report is the record."""
    lines = [
        f"analysis_ready: {report.analysis_ready}",
        f"patients: {report.n_patients}; complete linkage: {report.n_complete_linkage}",
        f"baseline molecular: {report.n_baseline_molecular}; "
        f"treatment start: {report.n_treatment_with_start}; "
        f"follow-up: {report.n_followup_molecular}; "
        f"outcome: {report.n_patients_with_outcome}",
        f"errors: {len(report.errors)}; warnings: {len(report.warnings)}",
    ]
    for issue in report.errors:
        lines.append(f"  ERROR {issue.code} [{issue.domain}:{issue.record_id}] {issue.message}")
    for issue in report.warnings:
        lines.append(f"  WARN  {issue.code} [{issue.domain}:{issue.record_id}] {issue.message}")
    return "\n".join(lines)
