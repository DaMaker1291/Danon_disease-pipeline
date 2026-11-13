"""
What it would take: the data a claim needs before the claim may be made.

WHY THIS EXISTS
---------------
``danon/decision_change_study_protocol.md`` says what study would test whether
showing the triage changes what a tumour board orders. This module holds the
parts of that answer a machine can compute, so the protocol cannot quietly quote
a sample size nobody derived, and so the gap between "coverage was measured" and
"a patient did better" is enumerated rather than described:

  * ``two_proportion_sample_size`` -- the arithmetic, with the normal quantile
    taken from ``statistics.NormalDist`` rather than from a remembered table;
  * ``design_summary`` -- the numbers the protocol quotes, computed here;
  * ``MINIMUM_DATASET`` -- the fields a real study must carry, each marked
    ``required``, ``proxy`` (acceptable only with the downgrade stated) or
    ``refused`` (no substitute: a field that cannot be proxied at all);
  * ``REGULATORY_PATH`` -- the route a decision-support tool takes, and what this
    repository provides at each step (almost always "nothing yet");
  * ``gap_ledger`` -- each question the project is asked, its current evidence
    status, and exactly what would move it.

The five-rung evidence ladder and the public-source capacity analysis are NOT
duplicated here: they live in ``danon/regulatory_evidence.py``, and
``evidence_rungs()`` delegates to it. Two ladders would drift, and the drift
would be towards the more flattering reading.

WHAT THIS IS NOT
----------------
It is not the study, and not a statistical analysis plan: an SAP fixes the model,
the handling of missing data, the multiplicity and the interim rule, and it is
written before unblinding. It is also not a claim that any endpoint below has
been met. Every status in ``gap_ledger`` is the repository's current, measured
position, and the two that matter most -- does showing the triage change an
order, does a changed order help a patient -- are ``UNKNOWN`` and will stay
``UNKNOWN`` until a trial reports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Tuple

from danon.provenance import EvidenceStatus

__all__ = [
    "Endpoint",
    "PRIMARY_ENDPOINT",
    "SECONDARY_ENDPOINTS",
    "DatasetField",
    "MINIMUM_DATASET",
    "two_proportion_sample_size",
    "design_summary",
    "evidence_rungs",
    "RegulatoryStep",
    "REGULATORY_PATH",
    "gap_ledger",
    "what_this_cannot_do",
]

BASELINE_NOT_ASSESSED = 0.30
TARGET_NOT_ASSESSED = 0.20
ALPHA = 0.05
POWER = 0.80
DROPOUT = 0.10

#: One interim look at half the accrued sample spends alpha at the O'Brien-Fleming
#: boundary, which inflates the maximum sample size by about 1%. Quoted so the
#: protocol's number is not silently the fixed-design one.
INTERIM_INFLATION = 1.01
N_INTERIM_LOOKS = 1


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Endpoint:
    """One outcome the study could measure, stated so it cannot drift."""

    id: str
    definition: str
    unit: str
    direction: str
    minimum_effect: str
    measurement: str
    why_it_matters: str


PRIMARY_ENDPOINT = Endpoint(
    id="not_assessed_proportion",
    definition=(
        "Proportion of mechanisms the tumour board orders a test for that come "
        "back 'not assessed' -- that is, with no explicit positive or negative "
        "result for the mechanism in the returned report, as classified by "
        "danon.report_intake.parse_report"
    ),
    unit="fraction of ordered mechanisms",
    direction="lower is better",
    minimum_effect="an absolute reduction of 10 percentage points (0.30 -> 0.20)",
    measurement=(
        "every ordered mechanism is classified from the returned report text; a "
        "reading of 'not_assessed' is the event counted"
    ),
    why_it_matters=(
        "a mechanism ordered and then left unassessed is a test that consumed a "
        "sample, a turnaround and a line of therapy's worth of time without "
        "settling the question it was ordered for"
    ),
)

SECONDARY_ENDPOINTS: Tuple[Endpoint, ...] = (
    Endpoint(
        id="gap_gene_ordering",
        definition=(
            "Proportion of boards ordering at least one test aimed at a mechanism "
            "the resistance map does not name (NRAS, CCND1, FGFR1 in the recorded "
            "cohorts)"
        ),
        unit="fraction of boards",
        direction="exploratory, two-sided",
        minimum_effect="no pre-specified minimum; reported with an interval",
        measurement="test orders captured from the board record",
        why_it_matters=(
            "this is the behaviour the coverage gap analysis is supposed to inform; "
            "an increase is the intended mechanism of action, not a benefit"
        ),
    ),
    Endpoint(
        id="mechanism_specific_ordering",
        definition=(
            "Ordering proportion for each named mechanism (T790M, C797S, MET, "
            "PIK3CA/PTEN, SCLC histology)"
        ),
        unit="fraction of boards per mechanism",
        direction="two-sided",
        minimum_effect="none; descriptive with intervals",
        measurement="test orders captured from the board record",
        why_it_matters=(
            "a global change could be one mechanism moving; per-mechanism counts show "
            "whether the effect is where the triage points"
        ),
    ),
    Endpoint(
        id="treatment_change_within_90_days",
        definition=(
            "Proportion of patients whose systemic therapy changed within 90 days of "
            "the board, and whether the change is attributable to a newly settled "
            "mechanism"
        ),
        unit="fraction of patients",
        direction="exploratory",
        minimum_effect="none; exploratory and underpowered",
        measurement="chart review, adjudicated by two reviewers",
        why_it_matters=(
            "the decision-change endpoint is only a proxy; this is the first place a "
            "clinical consequence could appear, and it is still not a survival result"
        ),
    ),
)


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DatasetField:
    """One field a real study must carry, and whether a proxy is admissible."""

    name: str
    description: str
    kind: str  # "required" | "proxy" | "refused"
    why: str


MINIMUM_DATASET: Tuple[DatasetField, ...] = (
    DatasetField(
        "patient_id",
        "De-identified patient identifier, stable across board visits",
        "required",
        "without a stable key the board-level cluster and the patient-level repeats "
        "cannot be separated, and the analysis unit is undefined",
    ),
    DatasetField(
        "board_id",
        "Tumour board (the randomisation cluster) and site",
        "required",
        "the intervention is delivered to a board, not a patient; a patient-level "
        "analysis of a cluster-randomised design understates the variance",
    ),
    DatasetField(
        "arm",
        "Intervention or control, as allocated, not as delivered",
        "required",
        "an as-delivered comparison loses the randomisation that makes the arms "
        "comparable",
    ),
    DatasetField(
        "report_text",
        "The molecular report text as returned by the laboratory",
        "required",
        "the primary endpoint is a property of this text and nothing else; a "
        "structured extract supplied second-hand cannot be re-classified",
    ),
    DatasetField(
        "ordered_mechanisms",
        "Every mechanism ordered, with the order date",
        "required",
        "the denominator of the primary endpoint; an order nobody recorded cannot be "
        "counted as either assessed or unassessed",
    ),
    DatasetField(
        "triage_shown",
        "Whether the triage output was actually displayed at that board, with a "
        "timestamp or screenshot reference",
        "required",
        "assignment is not exposure: a board that never opened the panel is a "
        "per-protocol exclusion, and without this field it is indistinguishable",
    ),
    DatasetField(
        "clinical_flags_source",
        "Who supplied new CNS symptoms, prior lines, rapid progression",
        "required",
        "the parser refuses to infer these from report prose, so the study must "
        "record that a clinician supplied them",
    ),
    DatasetField(
        "mgmt_or_driver_status",
        "Driver variant and any methylation or expression status used by the board",
        "proxy",
        "acceptable as a local-laboratory value only if the assay and its limit of "
        "detection are recorded; otherwise it is an assumption wearing a field name",
    ),
    DatasetField(
        "outcome_dates",
        "Progression date, death date, last-contact date, with censoring reason",
        "required",
        "any survival endpoint needs dates and censoring; a cohort without a "
        "last-contact date cannot be analysed, only described",
    ),
    DatasetField(
        "predicted_tumour_response",
        "A numeric prediction of tumour shrinkage from the triage output",
        "refused",
        "the triage does not predict response, and no field can be added to make it: "
        "a response prediction is a different product with its own validation",
    ),
    DatasetField(
        "survival_benefit_estimate",
        "An estimated survival gain attributed to the tool",
        "refused",
        "no online dataset pairs a triage exposure with a survival outcome; the "
        "estimate would be manufactured, not measured",
    ),
)


# --------------------------------------------------------------------------- #
# Sample size
# --------------------------------------------------------------------------- #


def two_proportion_sample_size(
    p1: float,
    p2: float,
    *,
    alpha: float = ALPHA,
    power: float = POWER,
) -> Dict[str, float]:
    """Per-arm sample size for a two-sided comparison of two proportions.

    The standard normal approximation, not a remembered number: the quantiles come
    from ``statistics.NormalDist`` and the pooled variance is used under the null.
    A study whose headline sample size cannot be re-derived this way is quoting a
    figure from a conversation.
    """
    if not (0.0 < p1 < 1.0 and 0.0 < p2 < 1.0):
        raise ValueError("both proportions must lie strictly between 0 and 1")
    if p1 == p2:
        raise ValueError("a zero difference has no finite sample size")
    if not (0.0 < alpha < 1.0 and 0.0 < power < 1.0):
        raise ValueError("alpha and power must lie strictly between 0 and 1")

    normal = NormalDist()
    z_alpha = normal.inv_cdf(1.0 - alpha / 2.0)
    z_beta = normal.inv_cdf(power)
    pooled = (p1 + p2) / 2.0
    effect = abs(p1 - p2)

    numerator = (
        z_alpha * math.sqrt(2.0 * pooled * (1.0 - pooled))
        + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    per_arm = numerator / (effect ** 2)
    return {
        "p1": p1,
        "p2": p2,
        "effect": effect,
        "alpha": alpha,
        "power": power,
        "z_alpha_two_sided": z_alpha,
        "z_beta": z_beta,
        "per_arm_exact": per_arm,
        "per_arm": float(math.ceil(per_arm)),
        "total": float(2 * math.ceil(per_arm)),
    }


def design_summary(
    *,
    p1: float = BASELINE_NOT_ASSESSED,
    p2: float = TARGET_NOT_ASSESSED,
    dropout: float = DROPOUT,
) -> Dict[str, Any]:
    """The protocol's numbers, derived rather than transcribed."""
    base = two_proportion_sample_size(p1, p2)
    per_arm_inflated = base["per_arm"] * INTERIM_INFLATION
    per_arm_enrolled = math.ceil(per_arm_inflated / (1.0 - dropout))
    total_enrolled = 2 * per_arm_enrolled
    return {
        **base,
        "interim_looks": N_INTERIM_LOOKS,
        "interim_inflation": INTERIM_INFLATION,
        "per_arm_after_interim": float(math.ceil(per_arm_inflated)),
        "per_arm_enrolled": float(per_arm_enrolled),
        "total_enrolled": float(total_enrolled),
        "interim_at": float(math.ceil(total_enrolled / 2)),
        "dropout": dropout,
        "readout": (
            f"Detecting {p1:.0%} -> {p2:.0%} (an absolute reduction of "
            f"{abs(p1 - p2) * 100:.0f} percentage points) at two-sided alpha "
            f"{base['alpha']:.2f} and {base['power']:.0%} power needs "
            f"{int(base['per_arm'])} per arm ({int(base['total'])} in total); one "
            f"interim look inflates that to {int(math.ceil(per_arm_inflated))} per "
            f"arm, and {dropout:.0%} dropout to {per_arm_enrolled} per arm, "
            f"{total_enrolled} in total, with the interim after "
            f"{math.ceil(total_enrolled / 2)} patients."
        ),
    }


# --------------------------------------------------------------------------- #
# The evidence ladder (delegated) and the regulatory route
# --------------------------------------------------------------------------- #


def evidence_rungs() -> List[Dict[str, Any]]:
    """The five-rung ladder, read from ``danon.regulatory_evidence``.

    A delegation, not a copy: the ladder's rung 4 is the study specified below,
    and a second list of rungs is how one of them ends up claiming more than the
    other.
    """
    from danon.regulatory_evidence import evidence_ladder

    return evidence_ladder()


@dataclass(frozen=True)
class RegulatoryStep:
    """A step on the route to a cleared device, and this repository's position.

    These are submission steps, not evidence rungs -- what the ladder can and
    cannot support is ``danon.regulatory_evidence.evidence_ladder()``.
    """

    id: str
    what: str
    who: str
    repo_provides: str
    repo_cannot_provide: str


REGULATORY_PATH: Tuple[RegulatoryStep, ...] = (
    RegulatoryStep(
        "intended_use",
        "A written intended-use statement naming the population, the user and the "
        "decision the tool supports",
        "sponsor",
        "a molecularly defined indication (EGFR-mutant NSCLC with CNS involvement) "
        "and the triage's scope, stated in danon/cancer_dossier.py",
        "a cleared intended use: the statement is a description of the software, not "
        "an authorisation to market it",
    ),
    RegulatoryStep(
        "cds_criteria",
        "Whether the tool meets the non-device clinical decision support criteria "
        "(FD&C Act 520(o)(1)(E)) -- it must support, not drive, a clinician's "
        "judgement, and must show the basis for its recommendation",
        "counsel",
        "every verdict carries its source line and rule (danon/audit_trail.py), and "
        "no output is a directive",
        "a legal determination: the criteria are applied to the finished product and "
        "its labelling, by a lawyer and a regulator",
    ),
    RegulatoryStep(
        "device_route",
        "510(k) with a predicate, De Novo for a novel device, or PMA if Class III",
        "sponsor",
        "nothing; the route is named, not walked",
        "a submission, a predicate analysis and a clearance letter",
    ),
    RegulatoryStep(
        "analytical_validation",
        "Evidence the software's outputs are correct on the intended inputs: report "
        "formats, edge cases, failure modes",
        "sponsor",
        "a re-runnable rule battery (danon.report_intake.report_intake_audit) and a "
        "traced verdict for every mechanism (danon/audit_trail.py)",
        "coverage of report formats nobody has supplied yet, and a formal "
        "requirements traceability matrix",
    ),
    RegulatoryStep(
        "clinical_validation",
        "Evidence the tool changes the intended decision and that the change is "
        "beneficial, in the intended population",
        "sponsor",
        "a protocol and its derived sample size (this module), and the endpoint "
        "definitions",
        "the trial itself, its ethics approval, its enrolment and its results",
    ),
    RegulatoryStep(
        "quality_system",
        "IEC 62304 software lifecycle, ISO 13485 quality management, ISO 14971 risk "
        "management",
        "sponsor",
        "a test suite, a claims registry bound to live checks, and a versioned "
        "artifact record",
        "a certified quality system, design-history file and audit",
    ),
    RegulatoryStep(
        "change_control",
        "A Predetermined Change Control Plan for bounded model updates",
        "sponsor",
        "the resistance map's own measured revision (a gap was found in real cohorts "
        "and the map changed), which is the kind of change a PCCP would bound",
        "an approved PCCP and the post-market data that justifies each update",
    ),
)


# --------------------------------------------------------------------------- #
# The ledger
# --------------------------------------------------------------------------- #


def gap_ledger() -> List[Dict[str, Any]]:
    """Every question this project is asked, and what would actually move it.

    ``status`` is the repository's current position, not an aspiration. The two
    rows whose status is ``UNKNOWN`` are the ones no amount of public data
    changes, because both are questions about an effect on a person.
    """
    return [
        {
            "question": "Do the mechanisms in the resistance map occur in real tumours?",
            "status": EvidenceStatus.ESTABLISHED.value,
            "evidence_today": (
                "two public MSK cohorts, 2,943 samples (736 EGFR-mutant): T790M in 97, "
                "C797S in 20, 154 named bypass events"
            ),
            "what_would_change_it": (
                "another independent cohort; the count would move, the conclusion "
                "would not"
            ),
            "why_online_data_cannot_close_it": "it is already closed by online data",
        },
        {
            "question": "Is the resistance map complete?",
            "status": EvidenceStatus.PROVEN_FAILED.value,
            "evidence_today": (
                "21 of 175 observed bypass events (12%) are mechanisms the map does not "
                "name: NRAS 9, CCND1 6, FGFR1 6"
            ),
            "what_would_change_it": (
                "a measured revision of the map; the recorded history shows one such "
                "revision already happened (PIK3CA/PTEN were added after being measured)"
            ),
            "why_online_data_cannot_close_it": (
                "adding a gene to the map is not closing the gap: a map that names "
                "every alteration it happens to list would have no residual to report, "
                "and the residual is the evidence the map was measured"
            ),
        },
        {
            "question": "Does the parser read a molecular report without inventing a negative?",
            "status": EvidenceStatus.ESTABLISHED.value,
            "evidence_today": (
                "a re-runnable battery over insufficiency phrasings, panel listings and "
                "ambiguous multi-mechanism lines, plus a per-verdict trace"
            ),
            "what_would_change_it": (
                "a report format outside the admitted patterns; that lands in "
                "unread_lines and is shown, not guessed"
            ),
            "why_online_data_cannot_close_it": (
                "report formats are not published as a corpus; the honest position is "
                "that the admitted patterns are covered and unadmitted ones are surfaced"
            ),
        },
        {
            "question": "Does showing the triage change what tests a tumour board orders?",
            "status": EvidenceStatus.UNKNOWN.value,
            "evidence_today": (
                "a protocol with a derived sample size, an endpoint definition and a "
                "stopping rule; no enrolled patient"
            ),
            "what_would_change_it": (
                "a completed, reported prospective randomised decision-change study, as "
                "specified in danon/decision_change_study_protocol.md"
            ),
            "why_online_data_cannot_close_it": (
                "no public dataset records what a board was shown and what it then "
                "ordered; the exposure exists only inside a prospective study"
            ),
        },
        {
            "question": "Does a changed order improve survival or time-to-right-treatment?",
            "status": EvidenceStatus.UNKNOWN.value,
            "evidence_today": "nothing; no patient outcome is joined to any output here",
            "what_would_change_it": (
                "a trial with a patient-important endpoint and follow-up long enough to "
                "observe it, then regulatory review of the result"
            ),
            "why_online_data_cannot_close_it": (
                "public cohorts are selected series with no record of the tool's use; a "
                "survival gain attributed to it would be manufactured by the analyst, "
                "not measured by the study"
            ),
        },
        {
            "question": "Is a named mechanism's countermeasure effective?",
            "status": EvidenceStatus.EMERGING_HUMAN.value,
            "evidence_today": (
                "the map's countermeasure column names a mechanism class and its "
                "evidence tier per mechanism; this repository measured none of them"
            ),
            "what_would_change_it": (
                "randomised data per mechanism, which exists for some (third-generation "
                "TKIs against T790M) and not for others (PI3K-pathway combinations)"
            ),
            "why_online_data_cannot_close_it": (
                "a published trial can close it for one mechanism; the mapping from a "
                "patient's report to that trial's population is still a clinical judgement"
            ),
        },
        {
            "question": "Is the tool safe to use as decision support?",
            "status": EvidenceStatus.UNKNOWN.value,
            "evidence_today": (
                "a refusal-shaped design: no dose field, no directive, a disclaimer on "
                "every output, and audit checks that fail the build"
            ),
            "what_would_change_it": (
                "a quality system, a risk analysis under ISO 14971, clinical validation "
                "and post-market surveillance"
            ),
            "why_online_data_cannot_close_it": (
                "safety of a decision-support tool is established on its use in care, "
                "not on its inputs"
            ),
        },
    ]


def what_this_cannot_do() -> List[str]:
    return [
        "turn a coverage measurement into an outcome claim: the two are different "
        "kinds of evidence, and no rearrangement of the first produces the second",
        "supply a sample size for a study that has not chosen its endpoint: this "
        "module computes one design, not every design",
        "substitute for a statistical analysis plan: the model, missing-data rule, "
        "multiplicity and interim rule are fixed before unblinding, and are not here",
        "substitute for ethics approval, enrolment, follow-up or a regulator's review",
        "make any online dataset a trial: a dataset describes what happened to people "
        "who were not using this tool",
    ]
