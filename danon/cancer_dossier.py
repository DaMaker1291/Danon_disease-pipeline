"""
CANDIDATE DOSSIER — a design hypothesis for one molecularly-defined cancer.
===========================================================================

WHAT THIS PRODUCES
------------------
Given a named indication and a patient's molecular constraints, a dossier with
four sections, and nothing in between them:

  design_candidates  a modality, its construct, its delivery route, whether the
                     payload physically fits the vector, the safety flags that
                     fire for these constraints, and a readiness stage
  sequencing         mechanism-matched lines, each naming the resistance
                     mechanism it is chosen to meet and the one it invites
  readiness          five tiers of physical evidence, all unverified here
  refusals           the fields this repository cannot fill, and the study that
                     would fill each one

WHAT THIS IS NOT
----------------
Not a prescription. Not a protocol. Not a dose for a person. There is no
``dose`` field anywhere in the output, and ``forbidden_output_audit`` fails if
one is ever added -- the boundary is enforced by code, not by this docstring.

Why that matters more than it sounds: a dossier that reads like an order is
dangerous to the patient it describes and worthless to the lab that would have
to make it. What a design team can actually act on is *which construct*, *which
assay is missing*, and *which resistance mechanism the design is blind to*. That
is what is here.

The indication is molecularly defined on purpose. "Lung cancer" is a histology,
not a target: two EGFR-mutant tumours and an EGFR-wild-type tumour of the same
stage share almost no pharmacology, so a dossier keyed on the organ would be
generic prose pretending to be personalisation.

THE CNS PROBLEM IS PART OF THE DESIGN, NOT A FOOTNOTE
-----------------------------------------------------
For this indication the compartment that kills is often the brain, and every
candidate here is scored on whether it reaches that compartment. A construct
with excellent extracranial activity and no CNS coverage does not answer the
question the patient asked, so it carries the flag rather than a clean sheet.

PROVENANCE
----------
Target validity and resistance frequencies are statements about PUBLISHED
HUMAN STUDY and carry :class:`EvidenceStatus`. Prevalence and pharmacology
numbers are labelled ASSUMED or UNKNOWN, because this repository has measured
neither. Nothing here is derived from this repository's own simulator: a
tumour-evolution run pins schedule arithmetic, not whether a vector transduces
a human cell.

WHY READINESS IS NOT ``translational_readiness.TranslationalReadinessEngine``
----------------------------------------------------------------------------
That engine is correct and is reused elsewhere, but its gates are cardiac
assays -- LAMP2B transduction, cardiomyocyte glycogen clearance. Running it on a
lung-cancer candidate would print cardiac wet-lab tokens beside an oncolytic
virus, which is worse than no score. ``_gate_definitions`` below is the same
five-tier structure with cancer-relevant tokens; both refuse to advance without
physical evidence, and both report ``clinical_trial_eligibility = False`` on a
fresh in-silico candidate.

Nothing in this module has been validated in vitro, in vivo, or in a human.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from danon.provenance import EvidenceStatus
from danon.triage_validation import triage_cohort_summary

__all__ = [
    "Experiment",
    "DesignCandidate",
    "EXAMPLE_PROFILE",
    "Indication",
    "MolecularProfile",
    "build_escape_triage",
    "PatientConstraints",
    "RoadmapLine",
    "ResistanceMechanism",
    "TargetSpec",
    "INDICATIONS",
    "build_candidate_dossier",
    "dossier_provenance",
    "forbidden_output_audit",
    "what_no_dossier_can_establish",
    "what_a_dossier_cannot_be_used_for",
]


# --------------------------------------------------------------------------- #
# The boundary, as a data structure
# --------------------------------------------------------------------------- #

#: Output keys this module may never emit. A dossier is a research hypothesis;
#: a per-person dose is a regulated instruction that requires an IND and a
#: trial. ``forbidden_output_audit`` walks the whole payload, so a nested
#: addition cannot slip past.
FORBIDDEN_OUTPUT_KEYS: Tuple[str, ...] = (
    "dose",
    "dose_mg",
    "dose_mg_per_kg",
    "dose_vg_per_kg",
    "dose_vg_per_ml",
    "dose_ml",
    "injection_volume_ml",
    "inject_this",
    "administration_instruction",
    "prescription",
    "guarantees_cure",
    "cure_probability",
    "ensures_cure",
)

#: Phrases the dossier's own text may not contain, checked on the rendered
#: payload. Kept separate from the key audit because a sentence can promise a
#: cure without a field ever being named "cure".
FORBIDDEN_PHRASES: Tuple[str, ...] = (
    "guaranteed cure",
    "will cure",
    "ensures cure",
    "ensure a cure",
    "guarantees a cure",
)


def forbidden_output_audit(payload: Any) -> List[str]:
    """Every violation of the dossier boundary in ``payload``, as strings.

    Empty means the payload respects it. This is what the claims registry runs,
    so a future edit that adds a dose field fails the audit instead of shipping.
    """
    problems: List[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if str(key).lower() in FORBIDDEN_OUTPUT_KEYS:
                    problems.append(f"{path}.{key} is a forbidden output field")
                walk(value, f"{path}.{key}")
        elif isinstance(node, (list, tuple)):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")
        elif isinstance(node, str):
            low = node.lower()
            for phrase in FORBIDDEN_PHRASES:
                if phrase in low:
                    problems.append(f"{path} contains the phrase {phrase!r}")

    walk(payload, "dossier")
    return problems


# --------------------------------------------------------------------------- #
# Vocabulary of the indication
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TargetSpec:
    """One addressable target, and how well the human evidence supports it.

    ``surface`` is the question a biologic cares about: an intracellular target
    can be reached by a small molecule or a TKI, never by an antibody, an ADC or
    a CAR. Recording it stops a surface-bound modality from being proposed
    against a nuclear protein.
    """

    symbol: str
    rationale: str
    surface: bool
    evidence: EvidenceStatus
    evidence_source: str
    prevalence_note: str
    assay_that_would_settle_it: str


@dataclass(frozen=True)
class ResistanceMechanism:
    """A named escape route, its assay, and what is known to meet it."""

    name: str
    frequency_note: str
    evidence: EvidenceStatus
    detected_by: str
    countermeasure: str


@dataclass(frozen=True)
class Indication:
    """A molecularly defined cancer, not an organ."""

    id: str
    label: str
    histology: str
    driver: str
    cns_involvement: bool
    targets: Tuple[TargetSpec, ...]
    resistance: Tuple[ResistanceMechanism, ...]
    standard_of_care_note: str
    cns_note: str
    target_expression_is_per_patient: str


@dataclass(frozen=True)
class RoadmapLine:
    """One line of the resistance-aware sequence.

    ``meets`` is the mechanism this line is chosen against; ``anticipates`` is
    the escape it invites. A line with no anticipated escape would be a claim of
    durability, which is not available.
    """

    line: int
    agent_or_design: str
    mechanism: str
    meets: str
    anticipates: str
    evidence: EvidenceStatus
    source: str


@dataclass(frozen=True)
class PatientConstraints:
    """What "depending on their makeup" can actually mean here.

    Every field is an INPUT to selection, never a measurement made by this
    repository: the caller supplies the HLA type, the prior lines and the lesion
    count, and the dossier changes its flags accordingly. Nothing is inferred
    from a scan or a sequence this module does not have.
    """

    hla_alleles: Tuple[str, ...] = ()
    prior_lines: Tuple[str, ...] = ()
    cns_lesions: int = 0
    hepatic_impairment: bool = False
    hsv_seropositive: Optional[bool] = None
    prior_aav_exposure: Optional[bool] = None
    note: str = "no patient data supplied; defaults are the general case"


# --------------------------------------------------------------------------- #
# Experiments and readiness
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MolecularProfile:
    """What an assay reported about THIS tumour, supplied by the caller.

    ``tested`` and ``detected`` are separate fields on purpose, and the
    separation is the whole point of the triage below: *not tested* and *tested
    and negative* are different clinical facts, and collapsing them would let a
    report that never looked for C797S read as a C797S-negative tumour. That is
    the failure mode that sends a patient onto the wrong next line.

    Nothing here is measured by this repository. The caller supplies it from a
    real assay; when nothing is supplied the triage refuses to rank anything.
    """

    tested: Tuple[str, ...] = ()
    detected: Tuple[str, ...] = ()
    prior_lines: Tuple[str, ...] = ()
    new_cns_symptoms: bool = False
    leptomeningeal_suspected: bool = False
    rapid_progression: bool = False
    histology_note: str = ""
    note: str = "no molecular result supplied"


@dataclass(frozen=True)
class Experiment:
    """One physical assay, the tier it advances, and what it would establish."""

    tier: str
    name: str
    assay: str
    establishes: str


#: The five-tier structure of the MHRA ILAP / FDA preclinical-to-IND pathway,
#: with cancer-relevant tokens. All default unverified: no token is assumed.
READINESS_TIERS: Tuple[str, ...] = (
    "Tier 1 · In Vitro",
    "Tier 2 · In Vivo & Biodistribution",
    "Tier 3 · GLP Toxicology & Genotoxicity",
    "Tier 4 · Chemistry, Manufacturing & Controls",
    "Tier 5 · Clinical Trial",
)

#: Readiness stage reported for a candidate with no physical evidence. The name
#: is deliberately unflattering: it is the honest baseline, not a level.
IN_SILICO_STAGE = "Phase 0.5 — In Silico Design Only"

#: The one assay that turns a design into a measurement. Every candidate's
#: ``next_experiment`` is a copy of this shape, specialised to its modality.
BASE_GATES: Tuple[Experiment, ...] = (
    Experiment(
        tier="Tier 1 · In Vitro",
        name="Target expression in the intended tumour cell",
        assay="IHC / flow on patient-derived or validated cell lines",
        establishes="that the target is present at a density the construct can engage",
    ),
    Experiment(
        tier="Tier 1 · In Vitro",
        name="Transduction / killing in a matched cell line",
        assay="dose-response in EGFR-mutant NSCLC lines, wild-type comparator",
        establishes="an in-vitro potency and a selectivity window against normal cells",
    ),
    Experiment(
        tier="Tier 2 · In Vivo & Biodistribution",
        name="Biodistribution including the CNS compartment",
        assay="NHP or orthotopic brain-metastasis model, tissue qPCR / imaging",
        establishes="whether the construct reaches the compartment that defines this indication",
    ),
    Experiment(
        tier="Tier 3 · GLP Toxicology & Genotoxicity",
        name="Repeat-dose toxicology",
        assay="GLP tox in a relevant species with neuropathology",
        establishes="a NOAEL and a starting dose a regulator would accept",
    ),
    Experiment(
        tier="Tier 4 · Chemistry, Manufacturing & Controls",
        name="Manufacturing yield and purity",
        assay="bioreactor yield, full/empty separation, potency release assay",
        establishes="that the construct can be made reproducibly at a usable titre",
    ),
    Experiment(
        tier="Tier 5 · Clinical Trial",
        name="First-in-human dose escalation",
        assay="approved Phase I with a CNS-active cohort",
        establishes="that any of the above predicts anything in a human",
    ),
)


def readiness_stage(experiments: Sequence[Experiment] = BASE_GATES) -> Dict[str, Any]:
    """The honest readiness record for a fresh in-silico candidate.

    Deliberately a constant, not a score: there is nothing here to score. A
    candidate gains a stage only when a caller supplies physical tokens, and
    this module accepts none.

    The gate list is the candidate's OWN experiment list, so ``verified_gates``
    and ``total_gates`` can never disagree with what the screen shows beside
    the candidate -- including the modality-specific assay prepended to it.
    """
    return {
        "stage": IN_SILICO_STAGE,
        "clinical_trial_eligibility": False,
        "verified_gates": 0,
        "total_gates": len(experiments),
        "completion": 0.0,
        "why_not_higher": (
            "no wet-lab token exists for this candidate in this repository: no "
            "transduction, no biodistribution, no toxicology, no manufactured "
            "batch and no dosed human"
        ),
        "gates": [
            {
                "tier": e.tier,
                "name": e.name,
                "assay": e.assay,
                "verified": False,
                "status": "PENDING PHYSICAL LAB DATA",
            }
            for e in experiments
        ],
    }


# --------------------------------------------------------------------------- #
# Design candidates
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DesignCandidate:
    """One construct, scored on fit, reach, safety and evidence -- not on hope."""

    id: str
    modality: str
    name: str
    payload: str
    payload_kb: float
    capacity_kb: float
    promoter: str
    delivery_route: str
    cns_coverage: str
    targets: Tuple[str, ...]
    mechanism: str
    addresses: Tuple[str, ...]
    evidence: EvidenceStatus
    evidence_source: str
    safety_flags: Tuple[str, ...]
    personalisation_flags: Tuple[str, ...]
    next_experiment: Experiment

    @property
    def fits(self) -> bool:
        """Whether the payload physically fits the vector's packaging limit."""
        return self.payload_kb <= self.capacity_kb

    @property
    def usable(self) -> bool:
        """Fits, and no blocking personalisation flag. Not a recommendation."""
        return self.fits and not any(f.startswith("BLOCKING") for f in self.personalisation_flags)


def _candidate_experiments(base: Experiment) -> Tuple[Experiment, ...]:
    """The gate list with one modality-specific assay promoted to the front."""
    return (base,) + tuple(e for e in BASE_GATES if e.name != base.name)


# --------------------------------------------------------------------------- #
# Registry: the worked indication
# --------------------------------------------------------------------------- #

EGFR_NSCLC_CNS = Indication(
    id="egfr_nsclc_cns",
    label="EGFR-mutant non-small-cell lung cancer with CNS involvement",
    histology="lung adenocarcinoma (NSCLC)",
    driver="activating EGFR mutation — exon 19 deletion or exon 21 L858R",
    cns_involvement=True,
    targets=(
        TargetSpec(
            symbol="EGFR (mutant-selective)",
            rationale=(
                "The driver itself. A third-generation TKI inhibits the activating "
                "mutation and T790M with sparing of wild-type EGFR, which is why it "
                "has CNS activity the first-generation drugs lacked."
            ),
            surface=False,
            evidence=EvidenceStatus.ESTABLISHED,
            evidence_source=(
                "randomised phase 3 data in EGFR-mutant NSCLC (FLAURA for first-line; "
                "ADAURA for resected disease)"
            ),
            prevalence_note="drives roughly 10-15% of Western and 30-50% of East Asian adenocarcinomas",
            assay_that_would_settle_it=(
                "tumour or ctDNA NGS reporting the specific EGFR variant, not merely "
                "'EGFR positive'"
            ),
        ),
        TargetSpec(
            symbol="MET",
            rationale=(
                "A bypass kinase: amplification restores downstream signalling while the "
                "EGFR TKI still binds. It is a resistance target, not a primary one."
            ),
            surface=True,
            evidence=EvidenceStatus.EMERGING_HUMAN,
            evidence_source="acquired-resistance cohorts and early-phase MET plus EGFR combination trials",
            prevalence_note="a minority of acquired resistance; exact fraction is cohort-dependent",
            assay_that_would_settle_it="FISH or NGS copy-number on the progression biopsy",
        ),
        TargetSpec(
            symbol="HER3",
            rationale=(
                "A surface receptor that is broadly expressed in EGFR-mutant NSCLC even "
                "after TKI resistance, which makes it an ADC address rather than a "
                "signalling target."
            ),
            surface=True,
            evidence=EvidenceStatus.EMERGING_HUMAN,
            evidence_source="phase 2 ADC data in EGFR-mutant NSCLC after TKI failure",
            prevalence_note="expression is common; the therapeutic window is not established",
            assay_that_would_settle_it="membrane HER3 IHC on this patient's tumour, scored by a validated assay",
        ),
        TargetSpec(
            symbol="TROP2",
            rationale=(
                "A surface antigen with an approved-adjacent ADC payload class; useful "
                "because its mechanism does not depend on EGFR signalling at all."
            ),
            surface=True,
            evidence=EvidenceStatus.EMERGING_HUMAN,
            evidence_source="phase 3 ADC data in pretreated NSCLC",
            prevalence_note="broad expression across NSCLC, including EGFR-mutant disease",
            assay_that_would_settle_it="TROP2 IHC with a validated cut-off for this ADC",
        ),
        TargetSpec(
            symbol="B7-H3",
            rationale=(
                "An immune-checkpoint-family surface protein under investigation as an "
                "ADC and CAR address; included because it is being tested in exactly "
                "this population."
            ),
            surface=True,
            evidence=EvidenceStatus.EMERGING_HUMAN,
            evidence_source="early-phase ADC and CAR trials in NSCLC",
            prevalence_note="expression reported widely; clinical benefit not established",
            assay_that_would_settle_it="B7-H3 IHC plus a phase 1/2 signal in this indication",
        ),
    ),
    resistance=(
        ResistanceMechanism(
            name="EGFR T790M",
            frequency_note="the dominant acquired mechanism against first- and second-generation TKIs",
            evidence=EvidenceStatus.ESTABLISHED,
            detected_by="tumour or ctDNA NGS at progression",
            countermeasure="third-generation EGFR TKI",
        ),
        ResistanceMechanism(
            name="EGFR C797S",
            frequency_note="an on-target escape that emerges under third-generation TKI pressure",
            evidence=EvidenceStatus.EMERGING_HUMAN,
            detected_by="NGS at progression, allele-specific",
            countermeasure="investigational fourth-generation TKI or an EGFR bispecific plus antibody",
        ),
        ResistanceMechanism(
            name="MET amplification",
            frequency_note="a bypass route that does not require a new EGFR mutation",
            evidence=EvidenceStatus.ESTABLISHED,
            detected_by="FISH / copy-number NGS",
            countermeasure="MET inhibitor combined with an EGFR TKI (investigational in this setting)",
        ),
        ResistanceMechanism(
            name="histologic transformation to SCLC",
            frequency_note="a lineage switch that removes the target entirely",
            evidence=EvidenceStatus.EMERGING_HUMAN,
            detected_by="repeat biopsy with neuroendocrine markers",
            countermeasure="platinum plus etoposide",
        ),
        ResistanceMechanism(
            name="EGFR-independent bypass (HER2, BRAF, KRAS)",
            frequency_note="rarer, and each one is a different drug decision",
            evidence=EvidenceStatus.EMERGING_HUMAN,
            detected_by="broad NGS panel at progression",
            countermeasure="match the bypass to its own inhibitor; no single combination covers all",
        ),
        ResistanceMechanism(
            name="PI3K pathway activation (PIK3CA mutation, PTEN loss)",
            frequency_note=(
                "the two events are counted together because they activate the same "
                "axis; measured at 31 EGFR-mutant sample-events alongside 101 for the "
                "bypass kinases across two public MSK cohorts, by "
                "_triage_cohort_probe.py, recorded in outputs_real/triage_cohort.json"
            ),
            evidence=EvidenceStatus.EMERGING_HUMAN,
            detected_by=(
                "NGS of PIK3CA hotspots (H1047R, E545K, E542K) plus PTEN deletion or "
                "truncating mutation at progression"
            ),
            countermeasure=(
                "PI3K-pathway directed trial; there is no established standard in this "
                "setting, and these events may accompany resistance rather than "
                "drive it"
            ),
        ),
    ),
    standard_of_care_note=(
        "A third-generation EGFR TKI is first-line standard, and it is the comparator "
        "any experimental design here would have to beat — not support."
    ),
    cns_note=(
        "The brain is a pharmacological sanctuary: a drug that does not cross an intact "
        "blood-tumour barrier can leave intracranial disease progressing while "
        "extracranial disease responds. Third-generation TKIs have meaningful CNS "
        "activity; leptomeningeal disease remains a common site of failure. A design "
        "that ignores this compartment does not answer this indication."
    ),
    target_expression_is_per_patient=(
        "Target presence is a property of THIS patient's tumour. Nothing in this module "
        "measures it, so every candidate is conditional on an assay this repository "
        "cannot run."
    ),
)


INDICATIONS: Dict[str, Indication] = {EGFR_NSCLC_CNS.id: EGFR_NSCLC_CNS}


# --------------------------------------------------------------------------- #
# Candidate designs for the worked indication
# --------------------------------------------------------------------------- #


def _egfr_candidates() -> Tuple[DesignCandidate, ...]:
    """Four design directions, deliberately spanning virus, vector, mRNA and ADC.

    They are not ranked: a ranking would imply a common scale, and these differ
    in modality, manufacturing route and regulatory class. The dossier states
    what each one is for and what it would take to find out.
    """
    return (
        DesignCandidate(
            id="oncolytic_hsv_gmcsf",
            modality="oncolytic virus",
            name="ICP34.5/ICP47-deleted HSV-1 expressing GM-CSF",
            payload="GM-CSF transgene in the deleted ICP34.5 loci",
            payload_kb=2.0,
            capacity_kb=150.0,
            promoter="viral (endogenous HSV late promoters)",
            delivery_route="intratumoural, or intracavitary for a resected CNS lesion",
            cns_coverage=(
                "surgical only — reaches the compartment only through a needle or a "
                "resection cavity, never across an intact barrier"
            ),
            targets=("EGFR (mutant-selective)",),
            mechanism=(
                "selective replication in tumour cells with ICP34.5 loss, direct lysis, "
                "and GM-CSF-driven dendritic-cell recruitment"
            ),
            addresses=("EGFR-independent escape", "histologic transformation to SCLC"),
            evidence=EvidenceStatus.ANIMAL_ONLY,
            evidence_source=(
                "approved as an intratumoural agent in melanoma; in NSCLC the human "
                "efficacy evidence is early-phase, so this is animal-plus-early-human "
                "at best in this indication"
            ),
            safety_flags=(
                "requires neurosurgical or intratumoural delivery: not an injectable "
                "systemic product",
                "encephalitis risk rises with HSV seropositivity and with CNS dosing",
                "replication-competent agent: shedding and biosafety handling apply",
                "the transgene is an immune adjuvant, not a tumour-specific killer",
            ),
            personalisation_flags=(),
            next_experiment=Experiment(
                tier="Tier 1 · In Vitro",
                name="Selectivity in EGFR-mutant versus wild-type lung lines",
                assay="replication and cytotoxicity in matched isogenic EGFR lines, with "
                      "normal bronchial epithelial cells as the comparator",
                establishes="a selectivity window, which is the whole premise of an oncolytic design",
            ),
        ),
        DesignCandidate(
            id="aav_cns_payload",
            modality="AAV gene delivery",
            name="AAV vector delivering a tumour-restricted immunomodulator",
            payload="compact immunomodulator or suicide enzyme cassette",
            payload_kb=1.6,
            capacity_kb=4.7,
            promoter="tumour-restricted promoter (no validated NSCLC-specific promoter exists in this repository)",
            delivery_route="intrathecal or convection-enhanced delivery; systemic AAV does not cross an intact barrier",
            cns_coverage=(
                "device-assisted only — intrathecal or CED; an intravenous AAV dose does "
                "not reach brain parenchyma at therapeutic levels"
            ),
            targets=("EGFR (mutant-selective)",),
            mechanism="continuous local transgene expression after a single administration",
            addresses=("EGFR-independent escape",),
            evidence=EvidenceStatus.ANIMAL_ONLY,
            evidence_source=(
                "AAV CNS delivery is established in monogenic neurological disease; "
                "there is no in-human efficacy evidence for an AAV in lung cancer"
            ),
            safety_flags=(
                "payload must stay under ~4.7 kb including regulatory elements; anything "
                "larger needs a dual-vector strategy with its own efficiency loss",
                "pre-existing anti-AAV neutralising antibodies exclude a large fraction "
                "of patients from systemic dosing",
                "integrating-vector risk is low for AAV but insertional genotoxicity "
                "still requires a GLP screen",
                "a tumour-restricted promoter is required: a ubiquitous promoter "
                "expresses the payload in every transduced cell",
            ),
            personalisation_flags=(),
            next_experiment=Experiment(
                tier="Tier 2 · In Vivo & Biodistribution",
                name="CNS parenchymal transduction after local delivery",
                assay="orthotopic brain-metastasis model, vector-genome qPCR by region",
                establishes="whether the payload reaches tumour in the compartment that matters",
            ),
        ),
        DesignCandidate(
            id="lnp_mrna_bispecific",
            modality="LNP-mRNA",
            name="LNP delivering mRNA for a secreted EGFR-directed engager",
            payload="mRNA encoding a secreted bispecific engager",
            payload_kb=1.8,
            capacity_kb=9.0,
            promoter="not applicable — mRNA is translated in the recipient cell",
            delivery_route="intravenous, repeat dosing; intrathecal route is unproven",
            cns_coverage="unproven — LNPs do not cross an intact barrier without an engineered targeting ligand",
            targets=("EGFR (mutant-selective)",),
            mechanism="transient expression of a protein that redirects T cells to EGFR-expressing tumour",
            addresses=("EGFR-independent escape",),
            evidence=EvidenceStatus.UNKNOWN,
            evidence_source=(
                "mRNA-LNP is established as a vaccine platform; its use as a repeat-dose "
                "oncology therapeutic in this indication has no efficacy evidence here"
            ),
            safety_flags=(
                "transient expression means the schedule becomes part of the design: "
                "gaps between doses are a resistance opportunity",
                "repeat dosing carries reactogenicity and anti-PEG antibody risk",
                "a secreted engager acts wherever the target is present, including "
                "normal EGFR-expressing skin and gut",
                "no CNS coverage without an engineered delivery mechanism",
            ),
            personalisation_flags=(),
            next_experiment=Experiment(
                tier="Tier 1 · In Vitro",
                name="Engager activity against EGFR-mutant tumour cells",
                assay="T-cell-mediated cytotoxicity against matched EGFR-mutant and "
                      "wild-type targets, with normal keratinocytes as the off-tumour control",
                establishes="whether a therapeutic window exists at all",
            ),
        ),
        DesignCandidate(
            id="adc_her3_dxd",
            modality="antibody-drug conjugate",
            name="HER3-directed ADC with a topoisomerase-I payload",
            payload="cleavable linker, drug-to-antibody ratio ~8",
            payload_kb=0.0,
            capacity_kb=0.0,
            promoter="not applicable",
            delivery_route="intravenous, every three weeks",
            cns_coverage="limited — antibody-sized molecules do not cross an intact barrier; CNS response is not assumed",
            targets=("HER3",),
            mechanism="surface binding, internalisation, linker cleavage, payload-mediated DNA damage",
            addresses=("EGFR-independent escape", "MET amplification", "EGFR C797S"),
            evidence=EvidenceStatus.EMERGING_HUMAN,
            evidence_source="phase 2 data in EGFR-mutant NSCLC after TKI failure",
            safety_flags=(
                "the payload is a cytotoxic agent: interstitial lung disease and "
                "myelosuppression are class effects, not rare exceptions",
                "the therapeutic window depends on the target's expression in normal "
                "tissue, which is not zero for HER3",
                "no meaningful CNS coverage: an intracranial-only progression is not "
                "addressed by this design",
                "payload_kb is not applicable to a conjugate; the record carries 0.0 "
                "rather than a fabricated capacity",
            ),
            personalisation_flags=(),
            next_experiment=Experiment(
                tier="Tier 1 · In Vitro",
                name="Payload delivery as a function of surface HER3 density",
                assay="ADC internalisation and cytotoxicity across a HER3-density panel, "
                      "including a low-expression normal epithelial control",
                establishes="the expression threshold below which the ADC does not work",
            ),
        ),
    )


# --------------------------------------------------------------------------- #
# Personalisation: what the constraints actually change
# --------------------------------------------------------------------------- #


def _apply_constraints(
    candidates: Sequence[DesignCandidate],
    constraints: PatientConstraints,
    indication: Indication,
) -> Tuple[Tuple[DesignCandidate, ...], Dict[str, Any]]:
    """Return the candidates with their per-patient flags, and the reasoning.

    Only rules that follow from the constraint are applied. A rule that merely
    sounds personalised would be worse than none: it would make a generic
    dossier look like a measurement.
    """
    prior = tuple(p.lower() for p in constraints.prior_lines)
    on_third_gen = any("osimertinib" in p or "third" in p or "3rd" in p for p in prior)

    out: List[DesignCandidate] = []
    for c in candidates:
        flags = list(c.personalisation_flags)
        if indication.cns_involvement and constraints.cns_lesions > 0:
            if c.cns_coverage.startswith("limited") or c.cns_coverage.startswith("unproven"):
                flags.append(
                    "BLOCKING for these constraints: the patient has "
                    f"{constraints.cns_lesions} CNS lesion(s) and this design does not "
                    "cover that compartment"
                )
            else:
                flags.append(
                    "CNS disease present: delivery is "
                    f"{c.cns_coverage.split('—')[0].strip()}, so a neurosurgical or "
                    "device-assisted route is required before this design is applicable"
                )
        if on_third_gen and "EGFR (mutant-selective)" in c.targets:
            flags.append(
                "prior third-generation TKI: a T790M-directed construct is obsolete for "
                "this patient — the escape to design against is C797S or a bypass kinase"
            )
        if constraints.hepatic_impairment and c.modality == "antibody-drug conjugate":
            flags.append(
                "hepatic impairment alters linker-payload clearance: the safety margin "
                "narrows and no dose adjustment can be derived from this module"
            )
        if constraints.hsv_seropositive and c.modality == "oncolytic virus":
            flags.append(
                "HSV-seropositive: pre-existing immunity reduces intratumoural "
                "replication and raises the inflammatory risk of CNS dosing"
            )
        if constraints.prior_aav_exposure and c.modality == "AAV gene delivery":
            flags.append(
                "prior AAV exposure: neutralising titres may exclude the patient "
                "entirely; the titre must be measured, not assumed"
            )
        if any(a.upper().replace("-", "").startswith("A0201") for a in constraints.hla_alleles):
            if c.modality in ("oncolytic virus", "LNP-mRNA"):
                flags.append(
                    "HLA-A*02:01 present: a shared-antigen vaccine arm becomes "
                    "constructible, but this dossier's candidates do not include one"
                )
        out.append(
            DesignCandidate(
                id=c.id,
                modality=c.modality,
                name=c.name,
                payload=c.payload,
                payload_kb=c.payload_kb,
                capacity_kb=c.capacity_kb,
                promoter=c.promoter,
                delivery_route=c.delivery_route,
                cns_coverage=c.cns_coverage,
                targets=c.targets,
                mechanism=c.mechanism,
                addresses=c.addresses,
                evidence=c.evidence,
                evidence_source=c.evidence_source,
                safety_flags=c.safety_flags,
                personalisation_flags=tuple(flags),
                next_experiment=c.next_experiment,
            )
        )

    reasoning = {
        "inputs_used": {
            "hla_alleles": list(constraints.hla_alleles),
            "prior_lines": list(constraints.prior_lines),
            "cns_lesions": constraints.cns_lesions,
            "hepatic_impairment": constraints.hepatic_impairment,
            "hsv_seropositive": constraints.hsv_seropositive,
            "prior_aav_exposure": constraints.prior_aav_exposure,
        },
        "what_changed": [
            r
            for c in out
            for r in c.personalisation_flags
            if r not in _egfr_candidate_flags(c.id)
        ],
        "what_these_inputs_cannot_do": [
            "they cannot establish that the target is expressed in this patient's tumour",
            "they cannot select a dose, a schedule or a route for a person",
            "they cannot rank one modality above another: the modalities are not on a "
            "common scale and no head-to-head data exist here",
        ],
        "note": constraints.note,
    }
    return tuple(out), reasoning


def _egfr_candidate_flags(candidate_id: str) -> Tuple[str, ...]:
    """Baseline flags, so ``what_changed`` shows only the constraint's effect."""
    for c in _egfr_candidates():
        if c.id == candidate_id:
            return c.personalisation_flags
    return ()


# --------------------------------------------------------------------------- #
# Resistance-aware sequencing
# --------------------------------------------------------------------------- #


def _egfr_roadmap() -> Tuple[RoadmapLine, ...]:
    """Mechanism-matched lines. Each names what it meets and what it invites.

    This is the "chemical roadmap" in the only form a model can honestly emit:
    a sequence of mechanism classes matched to published resistance biology,
    not a calendar of doses.
    """
    return (
        RoadmapLine(
            line=1,
            agent_or_design="third-generation EGFR TKI",
            mechanism="irreversible mutant-selective EGFR inhibition",
            meets="the activating driver",
            anticipates="C797S, MET amplification, histologic transformation",
            evidence=EvidenceStatus.ESTABLISHED,
            source="randomised phase 3 first-line data",
        ),
        RoadmapLine(
            line=2,
            agent_or_design="local therapy to progressing CNS disease, continuing the TKI",
            mechanism="stereotactic radiosurgery or resection of the growing lesion",
            meets="oligoprogression in a sanctuary compartment",
            anticipates="further CNS lesions; leptomeningeal spread",
            evidence=EvidenceStatus.ESTABLISHED,
            source="standard practice for oligoprogression; not a systemic strategy",
        ),
        RoadmapLine(
            line=3,
            agent_or_design="platinum doublet chemotherapy",
            mechanism="DNA damage independent of EGFR signalling",
            meets="T790M-independent, target-agnostic progression",
            anticipates="chemoresistance; no addressed mechanism",
            evidence=EvidenceStatus.ESTABLISHED,
            source="randomised data after TKI failure",
        ),
        RoadmapLine(
            line=4,
            agent_or_design="investigational fourth-generation TKI, or EGFR bispecific plus antibody",
            mechanism="inhibition of C797S-containing EGFR",
            meets="on-target C797S escape",
            anticipates="compound mutations and bypass kinase activation",
            evidence=EvidenceStatus.EMERGING_HUMAN,
            source="early-phase trials only; no efficacy endpoint established",
        ),
        RoadmapLine(
            line=5,
            agent_or_design="MET inhibitor combined with an EGFR TKI",
            mechanism="blocks the bypass kinase that restored downstream signalling",
            meets="MET-amplified progression",
            anticipates="a new bypass, or the same one at higher copy number",
            evidence=EvidenceStatus.EMERGING_HUMAN,
            source="early-phase combination data",
        ),
        RoadmapLine(
            line=6,
            agent_or_design="platinum plus etoposide",
            mechanism="cytotoxic therapy matched to the transformed lineage",
            meets="histologic transformation to small-cell carcinoma",
            anticipates="rapid chemoresistance, as in de-novo SCLC",
            evidence=EvidenceStatus.ESTABLISHED,
            source="standard practice for transformed disease",
        ),
        RoadmapLine(
            line=7,
            agent_or_design="PI3K-pathway directed therapy within a trial",
            mechanism="inhibition of the PI3K/AKT arm that bypasses EGFR signalling",
            meets="PIK3CA-mutant or PTEN-loss progression",
            anticipates="pathway reactivation and on-target toxicity; no standard exists here",
            evidence=EvidenceStatus.EMERGING_HUMAN,
            source=(
                "early-phase only; the 31 events that justify listing it are a cohort "
                "count in this repository, not an efficacy result"
            ),
        ),
    )


# --------------------------------------------------------------------------- #
# Escape triage: what the report does and does not settle
# --------------------------------------------------------------------------- #

#: How soon each triage item matters. "same week" is not a prescription -- it is
#: the cadence a molecular tumour board runs on, and the reason a checklist is
#: useful under time pressure at all.
URGENCY_SAME_WEEK = "same week"
URGENCY_NEXT_VISIT = "next visit"
URGENCY_AT_PROGRESSION = "at progression"
URGENCY_NONE = "no action"


def _mentions(term: str, entries: Sequence[str]) -> bool:
    """Loose match, because reports name the same mechanism several ways."""
    t = term.lower()
    return any(t in e.lower() or e.lower() in t for e in entries)


def build_escape_triage(
    profile: Optional[MolecularProfile] = None,
    indication_id: str = EGFR_NSCLC_CNS.id,
    declared_example: bool = False,
) -> Dict[str, Any]:
    """Turn a molecular report into the decisions it does and does not settle.

    This is the part of the dossier that could plausibly change a patient's
    course, and it works by REMOVING ambiguity rather than by predicting
    anything: for every mechanism that would change the next line, it says
    whether the report tested for it, which test answers it, and what the answer
    would change.

    It refuses to rank when nothing was supplied, because a triage built on an
    empty profile would be a tidy list of confident nonsense.
    """
    indication = INDICATIONS[indication_id]
    profile = profile or MolecularProfile()

    actions: List[Dict[str, Any]] = []
    for r in indication.resistance:
        if _mentions(r.name, profile.detected):
            status = "detected"
            urgency = URGENCY_NEXT_VISIT
        elif _mentions(r.name, profile.tested):
            status = "tested_negative"
            urgency = URGENCY_NONE
        else:
            status = "not_assessed"
            urgency = URGENCY_AT_PROGRESSION
        actions.append(
            {
                "mechanism": r.name,
                "status": status,
                "urgency": urgency,
                "why_it_matters": r.frequency_note,
                "evidence": r.evidence.value,
                "next_test": r.detected_by,
                "what_it_changes": r.countermeasure,
            }
        )

    order = {"detected": 0, "not_assessed": 1, "tested_negative": 2}
    actions.sort(key=lambda a: order[a["status"]])

    urgent: List[Dict[str, str]] = []
    if profile.leptomeningeal_suspected:
        urgent.append(
            {
                "flag": "suspected leptomeningeal disease",
                "why": (
                    "leptomeningeal spread changes the route as well as the drug, and "
                    "it is the failure site a systemic-only plan misses"
                ),
                "action": "contrast MRI of brain and spine plus neuro-oncology review",
                "urgency": URGENCY_SAME_WEEK,
            }
        )
    if profile.new_cns_symptoms:
        urgent.append(
            {
                "flag": "new CNS symptoms",
                "why": (
                    "a CNS-only progression can be treated locally while the systemic "
                    "line is unchanged; escalating systemic therapy on symptoms alone "
                    "without imaging treats the wrong compartment"
                ),
                "action": "contrast MRI brain before any change of systemic therapy",
                "urgency": URGENCY_SAME_WEEK,
            }
        )
    if profile.rapid_progression and _mentions(
        "third-generation", profile.prior_lines
    ):
        urgent.append(
            {
                "flag": "rapid progression on a third-generation TKI",
                "why": (
                    "either an on-target escape this report did not test for, or a "
                    "lineage change that removes the target entirely"
                ),
                "action": "repeat tissue biopsy (preferred) or ctDNA NGS with a broad panel",
                "urgency": URGENCY_SAME_WEEK,
            }
        )
    if "small cell" in profile.histology_note.lower() or "sclc" in profile.histology_note.lower():
        urgent.append(
            {
                "flag": "histologic transformation to SCLC",
                "why": (
                    "the EGFR-directed design premise no longer holds: a transformation "
                    "is treated on the transformed lineage"
                ),
                "action": "platinum plus etoposide per the transformed-lineage standard",
                "urgency": URGENCY_NEXT_VISIT,
            }
        )

    decisive = [a for a in actions if a["status"] == "not_assessed"]
    supplied = bool(profile.tested or profile.detected)

    return {
        "profile_is_declared_example": declared_example,
        "profile_note": profile.note,
        "supplied": supplied,
        "actions": actions,
        "decisive_gaps": decisive,
        "urgent_flags": urgent,
        "decision_summary": (
            "no molecular result was supplied, so nothing is ranked"
            if not supplied
            else (
                f"{sum(1 for a in actions if a['status'] == 'detected')} mechanism(s) "
                f"detected, {len(decisive)} not assessed, "
                f"{sum(1 for a in actions if a['status'] == 'tested_negative')} "
                "tested and negative"
            )
        ),
        "trial_matching": {
            "status": "refused",
            "why": (
                "this repository ships no trial registry, so any genotype-to-trial match "
                "here would be invented"
            ),
            "what_to_do_instead": (
                "search a live registry (the treating centre's portfolio or a national "
                "cancer institute listing) against the detected genotype"
            ),
            "genotypes_that_are_trial_addressable": [
                a["mechanism"] for a in actions if a["status"] == "detected"
            ],
        },
        "cannot": [
            "decide which line to give: that is a tumour-board decision made with the "
            "patient's performance status, prior toxicity and preferences",
            "confirm a mechanism: every field here comes from an assay this module did "
            "not run",
            "fill a gap in the report: an untested mechanism stays untested until someone "
            "orders the test",
            "rank any mechanism by how likely it is in this patient: the frequencies are "
            "cohort ranges, not this tumour",
        ],
        "note": (
            "a completeness check under time pressure, not a treatment recommendation: "
            "it exists so that a decisive test is not forgotten, not so that a decision "
            "is made from it"
        ),
    }


#: The profile the recorded artifact carries, so the screen has a worked example.
#: Labelled as declared in the payload: it is a plausible post-third-generation
#: scenario, not a patient.
EXAMPLE_PROFILE = MolecularProfile(
    tested=("EGFR T790M", "MET amplification"),
    detected=("MET amplification",),
    prior_lines=("third-generation EGFR TKI (osimertinib)",),
    new_cns_symptoms=True,
    rapid_progression=True,
    note=(
        "declared example: progression on a third-generation TKI with new CNS "
        "symptoms, a MET-amplified result and C797S never tested"
    ),
)


# --------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------- #


def _refusals(indication: Indication) -> List[Dict[str, Any]]:
    return [
        {
            "field": "a dose for this patient",
            "why_refused": (
                "a starting dose comes from a GLP toxicology package and a Phase I "
                "escalation; deriving one from a design description would be a "
                "fabrication with a patient at the end of it"
            ),
            "would_come_from": "IND-enabling toxicology plus a completed dose-escalation trial",
            "what_is_recorded_instead": "the assay that would produce the first usable number",
        },
        {
            "field": "probability that this cures the patient",
            "why_refused": (
                "no design has been dosed in a human here, so the number does not exist "
                "to report — and no approved therapy in this indication offers "
                "certainty either"
            ),
            "would_come_from": "a randomised trial with a survival endpoint",
            "what_is_recorded_instead": "the resistance mechanisms the design does and does not address",
        },
        {
            "field": f"target expression in this patient's {indication.histology}",
            "why_refused": indication.target_expression_is_per_patient,
            "would_come_from": "IHC and NGS on this patient's own tissue or ctDNA",
            "what_is_recorded_instead": "the assay specification, per target",
        },
        {
            "field": "fraction of an intravenous dose reaching brain parenchyma",
            "why_refused": (
                "this repository has no biodistribution model and no species data; any "
                "number would be invented"
            ),
            "would_come_from": "a labelled biodistribution study in a relevant species",
            "what_is_recorded_instead": "a qualitative coverage class per candidate",
        },
        {
            "field": "whether an unproven construct is safe enough to give",
            "why_refused": (
                "safety is established by toxicology and a trial, never by a design "
                "review; the flags here are risks to test, not risks cleared"
            ),
            "would_come_from": "GLP repeat-dose toxicology with neuropathology",
            "what_is_recorded_instead": "the class effects and the assay that would test them",
        },
    ]


def what_no_dossier_can_establish() -> List[str]:
    return [
        "that any candidate here works: none has been tested in a cell, an animal or a "
        "human by this repository",
        "that a named patient would benefit: the constraints shape selection, they do "
        "not measure that patient's tumour",
        "that one modality is better than another: they differ in class, manufacturing "
        "and regulatory route, and no head-to-head comparison exists",
        "a dose, a schedule, a route or an injection volume for a person",
        "that the resistance map is complete: it lists mechanisms with published "
        "evidence, and the ones not yet described are, by definition, missing",
    ]


def what_a_dossier_cannot_be_used_for() -> List[str]:
    return [
        "administering anything to a patient",
        "compounding, ordering or synthesising a construct",
        "replacing a molecular tumour board, an oncologist or a trial protocol",
        "a regulatory submission: the readiness section reports zero verified gates",
        "a claim of cure, in any wording",
    ]


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #


def _candidate_record(c: DesignCandidate) -> Dict[str, Any]:
    """One candidate as the payload carries it.

    The readiness gate list and ``required_experiments`` are the SAME list, so
    the count on the card always matches the table underneath it.
    """
    experiments = _candidate_experiments(c.next_experiment)
    return {
        "id": c.id,
        "modality": c.modality,
        "name": c.name,
        "payload": c.payload,
        "payload_kb": c.payload_kb,
        "capacity_kb": c.capacity_kb,
        "fits_vector_capacity": c.fits,
        "capacity_note": (
            "packaging limit applies to this modality"
            if c.capacity_kb > 0
            else "not a vector: no packaging limit applies, and no capacity is invented"
        ),
        "promoter": c.promoter,
        "delivery_route": c.delivery_route,
        "cns_coverage": c.cns_coverage,
        "targets": list(c.targets),
        "mechanism": c.mechanism,
        "addresses_resistance": list(c.addresses),
        "evidence": c.evidence.value,
        "evidence_source": c.evidence_source,
        "safety_flags": list(c.safety_flags),
        "personalisation_flags": list(c.personalisation_flags),
        "usable_under_these_constraints": c.usable,
        "readiness": readiness_stage(experiments),
        "required_experiments": [
            {
                "tier": e.tier,
                "name": e.name,
                "assay": e.assay,
                "establishes": e.establishes,
            }
            for e in experiments
        ],
        "next_experiment": {
            "tier": c.next_experiment.tier,
            "name": c.next_experiment.name,
            "assay": c.next_experiment.assay,
            "establishes": c.next_experiment.establishes,
        },
    }


def build_candidate_dossier(
    indication_id: str = EGFR_NSCLC_CNS.id,
    constraints: Optional[PatientConstraints] = None,
) -> Dict[str, Any]:
    """Assemble the dossier for one indication and one set of constraints.

    Pure and deterministic: the same inputs produce the same payload, so the
    committed artifact and a rebuilt one can be compared byte for byte.
    """
    indication = INDICATIONS.get(indication_id)
    if indication is None:
        raise KeyError(
            f"unknown indication {indication_id!r}; registered: {sorted(INDICATIONS)}. "
            "Adding an indication means adding its targets and resistance map with "
            "evidence, not adding a label."
        )
    constraints = constraints or PatientConstraints()

    raw = _egfr_candidates() if indication_id == EGFR_NSCLC_CNS.id else ()
    candidates, personalisation = _apply_constraints(raw, constraints, indication)
    roadmap = _egfr_roadmap() if indication_id == EGFR_NSCLC_CNS.id else ()

    payload: Dict[str, Any] = {
        "indication": {
            "id": indication.id,
            "label": indication.label,
            "histology": indication.histology,
            "driver": indication.driver,
            "cns_involvement": indication.cns_involvement,
            "cns_note": indication.cns_note,
            "standard_of_care_note": indication.standard_of_care_note,
            "target_expression_is_per_patient": indication.target_expression_is_per_patient,
            "resistance_map_complete": False,
            "resistance_map_note": (
                "listed mechanisms have published evidence; an unlisted mechanism is "
                "missing from the list, not absent from the disease"
            ),
        },
        "targets": [
            {
                "symbol": t.symbol,
                "rationale": t.rationale,
                "surface": t.surface,
                "evidence": t.evidence.value,
                "evidence_source": t.evidence_source,
                "prevalence_note": t.prevalence_note,
                "prevalence_status": "published cohort range; not measured in this repository",
                "assay_that_would_settle_it": t.assay_that_would_settle_it,
            }
            for t in indication.targets
        ],
        "resistance": [
            {
                "name": r.name,
                "frequency_note": r.frequency_note,
                "evidence": r.evidence.value,
                "detected_by": r.detected_by,
                "countermeasure": r.countermeasure,
            }
            for r in indication.resistance
        ],
        "design_candidates": [_candidate_record(c) for c in candidates],
        "sequencing": [
            {
                "line": r.line,
                "agent_or_design": r.agent_or_design,
                "mechanism": r.mechanism,
                "meets": r.meets,
                "anticipates": r.anticipates,
                "evidence": r.evidence.value,
                "source": r.source,
            }
            for r in roadmap
        ],
        "sequencing_note": (
            "a sequence of mechanism classes matched to published resistance biology — "
            "not a calendar, and not an order to administer any of them"
        ),
        "triage": build_escape_triage(
            profile=EXAMPLE_PROFILE,
            indication_id=indication_id,
            declared_example=True,
        ),
        "personalisation": personalisation,
        "readiness_summary": {
            "stage": IN_SILICO_STAGE,
            "clinical_trial_eligibility": False,
            "verified_gates": 0,
            # Counted across every candidate, because the gate lists differ by
            # modality. "0 of 28" is an inventory, not a completion: no gate is
            # shared between candidates and none is verified.
            "total_gates": sum(
                len(_candidate_experiments(c.next_experiment)) for c in candidates
            ),
            "gate_inventory_note": (
                "counted across every candidate; no gate is shared and none is verified"
            ),
            "reason": (
                "every candidate is a design; zero physical validation tokens exist in "
                "this repository for any of them"
            ),
        },
        "external_cohort": triage_cohort_summary(),
        "refusals": _refusals(indication),
        "cannot_establish": what_no_dossier_can_establish(),
        "cannot_be_used_for": what_a_dossier_cannot_be_used_for(),
    }

    violations = forbidden_output_audit(payload)
    if violations:
        raise RuntimeError(
            "candidate dossier violated its own output boundary: " + "; ".join(violations)
        )
    return payload


def dossier_provenance() -> Dict[str, EvidenceStatus]:
    """The envelope's provenance map. Two entries are deliberately UNKNOWN.

    ``candidate_efficacy`` and ``predicts_this_patient`` are not omissions: they
    are the two questions a reader will ask of any dossier, and this repository
    has no measurement that answers either.
    """
    return {
        "target_biology_is_published": EvidenceStatus.ESTABLISHED,
        "resistance_map_is_complete": EvidenceStatus.PROVEN_FAILED,
        "candidate_efficacy": EvidenceStatus.UNKNOWN,
        "predicts_this_patient": EvidenceStatus.UNKNOWN,
        "readiness_gates_verified": EvidenceStatus.UNKNOWN,
    }


