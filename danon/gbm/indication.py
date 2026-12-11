"""Executable boundary for the adult-type glioblastoma indication.

The platform studies one disease: adult-type glioblastoma, IDH-wildtype (WHO
CNS5, 2021). This module decides whether a case belongs to that disease and
which pre-declared stratum it occupies. It does not diagnose, stage, recommend
treatment, or turn a registry entry into a clinical action.

Two entities that are often pooled into "GBM" are refused by construction:

* astrocytoma, IDH-mutant, grade 4 (a different diffuse glioma entity);
* paediatric high-grade glioma, including diffuse midline glioma, H3 K27M.

An H3 K27M-positive tumour and a 1p/19q-codeleted tumour are also refused, even
when the caller labels the histology as a diffuse astrocytic glioma.

Newly diagnosed and recurrent disease are separate settings and are never
pooled in one cohort. MGMT promoter status is a required *stratum* label, not
an admission criterion: an indeterminate result is admitted and counted as its
own stratum. A missing result is carried as ``not_recorded`` and is never folded
into ``indeterminate``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Iterable

MINIMUM_AGE_YEARS = 18.0
WHO_ENTITY = "glioblastoma, IDH-wildtype"
SURVIVAL_HORIZONS_MONTHS: tuple[int, ...] = (12, 24, 36, 60, 84)


class Histology(str, Enum):
    """The histological entity a case was reported as."""

    DIFFUSE_ASTROCYTIC_GLIOMA = "diffuse_astrocytic_glioma"
    ASTROCYTOMA_IDH_MUTANT = "astrocytoma_idh_mutant"
    DIFFUSE_MIDLINE_GLIOMA_H3K27M = "diffuse_midline_glioma_h3k27m"
    PAEDIATRIC_HIGH_GRADE_GLIOMA = "paediatric_high_grade_glioma"
    OTHER = "other"


class IdhStatus(str, Enum):
    WILDTYPE = "wildtype"
    MUTANT = "mutant"
    NOT_ASSESSED = "not_assessed"


class DiseaseSetting(str, Enum):
    NEWLY_DIAGNOSED = "newly_diagnosed"
    RECURRENT = "recurrent"


class MgmtStatus(str, Enum):
    METHYLATED = "methylated"
    UNMETHYLATED = "unmethylated"
    INDETERMINATE = "indeterminate"
    NOT_RECORDED = "not_recorded"


class H3K27mStatus(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NOT_TESTED = "not_tested"


class OnePNineteenQStatus(str, Enum):
    CODELETED = "codeleted"
    INTACT = "intact"
    NOT_TESTED = "not_tested"


class ExtentOfResection(str, Enum):
    GROSS_TOTAL = "gross_total"
    SUBTOTAL = "subtotal"
    BIOPSY = "biopsy"
    UNKNOWN = "unknown"


class GbmFeature(str, Enum):
    """A WHO CNS5 defining feature of glioblastoma, IDH-wildtype."""

    MICROVASCULAR_PROLIFERATION = "microvascular_proliferation"
    NECROSIS = "necrosis"
    TERT_PROMOTER_MUTATION = "tert_promoter_mutation"
    EGFR_AMPLIFICATION = "egfr_amplification"
    CHR7_GAIN_CHR10_LOSS = "chr7_gain_chr10_loss"


HISTOLOGIC_FEATURES = frozenset(
    {GbmFeature.MICROVASCULAR_PROLIFERATION, GbmFeature.NECROSIS}
)
MOLECULAR_FEATURES = frozenset(
    {
        GbmFeature.TERT_PROMOTER_MUTATION,
        GbmFeature.EGFR_AMPLIFICATION,
        GbmFeature.CHR7_GAIN_CHR10_LOSS,
    }
)


@dataclass(frozen=True)
class Refusal:
    """One reason a case is outside the indication."""

    code: str
    detail: str


class IndicationRefusal(ValueError):
    """A case does not belong to adult-type glioblastoma, IDH-wildtype."""

    def __init__(self, case_id: str, reasons: Iterable[Refusal]) -> None:
        self.case_id = case_id
        self.reasons = tuple(reasons)
        detail = "; ".join(f"{reason.code}: {reason.detail}" for reason in self.reasons)
        super().__init__(f"{case_id}: outside {WHO_ENTITY}: {detail}")

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(reason.code for reason in self.reasons)


class CohortRefusal(ValueError):
    """A cohort cannot be analysed as one indication-specific cohort."""

    def __init__(self, code: str, detail: str, refusals: Iterable[IndicationRefusal] = ()) -> None:
        self.code = code
        self.refusals = tuple(refusals)
        extra = ""
        if self.refusals:
            extra = " Refused cases: " + "; ".join(str(exc) for exc in self.refusals)
        super().__init__(f"{code}: {detail}{extra}")


@dataclass(frozen=True)
class GbmCase:
    """The minimum record needed to admit a case.

    Structural fields are validated in :func:`admit_case` so that every bad
    field is reported at once. A caller must not populate outcome or treatment
    fields here: this record is the disease boundary, not the study record.
    """

    case_id: str
    age_years: float
    histology: Histology
    idh_status: IdhStatus
    who_grade: int | None
    features: frozenset[GbmFeature]
    setting: DiseaseSetting
    mgmt_status: MgmtStatus = MgmtStatus.NOT_RECORDED
    prior_therapy_lines: int = 0
    progression_documented: bool = False
    h3_k27m: H3K27mStatus = H3K27mStatus.NOT_TESTED
    one_p_nineteen_q: OnePNineteenQStatus = OnePNineteenQStatus.NOT_TESTED
    performance_status_ecog: int | None = None
    extent_of_resection: ExtentOfResection = ExtentOfResection.UNKNOWN

    @property
    def has_gbm_defining_feature(self) -> bool:
        return bool(self.features & (HISTOLOGIC_FEATURES | MOLECULAR_FEATURES))

    @property
    def age_band(self) -> str:
        return "18-64" if self.age_years < 65.0 else "65+"


@dataclass(frozen=True)
class AdmittedCase:
    """A case inside the indication, with its pre-declared stratum labels."""

    case: GbmCase
    entity: str = WHO_ENTITY

    @property
    def setting(self) -> DiseaseSetting:
        return self.case.setting

    @property
    def mgmt_status(self) -> MgmtStatus:
        return self.case.mgmt_status

    @property
    def age_band(self) -> str:
        return self.case.age_band

    @property
    def stratum(self) -> str:
        return (
            f"{self.setting.value}|MGMT_{self.mgmt_status.value}"
            f"|age_{self.age_band}|ECOG_{self.case.performance_status_ecog if self.case.performance_status_ecog is not None else 'not_recorded'}"
        )

    def to_record(self) -> dict[str, object]:
        return {
            "case_id": self.case.case_id,
            "entity": self.entity,
            "setting": self.setting.value,
            "age_years": self.case.age_years,
            "age_band": self.age_band,
            "mgmt_status": self.mgmt_status.value,
            "ecog": self.case.performance_status_ecog,
            "extent_of_resection": self.case.extent_of_resection.value,
            "who_grade": self.case.who_grade,
            "idh_status": self.case.idh_status.value,
            "h3_k27m": self.case.h3_k27m.value,
            "one_p_nineteen_q": self.case.one_p_nineteen_q.value,
            "features": sorted(feature.value for feature in self.case.features),
            "prior_therapy_lines": self.case.prior_therapy_lines,
        }


@dataclass(frozen=True)
class GbmCohort:
    """Admitted cases from exactly one disease setting."""

    setting: DiseaseSetting
    cases: tuple[AdmittedCase, ...]

    def strata(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for admitted in self.cases:
            counts[admitted.stratum] = counts.get(admitted.stratum, 0) + 1
        return dict(sorted(counts.items()))

    def mgmt_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for admitted in self.cases:
            counts[admitted.mgmt_status.value] = counts.get(admitted.mgmt_status.value, 0) + 1
        return dict(sorted(counts.items()))

    def summary(self) -> dict[str, object]:
        return {
            "entity": WHO_ENTITY,
            "setting": self.setting.value,
            "n": len(self.cases),
            "mgmt_counts": self.mgmt_counts(),
            "strata": self.strata(),
            "survival_horizons_months": list(SURVIVAL_HORIZONS_MONTHS),
        }


def _is_number(value: object) -> bool:
    """True for a real scalar, and false for bool, str, None and containers."""

    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _valid_feature_set(value: object) -> bool:
    return isinstance(value, (set, frozenset)) and all(
        isinstance(feature, GbmFeature) for feature in value
    )


def _structural_reasons(case: GbmCase) -> list[Refusal]:
    reasons: list[Refusal] = []
    if not isinstance(case.case_id, str) or not case.case_id.strip():
        reasons.append(Refusal("CASE_ID", "case_id must be a non-empty string"))
    if not _is_number(case.age_years) or not isfinite(case.age_years) or case.age_years <= 0:
        reasons.append(Refusal("AGE", f"age_years must be finite and positive, got {case.age_years!r}"))
    if (
        not isinstance(case.prior_therapy_lines, int)
        or isinstance(case.prior_therapy_lines, bool)
        or case.prior_therapy_lines < 0
    ):
        reasons.append(Refusal("PRIOR_LINES", "prior_therapy_lines must be a non-negative integer"))
    if not isinstance(case.progression_documented, bool):
        reasons.append(Refusal("PROGRESSION_FLAG", "progression_documented must be a boolean"))
    if not _valid_feature_set(case.features):
        reasons.append(
            Refusal("FEATURES", "features must be a set of GbmFeature members")
        )
    if case.performance_status_ecog is not None and (
        not isinstance(case.performance_status_ecog, int)
        or isinstance(case.performance_status_ecog, bool)
        or not 0 <= case.performance_status_ecog <= 4
    ):
        reasons.append(Refusal("ECOG", "ECOG performance status must be an integer 0-4 or None"))
    if case.who_grade is not None and (
        not isinstance(case.who_grade, int)
        or isinstance(case.who_grade, bool)
        or case.who_grade not in (2, 3, 4)
    ):
        reasons.append(Refusal("WHO_GRADE", "WHO grade must be an integer 2, 3, 4 or None"))
    for value, enum_type, code, label in (
        (case.histology, Histology, "HISTOLOGY_TYPE", "histology"),
        (case.idh_status, IdhStatus, "IDH_STATUS_TYPE", "idh_status"),
        (case.setting, DiseaseSetting, "SETTING_TYPE", "setting"),
        (case.mgmt_status, MgmtStatus, "MGMT_STATUS_TYPE", "mgmt_status"),
        (case.h3_k27m, H3K27mStatus, "H3_K27M_TYPE", "h3_k27m"),
        (case.one_p_nineteen_q, OnePNineteenQStatus, "ONE_P_NINETEEN_Q_TYPE", "one_p_nineteen_q"),
        (case.extent_of_resection, ExtentOfResection, "EOR_TYPE", "extent_of_resection"),
    ):
        if not isinstance(value, enum_type):
            reasons.append(
                Refusal(code, f"{label} must be a {enum_type.__name__} member, got {value!r}")
            )
    return reasons


def _case_label(case: object) -> str:
    """A printable identifier for a refusal, even when the record is malformed."""

    case_id = getattr(case, "case_id", None)
    if isinstance(case_id, str) and case_id.strip():
        return case_id
    if case_id is not None:
        return repr(case_id)
    return f"<{type(case).__name__}>"


def admit_case(case: GbmCase) -> AdmittedCase:
    """Admit one case, or raise with every reason it is outside the indication."""

    if not isinstance(case, GbmCase):
        raise IndicationRefusal(
            _case_label(case),
            [Refusal("CASE_TYPE", "admit_case expects a GbmCase record")],
        )

    reasons = _structural_reasons(case)
    if reasons:
        # Semantic rules read fields as their declared types. Stop here so a
        # malformed record cannot raise TypeError or AttributeError.
        raise IndicationRefusal(_case_label(case), reasons)

    if 0 < case.age_years < MINIMUM_AGE_YEARS:
        reasons.append(
            Refusal(
                "PAEDIATRIC",
                f"age {case.age_years:g} is below {MINIMUM_AGE_YEARS:g}; paediatric high-grade glioma is a separate entity",
            )
        )

    if case.histology is not Histology.DIFFUSE_ASTROCYTIC_GLIOMA:
        if case.histology is Histology.ASTROCYTOMA_IDH_MUTANT:
            detail = "astrocytoma, IDH-mutant, grade 4 is a different entity and must not be pooled with glioblastoma"
        elif case.histology is Histology.DIFFUSE_MIDLINE_GLIOMA_H3K27M:
            detail = "diffuse midline glioma, H3 K27M-mutant is a different entity and must not be pooled with glioblastoma"
        elif case.histology is Histology.PAEDIATRIC_HIGH_GRADE_GLIOMA:
            detail = "paediatric high-grade glioma is outside the adult-type glioblastoma indication"
        else:
            detail = f"{case.histology.value} is not adult-type diffuse astrocytic glioma"
        reasons.append(Refusal("ENTITY", detail))

    if case.idh_status is IdhStatus.MUTANT:
        reasons.append(
            Refusal(
                "IDH_MUTANT",
                "IDH-mutant diffuse astrocytic glioma is not glioblastoma, IDH-wildtype; do not combine the entities",
            )
        )
    elif case.idh_status is IdhStatus.NOT_ASSESSED:
        reasons.append(
            Refusal("IDH_NOT_ASSESSED", "IDH status is required: an unassessed case cannot be assigned to this indication")
        )

    if case.h3_k27m is H3K27mStatus.POSITIVE:
        reasons.append(
            Refusal(
                "H3_K27M",
                "an H3 K27M-positive tumour is a diffuse midline glioma, not glioblastoma, IDH-wildtype",
            )
        )

    if case.one_p_nineteen_q is OnePNineteenQStatus.CODELETED:
        reasons.append(
            Refusal(
                "ONE_P_NINETEEN_Q",
                "1p/19q codeletion defines oligodendroglioma, not a diffuse astrocytic glioma",
            )
        )

    if not case.has_gbm_defining_feature:
        reasons.append(
            Refusal(
                "NO_DEFINING_FEATURE",
                "no WHO CNS5 glioblastoma-defining histologic or molecular feature is recorded",
            )
        )

    if case.who_grade is not None and case.who_grade in (2, 3):
        reasons.append(
            Refusal(
                "WHO_GRADE",
                f"WHO grade {case.who_grade} contradicts a grade 4 glioblastoma record",
            )
        )

    if case.setting is DiseaseSetting.NEWLY_DIAGNOSED and case.prior_therapy_lines > 0:
        reasons.append(
            Refusal(
                "SETTING",
                "a newly diagnosed case cannot have prior systemic therapy lines",
            )
        )

    if case.setting is DiseaseSetting.RECURRENT:
        if case.prior_therapy_lines < 1:
            reasons.append(
                Refusal("SETTING", "a recurrent case needs at least one prior therapy line")
            )
        if not case.progression_documented:
            reasons.append(
                Refusal(
                    "PROGRESSION_NOT_DOCUMENTED",
                    "a recurrent case needs documented progression; a new lesion alone is not a recurrence record",
                )
            )

    if reasons:
        raise IndicationRefusal(case.case_id, reasons)
    return AdmittedCase(case=case)


def admit_cohort(cases: Iterable[GbmCase]) -> GbmCohort:
    """Admit a cohort, refusing mixed settings and duplicate case identifiers.

    Newly diagnosed and recurrent disease are separate cohorts by design: a
    mixed call is refused, not silently split.
    """

    case_list = tuple(cases)
    if not case_list:
        raise CohortRefusal("EMPTY", "a cohort needs at least one case")
    if any(not isinstance(case, GbmCase) for case in case_list):
        raise CohortRefusal("CASE_TYPE", "every cohort item must be a GbmCase")

    admitted: list[AdmittedCase] = []
    refusals: list[IndicationRefusal] = []
    for case in case_list:
        try:
            admitted.append(admit_case(case))
        except IndicationRefusal as exc:
            refusals.append(exc)
    if refusals:
        raise CohortRefusal(
            "CASE_OUTSIDE_INDICATION",
            f"{len(refusals)} of {len(case_list)} cases are outside the indication",
            refusals,
        )

    # Every admitted case has a validated, hashable case_id, so duplicate
    # detection can no longer raise TypeError on a malformed identifier.
    seen: set[str] = set()
    duplicates: list[str] = []
    for admitted_case in admitted:
        case_id = admitted_case.case.case_id
        if case_id in seen and case_id not in duplicates:
            duplicates.append(case_id)
        seen.add(case_id)
    if duplicates:
        raise CohortRefusal("DUPLICATE_CASE_ID", f"duplicate case_id values: {duplicates}")

    settings = {admitted_case.setting for admitted_case in admitted}
    if len(settings) > 1:
        raise CohortRefusal(
            "MIXED_SETTING",
            "newly diagnosed and recurrent disease must be analysed as separate cohorts",
        )

    return GbmCohort(setting=settings.pop(), cases=tuple(admitted))


def unchallenged_assumptions() -> tuple[str, ...]:
    """Statements this module does not test and a caller must not read into it."""

    return (
        "It does not confirm the diagnosis; a central pathology and molecular review does.",
        "It does not validate the MGMT assay, its cutoff, or its predictive value.",
        "It does not make a cohort representative, powered, or clinically usable.",
        "It does not predict survival, response, resistance, or benefit from any therapy.",
    )
