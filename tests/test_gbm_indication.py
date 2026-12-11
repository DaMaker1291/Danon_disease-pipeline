"""The GBM indication boundary must refuse what the platform says it excludes."""

from __future__ import annotations

import pytest

from danon.gbm.indication import (
    SURVIVAL_HORIZONS_MONTHS,
    CohortRefusal,
    DiseaseSetting,
    ExtentOfResection,
    GbmCase,
    GbmFeature,
    H3K27mStatus,
    Histology,
    IdhStatus,
    IndicationRefusal,
    MgmtStatus,
    OnePNineteenQStatus,
    admit_case,
    admit_cohort,
    unchallenged_assumptions,
)


def make_case(**overrides):
    fields = dict(
        case_id="C-001",
        age_years=58.0,
        histology=Histology.DIFFUSE_ASTROCYTIC_GLIOMA,
        idh_status=IdhStatus.WILDTYPE,
        who_grade=4,
        features=frozenset({GbmFeature.TERT_PROMOTER_MUTATION}),
        setting=DiseaseSetting.NEWLY_DIAGNOSED,
        prior_therapy_lines=0,
        progression_documented=False,
        mgmt_status=MgmtStatus.METHYLATED,
        performance_status_ecog=1,
        extent_of_resection=ExtentOfResection.GROSS_TOTAL,
    )
    fields.update(overrides)
    return GbmCase(**fields)


def codes(exc: IndicationRefusal) -> set[str]:
    return set(exc.codes)


def test_an_adult_idh_wildtype_case_is_admitted():
    admitted = admit_case(make_case())
    assert admitted.entity == "glioblastoma, IDH-wildtype"
    assert admitted.setting is DiseaseSetting.NEWLY_DIAGNOSED
    assert admitted.mgmt_status is MgmtStatus.METHYLATED
    assert "MGMT_methylated" in admitted.stratum
    assert "age_18-64" in admitted.stratum
    assert admitted.to_record()["entity"] == "glioblastoma, IDH-wildtype"


def test_age_eighteen_is_admitted_and_under_eighteen_is_refused():
    assert admit_case(make_case(age_years=18.0)).age_band == "18-64"
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(age_years=17.9))
    assert "PAEDIATRIC" in codes(caught.value)


def test_idh_mutant_grade_four_astrocytoma_is_refused_as_a_different_entity():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(
            make_case(
                histology=Histology.ASTROCYTOMA_IDH_MUTANT,
                idh_status=IdhStatus.MUTANT,
            )
        )
    assert {"IDH_MUTANT", "ENTITY"} <= codes(caught.value)
    assert "different entity" in str(caught.value)


def test_diffuse_midline_glioma_h3k27m_is_refused():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(histology=Histology.DIFFUSE_MIDLINE_GLIOMA_H3K27M))
    assert "ENTITY" in codes(caught.value)


def test_paediatric_histology_is_refused_even_at_age_eighteen():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(histology=Histology.PAEDIATRIC_HIGH_GRADE_GLIOMA))
    assert "ENTITY" in codes(caught.value)


def test_unassessed_idh_status_is_refused():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(idh_status=IdhStatus.NOT_ASSESSED))
    assert "IDH_NOT_ASSESSED" in codes(caught.value)


def test_a_case_with_no_defining_feature_is_refused():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(features=frozenset()))
    assert "NO_DEFINING_FEATURE" in codes(caught.value)


def test_grade_three_contradicts_a_glioblastoma_record():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(who_grade=3))
    assert "WHO_GRADE" in codes(caught.value)


def test_a_newly_diagnosed_case_cannot_have_prior_systemic_lines():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(prior_therapy_lines=1))
    assert "SETTING" in codes(caught.value)


def test_recurrent_disease_needs_documented_progression_and_a_prior_line():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(
            make_case(
                setting=DiseaseSetting.RECURRENT,
                prior_therapy_lines=0,
                progression_documented=False,
            )
        )
    assert "SETTING" in codes(caught.value)
    assert "PROGRESSION_NOT_DOCUMENTED" in codes(caught.value)


def test_recurrent_disease_with_prior_therapy_and_documented_progression_is_admitted():
    admitted = admit_case(
        make_case(
            setting=DiseaseSetting.RECURRENT,
            prior_therapy_lines=2,
            progression_documented=True,
        )
    )
    assert admitted.setting is DiseaseSetting.RECURRENT


def test_mgmt_indeterminate_is_admitted_and_counted_as_its_own_stratum():
    cohort = admit_cohort(
        [
            make_case(case_id="A", mgmt_status=MgmtStatus.METHYLATED),
            make_case(case_id="B", mgmt_status=MgmtStatus.INDETERMINATE),
        ]
    )
    assert cohort.mgmt_counts() == {"indeterminate": 1, "methylated": 1}
    assert cohort.summary()["n"] == 2


def test_mixed_newly_diagnosed_and_recurrent_cohorts_are_refused():
    with pytest.raises(CohortRefusal) as caught:
        admit_cohort(
            [
                make_case(case_id="ND"),
                make_case(
                    case_id="REC",
                    setting=DiseaseSetting.RECURRENT,
                    prior_therapy_lines=1,
                    progression_documented=True,
                ),
            ]
        )
    assert caught.value.code == "MIXED_SETTING"


def test_a_bad_case_in_a_cohort_reports_every_case_level_refusal():
    with pytest.raises(CohortRefusal) as caught:
        admit_cohort(
            [
                make_case(case_id="OK"),
                make_case(case_id="BAD", idh_status=IdhStatus.MUTANT),
            ]
        )
    assert caught.value.code == "CASE_OUTSIDE_INDICATION"
    assert len(caught.value.refusals) == 1
    assert caught.value.refusals[0].case_id == "BAD"


def test_duplicate_case_ids_are_refused():
    with pytest.raises(CohortRefusal) as caught:
        admit_cohort([make_case(case_id="DUP"), make_case(case_id="DUP")])
    assert caught.value.code == "DUPLICATE_CASE_ID"


def test_an_empty_cohort_is_refused():
    with pytest.raises(CohortRefusal) as caught:
        admit_cohort([])
    assert caught.value.code == "EMPTY"


@pytest.mark.parametrize(
    "field,value,code",
    [
        ("idh_status", "mutant", "IDH_STATUS_TYPE"),
        ("idh_status", "not_assessed", "IDH_STATUS_TYPE"),
        ("histology", "diffuse_astrocytic_glioma", "HISTOLOGY_TYPE"),
        ("setting", "recurrent", "SETTING_TYPE"),
    ],
)
def test_raw_string_fields_are_refused_not_silently_passed(field, value, code):
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(**{field: value}))
    assert code in codes(caught.value)


def test_malformed_scalars_are_refused_and_do_not_raise_type_errors():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(
            make_case(
                age_years="58",
                features=frozenset({"tert_promoter_mutation"}),
            )
        )
    assert {"AGE", "FEATURES"} <= codes(caught.value)


def test_a_non_case_item_in_a_cohort_is_refused():
    with pytest.raises(CohortRefusal) as caught:
        admit_cohort([make_case(), "not-a-case"])
    assert caught.value.code == "CASE_TYPE"


def test_structural_errors_are_collected_not_dropped():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(age_years=-2.0, performance_status_ecog=7))
    assert {"AGE", "ECOG"} <= codes(caught.value)


def test_age_band_splits_at_sixty_five():
    assert admit_case(make_case(case_id="64", age_years=64.9)).age_band == "18-64"
    assert admit_case(make_case(case_id="65", age_years=65.0)).age_band == "65+"


def test_survival_horizons_are_the_pre_registered_set():
    assert SURVIVAL_HORIZONS_MONTHS == (12, 24, 36, 60, 84)


def test_unchallenged_assumptions_name_what_the_boundary_does_not_prove():
    assumptions = unchallenged_assumptions()
    assert len(assumptions) == 4
    assert any("does not confirm the diagnosis" in line for line in assumptions)


def test_a_non_case_argument_is_refused_without_an_attribute_error():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(None)
    assert "CASE_TYPE" in codes(caught.value)


def test_a_string_in_place_of_a_case_is_refused_without_an_attribute_error():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case("C-001")
    assert "CASE_TYPE" in codes(caught.value)


@pytest.mark.parametrize("value", ["three", None, 1.5, True])
def test_malformed_prior_therapy_lines_are_refused_without_a_type_error(value):
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(prior_therapy_lines=value))
    assert "PRIOR_LINES" in codes(caught.value)


def test_an_unhashable_case_id_is_refused_without_a_type_error():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(case_id=["A"]))
    assert "CASE_ID" in codes(caught.value)

    with pytest.raises(CohortRefusal) as cohort_caught:
        admit_cohort([make_case(case_id=["A"])])
    assert cohort_caught.value.code == "CASE_OUTSIDE_INDICATION"
    assert "CASE_ID" in cohort_caught.value.refusals[0].codes


def test_h3_k27m_positive_is_refused_even_when_histology_says_astrocytic_glioma():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(h3_k27m=H3K27mStatus.POSITIVE))
    assert "H3_K27M" in codes(caught.value)


def test_h3_k27m_negative_is_admitted():
    admitted = admit_case(make_case(h3_k27m=H3K27mStatus.NEGATIVE))
    assert admitted.to_record()["h3_k27m"] == "negative"


def test_one_p_nineteen_q_codeletion_is_refused():
    with pytest.raises(IndicationRefusal) as caught:
        admit_case(make_case(one_p_nineteen_q=OnePNineteenQStatus.CODELETED))
    assert "ONE_P_NINETEEN_Q" in codes(caught.value)


def test_missing_mgmt_is_not_folded_into_indeterminate():
    cohort = admit_cohort(
        [make_case(case_id="MISSING", mgmt_status=MgmtStatus.NOT_RECORDED)]
    )
    assert cohort.mgmt_counts() == {"not_recorded": 1}
