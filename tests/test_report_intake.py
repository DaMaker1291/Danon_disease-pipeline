"""
The report parser's safety property, stated as tests.

The one rule: text that means *the assay did not look* must never be read as a
negative result. Every test here exists because the opposite outcome is how a
patient gets put on the wrong next line with a clean-looking report in hand.

The opposite error -- reading a genuine negative as a gap -- costs an extra test
and is therefore the direction to be wrong in, which is why several tests below
assert `not_assessed` where a careless parser would say "negative".
"""

from __future__ import annotations

import pytest

from danon.cancer_dossier import INDICATIONS, MolecularProfile
from danon.report_intake import (
    ALIASES,
    STATUS_DETECTED,
    STATUS_NOT_ASSESSED,
    STATUS_TESTED_NEGATIVE,
    parse_report,
    report_intake_audit,
    triage_from_report,
)

MAP = INDICATIONS["egfr_nsclc_cns"].resistance
MAP_NAMES = tuple(m.name for m in MAP)


def status_of(text: str, mechanism: str = "EGFR C797S") -> str:
    parsed = parse_report(text)
    return {r.mechanism: r.status for r in parsed.readings}[mechanism]


# --------------------------------------------------------------------------- #
# The central rule
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "phrase",
    [
        "not tested",
        "not assessed",
        "not performed",
        "not done",
        "not evaluated",
        "not analyzed",
        "pending",
        "QNS",
        "quantity not sufficient",
        "insufficient tumour",
        "not on panel",
        "outside the panel",
        "no result",
        "cannot be determined",
    ],
)
def test_insufficiency_is_never_a_negative(phrase: str) -> None:
    """The failure mode this module exists to prevent, in every phrasing I could
    find. A test failure here is a patient-safety regression, not a style nit."""
    assert status_of(f"EGFR C797S: {phrase}.") == STATUS_NOT_ASSESSED


def test_an_untested_mechanism_is_absent_from_the_tested_tuple() -> None:
    """`tested` is what the assay settled. An untested marker must not appear in
    it, because the triage reads that tuple as 'this was excluded'."""
    parsed = parse_report("EGFR C797S: not tested.\nMET amplification detected.")
    assert "EGFR C797S" not in parsed.profile.tested
    assert parsed.profile.detected == ("MET amplification",)


def test_a_gap_and_a_negative_are_different_states_in_one_report() -> None:
    parsed = parse_report(
        "EGFR T790M: not detected.\n"
        "EGFR C797S: not tested.\n"
        "MET amplification: negative.\n"
    )
    by_name = {r.mechanism: r.status for r in parsed.readings}
    assert by_name["EGFR T790M"] == STATUS_TESTED_NEGATIVE
    assert by_name["EGFR C797S"] == STATUS_NOT_ASSESSED
    assert by_name["MET amplification"] == STATUS_TESTED_NEGATIVE
    assert "EGFR C797S" not in parsed.profile.tested


# --------------------------------------------------------------------------- #
# Genuine results
# --------------------------------------------------------------------------- #


def test_an_explicit_negative_is_recorded_as_tested() -> None:
    parsed = parse_report("EGFR T790M not detected.")
    assert "EGFR T790M" in parsed.profile.tested
    assert "EGFR T790M" not in parsed.profile.detected


@pytest.mark.parametrize(
    "text",
    [
        "MET amplification detected.",
        "MET amplification: positive.",
        "MET amplification present (MET/CEP7 ratio 3.4).",
        "MET amplified.",
    ],
)
def test_a_positive_is_detected(text: str) -> None:
    assert status_of(text, "MET amplification") == STATUS_DETECTED


def test_a_named_lineage_change_is_the_finding() -> None:
    """A pathologist writes 'consistent with small-cell transformation', not
    'SCLC: positive'. There is no result token to look for, so naming the
    transformation IS the detection."""
    parsed = parse_report(
        "Repeat biopsy is consistent with transformation to small cell carcinoma."
    )
    assert parsed.detected == ("histologic transformation to SCLC",)


# --------------------------------------------------------------------------- #
# Panel listings -- the easiest thing in a report to misread
# --------------------------------------------------------------------------- #


def test_a_panel_listing_is_a_gap_for_every_gene_it_names() -> None:
    parsed = parse_report("Genes tested: EGFR, MET, PIK3CA, PTEN, BRAF, KRAS, HER2.")
    assert parsed.profile.tested == ()
    assert "MET amplification" in parsed.assayed_but_unreported
    assert "PI3K pathway activation (PIK3CA mutation, PTEN loss)" in parsed.assayed_but_unreported
    for r in parsed.readings:
        assert r.status == STATUS_NOT_ASSESSED


def test_a_panel_listing_ranks_nothing() -> None:
    out = triage_from_report("Genes tested: EGFR, MET, PIK3CA, PTEN, BRAF, KRAS, HER2.")
    assert out["recognized"] is True
    assert out["triage"]["supplied"] is False
    assert "settles no mechanism" in out["triage"]["decision_summary"]


# --------------------------------------------------------------------------- #
# Ambiguous lines: positives spread, negatives do not
# --------------------------------------------------------------------------- #


def test_one_line_naming_two_markers_does_not_assign_a_negative_to_either() -> None:
    parsed = parse_report("EGFR T790M and MET amplification both negative.")
    for r in parsed.readings:
        if r.mechanism in ("EGFR T790M", "MET amplification"):
            assert r.status == STATUS_NOT_ASSESSED
    assert parsed.profile.tested == ()


def test_a_positive_on_a_multi_marker_line_is_applied_to_each_and_flagged() -> None:
    """Over-attributing a positive is the safe direction; the warning says so."""
    parsed = parse_report("EGFR T790M and C797S detected.")
    by_name = {r.mechanism: r.status for r in parsed.readings}
    assert by_name["EGFR T790M"] == STATUS_DETECTED
    assert by_name["EGFR C797S"] == STATUS_DETECTED
    assert any("several mechanisms" in w for w in parsed.warnings)


# --------------------------------------------------------------------------- #
# Transparency: nothing unread is dropped
# --------------------------------------------------------------------------- #


def test_unread_lines_are_preserved_rather_than_dropped() -> None:
    parsed = parse_report(
        "EGFR amplification observed at 12 copies.\n"
        "MET amplification: negative.\n"
    )
    assert any("EGFR amplification observed" in line for line in parsed.unread_lines)


def test_a_driver_line_is_understood_not_reported_as_unread() -> None:
    """The driver is carried as context; listing it as unread would bury the
    lines that really were not read."""
    parsed = parse_report(
        "EGFR exon 19 deletion detected.\nMET amplification: negative."
    )
    assert parsed.driver_mentions == ("exon 19 deletion",)
    assert parsed.unread_lines == ()


def test_metastasis_does_not_trigger_the_met_mechanism() -> None:
    parsed = parse_report("Brain metastasis present at diagnosis.")
    assert parsed.profile.tested == ()
    assert parsed.profile.detected == ()


# --------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------- #


def test_short_text_is_refused_and_ranks_nothing() -> None:
    parsed = parse_report("MET amp")
    assert parsed.recognized is False
    assert parsed.profile.tested == ()
    out = triage_from_report("MET amp")
    assert out["triage"]["supplied"] is False
    assert out["triage"]["decision_summary"] == "no molecular result was supplied, so nothing is ranked"


def test_unrelated_text_is_refused_with_a_reason() -> None:
    parsed = parse_report("The specimen was received on Tuesday and is being processed.")
    assert parsed.recognized is False
    assert "recognised" in parsed.refusal


def test_no_report_supplied_produces_six_gaps_and_no_ranking() -> None:
    parsed = parse_report("")
    assert parsed.recognized is False
    assert parsed.not_assessed == MAP_NAMES
    assert parsed.profile.tested == ()


# --------------------------------------------------------------------------- #
# Coherence with the resistance map
# --------------------------------------------------------------------------- #


def test_every_mechanism_in_the_map_has_a_spelling_in_the_parser() -> None:
    """The parser's vocabulary is tied to the map, not maintained beside it."""
    assert set(ALIASES) == set(MAP_NAMES)


def test_every_reading_names_a_mechanism_from_the_map() -> None:
    parsed = parse_report("MET amplification detected. C797S not detected.")
    assert {r.mechanism for r in parsed.readings} == set(MAP_NAMES)


def test_detected_is_always_a_subset_of_tested() -> None:
    parsed = parse_report(
        "MET amplification detected. C797S not detected. T790M not tested."
    )
    assert set(parsed.detected) <= set(parsed.profile.tested)


# --------------------------------------------------------------------------- #
# End to end: the profile the triage actually receives
# --------------------------------------------------------------------------- #


def test_triage_reads_the_parsed_profile_as_gaps_not_negatives() -> None:
    out = triage_from_report(
        "Post-osimertinib progression.\n"
        "EGFR exon 19 deletion.\n"
        "MET amplification detected.\n"
        "T790M not detected.\n"
        "C797S: not tested."
    )
    actions = {a["mechanism"]: a["status"] for a in out["triage"]["actions"]}
    assert actions["MET amplification"] == "detected"
    assert actions["EGFR T790M"] == "tested_negative"
    assert actions["EGFR C797S"] == "not_assessed"
    assert actions["histologic transformation to SCLC"] == "not_assessed"
    assert out["triage"]["profile_is_declared_example"] is False


def test_urgent_flags_come_from_the_supplied_context_not_the_text() -> None:
    out = triage_from_report(
        "MET amplification detected.",
        new_cns_symptoms=True,
        prior_lines=("third-generation EGFR TKI",),
        rapid_progression=True,
    )
    flags = {f["flag"] for f in out["triage"]["urgent_flags"]}
    assert "new CNS symptoms" in flags
    assert "rapid progression on a third-generation TKI" in flags


def test_convincing_text_does_not_imply_the_patient_context() -> None:
    """A report that mentions 'new CNS lesion' in prose must not raise the
    same-week imaging flag: that is a clinical assessment, not a phrase."""
    out = triage_from_report("MET amplification detected. New CNS lesion noted on MRI.")
    flags = {f["flag"] for f in out["triage"]["urgent_flags"]}
    assert "new CNS symptoms" not in flags


def test_the_audit_battery_passes() -> None:
    assert report_intake_audit() == []


def test_parsing_is_deterministic() -> None:
    text = "MET amplification detected.\nC797S: not tested."
    assert parse_report(text).readings == parse_report(text).readings


def test_the_supplied_profile_type_is_the_one_the_triage_takes() -> None:
    assert isinstance(parse_report("MET amplification detected.").profile, MolecularProfile)
