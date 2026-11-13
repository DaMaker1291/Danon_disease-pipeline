"""
Treatment exposure and specimen metadata: what the paired cohort does and does
not publish, and what can honestly be added to a forecast.

WHY THIS MODULE EXISTS
----------------------
``danon.evolution_forecast`` predicts a later specimen from an earlier one, and
until now it knew only what the mutation cache holds: allele fractions, depths
and gene names. Two covariates would plausibly move that prediction most --

  * **the interval** between the two draws, because a fraction has more time to
    move over a longer interval, and
  * **the treatment** the tumour was under, because temozolomide is mutagenic
    and a glioma under it is under selection that a treatment-naive one is not.

Neither is in the mutation cache. So ``_glass_clinical_probe.py`` read the
study's clinical attributes, digested every response, and recorded the result in
``outputs_real/glass_clinical_probe.json``. This module reads that record and
does the honest part: it says which of the two can be used, at what coverage,
and which cannot be used at all.

THE FINDING, RECORDED RATHER THAN WORKED AROUND
-----------------------------------------------
The study's 40 clinical attributes contain **no date, day or interval column**:
``interval_is_published`` is False. The interval between two draws is therefore
not a feature, and no amount of modelling recovers it -- that is a fact about
the release, and inventing an interval would be the invention this repository
spends most of its code refusing.

Exposure IS published, at SAMPLE level, which is rolled up to the patient using
the mutation cache's own specimen -> patient map. It is not randomised, it is
recorded per patient rather than per interval, and a patient-level "exposed"
derived from one specimen's annotation is weaker than a patient-level field
would have been. All three limits are returned with the data, not beside it.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = [
    "EXPOSURE_RECORD",
    "load_exposure_record",
    "patient_exposure",
    "attach_exposure",
    "sample_purity",
    "attach_purity",
    "exposure_census",
    "what_exposure_cannot_show",
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPOSURE_RECORD = os.path.join(ROOT, "outputs_real", "glass_clinical_probe.json")

#: Values the release uses for a yes/no clinical field.
_YES = {"yes", "y", "true", "1"}


def load_exposure_record(path: str = EXPOSURE_RECORD) -> Dict[str, Any]:
    """Read the recorded clinical probe. Raises if it is absent."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _as_bool(value: Optional[str]) -> Optional[bool]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text == "na":
        return None
    return text in _YES


def patient_exposure(
    record: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Dict[str, Optional[bool]]]:
    """Per-patient exposure flags, with missing values left missing.

    Missing is ``None``, never ``False``: a patient whose treatment was not
    published is not a patient who was untreated, and collapsing the two would
    put an untreated control arm into the data by accident.
    """
    if record is None:
        record = load_exposure_record()
    out: Dict[str, Dict[str, Optional[bool]]] = {}
    for patient_id, block in (record.get("patient_values") or {}).items():
        flags = {
            "tmz_exposed": _as_bool(block.get("TREATMENT_TMZ")),
            # IDH is published as a word ("Mutant" / "Wildtype"), so it needs
            # its own reading: passing it through the yes/no parser would turn
            # "Mutant" into False and invent a wild-type patient.
            "idh_mutant": _idh_from_status(block.get("IDH_STATUS")),
            "radiotherapy": _as_bool(block.get("TREATMENT_RADIOTHERAPY")),
        }
        if any(value is not None for value in flags.values()):
            out[str(patient_id)] = flags
    return out


def _idh_from_status(value: Optional[str]) -> Optional[bool]:
    """IDH status is published as a word, not a boolean.

    Only the two unambiguous readings are mapped; anything else (including a
    wild-type-looking string this module has not seen) stays missing rather than
    being guessed, because IDH status is the dominant molecular axis in glioma
    and a guessed value would silently become a covariate.
    """
    if value is None:
        return None
    text = str(value).strip().lower().replace(" ", "").replace("_", "")
    # The release writes "IDHmut" / "IDHwt". Both the compact and the long form
    # are accepted; anything else stays missing rather than being guessed.
    if text in {"idhmut", "idhmutant", "mut", "mutant", "mutated"}:
        return True
    if text in {"idhwt", "idhwildtype", "wt", "wildtype", "wild"}:
        return False
    return None


def attach_exposure(examples: Sequence[Any], record: Optional[Mapping[str, Any]] = None) -> List[Any]:
    """Copy the examples with their patient's exposure flags attached.

    ``dataclasses.replace`` keeps the example type (detection or change) and
    every measured field, so nothing about the mutation data changes here. A
    patient with no published exposure keeps ``None`` and is imputed at fit time
    from the TRAINING fold's mean -- never from its own row's outcome.
    """
    import dataclasses

    flags = patient_exposure(record)
    out: List[Any] = []
    for example in examples:
        block = flags.get(example.patient_id, {})
        out.append(
            dataclasses.replace(
                example,
                tmz_exposed=block.get("tmz_exposed"),
                idh_mutant=block.get("idh_mutant"),
            )
        )
    return out


def sample_purity(
    record: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Optional[float]]:
    """Tumour purity per specimen, with an unparseable value left as ``None``.

    Purity is the dilution factor behind every allele fraction, and the two
    draws of one patient are rarely equally pure. It is published for a little
    under half the specimens in this release, and a specimen without it stays
    missing -- an imputed purity would silently become a covariate.
    """
    if record is None:
        record = load_exposure_record()
    out: Dict[str, Optional[float]] = {}
    for sample_id, block in (record.get("sample_values") or {}).items():
        raw = block.get("PURITY")
        try:
            out[str(sample_id)] = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            out[str(sample_id)] = None
    return out


def attach_purity(
    examples: Sequence[Any], record: Optional[Mapping[str, Any]] = None
) -> List[Any]:
    """Copy each example with both specimens' measured purity attached.

    Both are attached so the record can report them, but only the PRIMARY value
    may enter a model: the later specimen's purity is not known when the
    forecast is made.
    """
    import dataclasses

    purity = sample_purity(record)
    return [
        dataclasses.replace(
            example,
            primary_purity=purity.get(getattr(example, "primary_sample_id", "")),
            recurrence_purity=purity.get(getattr(example, "recurrence_sample_id", "")),
        )
        for example in examples
    ]


def exposure_census(record: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """What the clinical side of the study publishes, and what it does not.

    The interval question is answered first and in the record's own words,
    because it is the covariate that would have mattered most and its absence is
    the reason this forecast cannot condition on time.
    """
    if record is None:
        record = load_exposure_record()
    cohort = record.get("cohort") or {}
    coverage = record.get("patient_coverage") or {}
    sample_coverage = record.get("sample_coverage") or {}
    merged: Dict[str, Any] = {}
    for name, block in {**coverage, **sample_coverage}.items():
        merged[name] = {
            "recorded_at": block.get("recorded_at"),
            "why": block.get("why"),
            "n_with_a_value": block.get("n_patients_with_a_value")
            or block.get("n_samples_with_a_value"),
            "share_of_cohort": block.get("share_of_cohort"),
        }
    return {
        "status": "recorded",
        "generated_utc": record.get("generated_utc"),
        "n_declared_attributes": record.get("n_declared_attributes"),
        "interval_is_published": bool(record.get("interval_is_published")),
        "interval_note": record.get("interval_note"),
        "date_like_attributes": record.get("date_like_attributes") or [],
        "cohort": cohort,
        "attribute_coverage": merged,
        "limits": list(record.get("limits") or []),
    }


def what_exposure_cannot_show() -> List[str]:
    return [
        "the interval between the two draws: the study publishes no date or day "
        "column, so a longer gap cannot be told apart from a shorter one",
        "that the exposure happened BETWEEN the two specimens: treatment is "
        "recorded per patient, and a patient exposed before the first draw is "
        "indistinguishable here from one exposed between the draws",
        "that exposure caused a change: treatment is not randomised, and the "
        "patients who received temozolomide differ in grade, age and survival "
        "from those who did not",
        "a per-interval dose: cycles and dose are recorded per specimen, and the "
        "roll-up to a patient takes the first non-missing value rather than a sum",
        "anything about a patient in this cohort applying to another patient",
    ]
