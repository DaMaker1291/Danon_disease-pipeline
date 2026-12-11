"""
Evidence status: the honesty layer every study in this repository shares.

WHY THIS IS NOT IN ``cure.py`` ANY MORE
---------------------------------------
``EvidenceStatus`` used to be defined inside ``danon/cure.py`` -- the
ischemic-heart-disease cure roadmap. That was fine while the repository held
one study, and wrong once it held three: 61 tumour-twin modules imported their
central provenance type out of a cardiac module, so the oncology product could
not be read, moved or extracted without dragging the atherosclerosis roadmap
with it. The enum is not cardiac knowledge; it is the vocabulary for how well a
mechanism is supported, and it belongs to no study in particular.

It was historically re-exported from the cardiac cure module; that study now lives
under ``quarantine/cardio/`` and the active package imports the enum from here. New
code should import it from here.

WHAT THIS IS NOT
----------------
A tier is a statement about the *kind* of evidence behind a mechanism, not a
verdict on the code. A value of ``PROVEN_FAILED`` next to a parameter is a
refusal worth publishing, not a bug, and ``UNKNOWN`` is the honest answer for
anything this repository has not measured.
"""

from __future__ import annotations

from enum import Enum

__all__ = ["EvidenceStatus"]


class EvidenceStatus(str, Enum):
    """How well a mechanism is supported in HUMANS (not mice, not pigs)."""

    ESTABLISHED = "established"          # randomised trials, outcome benefit
    EMERGING_HUMAN = "emerging_human"    # early-phase human data, imaging endpoints
    ANIMAL_ONLY = "animal_only"          # works in mice/pigs, no human efficacy
    PROVEN_FAILED = "proven_failed"      # failed in adequately powered human trials
    UNKNOWN = "unknown"                  # no adequate evidence either way
