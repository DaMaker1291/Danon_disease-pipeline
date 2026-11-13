"""
What a sequencing assay would report, versus what the simulator knows is true.

The stochastic engine produces exact counts of S, R1 and R2 cells. A ctDNA draw does
not: it observes a finite number of reads, from a sample containing normal cells, at a
time that is not the scheduled time, and sometimes not at all. Those are separate
biases and they do not commute:

  * purity and normal-cell contamination ATTENUATE every variant fraction by a common
    factor, so raw VAFs understate cellular prevalence even though they preserve
    ratios between clones;
  * sequencing depth adds binomial noise with standard deviation sqrt(p(1-p)/depth),
    so it hurts RARE clones far more than common ones;
  * shedding variability changes the effective depth, so noise is largest on exactly
    the draws where least material was shed;
  * dropout removes draws, and it is not missing-at-random with respect to burden.

Ground truth is returned in a separate key, never merged into ``draws``. Anything that
consumes this module has to choose explicitly whether it is looking at truth or at
observations -- that is the point. A pipeline trained on ``vaf_true`` and scored on
``vaf_observed`` is measuring the assay, and it should be impossible to do that by
accident.

This is a SIMPLIFIED measurement model, not a validated assay simulator: no fragment
lengths, no allele-specific capture bias, no copy-number adjustment, no germline
filtering. It exists so the pipeline is exercised against something that is not the
exact truth it was generated from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

__all__ = ["Assay", "expected_vaf", "observe_subclones"]


@dataclass(frozen=True)
class Assay:
    """Assay and sample parameters. Defaults are plausible, not measured."""

    depth: int = 500
    #: Fraction of cells in the sample that are tumour cells.
    purity: float = 0.70
    #: Fraction of reads attributable to normal-cell DNA contamination.
    normal_contamination: float = 0.10
    #: Log-normal CV on effective depth, i.e. ctDNA shedding variability.
    shedding_cv: float = 0.35
    #: Probability a scheduled draw is missed entirely.
    dropout: float = 0.05
    #: Standard deviation, in days, of the realised sampling time.
    jitter_days: float = 3.0
    #: Alternate reads below this are treated as not detected.
    detection_limit: int = 2

    def tumour_content(self) -> float:
        """Fraction of reads that come from tumour cells."""
        return max(0.0, float(self.purity) * (1.0 - float(self.normal_contamination)))

    def as_dict(self) -> Dict[str, float]:
        return {
            "depth": float(self.depth),
            "purity": float(self.purity),
            "normal_contamination": float(self.normal_contamination),
            "shedding_cv": float(self.shedding_cv),
            "dropout": float(self.dropout),
            "jitter_days": float(self.jitter_days),
            "detection_limit": float(self.detection_limit),
            "tumour_content": self.tumour_content(),
        }


def expected_vaf(true_cellular_fraction: float, assay: Assay) -> float:
    """Noise-free VAF the assay would report for a given cellular fraction.

    Attenuation only: no error is added here, so this is the ceiling a perfect assay
    with this purity could reach. It is deliberately separate from the sampling step.
    """
    return float(np.clip(float(true_cellular_fraction) * assay.tumour_content(), 0.0, 1.0))


def observe_subclones(
    times: Sequence[float],
    weights: Sequence[float],
    burden_fractions: Sequence[float],
    assay: Optional[Assay] = None,
    seed: int = 0,
) -> Dict[str, object]:
    """Simulate ctDNA draws over a trajectory and return truth and observations apart.

    ``weights`` are the sub-clone fractions of the tumour (they sum to one) and
    ``burden_fractions`` is total tumour burden as a fraction of carrying capacity at
    each time. Their product is the cellular fraction of each sub-clone, which the
    assay attenuates and samples.

    Returns a record with ``draws`` (what an analyst would see: day, depth, alternate
    counts, observed VAF, a missing flag and a detection flag) and ``ground_truth_vaf``
    (what the simulator knows). The two are never the same object.
    """
    assay = assay or Assay()
    t = np.asarray(times, float)
    b = np.asarray(burden_fractions, float)
    if t.shape != b.shape:
        raise ValueError(f"times and burden_fractions differ in length: {t.shape} vs {b.shape}")
    if len(t) == 0:
        raise ValueError("at least one draw is required")
    w = np.asarray(weights, float)
    if w.ndim != 1 or not np.all(np.isfinite(w)):
        raise ValueError("weights must be a finite 1-D sequence")
    if float(w.min()) < 0.0:
        raise ValueError("weights must be non-negative")
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError("weights must not sum to zero")
    w = w / total

    rng = np.random.default_rng(seed)
    draws: List[Dict[str, object]] = []
    truth: List[List[float]] = []
    missing = 0
    for day, burden in zip(t, b):
        cellular = np.clip(w * max(0.0, float(burden)), 0.0, 1.0)
        true_vaf = np.clip(cellular * assay.tumour_content(), 0.0, 1.0)
        truth.append(true_vaf.tolist())

        depth = int(max(1, round(assay.depth * float(np.exp(rng.normal(0.0, assay.shedding_cv))))))
        alt = rng.binomial(depth, true_vaf)
        observed = alt / depth
        is_missing = bool(rng.random() < assay.dropout)
        missing += int(is_missing)
        draws.append(
            {
                "day": float(day) + float(rng.normal(0.0, assay.jitter_days)),
                "depth": depth,
                "alt": [int(a) for a in alt],
                "vaf_observed": observed.tolist(),
                "vaf_true": true_vaf.tolist(),
                "missing": is_missing,
                "detected": (alt >= assay.detection_limit).tolist(),
            }
        )

    return {
        "evidence_kind": "synthetic_assay",
        "truth_kind": "simulator_cell_counts",
        "clinical_benefit": "UNKNOWN",
        "assay": assay.as_dict(),
        "n_subclones": int(w.size),
        "n_draws": len(draws),
        "n_missing": int(missing),
        "missing_fraction": float(missing / len(draws)),
        "draws": draws,
        "ground_truth_vaf": truth,
        "note": (
            "observations carry binomial sampling noise, purity attenuation, shedding "
            "variability, timing jitter and dropout; ground_truth_vaf carries none. "
            "Score against truth, fit on observations, never the reverse"
        ),
    }
