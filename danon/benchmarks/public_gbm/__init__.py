"""Public GBM multi-modal benchmark suite (bounded).

Four adapters over four public GBM data modalities:

  1. TCIA segmentation masks (UPENN-GBM / UCSF-PDGM NIfTI format)
  2. GLASS paired longitudinal VAF tables
  3. Spatial transcriptomic spot/cluster tables (Visium format)
  4. Public GBM drug-response dose-viability tables

Every adapter is offline, deterministic and fixture-backed. ``runner`` writes
the benchmark report; ``adapters`` holds the loaders and validators.
"""

from danon.benchmarks.public_gbm import adapters
from danon.benchmarks.public_gbm.runner import run_public_gbm_suite

__all__ = ["adapters", "run_public_gbm_suite"]
