"""Bounded benchmark suites over public data.

``public_gbm`` is the only suite here: four adapters over the four public
glioblastoma modalities, each with a deterministic loader, a schema validator
and a recorded outcome. It is deliberately narrow -- one disease, four formats,
no new cancer type -- so a collaborator can check every number against their
own files instead of trusting the size of the repository.
"""

from danon.benchmarks.public_gbm import run_public_gbm_suite

__all__ = ["run_public_gbm_suite"]
