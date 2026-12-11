"""
The ischemic-heart-disease studies, kept out of the oncology product.

WHY THIS PACKAGE EXISTS
-----------------------
``danon`` began as a cardiac project and grew into a glioblastoma platform.
Three studies that answer cardiac questions were still sitting at the package
root, next to the tumour twin, and ``danon/__init__.py`` imported all of them
eagerly: ``import danon`` dragged the plaque twin and the atherosclerosis risk
model into every oncology run. The split is now a directory boundary rather
than a paragraph in the README.

WHAT IS IN HERE
---------------
``cure``        -- what reversing ischemic heart disease would require, staged
                   against the human trial record (GLAGOV, ASTEROID, CUPID 2b,
                   miR-199a toxicity).
``twin``        -- the atherosclerotic plaque twin: plaque regression and
                   embolization risk under a therapy.
``prevention``  -- who is about to have the cardiac event (risk prediction).
``multiagent``  -- the cardiovascular multi-agent deployment layer.

WHAT IS NOT IN HERE
-------------------
``danon.provenance`` -- ``EvidenceStatus`` is shared by all three studies and
has no organ. ``danon.physics`` and ``danon.swarm`` are generic fluid and
nanoparticle physics reused by the AAV vector-design study, so they stay at
the package root.

Nothing in this package is routed by the tumour-twin app, and ``import danon``
re-exports these names for backwards compatibility only: new code should
import ``quarantine.cardio.<module>`` explicitly.
"""
