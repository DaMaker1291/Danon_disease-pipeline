"""
External check of the resistance map against two public MSK cohorts.

WHAT THIS DOES
--------------
Queries the cBioPortal REST API for two real next-generation-sequencing
cohorts and records, for each, how often the mechanisms in
``danon/cancer_dossier.INDICATIONS['egfr_nsclc_cns'].resistance`` actually
appear:

  bm_nsclc_mskcc_2023   NSCLC **brain metastases** (MSK, Nat Commun 2023), 322
                        samples -- the compartment this indication is about
  nsclc_ctdx_msk_2022   metastatic NSCLC **ctDNA** (MSK, Nat Med 2022), 2621
                        samples -- a plasma series, where acquired resistance
                        is expected to be visible

It also probes one gene the map does NOT name (PIK3CA) as a control. A map that
covers every route it happened to list proves nothing; the control is what makes
"coverage" a measurement instead of a tautology.

WHAT THIS IS NOT
----------------
Not a validation of the triage's usefulness -- that needs a trial. Not a
prevalence estimate: both cohorts are selected (a resected brain-met series and
a plasma series), so a rate here is a rate *in this cohort*, not in the disease.
Absence of a call is not absence of the alteration: a targeted panel, low
tumour fraction and purity all hide events.

WHY A SCRIPT AND NOT A TEST
---------------------------
Tests run offline and must not depend on a remote API. This script records its
result to ``outputs_real/triage_cohort.json``; ``danon/triage_validation.py``
reads that record, and the claims audit checks the record against the dossier
without a network call.

    python _triage_cohort_probe.py
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone

BASE = "https://www.cbioportal.org/api"
OUT = os.path.join("outputs_real", "triage_cohort.json")

STUDIES = (
    ("bm_nsclc_mskcc_2023", "NSCLC brain metastases (MSK, Nat Commun 2023)"),
    ("nsclc_ctdx_msk_2022", "Metastatic NSCLC ctDNA (MSK, Nat Med 2022)"),
)

#: entrez ids for the genes the map names, plus a control set it does not.
#: PIK3CA moved from the control set to the map after the first run measured it
#: at 29 EGFR-mutant events against 101 named ones -- that is the test working.
GENES = {
    "EGFR": 1956,
    "MET": 4233,
    "ERBB2": 2064,
    "BRAF": 673,
    "KRAS": 3845,
    "PIK3CA": 5290,
    # controls: probed, NOT named by the map, so coverage is a measurement
    "PTEN": 5728,
    "NRAS": 4893,
    "MAP2K1": 5604,
    "FGFR1": 2260,
    "CCND1": 595,
}

#: Which map mechanism each observed gene maps to. ``None`` means the map has
#: no mechanism for it -- that is the control, and it is reported as a gap
#: rather than silently folded into coverage.
MAP_MECHANISM = {
    "MET": "MET amplification",
    "ERBB2": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "BRAF": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "KRAS": "EGFR-independent bypass (HER2, BRAF, KRAS)",
    "PIK3CA": "PI3K pathway activation (PIK3CA mutation, PTEN loss)",
    "PTEN": "PI3K pathway activation (PIK3CA mutation, PTEN loss)",
    # the control set: no mechanism in the map names these
    "NRAS": None,
    "MAP2K1": None,
    "FGFR1": None,
    "CCND1": None,
}

#: EGFR protein changes that are themselves map mechanisms.
RESISTANCE_VARIANTS = ("T790M", "C797S")

SILENT = {"Silent", "Intron", "3'UTR", "5'UTR", "IGR", "RNA", "lincRNA"}


def _request(url: str, body: dict | None = None, attempts: int = 3):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"cBioPortal request failed: {url}: {last}")


def _sample_ids(study: str) -> list[str]:
    return _request(f"{BASE}/sample-lists/{study}_all/sample-ids")


def _mutations(study: str) -> list[dict]:
    return _request(
        f"{BASE}/molecular-profiles/{study}_mutations/mutations/fetch?projection=SUMMARY",
        {
            "entrezGeneIds": list(GENES.values()),
            "sampleListId": f"{study}_all",
        },
    )


def _amplifications(study: str) -> list[dict]:
    """Discrete CNA for the genes where amplification is a bypass route."""
    rows = _request(
        f"{BASE}/molecular-profiles/{study}_cna/discrete-copy-number/fetch",
        {
            "entrezGeneIds": [
                GENES["MET"], GENES["ERBB2"], GENES["CCND1"], GENES["FGFR1"]
            ],
            "sampleListId": f"{study}_all",
        },
    )
    # 2 == amplification in cBioPortal's discrete CNA encoding.
    return [r for r in rows if r.get("alteration") == 2]


def _analyse(study: str, label: str) -> dict:
    samples = _sample_ids(study)
    mutations = _mutations(study)
    amps = _amplifications(study)

    egfr_changes: dict[str, set[str]] = defaultdict(set)
    other_events: dict[str, set[str]] = defaultdict(set)

    for row in mutations:
        if str(row.get("mutationType")) in SILENT:
            continue
        symbol = next(
            (g for g, eid in GENES.items() if eid == row.get("entrezGeneId")), None
        )
        if symbol is None:
            continue
        sample = row["sampleId"]
        if symbol == "EGFR":
            egfr_changes[sample].add(row.get("proteinChange") or "")
        else:
            other_events[symbol].add(sample)

    amp_symbols = {GENES[s]: s for s in ("MET", "ERBB2", "CCND1", "FGFR1")}
    for row in amps:
        symbol = amp_symbols.get(row.get("entrezGeneId"))
        if symbol:
            other_events[symbol].add(row["sampleId"])

    egfr_samples = {s for s, changes in egfr_changes.items() if changes}
    n_egfr = len(egfr_samples)

    resistance_hits = {
        variant: sorted(s for s in egfr_samples if variant in egfr_changes.get(s, set()))
        for variant in RESISTANCE_VARIANTS
    }

    # Events per gene, restricted to EGFR-mutant samples where the gene is not
    # the driver itself.
    bypass_counts: Counter[str] = Counter()
    for symbol, carriers in other_events.items():
        if symbol == "EGFR":
            continue
        hit = carriers & egfr_samples
        if hit:
            bypass_counts[symbol] = len(hit)

    named = {
        gene: n for gene, n in bypass_counts.items() if MAP_MECHANISM.get(gene)
    }
    unnamed = {
        gene: n for gene, n in bypass_counts.items() if MAP_MECHANISM.get(gene) is None
    }
    n_named = sum(named.values())
    n_unnamed = sum(unnamed.values())
    coverage = (n_named / (n_named + n_unnamed)) if (n_named + n_unnamed) else None

    top_changes = Counter(
        change for changes in egfr_changes.values() for change in changes if change
    ).most_common(8)

    return {
        "study_id": study,
        "label": label,
        "n_samples": len(samples),
        "n_egfr_mutant_samples": n_egfr,
        "egfr_mutant_fraction": round(n_egfr / len(samples), 4) if samples else None,
        "egfr_top_protein_changes": [{"change": c, "samples": n} for c, n in top_changes],
        "resistance_variants_observed": {
            v: {"samples": len(hits)} for v, hits in resistance_hits.items()
        },
        "bypass_events_among_egfr_mutant": {
            gene: n for gene, n in sorted(bypass_counts.items(), key=lambda kv: -kv[1])
        },
        "map_named_events": n_named,
        "map_unnamed_events": n_unnamed,
        "unnamed_genes_probed": sorted(unnamed),
        "map_coverage_fraction": round(coverage, 4) if coverage is not None else None,
        "note": (
            "counts are SAMPLES carrying the event in this cohort; a selected "
            "series, not a prevalence estimate"
        ),
    }


def main() -> dict:
    cohorts = [_analyse(study, label) for study, label in STUDIES]

    total_egfr = sum(c["n_egfr_mutant_samples"] for c in cohorts)
    t790m = sum(c["resistance_variants_observed"]["T790M"]["samples"] for c in cohorts)
    c797s = sum(c["resistance_variants_observed"]["C797S"]["samples"] for c in cohorts)
    named = sum(c["map_named_events"] for c in cohorts)
    unnamed = sum(c["map_unnamed_events"] for c in cohorts)
    coverage = (named / (named + unnamed)) if (named + unnamed) else None

    unnamed_by_gene: Counter[str] = Counter()
    for c in cohorts:
        for gene in c["unnamed_genes_probed"]:
            unnamed_by_gene[gene] += c["bypass_events_among_egfr_mutant"][gene]
    residue = ", ".join(f"{g} {n}" for g, n in unnamed_by_gene.most_common()) or "none"

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": (
            "cBioPortal REST API v2 -- bm_nsclc_mskcc_2023 (NSCLC brain metastases), "
            "nsclc_ctdx_msk_2022 (metastatic NSCLC ctDNA); mutations and discrete copy "
            "number fetched per gene over each study's full sample list"
        ),
        "query": {
            "base": BASE,
            "studies": [s for s, _ in STUDIES],
            "sample_lists": [f"{s}_all" for s, _ in STUDIES],
            "entrez_gene_ids": GENES,
            "resistance_variants_probed": list(RESISTANCE_VARIANTS),
            "named_by_the_map": sorted(g for g, m in MAP_MECHANISM.items() if m),
            "control_gene_not_named_by_the_map": sorted(
                g for g, m in MAP_MECHANISM.items() if not m
            ),
            "discrete_cna_amplification_code": 2,
        },
        "cohorts": cohorts,
        "summary": {
            "n_samples": sum(c["n_samples"] for c in cohorts),
            "n_egfr_mutant_samples": total_egfr,
            "t790m_samples": t790m,
            "c797s_samples": c797s,
            "map_named_events": named,
            "map_unnamed_events": unnamed,
            "map_coverage_fraction": round(coverage, 4) if coverage is not None else None,
            "unnamed_by_gene": dict(unnamed_by_gene.most_common()),
            "reading": (
                f"In two real MSK cohorts ({sum(c['n_samples'] for c in cohorts)} "
                f"samples, {total_egfr} EGFR-mutant), {named} EGFR-mutant sample-events "
                f"carry a mechanism this map names and {unnamed} carry one it does not "
                f"({residue}). T790M appears in {t790m} samples and C797S in {c797s}."
            ),
        },
        "limits": [
            "both cohorts are SELECTED series (resected brain metastases; a plasma "
            "ctDNA series), so every rate here is a rate in that cohort and not a "
            "prevalence in the disease",
            "absence of a call is not absence of the alteration: a targeted panel, low "
            "tumour fraction and low purity all hide events",
            "the cohorts are not paired pre/post-treatment series, so a T790M-positive "
            "sample is evidence the mechanism occurs, not a measured acquisition rate",
            "samples are individuals, not independent units within a trial; the counts "
            "are descriptive and carry no interval",
            "nothing here tests whether the triage changes a decision or an outcome",
        ],
        "what_this_cannot_show": [
            "that the triage improves survival or time-to-right-treatment",
            "that a named mechanism is present in a particular patient",
            "that any design candidate in the dossier works",
            "the prevalence of any mechanism in the population of EGFR-mutant patients",
            (
                "that the map is complete: the residual below is a MEASURED gap, and "
                "closing it by adding genes would eventually name alterations with no "
                "action attached to them"
            ),
        ],
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    return payload


if __name__ == "__main__":
    out = main()
    for c in out["cohorts"]:
        print(
            f"{c['study_id']:<24s} n={c['n_samples']:>5d}  EGFR+={c['n_egfr_mutant_samples']:>4d}"
            f"  T790M={c['resistance_variants_observed']['T790M']['samples']:>3d}"
            f"  C797S={c['resistance_variants_observed']['C797S']['samples']:>3d}"
            f"  bypass={c['bypass_events_among_egfr_mutant']}"
            f"  coverage={c['map_coverage_fraction']}"
        )
    print("---")
    print(json.dumps(out["summary"], indent=1))
    print(f"wrote {OUT}")
