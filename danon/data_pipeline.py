"""
A real public-data pipeline: fetch, cache, record, and refuse to interpret.

WHY THIS EXISTS
---------------
``_triage_cohort_probe.py`` fetched two cBioPortal cohorts once, by hand, and
wrote one JSON. That was the right first step and it is not a pipeline: there is
no cache, so a second run needs the network again; the response bytes are not
digested, so a recorded number cannot be tied to the payload it came from; and
there is no offline mode, so the audit can only read the old record and trust
it. This module is the reusable version:

  * every request is keyed by a SHA-256 of its own URL and JSON body;
  * a successful response is cached on disk with its payload digest, its
    record count and the UTC time it was fetched;
  * ``offline=True`` replays the cache and raises :class:`CacheMiss` rather than
    returning an empty list -- an empty cohort and an absent cache are
    different facts, and collapsing them is how a "0 events" reading appears;
  * a network failure falls back to the cache **only if** a cache entry exists,
    and the fallback is recorded as such, so a replay cannot pass for a fetch;
  * every run writes a record naming each request, the source of each answer
    (``network``, ``cache``, ``cache_fallback``) and the payload digest.

WHAT IT MEASURES
----------------
For a declared gene panel and a declared set of map mechanisms, it counts the
samples carrying each event among EGFR-mutant samples, splits those counts into
events the map names and events it does not, and reports the fraction. That is
the same arithmetic ``_triage_cohort_probe.py`` ran; the point of moving it here
is that the arithmetic is now testable without network access, and replayable
from bytes whose digest is recorded.

WHAT IT REFUSES
---------------
It returns counts and coverage, and nothing else. There is no survival field, no
response field, no per-patient prediction and no prevalence estimate in the
output, because none of those follow from a cohort's variant calls. The record's
``what_this_cannot_show`` list is part of the payload, not documentation beside
it, so a caller that renders the numbers renders the refusals with them.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "BASE",
    "SILENT_MUTATION_TYPES",
    "AMPLIFICATION_CODE",
    "GenePanel",
    "DEFAULT_PANEL",
    "RequestSpec",
    "FetchRecord",
    "CacheMiss",
    "FileCache",
    "CbioPortalPipeline",
    "measure_from_records",
    "measure_study",
    "write_run_record",
    "what_a_cohort_count_cannot_show",
]

BASE = "https://www.cbioportal.org/api"

#: cBioPortal's discrete-CNA encoding for a high-level amplification.
AMPLIFICATION_CODE = 2

#: Mutation types that are not a protein-level event. A silent or intronic call
#: is not evidence that a bypass route is active, so it is dropped before counts.
SILENT_MUTATION_TYPES = frozenset(
    {"Silent", "Intron", "3'UTR", "5'UTR", "IGR", "RNA", "lincRNA"}
)


@dataclass(frozen=True)
class GenePanel:
    """A declared gene panel and which map mechanism each gene belongs to.

    ``map_mechanism[gene] is None`` is the control: a gene that is probed and
    deliberately NOT named by the resistance map. Without at least one control,
    "coverage" would be the fraction of the map's own genes that the map names,
    which is a tautology rather than a measurement.
    """

    label: str
    entrez: Dict[str, int]
    map_mechanism: Dict[str, Optional[str]]
    resistance_variants: Tuple[str, ...] = ("T790M", "C797S")
    amplification_genes: Tuple[str, ...] = ("MET", "ERBB2", "CCND1", "FGFR1")

    @property
    def named(self) -> Tuple[str, ...]:
        return tuple(sorted(g for g, m in self.map_mechanism.items() if m))

    @property
    def controls(self) -> Tuple[str, ...]:
        return tuple(sorted(g for g, m in self.map_mechanism.items() if not m))

    def symbol_for(self, entrez_id: Any) -> Optional[str]:
        for symbol, eid in self.entrez.items():
            if eid == entrez_id:
                return symbol
        return None


#: The panel and map the repository's EGFR-NSCLC triage is built on. Kept equal
#: to the probe's table by ``tests/test_data_pipeline.py``, so the pipeline and
#: the recorded artifact cannot drift apart.
DEFAULT_PANEL = GenePanel(
    label="EGFR-mutant NSCLC resistance map vs. cBioPortal MSK cohorts",
    entrez={
        "EGFR": 1956,
        "MET": 4233,
        "ERBB2": 2064,
        "BRAF": 673,
        "KRAS": 3845,
        "PIK3CA": 5290,
        "PTEN": 5728,
        "NRAS": 4893,
        "MAP2K1": 5604,
        "FGFR1": 2260,
        "CCND1": 595,
    },
    map_mechanism={
        "MET": "MET amplification",
        "ERBB2": "EGFR-independent bypass (HER2, BRAF, KRAS)",
        "BRAF": "EGFR-independent bypass (HER2, BRAF, KRAS)",
        "KRAS": "EGFR-independent bypass (HER2, BRAF, KRAS)",
        "PIK3CA": "PI3K pathway activation (PIK3CA mutation, PTEN loss)",
        "PTEN": "PI3K pathway activation (PIK3CA mutation, PTEN loss)",
        # probed, NOT named by the map: the control that makes coverage a measurement
        "NRAS": None,
        "MAP2K1": None,
        "FGFR1": None,
        "CCND1": None,
    },
)


def _digest(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class RequestSpec:
    """One request, identified by its own content rather than by a filename."""

    url: str
    body: Optional[Dict[str, Any]] = None

    @property
    def key(self) -> str:
        return _digest({"url": self.url, "body": self.body})


@dataclass(frozen=True)
class FetchRecord:
    """What one request produced, and where the bytes came from."""

    request_key: str
    url: str
    body: Optional[Dict[str, Any]]
    fetched_utc: str
    source: str
    payload_sha256: str
    n_records: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "request_key": self.request_key,
            "url": self.url,
            "body": self.body,
            "fetched_utc": self.fetched_utc,
            "source": self.source,
            "payload_sha256": self.payload_sha256,
            "n_records": self.n_records,
        }


class CacheMiss(RuntimeError):
    """A request was needed offline and no cached response exists for it.

    Deliberately an exception rather than an empty result: a cohort with zero
    samples and a cache that was never populated must not look the same.
    """


class FileCache:
    """A content-addressed response cache with a readable index."""

    def __init__(self, root: str):
        self.root = root
        self.index_path = os.path.join(root, "index.json")
        os.makedirs(root, exist_ok=True)

    def _read_index(self) -> Dict[str, Any]:
        try:
            with open(self.index_path, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}

    def _write_index(self, index: Dict[str, Any]) -> None:
        tmp = self.index_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(index, fh, indent=1, sort_keys=True)
        os.replace(tmp, self.index_path)

    def cache_path(self, key: str) -> str:
        return os.path.join(self.root, f"{key}.json")

    def get(self, spec: RequestSpec) -> Optional[List[Any]]:
        index = self._read_index()
        entry = index.get(spec.key)
        if not entry:
            return None
        try:
            with open(self.cache_path(spec.key), encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def put(
        self, spec: RequestSpec, payload: Sequence[Any], fetched_utc: Optional[str] = None
    ) -> FetchRecord:
        path = self.cache_path(spec.key)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        index = self._read_index()
        index[spec.key] = {
            "path": path,
            "url": spec.url,
            "body": spec.body,
            "fetched_utc": fetched_utc or _now(),
            "payload_sha256": _digest(payload),
            "n_records": len(payload),
        }
        self._write_index(index)
        entry = index[spec.key]
        return FetchRecord(
            request_key=spec.key,
            url=spec.url,
            body=spec.body,
            fetched_utc=entry["fetched_utc"],
            source="cache",
            payload_sha256=entry["payload_sha256"],
            n_records=entry["n_records"],
        )

    def entries(self) -> Dict[str, Any]:
        return self._read_index()


def _urllib_transport(spec: RequestSpec, timeout: float = 90.0, attempts: int = 3) -> List[Any]:
    """The default transport. Retries, then raises: it never returns []."""
    data = json.dumps(spec.body).encode() if spec.body is not None else None
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    last: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(spec.url, data=data, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, list):
                raise RuntimeError(f"expected a JSON list from {spec.url}")
            return payload
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"cBioPortal request failed: {spec.url}: {last}")


class CbioPortalPipeline:
    """Fetch through a cache, recording the provenance of every answer."""

    def __init__(
        self,
        cache_dir: str = os.path.join("data", "cbioportal_cache"),
        *,
        base: str = BASE,
        offline: bool = False,
        transport: Optional[Callable[[RequestSpec], List[Any]]] = None,
    ):
        self.base = base.rstrip("/")
        self.cache = FileCache(cache_dir)
        self.offline = offline
        self.transport = transport or _urllib_transport
        self.records: List[FetchRecord] = []

    def fetch(self, spec: RequestSpec) -> List[Any]:
        if self.offline:
            cached = self.cache.get(spec)
            if cached is None:
                raise CacheMiss(
                    f"offline and no cached response for {spec.url} "
                    f"(request key {spec.key[:12]}); run online once to populate "
                    "the cache rather than treating absence as an empty cohort"
                )
            self.records.append(
                FetchRecord(
                    request_key=spec.key,
                    url=spec.url,
                    body=spec.body,
                    fetched_utc=self.cache.entries().get(spec.key, {}).get("fetched_utc", ""),
                    source="cache",
                    payload_sha256=_digest(cached),
                    n_records=len(cached),
                )
            )
            return cached

        try:
            payload = self.transport(spec)
            record = self.cache.put(spec, payload)
            self.records.append(
                FetchRecord(
                    request_key=record.request_key,
                    url=record.url,
                    body=record.body,
                    fetched_utc=record.fetched_utc,
                    source="network",
                    payload_sha256=record.payload_sha256,
                    n_records=record.n_records,
                )
            )
            return payload
        except Exception as exc:
            cached = self.cache.get(spec)
            if cached is None:
                raise
            self.records.append(
                FetchRecord(
                    request_key=spec.key,
                    url=spec.url,
                    body=spec.body,
                    fetched_utc=self.cache.entries().get(spec.key, {}).get("fetched_utc", ""),
                    source="cache_fallback",
                    payload_sha256=_digest(cached),
                    n_records=len(cached),
                )
            )
            self.records.append(
                FetchRecord(
                    request_key=spec.key,
                    url=spec.url,
                    body=spec.body,
                    fetched_utc=_now(),
                    source=f"network_failed: {exc}",
                    payload_sha256="",
                    n_records=0,
                )
            )
            return cached

    # -- endpoints ---------------------------------------------------------- #

    def sample_ids(self, study: str) -> List[str]:
        return self.fetch(
            RequestSpec(f"{self.base}/sample-lists/{study}_all/sample-ids")
        )

    def mutations(self, study: str, panel: GenePanel) -> List[Dict[str, Any]]:
        return self.fetch(
            RequestSpec(
                f"{self.base}/molecular-profiles/{study}_mutations/mutations/fetch"
                "?projection=SUMMARY",
                {
                    "entrezGeneIds": sorted(set(panel.entrez.values())),
                    "sampleListId": f"{study}_all",
                },
            )
        )

    def amplifications(self, study: str, panel: GenePanel) -> List[Dict[str, Any]]:
        entrez = [panel.entrez[g] for g in panel.amplification_genes if g in panel.entrez]
        return self.fetch(
            RequestSpec(
                f"{self.base}/molecular-profiles/{study}_cna/discrete-copy-number/fetch",
                {"entrezGeneIds": entrez, "sampleListId": f"{study}_all"},
            )
        )


# --------------------------------------------------------------------------- #
# The measurement (pure, so it is testable without network access)
# --------------------------------------------------------------------------- #


def measure_from_records(
    samples: Sequence[str],
    mutation_rows: Sequence[Dict[str, Any]],
    amplification_rows: Sequence[Dict[str, Any]],
    panel: GenePanel = DEFAULT_PANEL,
    *,
    study_id: str = "unknown",
    label: str = "",
) -> Dict[str, Any]:
    """Count map-named and map-unnamed bypass events among EGFR-mutant samples.

    Returns counts and a coverage fraction, and nothing about outcome. The
    controls in the panel are reported as the residual, never folded into
    coverage: the residual is the evidence that the map was measured rather than
    restated.
    """
    module_rows = [r for r in amplification_rows if r.get("alteration") == AMPLIFICATION_CODE]

    egfr_changes: Dict[str, set] = defaultdict(set)
    other_events: Dict[str, set] = defaultdict(set)

    for row in mutation_rows:
        if str(row.get("mutationType")) in SILENT_MUTATION_TYPES:
            continue
        symbol = panel.symbol_for(row.get("entrezGeneId"))
        if symbol is None:
            continue
        sample = row["sampleId"]
        if symbol == "EGFR":
            egfr_changes[sample].add(row.get("proteinChange") or "")
        else:
            other_events[symbol].add(sample)

    amp_by_entrez = {
        panel.entrez[g]: g for g in panel.amplification_genes if g in panel.entrez
    }
    for row in module_rows:
        symbol = amp_by_entrez.get(row.get("entrezGeneId"))
        if symbol:
            other_events[symbol].add(row["sampleId"])

    egfr_samples = {s for s, changes in egfr_changes.items() if changes}
    resistance = {
        variant: sorted(s for s in egfr_samples if variant in egfr_changes.get(s, set()))
        for variant in panel.resistance_variants
    }

    bypass_counts: Counter = Counter()
    for symbol, carriers in other_events.items():
        if symbol == "EGFR":
            continue
        hit = carriers & egfr_samples
        if hit:
            bypass_counts[symbol] = len(hit)

    named = {g: n for g, n in bypass_counts.items() if panel.map_mechanism.get(g)}
    unnamed = {g: n for g, n in bypass_counts.items() if g in panel.map_mechanism and not panel.map_mechanism.get(g)}
    n_named = sum(named.values())
    n_unnamed = sum(unnamed.values())
    denominator = n_named + n_unnamed
    coverage = (n_named / denominator) if denominator else None

    top_changes = Counter(
        change for changes in egfr_changes.values() for change in changes if change
    ).most_common(8)

    return {
        "study_id": study_id,
        "label": label,
        "n_samples": len(samples),
        "n_egfr_mutant_samples": len(egfr_samples),
        "egfr_top_protein_changes": [
            {"change": change, "samples": n} for change, n in top_changes
        ],
        "resistance_variants_observed": {
            variant: {"samples": len(hits)} for variant, hits in resistance.items()
        },
        "bypass_events_among_egfr_mutant": dict(
            sorted(bypass_counts.items(), key=lambda kv: -kv[1])
        ),
        "map_named_events": n_named,
        "map_unnamed_events": n_unnamed,
        "unnamed_genes": sorted(unnamed),
        "map_coverage_fraction": round(coverage, 4) if coverage is not None else None,
        "note": (
            "counts are SAMPLES carrying the event in this cohort; a selected "
            "series, not a prevalence estimate"
        ),
    }


def measure_study(
    study: str,
    label: str,
    pipeline: CbioPortalPipeline,
    panel: GenePanel = DEFAULT_PANEL,
) -> Dict[str, Any]:
    """Fetch one study through the pipeline and measure it."""
    samples = pipeline.sample_ids(study)
    # Checked BEFORE the mutation and CNA fetches: an empty sample list is a
    # refusal, and spending two more requests to compute a denominator of zero
    # would make the refusal slower without making it more informative.
    if not samples:
        raise RuntimeError(
            f"{study} returned no sample ids from the API; refusing to report a "
            "cohort of zero as a measurement"
        )
    mutations = pipeline.mutations(study, panel)
    amplifications = pipeline.amplifications(study, panel)
    return measure_from_records(
        samples, mutations, amplifications, panel, study_id=study, label=label
    )


# --------------------------------------------------------------------------- #
# The run record
# --------------------------------------------------------------------------- #


def what_a_cohort_count_cannot_show() -> List[str]:
    return [
        "that a mechanism is present in a particular patient: a cohort count says "
        "nothing about one tumour",
        "the prevalence of any mechanism in the disease: every cohort read here is "
        "a selected series, so a rate is a rate in that cohort",
        "that absence of a call is absence of the alteration: a targeted panel, low "
        "tumour fraction and low purity all hide events",
        "that a named mechanism has an effective countermeasure: the map's "
        "countermeasure column is a mechanism class, not a result",
        "that the triage improves survival, time-to-right-treatment or any outcome: "
        "that requires a prospective study, and no count here is one",
    ]


def write_run_record(
    path: str,
    *,
    studies: Sequence[Tuple[str, str]],
    cohorts: Sequence[Dict[str, Any]],
    pipeline: CbioPortalPipeline,
    panel: GenePanel = DEFAULT_PANEL,
) -> Dict[str, Any]:
    """Write the provenance of a run: what was asked, what answered, from where."""
    total_named = sum(c["map_named_events"] for c in cohorts)
    total_unnamed = sum(c["map_unnamed_events"] for c in cohorts)
    denominator = total_named + total_unnamed

    unnamed_by_gene: Counter = Counter()
    for cohort in cohorts:
        for gene in cohort["unnamed_genes"]:
            unnamed_by_gene[gene] += cohort["bypass_events_among_egfr_mutant"].get(gene, 0)

    payload = {
        "generated_utc": _now(),
        "source": f"cBioPortal REST API v2 ({pipeline.base}); cached responses replayed by digest",
        "offline": pipeline.offline,
        "cache_dir": pipeline.cache.root,
        "panel": {
            "label": panel.label,
            "entrez_gene_ids": panel.entrez,
            "named_by_the_map": list(panel.named),
            "control_genes_not_named_by_the_map": list(panel.controls),
            "resistance_variants_probed": list(panel.resistance_variants),
            "amplification_genes": list(panel.amplification_genes),
            "discrete_cna_amplification_code": AMPLIFICATION_CODE,
        },
        "studies": [{"study_id": s, "label": l} for s, l in studies],
        "fetches": [r.as_dict() for r in pipeline.records],
        "cohorts": list(cohorts),
        "summary": {
            "n_samples": sum(c["n_samples"] for c in cohorts),
            "n_egfr_mutant_samples": sum(c["n_egfr_mutant_samples"] for c in cohorts),
            "map_named_events": total_named,
            "map_unnamed_events": total_unnamed,
            "map_coverage_fraction": (
                round(total_named / denominator, 4) if denominator else None
            ),
            "unnamed_by_gene": dict(unnamed_by_gene.most_common()),
        },
        "limits": [
            "every cohort read here is a SELECTED series, so each rate is a rate in "
            "that cohort and not a prevalence in the disease",
            "samples are individuals, not independent units within a trial; the "
            "counts are descriptive and carry no interval",
            "a cache replay is a replay: the record says which answers came from the "
            "network and which from bytes fetched earlier",
            "nothing here tests whether the triage changes a decision or an outcome",
        ],
        "what_this_cannot_show": what_a_cohort_count_cannot_show(),
    }

    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    return payload


def _main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m danon.data_pipeline [--offline] [--cache DIR] [--out PATH]``"""
    args = list(argv if argv is not None else [])
    offline = "--offline" in args
    cache_dir = os.path.join("data", "cbioportal_cache")
    out = os.path.join("outputs_real", "pipeline_run.json")
    for flag, target in (("--cache", "cache"), ("--out", "out")):
        if flag in args:
            index = args.index(flag)
            if index + 1 < len(args):
                value = args[index + 1]
                if target == "cache":
                    cache_dir = value
                else:
                    out = value

    studies = (
        ("bm_nsclc_mskcc_2023", "NSCLC brain metastases (MSK, Nat Commun 2023)"),
        ("nsclc_ctdx_msk_2022", "Metastatic NSCLC ctDNA (MSK, Nat Med 2022)"),
    )
    pipeline = CbioPortalPipeline(cache_dir, offline=offline)
    cohorts = [measure_study(study, label, pipeline) for study, label in studies]
    payload = write_run_record(out, studies=studies, cohorts=cohorts, pipeline=pipeline)

    for cohort in cohorts:
        print(
            f"{cohort['study_id']:<24s} n={cohort['n_samples']:>5d}"
            f"  EGFR+={cohort['n_egfr_mutant_samples']:>4d}"
            f"  named={cohort['map_named_events']:>4d}"
            f"  unnamed={cohort['map_unnamed_events']:>3d}"
            f"  coverage={cohort['map_coverage_fraction']}"
        )
    print(json.dumps(payload["summary"], indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    import sys

    raise SystemExit(_main(sys.argv[1:]))
