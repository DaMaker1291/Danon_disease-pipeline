"""Contracts for the measurement model: noise exists, is reproducible, and is separable."""

from __future__ import annotations

import numpy as np
import pytest

from danon.observations import Assay, expected_vaf, observe_subclones


def _trajectory(n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    times = np.linspace(0.0, 150.0, n)
    burden = 0.2 + 0.1 * np.arange(n) / max(1, n - 1)
    return times, burden


def test_the_same_seed_reproduces_every_draw() -> None:
    times, burden = _trajectory()
    w = np.full(8, 1.0 / 8)
    a = observe_subclones(times, w, burden, seed=11)
    b = observe_subclones(times, w, burden, seed=11)
    assert [d["alt"] for d in a["draws"]] == [d["alt"] for d in b["draws"]]
    assert a["ground_truth_vaf"] == b["ground_truth_vaf"]


def test_a_different_seed_changes_the_observations_but_not_the_truth() -> None:
    times, burden = _trajectory()
    w = np.full(8, 1.0 / 8)
    a = observe_subclones(times, w, burden, seed=1)
    b = observe_subclones(times, w, burden, seed=2)
    assert [d["alt"] for d in a["draws"]] != [d["alt"] for d in b["draws"]]
    assert a["ground_truth_vaf"] == b["ground_truth_vaf"]


def test_deeper_sequencing_reduces_error_against_truth() -> None:
    times, burden = _trajectory()
    w = np.full(8, 1.0 / 8)
    quiet = dict(shedding_cv=0.0, dropout=0.0, jitter_days=0.0, purity=1.0,
                 normal_contamination=0.0)
    shallow = observe_subclones(times, w, burden, Assay(depth=50, **quiet), seed=3)
    deep = observe_subclones(times, w, burden, Assay(depth=5000, **quiet), seed=3)

    def error(rec: dict) -> float:
        obs = np.asarray([d["vaf_observed"] for d in rec["draws"]])
        tru = np.asarray(rec["ground_truth_vaf"])
        return float(np.mean(np.abs(obs - tru)))

    assert error(deep) < error(shallow)


def test_purity_attenuates_every_variant_fraction() -> None:
    times, burden = _trajectory()
    w = np.full(8, 1.0 / 8)
    clean = observe_subclones(times, w, burden, Assay(purity=1.0, normal_contamination=0.0), seed=4)
    impure = observe_subclones(times, w, burden, Assay(purity=0.5, normal_contamination=0.2), seed=4)
    clean_mean = float(np.mean([np.mean(d["vaf_true"]) for d in clean["draws"]]))
    impure_mean = float(np.mean([np.mean(d["vaf_true"]) for d in impure["draws"]]))
    assert impure_mean < clean_mean
    assert expected_vaf(0.5, Assay(purity=0.5, normal_contamination=0.2)) == pytest.approx(0.2)


def test_full_dropout_removes_every_draw_and_is_counted() -> None:
    times, burden = _trajectory()
    rec = observe_subclones(times, np.full(4, 0.25), burden, Assay(dropout=1.0), seed=5)
    assert rec["n_missing"] == rec["n_draws"]
    assert rec["missing_fraction"] == 1.0
    assert all(d["missing"] for d in rec["draws"])


def test_observations_stay_inside_the_unit_interval() -> None:
    times, burden = _trajectory(12)
    rec = observe_subclones(times, np.full(50, 1.0 / 50), burden, seed=6)
    for d in rec["draws"]:
        assert all(0.0 <= v <= 1.0 for v in d["vaf_observed"])
    for row in rec["ground_truth_vaf"]:
        assert all(0.0 <= v <= 1.0 for v in row)
    assert rec["evidence_kind"] == "synthetic_assay"
    assert rec["clinical_benefit"] == "UNKNOWN"


def test_weights_are_normalised_and_validated() -> None:
    times, burden = _trajectory()
    rec = observe_subclones(times, [2.0, 2.0], burden, seed=7)
    assert rec["n_subclones"] == 2
    expected = 0.5 * burden[0] * rec["assay"]["tumour_content"]
    assert np.allclose(rec["ground_truth_vaf"][0], [expected] * 2)
    with pytest.raises(ValueError):
        observe_subclones([0.0, 30.0], [0.0, 0.0], [0.2, 0.3], seed=1)
    # A single clone across two draws is legitimate; mismatched trajectories are not.
    single = observe_subclones([0.0, 30.0], [1.0], [0.2, 0.3], seed=1)
    assert single["n_subclones"] == 1
    with pytest.raises(ValueError):
        observe_subclones([0.0], [1.0, 2.0], [0.2, 0.3], seed=1)
