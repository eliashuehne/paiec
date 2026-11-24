"""Extension 2 of C: revisit policies and the multi-wave protocol."""

from __future__ import annotations

import json
import math
import uuid

import numpy as np
import pandas as pd
import pytest

from paiec.cl.dataview import build_view
from paiec.cl.holdout import Holdout
from paiec.cl.learners import FrozenLfHL, MemoryLfHL, PooledMemoryLfHL
from paiec.cl.learners.memory import Q_BANK, BenchmarkMemory, FitRows, bank_scores, combine, drift_moments, merge
from paiec.cl.metrics import pair_alc
from paiec.cl.registry import build_spec, parse_spec
from paiec.cl.streams import Stream
from paiec.cl.waves import build_wave_views, load_wave_views, run_wave_stream, wave_cuts
from paiec.pooled_offset import PooledOffset
from paiec.schema import load_benchmark

from conftest import ITEMS, REVISION, write_benchmark

D = pd.Timestamp
BEFORE, AFTER = set(ITEMS[:30]), set(ITEMS[30:60])  # easy questions for wave 0, then waves 1 and 2


def lfhl():
    return PooledOffset(level=0.0, tau=1.5, sigma=0.75, share=0.8, item_sigma=1.5)


def memory(shifts, level=(0.0, 0.1), universe=0):
    return BenchmarkMemory(level[0], level[1], dict(shifts), universe=universe)


# --- the update rules ------------------------------------------------------------


def test_combine_is_the_precision_weighted_mean():
    mean, variance = combine((0.0, 1.0), (2.0, 1.0))
    assert math.isclose(mean, 1.0) and math.isclose(variance, 0.5)
    mean, _ = combine((0.0, 1.0), (2.0, 3.0))
    assert math.isclose(mean, 0.5)


def test_merge_inflates_the_old_memory_and_keeps_both_sides():
    old = memory({"a": (1.0, 0.5), "b": (2.0, 0.5)}, level=(0.0, 0.2))
    new = memory({"a": (-1.0, 0.5), "c": (3.0, 0.5)}, level=(1.0, 0.2), universe=50)
    merged = merge(old, new, q=0.5, level_q=0.2)
    assert math.isclose(merged.questions["a"][0], -1.0 / 3.0)  # old has variance 1.0, new 0.5
    assert merged.questions["b"] == (2.0, 1.0) and merged.questions["c"] == (3.0, 0.5)
    assert math.isclose(merged.level_mean, 2 / 3) and merged.universe == 50  # old level variance 0.4, new 0.2
    assert merge(old, new).questions["a"] == (0.0, 0.25)  # q = 0: plain consolidation


def test_drift_moments_measure_change_beyond_noise():
    old = memory({"a": (0.0, 0.1), "b": (0.0, 0.1)}, level=(0.0, 0.1))
    new = memory({"a": (2.0, 0.1), "c": (5.0, 0.1)}, level=(0.0, 0.1))
    total, count, level = drift_moments(old, new)
    assert count == 1 and math.isclose(total, 4.0 - 0.2) and math.isclose(level, -0.2)


class Scripted(MemoryLfHL):
    """A memory learner whose fits are given by data root (no data needed)."""

    fits: dict = {}
    rows: dict = {}

    def _fingerprint(self):
        return "scripted"

    def _fit_memory(self, data_root, benchmark):
        return self.fits[data_root], self.rows.get(data_root)


def _revisit(policy, **options):
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    Scripted.fits = {first: memory({"a": (1.0, 0.1), "b": (1.0, 0.1)}),
                     second: memory({"a": (-1.0, 0.1), "b": (-1.0, 0.1)}, level=(0.5, 0.1))}
    learner = Scripted(revisit=policy, **options)
    learner.memorize(first, "x")
    learner.memorize(second, "x")
    return learner


def test_revisit_policies():
    assert _revisit("keep").store["x"].questions["a"] == (1.0, 0.1)
    assert _revisit("replace").store["x"].questions["a"] == (-1.0, 0.1)
    assert math.isclose(_revisit("consolidate").store["x"].questions["a"][0], 0.0, abs_tol=1e-12)
    learned = _revisit("decay")
    assert learned.revisits == 1 and math.isclose(learned.current_q[0], (100 * 0 + 2 * (4 - 0.2)) / 102)
    assert learned.store["x"].questions["a"][0] < -0.05  # the old memory counts for less
    fixed = _revisit("decay", decay_q=10.0)
    assert fixed.current_q == (10.0, 10.0) and fixed.store["x"].questions["a"][0] < -0.95
    with pytest.raises(ValueError):
        MemoryLfHL(revisit="forget")


def _rows(signs, repeats=20):
    """Labels: question k is answered correctly when signs[k] > 0, by ``repeats`` systems."""
    questions = [f"q{k}" for k in range(len(signs))] * repeats
    labels = np.array([float(signs[int(q[1:])] > 0) for q in questions])
    return FitRows(np.zeros(len(questions)), questions, labels)


def test_bank_scores_prefer_small_q_for_a_good_memory_and_large_q_for_a_stale_one():
    signs = [1, -1] * 10
    good = memory({f"q{k}": (2.0 * s, 0.05) for k, s in enumerate(signs)})
    stale = memory({f"q{k}": (-2.0 * s, 0.05) for k, s in enumerate(signs)})
    for old, best in ((good, 0.0), (stale, max(Q_BANK))):
        scores = bank_scores(old, _rows(signs), own_variance=0.1, item_variance=1.0)
        assert scores.shape == (len(Q_BANK), len(Q_BANK))
        assert Q_BANK[np.unravel_index(np.argmax(scores), scores.shape)[0]] == best


def test_bank_revisit_learns_to_trust_the_new_fit_when_the_old_memory_is_wrong():
    first, second = str(uuid.uuid4()), str(uuid.uuid4())
    signs = [1, -1] * 10
    Scripted.fits = {first: memory({f"q{k}": (-2.0 * s, 0.05) for k, s in enumerate(signs)}),
                     second: memory({f"q{k}": (2.0 * s, 0.05) for k, s in enumerate(signs)})}
    Scripted.rows = {second: _rows(signs)}
    learner = Scripted(revisit="bank")
    learner.model = lfhl()
    assert learner.current_q == (0.0, 0.0)
    learner.memorize(first, "x")
    learner.memorize(second, "x")
    assert learner.bank_updates == 1 and learner.current_q[0] == max(Q_BANK)
    assert learner.store["x"].questions["q0"][0] > 1.9  # almost all weight on the new fit
    Scripted.rows = {}


def test_specs_parse_flags_in_any_order():
    assert parse_spec("memory_lfhl@100:decay:compress:spread") == (
        "memory_lfhl", {"budget": 100, "revisit": "decay", "compress": True, "eviction": "spread"})
    assert parse_spec("memory_lfhl_all") == ("memory_lfhl_all", {})
    for bad in ("frozen_lfhl:keep", "memory_lfhl:keep:replace", "memory_lfhl@x", "memory_lfhl:nope"):
        with pytest.raises(ValueError):
            parse_spec(bad)
    learner = build_spec("memory_lfhl:consolidate", budget=50, fit=lfhl)
    assert learner.revisit == "consolidate" and learner.budget == 50
    assert isinstance(build_spec("memory_lfhl_all"), PooledMemoryLfHL) and PooledMemoryLfHL.memory == "all"


# --- the wave protocol -----------------------------------------------------------


def test_wave_cuts_split_tied_dates_cleanly():
    dates = [D("2022-01-01")] * 4 + [D("2023-01-01")] * 4 + [D("2024-01-01")] * 4
    assert wave_cuts(dates, (1 / 3, 2 / 3)) == [D("2023-01-01"), D("2024-01-01")]
    with pytest.raises(ValueError):
        wave_cuts([D("2022-01-01")] * 4, (1 / 3, 2 / 3))


@pytest.fixture
def wave_setup(tmp_path):
    """Four benchmarks; three systems in each wave (2022, 2023, 2024). From wave 1 on, other questions are easy."""
    data = tmp_path / "payload" / "data"
    names = [f"b{n}" for n in range(4)]
    for n, name in enumerate(names):
        subjects = [f"{name}w{w}s{k}" for w in range(3) for k in range(3)]
        dates = [f"{2022 + w}-01-01" for w in range(3) for _ in range(3)]
        write_benchmark(data, name, subjects, n, f"{2020 + n}-01", subject_dates=dates,
                        easy=lambda subject: BEFORE if "w0" in subject else AFTER)
    (data / "manifest.json").write_text(json.dumps({"revision": REVISION}))
    holdout = Holdout(
        version="cl_holdout_v1", data_revision=REVISION, rule={}, benchmark_cutoff="2026-01-01",
        sealed_benchmarks=[], development_benchmarks=names, undated_benchmarks=[],
        subject_cutoff="2026-01-01", sealed_subjects={}, groups_sha256="g",
    )
    holdout.sha256 = holdout.content_hash()
    view = build_view(holdout, data, tmp_path / "view")
    views, split = build_wave_views(view, holdout, tmp_path / "waves")
    return dict(view=view, views=views, split=split, holdout=holdout, names=names, tmp=tmp_path)


def test_wave_views_hold_the_right_systems(wave_setup):
    views, split = wave_setup["views"], wave_setup["split"]
    assert split.cuts == ["2023-01-01", "2024-01-01"] and sorted(views) == ["only1", "only2", "upto0", "upto1"]

    def systems(name):
        return set(load_benchmark(views[name].data, "b0").responses["subject_id"])

    assert systems("upto0") == {f"b0w0s{k}" for k in range(3)}
    assert systems("only1") == {f"b0w1s{k}" for k in range(3)}
    assert systems("upto1") == {f"b0w{w}s{k}" for w in (0, 1) for k in range(3)}
    reloaded, again = load_wave_views(wave_setup["tmp"] / "waves")
    assert again == split and sorted(reloaded) == sorted(views)


def test_wave_stream_scores_each_wave_before_observing_it(wave_setup):
    stream = Stream("chronological", 0, ("b0",), ("b1", "b2", "b3"))
    learners = {
        "frozen": FrozenLfHL(fit=lambda root, b: lfhl()),
        "keep": MemoryLfHL(fit=lambda root, b: lfhl(), revisit="keep"),
        "replace": MemoryLfHL(fit=lambda root, b: lfhl(), revisit="replace"),
        "consolidate": MemoryLfHL(fit=lambda root, b: lfhl(), revisit="consolidate"),
        "decay": MemoryLfHL(fit=lambda root, b: lfhl(), revisit="decay"),
        "bank": MemoryLfHL(fit=lambda root, b: lfhl(), revisit="bank"),
        "all": PooledMemoryLfHL(fit=lambda root, b: lfhl()),
    }
    run_dir = run_wave_stream(learners, wave_setup["view"], wave_setup["views"], wave_setup["split"], stream,
                              wave_setup["holdout"], pool_sizes=["1"], out_dir=wave_setup["tmp"] / "runs",
                              log=lambda *_: None)
    frame = pd.read_csv(run_dir / "pairs.csv", dtype={"pool": str, "subject_id": str})
    assert set(frame["phase"]) == {"wave1", "wave2"}
    assert all(f"w{w}" in s for s, w in zip(frame["subject_id"], frame["wave"]))
    alc = pair_alc(frame).groupby(["learner", "phase"]).mean()
    # Wave 1: every memory comes from wave 0, whose easy questions are now hard.
    assert alc["keep", "wave1"] == alc["replace", "wave1"] == alc["consolidate", "wave1"]
    # Wave 2: the questions are the same as in wave 1, so the newest memory is the best one.
    assert alc["replace", "wave2"] < alc["decay", "wave2"] < alc["consolidate", "wave2"] < alc["keep", "wave2"]
    assert alc["replace", "wave2"] < alc["frozen", "wave2"]
    assert alc["bank", "wave2"] < alc["decay", "wave2"]  # the labels show the old memory is wrong
    assert learners["bank"].current_q[0] > learners["decay"].current_q[0]
    assert learners["decay"].current_q[0] > 0.1 and learners["keep"].revisits == 8
