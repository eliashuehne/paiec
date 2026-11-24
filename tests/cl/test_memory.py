"""Direction C and scenario S2: the memory, informed priors, the budget, and the S2 protocol."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from paiec.cl.contracts import TaskData
from paiec.cl.dataview import build_view, subset_view
from paiec.cl.holdout import Holdout
from paiec.cl.learners import FrozenLfHL, MemoryLfHL
from paiec.cl.learners.drift import KalmanBank
from paiec.cl.learners.memory import BenchmarkMemory, compress, informed_prior, keep_top, remember
from paiec.cl.metrics import pair_alc
from paiec.cl.s2 import build_s2_view, load_s2_view, memory_effects, run_s2_stream, s2_split
from paiec.cl.streams import Stream
from paiec.pooled_offset import PooledOffset
from paiec.pooling import PoolPrior
from paiec.schema import load_benchmark

from conftest import ITEMS, REVISION, write_benchmark

EASY = set(ITEMS[:30])


def lfhl():
    return PooledOffset(level=0.0, tau=1.5, sigma=0.75, share=0.8, item_sigma=1.5)


@pytest.fixture
def s2_setup(tmp_path):
    """Five benchmarks; three old systems (2023) and one new system (2025) each; 30 easy questions."""
    data = tmp_path / "payload" / "data"
    names = [f"b{n}" for n in range(5)]
    for n, name in enumerate(names):
        subjects = [f"{name}old{k}" for k in range(3)] + [f"{name}new"]
        write_benchmark(data, name, subjects, n, f"{2020 + n}-01",
                        subject_dates=["2023-01-01"] * 3 + ["2025-01-01"], easy=EASY)
    (data / "manifest.json").write_text(json.dumps({"revision": REVISION}))
    holdout = Holdout(
        version="cl_holdout_v1", data_revision=REVISION, rule={}, benchmark_cutoff="2026-01-01",
        sealed_benchmarks=[], development_benchmarks=names, undated_benchmarks=[],
        subject_cutoff="2026-01-01", sealed_subjects={}, groups_sha256="g",
    )
    holdout.sha256 = holdout.content_hash()
    view = build_view(holdout, data, tmp_path / "view")
    old, split = build_s2_view(view, holdout, tmp_path / "s2", fraction=0.2)
    return dict(view=view, old=old, split=split, holdout=holdout, names=names, tmp=tmp_path)


def test_remember_keeps_level_and_question_shifts():
    prior = PoolPrior(1.5, 0.8, 0.75, 1.5)
    items = [f"q{n}" for n in range(4)] * 3
    labels = [1, 1, 0, 0] * 3
    memory = remember([0.0] * 12, ["a"] * 4 + ["b"] * 4 + ["c"] * 4, [{}] * 12, items, labels, prior)
    assert memory.questions["q0"][0] > 0 > memory.questions["q2"][0]
    assert memory.level_variance < prior.level_variance and memory.floats == 2 + 2 * 4


def test_informed_prior_sets_level_variance_and_keeps_own_variance():
    prior = PoolPrior(1.5, 0.8, 0.75, 1.5)
    informed = informed_prior(prior, 0.1)
    assert math.isclose(informed.level_variance, 0.1) and math.isclose(informed.own_variance, prior.own_variance)
    no_level = PoolPrior(1.5, 0.0, 0.75, 1.5)
    assert informed_prior(no_level, 0.1) == no_level


def _memory_learner(**options):
    learner = MemoryLfHL(**options)
    learner.model, learner.bank = lfhl(), KalmanBank()
    return learner


def test_empty_memory_is_exactly_a_plus_b(s2_setup):
    learner = _memory_learner()
    subject = {"normalized_name": "x"}
    item = {"item_content": "b0 question i000", "item_features": "", "interactors": "", "benchmark_id": "b0"}
    assert learner(subject, item, []) == lfhl()(subject, item, [])


def test_memory_moves_easy_and_hard_questions_apart(s2_setup):
    learner = _memory_learner()
    learner.memorize(s2_setup["old"].data, "b0")
    assert "b0" in learner.store and learner.memory_floats == 2 + 2 * len(ITEMS) + math.ceil(len(ITEMS) / 32)
    tables = load_benchmark(s2_setup["view"].data, "b0")
    subject = {"normalized_name": "b0new"}

    def item(i):
        return {"item_content": tables.items.loc[i, "content"], "item_features": "", "interactors": "",
                "benchmark_id": "b0"}

    base = lfhl()(subject, item("i000"), [])
    assert learner(subject, item("i000"), []) > base > learner(subject, item("i099"), [])


def test_budget_evicts_the_oldest_benchmark_first(s2_setup):
    learner = _memory_learner(budget=2 * (2 + 2 * len(ITEMS) + math.ceil(len(ITEMS) / 32)))
    for name in ("b0", "b1", "b2"):
        learner.memorize(s2_setup["old"].data, name)
    assert list(learner.store) == ["b1", "b2"] and learner.evicted == 1
    assert learner.state()["memory_benchmarks"] == 2


def test_s2_split_and_old_view_hide_the_new_systems(s2_setup):
    split, old = s2_setup["split"], s2_setup["old"]
    assert split.sealed_subjects == {name: [f"{name}new"] for name in s2_setup["names"]}
    assert split.subject_cutoff == "2025-01-01"
    for name in s2_setup["names"]:
        assert f"{name}new" not in set(load_benchmark(old.data, name).responses["subject_id"])
        assert f"{name}new" in set(load_benchmark(s2_setup["view"].data, name).responses["subject_id"])
    reloaded, again = load_s2_view(s2_setup["tmp"] / "s2")
    assert again.sha256 == split.sha256 and reloaded.data == old.data


def test_s2_stream_phases_and_memory_gain(s2_setup):
    stream = Stream("chronological", 0, ("b0", "b1"), ("b2", "b3", "b4"))
    learners = {"frozen": FrozenLfHL(fit=lambda root, b: lfhl()),
                "memory": MemoryLfHL(fit=lambda root, b: lfhl())}
    run_dir = run_s2_stream(learners, s2_setup["view"], s2_setup["old"], s2_setup["split"], stream,
                            s2_setup["holdout"], pool_sizes=["1"], out_dir=s2_setup["tmp"] / "runs",
                            log=lambda *_: None)
    frame = pd.read_csv(run_dir / "pairs.csv", dtype={"pool": str, "subject_id": str})
    assert set(frame["phase"]) == {"before", "after", "end"}
    assert set(frame["subject_id"]) == {f"{n}new" for n in s2_setup["names"]}
    assert set(frame.loc[frame["phase"] == "before", "benchmark"]) == {"b2", "b3", "b4"}
    effects = memory_effects(pair_alc(frame)).set_index("learner")
    assert effects.loc["frozen", "gain"] == 0 and effects.loc["frozen", "bwt"] == 0
    assert effects.loc["memory", "gain"] < -0.05  # the memory knows which questions are easy
    assert abs(effects.loc["memory", "bwt"]) < 1e-9  # no budget: nothing is forgotten
    steps = pd.read_csv(run_dir / "steps.csv")
    assert steps.loc[steps["learner"] == "memory", "memory_benchmarks"].iloc[-1] == 5


def _toy(shifts, level=0.5):
    return BenchmarkMemory(level, 0.1, {f"q{n}": (m, 0.04) for n, m in enumerate(shifts)})


def test_compress_quantizes_shifts_and_costs_a_quarter_float_per_question():
    memory = _toy(np.linspace(-3, 2, 400))
    small = compress(memory)
    assert small.compressed and small.floats == 5 + 400 / 4 < memory.floats
    errors = [abs(small.questions[q][0] - memory.questions[q][0]) for q in memory.questions]
    assert max(errors) <= 5 / 255 / 2 + 1e-12
    assert all(v >= 0.04 for _, v in small.questions.values())
    assert compress(_toy([1.0, 1.0])).questions["q0"][0] == 1.0  # flat grid


def test_keep_top_keeps_the_largest_shifts():
    kept = keep_top(_toy([0.1, -2.0, 0.5, 1.0]), 2)
    assert set(kept.questions) == {"q1", "q3"}


def _store(learner, memories):
    for name, memory in memories.items():
        learner.store[name] = memory
        learner._enforce_budget()


def test_informative_eviction_drops_small_shifts_from_any_benchmark():
    learner = MemoryLfHL(budget=2 * 2 + 2 * 3, eviction="informative")
    _store(learner, {"old": _toy([3.0, 0.01, 2.0]), "new": _toy([0.02, 1.0, 0.03])})
    assert list(learner.store) == ["old", "new"] and learner.evicted == 0
    assert set(learner.store["old"].questions) == {"q0", "q2"} and set(learner.store["new"].questions) == {"q1"}
    assert learner.memory_floats <= learner.budget and learner.evicted_questions == 3


def test_spread_eviction_gives_each_benchmark_the_same_number_of_questions():
    learner = MemoryLfHL(budget=3 * 2 + 2 * 3, eviction="spread")
    _store(learner, {"a": _toy([3.0, 2.0, 1.0]), "b": _toy([0.1, 0.3, 0.2]), "c": _toy([5.0])})
    assert {name: list(m.questions) for name, m in learner.store.items()} == {
        "a": ["q0"], "b": ["q1"], "c": ["q0"]}
    assert learner.memory_floats <= learner.budget


def test_budget_falls_back_to_fifo_when_levels_alone_do_not_fit():
    for eviction in ("informative", "spread"):
        learner = MemoryLfHL(budget=5, eviction=eviction)
        _store(learner, {"a": _toy([1.0]), "b": _toy([2.0]), "c": _toy([3.0])})
        assert list(learner.store) == ["b", "c"] and learner.memory_questions == 0 and learner.evicted == 1


def test_unknown_eviction_raises():
    with pytest.raises(ValueError):
        MemoryLfHL(eviction="lru")


def test_compressed_learner_and_shared_fits(s2_setup):
    plain, small = _memory_learner(), _memory_learner(compress=True)
    plain.memorize(s2_setup["old"].data, "b0")
    small.memorize(s2_setup["old"].data, "b0")
    assert small.store["b0"].compressed and small.memory_floats == 5 + len(ITEMS) / 4 + math.ceil(len(ITEMS) / 32)
    assert plain.store["b0"].questions is not small.store["b0"].questions
    plain.store["b0"].questions.clear()  # trimming one learner's copy leaves the shared fit intact
    other = _memory_learner()
    other.memorize(s2_setup["old"].data, "b0")
    assert len(other.store["b0"].questions) == len(ITEMS)


def test_ids_cost_a_bitmap_or_an_index_list_whichever_is_smaller():
    memory = BenchmarkMemory(0.0, 0.1, {f"q{n}": (1.0, 0.04) for n in range(10)}, universe=3200)
    assert memory.id_floats(10) == 10 and memory.floats == 2 + 20 + 10  # 10 indices < 100-float bitmap
    big = BenchmarkMemory(0.0, 0.1, {f"q{n}": (1.0, 0.04) for n in range(500)}, universe=3200)
    assert big.floats == 2 + 1000 + 100 and compress(big).floats == 5 + 125 + 100
    assert keep_top(big, 3).floats == 2 + 6 + 3 and big.floats_with(3) == 2 + 6 + 3


def test_informative_eviction_counts_the_ids():
    learner = MemoryLfHL(budget=2 + 2 * 2 + 2, eviction="informative")
    _store(learner, {"a": BenchmarkMemory(0.0, 0.1, {"q0": (3.0, 0.0), "q1": (2.0, 0.0), "q2": (0.1, 0.0)},
                                          universe=1000)})
    assert list(learner.store["a"].questions) == ["q0", "q1"] and learner.memory_floats == 8


def test_memory_uses_each_systems_own_start(s2_setup):
    """A level fitted on one set of systems must not depend on which system is the reference."""
    class SubjectStart(PooledOffset):
        def _logit(self, subject, item):
            return 0.5 if subject.get("normalized_name", "").endswith("old0") else -0.5

    learner = MemoryLfHL()
    learner.model, learner.bank = SubjectStart(level=0.0, tau=1.5, sigma=0.75, share=0.8, item_sigma=1.5), KalmanBank()
    memory, _ = learner._fit_memory(s2_setup["old"].data, "b0")
    plain, _ = _memory_learner()._fit_memory(s2_setup["old"].data, "b0")
    # Own starts: -0.5 on 2 systems, +0.5 on 1 (mean -1/6), so the level moves up by about 1/6.
    # With one reference system (old0, +0.5) for every row it would move down by about 0.5.
    assert 0.05 < memory.level_mean - plain.level_mean < 0.3
