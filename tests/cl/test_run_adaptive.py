"""Direction B: mixed runs, the run-shift messages, exact reduction to LfHL, and learning kappa."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from paiec.cl.contracts import TaskData
from paiec.cl.dataview import subset_view
from paiec.cl.evaluation import mixed_runs, score_mixed
from paiec.cl.final import score_pairs
from paiec.cl.learners import FrozenLfHL, RunAdaptiveLfHL
from paiec.cl.learners.run_adaptive import level_message, run_shift
from paiec.cl.metrics import pair_alc
from paiec.cl.protocol import run_stream
from paiec.cl.streams import Stream
from paiec.pairs import choose_pairs
from paiec.pooled_offset import PooledOffset
from paiec.pooling import PoolPosterior, PoolPrior
from paiec.schema import load_benchmark


def lfhl(level=0.0, share=0.8):
    """A PooledOffset with fixed parameters and no text prior (no fitting needed)."""
    return PooledOffset(level=level, tau=1.5, sigma=0.75, share=share, item_sigma=1.5)


def entry(subject, benchmark, question, label):
    return [[{"normalized_name": subject}, {"item_content": question, "item_features": "",
                                            "interactors": "", "benchmark_id": benchmark}], label]


def labeled_run(correct_other=True):
    """Target benchmark 't' with two own labels; benchmarks 'o1', 'o2' with eight labels each."""
    labels = [entry("a", "t", "q0", 1), entry("a", "t", "q1", 0)]
    for benchmark in ("o1", "o2"):
        for n in range(8):
            labels.append(entry(f"{benchmark}s{n % 2}", benchmark, f"{benchmark}q{n}", int(correct_other)))
    return labels


def adaptive(kappa):
    learner = RunAdaptiveLfHL(kappa=kappa)
    learner.model = lfhl()
    return learner


TARGET = ({"normalized_name": "a"}, {"item_content": "new", "item_features": "", "interactors": "",
                                     "benchmark_id": "t"})


def test_run_shift_leaves_the_target_out_and_shrinks_with_kappa():
    messages = {"t": (100.0, 500.0), "o1": (1.0, 2.0), "o2": (1.0, 2.0)}
    mean, variance = run_shift(messages, "t", kappa=1.0)
    assert math.isclose(mean, 4.0 / 3.0) and math.isclose(variance, 1.0 / 3.0)
    assert run_shift(messages, "t", kappa=0.0) == (0.0, 0.0)
    assert run_shift({"t": (1.0, 1.0)}, "t", kappa=1.0) == (0.0, 0.0)


def test_level_message_inverts_the_prior():
    prior = PoolPrior(1.5, 0.8, 0.75, 0.0)
    posterior = PoolPosterior.fit([0.0] * 8, ["s"] * 8, [{}] * 8, [f"q{n}" for n in range(8)], [1] * 8, prior)
    weight, weighted = level_message(posterior)
    m, v = posterior.mean[0], posterior.covariance[0, 0]
    precision = 1 / v - 1 / prior.level_variance
    assert math.isclose(weight, 1 / (1 / precision + prior.level_variance))
    assert math.isclose(weighted / weight, (m / v) / precision) and weighted > 0
    no_level = PoolPosterior.fit([0.0] * 8, ["s"] * 8, [{}] * 8, [f"q{n}" for n in range(8)], [1] * 8,
                                 PoolPrior(1.5, 0.0, 0.75, 0.0))
    assert level_message(no_level) is None


def test_kappa_zero_or_no_other_benchmark_is_exactly_lfhl():
    labeled = labeled_run()
    reference = lfhl()(*TARGET, labeled)
    assert adaptive(0.0)(*TARGET, labeled) == reference
    own_only = [e for e in labeled if e[0][1]["benchmark_id"] == "t"]
    assert adaptive(1.0)(*TARGET, own_only) == lfhl()(*TARGET, own_only)
    assert adaptive(1.0)(*TARGET, []) == lfhl()(*TARGET, [])


def test_other_benchmarks_move_the_target_in_their_direction():
    up = adaptive(1.0)(*TARGET, labeled_run(correct_other=True))
    down = adaptive(1.0)(*TARGET, labeled_run(correct_other=False))
    reference = lfhl()(*TARGET, labeled_run())
    assert down < reference < up
    assert adaptive(0.3)(*TARGET, labeled_run(True)) < up  # a smaller kappa trusts the run less


def test_kappa_follows_the_correlation_of_consecutive_deviations():
    shared, alternating = RunAdaptiveLfHL(prior_weight=1.0), RunAdaptiveLfHL(prior_weight=1.0)
    for value in [0.8, 0.9, 0.7, 0.85, 0.8, 0.9]:
        shared.update(value)
    for value in [0.8, -0.8, 0.8, -0.8, 0.8, -0.8]:
        alternating.update(value)
    assert shared.current_kappa > 0.6 and alternating.current_kappa == 0.0
    assert shared.updates == 5 and RunAdaptiveLfHL(kappa=0.4).current_kappa == 0.4


def test_mixed_runs_take_the_jth_pool_of_every_benchmark(dev_setup):
    pairs = {b: choose_pairs(load_benchmark(dev_setup.view.data, b), max_subjects=20) for b in ("d0", "d1")}
    runs = mixed_runs(pairs, 1)
    assert len(runs) == 2 and all(len(run) == 2 for run in runs)
    assert [{pool[0].benchmark for pool in run} for run in runs] == [{"d0", "d1"}] * 2


def test_mixed_scores_equal_separate_scores_for_lfhl(dev_setup):
    pairs = {b: choose_pairs(load_benchmark(dev_setup.view.data, b), max_subjects=20) for b in ("d0", "d1", "d2")}
    model = lfhl()
    separate = score_pairs(model, pairs, ["1", "2"])
    mixed = score_mixed(model, pairs, ["1", "2"])
    keys = ["benchmark", "subject_id", "budget", "pool"]
    merged = separate.merge(mixed, on=keys, suffixes=("_s", "_m"))
    assert len(merged) == len(separate) == len(mixed)
    assert np.allclose(merged["brier_s"], merged["brier_m"], atol=1e-12)


def test_protocol_run_size_changes_nothing_for_lfhl_and_adapts_for_b(dev_setup):
    stream = Stream("chronological", 0, ("d0", "d1"), ("d2", "d3", "d4", "d5"))
    frames = {}
    for run_size in (1, 2):
        learners = {"frozen": FrozenLfHL(fit=lambda root, b: lfhl()),
                    "adaptive": RunAdaptiveLfHL(fit=lambda root, b: lfhl(), kappa=1.0)}
        run_dir = run_stream(learners, dev_setup.view, stream, dev_setup.holdout, run_size=run_size,
                             out_dir=dev_setup.tmp / f"r{run_size}", log=lambda *_: None)
        frames[run_size] = pair_alc(pd.read_csv(run_dir / "pairs.csv", dtype={"pool": str, "subject_id": str}))
    one, two = frames[1], frames[2]
    assert np.allclose(one.xs("frozen", level="learner"), two.xs("frozen", level="learner"))
    assert np.allclose(one.xs("adaptive", level="learner"), one.xs("frozen", level="learner"))  # no other benchmark
    assert not np.allclose(two.xs("adaptive", level="learner"), two.xs("frozen", level="learner"))


def test_start_and_observe_learn_kappa_from_deviations(dev_setup):
    learner = RunAdaptiveLfHL(fit=lambda root, b: lfhl())
    warmup = ("d0", "d1", "d2")
    learner.start(TaskData(warmup, subset_view(dev_setup.view, warmup)))
    assert learner.updates == 2 and learner.previous is not None
    learner.observe(TaskData(("d3",), subset_view(dev_setup.view, ["d3"])), None)
    assert learner.updates == 3
    state = learner.state()
    assert state["kappa_updates"] == 3 and state["kappa"] >= 0 and state["state_floats"] >= 5
    pairs = choose_pairs(load_benchmark(dev_setup.view.data, "d3"), max_subjects=20)
    expected = np.mean([math.log(a / (1 - a)) for a in
                        (float(np.clip(p.responses["label"].mean(), 0.02, 0.98)) for p in pairs)])
    assert math.isclose(learner.previous, expected)


def test_fixed_kappa_never_reads_deviations(dev_setup):
    learner = RunAdaptiveLfHL(fit=lambda root, b: lfhl(), kappa=0.5)
    learner.start(TaskData(("d0",), subset_view(dev_setup.view, ["d0"])))
    learner.observe(TaskData(("d1",), subset_view(dev_setup.view, ["d1"])), None)
    assert learner.updates == 0 and learner.current_kappa == 0.5


@pytest.mark.parametrize("share", [0.0])
def test_without_a_shared_level_b_is_lfhl(share):
    learner = RunAdaptiveLfHL(kappa=1.0)
    learner.model = lfhl(share=share)
    assert learner(*TARGET, labeled_run()) == lfhl(share=share)(*TARGET, labeled_run())
