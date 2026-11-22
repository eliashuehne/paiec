"""Direction A: the Kalman bank, exact reduction to LfHL, and the drift moving budget-0 predictions."""

from __future__ import annotations

import math

import numpy as np

from paiec.cl.contracts import TaskData
from paiec.cl.dataview import subset_view
from paiec.cl.learners import DriftLfHL
from paiec.cl.learners.drift import KalmanBank
from paiec.cl.registry import build
from paiec.pooled_offset import PooledOffset


def lfhl():
    return PooledOffset(level=0.0, tau=1.5, sigma=0.75, share=0.8, item_sigma=1.5)


TARGET = ({"normalized_name": "a"}, {"item_content": "q", "item_features": "", "interactors": "",
                                     "benchmark_id": "t"})


def test_single_filter_is_the_textbook_kalman_update():
    bank = KalmanBank((0.1,), initial_variance=0.5)
    bank.update(2.0, noise=1.0)
    prior = 0.5 + 0.1
    gain = prior / (prior + 1.0)
    assert math.isclose(bank.means[0], gain * 2.0)
    assert math.isclose(bank.variances[0], (1 - gain) * prior)
    mean, variance = bank.predict()
    assert math.isclose(mean, gain * 2.0) and math.isclose(variance, (1 - gain) * prior + 0.1)


def test_bank_prefers_small_q_when_stable_and_large_q_after_a_shift():
    stable, shifted = KalmanBank(), KalmanBank()
    rng = np.random.default_rng(0)
    for t in range(40):
        stable.update(float(rng.normal(0.0, 0.3)), noise=0.09)
        shifted.update(float(rng.normal(0.0 if t < 20 else 1.5, 0.3)), noise=0.09)
    q = np.asarray(stable.q_grid)
    assert stable.weights @ q < shifted.weights @ q
    assert abs(stable.predict()[0]) < 0.3 and shifted.predict()[0] > 1.0


def test_without_updates_drift_is_exactly_lfhl():
    learner = DriftLfHL()
    learner.model, learner.bank = lfhl(), KalmanBank()
    assert learner.offset() == (0.0, 0.0)
    for labeled in ([], [[[{"normalized_name": "a"}, {**TARGET[1], "item_content": "q0"}], 1]]):
        assert learner(*TARGET, labeled) == lfhl()(*TARGET, labeled)


def test_tracked_drift_moves_budget_zero_predictions():
    learner = DriftLfHL()
    learner.model, learner.bank = lfhl(), KalmanBank()
    for _ in range(10):
        learner.bank.update(1.0, noise=0.2)
    level, _ = learner.offset()
    assert level > 0.8
    assert learner(*TARGET, []) > lfhl()(*TARGET, []) > 0.0  # budget 0: labeled is empty


def test_start_and_observe_feed_the_bank(dev_setup):
    learner = DriftLfHL(fit=lambda root, b: lfhl())
    warmup = ("d0", "d1", "d2")
    learner.start(TaskData(warmup, subset_view(dev_setup.view, warmup)))
    assert learner.bank.updates == 3 and learner.updates == 0  # kappa = 0: B's kappa is not learned
    learner.observe(TaskData(("d3",), subset_view(dev_setup.view, ["d3"])), None)
    assert learner.bank.updates == 4 and learner.last_pairs == 2
    assert math.isclose(learner.observation_noise(2), 0.8 * 2.25 + 0.2 * 2.25 / 2)
    state = learner.state()
    assert state["drift_updates"] == 4 and state["state_floats"] >= 5 + 3 * len(learner.q_grid)


def test_a_plus_b_learns_kappa_on_residuals(dev_setup):
    learner = build("drift_run_lfhl", fit=lambda root, b: lfhl())
    assert learner.kappa is None
    learner.start(TaskData(("d0", "d1"), subset_view(dev_setup.view, ["d0", "d1"])))
    learner.bank = KalmanBank()
    for _ in range(5):
        learner.bank.update(0.7, noise=0.1)
    level, _ = learner.offset()
    learner.previous = None
    learner.learn(1.0)
    assert math.isclose(learner.previous, 1.0 - level)
