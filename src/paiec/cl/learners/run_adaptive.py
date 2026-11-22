"""Direction B: a run-level shift learned from the other benchmarks in ``labeled``.

LfHL treats benchmark levels as independent, ``beta_b ~ N(0, rho tau^2)``. Under
drift, the benchmarks of one run move together. This learner adds a shared
run shift:

    beta_b = mu + e_b,   e_b ~ N(0, rho tau^2),   mu ~ N(0, kappa^2)

For a target on benchmark b, every *other* benchmark b' in ``labeled`` sends a
Gaussian message about mu. LfHL's posterior of beta_b' is N(m, v) under the
prior N(0, s0) with s0 = rho tau^2, so its likelihood is N(m_l, 1/p_l) with
p_l = 1/v - 1/s0 and m_l = (m/v)/p_l, and integrating beta_b' out gives
N(mu; m_l, 1/p_l + s0). Benchmark b itself is left out, because its labels
already move beta_b. The target's posterior is then refitted with every start
shifted by the posterior mean of mu, and the posterior variance of mu is added
to the predictive variance. With kappa = 0, or no other benchmark in
``labeled``, the prediction is exactly LfHL's.

kappa is the continual part. If drift is shared, the level deviations of
consecutive benchmarks are correlated. After each observed benchmark the
learner computes its deviation d (logit of the pairs' accuracy minus the mean
start logit) and updates kappa^2 as a discounted mean of d_t * d_(t-1), with a
prior of ``kappa0`` worth ``prior_weight`` observations. The warm-up
benchmarks, in date order, give the first updates. It keeps five numbers, so
its memory class is ``parameters``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from paiec.groups import parse_tags
from paiec.pairs import choose_pairs
from paiec.pooled_offset import item_key, subject_key
from paiec.pooling import PoolPosterior
from paiec.schema import load_benchmark
from paiec.update import predictive

from ..contracts import TaskData
from .static import FrozenLfHL, model_state

ITEMS_PER_PAIR = 40


def level_message(posterior: PoolPosterior) -> tuple[float, float] | None:
    """(precision weight, weight * mean) of one benchmark's message about the run shift."""
    level = posterior.layout.level
    if level is None or not len(posterior.mean):
        return None
    m, v = float(posterior.mean[level]), float(posterior.covariance[level, level])
    s0 = posterior.prior.level_variance
    precision = 1.0 / v - 1.0 / s0
    if precision <= 1e-9:  # the benchmark's labels say nothing about its level yet
        return None
    mean = (m / v) / precision
    weight = 1.0 / (1.0 / precision + s0)
    return weight, weight * mean


def run_shift(messages: dict, target, kappa: float) -> tuple[float, float]:
    """Posterior mean and variance of the run shift for ``target``, leaving its own message out."""
    if kappa <= 0:
        return 0.0, 0.0
    weight = sum(w for b, (w, _) in messages.items() if b != target)
    weighted = sum(wm for b, (_, wm) in messages.items() if b != target)
    if weight == 0:
        return 0.0, 0.0
    precision = 1.0 / (kappa * kappa) + weight
    return weighted / precision, 1.0 / precision


@dataclass
class RunAdaptiveLfHL(FrozenLfHL):
    """Frozen LfHL plus a run shift estimated from the other benchmarks in ``labeled``."""

    memory: ClassVar[str] = "parameters"
    kappa: float | None = None  # fixed kappa; None learns it along the stream
    kappa0: float = 0.25
    prior_weight: float = 5.0
    forget: float = 0.95
    covariance_sum: float = field(default=0.0, init=False)
    covariance_weight: float = field(default=0.0, init=False)
    previous: float | None = field(default=None, init=False)
    updates: int = field(default=0, init=False)
    _run: dict = field(default_factory=dict, init=False, repr=False)

    # --- the run shift at prediction time ------------------------------------

    @property
    def current_kappa(self) -> float:
        if self.kappa is not None:
            return self.kappa
        variance = (self.prior_weight * self.kappa0 ** 2 + self.covariance_sum) / (
            self.prior_weight + self.covariance_weight)
        return math.sqrt(max(variance, 0.0))

    def _messages(self, labeled) -> dict:
        key = (id(labeled), len(labeled or ()))
        if self._run.get("key") != key:
            benchmarks = sorted({e.get("benchmark_id") for (_, e), _ in labeled or ()})
            messages = {}
            for benchmark in benchmarks:
                message = level_message(self.model._pool(benchmark, labeled))
                if message is not None:
                    messages[benchmark] = message
            self._run = {"key": key, "labeled": labeled, "messages": messages, "posteriors": {}}
        return self._run["messages"]

    def _shifted(self, benchmark, labeled, shift: float) -> PoolPosterior:
        posteriors = self._run["posteriors"]
        if benchmark not in posteriors:
            model = self.model
            examples = [(s, e, int(y)) for (s, e), y in labeled or () if e.get("benchmark_id") == benchmark]
            posteriors[benchmark] = PoolPosterior.fit(
                [model._logit(s, e) + shift for s, e, _ in examples],
                [subject_key(s) for s, _, _ in examples],
                [parse_tags(e.get("item_features", "")) for _, e, _ in examples],
                [item_key(e) for _, e, _ in examples],
                [y for _, _, y in examples],
                model._pool(benchmark, labeled).prior,
            )
        return posteriors[benchmark]

    def __call__(self, subject, item, labeled) -> float:
        benchmark = item.get("benchmark_id")
        shift, shift_variance = run_shift(self._messages(labeled), benchmark, self.current_kappa)
        if shift_variance == 0.0:
            return self.model(subject, item, labeled)
        posterior = self._shifted(benchmark, labeled, shift)
        columns, variance = posterior.columns(subject_key(subject), parse_tags(item.get("item_features", "")))
        mean = self.model._logit(subject, item) + shift + float(posterior.mean[columns].sum())
        variance += float(posterior.covariance[np.ix_(columns, columns)].sum()) + shift_variance
        question = item_key(item)
        if question in posterior.item_column:
            number = posterior.item_column[question]
            mean += float(posterior.item_mean[number])
            variance += float(posterior.item_variance[number])
        return float(predictive(mean, 0.0, variance))

    # --- learning kappa along the stream ---------------------------------------

    def deviation(self, data_root, benchmark: str) -> float | None:
        """Logit of the pairs' accuracy minus their mean start logit (first 20 pairs, as scored)."""
        pairs = choose_pairs(load_benchmark(data_root, benchmark), max_subjects=20)
        values = []
        for pair in pairs:
            accuracy = float(np.clip(pair.responses["label"].mean(), 0.02, 0.98))
            items = pair.item_ids[:ITEMS_PER_PAIR]
            start = np.mean([self.model._logit(pair.subject, pair.item(i)) for i in items])
            values.append(math.log(accuracy / (1 - accuracy)) - start)
        return float(np.mean(values)) if values else None

    def update(self, deviation: float | None) -> None:
        if deviation is None:
            return
        if self.previous is not None:
            self.covariance_sum = self.forget * self.covariance_sum + deviation * self.previous
            self.covariance_weight = self.forget * self.covariance_weight + 1.0
            self.updates += 1
        self.previous = deviation

    def start(self, warmup: TaskData) -> None:
        super().start(warmup)
        if self.kappa is None:
            from ..holdout import known_date, read_benchmark_meta

            dates = read_benchmark_meta(warmup.data_root, warmup.benchmarks)["release_date"]
            ordered = sorted((date, name) for name, date in dates.items() if known_date(date))
            for _, name in ordered:
                self.update(self.deviation(warmup.data_root, name))

    def observe(self, task: TaskData, history: TaskData | None) -> None:
        self._run = {}
        if self.kappa is None:
            for benchmark in task.benchmarks:
                self.update(self.deviation(task.data_root, benchmark))

    def state(self) -> dict:
        state = model_state(self.model)
        state["state_floats"] += 5
        return {**state, "kappa": self.current_kappa, "kappa_updates": self.updates,
                "last_deviation": self.previous if self.previous is not None else float("nan")}


__all__ = ["RunAdaptiveLfHL", "level_message", "run_shift"]
