"""Direction C: a memory of each observed benchmark's level and question shifts (scenario S2).

On ``observe(b)`` the learner fits LfHL's posterior on the systems it can see
on b (the old systems in S2) and keeps, per benchmark,

* the benchmark level: mean and variance of beta_b;
* per question: the shift m_q (tag shifts + question shift) and its variance s_q.

When b comes back with new systems, the memory becomes an informed prior:
every start is shifted by beta_hat + m_q, the level's prior variance is the
remembered variance (through an equivalent ``PoolPrior``: tau'^2 = v + own
variance, share' = v / tau'^2, so no competition code changes), and s_q is
added to the predictive variance. Labels revealed in the run then move the
posterior from there. Benchmarks without memory fall back to A + B
(``DriftLfHL``), so on new benchmarks (S1) C is exactly A + B.

``budget`` caps the number of floats kept; the oldest benchmark is evicted
first. That makes forgetting a measured trade-off (memory class ``memory``).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from paiec.groups import parse_tags
from paiec.pooled_offset import item_key, subject_key
from paiec.pooling import PoolPosterior, PoolPrior
from paiec.schema import item_record, load_benchmark, subject_record
from paiec.update import predictive

from ..contracts import TaskData
from .drift import DriftLfHL


@dataclass
class BenchmarkMemory:
    """What is kept of one benchmark."""

    level_mean: float
    level_variance: float
    questions: dict  # item_key -> (shift mean, shift variance)

    @property
    def floats(self) -> int:
        return 2 + 2 * len(self.questions)


def remember(starts, subjects, tags, items, labels, prior: PoolPrior) -> BenchmarkMemory:
    """Fit LfHL's posterior on one benchmark's visible labels and keep its level and question shifts."""
    posterior = PoolPosterior.fit(starts, subjects, tags, items, labels, prior)
    level = posterior.layout.level
    if level is not None:
        level_mean, level_variance = float(posterior.mean[level]), float(posterior.covariance[level, level])
    else:  # no shared level: use the mean own shift
        own = posterior.mean[posterior.layout.own : posterior.layout.own + len(posterior.subject_column)]
        level_mean, level_variance = float(np.mean(own)) if len(own) else 0.0, prior.own_variance
    questions = {}
    first_tags = {}
    for question, tag in zip(items, tags):
        first_tags.setdefault(question, tag)
    for question, number in posterior.item_column.items():
        mean, variance = float(posterior.item_mean[number]), float(posterior.item_variance[number])
        if prior.sigma > 0:
            seen, _ = posterior.tags.target_columns(first_tags[question])
            columns = [posterior.layout.tags + column - 1 for column in seen]
            mean += float(posterior.mean[columns].sum())
            variance += float(posterior.covariance[np.ix_(columns, columns)].sum())
        questions[question] = (mean, variance)
    return BenchmarkMemory(level_mean, level_variance, questions)


def informed_prior(prior: PoolPrior, level_variance: float) -> PoolPrior:
    """A PoolPrior whose level variance is ``level_variance`` and whose own variance is unchanged."""
    if prior.share <= 0:
        return prior
    own = prior.own_variance
    total = level_variance + own
    return PoolPrior(float(np.sqrt(total)), float(level_variance / total), prior.sigma, prior.item_sigma)


@dataclass
class MemoryLfHL(DriftLfHL):
    """A + B, plus a memory of each observed benchmark used when it comes back (direction C)."""

    memory: ClassVar[str] = "memory"
    kappa: float | None = None
    budget: int | None = None  # floats kept; None = no limit
    max_subjects: int = 30
    max_questions: int = 3000
    store: OrderedDict = field(default_factory=OrderedDict, init=False, repr=False)
    evicted: int = field(default=0, init=False)
    _memory_run: dict = field(default_factory=dict, init=False, repr=False)

    # --- building the memory -------------------------------------------------

    def memorize(self, data_root, benchmark: str) -> None:
        tables = load_benchmark(data_root, benchmark)
        responses = tables.responses[tables.responses["subject_id"].isin(tables.subjects.index)]
        responses = responses.drop_duplicates(["subject_id", "item_id"])
        # The most active systems, then the questions they answered most (sparse benchmarks give
        # each system a different subset, so taking the first ids could leave no overlap).
        counts = responses["subject_id"].value_counts()
        subjects = sorted(counts.index[: self.max_subjects], key=str)
        responses = responses[responses["subject_id"].isin(subjects)]
        answered = responses["item_id"].value_counts(sort=False)
        questions = list(answered.sort_values(ascending=False, kind="stable").index[: self.max_questions])
        responses = responses[responses["item_id"].isin(questions)]
        subjects = sorted(responses["subject_id"].unique(), key=str)
        if responses.empty:
            return
        records = {s: subject_record(tables.subjects.loc[s]) for s in subjects}
        reference = records[subjects[0]]
        items = {i: item_record(tables.items.loc[i], benchmark) for i in questions}
        starts = {i: self.model._logit(reference, items[i]) for i in questions}
        model = self.model
        self.store[benchmark] = remember(
            [starts[i] for i in responses["item_id"]],
            [subject_key(records[s]) for s in responses["subject_id"]],
            [parse_tags(items[i]["item_features"]) for i in responses["item_id"]],
            [item_key(items[i]) for i in responses["item_id"]],
            responses["label"].to_numpy(dtype=float),
            # No tag columns: with many systems per question, the question shift absorbs tag effects,
            # and tag columns would make this fit (systems x questions rows) very slow.
            PoolPrior(model.tau, model.share, 0.0, model.item_sigma),
        )
        self.store.move_to_end(benchmark)
        self._enforce_budget()

    def _enforce_budget(self) -> None:
        if self.budget is None:
            return
        while len(self.store) > 1 and self.memory_floats > self.budget:
            self.store.popitem(last=False)
            self.evicted += 1

    @property
    def memory_floats(self) -> int:
        return sum(memory.floats for memory in self.store.values())

    def start(self, warmup: TaskData) -> None:
        super().start(warmup)
        for benchmark in self._date_order(warmup):
            self.memorize(warmup.data_root, benchmark)

    def _date_order(self, warmup: TaskData) -> list[str]:
        from ..holdout import known_date, read_benchmark_meta

        dates = read_benchmark_meta(warmup.data_root, warmup.benchmarks)["release_date"]
        undated = sorted(name for name, date in dates.items() if not known_date(date))
        dated = [name for _, name in sorted((d, n) for n, d in dates.items() if known_date(d))]
        return undated + dated

    def observe(self, task: TaskData, history: TaskData | None) -> None:
        super().observe(task, history)
        self._memory_run = {}
        for benchmark in task.benchmarks:
            self.memorize(task.data_root, benchmark)

    # --- predicting with the memory --------------------------------------------

    def _memory_posterior(self, benchmark, labeled, memory: BenchmarkMemory) -> PoolPosterior:
        key = (id(labeled), len(labeled or ()))
        if self._memory_run.get("key") != key:
            self._memory_run = {"key": key, "posteriors": {}}
        posteriors = self._memory_run["posteriors"]
        if benchmark not in posteriors:
            model = self.model
            examples = [(s, e, int(y)) for (s, e), y in labeled or () if e.get("benchmark_id") == benchmark]
            prior = informed_prior(PoolPrior(model.tau, model.share, model.sigma, model.item_sigma),
                                   memory.level_variance)
            posteriors[benchmark] = PoolPosterior.fit(
                [model._logit(s, e) + memory.level_mean + memory.questions.get(item_key(e), (0.0, 0.0))[0]
                 for s, e, _ in examples],
                [subject_key(s) for s, _, _ in examples],
                [parse_tags(e.get("item_features", "")) for _, e, _ in examples],
                [item_key(e) for _, e, _ in examples],
                [y for _, _, y in examples],
                prior,
            )
        return posteriors[benchmark]

    def __call__(self, subject, item, labeled) -> float:
        benchmark = item.get("benchmark_id")
        memory = self.store.get(benchmark)
        if memory is None:
            return super().__call__(subject, item, labeled)
        posterior = self._memory_posterior(benchmark, labeled, memory)
        question = item_key(item)
        shift, shift_variance = memory.questions.get(question, (0.0, 0.0))
        columns, variance = posterior.columns(subject_key(subject), parse_tags(item.get("item_features", "")))
        mean = self.model._logit(subject, item) + memory.level_mean + shift + float(posterior.mean[columns].sum())
        variance += float(posterior.covariance[np.ix_(columns, columns)].sum()) + shift_variance
        if question in posterior.item_column:
            number = posterior.item_column[question]
            mean += float(posterior.item_mean[number])
            variance += float(posterior.item_variance[number])
        return float(predictive(mean, 0.0, variance))

    def state(self) -> dict:
        state = super().state()
        state["state_floats"] += self.memory_floats
        return {**state, "memory_floats": self.memory_floats, "memory_benchmarks": len(self.store),
                "evicted": self.evicted}


__all__ = ["BenchmarkMemory", "MemoryLfHL", "informed_prior", "remember"]
