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

``budget`` caps the number of floats kept (memory class ``memory``), so
forgetting is a measured trade-off. ``eviction`` chooses what goes when the
memory is over budget (docs/cl.md, section 7.4):

* ``fifo``: the oldest benchmark goes first, whole;
* ``informative``: the question shifts with the smallest value m_q^2 go first,
  from any benchmark (a shift near 0 adds almost nothing to the prior);
* ``spread``: every benchmark keeps the same number of question shifts (its
  most informative ones), so no benchmark is forgotten completely.

``compress`` keeps each question shift as an 8-bit code on a per-benchmark grid
and one shared variance per benchmark, so a question costs 1/4 float instead
of 2. Only when the question shifts are all gone do whole benchmarks go (FIFO).

``revisit`` chooses what happens when a benchmark is observed again with new
systems (docs/cl.md, section 7.5):

* ``replace``: the new fit replaces the memory (all plasticity);
* ``keep``: the first memory stays (all stability);
* ``consolidate``: precision-weighted mean of the old and new memory, as if
  the level and the question shifts never changed;
* ``decay``: the same, but the old variances grow by q first (a random walk
  of the shifts between visits). ``decay_q`` fixes q; ``None`` learns it from
  the data by moment matching: E[(m_new - m_old)^2] = s_old + s_new + q;
* ``bank``: as ``decay``, but q (questions) and q_level are chosen on a grid by
  how well the old memory, with its variances grown by q, predicts the labels
  of the new systems (mean log score over all revisits so far). This tests
  the old memory against data, not against the fitted variances.

Floats also count which questions are kept: a bitmap over the benchmark's
question list (1 bit for each question) or a list of 32-bit indices, whichever
is smaller. In code the shifts stay in a dict keyed by question; the bitmap is
how they would be stored.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import ClassVar

import numpy as np

from paiec.groups import parse_tags
from paiec.pooled_offset import item_key, subject_key
from paiec.pooling import PoolPosterior, PoolPrior
from paiec.schema import item_record, load_benchmark, subject_record
from paiec.update import predictive

from ..contracts import TaskData
from .drift import DriftLfHL
from .static import model_state

EVICTIONS = ("fifo", "informative", "spread")
REVISITS = ("replace", "keep", "consolidate", "decay", "bank")
Q_BANK = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)


@dataclass
class FitRows:
    """The labels a memory was fitted on: one row per (system, question)."""

    starts: np.ndarray
    questions: list
    labels: np.ndarray


def bank_scores(old: "BenchmarkMemory", rows: FitRows, own_variance: float, item_variance: float,
                grid: tuple = Q_BANK) -> np.ndarray:
    """Mean log score of ``rows`` under ``old`` for every (q, q_level) on ``grid`` (rows x columns).

    The probit predictive of each label uses the remembered level and shift; q grows the variance of
    remembered shifts, q_level the level's. Questions the memory lacks get the prior variance.
    """
    known = np.array([q in old.questions for q in rows.questions])
    shift = np.array([old.questions.get(q, (0.0, 0.0))[0] for q in rows.questions])
    shift_variance = np.array([old.questions[q][1] if k else item_variance for q, k in zip(rows.questions, known)])
    mean = rows.starts + old.level_mean + shift
    grid = np.asarray(grid, dtype=float)
    variance = (old.level_variance + own_variance + shift_variance)[None, None, :] \
        + grid[:, None, None] * known[None, None, :] + grid[None, :, None]
    p = 1.0 / (1.0 + np.exp(-mean / np.sqrt(1.0 + np.pi * variance / 8.0)))
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.mean(rows.labels * np.log(p) + (1 - rows.labels) * np.log(1 - p), axis=-1)
CODE_BITS = 8


@dataclass
class BenchmarkMemory:
    """What is kept of one benchmark."""

    level_mean: float
    level_variance: float
    questions: dict  # item_key -> (shift mean, shift variance)
    compressed: bool = False
    universe: int = 0  # questions in the benchmark (size of the id bitmap); 0 = ids not counted

    @property
    def overhead(self) -> float:
        """Floats kept besides the questions: the level, plus grid ends and shared variance if compressed."""
        return 5.0 if self.compressed else 2.0

    @property
    def question_cost(self) -> float:
        return CODE_BITS / 32 if self.compressed else 2.0

    def id_floats(self, count: int) -> float:
        """Floats to store which ``count`` questions are kept: bitmap or index list, the smaller."""
        if not self.universe:
            return 0.0
        return float(min(math.ceil(self.universe / 32), count))

    def floats_with(self, count: int) -> float:
        count = min(count, len(self.questions))
        return self.overhead + self.question_cost * count + self.id_floats(count)

    @property
    def floats(self) -> float:
        return self.floats_with(len(self.questions))


def question_value(shift: tuple[float, float]) -> float:
    """How much a remembered question shift is worth keeping: its squared mean."""
    return shift[0] * shift[0]


def compress(memory: BenchmarkMemory, bits: int = CODE_BITS) -> BenchmarkMemory:
    """Quantize the question shifts on a uniform grid; one shared variance (plus rounding noise)."""
    if memory.compressed or not memory.questions:
        return replace(memory, compressed=True)
    means = np.array([mean for mean, _ in memory.questions.values()])
    shared = float(np.mean([variance for _, variance in memory.questions.values()]))
    low, high = float(means.min()), float(means.max())
    step = (high - low) / (2 ** bits - 1) if high > low else 0.0
    codes = np.round((means - low) / step) if step else np.zeros_like(means)
    variance = shared + step * step / 12.0
    questions = {q: (low + float(c) * step, variance) for q, c in zip(memory.questions, codes)}
    return BenchmarkMemory(memory.level_mean, memory.level_variance, questions, compressed=True,
                           universe=memory.universe)


def keep_top(memory: BenchmarkMemory, count: int) -> BenchmarkMemory:
    """The memory with only its ``count`` most informative question shifts."""
    if count >= len(memory.questions):
        return memory
    ranked = sorted(memory.questions.items(), key=lambda kv: (-question_value(kv[1]), kv[0]))[: max(count, 0)]
    return replace(memory, questions=dict(ranked))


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


def combine(old: tuple[float, float], new: tuple[float, float]) -> tuple[float, float]:
    """Precision-weighted mean and variance of two Gaussian estimates of the same quantity."""
    old_precision, new_precision = 1.0 / max(old[1], 1e-9), 1.0 / max(new[1], 1e-9)
    precision = old_precision + new_precision
    return (old_precision * old[0] + new_precision * new[0]) / precision, 1.0 / precision


def merge(old: BenchmarkMemory, new: BenchmarkMemory, q: float = 0.0, level_q: float = 0.0) -> BenchmarkMemory:
    """Consolidate two memories of one benchmark; the old one's variances grow by q (level: level_q)."""
    questions = {question: (mean, variance + q) for question, (mean, variance) in old.questions.items()}
    for question, shift in new.questions.items():
        questions[question] = combine(questions[question], shift) if question in questions else shift
    level_mean, level_variance = combine((old.level_mean, old.level_variance + level_q),
                                         (new.level_mean, new.level_variance))
    return BenchmarkMemory(level_mean, level_variance, questions, universe=new.universe or old.universe)


def drift_moments(old: BenchmarkMemory, new: BenchmarkMemory) -> tuple[float, int, float]:
    """Sum of (m_new - m_old)^2 - s_old - s_new over shared questions, their count, and the level's term."""
    total, count = 0.0, 0
    for question, (mean, variance) in new.questions.items():
        if question in old.questions:
            old_mean, old_variance = old.questions[question]
            total += (mean - old_mean) ** 2 - old_variance - variance
            count += 1
    level = (new.level_mean - old.level_mean) ** 2 - old.level_variance - new.level_variance
    return total, count, level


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
    eviction: str = "fifo"
    compress: bool = False
    revisit: str = "replace"
    decay_q: float | None = None  # revisit="decay": fixed q; None = learned
    prior_q: float = 0.0  # learned q starts here, with the weight of prior_count questions
    prior_count: float = 100.0
    max_subjects: int = 30
    max_questions: int = 3000
    store: OrderedDict = field(default_factory=OrderedDict, init=False, repr=False)
    evicted: int = field(default=0, init=False)  # whole benchmarks
    evicted_questions: int = field(default=0, init=False)
    revisits: int = field(default=0, init=False)
    q_sum: float = field(default=0.0, init=False)
    q_count: int = field(default=0, init=False)
    level_q_sum: float = field(default=0.0, init=False)
    level_q_count: int = field(default=0, init=False)
    bank_total: np.ndarray = field(default=None, init=False, repr=False)
    bank_updates: int = field(default=0, init=False)
    _memory_run: dict = field(default_factory=dict, init=False, repr=False)

    # Fits are shared between learners with the same model and data (a sweep of budgets and policies
    # remembers the same benchmarks; one large benchmark's fit can take minutes).
    _remembered: ClassVar[dict] = {}

    def __post_init__(self):
        if self.eviction not in EVICTIONS:
            raise ValueError(f"eviction must be one of {EVICTIONS}")
        if self.revisit not in REVISITS:
            raise ValueError(f"revisit must be one of {REVISITS}")

    # --- building the memory -------------------------------------------------

    def _fingerprint(self) -> str:
        state = sorted((k, v) for k, v in model_state(self.model).items())
        coef = getattr(getattr(self.model, "prior", None), "coef", None)
        text = repr(state) + ("" if coef is None else np.asarray(coef, dtype=float).tobytes().hex())
        return hashlib.sha256(text.encode()).hexdigest()

    def memorize(self, data_root, benchmark: str) -> None:
        key = (str(data_root), benchmark, self.max_subjects, self.max_questions, self._fingerprint())
        if key not in self._remembered:
            self._remembered[key] = self._fit_memory(data_root, benchmark)
        memory, rows = self._remembered[key]
        if memory is None:
            return
        memory = replace(memory, questions=dict(memory.questions))  # each learner trims its own copy
        old = self.store.get(benchmark)
        if old is not None:
            self.revisits += 1
            if self.revisit == "keep":
                return
            if self.revisit in ("consolidate", "decay"):
                memory = self._consolidate(old, memory)
            elif self.revisit == "bank":
                memory = merge(old, memory, *self._bank_choice(old, rows))
        self.store[benchmark] = compress(memory) if self.compress else memory
        self.store.move_to_end(benchmark)
        self._enforce_budget()

    def _consolidate(self, old: BenchmarkMemory, new: BenchmarkMemory) -> BenchmarkMemory:
        if self.revisit == "consolidate":
            return merge(old, new)
        total, count, level = drift_moments(old, new)
        self.q_sum, self.q_count = self.q_sum + total, self.q_count + count
        self.level_q_sum, self.level_q_count = self.level_q_sum + level, self.level_q_count + 1
        return merge(old, new, *self.current_q)

    def _bank_choice(self, old: BenchmarkMemory, rows: FitRows | None) -> tuple[float, float]:
        if rows is not None and len(rows.labels):
            prior = PoolPrior(self.model.tau, self.model.share, 0.0, self.model.item_sigma)
            scores = bank_scores(old, rows, prior.own_variance, self.model.item_sigma ** 2)
            self.bank_total = scores if self.bank_total is None else self.bank_total + scores
            self.bank_updates += 1
        return self.bank_q

    @property
    def bank_q(self) -> tuple[float, float]:
        """(q, q_level) with the best total log score so far; (0, 0) before any revisit."""
        if self.bank_total is None:
            return 0.0, 0.0
        row, column = np.unravel_index(np.argmax(self.bank_total), self.bank_total.shape)
        return float(Q_BANK[row]), float(Q_BANK[column])

    @property
    def current_q(self) -> tuple[float, float]:
        """Process noise of the question shifts and of the level between two visits."""
        if self.revisit == "bank":
            return self.bank_q
        if self.decay_q is not None:
            return self.decay_q, self.decay_q
        weight = self.prior_count * self.prior_q
        q = (weight + self.q_sum) / (self.prior_count + self.q_count)
        level_q = (self.prior_q + self.level_q_sum) / (1 + self.level_q_count)
        return max(q, 0.0), max(level_q, 0.0)

    def _fit_memory(self, data_root, benchmark: str) -> tuple[BenchmarkMemory | None, FitRows | None]:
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
            return None, None
        records = {s: subject_record(tables.subjects.loc[s]) for s in subjects}
        items = {i: item_record(tables.items.loc[i], benchmark) for i in questions}
        model = self.model
        # Each system's own start, as at prediction time: the remembered level and shifts are then
        # relative to the start of whichever system is predicted, and memories fitted on different
        # systems (section 7.5) are comparable.
        starts = [model._logit(records[s], items[i]) for s, i in zip(responses["subject_id"], responses["item_id"])]
        keys = [item_key(items[i]) for i in responses["item_id"]]
        labels = responses["label"].to_numpy(dtype=float)
        memory = remember(
            starts,
            [subject_key(records[s]) for s in responses["subject_id"]],
            [parse_tags(items[i]["item_features"]) for i in responses["item_id"]],
            keys,
            labels,
            # No tag columns: with many systems per question, the question shift absorbs tag effects,
            # and tag columns would make this fit (systems x questions rows) very slow.
            PoolPrior(model.tau, model.share, 0.0, model.item_sigma),
        )
        return replace(memory, universe=len(tables.items)), FitRows(np.asarray(starts), keys, labels)

    # --- the budget -------------------------------------------------------------

    def _enforce_budget(self) -> None:
        if self.budget is None or self.memory_floats <= self.budget:
            return
        if self.eviction == "informative":
            self._evict_least_informative()
        elif self.eviction == "spread":
            self._spread_questions()
        while len(self.store) > 1 and self.memory_floats > self.budget:  # FIFO on whole benchmarks
            self.store.popitem(last=False)
            self.evicted += 1

    def _evict_least_informative(self) -> None:
        entries = sorted(
            (question_value(shift), order, benchmark, question)
            for order, (benchmark, memory) in enumerate(self.store.items())
            for question, shift in memory.questions.items()
        )
        excess = self.memory_floats - self.budget
        for _, _, benchmark, question in entries:
            if excess <= 0:
                break
            memory = self.store[benchmark]
            before = memory.floats
            del memory.questions[question]
            excess -= before - memory.floats
            self.evicted_questions += 1

    def _spread_questions(self) -> None:
        """Largest per-benchmark question count that fits the budget; each keeps its best ones."""
        memories = list(self.store.values())

        def floats(count):
            return sum(m.floats_with(count) for m in memories)

        low, high = 0, max(len(m.questions) for m in memories)
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if floats(middle) <= self.budget else (low, middle - 1)
        for benchmark, memory in self.store.items():
            kept = keep_top(memory, low)
            self.evicted_questions += len(memory.questions) - len(kept.questions)
            self.store[benchmark] = kept

    @property
    def memory_floats(self) -> float:
        return float(sum(memory.floats for memory in self.store.values()))

    @property
    def memory_questions(self) -> int:
        return sum(len(memory.questions) for memory in self.store.values())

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
                "memory_questions": self.memory_questions, "evicted": self.evicted,
                "evicted_questions": self.evicted_questions, "revisits": self.revisits,
                "decay_q": self.current_q[0], "decay_level_q": self.current_q[1]}


@dataclass
class PooledMemoryLfHL(MemoryLfHL):
    """Reference for revisits: refits each memory on all the labels seen so far (memory class ``all``)."""

    memory: ClassVar[str] = "all"


__all__ = ["Q_BANK", "FitRows", "bank_scores", "EVICTIONS", "PooledMemoryLfHL", "REVISITS", "BenchmarkMemory", "MemoryLfHL", "combine", "compress", "drift_moments",
           "merge", "informed_prior", "keep_top",
           "question_value", "remember"]
