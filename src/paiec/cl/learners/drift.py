"""Direction A: track the drifting starting level along the stream with Kalman filters.

Refitting LfHL on more benchmarks helps mostly at budget 0, because its fitted
level follows the drift of the benchmarks (docs/cl.md, section 10). This
learner gets that without keeping data. A shift delta is added to every start:

    delta_t = delta_(t-1) + w,   w ~ N(0, q)              (random walk)
    d_b     = delta_t + e_b,     e_b ~ N(0, R_b)          (one observed benchmark)

d_b is the benchmark's deviation (logit of its pairs' accuracy minus their mean
start logit, see ``RunAdaptiveLfHL.deviation``). R_b comes from LfHL's own
fit: the benchmark level spread rho tau^2 plus the system spread
(1 - rho) tau^2 averaged over the benchmark's pairs.

q is unknown, so a bank of filters runs side by side, one per q in a grid;
their weights follow each filter's discounted predictive likelihood. The
prediction uses the mixture: mean sum(w_k delta_k), variance
sum(w_k (P_k + q_k + (delta_k - mean)^2)) (one step ahead). Each filter keeps
three numbers, so the memory class stays ``parameters``.

With ``kappa = 0`` this is direction A alone. With a positive or learned
``kappa`` the run shift of direction B is added on top, relative to the
tracked level, and kappa is learned from the residuals d_b - delta.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from ..contracts import TaskData
from .run_adaptive import RunAdaptiveLfHL

Q_GRID = (0.0, 0.003, 0.01, 0.03, 0.1, 0.3)


@dataclass
class KalmanBank:
    """Random-walk Kalman filters for one scalar level, one per process noise q."""

    q_grid: tuple[float, ...] = Q_GRID
    initial_variance: float = 0.05
    forget: float = 0.98
    means: np.ndarray = field(default=None, repr=False)
    variances: np.ndarray = field(default=None, repr=False)
    scores: np.ndarray = field(default=None, repr=False)
    updates: int = 0

    def __post_init__(self):
        q = np.asarray(self.q_grid, dtype=float)
        if self.means is None:
            self.means = np.zeros_like(q)
            self.variances = np.full_like(q, self.initial_variance)
            self.scores = np.zeros_like(q)

    @property
    def weights(self) -> np.ndarray:
        scores = self.scores - self.scores.max()
        weights = np.exp(scores)
        return weights / weights.sum()

    def predict(self) -> tuple[float, float]:
        """Mixture mean and variance of the level at the next benchmark."""
        weights, q = self.weights, np.asarray(self.q_grid)
        mean = float(weights @ self.means)
        variance = float(weights @ (self.variances + q + (self.means - mean) ** 2))
        return mean, variance

    def update(self, observation: float, noise: float) -> None:
        """One benchmark's deviation with observation variance ``noise``."""
        q = np.asarray(self.q_grid)
        prior = self.variances + q
        total = prior + noise
        innovation = observation - self.means
        self.scores = self.forget * self.scores - 0.5 * (np.log(2 * math.pi * total) + innovation ** 2 / total)
        gain = prior / total
        self.means = self.means + gain * innovation
        self.variances = (1 - gain) * prior
        self.updates += 1


@dataclass
class DriftLfHL(RunAdaptiveLfHL):
    """LfHL whose starting level follows the drift of the stream (A), optionally with B on top."""

    memory: ClassVar[str] = "parameters"
    kappa: float | None = 0.0  # 0 = direction A alone; None = learn B's kappa on the residuals
    q_grid: tuple[float, ...] = Q_GRID
    bank: KalmanBank = field(default=None, init=False, repr=False)

    def start(self, warmup: TaskData) -> None:
        self.bank = KalmanBank(tuple(self.q_grid))
        super().start(warmup)

    @property
    def needs_deviations(self) -> bool:
        return True

    def offset(self) -> tuple[float, float]:
        if self.bank is None or self.bank.updates == 0:
            return 0.0, 0.0
        return self.bank.predict()

    def observation_noise(self, pairs: int) -> float:
        tau, share = self.model.tau, self.model.share
        return share * tau * tau + (1 - share) * tau * tau / max(pairs, 1)

    def learn(self, deviation: float | None) -> None:
        if deviation is None:
            return
        level, _ = self.offset()
        if self.kappa is None:
            self.update(deviation - level)  # B's kappa from what the drift does not explain
        self.bank.update(deviation, self.observation_noise(self.last_pairs))

    def state(self) -> dict:
        state = super().state()
        level, variance = self.offset()
        state["state_floats"] += 3 * len(self.q_grid)
        weights = self.bank.weights if self.bank is not None else np.zeros(len(self.q_grid))
        return {**state, "drift_level": level, "drift_sd": math.sqrt(variance),
                "drift_q": float(weights @ np.asarray(self.q_grid)), "drift_updates": self.bank.updates}


__all__ = ["DriftLfHL", "KalmanBank", "Q_GRID"]
