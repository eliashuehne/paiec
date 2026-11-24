"""Reference learners: Frozen LfHL (no plasticity) and Refit LfHL (keeps all data).

Both wrap the competition's ``PooledOffset`` unchanged. ``fit`` can be replaced
(tests use a cheap stand-in); it takes ``(data_root, benchmarks)`` and returns a
fitted predictor.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import ClassVar

from ..contracts import TaskData

PARAMETERS = ("level", "shift", "scale", "center", "tau", "sigma", "share", "item_sigma")


def fit_lfhl(data_root, benchmarks: Sequence[str]):
    from paiec.pooled_offset import PooledOffset

    return PooledOffset().fit(data_root, list(benchmarks))


def shared_fit(fit: Callable | None = None) -> Callable:
    """``fit`` (default ``fit_lfhl``) computed once per benchmark set; each caller gets its own copy.

    Learners of one run then start from the same model, and the warm-up fit runs once.
    """
    import copy

    fit = fit or fit_lfhl
    fitted = {}

    def cached(data_root, benchmarks):
        key = (str(data_root), tuple(benchmarks))
        if key not in fitted:
            fitted[key] = fit(data_root, benchmarks)
        return copy.deepcopy(fitted[key])

    return cached


def model_state(model) -> dict:
    """Fitted LfHL parameters and the number of floats the model keeps."""
    state = {name: float(getattr(model, name)) for name in PARAMETERS if hasattr(model, name)}
    prior = getattr(model, "prior", None)
    coef = getattr(prior, "coef", None)
    state["state_floats"] = len(state) + (0 if coef is None else int(len(coef)) + 1)
    return state


@dataclass
class FrozenLfHL:
    """LfHL fitted once on the warm-up and never changed."""

    memory: ClassVar[str] = "parameters"
    fit: Callable = field(default=fit_lfhl, repr=False)
    model: object = field(default=None, init=False, repr=False)

    def start(self, warmup: TaskData) -> None:
        self.model = self.fit(warmup.data_root, warmup.benchmarks)

    def __call__(self, subject, item, labeled) -> float:
        return self.model(subject, item, labeled)

    def observe(self, task: TaskData, history: TaskData | None) -> None:
        return None

    def state(self) -> dict:
        return model_state(self.model)


@dataclass
class RefitLfHL(FrozenLfHL):
    """LfHL refitted from zero on every benchmark seen so far, every ``refit_every`` steps."""

    memory: ClassVar[str] = "all"
    refit_every: int = 10
    observed: int = field(default=0, init=False)
    refits: int = field(default=0, init=False)
    trained_on: int = field(default=0, init=False)

    def start(self, warmup: TaskData) -> None:
        super().start(warmup)
        self.trained_on = len(warmup.benchmarks)

    def observe(self, task: TaskData, history: TaskData | None) -> None:
        if history is None:
            raise ValueError("RefitLfHL needs the history (memory class 'all')")
        self.observed += 1
        if self.observed % self.refit_every == 0:
            self.model = self.fit(history.data_root, history.benchmarks)
            self.refits += 1
            self.trained_on = len(history.benchmarks)

    def state(self) -> dict:
        return {**model_state(self.model), "refits": self.refits, "trained_on": self.trained_on}


__all__ = ["FrozenLfHL", "RefitLfHL", "fit_lfhl", "model_state"]
