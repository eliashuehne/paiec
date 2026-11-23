"""Learner name to factory, as ``paiec.predictors.REGISTRY`` does for predictors."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from .learners import DriftLfHL, FrozenLfHL, MemoryLfHL, RefitLfHL, RunAdaptiveLfHL

REGISTRY: dict[str, Callable[..., object]] = {
    "frozen_lfhl": FrozenLfHL,
    "refit_lfhl": RefitLfHL,
    "run_adaptive": RunAdaptiveLfHL,                      # B
    "drift_lfhl": DriftLfHL,                              # A (kappa = 0)
    "drift_run_lfhl": partial(DriftLfHL, kappa=None),     # A + B (kappa learned)
    "memory_lfhl": MemoryLfHL,                            # C (on top of A + B)
}


def build(name: str, **options) -> object:
    """Create a fresh learner; ``options`` go to its constructor (unknown ones are an error)."""
    if name not in REGISTRY:
        raise KeyError(f"unknown learner {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](**options)


__all__ = ["REGISTRY", "build"]
