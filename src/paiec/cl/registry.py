"""Learner name to factory, as ``paiec.predictors.REGISTRY`` does for predictors."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from .learners import DriftLfHL, FrozenLfHL, MemoryLfHL, PooledMemoryLfHL, RefitLfHL, RunAdaptiveLfHL

REGISTRY: dict[str, Callable[..., object]] = {
    "frozen_lfhl": FrozenLfHL,
    "refit_lfhl": RefitLfHL,
    "run_adaptive": RunAdaptiveLfHL,                      # B
    "drift_lfhl": DriftLfHL,                              # A (kappa = 0)
    "drift_run_lfhl": partial(DriftLfHL, kappa=None),     # A + B (kappa learned)
    "memory_lfhl": MemoryLfHL,                            # C (on top of A + B)
    "memory_lfhl_all": PooledMemoryLfHL,                  # C refitted on all labels seen (reference)
}


MEMORY_LEARNERS = ("memory_lfhl", "memory_lfhl_all")


def parse_spec(text: str) -> tuple[str, dict]:
    """``name`` or ``memory_lfhl[@<budget>][:<eviction>][:compress][:<revisit>]`` -> (name, options).

    Flags may come in any order; each at most once.
    """
    from .learners.memory import EVICTIONS, REVISITS

    head, *flags = text.split(":")
    name, _, budget = head.partition("@")
    if name not in REGISTRY or ((budget or flags) and name not in MEMORY_LEARNERS):
        raise ValueError(f"unknown learner {text!r}")
    options = {}
    if budget:
        if not budget.isdigit():
            raise ValueError(f"bad budget in {text!r}")
        options["budget"] = int(budget)
    for flag in flags:
        key = ("eviction" if flag in EVICTIONS else "revisit" if flag in REVISITS
               else "compress" if flag == "compress" else None)
        if key is None or key in options:
            raise ValueError(f"bad flag {flag!r} in {text!r}")
        options[key] = True if key == "compress" else flag
    return name, options


def build_spec(text: str, *, fit=None, budget=None) -> object:
    """A fresh learner from a spec (``parse_spec``); ``fit`` for every learner, ``budget`` as default."""
    name, options = parse_spec(text)
    if name in MEMORY_LEARNERS:
        options.setdefault("budget", budget)
    if fit is not None:
        options["fit"] = fit
    return build(name, **options)


def build(name: str, **options) -> object:
    """Create a fresh learner; ``options`` go to its constructor (unknown ones are an error)."""
    if name not in REGISTRY:
        raise KeyError(f"unknown learner {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](**options)


__all__ = ["MEMORY_LEARNERS", "REGISTRY", "build", "build_spec", "parse_spec"]
