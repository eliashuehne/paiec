"""Ordered benchmark streams for the prequential protocol (docs/cl.md, section 5.2).

A stream is a warm-up set plus an ordered list of steps. Families
(``configs/lift/benchmark_groups.json``) are units: their members are adjacent
and on the same side of the warm-up boundary. Units are dated by their earliest
member, as in the holdout. Undated units always go to the warm-up, so the
chronological order of the steps is never a guess.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .holdout import benchmark_units, known_date, unit_dates

ORDERS = ("chronological", "random", "shuffled")


@dataclass(frozen=True)
class Stream:
    """Warm-up benchmarks (fitted offline) and the ordered steps (scored, then observed)."""

    order: str
    seed: int
    warmup: tuple[str, ...]
    steps: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"order": self.order, "seed": self.seed, "warmup": list(self.warmup), "steps": list(self.steps)}


def build_stream(
    benchmarks: Sequence[str],
    dates: Mapping[str, pd.Timestamp | None],
    groups: Sequence[Sequence[str]] = (),
    *,
    order: str = "chronological",
    seed: int = 0,
    warmup_fraction: float = 0.25,
) -> Stream:
    """Split ``benchmarks`` into a warm-up and ordered steps.

    The warm-up is every undated unit plus the oldest dated units until at
    least ``warmup_fraction`` of the benchmarks are in it. The steps are the
    remaining units, by date (``chronological``, ties by name) or in a seeded
    permutation (``random``). With ``random`` the warm-up is the same as with
    ``chronological``, so only the order of the steps changes.

    ``shuffled`` ignores dates altogether: all units are permuted and the
    first ones form the warm-up. It is the control without any drift, not even
    between the warm-up and the steps.
    """
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}")
    if not 0 <= warmup_fraction < 1:
        raise ValueError("warmup_fraction must be in [0, 1)")
    units = benchmark_units(benchmarks, groups)
    if order == "shuffled":
        names = sorted(units)
        names = [names[index] for index in np.random.default_rng(seed).permutation(len(names))]
        warmup_units, size = [], 0
        while names and size < warmup_fraction * len(benchmarks):
            warmup_units.append(names.pop(0))
            size += len(units[warmup_units[-1]])
        if not names:
            raise ValueError("the warm-up takes every benchmark; lower warmup_fraction")
        warmup = tuple(sorted(name for unit in warmup_units for name in units[unit]))
        return Stream(order, seed, warmup, tuple(name for unit in names for name in units[unit]))
    by_unit = unit_dates(units, dates)
    undated = sorted(unit for unit, date in by_unit.items() if not known_date(date))
    dated = sorted((unit for unit, date in by_unit.items() if known_date(date)), key=lambda u: (by_unit[u], u))

    warmup_units = list(undated)
    size = sum(len(units[unit]) for unit in warmup_units)
    while dated and size < warmup_fraction * len(benchmarks):
        unit = dated.pop(0)
        warmup_units.append(unit)
        size += len(units[unit])
    if not dated:
        raise ValueError("the warm-up takes every benchmark; lower warmup_fraction")

    if order == "random":
        rng = np.random.default_rng(seed)
        dated = [dated[index] for index in rng.permutation(len(dated))]
    warmup = tuple(sorted(name for unit in warmup_units for name in units[unit]))
    steps = tuple(name for unit in dated for name in units[unit])
    return Stream(order, seed if order == "random" else 0, warmup, steps)


def view_stream(data_root, groups_path, *, max_pairs: int = 20, **options) -> Stream:
    """The stream of a development view: its benchmarks with at least one scoreable pair."""
    from paiec.folds import load_benchmark_groups
    from paiec.schema import training_benchmarks

    from .holdout import read_benchmark_meta, scoreable_pairs

    benchmarks = [b for b in training_benchmarks(data_root) if len(scoreable_pairs(data_root, b, max_pairs))]
    dates = read_benchmark_meta(data_root, benchmarks)["release_date"].to_dict()
    return build_stream(benchmarks, dates, load_benchmark_groups(groups_path), **options)


__all__ = ["ORDERS", "Stream", "build_stream", "view_stream"]
