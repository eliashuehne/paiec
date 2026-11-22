"""Stream metrics: pair ALC, per-step curves, paired comparisons and end-of-stream change.

Input is the protocol's ``pairs.csv`` frame: one row per (learner, phase, pool,
step, benchmark, subject_id, budget) with the Brier score at that budget.
``phase`` is ``prequential`` (scored before observing the benchmark) or
``end`` (scored again after the whole stream).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from paiec.metrics import brier_alc

PAIR = ["benchmark", "subject_id"]


def pair_alc(frame: pd.DataFrame, keys: Sequence[str] = ("learner", "phase", "pool", "step")) -> pd.Series:
    """ALC of every pair, indexed by ``keys`` + benchmark + subject_id."""
    index = [*keys, *PAIR]
    curves = frame.pivot_table(index=index, columns="budget", values="brier")
    return curves.apply(lambda row: brier_alc(row.dropna().to_dict()), axis=1).rename("alc")


def step_curve(alc: pd.Series) -> pd.DataFrame:
    """Mean pair ALC per step and its running mean (the prequential learning curve)."""
    keys = [name for name in alc.index.names if name not in ("step", *PAIR)]
    steps = alc.groupby([*keys, "step"]).agg(["mean", "size"]).rename(columns={"mean": "alc", "size": "pairs"})
    steps["running_alc"] = steps.groupby(level=keys, group_keys=False).apply(
        lambda part: (part["alc"] * part["pairs"]).cumsum() / part["pairs"].cumsum())
    return steps.reset_index()


def summary(alc: pd.Series) -> pd.DataFrame:
    """Pair-weighted mean ALC per learner, phase and pool."""
    keys = [name for name in alc.index.names if name not in ("step", *PAIR)]
    return alc.groupby(keys).agg(["mean", "size"]).rename(columns={"mean": "ALC", "size": "pairs"}).reset_index()


def cluster_bootstrap(diff: pd.Series, reps: int = 4000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean pair difference, resampling benchmarks (as report/make_figures.py)."""
    by_benchmark = diff.groupby(level="benchmark").agg(["sum", "size"])
    sums, sizes = by_benchmark["sum"].to_numpy(), by_benchmark["size"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(reps, len(sums)))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def compare(alc: pd.Series, candidate: str, reference: str, phase: str = "prequential",
            pool: str | None = None) -> dict:
    """Paired ALC difference candidate − reference on common pairs (negative = candidate better)."""
    def select(learner):
        part = alc.xs((learner, phase), level=("learner", "phase"))
        if pool is not None:
            part = part.xs(pool, level="pool")
        return part.droplevel([name for name in part.index.names if name not in PAIR])

    a, b = select(candidate), select(reference)
    common = a.index.intersection(b.index)
    diff = a.loc[common] - b.loc[common]
    by_benchmark = diff.groupby(level="benchmark").mean()
    low, high = cluster_bootstrap(diff)
    return {
        "candidate": candidate, "reference": reference, "phase": phase, "pool": pool,
        "mean": float(diff.mean()), "ci95": [low, high], "pairs": int(len(diff)),
        "benchmarks_better": int((by_benchmark < -1e-12).sum()), "benchmarks": int(len(by_benchmark)),
        "pairs_better": float((diff < -1e-12).mean()), "pairs_worse": float((diff > 1e-12).mean()),
    }


def end_change(alc: pd.Series) -> pd.DataFrame:
    """End ALC minus prequential ALC per learner and pool (negative = later learning helped).

    The prequential score of a benchmark comes before it was observed and the
    end score after the whole stream, so this is the total effect of later
    learning on each benchmark: forward knowledge plus any forgetting.
    """
    pre = alc.xs("prequential", level="phase").droplevel("step")
    end = alc.xs("end", level="phase").droplevel("step")
    common = pre.index.intersection(end.index)
    diff = (end.loc[common] - pre.loc[common]).rename("change")
    return diff.groupby(level=["learner", "pool"]).agg(["mean", "size"]).reset_index()


__all__ = ["cluster_bootstrap", "compare", "end_change", "pair_alc", "step_curve", "summary"]
