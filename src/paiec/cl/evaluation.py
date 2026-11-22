"""Scoring with mixed runs: one ``labeled`` list holds labels of several benchmarks.

On the platform, every target at a checkpoint receives all labels revealed so
far in the run, from every benchmark in it. ``paiec.evaluate`` pools systems
within one benchmark only. Here, each benchmark's pairs are cut into pools of
M (``paiec.evaluate.make_pools``, the same seeded pools as a single-benchmark
run), and the j-th pool of every benchmark forms run j. Every member of a run
is scored with the run's combined evidence.

A predictor that ignores labels of other benchmarks (LfHL does) gets exactly
the scores of ``score_pairs``; only predictors that use the other benchmarks
(direction B) change.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from paiec.evaluate import make_pools, pooled_evidence, score_pair
from paiec.metrics import BUDGETS


def mixed_runs(pairs_by_benchmark: Mapping[str, list], pool_size: int | None, seed: int = 0) -> list[list]:
    """Run j = the j-th pool of every benchmark that has one."""
    pools_by_benchmark = [
        make_pools(pairs_by_benchmark[benchmark], pool_size, seed)
        for benchmark in sorted(pairs_by_benchmark) if pairs_by_benchmark[benchmark]
    ]
    depth = max((len(pools) for pools in pools_by_benchmark), default=0)
    return [[pools[j] for pools in pools_by_benchmark if j < len(pools)] for j in range(depth)]


def score_mixed(
    predictor,
    pairs_by_benchmark: Mapping[str, list],
    pool_sizes: Sequence[str],
    *,
    seed: int = 0,
    evaluation_items: int = 200,
    acquisition_items: int | None = None,
) -> pd.DataFrame:
    """Score every pair with the evidence of its whole mixed run, at every pool size."""
    caps = dict(seed=seed, evaluation_items=evaluation_items, acquisition_items=acquisition_items)
    frames = []
    for pool in pool_sizes:
        size = None if pool == "all" else int(pool)
        for run_number, run in enumerate(mixed_runs(pairs_by_benchmark, size, seed)):
            evidences = [pooled_evidence(members, budgets=BUDGETS, **caps) for members in run]
            shared = {budget: [entry for evidence in evidences for entry in evidence[budget]]
                      for budget in BUDGETS}
            records = []
            for members in run:
                for pair in members:
                    records.extend(score_pair(pair, predictor, budgets=BUDGETS, evidence=shared, **caps))
            frames.append(pd.DataFrame.from_records(records).assign(pool=str(pool), run=run_number))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


__all__ = ["mixed_runs", "score_mixed"]
