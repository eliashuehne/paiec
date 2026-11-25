"""Phase 0 targets: C's question shifts on the development view (docs/cl.md, section 11).

For every development benchmark, C's memory fit (``MemoryLfHL._fit_memory``,
with the LfHL model fitted on the stream's warm-up) gives each question a
shift m_q and its variance s_q, *after* LfHL's start logit, which already uses
hashed text tokens. A text model is useful only if it predicts these shifts.

Two tables are written:

* ``questions``: benchmark, item_id, text, features, level (the memory's
  level), shift m_q, shift_variance s_q;
* ``rows``: the labels of the fit (benchmark, item_id, start logit, label),
  used to turn predicted shifts into Brier scores.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from paiec.pooled_offset import item_key
from paiec.schema import item_record, load_benchmark

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DIR = ROOT / "payload" / "cl" / "text"


def benchmark_targets(learner, data_root, benchmark: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Questions and label rows of one benchmark's memory fit (``None`` if it has no labels)."""
    memory, rows = learner._fit_memory(data_root, benchmark)
    if memory is None or not memory.questions:
        return None
    items = load_benchmark(data_root, benchmark).items
    ids = {}
    for item_id, row in items.iterrows():
        key = item_key(item_record(row, benchmark))
        if key in memory.questions:
            ids.setdefault(key, str(item_id))
    questions = pd.DataFrame([
        {"benchmark": benchmark, "item_id": ids[key], "text": key[0] or "", "features": key[1] or "",
         "level": memory.level_mean, "shift": mean, "shift_variance": variance}
        for key, (mean, variance) in memory.questions.items() if key in ids
    ])
    rows = pd.DataFrame({
        "benchmark": benchmark, "item_id": [ids.get(key) for key in rows.questions],
        "start": rows.starts, "label": rows.labels,
    }).dropna(subset=["item_id"])
    return questions, rows


def build_targets(learner, data_root, benchmarks, out_dir: Path = DEFAULT_DIR, log=print) -> Path:
    """Write ``questions.parquet`` and ``rows.parquet`` for ``benchmarks`` under ``out_dir/targets``."""
    out = Path(out_dir) / "targets"
    out.mkdir(parents=True, exist_ok=True)
    questions, rows = [], []
    for number, benchmark in enumerate(benchmarks):
        result = benchmark_targets(learner, data_root, benchmark)
        if result is not None:
            questions.append(result[0])
            rows.append(result[1])
        if (number + 1) % 10 == 0:
            log(f"targets: {number + 1}/{len(benchmarks)} benchmarks")
    pd.concat(questions, ignore_index=True).to_parquet(out / "questions.parquet")
    pd.concat(rows, ignore_index=True).to_parquet(out / "rows.parquet")
    return out


def load_targets(out_dir: Path = DEFAULT_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = Path(out_dir) / "targets"
    return pd.read_parquet(out / "questions.parquet"), pd.read_parquet(out / "rows.parquet")


def centered(questions: pd.DataFrame) -> np.ndarray:
    """Shifts minus their benchmark's precision-weighted mean: what orders questions within a benchmark."""
    weight = 1.0 / np.maximum(questions["shift_variance"].to_numpy(), 1e-6)
    frame = questions.assign(_w=weight, _wy=weight * questions["shift"])
    means = frame.groupby("benchmark")[["_w", "_wy"]].transform("sum")
    return (questions["shift"] - means["_wy"] / means["_w"]).to_numpy()


__all__ = ["DEFAULT_DIR", "benchmark_targets", "build_targets", "centered", "load_targets"]
