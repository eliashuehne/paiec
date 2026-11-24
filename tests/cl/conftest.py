"""A small synthetic public dataset, its holdout and its development view."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from paiec.cl.dataview import build_view
from paiec.cl.holdout import Holdout

REVISION = "rev0"
ITEMS = [f"i{n:03d}" for n in range(100)]


def write_benchmark(root, name, subjects, seed, release_date="", subject_dates=None, easy=None):
    directory = root / name / "formatted_tables"
    directory.mkdir(parents=True)
    pd.DataFrame([{"benchmark_id": name, "response_type": "binary", "granularity": "item",
                   "release": "public", "release_date": release_date}]).to_parquet(directory / "benchmarks.parquet")
    pd.DataFrame({"item_id": ITEMS, "content": [f"{name} question {i}" for i in ITEMS],
                  "item_features": ""}).to_parquet(directory / "items.parquet")
    pd.DataFrame({"subject_id": subjects, "display_name": subjects,
                  "release_date": subject_dates or [""] * len(subjects)}).to_parquet(directory / "subjects.parquet")
    rng = np.random.default_rng(seed)

    def label(subject, item):
        # ``easy``: questions everyone answers correctly (a set, or a function of the subject that
        # returns one); the rest are wrong. Else random.
        if easy is None:
            return float(rng.integers(2))
        return float(item in (easy(subject) if callable(easy) else easy))

    pd.DataFrame([{"subject_id": s, "item_id": i, "response": label(s, i), "trial": 1,
                   "interactors": ""} for s in subjects for i in ITEMS]).to_parquet(directory / "responses.parquet")


@pytest.fixture
def dev_setup(tmp_path):
    """Six development benchmarks (dated 2020..2025) and one sealed benchmark."""
    data = tmp_path / "payload" / "data"
    development = [f"d{n}" for n in range(6)]
    for n, name in enumerate(development):
        write_benchmark(data, name, [f"{name}s1", f"{name}s2"], n, f"{2020 + n}-01")
    write_benchmark(data, "sealed", ["x1", "x2"], 9, "2026-01")
    (data / "manifest.json").write_text(json.dumps({"revision": REVISION}))
    holdout = Holdout(
        version="cl_holdout_v1", data_revision=REVISION, rule={}, benchmark_cutoff="2026-01-01",
        sealed_benchmarks=["sealed"], development_benchmarks=development, undated_benchmarks=[],
        subject_cutoff="2026-01-01", sealed_subjects={}, groups_sha256="g",
    )
    holdout.sha256 = holdout.content_hash()
    view = build_view(holdout, data, tmp_path / "view")
    return SimpleNamespace(data=data, holdout=holdout, view=view, development=development, tmp=tmp_path)
