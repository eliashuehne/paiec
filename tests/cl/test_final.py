"""Final scoring: refused without final=True, trains on the view only, logs every look."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from paiec.cl.dataview import build_view
from paiec.cl.final import lfhl_variants, run_final, run_final_stream, scenario_pairs
from paiec.cl.holdout import Holdout, SealedDataError
from paiec.predictors import ConstantPredictor

REVISION = "rev0"
ITEMS = [f"i{n:03d}" for n in range(100)]


def _write_benchmark(root, name, subjects, seed):
    directory = root / name / "formatted_tables"
    directory.mkdir(parents=True)
    pd.DataFrame([{"benchmark_id": name, "response_type": "binary", "granularity": "item",
                   "release": "public"}]).to_parquet(directory / "benchmarks.parquet")
    pd.DataFrame({"item_id": ITEMS, "content": [f"{name} question {i}" for i in ITEMS],
                  "item_features": ""}).to_parquet(directory / "items.parquet")
    pd.DataFrame({"subject_id": subjects, "display_name": subjects}).to_parquet(directory / "subjects.parquet")
    rng = np.random.default_rng(seed)
    pd.DataFrame([{"subject_id": s, "item_id": i, "response": float(rng.integers(2)), "trial": 1,
                   "interactors": ""} for s in subjects for i in ITEMS]).to_parquet(directory / "responses.parquet")


@pytest.fixture
def setup(tmp_path):
    data = tmp_path / "payload" / "data"
    _write_benchmark(data, "old", ["s1", "s2", "future1", "future2"], 0)
    _write_benchmark(data, "plain", ["p1", "p2"], 1)
    _write_benchmark(data, "new", ["n1", "n2", "n3"], 2)
    (data / "manifest.json").write_text(json.dumps({"revision": REVISION}))
    holdout = Holdout(
        version="cl_holdout_v1", data_revision=REVISION, rule={}, benchmark_cutoff="2025-01-01",
        sealed_benchmarks=["new"], development_benchmarks=["old", "plain"], undated_benchmarks=[],
        subject_cutoff="2025-01-01", sealed_subjects={"old": ["future1", "future2"]}, groups_sha256="g",
    )
    holdout.sha256 = holdout.content_hash()
    view = build_view(holdout, data, tmp_path / "view")
    return SimpleNamespace(data=data, holdout=holdout, view=view, out=tmp_path / "final",
                           log=tmp_path / "final_log.jsonl")


def _constant_fit(calls):
    def fit(data, benchmarks):
        calls.append((data, list(benchmarks)))
        return ConstantPredictor(0.5)
    return fit


def _run(setup, calls, **kwargs):
    return run_final(setup.holdout, setup.view, setup.data, _constant_fit(calls),
                     lambda model: [("constant", lambda p: None)], pool_sizes=["1", "all"],
                     out_dir=setup.out, log_path=setup.log, **kwargs)


def test_refuses_without_final_and_leaves_no_trace(setup):
    calls = []
    with pytest.raises(SealedDataError):
        _run(setup, calls, final=False)
    assert calls == [] and not setup.log.exists() and not setup.out.exists()


def test_fits_on_view_and_scores_only_sealed_pairs(setup):
    calls = []
    table, summary, run_dir = _run(setup, calls, final=True)
    assert calls == [(setup.view.data, ["old", "plain"])]
    s1 = table[table["scenario"] == "s1"]
    s2 = table[table["scenario"] == "s2"]
    assert set(s1["benchmark"]) == {"new"} and set(s1["subject_id"]) == {"n1", "n2", "n3"}
    assert set(s2["benchmark"]) == {"old"} and set(s2["subject_id"]) == {"future1", "future2"}
    assert np.allclose(summary["ALC"], 0.25)
    assert set(summary["pool"]) == {"1", "all"}
    assert (run_dir / "pairs.csv").is_file() and (run_dir / "summary.csv").is_file()
    config = json.loads((run_dir / "config.json").read_text())
    assert config["holdout_sha256"] == setup.holdout.sha256 and config["train_benchmarks"] == 2


def test_every_look_is_logged(setup):
    _run(setup, [], final=True, name="first")
    _run(setup, [], final=True, name="second", scenarios=["s1"])
    events = [json.loads(line) for line in setup.log.read_text().splitlines()]
    assert [(e["event"], e["name"]) for e in events] == [
        ("started", "first"), ("finished", "first"), ("started", "second"), ("finished", "second")]
    assert {row["scenario"] for row in events[3]["summary"]} == {"s1"}


def test_refuses_a_view_that_contains_sealed_benchmarks(setup):
    (setup.view.data / "new").symlink_to(setup.data / "new", target_is_directory=True)
    with pytest.raises(SealedDataError):
        _run(setup, [], final=True)


def test_s2_pairs_are_the_sealed_subjects_only(setup):
    pairs = scenario_pairs(setup.holdout, setup.data, "s2")
    assert {b: [p.subject_id for p in ps] for b, ps in pairs.items()} == {"old": ["future1", "future2"]}
    with pytest.raises(ValueError):
        scenario_pairs(setup.holdout, setup.data, "s3")


def test_lfhl_variants_switch_start_and_clear_caches():
    model = SimpleNamespace(level=0.1, shift=0.2, scale=0.75, _posteriors={"k": 1},
                            _labeled=object(), _labeled_size=3, _pools={"b": 1})
    (trained_name, trained), (calibrated_name, calibrated) = lfhl_variants(model, 0.35)
    assert (trained_name, calibrated_name) == ("lfhl", "lfhl_start035")
    calibrated(model)
    assert math.isclose(model.level, math.log(0.35 / 0.65)) and model.shift == 0 and model.scale == 0
    assert model._posteriors == {} and model._pools == {} and model._labeled is None
    trained(model)
    assert (model.level, model.shift, model.scale) == (0.1, 0.2, 0.75)


class Recorder:
    """A constant learner that records what it observes."""

    memory = "parameters"

    def __init__(self):
        self.seen, self.scored_after = [], {}

    def start(self, warmup):
        self.seen += list(warmup.benchmarks)

    def observe(self, task, history):
        self.seen += list(task.benchmarks)

    def __call__(self, subject, item, labeled):
        self.scored_after.setdefault(item["benchmark_id"], len(self.seen))
        return 0.5

    def state(self):
        return {}


def test_final_stream_scores_s2_then_s1_before_observing_it(setup):
    from paiec.cl.dataview import DevView
    from paiec.cl.streams import Stream

    (setup.data.parent / "cache").mkdir(exist_ok=True)
    full = DevView(setup.data.parent, {"revision": REVISION})
    stream = Stream("chronological", 0, ("plain",), ("old",))
    learner = Recorder()
    with pytest.raises(SealedDataError):
        run_final_stream(setup.holdout, setup.view, full, stream, {"r": learner}, final=False,
                         out_dir=setup.out, log_path=setup.log)
    assert not setup.log.exists()
    table, summary, run_dir = run_final_stream(
        setup.holdout, setup.view, full, stream, {"r": learner}, final=True, pool_sizes=["1"],
        out_dir=setup.out, log_path=setup.log, log=lambda *_: None)
    assert learner.seen == ["plain", "old", "new"]  # the sealed benchmark is observed last
    assert learner.scored_after == {"old": 2, "new": 2}  # both scored before "new" was observed
    assert set(table.loc[table["scenario"] == "s2", "subject_id"]) == {"future1", "future2"}
    assert set(table.loc[table["scenario"] == "s1", "benchmark"]) == {"new"}
    assert [json.loads(line)["event"] for line in setup.log.read_text().splitlines()] == ["started", "finished"]
