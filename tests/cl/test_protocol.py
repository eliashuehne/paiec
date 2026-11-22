"""The prequential driver: no look-ahead, the memory rule, outputs; the reference learners; metrics."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from paiec.cl.contracts import TaskData
from paiec.cl.dataview import subset_view
from paiec.cl.holdout import SealedDataError
from paiec.cl.learners import FrozenLfHL, RefitLfHL
from paiec.cl.metrics import cluster_bootstrap, compare, end_change, pair_alc, step_curve, summary
from paiec.cl.protocol import run_stream
from paiec.cl.registry import build
from paiec.cl.streams import Stream
from paiec.prior import cache_dir as prior_cache_dir
from paiec.schema import training_benchmarks


@dataclass
class Spy:
    """Records every call; predicts 0.5."""

    memory: ClassVar[str] = "parameters"
    events: list = field(default_factory=list)

    def start(self, warmup):
        self.events.append(("start", warmup.benchmarks, training_benchmarks(warmup.data_root)))

    def __call__(self, subject, item, labeled):
        event = ("score", item["benchmark_id"])
        if not self.events or self.events[-1] != event:
            self.events.append(event)
        return 0.5

    def observe(self, task, history):
        self.events.append(("observe", task.benchmarks, training_benchmarks(task.data_root), history))

    def state(self):
        return {"state_floats": 0}


@dataclass
class HistorySpy(Spy):
    memory: ClassVar[str] = "all"


def _stream(setup):
    return Stream("chronological", 0, ("d0", "d1"), ("d2", "d3", "d4", "d5"))


def _run(setup, learners, **kwargs):
    return run_stream(learners, setup.view, _stream(setup), setup.holdout, out_dir=setup.tmp / "runs",
                      log=lambda *_: None, **kwargs)


def test_each_benchmark_is_scored_before_it_is_observed(dev_setup):
    spy = Spy()
    _run(dev_setup, {"spy": spy})
    assert spy.events[0] == ("start", ("d0", "d1"), ["d0", "d1"])
    rest = spy.events[1:]
    for step, benchmark in enumerate(("d2", "d3", "d4", "d5")):
        assert rest[2 * step] == ("score", benchmark)
        assert rest[2 * step + 1][:2] == ("observe", (benchmark,))


def test_memory_rule_task_holds_only_the_current_benchmark(dev_setup):
    spy, keeper = Spy(), HistorySpy()
    _run(dev_setup, {"spy": spy, "keeper": keeper})
    observed = [event for event in spy.events if event[0] == "observe"]
    assert all(event[2] == list(event[1]) and event[3] is None for event in observed)
    histories = [event[3] for event in keeper.events if event[0] == "observe"]
    assert [h.benchmarks for h in histories] == [
        ("d0", "d1", "d2"), ("d0", "d1", "d2", "d3"), ("d0", "d1", "d2", "d3", "d4"),
        ("d0", "d1", "d2", "d3", "d4", "d5")]
    assert training_benchmarks(histories[-1].data_root) == ["d0", "d1", "d2", "d3", "d4", "d5"]


def test_outputs_pair_up_and_end_scores_are_added(dev_setup):
    run_dir = _run(dev_setup, {"a": Spy(), "b": Spy()}, end_scores=True)
    frame = pd.read_csv(run_dir / "pairs.csv", dtype={"pool": str, "subject_id": str})
    assert set(frame["phase"]) == {"prequential", "end"} and set(frame["pool"]) == {"1", "2"}
    alc = pair_alc(frame)
    assert np.allclose(alc, 0.25)
    result = compare(alc, "a", "b", pool="2")
    assert result["mean"] == 0 and result["pairs"] == 8 and result["benchmarks"] == 4
    assert np.allclose(end_change(alc)["mean"], 0)
    steps = pd.read_csv(run_dir / "steps.csv")
    assert list(steps[steps["learner"] == "a"]["phase"]) == ["start"] + ["observe"] * 4
    config = json.loads((run_dir / "config.json").read_text())
    assert config["learners"]["a"]["memory"] == "parameters" and config["steps"] == 4
    assert (run_dir / "summary.csv").is_file()


def test_steps_table_keeps_different_state_fields(dev_setup):
    @dataclass
    class Rich(Spy):
        def state(self):
            return {"state_floats": 1, "extra": 2.5}

    run_dir = _run(dev_setup, {"plain": Spy(), "rich": Rich()})
    steps = pd.read_csv(run_dir / "steps.csv")
    assert steps.loc[steps["learner"] == "rich", "extra"].eq(2.5).all()
    assert steps.loc[steps["learner"] == "plain", "extra"].isna().all()


def test_refuses_sealed_benchmarks_and_unknown_memory(dev_setup):
    stream = Stream("chronological", 0, ("d0",), ("d1", "sealed"))
    with pytest.raises(SealedDataError):
        run_stream({"spy": Spy()}, dev_setup.view, stream, dev_setup.holdout, out_dir=dev_setup.tmp / "r")

    class NoMemory(Spy):
        memory = "everything"
    with pytest.raises(ValueError):
        _run(dev_setup, {"bad": NoMemory()})


def test_subset_views_share_the_view_cache_and_are_reused(dev_setup):
    first = subset_view(dev_setup.view, ["d3", "d1"])
    assert first == subset_view(dev_setup.view, ["d1", "d3"])
    assert training_benchmarks(first) == ["d1", "d3"]
    assert prior_cache_dir(first).parent.resolve() == dev_setup.view.cache.resolve()
    assert json.loads((first / "manifest.json").read_text())["revision"] == "rev0"
    with pytest.raises(ValueError):
        subset_view(dev_setup.view, ["sealed"])


class _Model:
    def __init__(self, benchmarks):
        self.benchmarks, self.level, self.tau = tuple(benchmarks), 0.0, 1.0

    def __call__(self, subject, item, labeled):
        return 0.5


def _fake_fit(calls):
    def fit(data_root, benchmarks):
        calls.append(tuple(benchmarks))
        return _Model(benchmarks)
    return fit


def test_frozen_never_refits_and_refit_uses_history_every_k(dev_setup):
    frozen_calls, refit_calls = [], []
    frozen, refit = FrozenLfHL(fit=_fake_fit(frozen_calls)), RefitLfHL(fit=_fake_fit(refit_calls), refit_every=2)
    _run(dev_setup, {"frozen": frozen, "refit": refit})
    assert frozen_calls == [("d0", "d1")]
    assert refit_calls == [("d0", "d1"), ("d0", "d1", "d2", "d3"), ("d0", "d1", "d2", "d3", "d4", "d5")]
    assert refit.state()["refits"] == 2 and refit.state()["trained_on"] == 6
    assert frozen.state()["state_floats"] == 2
    with pytest.raises(ValueError):
        refit.observe(TaskData(("d2",), dev_setup.view.data), None)


def test_registry_builds_fresh_learners():
    a, b = build("refit_lfhl", refit_every=5), build("refit_lfhl")
    assert a is not b and a.refit_every == 5 and b.refit_every == 10 and a.memory == "all"
    with pytest.raises(KeyError):
        build("nope")


def _frame():
    rows = []
    for learner, p in (("good", 0.6), ("ref", 0.5)):
        for benchmark in ("x", "y"):
            for subject in ("s1", "s2"):
                for budget in (0, 1, 3, 7, 15, 31):
                    rows.append({"learner": learner, "phase": "prequential", "pool": "1", "step": 0,
                                 "benchmark": benchmark, "subject_id": subject, "budget": budget,
                                 "brier": (1 - p) ** 2})
    return pd.DataFrame(rows)


def test_metrics_compare_curve_and_bootstrap():
    alc = pair_alc(_frame())
    assert np.isclose(summary(alc).set_index("learner").loc["good", "ALC"], 0.16)
    result = compare(alc, "good", "ref")
    assert np.isclose(result["mean"], 0.16 - 0.25) and result["benchmarks_better"] == 2
    curve = step_curve(alc)
    assert set(curve.columns) >= {"learner", "step", "alc", "pairs", "running_alc"}
    diff = pd.Series([0.1, -0.2, 0.3], index=pd.Index(["a", "b", "c"], name="benchmark"))
    assert cluster_bootstrap(diff) == cluster_bootstrap(diff)
