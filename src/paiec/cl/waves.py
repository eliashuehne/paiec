"""Benchmarks that come back several times with newer systems (docs/cl.md, section 7.5).

Every system of a development benchmark goes to a *wave* by its release date:
wave 0 is the oldest systems (and the undated ones), the last wave the newest.
The cut dates are quantiles of the dated scoreable pairs (as the S2 rule).

``run_wave_stream`` runs one stream in passes:

* pass 0: ``start`` on the warm-up and ``observe`` of every step, with the
  systems of wave 0 only (``upto0`` view); nothing is scored;
* pass w >= 1: for each run of benchmarks (warm-up first, then the steps),
  score the wave-w systems with the memory as it is (phase ``wave<w>``), then
  ``observe`` the run again with the wave-w systems only (``only<w>`` view).

A learner of memory class ``all`` observes all systems up to wave w instead
(``upto<w>`` view): the reference that keeps every past label.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from paiec.pairs import choose_pairs
from paiec.schema import load_benchmark, training_benchmarks

from .contracts import MEMORY_CLASSES, TaskData
from .dataview import DevView, build_view, load_view, subset_view
from .evaluation import score_mixed
from .final import git_state, score_pairs
from .holdout import Holdout, known_date, parse_date, require_unsealed, scoreable_pairs
from .metrics import pair_alc, summary
from .streams import Stream

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WAVE_VIEWS = ROOT / "payload" / "cl" / "dev_waves"
WAVES_DIR = ROOT / "runs" / "cl" / "waves"


@dataclass
class WaveSplit:
    """Wave of every system, per benchmark, and the cut dates."""

    cuts: list[str]
    waves: dict  # benchmark -> {subject_id: wave}

    @property
    def count(self) -> int:
        return len(self.cuts) + 1

    def subjects(self, benchmark: str, keep) -> list[str]:
        return sorted(s for s, w in self.waves.get(benchmark, {}).items() if keep(w))


def wave_of(date, cuts: Sequence[pd.Timestamp]) -> int:
    if not known_date(date):
        return 0
    return sum(date >= cut for cut in cuts)


def wave_cuts(dates: Sequence, fractions: Sequence[float]) -> list[pd.Timestamp]:
    """For each fraction, the earliest date with at least that fraction of ``dates`` before it."""
    ordered = sorted(pd.Timestamp(d) for d in dates)
    cuts = []
    for fraction in fractions:
        if not 0 < fraction < 1:
            raise ValueError("fractions must be in (0, 1)")
        cut = next((d for d in sorted(set(ordered)) if sum(x < d for x in ordered) >= fraction * len(ordered)), None)
        if cut is None or (cuts and cut <= cuts[-1]):
            raise ValueError(f"no distinct cut date for fraction {fraction}")
        cuts.append(cut)
    return cuts


def wave_split(view: DevView, fractions: Sequence[float] = (1 / 3, 2 / 3), max_pairs: int = 20) -> WaveSplit:
    """Cut dates at ``fractions`` of the dated scoreable pairs; every system gets a wave."""
    benchmarks = training_benchmarks(view.data)
    dates = []
    for benchmark in benchmarks:
        pairs = scoreable_pairs(view.data, benchmark, max_pairs)
        dates += [d for d in pairs["release_date"] if known_date(d)]
    if not dates:
        raise ValueError("no dated scoreable pairs")
    cuts = wave_cuts(dates, fractions)
    waves = {}
    for benchmark in benchmarks:
        subjects = load_benchmark(view.data, benchmark).subjects
        waves[benchmark] = {str(s): wave_of(parse_date(subjects.loc[s].get("release_date")), cuts)
                            for s in subjects.index}
    return WaveSplit([c.date().isoformat() for c in cuts], waves)


def _wave_holdout(view: DevView, parent: Holdout, split: WaveSplit, name: str, keep) -> Holdout:
    """A holdout of the development view whose sealed subjects are the systems outside ``keep``."""
    benchmarks = training_benchmarks(view.data)
    sealed = {b: split.subjects(b, lambda w: not keep(w)) for b in benchmarks}
    holdout = Holdout(
        version="cl_dev_waves_v1", data_revision=view.manifest["revision"],
        rule={"scenario": f"dev waves: {name}", "cuts": split.cuts}, benchmark_cutoff="",
        sealed_benchmarks=[], development_benchmarks=benchmarks, undated_benchmarks=[],
        subject_cutoff=split.cuts[0], sealed_subjects={b: s for b, s in sealed.items() if s},
        groups_sha256=parent.sha256,
    )
    holdout.sha256 = holdout.content_hash()
    return holdout


def wave_view_names(count: int) -> list[str]:
    return [f"upto{w}" for w in range(count - 1)] + [f"only{w}" for w in range(1, count)]


def _keep(name: str):
    wave = int(name.removeprefix("upto").removeprefix("only"))
    return (lambda w: w <= wave) if name.startswith("upto") else (lambda w: w == wave)


def build_wave_views(view: DevView, parent: Holdout, root: Path = DEFAULT_WAVE_VIEWS,
                     fractions: Sequence[float] = (1 / 3, 2 / 3)) -> tuple[dict, WaveSplit]:
    """Build the ``upto<w>`` and ``only<w>`` views under ``root``; keep the split in ``root/waves.json``."""
    split = wave_split(view, fractions)
    root = Path(root)
    views, holdouts = {}, {}
    for name in wave_view_names(split.count):
        holdouts[name] = _wave_holdout(view, parent, split, name, _keep(name))
        views[name] = build_view(holdouts[name], view.data, root / name)
    (root / "waves.json").write_text(json.dumps(
        {"split": asdict(split), "holdouts": {n: asdict(h) for n, h in holdouts.items()}},
        indent=1, sort_keys=True) + "\n")
    return views, split


def load_wave_views(root: Path = DEFAULT_WAVE_VIEWS) -> tuple[dict, WaveSplit]:
    saved = json.loads((Path(root) / "waves.json").read_text())
    split = WaveSplit(**saved["split"])
    views = {}
    for name, fields in saved["holdouts"].items():
        holdout = Holdout(**fields)
        if holdout.sha256 != holdout.content_hash():
            raise ValueError(f"{root}/waves.json was edited")
        views[name] = load_view(holdout, Path(root) / name)
    return views, split


def run_wave_stream(
    learners: Mapping[str, object],
    view: DevView,
    views: Mapping[str, DevView],
    split: WaveSplit,
    stream: Stream,
    holdout: Holdout,
    *,
    pool_sizes: Sequence[str] = ("1", "2"),
    run_size: int = 1,
    max_pairs: int = 20,
    evaluation_items: int = 200,
    seed: int = 0,
    name: str = "waves",
    config: Mapping | None = None,
    out_dir: Path = WAVES_DIR,
    log=print,
) -> Path:
    """Run every learner over ``stream`` in passes, one for each wave; score each wave before observing it."""
    require_unsealed(holdout, [*stream.warmup, *stream.steps])
    for learner_name, learner in learners.items():
        if getattr(learner, "memory", None) not in MEMORY_CLASSES:
            raise ValueError(f"{learner_name}: memory must be one of {MEMORY_CLASSES}")

    run_dir = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
    run_dir.mkdir(parents=True)
    (run_dir / "stream.json").write_text(json.dumps(stream.to_dict(), indent=2))
    (run_dir / "config.json").write_text(json.dumps({
        "name": name, "git": git_state(), "holdout_sha256": holdout.sha256, "cuts": split.cuts,
        "view": str(view.data), "views": {n: str(v.data) for n, v in views.items()},
        "learners": {n: {"class": type(l).__name__, "memory": l.memory} for n, l in learners.items()},
        "pool_sizes": list(pool_sizes), "run_size": run_size, "max_pairs": max_pairs,
        "evaluation_items": evaluation_items, "seed": seed, **dict(config or {}),
    }, indent=2, default=str))
    pairs_path, steps_log = run_dir / "pairs.csv", run_dir / "steps.jsonl"
    caps = dict(seed=seed, evaluation_items=evaluation_items)
    everything = [*stream.warmup, *stream.steps]
    order = {b: i for i, b in enumerate(stream.steps)} | {b: -1 for b in stream.warmup}

    def wave_pairs(benchmarks, wave):
        chosen = {}
        for b in benchmarks:
            members = set(split.subjects(b, lambda w: w == wave))
            if members:
                pairs = [p for p in choose_pairs(load_benchmark(view.data, b), max_subjects=max_pairs)
                         if str(p.subject_id) in members]
                if pairs:
                    chosen[b] = pairs
        return chosen

    def score(wave, benchmarks):
        pairs = wave_pairs(benchmarks, wave)
        if not pairs:
            return
        for learner_name, learner in learners.items():
            scorer = score_pairs if run_size == 1 else score_mixed
            frame = scorer(learner, pairs, pool_sizes, **caps)
            frame = frame.assign(learner=learner_name, phase=f"wave{wave}", wave=wave,
                                 step=frame["benchmark"].map(order))
            frame.to_csv(pairs_path, mode="a", header=not pairs_path.exists(), index=False)

    def record(learner_name, learner, wave, benchmark, seconds):
        state = {k: v for k, v in learner.state().items() if not isinstance(v, (list, dict))}
        with steps_log.open("a") as handle:
            handle.write(json.dumps({"learner": learner_name, "wave": wave, "step": order.get(benchmark, -1),
                                     "benchmark": benchmark, "seconds": round(seconds, 2), **state},
                                    default=float) + "\n")

    def observe(benchmark, wave):
        incremental = views["upto0"] if wave == 0 else views[f"only{wave}"]
        cumulative = views["upto0"] if wave == 0 else views.get(f"upto{wave}", view)
        for learner_name, learner in learners.items():
            source = cumulative if learner.memory == "all" else incremental
            task = TaskData((benchmark,), subset_view(source, [benchmark]))
            clock = time.time()
            learner.observe(task, task if learner.memory == "all" else None)
            record(learner_name, learner, wave, benchmark, time.time() - clock)

    started = time.time()
    warmup = TaskData(tuple(stream.warmup), subset_view(views["upto0"], stream.warmup))
    for learner_name, learner in learners.items():
        clock = time.time()
        learner.start(warmup)
        record(learner_name, learner, 0, "", time.time() - clock)
    for benchmark in stream.steps:
        observe(benchmark, 0)
    log(f"pass 0 done ({time.time() - started:.0f}s)")

    runs = [everything[i : i + run_size] for i in range(0, len(everything), max(run_size, 1))]
    for wave in range(1, split.count):
        for run in runs:
            score(wave, run)
            for benchmark in run:
                observe(benchmark, wave)
        log(f"pass {wave} done ({time.time() - started:.0f}s)")

    if steps_log.exists():
        pd.read_json(steps_log, lines=True).to_csv(run_dir / "steps.csv", index=False)
    if pairs_path.exists():
        frame = pd.read_csv(pairs_path, dtype={"pool": str, "subject_id": str})
        summary(pair_alc(frame)).to_csv(run_dir / "summary.csv", index=False)
    return run_dir


__all__ = ["DEFAULT_WAVE_VIEWS", "WaveSplit", "wave_cuts", "build_wave_views", "load_wave_views", "run_wave_stream",
           "wave_split"]
