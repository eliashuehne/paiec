"""The prequential driver (docs/cl.md, section 5.2).

For every learner: ``start`` on the warm-up, then for each step benchmark t:
score t (phase ``prequential``), then ``observe`` t. Optionally score every
step benchmark again at the end (phase ``end``). All learners see the same
stream and the same pairs, so their scores pair up.

The memory rule (section 5.3) is enforced here: ``observe`` gets a data root
that holds only benchmark t, and only learners whose memory class is ``all``
also get a root with every benchmark seen so far. Sealed data is refused:
streams run on the development view only.

Output in ``runs/cl/streams/<time>_<name>/``: ``config.json``, ``stream.json``,
``pairs.csv`` (appended after every step, so a stopped run keeps its scores),
``steps.csv`` (timings and learner state) and ``summary.csv``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from paiec.pairs import choose_pairs
from paiec.schema import load_benchmark

from .contracts import MEMORY_CLASSES, TaskData
from .dataview import DevView, subset_view
from .final import git_state, score_pairs
from .holdout import Holdout, require_unsealed
from .metrics import pair_alc, summary
from .streams import Stream

ROOT = Path(__file__).resolve().parents[3]
STREAM_DIR = ROOT / "runs" / "cl" / "streams"


def _append(path: Path, frame: pd.DataFrame) -> None:
    if not frame.empty:
        frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def run_stream(
    learners: Mapping[str, object],
    view: DevView,
    stream: Stream,
    holdout: Holdout,
    *,
    pool_sizes: Sequence[str] = ("1", "2"),
    end_scores: bool = False,
    max_pairs: int = 20,
    evaluation_items: int = 200,
    seed: int = 0,
    name: str = "stream",
    config: Mapping | None = None,
    out_dir: Path = STREAM_DIR,
    log=print,
) -> Path:
    """Run every learner over ``stream``; return the run folder."""
    require_unsealed(holdout, [*stream.warmup, *stream.steps])
    for learner_name, learner in learners.items():
        if getattr(learner, "memory", None) not in MEMORY_CLASSES:
            raise ValueError(f"{learner_name}: memory must be one of {MEMORY_CLASSES}")

    run_dir = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
    run_dir.mkdir(parents=True)
    (run_dir / "stream.json").write_text(json.dumps(stream.to_dict(), indent=2))
    (run_dir / "config.json").write_text(json.dumps({
        "name": name, "git": git_state(), "holdout_sha256": holdout.sha256, "view": str(view.data),
        "learners": {n: {"class": type(l).__name__, "memory": l.memory} for n, l in learners.items()},
        "pool_sizes": list(pool_sizes), "end_scores": end_scores, "max_pairs": max_pairs,
        "evaluation_items": evaluation_items, "seed": seed, "warmup": len(stream.warmup),
        "steps": len(stream.steps), **dict(config or {}),
    }, indent=2, default=str))
    pairs_path, steps_path = run_dir / "pairs.csv", run_dir / "steps.csv"
    caps = dict(seed=seed, evaluation_items=evaluation_items)

    def record(learner_name, learner, step, benchmark, phase, seconds):
        state = {key: value for key, value in learner.state().items() if not isinstance(value, (list, dict))}
        _append(steps_path, pd.DataFrame([{"learner": learner_name, "step": step, "benchmark": benchmark,
                                           "phase": phase, "seconds": round(seconds, 2), **state}]))

    warmup = TaskData(tuple(stream.warmup), subset_view(view, stream.warmup))
    for learner_name, learner in learners.items():
        started = time.time()
        learner.start(warmup)
        record(learner_name, learner, -1, "", "start", time.time() - started)
        log(f"{learner_name}: started on {len(stream.warmup)} warm-up benchmarks ({time.time() - started:.0f}s)")

    started = time.time()
    for step, benchmark in enumerate(stream.steps):
        pairs = {benchmark: choose_pairs(load_benchmark(view.data, benchmark), max_subjects=max_pairs)}
        task = TaskData((benchmark,), subset_view(view, [benchmark]))
        history = None
        for learner_name, learner in learners.items():
            frame = score_pairs(learner, pairs, pool_sizes, **caps)
            _append(pairs_path, frame.assign(learner=learner_name, phase="prequential", step=step))
            if learner.memory == "all" and history is None:
                seen = (*stream.warmup, *stream.steps[: step + 1])
                history = TaskData(tuple(seen), subset_view(view, seen))
            observed = time.time()
            learner.observe(task, history if learner.memory == "all" else None)
            record(learner_name, learner, step, benchmark, "observe", time.time() - observed)
        log(f"step {step + 1}/{len(stream.steps)} {benchmark}: {len(pairs[benchmark])} pairs "
            f"({time.time() - started:.0f}s)")

    if end_scores:
        for step, benchmark in enumerate(stream.steps):
            pairs = {benchmark: choose_pairs(load_benchmark(view.data, benchmark), max_subjects=max_pairs)}
            for learner_name, learner in learners.items():
                frame = score_pairs(learner, pairs, pool_sizes, **caps)
                _append(pairs_path, frame.assign(learner=learner_name, phase="end", step=step))
        log(f"end scores done ({time.time() - started:.0f}s)")

    if pairs_path.exists():
        frame = pd.read_csv(pairs_path, dtype={"pool": str, "subject_id": str})
        summary(pair_alc(frame)).to_csv(run_dir / "summary.csv", index=False)
    return run_dir


__all__ = ["STREAM_DIR", "run_stream"]
