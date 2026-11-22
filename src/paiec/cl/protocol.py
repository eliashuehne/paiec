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
``steps.jsonl`` (timings and learner state, appended; ``steps.csv`` at the end)
and ``summary.csv``.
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
from .evaluation import score_mixed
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
    run_size: int = 1,
    end_scores: bool = False,
    max_pairs: int = 20,
    evaluation_items: int = 200,
    seed: int = 0,
    name: str = "stream",
    config: Mapping | None = None,
    out_dir: Path = STREAM_DIR,
    log=print,
) -> Path:
    """Run every learner over ``stream``; return the run folder.

    ``run_size`` R groups consecutive steps into mixed runs: the R benchmarks
    are scored together, every target seeing the labels of all R (see
    ``paiec.cl.evaluation``), then observed one by one in stream order.
    """
    if run_size < 1:
        raise ValueError("run_size must be at least 1")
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
        "pool_sizes": list(pool_sizes), "run_size": run_size, "end_scores": end_scores, "max_pairs": max_pairs,
        "evaluation_items": evaluation_items, "seed": seed, "warmup": len(stream.warmup),
        "steps": len(stream.steps), **dict(config or {}),
    }, indent=2, default=str))
    pairs_path, steps_path = run_dir / "pairs.csv", run_dir / "steps.csv"
    caps = dict(seed=seed, evaluation_items=evaluation_items)

    steps_log = run_dir / "steps.jsonl"

    def record(learner_name, learner, step, benchmark, phase, seconds):
        # Learners log different state fields, so rows go to JSON lines; steps.csv is written at the end.
        state = {key: value for key, value in learner.state().items() if not isinstance(value, (list, dict))}
        row = {"learner": learner_name, "step": step, "benchmark": benchmark, "phase": phase,
               "seconds": round(seconds, 2), **state}
        with steps_log.open("a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")

    warmup = TaskData(tuple(stream.warmup), subset_view(view, stream.warmup))
    for learner_name, learner in learners.items():
        started = time.time()
        learner.start(warmup)
        record(learner_name, learner, -1, "", "start", time.time() - started)
        log(f"{learner_name}: started on {len(stream.warmup)} warm-up benchmarks ({time.time() - started:.0f}s)")

    def load(benchmarks):
        return {b: choose_pairs(load_benchmark(view.data, b), max_subjects=max_pairs) for b in benchmarks}

    def score(learner, pairs):
        if run_size == 1:
            return score_pairs(learner, pairs, pool_sizes, **caps)
        return score_mixed(learner, pairs, pool_sizes, **caps)

    step_of = {benchmark: step for step, benchmark in enumerate(stream.steps)}
    runs = [stream.steps[start : start + run_size] for start in range(0, len(stream.steps), run_size)]
    started = time.time()
    for run_number, run in enumerate(runs):
        pairs = load(run)
        for learner_name, learner in learners.items():
            frame = score(learner, pairs)
            if not frame.empty:
                frame = frame.assign(learner=learner_name, phase="prequential", run=run_number,
                                     step=frame["benchmark"].map(step_of))
            _append(pairs_path, frame)
        for benchmark in run:
            step = step_of[benchmark]
            task = TaskData((benchmark,), subset_view(view, [benchmark]))
            history = None
            for learner_name, learner in learners.items():
                if learner.memory == "all" and history is None:
                    seen = (*stream.warmup, *stream.steps[: step + 1])
                    history = TaskData(tuple(seen), subset_view(view, seen))
                observed = time.time()
                learner.observe(task, history if learner.memory == "all" else None)
                record(learner_name, learner, step, benchmark, "observe", time.time() - observed)
        log(f"run {run_number + 1}/{len(runs)} {', '.join(run)}: "
            f"{sum(map(len, pairs.values()))} pairs ({time.time() - started:.0f}s)")

    if end_scores:
        for run_number, run in enumerate(runs):
            pairs = load(run)
            for learner_name, learner in learners.items():
                frame = score(learner, pairs)
                if not frame.empty:
                    frame = frame.assign(learner=learner_name, phase="end", run=run_number,
                                         step=frame["benchmark"].map(step_of))
                _append(pairs_path, frame)
        log(f"end scores done ({time.time() - started:.0f}s)")

    if steps_log.exists():
        pd.read_json(steps_log, lines=True).to_csv(steps_path, index=False)
    if pairs_path.exists():
        frame = pd.read_csv(pairs_path, dtype={"pool": str, "subject_id": str})
        summary(pair_alc(frame)).to_csv(run_dir / "summary.csv", index=False)
    return run_dir


__all__ = ["STREAM_DIR", "run_stream"]
