"""Scenario S2 on the development view: new systems on benchmarks already seen.

Inside the development view, the newest pairs by subject release date are the
"new systems" (same rule as the sealed S2: ``holdout.select_sealed_subjects``).
Learners start and observe on an *old-systems view*, a copy of the development
view without the new systems, so they never see their answers. The new systems
are scored from the development view.

``run_s2_stream`` scores each benchmark's new systems three times:

* ``before``: before the benchmark is observed (no memory of it);
* ``after``: right after ``observe`` (fresh memory);
* ``end``: after the whole stream (what is left of the memory).

Warm-up benchmarks are observed in ``start``; their new systems are scored
``after`` the warm-up and at the ``end``. Memory gain is after − before;
backward transfer is end − after.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from paiec.pairs import choose_pairs
from paiec.schema import load_benchmark

from .contracts import MEMORY_CLASSES, TaskData
from .dataview import DevView, build_view, load_view, subset_view
from .evaluation import score_mixed
from .final import git_state, score_pairs
from .holdout import Holdout, require_unsealed, scoreable_pairs, select_sealed_subjects
from .metrics import pair_alc, summary
from .streams import Stream

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_S2_VIEW = ROOT / "payload" / "cl" / "dev_s2"
S2_DIR = ROOT / "runs" / "cl" / "s2"


def s2_split(view: DevView, fraction: float = 0.2, max_pairs: int = 20) -> tuple[dict, str]:
    """New subjects per benchmark (newest dated scoreable pairs) and the date cutoff."""
    from paiec.schema import training_benchmarks

    pair_dates = {}
    for benchmark in training_benchmarks(view.data):
        pairs = scoreable_pairs(view.data, benchmark, max_pairs)
        for subject, date in zip(pairs["subject_id"], pairs["release_date"]):
            pair_dates[benchmark, subject] = date if not pd.isna(date) else None
    sealed, cutoff = select_sealed_subjects(pair_dates, fraction)
    return sealed, cutoff.date().isoformat()


def s2_holdout(view: DevView, parent: Holdout, split: dict, cutoff: str, fraction: float) -> Holdout:
    """The split as a holdout of the development view (its sealed subjects are the new systems)."""
    from paiec.schema import training_benchmarks

    holdout = Holdout(
        version="cl_dev_s2_v1", data_revision=view.manifest["revision"],
        rule={"scenario": "dev S2: newest dated scoreable pairs are new systems", "fraction": fraction},
        benchmark_cutoff="", sealed_benchmarks=[], development_benchmarks=training_benchmarks(view.data),
        undated_benchmarks=[], subject_cutoff=cutoff, sealed_subjects=split, groups_sha256=parent.sha256,
    )
    holdout.sha256 = holdout.content_hash()
    return holdout


def build_s2_view(view: DevView, parent: Holdout, root: Path = DEFAULT_S2_VIEW,
                  fraction: float = 0.2) -> tuple[DevView, Holdout]:
    """Build the old-systems view of ``view`` and keep its split in ``root/split.json``."""
    split, cutoff = s2_split(view, fraction)
    holdout = s2_holdout(view, parent, split, cutoff, fraction)
    old = build_view(holdout, view.data, root)
    (Path(root) / "split.json").write_text(json.dumps(asdict(holdout), indent=2, sort_keys=True) + "\n")
    return old, holdout


def load_s2_view(root: Path = DEFAULT_S2_VIEW) -> tuple[DevView, Holdout]:
    holdout = Holdout(**json.loads((Path(root) / "split.json").read_text()))
    if holdout.sha256 != holdout.content_hash():
        raise ValueError(f"{root}/split.json was edited")
    return load_view(holdout, root), holdout


def run_s2_stream(
    learners: Mapping[str, object],
    view: DevView,
    old_view: DevView,
    split: Holdout,
    stream: Stream,
    holdout: Holdout,
    *,
    pool_sizes: Sequence[str] = ("1", "2"),
    run_size: int = 1,
    max_pairs: int = 20,
    evaluation_items: int = 200,
    seed: int = 0,
    name: str = "s2",
    config: Mapping | None = None,
    out_dir: Path = S2_DIR,
    log=print,
) -> Path:
    """Run every learner over ``stream`` on the old-systems view; score new systems before, after, end."""
    require_unsealed(holdout, [*stream.warmup, *stream.steps])
    for learner_name, learner in learners.items():
        if getattr(learner, "memory", None) not in MEMORY_CLASSES:
            raise ValueError(f"{learner_name}: memory must be one of {MEMORY_CLASSES}")
    new = {b: set(s) for b, s in split.sealed_subjects.items()}

    run_dir = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
    run_dir.mkdir(parents=True)
    (run_dir / "stream.json").write_text(json.dumps(stream.to_dict(), indent=2))
    (run_dir / "config.json").write_text(json.dumps({
        "name": name, "git": git_state(), "holdout_sha256": holdout.sha256, "split_sha256": split.sha256,
        "subject_cutoff": split.subject_cutoff, "view": str(view.data), "old_view": str(old_view.data),
        "learners": {n: {"class": type(l).__name__, "memory": l.memory} for n, l in learners.items()},
        "pool_sizes": list(pool_sizes), "run_size": run_size, "max_pairs": max_pairs,
        "evaluation_items": evaluation_items, "seed": seed, **dict(config or {}),
    }, indent=2, default=str))
    pairs_path, steps_log = run_dir / "pairs.csv", run_dir / "steps.jsonl"
    caps = dict(seed=seed, evaluation_items=evaluation_items)
    order = {b: i for i, b in enumerate(stream.steps)}
    order.update({b: -1 for b in stream.warmup})

    def new_pairs(benchmarks):
        chosen = {}
        for b in benchmarks:
            if new.get(b):
                pairs = choose_pairs(load_benchmark(view.data, b), max_subjects=max_pairs)
                chosen[b] = [p for p in pairs if p.subject_id in new[b]]
        return {b: p for b, p in chosen.items() if p}

    def score(phase, benchmarks, position):
        pairs = new_pairs(benchmarks)
        if not pairs:
            return
        for learner_name, learner in learners.items():
            if run_size == 1:
                frame = score_pairs(learner, pairs, pool_sizes, **caps)
            else:
                frame = score_mixed(learner, pairs, pool_sizes, **caps)
            frame = frame.assign(learner=learner_name, phase=phase, position=position,
                                 step=frame["benchmark"].map(order))
            frame.to_csv(pairs_path, mode="a", header=not pairs_path.exists(), index=False)

    def record(learner_name, learner, step, benchmark, phase, seconds):
        state = {k: v for k, v in learner.state().items() if not isinstance(v, (list, dict))}
        with steps_log.open("a") as handle:
            handle.write(json.dumps({"learner": learner_name, "step": step, "benchmark": benchmark,
                                     "phase": phase, "seconds": round(seconds, 2), **state}, default=float) + "\n")

    started = time.time()
    warmup = TaskData(tuple(stream.warmup), subset_view(old_view, stream.warmup))
    for learner_name, learner in learners.items():
        clock = time.time()
        learner.start(warmup)
        record(learner_name, learner, -1, "", "start", time.time() - clock)
    warm = list(stream.warmup)
    for start in range(0, len(warm), max(run_size, 1)):
        score("after", warm[start : start + run_size], -1)
    log(f"warm-up done ({time.time() - started:.0f}s)")

    runs = [stream.steps[i : i + run_size] for i in range(0, len(stream.steps), run_size)]
    for number, run in enumerate(runs):
        score("before", run, number)
        for benchmark in run:
            task = TaskData((benchmark,), subset_view(old_view, [benchmark]))
            history = None
            for learner_name, learner in learners.items():
                if learner.memory == "all" and history is None:
                    seen = (*stream.warmup, *stream.steps[: order[benchmark] + 1])
                    history = TaskData(tuple(seen), subset_view(old_view, seen))
                clock = time.time()
                learner.observe(task, history if learner.memory == "all" else None)
                record(learner_name, learner, order[benchmark], benchmark, "observe", time.time() - clock)
        score("after", run, number)
        log(f"run {number + 1}/{len(runs)} ({time.time() - started:.0f}s)")

    everything = [*warm, *stream.steps]
    for start in range(0, len(everything), max(run_size, 1)):
        score("end", everything[start : start + run_size], len(runs))
    log(f"end scores done ({time.time() - started:.0f}s)")

    if steps_log.exists():
        pd.read_json(steps_log, lines=True).to_csv(run_dir / "steps.csv", index=False)
    if pairs_path.exists():
        frame = pd.read_csv(pairs_path, dtype={"pool": str, "subject_id": str})
        summary(pair_alc(frame)).to_csv(run_dir / "summary.csv", index=False)
    return run_dir


def memory_effects(alc: pd.Series) -> pd.DataFrame:
    """Per learner and pool: memory gain (after − before) and backward transfer (end − after)."""
    def phase(name):
        if name not in alc.index.get_level_values("phase"):  # e.g. no stream benchmark has new systems
            return pd.Series(dtype=float, index=alc.xs("end", level="phase").droplevel("step").index[:0])
        return alc.xs(name, level="phase").droplevel("step")

    before, after, end = phase("before"), phase("after"), phase("end")
    rows = []
    for (learner, pool), part in after.groupby(level=["learner", "pool"]):
        b = before.reindex(part.index).dropna()
        e = end.reindex(part.index).dropna()
        rows.append({"learner": learner, "pool": pool,
                     "gain": float((part.loc[b.index] - b).mean()) if len(b) else float("nan"),
                     "gain_pairs": len(b), "bwt": float((e - part.loc[e.index]).mean()),
                     "bwt_pairs": len(e)})
    return pd.DataFrame(rows)


__all__ = ["DEFAULT_S2_VIEW", "build_s2_view", "load_s2_view", "memory_effects", "run_s2_stream", "s2_split"]
