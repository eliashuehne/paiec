"""Final scoring on the sealed held-out test.

A model is fitted on the development view only, then scored once on:

* S1: every sealed benchmark (pairs chosen as in ``scripts/run_eval.py``);
* S2: the sealed future systems of development benchmarks. They share labels
  only with each other: the model gets no labels from the older systems.

Every look at the held-out test is recorded in ``final_log.jsonl``, once when
it starts and once when it finishes, with the git commit, the holdout and view
hashes and the summary. Nothing runs without ``final=True``.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from paiec.evaluate import evaluate
from paiec.metrics import brier_alc
from paiec.pairs import choose_pairs
from paiec.schema import load_benchmark, training_benchmarks

from .dataview import DevView
from .holdout import Holdout, SealedDataError, require_unsealed

ROOT = Path(__file__).resolve().parents[3]
FINAL_DIR = ROOT / "runs" / "cl" / "final"
FINAL_LOG = ROOT / "runs" / "cl" / "final_log.jsonl"
SCENARIOS = ("s1", "s2")

Variant = tuple[str, Callable[[object], None]]


def scenario_pairs(holdout: Holdout, data_root, scenario: str, max_pairs: int = 20) -> dict[str, list]:
    """The sealed pairs of one scenario, by benchmark, read from the full data."""
    if scenario == "s1":
        return {b: choose_pairs(load_benchmark(data_root, b), max_subjects=max_pairs)
                for b in holdout.sealed_benchmarks}
    if scenario == "s2":
        chosen = {}
        for benchmark, subjects in holdout.sealed_subjects.items():
            wanted = set(subjects)
            pairs = choose_pairs(load_benchmark(data_root, benchmark), max_subjects=max_pairs)
            chosen[benchmark] = [pair for pair in pairs if pair.subject_id in wanted]
        return chosen
    raise ValueError(f"unknown scenario {scenario!r}; use one of {SCENARIOS}")


def score_pairs(
    predictor,
    pairs_by_benchmark: dict[str, list],
    pool_sizes: Sequence[str],
    *,
    seed: int = 0,
    evaluation_items: int = 200,
) -> pd.DataFrame:
    """Score every benchmark at every pool size ('1', '2', ..., 'all'), as run_eval does."""
    frames = []
    for benchmark in sorted(pairs_by_benchmark):
        pairs = pairs_by_benchmark[benchmark]
        if not pairs:
            continue
        for pool in pool_sizes:
            result = evaluate(pairs, predictor, seed=seed, evaluation_items=evaluation_items,
                              pool_size=None if pool == "all" else int(pool))
            frames.append(result.frame.assign(pool=str(pool)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarise(frame: pd.DataFrame, keys: Sequence[str] = ("variant", "scenario", "pool")) -> pd.DataFrame:
    """Equal-weight mean over pairs of the Brier curve and ALC for each group."""
    rows = []
    for group, part in frame.groupby(list(keys)):
        curves = part.pivot_table(index=["benchmark", "subject_id"], columns="budget", values="brier")
        alc = curves.apply(lambda row: brier_alc(row.to_dict()), axis=1)
        row = dict(zip(keys, group))
        row.update({f"B{b}": curves[b].mean() for b in curves.columns})
        row.update({"ALC": alc.mean(), "pairs": len(alc), "benchmarks": part["benchmark"].nunique()})
        rows.append(row)
    return pd.DataFrame(rows)


def git_state(root: Path = ROOT) -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def _log(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def run_final(
    holdout: Holdout,
    view: DevView,
    data_root,
    fit: Callable[[Path, list[str]], object],
    variants: Callable[[object], Sequence[Variant]],
    *,
    final: bool,
    scenarios: Sequence[str] = SCENARIOS,
    pool_sizes: Sequence[str] = ("1", "2", "5", "all"),
    max_pairs: int = 20,
    evaluation_items: int = 200,
    seed: int = 0,
    name: str = "final",
    note: str = "",
    out_dir: Path = FINAL_DIR,
    log_path: Path = FINAL_LOG,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Fit on the view, score the sealed scenarios, write results and log the look.

    ``fit(view_data, development_benchmarks)`` returns a predictor;
    ``variants(predictor)`` lists ``(name, apply)`` pairs, and each ``apply``
    sets the fitted predictor up before scoring. Returns pairs, summary, run folder.
    """
    sealed_pairs = [(b, s) for b, subjects in holdout.sealed_subjects.items() for s in subjects]
    try:
        require_unsealed(holdout, holdout.sealed_benchmarks, sealed_pairs, final=final)
    except SealedDataError as error:
        raise SealedDataError(f"refusing to score the held-out test: {error}") from None

    train = training_benchmarks(view.data)
    if set(train) & set(holdout.sealed_benchmarks):
        raise SealedDataError("the development view contains sealed benchmarks; rebuild it")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = out_dir / f"{stamp}_{name}"
    run_dir.mkdir(parents=True)
    config = {
        "name": name, "note": note, "git": git_state(), "holdout_sha256": holdout.sha256,
        "view_holdout_sha256": view.manifest.get("holdout_sha256"), "view": str(view.data),
        "data": str(data_root), "scenarios": list(scenarios), "pool_sizes": list(pool_sizes),
        "max_pairs": max_pairs,
        "evaluation_items": evaluation_items, "seed": seed, "train_benchmarks": len(train),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    _log(log_path, {"event": "started", "run": str(run_dir), **config})

    started = time.time()
    predictor = fit(view.data, train)
    pairs = {scenario: scenario_pairs(holdout, data_root, scenario, max_pairs) for scenario in scenarios}
    frames = []
    for variant, apply in variants(predictor):
        apply(predictor)
        for scenario in scenarios:
            frame = score_pairs(predictor, pairs[scenario], pool_sizes, seed=seed,
                                evaluation_items=evaluation_items)
            frames.append(frame.assign(variant=variant, scenario=scenario))
    table = pd.concat(frames, ignore_index=True)
    summary = summarise(table)
    table.to_csv(run_dir / "pairs.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)
    _log(log_path, {
        "event": "finished", "run": str(run_dir), "name": name, "seconds": round(time.time() - started),
        "summary": summary[["variant", "scenario", "pool", "ALC", "pairs"]].round(5).to_dict("records"),
    })
    return table, summary, run_dir


# --- LfHL variants --------------------------------------------------------------


def set_start(predictor, level: float, shift: float, scale: float) -> None:
    """Change the starting logit of a fitted PooledOffset and drop its cached posteriors."""
    predictor.level, predictor.shift, predictor.scale = level, shift, scale
    predictor._posteriors.clear()
    predictor._labeled, predictor._labeled_size, predictor._pools = None, -1, {}


def lfhl_variants(predictor, start: float = 0.35) -> list[Variant]:
    """The default LfHL and the selected submission's variant (fixed start, no text prior)."""
    trained = (predictor.level, predictor.shift, predictor.scale)
    calibrated = (math.log(start / (1 - start)), 0.0, 0.0)
    return [
        ("lfhl", lambda p: set_start(p, *trained)),
        (f"lfhl_start{round(start * 100):03d}", lambda p: set_start(p, *calibrated)),
    ]


# --- continual learners --------------------------------------------------------


def run_final_stream(
    holdout: Holdout,
    view: DevView,
    full: DevView,
    stream,
    learners: dict,
    *,
    final: bool,
    pool_sizes: Sequence[str] = ("1", "2", "5", "all"),
    run_size: int = 5,
    max_pairs: int = 20,
    evaluation_items: int = 200,
    seed: int = 0,
    name: str = "final_stream",
    note: str = "",
    out_dir: Path = FINAL_DIR,
    log_path: Path = FINAL_LOG,
    log=print,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Continual learners on the held-out test (docs/cl.md, section 2.3 and section 10).

    1. Every learner starts on ``stream.warmup`` and observes every development step (no scores).
    2. S2: the sealed new systems of development benchmarks are scored (mixed runs of ``run_size``).
    3. S1: the sealed benchmarks, by date (family units), in runs of ``run_size``: each run is scored,
       then observed from the full data, so a learner may adapt to earlier sealed benchmarks only.
    """
    from .contracts import TaskData
    from .dataview import subset_view
    from .evaluation import score_mixed
    from .holdout import known_date, read_benchmark_meta

    sealed_pairs = [(b, s) for b, subjects in holdout.sealed_subjects.items() for s in subjects]
    try:
        require_unsealed(holdout, holdout.sealed_benchmarks, sealed_pairs, final=final)
    except SealedDataError as error:
        raise SealedDataError(f"refusing to score the held-out test: {error}") from None
    require_unsealed(holdout, [*stream.warmup, *stream.steps])

    sealed_dates = read_benchmark_meta(full.data, holdout.sealed_benchmarks)["release_date"].to_dict()
    s1_order = tuple(sorted(holdout.sealed_benchmarks, key=lambda b: (
        not known_date(sealed_dates.get(b)), sealed_dates.get(b) if known_date(sealed_dates.get(b)) else 0, b)))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = out_dir / f"{stamp}_{name}"
    run_dir.mkdir(parents=True)
    config = {
        "name": name, "note": note, "git": git_state(), "holdout_sha256": holdout.sha256,
        "view": str(view.data), "data": str(full.data), "pool_sizes": list(pool_sizes), "run_size": run_size,
        "max_pairs": max_pairs, "evaluation_items": evaluation_items, "seed": seed,
        "learners": {n: {"class": type(l).__name__, "memory": l.memory} for n, l in learners.items()},
        "stream": stream.to_dict(), "s1_order": list(s1_order),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    _log(log_path, {"event": "started", "run": str(run_dir), **{k: v for k, v in config.items() if k != "stream"}})

    started = time.time()
    warmup = TaskData(tuple(stream.warmup), subset_view(view, stream.warmup))
    for learner in learners.values():
        learner.start(warmup)
    for number, benchmark in enumerate(stream.steps):
        task = TaskData((benchmark,), subset_view(view, [benchmark]))
        history = None
        for learner in learners.values():
            if learner.memory == "all" and history is None:
                seen = (*stream.warmup, *stream.steps[: number + 1])
                history = TaskData(tuple(seen), subset_view(view, seen))
            learner.observe(task, history if learner.memory == "all" else None)
    log(f"development stream done ({time.time() - started:.0f}s)")

    frames = []

    def score(scenario, pairs, run):
        if not pairs:
            return
        for learner_name, learner in learners.items():
            frame = score_mixed(learner, pairs, pool_sizes, seed=seed, evaluation_items=evaluation_items)
            frames.append(frame.assign(variant=learner_name, scenario=scenario, stream_run=run))

    s2 = {b: p for b, p in scenario_pairs(holdout, full.data, "s2", max_pairs).items() if p}
    s2_order = [b for b in [*stream.warmup, *stream.steps] if b in s2]
    for run, start in enumerate(range(0, len(s2_order), run_size)):
        score("s2", {b: s2[b] for b in s2_order[start : start + run_size]}, run)
    log(f"S2 scored ({time.time() - started:.0f}s)")

    s1 = scenario_pairs(holdout, full.data, "s1", max_pairs)
    for run, start in enumerate(range(0, len(s1_order), run_size)):
        names = s1_order[start : start + run_size]
        score("s1", {b: s1[b] for b in names if s1.get(b)}, run)
        for benchmark in names:
            task = TaskData((benchmark,), subset_view(full, [benchmark]))
            for learner in learners.values():
                if learner.memory == "all":
                    continue  # references stay as they were fitted on the development data
                learner.observe(task, None)
    log(f"S1 scored ({time.time() - started:.0f}s)")

    table = pd.concat(frames, ignore_index=True)
    summary = summarise(table)
    table.to_csv(run_dir / "pairs.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)
    _log(log_path, {
        "event": "finished", "run": str(run_dir), "name": name, "seconds": round(time.time() - started),
        "summary": summary[["variant", "scenario", "pool", "ALC", "pairs"]].round(5).to_dict("records"),
    })
    return table, summary, run_dir


__all__ = ["run_final_stream", "FINAL_LOG", "SCENARIOS", "lfhl_variants", "run_final", "scenario_pairs", "score_pairs",
           "set_start", "summarise"]
