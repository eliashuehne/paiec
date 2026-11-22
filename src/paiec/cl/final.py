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


__all__ = ["FINAL_LOG", "SCENARIOS", "lfhl_variants", "run_final", "scenario_pairs", "score_pairs",
           "set_start", "summarise"]
