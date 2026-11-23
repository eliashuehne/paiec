"""Gain against memory for direction C's eviction policies (docs/cl.md, section 7.4).

    python scripts/cl/memory_curve.py runs/cl/s2/<time>_s2_eviction_sweep

Reads an S2 run with ``frozen_lfhl``, an unlimited ``memory_lfhl`` and budgeted
``memory_lfhl@<budget>[:<eviction>][:compress]`` learners. For each learner it
writes the final memory size, C − Frozen at the end and right after observe
(M = the last pool size), and the share of the unlimited memory's end gain
that is kept. Output: ``memory_curve.csv`` in the run folder, plus
``memory_curve.png`` if matplotlib is installed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "cl"))

from paiec.cl.metrics import compare, pair_alc  # noqa: E402
from run_s2 import parse_spec  # noqa: E402


def memory_curve(run_dir: Path, pool: str = "2", reference: str = "frozen_lfhl",
                 unlimited: str = "memory_lfhl") -> pd.DataFrame:
    alc = pair_alc(pd.read_csv(run_dir / "pairs.csv", dtype={"pool": str, "subject_id": str}))
    steps = pd.read_csv(run_dir / "steps.csv")
    final = steps.groupby("learner").tail(1).set_index("learner")
    learners = [name for name in alc.index.get_level_values("learner").unique() if name.startswith("memory_lfhl")]
    full = compare(alc, unlimited, reference, phase="end", pool=pool)["mean"]
    rows = []
    for learner in learners:
        _, options = parse_spec(learner)
        end = compare(alc, learner, reference, phase="end", pool=pool)
        after = compare(alc, learner, reference, phase="after", pool=pool)
        rows.append({
            "learner": learner,
            "eviction": options.get("eviction", "fifo") if "budget" in options else "none",
            "compress": options.get("compress", False),
            "budget": options.get("budget"),
            "floats": float(final.loc[learner, "memory_floats"]),
            "benchmarks": int(final.loc[learner, "memory_benchmarks"]),
            "questions": int(final.loc[learner, "memory_questions"]),
            "end": end["mean"], "end_low": end["ci95"][0], "end_high": end["ci95"][1],
            "better": f"{end['benchmarks_better']}/{end['benchmarks']}",
            "after": after["mean"], "kept": end["mean"] / full,
        })
    return pd.DataFrame(rows).sort_values(["compress", "eviction", "floats"]).reset_index(drop=True)


def plot(curve: pd.DataFrame, path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    figure, axis = plt.subplots(figsize=(5.5, 3.6))
    for (eviction, compressed), part in curve[curve["eviction"] != "none"].groupby(["eviction", "compress"]):
        axis.plot(part["floats"], part["kept"] * 100, marker="o", linestyle="--" if compressed else "-",
                  label=f"{eviction}{' + 8-bit' if compressed else ''}")
    axis.axhline(100, color="grey", linewidth=0.8)
    axis.set_xscale("log")
    axis.set_xlabel("floats kept at the end of the stream")
    axis.set_ylabel("share of the unlimited end gain (%)")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--pool", default="2")
    args = parser.parse_args()
    curve = memory_curve(args.run_dir, args.pool)
    curve.to_csv(args.run_dir / "memory_curve.csv", index=False)
    shown = curve.drop(columns=["learner"]).round({"floats": 0, "end": 4, "end_low": 4, "end_high": 4,
                                                    "after": 4, "kept": 2})
    print(shown.to_string(index=False))
    if plot(curve, args.run_dir / "memory_curve.png"):
        print(f"\nwrote {args.run_dir / 'memory_curve.png'}")
    print(f"wrote {args.run_dir / 'memory_curve.csv'}")


if __name__ == "__main__":
    main()
