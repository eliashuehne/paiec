"""Score continual learners once on the sealed held-out test (docs/cl.md, section 10).

    python scripts/cl/final_cl.py --final --name cl1 --note "CL1 final look"

Every learner starts on the warm-up and observes the development stream; then
the sealed S2 pairs are scored, then the sealed S1 benchmarks (by date, each
run scored before it is observed). ``lfhl_dev`` is the static LfHL fitted on
all development benchmarks (the model of final look 1). Without ``--final`` the
script refuses to run; each run adds two lines to runs/cl/final_log.jsonl.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paiec.cl.dataview import DEFAULT_VIEW, DevView, load_view  # noqa: E402
from paiec.cl.final import run_final_stream  # noqa: E402
from paiec.cl.holdout import DEFAULT_PATH, load_holdout  # noqa: E402
from paiec.cl.learners import FrozenLfHL  # noqa: E402
from paiec.cl.learners.static import shared_fit  # noqa: E402
from paiec.cl.metrics import cluster_bootstrap  # noqa: E402
from paiec.cl.registry import build_spec, parse_spec  # noqa: E402
from paiec.cl.streams import view_stream  # noqa: E402
from paiec.metrics import brier_alc  # noqa: E402
from paiec.schema import training_benchmarks  # noqa: E402

CL1 = ["frozen_lfhl", "drift_run_lfhl", "memory_lfhl@50000:spread:compress:replace", "memory_lfhl"]


@dataclass
class StaticDevLfHL(FrozenLfHL):
    """LfHL fitted once on every development benchmark (a static reference, not a continual learner)."""

    memory: ClassVar[str] = "all"
    benchmarks: tuple = ()
    data_root: Path | None = None

    def start(self, warmup) -> None:
        self.model = self.fit(self.data_root, list(self.benchmarks))


def pair_table(frame: pd.DataFrame) -> pd.Series:
    curves = frame.pivot_table(index=["variant", "scenario", "pool", "benchmark", "subject_id"],
                               columns="budget", values="brier")
    return curves.apply(lambda row: brier_alc(row.dropna().to_dict()), axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", action="store_true", help="required: this looks at the held-out test")
    parser.add_argument("--learners", nargs="+", default=CL1)
    parser.add_argument("--data", type=Path, default=ROOT / "payload" / "data", help="full public data")
    parser.add_argument("--view", type=Path, default=DEFAULT_VIEW)
    parser.add_argument("--holdout", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--groups", type=Path, default=ROOT / "configs" / "lift" / "benchmark_groups.json")
    parser.add_argument("--pool-sizes", nargs="+", default=["1", "2", "5", "all"])
    parser.add_argument("--run-size", type=int, default=5)
    parser.add_argument("--no-static", action="store_true", help="leave out lfhl_dev")
    parser.add_argument("--name", default="cl_final")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    if not args.final:
        parser.error("this scores the sealed held-out test; pass --final to confirm (every run is logged)")
    for spec in args.learners:
        parse_spec(spec)

    holdout = load_holdout(args.holdout)
    view = load_view(holdout, args.view)
    full = DevView(Path(args.data).parent, {"revision": holdout.data_revision, "benchmarks": "all"})
    stream = view_stream(view.data, args.groups)
    fit = shared_fit()
    learners = {spec: build_spec(spec, fit=fit) for spec in args.learners}
    if not args.no_static:
        learners["lfhl_dev"] = StaticDevLfHL(fit=fit, benchmarks=tuple(training_benchmarks(view.data)),
                                             data_root=view.data)
    table, summary, run_dir = run_final_stream(
        holdout, view, full, stream, learners, final=True, pool_sizes=args.pool_sizes,
        run_size=args.run_size, name=args.name, note=args.note)
    print(summary[["variant", "scenario", "pool", "B0", "ALC", "pairs", "benchmarks"]].round(4).to_string(index=False))

    alc = pair_table(table)
    lines = []
    for scenario in ("s1", "s2"):
        for pool in args.pool_sizes:
            for reference in ("frozen_lfhl", "lfhl_dev"):
                for candidate in learners:
                    if candidate == reference or reference not in learners:
                        continue
                    try:
                        a = alc.xs((candidate, scenario, pool), level=("variant", "scenario", "pool"))
                        b = alc.xs((reference, scenario, pool), level=("variant", "scenario", "pool"))
                    except KeyError:
                        continue
                    diff = (a - b.reindex(a.index)).dropna()
                    low, high = cluster_bootstrap(diff)
                    better = int((diff.groupby(level="benchmark").mean() < 0).sum())
                    lines.append({"scenario": scenario, "pool": pool, "candidate": candidate,
                                  "reference": reference, "mean": diff.mean(), "low": low, "high": high,
                                  "better": f"{better}/{diff.index.get_level_values('benchmark').nunique()}"})
    paired = pd.DataFrame(lines)
    paired.to_csv(run_dir / "paired.csv", index=False)
    print("\n" + paired.round(4).to_string(index=False))
    print(f"\nwrote {run_dir}")


if __name__ == "__main__":
    main()
