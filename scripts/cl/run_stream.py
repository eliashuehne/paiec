"""Run continual learners over the development stream (prequential protocol, docs/cl.md section 5).

    python scripts/cl/run_stream.py --learners frozen_lfhl refit_lfhl --end-scores
    python scripts/cl/run_stream.py --learners frozen_lfhl --order random --seed 1
    python scripts/cl/run_stream.py --learners frozen_lfhl run_adaptive --run-size 5
    python scripts/cl/run_stream.py --learners frozen_lfhl --limit-steps 3      # smoke run

Runs only on the development view. Results go to runs/cl/streams/<time>_<name>/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paiec.cl.dataview import DEFAULT_VIEW, load_view  # noqa: E402
from paiec.cl.holdout import DEFAULT_PATH, load_holdout  # noqa: E402
from paiec.cl.metrics import compare, end_change, pair_alc, summary  # noqa: E402
from paiec.cl.protocol import run_stream  # noqa: E402
from paiec.cl.registry import REGISTRY, build  # noqa: E402
from paiec.cl.streams import ORDERS, Stream, view_stream  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--learners", nargs="+", required=True, choices=sorted(REGISTRY))
    parser.add_argument("--view", type=Path, default=DEFAULT_VIEW)
    parser.add_argument("--holdout", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--groups", type=Path, default=ROOT / "configs" / "lift" / "benchmark_groups.json")
    parser.add_argument("--order", default="chronological", choices=ORDERS)
    parser.add_argument("--seed", type=int, default=0, help="seed of the random order")
    parser.add_argument("--warmup-fraction", type=float, default=0.25)
    parser.add_argument("--pool-sizes", nargs="+", default=["1", "2"])
    parser.add_argument("--run-size", type=int, default=1,
                        help="benchmarks per mixed run (one labeled list for all of them)")
    parser.add_argument("--end-scores", action="store_true", help="score every step again after the stream")
    parser.add_argument("--refit-every", type=int, default=10, help="refit_lfhl: steps between refits")
    parser.add_argument("--kappa", type=float, default=None, help="run_adaptive: fixed kappa (default: learned)")
    parser.add_argument("--limit-steps", type=int, default=None, help="score only the first steps (smoke runs)")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    holdout = load_holdout(args.holdout)
    view = load_view(holdout, args.view)
    stream = view_stream(view.data, args.groups, order=args.order, seed=args.seed,
                         warmup_fraction=args.warmup_fraction)
    if args.limit_steps:
        stream = Stream(stream.order, stream.seed, stream.warmup, stream.steps[: args.limit_steps])
    print(f"stream: {len(stream.warmup)} warm-up benchmarks, {len(stream.steps)} steps ({stream.order})")

    options = {"refit_lfhl": {"refit_every": args.refit_every}, "run_adaptive": {"kappa": args.kappa}}
    if args.kappa is not None:
        options["drift_run_lfhl"] = {"kappa": args.kappa}
    learners = {name: build(name, **options.get(name, {})) for name in args.learners}
    name = args.name or (f"{args.order}{args.seed if args.order != 'chronological' else ''}_r{args.run_size}_"
                         f"{'_'.join(args.learners)}")
    run_dir = run_stream(learners, view, stream, holdout, pool_sizes=args.pool_sizes, run_size=args.run_size,
                         end_scores=args.end_scores, name=name, config=vars(args))

    frame = pd.read_csv(run_dir / "pairs.csv", dtype={"pool": str, "subject_id": str})
    alc = pair_alc(frame)
    print("\n" + summary(alc).round(4).to_string(index=False))
    if "frozen_lfhl" in learners:
        for other in (n for n in learners if n != "frozen_lfhl"):
            for pool in args.pool_sizes:
                result = compare(alc, other, "frozen_lfhl", pool=pool)
                print(f"{other} - frozen_lfhl (M={pool}): {result['mean']:+.4f} "
                      f"[{result['ci95'][0]:+.4f}, {result['ci95'][1]:+.4f}], "
                      f"better on {result['benchmarks_better']}/{result['benchmarks']} benchmarks")
    if args.end_scores:
        print("\nend - prequential:\n" + end_change(alc).round(4).to_string(index=False))
    print(f"\nwrote {run_dir}")


if __name__ == "__main__":
    main()
