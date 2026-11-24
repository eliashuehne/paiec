"""Benchmarks that come back with newer systems, wave after wave (docs/cl.md, section 7.5).

    python scripts/cl/run_waves.py --build                  # once: wave views + split
    python scripts/cl/run_waves.py --learners frozen_lfhl memory_lfhl:keep memory_lfhl:replace \\
        memory_lfhl:consolidate memory_lfhl:decay memory_lfhl_all --run-size 5

Pass 0 observes every benchmark with the oldest systems (wave 0). In pass w,
each benchmark's wave-w systems are scored, then the benchmark is observed
with those systems only. Results go to runs/cl/waves/<time>_<name>/.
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
from paiec.cl.learners.static import shared_fit  # noqa: E402
from paiec.cl.metrics import compare, pair_alc, summary  # noqa: E402
from paiec.cl.registry import REGISTRY, build_spec, parse_spec  # noqa: E402
from paiec.cl.streams import ORDERS, Stream, view_stream  # noqa: E402
from paiec.cl.waves import DEFAULT_WAVE_VIEWS, build_wave_views, load_wave_views, run_wave_stream  # noqa: E402


def learner_spec(text: str) -> str:
    try:
        parse_spec(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", action="store_true", help="build the wave views and split, then stop")
    parser.add_argument("--learners", nargs="+", type=learner_spec,
                        help=f"names from {sorted(REGISTRY)}; memory_lfhl[@budget][:eviction][:compress][:revisit]")
    parser.add_argument("--view", type=Path, default=DEFAULT_VIEW)
    parser.add_argument("--wave-views", type=Path, default=DEFAULT_WAVE_VIEWS)
    parser.add_argument("--fractions", nargs="+", type=float, default=[1 / 3, 2 / 3],
                        help="--build: wave cuts as fractions of the dated scoreable pairs")
    parser.add_argument("--holdout", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--groups", type=Path, default=ROOT / "configs" / "lift" / "benchmark_groups.json")
    parser.add_argument("--order", default="chronological", choices=ORDERS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup-fraction", type=float, default=0.25)
    parser.add_argument("--pool-sizes", nargs="+", default=["1", "2"])
    parser.add_argument("--run-size", type=int, default=1)
    parser.add_argument("--budget", type=int, default=None, help="memory learners: floats kept (default: no limit)")
    parser.add_argument("--limit-steps", type=int, default=None)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    holdout = load_holdout(args.holdout)
    view = load_view(holdout, args.view)
    if args.build:
        views, split = build_wave_views(view, holdout, args.wave_views, args.fractions)
        counts = pd.Series([w for waves in split.waves.values() for w in waves.values()]).value_counts().sort_index()
        print(f"cuts {split.cuts}; systems per wave (all benchmarks): {counts.to_dict()}; views: {sorted(views)}")
        return
    if not args.learners:
        parser.error("--learners is required unless --build")
    views, split = load_wave_views(args.wave_views)
    stream = view_stream(view.data, args.groups, order=args.order, seed=args.seed,
                         warmup_fraction=args.warmup_fraction)
    if args.limit_steps:
        stream = Stream(stream.order, stream.seed, stream.warmup, stream.steps[: args.limit_steps])
    fit = shared_fit()
    learners = {spec: build_spec(spec, fit=fit, budget=args.budget) for spec in args.learners}
    name = args.name or f"waves_{args.order}_r{args.run_size}"
    run_dir = run_wave_stream(learners, view, views, split, stream, holdout, pool_sizes=args.pool_sizes,
                              run_size=args.run_size, name=name, config=vars(args))

    alc = pair_alc(pd.read_csv(run_dir / "pairs.csv", dtype={"pool": str, "subject_id": str}))
    print("\n" + summary(alc).round(4).to_string(index=False))
    if "frozen_lfhl" in learners:
        pool = args.pool_sizes[-1]
        for phase in sorted(set(alc.index.get_level_values("phase"))):
            for other in (n for n in learners if n != "frozen_lfhl"):
                result = compare(alc, other, "frozen_lfhl", phase=phase, pool=pool)
                print(f"{phase}: {other} - frozen_lfhl (M={pool}): {result['mean']:+.4f} "
                      f"[{result['ci95'][0]:+.4f}, {result['ci95'][1]:+.4f}], "
                      f"better on {result['benchmarks_better']}/{result['benchmarks']} benchmarks")
    print(f"\nwrote {run_dir}")


if __name__ == "__main__":
    main()
