"""Scenario S2 on the development view: new systems on benchmarks already seen (docs/cl.md, section 7.3).

    python scripts/cl/run_s2.py --build                     # once: old-systems view + split
    python scripts/cl/run_s2.py --learners frozen_lfhl drift_run_lfhl memory_lfhl --run-size 5
    python scripts/cl/run_s2.py --learners frozen_lfhl memory_lfhl@50000 memory_lfhl@200000 --run-size 5
    python scripts/cl/run_s2.py --learners frozen_lfhl memory_lfhl@50000:informative:compress --run-size 5

Learners start and observe on payload/cl/dev_s2/data (old systems only); new
systems are scored before and after their benchmark is observed, and at the
end. Results go to runs/cl/s2/<time>_<name>/.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paiec.cl.dataview import DEFAULT_VIEW, load_view  # noqa: E402
from paiec.cl.learners.memory import EVICTIONS  # noqa: E402
from paiec.cl.learners.static import fit_lfhl  # noqa: E402
from paiec.cl.holdout import DEFAULT_PATH, load_holdout  # noqa: E402
from paiec.cl.metrics import compare, pair_alc, summary  # noqa: E402
from paiec.cl.registry import REGISTRY, build  # noqa: E402
from paiec.cl.s2 import DEFAULT_S2_VIEW, build_s2_view, load_s2_view, memory_effects, run_s2_stream  # noqa: E402
from paiec.cl.streams import ORDERS, Stream, view_stream  # noqa: E402


def parse_spec(text: str) -> tuple[str, dict]:
    """``name`` or ``memory_lfhl[@<budget>][:<eviction>][:compress]`` -> (name, memory options)."""
    head, *flags = text.split(":")
    name, _, budget = head.partition("@")
    if name not in REGISTRY or ((budget or flags) and name != "memory_lfhl"):
        raise ValueError(text)
    options = {}
    if budget:
        if not budget.isdigit():
            raise ValueError(text)
        options["budget"] = int(budget)
    for flag in flags:
        if flag in EVICTIONS and "eviction" not in options:
            options["eviction"] = flag
        elif flag == "compress" and "compress" not in options:
            options["compress"] = True
        else:
            raise ValueError(text)
    return name, options


def learner_spec(text: str) -> str:
    try:
        parse_spec(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"unknown learner {text!r}; use a registry name or memory_lfhl[@budget][:{'|'.join(EVICTIONS)}]"
            "[:compress]") from None
    return text


def shared_fit():
    """``fit_lfhl`` computed once per benchmark set; each learner gets its own copy of the model."""
    fitted = {}

    def fit(data_root, benchmarks):
        key = (str(data_root), tuple(benchmarks))
        if key not in fitted:
            fitted[key] = fit_lfhl(data_root, benchmarks)
        return copy.deepcopy(fitted[key])

    return fit


def make_learner(spec: str, default_budget, fit):
    name, options = parse_spec(spec)
    if name == "memory_lfhl":
        options.setdefault("budget", default_budget)
    return build(name, fit=fit, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", action="store_true", help="build the old-systems view and split, then stop")
    parser.add_argument("--learners", nargs="+", type=learner_spec,
                        help=f"names from {sorted(REGISTRY)}; memory_lfhl@<floats> sets a memory budget")
    parser.add_argument("--view", type=Path, default=DEFAULT_VIEW)
    parser.add_argument("--s2-view", type=Path, default=DEFAULT_S2_VIEW)
    parser.add_argument("--holdout", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--groups", type=Path, default=ROOT / "configs" / "lift" / "benchmark_groups.json")
    parser.add_argument("--order", default="chronological", choices=ORDERS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup-fraction", type=float, default=0.25)
    parser.add_argument("--pool-sizes", nargs="+", default=["1", "2"])
    parser.add_argument("--run-size", type=int, default=1)
    parser.add_argument("--budget", type=int, default=None, help="memory_lfhl: floats kept (default: no limit)")
    parser.add_argument("--limit-steps", type=int, default=None)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    holdout = load_holdout(args.holdout)
    view = load_view(holdout, args.view)
    if args.build:
        old, split = build_s2_view(view, holdout, args.s2_view)
        print(f"old-systems view: {old.data}; subject cutoff {split.subject_cutoff}; "
              f"{sum(map(len, split.sealed_subjects.values()))} new-system pairs in "
              f"{len(split.sealed_subjects)} benchmarks")
        return
    if not args.learners:
        parser.error("--learners is required unless --build")
    old, split = load_s2_view(args.s2_view)
    stream = view_stream(view.data, args.groups, order=args.order, seed=args.seed,
                         warmup_fraction=args.warmup_fraction)
    if args.limit_steps:
        stream = Stream(stream.order, stream.seed, stream.warmup, stream.steps[: args.limit_steps])
    fit = shared_fit()
    learners = {spec: make_learner(spec, args.budget, fit) for spec in args.learners}
    name = args.name or f"s2_{args.order}_r{args.run_size}_" + "_".join(args.learners).replace("@", "b").replace(":", "-")
    run_dir = run_s2_stream(learners, view, old, split, stream, holdout, pool_sizes=args.pool_sizes,
                            run_size=args.run_size, name=name, config=vars(args))

    alc = pair_alc(pd.read_csv(run_dir / "pairs.csv", dtype={"pool": str, "subject_id": str}))
    print("\n" + summary(alc).round(4).to_string(index=False))
    print("\nmemory gain (after - before) and backward transfer (end - after):")
    print(memory_effects(alc).round(4).to_string(index=False))
    if "frozen_lfhl" in learners:
        for other in (n for n in learners if n != "frozen_lfhl"):
            for phase in ("after", "end"):
                result = compare(alc, other, "frozen_lfhl", phase=phase, pool=args.pool_sizes[-1])
                print(f"{other} - frozen_lfhl ({phase}, M={args.pool_sizes[-1]}): {result['mean']:+.4f} "
                      f"[{result['ci95'][0]:+.4f}, {result['ci95'][1]:+.4f}], "
                      f"better on {result['benchmarks_better']}/{result['benchmarks']} benchmarks")
    print(f"\nwrote {run_dir}")


if __name__ == "__main__":
    main()
