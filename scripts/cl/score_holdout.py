"""Fit LfHL on the development view and score it once on the sealed held-out test.

    python scripts/cl/score_holdout.py --final --note "dev-only LfHL baseline"

Without ``--final`` the script refuses to run. Each run writes
runs/cl/final/<time>_<name>/{config.json, pairs.csv, summary.csv, lfhl_dev.npz}
and two lines (started, finished) in runs/cl/final_log.jsonl. Fitting takes
about 10-15 minutes; scoring both scenarios at four pool sizes takes longer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paiec.cl.dataview import DEFAULT_VIEW, load_view  # noqa: E402
from paiec.cl.final import SCENARIOS, lfhl_variants, run_final  # noqa: E402
from paiec.cl.holdout import DEFAULT_PATH, load_holdout  # noqa: E402
from paiec.pooled_offset import PooledOffset  # noqa: E402
from paiec.submission import save_artifacts  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", action="store_true", help="required: this looks at the held-out test")
    parser.add_argument("--data", type=Path, default=ROOT / "payload" / "data", help="full public data")
    parser.add_argument("--view", type=Path, default=DEFAULT_VIEW, help="development view root")
    parser.add_argument("--holdout", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    parser.add_argument("--pool-sizes", nargs="+", default=["1", "2", "5", "all"])
    parser.add_argument("--start", type=float, default=0.35, help="start of the calibrated variant")
    parser.add_argument("--name", default="lfhl_baseline")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    if not args.final:
        parser.error("this scores the sealed held-out test; pass --final to confirm (every run is logged)")

    holdout = load_holdout(args.holdout)
    view = load_view(holdout, args.view)
    fitted = {}

    def fit(data, benchmarks):
        print(f"fitting LfHL on {len(benchmarks)} development benchmarks ...", flush=True)
        fitted["model"] = PooledOffset().fit(data, benchmarks)
        return fitted["model"]

    def variants(model):
        fitted["variants"] = lfhl_variants(model, args.start)
        return fitted["variants"]

    _, summary, run_dir = run_final(
        holdout, view, args.data, fit, variants,
        final=True, scenarios=args.scenarios, pool_sizes=args.pool_sizes, name=args.name, note=args.note,
    )
    _, restore_trained = fitted["variants"][0]  # the calibrated variant ran last; save the trained start
    restore_trained(fitted["model"])
    save_artifacts(fitted["model"], run_dir / "lfhl_dev.npz")
    print(summary.round(4).to_string(index=False))
    print(f"\nwrote {run_dir}")


if __name__ == "__main__":
    main()
