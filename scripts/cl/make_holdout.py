"""Select and freeze the chronological held-out test for the continual-learning work.

    python scripts/cl/make_holdout.py            # writes configs/cl/holdout.json
    python scripts/cl/make_holdout.py --check    # rebuilds and compares with the frozen file

The rule is in ``paiec.cl.holdout`` and docs/cl.md, section 2. The script
refuses to replace a frozen file whose content differs unless ``--force`` is
given: changing the held-out test after results exist invalidates them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from download_data import DATASET_REVISION  # noqa: E402
from paiec.cl.holdout import DEFAULT_PATH, build_holdout, load_holdout, write_holdout  # noqa: E402


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "payload" / "data")
    parser.add_argument("--groups", type=Path, default=ROOT / "configs" / "lift" / "benchmark_groups.json")
    parser.add_argument("--fraction", type=float, default=0.2)
    parser.add_argument("--max-pairs", type=int, default=20)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--check", action="store_true", help="compare with the frozen file, write nothing")
    parser.add_argument("--force", action="store_true", help="replace a frozen file with different content")
    return parser.parse_args()


def composition(meta: pd.DataFrame) -> str:
    """Sealed against development (scored benchmarks only): counts, pairs, accuracy, dates, shares."""
    meta = meta[meta["pairs"] > 0]
    lines = []
    for split, part in meta.groupby("split"):
        dated = part["release_date"].dropna()
        lines.append(
            f"{split:12s} benchmarks={len(part):3d} pairs={int(part['pairs'].sum()):5d} "
            f"mean_accuracy={part['accuracy'].mean():.3f} "
            f"dates={dated.min().date() if len(dated) else '-'}..{dated.max().date() if len(dated) else '-'} "
            f"undated={part['release_date'].isna().sum()}"
        )
    for column in ("domain", "modality"):
        tags = meta.assign(tag=meta[column].str.split(",")).explode("tag")
        tags = tags[tags["tag"].fillna("") != ""]
        share = pd.crosstab(tags["tag"], tags["split"]).div(meta.groupby("split").size(), axis=1)
        share = share.sort_values(list(share.columns), ascending=False).round(2)
        lines.append(f"\nshare of benchmarks by {column}:\n{share.to_string()}")
    return "\n".join(lines)


def main():
    args = parse_arguments()
    holdout, meta = build_holdout(args.data, args.groups, DATASET_REVISION,
                                  fraction=args.fraction, max_pairs=args.max_pairs)
    s = holdout.summary
    print(f"benchmark cutoff: {holdout.benchmark_cutoff}  subject cutoff: {holdout.subject_cutoff}")
    print(f"S1 sealed: {s['sealed_benchmarks']}/{s['scored_benchmarks']} scored benchmarks "
          f"({s['benchmarks']} eligible), "
          f"{s['sealed_pairs']}/{s['pairs']} pairs")
    print(f"S2 sealed: {s['sealed_subject_pairs']}/{s['dated_development_pairs']} dated development pairs "
          f"in {len(holdout.sealed_subjects)} benchmarks")
    print(f"sealed benchmarks: {', '.join(holdout.sealed_benchmarks)}\n")
    print(composition(meta))

    if args.check:
        frozen = load_holdout(args.out)
        same = frozen.sha256 == holdout.sha256
        print(f"\n{'identical to' if same else 'DIFFERENT from'} {args.out}")
        sys.exit(0 if same else 1)
    if args.out.is_file() and not args.force:
        frozen = load_holdout(args.out)
        if frozen.sha256 != holdout.sha256:
            sys.exit(f"\n{args.out} exists with different content; use --force to replace it")
    write_holdout(holdout, args.out)
    print(f"\nwrote {args.out} (sha256 {holdout.sha256[:12]})")


if __name__ == "__main__":
    main()
