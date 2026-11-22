"""Build the development view: the public data without the sealed held-out test.

    python scripts/cl/make_dev_view.py                 # payload/cl/dev/data (symlinks)
    python scripts/cl/make_dev_view.py --copy --root /content/drive/MyDrive/paiec_cl_dev

Use ``--data payload/cl/dev/data`` for every development run, for example
``python scripts/run_eval.py --data payload/cl/dev/data ...``. ``--copy`` writes
real files, for storage that does not keep symlinks (Google Drive / Colab).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paiec.cl.dataview import DEFAULT_VIEW, audit_view, build_view  # noqa: E402
from paiec.cl.holdout import DEFAULT_PATH, load_holdout  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "payload" / "data", help="full public data")
    parser.add_argument("--holdout", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--root", type=Path, default=DEFAULT_VIEW, help="view root (data/ and cache/ inside)")
    parser.add_argument("--copy", action="store_true", help="copy tables instead of symlinking")
    args = parser.parse_args()

    holdout = load_holdout(args.holdout)
    view = build_view(holdout, args.data, args.root, copy=args.copy)
    audit = audit_view(view, holdout)
    filtered = view.manifest["filtered_tables"]
    dropped = sum(t["rows_before"] - t["rows_after"] for t in filtered.values())
    print(f"view: {view.data}  ({view.manifest['mode']})")
    print(f"benchmarks: {audit['benchmarks']} development, {len(holdout.sealed_benchmarks)} sealed excluded")
    print(f"filtered tables: {len(filtered)}, rows dropped: {dropped}")
    print(f"audit: leaked benchmarks={audit['leaked_benchmarks']} "
          f"leaked subject rows={audit['leaked_subject_rows']} separate cache={audit['separate_cache']}")
    if audit["leaked_benchmarks"] or audit["leaked_subject_rows"] or not audit["separate_cache"]:
        sys.exit("audit failed")


if __name__ == "__main__":
    main()
