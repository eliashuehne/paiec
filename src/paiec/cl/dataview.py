"""The development view: the public data with every sealed benchmark and pair removed.

Every existing loader (``paiec.schema``, ``paiec.episodes``, ``PooledOffset.fit``,
``scripts/run_eval.py``) reads one data root. Pointing them at this view makes
sealed data physically unreachable during development, without changing any
competition module:

* sealed S1 benchmarks are absent;
* development benchmarks with S2-sealed subjects get rewritten ``responses`` and
  ``subjects`` tables without those subjects;
* every other table is a symlink (or, with ``copy=True``, a copy, for storage
  such as Google Drive that does not keep symlinks).

The view lives at ``<root>/data`` with ``<root>/cache`` beside it. This matters:
``paiec.prior`` and ``paiec.prior_offset`` cache per-benchmark features under
``<data_root>/../cache`` keyed only by benchmark name, so a view next to the
full data would silently reuse features built from sealed subjects.

``<root>/data/manifest.json`` keeps the dataset revision (read by
``scripts/train_submission.py``), the holdout hash and the row counts;
``load_view`` refuses a view built from another holdout.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .holdout import Holdout

VIEW_VERSION = "cl_dev_view_v1"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VIEW = ROOT / "payload" / "cl" / "dev"
TABLES = ("benchmarks.parquet", "items.parquet", "subjects.parquet", "responses.parquet", "response.parquet")


class StaleViewError(RuntimeError):
    """Raised when a development view does not match the frozen holdout."""


@dataclass(frozen=True)
class DevView:
    """A built development view: its data root and manifest."""

    root: Path
    manifest: dict

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def cache(self) -> Path:
        return self.root / "cache"


def cache_dir(data_root: str | Path) -> Path:
    """Where the competition modules cache features for ``data_root`` (same rule as ``paiec.prior``)."""
    return Path(data_root).resolve().parent / "cache"


def _source_tables(source: Path, benchmark: str) -> Path:
    directory = source / benchmark / "formatted_tables"
    if not (directory / "items.parquet").is_file() and not (directory / "benchmarks.parquet").is_file():
        directory = source / benchmark
    return directory


def _link_or_copy(source: Path, target: Path, copy: bool) -> None:
    if copy:
        shutil.copy2(source, target)
    else:
        target.symlink_to(os.path.relpath(source.resolve(), target.parent.resolve()))


def _filter_table(source: Path, target: Path, sealed: frozenset) -> tuple[int, int]:
    """Write ``source`` without rows whose subject_id is sealed; return rows before and after."""
    table = pq.read_table(source)
    subjects = table.column("subject_id").to_pandas().astype(str)
    keep = ~subjects.isin(sealed).to_numpy()
    pq.write_table(table.filter(keep), target)
    return table.num_rows, int(keep.sum())


def build_view(
    holdout: Holdout,
    source: str | Path,
    root: str | Path = DEFAULT_VIEW,
    *,
    copy: bool = False,
) -> DevView:
    """Build the development view under ``root`` (replacing an older view there)."""
    source, root = Path(source).resolve(), Path(root).resolve()
    if root == source.parent or source in root.parents or root in source.parents:
        raise ValueError("the view must not overlap the source data or share its parent (cache)")
    data = root / "data"
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)

    source_manifest = json.loads((source / "manifest.json").read_text())
    if source_manifest.get("revision") != holdout.data_revision:
        raise ValueError(f"source data revision {source_manifest.get('revision')} "
                         f"does not match the holdout ({holdout.data_revision})")

    filtered = {}
    for benchmark in holdout.development_benchmarks:
        source_dir = _source_tables(source, benchmark)
        target_dir = data / benchmark / "formatted_tables"
        target_dir.mkdir(parents=True)
        sealed = frozenset(holdout.sealed_subjects.get(benchmark, ()))
        for name in TABLES:
            table = source_dir / name
            if not table.is_file():
                continue
            if sealed and name in ("subjects.parquet", "responses.parquet", "response.parquet"):
                before, after = _filter_table(table, target_dir / name, sealed)
                filtered[f"{benchmark}/{name}"] = {"rows_before": before, "rows_after": after}
            else:
                _link_or_copy(table, target_dir / name, copy)

    manifest = {
        "version": VIEW_VERSION,
        "revision": holdout.data_revision,
        "repo": source_manifest.get("repo"),
        "holdout_sha256": holdout.sha256,
        "mode": "copy" if copy else "symlink",
        "benchmarks": list(holdout.development_benchmarks),
        "excluded_benchmarks": list(holdout.sealed_benchmarks),
        "filtered_tables": filtered,
    }
    (data / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (root / "cache").mkdir(exist_ok=True)
    return DevView(root, manifest)


def load_view(holdout: Holdout, root: str | Path = DEFAULT_VIEW) -> DevView:
    """Open a built view and check that it was built from this holdout."""
    root = Path(root)
    path = root / "data" / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"no development view at {root}; run scripts/cl/make_dev_view.py")
    manifest = json.loads(path.read_text())
    if manifest.get("version") != VIEW_VERSION or manifest.get("holdout_sha256") != holdout.sha256:
        raise StaleViewError(f"{root} was built from another holdout; rebuild it")
    return DevView(root, manifest)


def audit_view(view: DevView, holdout: Holdout) -> dict:
    """Read the view back and count sealed benchmarks and pairs that are still present (both must be 0)."""
    present = {p.name for p in view.data.iterdir() if p.is_dir()}
    leaked_benchmarks = sorted(present & set(holdout.sealed_benchmarks))
    leaked_pairs = 0
    for benchmark, subjects in holdout.sealed_subjects.items():
        directory = view.data / benchmark / "formatted_tables"
        for name in ("subjects.parquet", "responses.parquet", "response.parquet"):
            if (directory / name).is_file():
                ids = pd.read_parquet(directory / name, columns=["subject_id"])["subject_id"].astype(str)
                leaked_pairs += int(ids.isin(set(subjects)).sum())
    return {
        "benchmarks": len(present),
        "leaked_benchmarks": leaked_benchmarks,
        "leaked_subject_rows": leaked_pairs,
        "separate_cache": cache_dir(view.data) == view.cache.resolve(),
    }


def subset_view(view: DevView, benchmarks) -> Path:
    """A data root with only ``benchmarks`` of the view; returns its ``data`` folder.

    Benchmarks are directory symlinks into the view. The subset's ``cache`` is a
    symlink to the view's cache: a benchmark's cached features depend only on
    its own tables, which are the same files. Subsets are reused by content.
    """
    names = sorted(set(benchmarks))
    missing = [name for name in names if not (view.data / name).is_dir()]
    if missing:
        raise ValueError(f"not in the development view: {missing[:5]}")
    digest = hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]
    root = view.root / "subsets" / digest
    data = root / "data"
    if not (data / "manifest.json").is_file():
        staging = root.with_name(f"{digest}.tmp{os.getpid()}")
        if staging.exists():
            shutil.rmtree(staging)
        (staging / "data").mkdir(parents=True)
        for name in names:
            (staging / "data" / name).symlink_to((view.data / name).resolve(), target_is_directory=True)
        manifest = {**view.manifest, "benchmarks": names, "subset_of": str(view.data)}
        (staging / "data" / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        (staging / "cache").symlink_to(view.cache.resolve(), target_is_directory=True)
        if root.exists():
            shutil.rmtree(root)
        staging.rename(root)
    return data


__all__ = ["DEFAULT_VIEW", "DevView", "StaleViewError", "audit_view", "build_view", "cache_dir", "load_view",
           "subset_view"]
