"""The chronological held-out test for the continual-learning work.

The competition platform is closed, so the sealed test comes from the public
data. It holds the newest benchmarks (scenario S1) and, inside the remaining
development benchmarks, the newest systems (scenario S2):

* S1: benchmark families move as one unit (``configs/lift/benchmark_groups.json``)
  and a unit is dated by its earliest member. Dated units are sealed newest
  first until at least ``fraction`` of the benchmarks and of the evaluated
  pairs are sealed; units tied with the last sealed date are sealed too, so no
  development unit is newer than any sealed unit. Undated benchmarks stay in
  development.
* S2: one subject release-date cutoff over the development benchmarks; dated
  pairs released after it are sealed until at least ``fraction`` of the dated
  development pairs are. Undated subjects stay in development.

The selection functions are pure and take plain mappings, so tests need no
data. ``build_holdout`` reads the tables; ``write_holdout`` / ``load_holdout``
freeze the result with a SHA-256 check, and ``require_unsealed`` is the guard
every scorer calls before touching a benchmark or pair.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path

import pandas as pd

HOLDOUT_VERSION = "cl_holdout_v1"
DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs" / "cl" / "holdout.json"


class SealedDataError(RuntimeError):
    """Raised when sealed held-out data is requested outside a final run."""


def parse_date(value) -> pd.Timestamp | None:
    """Parse a table date such as ``2025-02`` or ``2025-12-16``; None if missing or invalid."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none", "null"}:
        return None
    parsed = pd.to_datetime(text, errors="coerce", format="mixed")
    return None if pd.isna(parsed) else pd.Timestamp(parsed).normalize()


def known_date(date) -> bool:
    """True for a real date; None and NaT (what pandas stores for a missing date) are unknown."""
    return date is not None and not pd.isna(date)


def benchmark_units(benchmarks: Iterable[str], groups: Iterable[Iterable[str]] = ()) -> dict[str, list[str]]:
    """Map a unit name to its member benchmarks; a group's name is its first member.

    Group members absent from ``benchmarks`` are ignored, as in
    ``paiec.folds.grouped_benchmark_folds``.
    """
    names = sorted(set(benchmarks))
    group_of: dict[str, str] = {}
    for members in map(sorted, groups):
        present = [name for name in members if name in names]
        for name in present:
            if name in group_of:
                raise ValueError(f"{name} is in more than one group")
            group_of[name] = present[0]
    units: dict[str, list[str]] = {}
    for name in names:
        units.setdefault(group_of.get(name, name), []).append(name)
    return units


def unit_dates(units: Mapping[str, Sequence[str]], dates: Mapping[str, pd.Timestamp | None]) -> dict:
    """Date each unit by its earliest dated member; undated units map to None."""
    result = {}
    for unit, members in units.items():
        known = [dates[name] for name in members if known_date(dates.get(name))]
        result[unit] = min(known) if known else None
    return result


def select_sealed_units(
    units: Mapping[str, Sequence[str]],
    dates: Mapping[str, pd.Timestamp | None],
    pair_counts: Mapping[str, int],
    fraction: float = 0.2,
) -> tuple[list[str], pd.Timestamp]:
    """Seal the newest dated units until both the benchmark and pair shares reach ``fraction``.

    Returns the sealed benchmarks (sorted) and the cutoff: the earliest date of
    a sealed unit. Every unit dated after the cutoff is sealed, and so is every
    unit dated on it (ties are never split).
    """
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1)")
    by_unit = unit_dates(units, dates)
    dated = sorted((date, unit) for unit, date in by_unit.items() if date is not None)
    total_benchmarks = sum(len(members) for members in units.values())
    total_pairs = sum(pair_counts.get(name, 0) for members in units.values() for name in members)
    if not dated or total_benchmarks == 0:
        raise ValueError("no dated benchmarks to seal")

    sealed: list[str] = []
    sealed_pairs = 0
    cutoff = None
    while dated:
        date, unit = dated.pop()  # newest first; ties pop in reverse name order
        if cutoff is not None and date < cutoff and (
            len(sealed) >= fraction * total_benchmarks and sealed_pairs >= fraction * total_pairs
        ):
            break
        cutoff = date
        sealed.extend(units[unit])
        sealed_pairs += sum(pair_counts.get(name, 0) for name in units[unit])
    if len(sealed) < fraction * total_benchmarks or sealed_pairs < fraction * total_pairs:
        raise ValueError("not enough dated benchmarks to reach the sealed fraction")
    return sorted(sealed), cutoff


def select_sealed_subjects(
    pair_dates: Mapping[tuple[str, str], pd.Timestamp | None],
    fraction: float = 0.2,
) -> tuple[dict[str, list[str]], pd.Timestamp]:
    """Seal (benchmark, subject) pairs released after one global date cutoff.

    The cutoff is the latest date such that pairs dated on or after it are at
    least ``fraction`` of the dated pairs. Returns sealed subject ids per
    benchmark and the cutoff.
    """
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1)")
    dated = sorted(((date, pair) for pair, date in pair_dates.items() if known_date(date)), reverse=True)
    if not dated:
        raise ValueError("no dated pairs to seal")
    needed = fraction * len(dated)
    count, cutoff = 0, None
    for date, _ in dated:
        if cutoff is not None and date < cutoff and count >= needed:
            break
        cutoff = date
        count += 1
    sealed: dict[str, list[str]] = {}
    for date, (benchmark, subject) in dated:
        if date >= cutoff:
            sealed.setdefault(benchmark, []).append(subject)
    return {benchmark: sorted(subjects) for benchmark, subjects in sorted(sealed.items())}, cutoff


@dataclass
class Holdout:
    """The frozen held-out test; ``sha256`` covers every other field."""

    version: str
    data_revision: str
    rule: dict
    benchmark_cutoff: str
    sealed_benchmarks: list[str]
    development_benchmarks: list[str]
    undated_benchmarks: list[str]
    subject_cutoff: str
    sealed_subjects: dict[str, list[str]]
    groups_sha256: str
    summary: dict = field(default_factory=dict)
    sha256: str = ""

    def content_hash(self) -> str:
        content = asdict(self)
        content.pop("sha256")
        return hashlib.sha256(_canonical(content).encode()).hexdigest()

    def is_sealed_benchmark(self, benchmark: str) -> bool:
        return benchmark.split("/")[0] in self._sealed_set

    def is_sealed_pair(self, benchmark: str, subject_id: str) -> bool:
        name = benchmark.split("/")[0]
        return name in self._sealed_set or str(subject_id) in self._sealed_subject_sets.get(name, ())

    @cached_property
    def _sealed_set(self) -> frozenset:
        return frozenset(self.sealed_benchmarks)

    @cached_property
    def _sealed_subject_sets(self) -> dict[str, frozenset]:
        return {name: frozenset(subjects) for name, subjects in self.sealed_subjects.items()}


def _canonical(content) -> str:
    return json.dumps(content, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def write_holdout(holdout: Holdout, path: str | Path = DEFAULT_PATH) -> Path:
    """Write the holdout with its hash; the output is byte-identical for identical content."""
    holdout.sha256 = holdout.content_hash()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_canonical(asdict(holdout)))
    return path


def load_holdout(path: str | Path = DEFAULT_PATH) -> Holdout:
    """Load the frozen holdout and refuse it if its content no longer matches its hash."""
    holdout = Holdout(**json.loads(Path(path).read_text()))
    if holdout.sha256 != holdout.content_hash():
        raise ValueError(f"{path} was edited after it was frozen (SHA-256 mismatch)")
    return holdout


def require_unsealed(
    holdout: Holdout,
    benchmarks: Iterable[str] = (),
    pairs: Iterable[tuple[str, str]] = (),
    *,
    final: bool = False,
) -> None:
    """Raise ``SealedDataError`` if any benchmark or pair is sealed, unless ``final``."""
    if final:
        return
    sealed = sorted({b for b in benchmarks if holdout.is_sealed_benchmark(b)})
    sealed_pairs = sorted({(b, s) for b, s in pairs if holdout.is_sealed_pair(b, s)})
    if sealed or sealed_pairs:
        shown = sealed[:5] + [f"{b}/{s}" for b, s in sealed_pairs[:5]]
        raise SealedDataError(
            f"{len(sealed)} sealed benchmarks and {len(sealed_pairs)} sealed pairs requested "
            f"(e.g. {', '.join(shown)}); score the held-out test only with final=True"
        )


# --- Reading the tables -------------------------------------------------------


def read_benchmark_meta(data_root: str | Path, benchmarks: Iterable[str]) -> pd.DataFrame:
    """One row per benchmark: parsed release date, domain and modality (as text)."""
    from paiec.schema import benchmark_dir

    rows = []
    for name in sorted(set(benchmarks)):
        meta = pd.read_parquet(benchmark_dir(data_root, name) / "benchmarks.parquet").iloc[0]
        rows.append({
            "benchmark": name,
            "release_date": parse_date(meta.get("release_date")),
            "domain": _as_text(meta.get("domain")),
            "modality": _as_text(meta.get("modality")),
        })
    return pd.DataFrame(rows).set_index("benchmark")


def _as_text(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if hasattr(value, "__iter__") and not isinstance(value, str):
        return ",".join(sorted(str(part) for part in value))
    return str(value)


def scoreable_pairs(data_root: str | Path, benchmark: str, max_pairs: int, min_items: int = 80) -> pd.DataFrame:
    """The pairs ``scripts/run_eval.py`` scores: first ``max_pairs`` eligible subjects by id.

    Columns: subject_id, release_date (parsed), accuracy. Uses the same
    eligibility as ``paiec.pairs.iter_pairs`` without building item records.
    """
    from paiec.schema import load_benchmark

    tables = load_benchmark(data_root, benchmark)
    responses = tables.responses[tables.responses["subject_id"].isin(tables.subjects.index)]
    distinct = responses.drop_duplicates(["subject_id", "item_id"]).groupby("subject_id").size()
    eligible = sorted(str(s) for s in distinct[distinct >= min_items].index)[:max_pairs]
    accuracy = responses.groupby(responses["subject_id"].astype(str))["label"].mean()
    subjects = tables.subjects.copy()
    subjects.index = subjects.index.astype(str)
    return pd.DataFrame({
        "subject_id": eligible,
        "release_date": [parse_date(subjects.loc[s].get("release_date")) for s in eligible],
        "accuracy": [float(accuracy.get(s, float("nan"))) for s in eligible],
    })


def build_holdout(
    data_root: str | Path,
    groups_path: str | Path,
    data_revision: str,
    *,
    fraction: float = 0.2,
    max_pairs: int = 20,
) -> tuple[Holdout, pd.DataFrame]:
    """Select the held-out test from the tables; also return the per-benchmark table used."""
    from paiec.folds import load_benchmark_groups
    from paiec.schema import training_benchmarks

    benchmarks = training_benchmarks(data_root)
    meta = read_benchmark_meta(data_root, benchmarks)
    pairs = {name: scoreable_pairs(data_root, name, max_pairs) for name in benchmarks}
    meta["pairs"] = [len(pairs[name]) for name in meta.index]
    meta["accuracy"] = [pairs[name]["accuracy"].mean() if len(pairs[name]) else float("nan")
                        for name in meta.index]

    # Benchmarks without a scoreable pair contribute nothing to either side; keep them in development.
    scored = [name for name in benchmarks if meta.at[name, "pairs"] > 0]
    groups = load_benchmark_groups(groups_path)
    units = benchmark_units(scored, groups)
    dates = meta["release_date"].to_dict()
    sealed, cutoff = select_sealed_units(units, dates, meta["pairs"].to_dict(), fraction)

    sealed_set = set(sealed)
    development = sorted(set(benchmarks) - sealed_set)
    undated = sorted(name for name in development if not known_date(dates.get(name)))
    pair_dates = {
        (name, subject): (date if known_date(date) else None)
        for name in development
        for subject, date in zip(pairs[name]["subject_id"], pairs[name]["release_date"])
    }
    sealed_subjects, subject_cutoff = select_sealed_subjects(pair_dates, fraction)

    meta["split"] = ["sealed" if name in sealed_set else "development" for name in meta.index]
    meta["sealed_subjects"] = [len(sealed_subjects.get(name, ())) for name in meta.index]
    n_pairs = int(meta["pairs"].sum())
    summary = {
        "benchmarks": len(benchmarks),
        "scored_benchmarks": len(scored),
        "sealed_benchmarks": len(sealed),
        "pairs": n_pairs,
        "sealed_pairs": int(meta.loc[sealed, "pairs"].sum()),
        "dated_development_pairs": sum(date is not None for date in pair_dates.values()),
        "sealed_subject_pairs": sum(map(len, sealed_subjects.values())),
    }
    holdout = Holdout(
        version=HOLDOUT_VERSION,
        data_revision=data_revision,
        rule={
            "scenario_s1": "newest family-grouped benchmark units by earliest release_date",
            "scenario_s2": "development pairs whose subject release_date is on or after subject_cutoff",
            "fraction": fraction,
            "max_pairs_per_benchmark": max_pairs,
            "min_items": 80,
        },
        benchmark_cutoff=cutoff.date().isoformat(),
        sealed_benchmarks=sealed,
        development_benchmarks=development,
        undated_benchmarks=undated,
        subject_cutoff=subject_cutoff.date().isoformat(),
        sealed_subjects=sealed_subjects,
        groups_sha256=hashlib.sha256(Path(groups_path).read_bytes()).hexdigest(),
        summary=summary,
    )
    holdout.sha256 = holdout.content_hash()
    return holdout, meta


__all__ = [
    "DEFAULT_PATH",
    "Holdout",
    "SealedDataError",
    "benchmark_units",
    "build_holdout",
    "load_holdout",
    "parse_date",
    "require_unsealed",
    "select_sealed_subjects",
    "select_sealed_units",
    "unit_dates",
    "write_holdout",
]
