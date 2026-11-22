"""The chronological held-out test: selection rule, freezing and the sealed-data guard."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from paiec.cl.holdout import (
    Holdout,
    SealedDataError,
    benchmark_units,
    load_holdout,
    parse_date,
    require_unsealed,
    select_sealed_subjects,
    select_sealed_units,
    unit_dates,
    write_holdout,
)

D = pd.Timestamp


def _ten_benchmarks():
    names = [f"b{i}" for i in range(10)]
    dates = {name: D(f"20{15 + i}-01-01") for i, name in enumerate(names)}
    return names, dates, {name: 10 for name in names}


def test_parse_date_accepts_mixed_formats_and_missing():
    assert parse_date("2025-02") == D("2025-02-01")
    assert parse_date("2025-12-16") == D("2025-12-16")
    assert parse_date("2025-12-16T08:30:00") == D("2025-12-16")
    for missing in (None, float("nan"), "", "nan", "NaT", "not a date"):
        assert parse_date(missing) is None


def test_units_keep_families_together_and_ignore_absent_members():
    units = benchmark_units(["a", "b", "c", "d"], [["b", "c", "zz"]])
    assert units == {"a": ["a"], "b": ["b", "c"], "d": ["d"]}
    with pytest.raises(ValueError):
        benchmark_units(["a", "b"], [["a", "b"], ["b"]])


def test_unit_date_is_earliest_dated_member():
    units = {"f": ["x", "y", "z"], "u": ["u"]}
    dates = {"x": D("2024-05-01"), "y": D("2023-01-01"), "z": None, "u": None}
    assert unit_dates(units, dates) == {"f": D("2023-01-01"), "u": None}


def test_seals_newest_units_until_fraction_reached():
    names, dates, pairs = _ten_benchmarks()
    sealed, cutoff = select_sealed_units(benchmark_units(names), dates, pairs, 0.2)
    assert sealed == ["b8", "b9"]
    assert cutoff == D("2023-01-01")


def test_pair_share_can_require_more_units():
    names, dates, pairs = _ten_benchmarks()
    pairs = {**pairs, "b8": 1, "b9": 1}  # newest two hold too few pairs
    sealed, _ = select_sealed_units(benchmark_units(names), dates, pairs, 0.2)
    assert sum(pairs[n] for n in sealed) >= 0.2 * sum(pairs.values())
    assert sealed == ["b6", "b7", "b8", "b9"]


def test_family_is_never_split_and_is_dated_by_earliest_member():
    names, dates, pairs = _ten_benchmarks()
    units = benchmark_units(names, [["b2", "b9"]])  # family dated 2017 by b2
    sealed, cutoff = select_sealed_units(units, dates, pairs, 0.2)
    assert ("b2" in sealed) == ("b9" in sealed)
    assert "b9" not in sealed  # the old member keeps the whole family in development
    assert sealed == ["b7", "b8"]


def test_every_sealed_unit_is_on_or_after_every_development_unit():
    names, dates, pairs = _ten_benchmarks()
    dates = {**dates, "b7": D("2023-01-01")}  # ties with b8
    units = benchmark_units(names)
    sealed, cutoff = select_sealed_units(units, dates, pairs, 0.2)
    assert {"b7", "b8", "b9"} <= set(sealed)  # the tie is sealed, not split
    development = [n for n in names if n not in sealed]
    assert all(dates[n] < cutoff for n in development)
    assert all(dates[n] >= cutoff for n in sealed)


def test_undated_benchmarks_stay_in_development():
    names, dates, pairs = _ten_benchmarks()
    dates = {**dates, "b9": None}
    sealed, _ = select_sealed_units(benchmark_units(names), dates, pairs, 0.2)
    assert "b9" not in sealed


def test_nat_counts_as_undated():
    # A missing date stored in a DataFrame column comes back as NaT, not None.
    names, dates, pairs = _ten_benchmarks()
    frame_dates = pd.Series({**dates, "b9": None}).to_dict()
    assert pd.isna(frame_dates["b9"]) and frame_dates["b9"] is not None
    sealed, _ = select_sealed_units(benchmark_units(names), frame_dates, pairs, 0.2)
    assert sealed == ["b7", "b8"]
    pair_dates = {("a", f"s{i}"): D(f"2024-01-{i + 1:02d}") for i in range(5)}
    pair_dates[("a", "nat")] = pd.NaT
    subjects, _ = select_sealed_subjects(pair_dates, 0.2)
    assert subjects == {"a": ["s4"]}


def test_selection_is_deterministic_under_input_order():
    names, dates, pairs = _ten_benchmarks()
    first = select_sealed_units(benchmark_units(names), dates, pairs, 0.3)
    second = select_sealed_units(benchmark_units(list(reversed(names))),
                                 dict(reversed(list(dates.items()))), pairs, 0.3)
    assert first == second


def test_not_enough_dated_units_raises():
    names, dates, pairs = _ten_benchmarks()
    dates = {name: (date if name == "b9" else None) for name, date in dates.items()}
    with pytest.raises(ValueError):
        select_sealed_units(benchmark_units(names), dates, pairs, 0.2)


def test_sealed_subjects_use_one_date_cutoff():
    pair_dates = {("a", f"s{i}"): D(f"2024-01-{i + 1:02d}") for i in range(10)}
    pair_dates[("b", "old")] = D("2020-01-01")
    pair_dates[("b", "new")] = D("2024-01-10")  # tied with a/s9
    pair_dates[("b", "undated")] = None
    sealed, cutoff = select_sealed_subjects(pair_dates, 0.2)
    dated = [d for d in pair_dates.values() if d is not None]
    count = sum(map(len, sealed.values()))
    assert count >= 0.2 * len(dated)
    assert all(pair_dates[(b, s)] >= cutoff for b, subjects in sealed.items() for s in subjects)
    assert "undated" not in sealed.get("b", [])
    assert "new" in sealed["b"] and "s9" in sealed["a"]


def _holdout() -> Holdout:
    return Holdout(
        version="cl_holdout_v1", data_revision="rev", rule={"fraction": 0.2},
        benchmark_cutoff="2025-01-01", sealed_benchmarks=["new1", "new2"],
        development_benchmarks=["old1", "old2"], undated_benchmarks=["old2"],
        subject_cutoff="2025-06-01", sealed_subjects={"old1": ["future"]},
        groups_sha256="abc",
    )


def test_write_then_load_round_trips_and_is_byte_identical(tmp_path):
    path = write_holdout(_holdout(), tmp_path / "holdout.json")
    first = path.read_bytes()
    loaded = load_holdout(path)
    assert loaded.sealed_benchmarks == ["new1", "new2"]
    write_holdout(loaded, path)
    assert path.read_bytes() == first


def test_edited_holdout_is_refused(tmp_path):
    path = write_holdout(_holdout(), tmp_path / "holdout.json")
    content = json.loads(path.read_text())
    content["sealed_benchmarks"] = ["new1"]
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="SHA-256"):
        load_holdout(path)


def test_guard_refuses_sealed_data_unless_final():
    holdout = _holdout()
    require_unsealed(holdout, ["old1", "old2/formatted_tables"], [("old1", "past")])
    with pytest.raises(SealedDataError):
        require_unsealed(holdout, ["old1", "new1"])
    with pytest.raises(SealedDataError):
        require_unsealed(holdout, pairs=[("old1", "future")])
    with pytest.raises(SealedDataError):
        require_unsealed(holdout, pairs=[("new2", "anyone")])
    require_unsealed(holdout, ["new1"], [("old1", "future")], final=True)
