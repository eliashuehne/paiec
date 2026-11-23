"""Benchmark streams: warm-up split, chronological and random orders, families kept together."""

from __future__ import annotations

import pandas as pd
import pytest

from paiec.cl.streams import build_stream, view_stream

D = pd.Timestamp
NAMES = [f"b{n}" for n in range(8)]
DATES = {name: D(f"20{16 + n}-01-01") for n, name in enumerate(NAMES)}


def test_chronological_stream_puts_oldest_in_warmup_and_orders_steps():
    stream = build_stream(NAMES, DATES, warmup_fraction=0.25)
    assert stream.warmup == ("b0", "b1")
    assert stream.steps == ("b2", "b3", "b4", "b5", "b6", "b7")


def test_undated_benchmarks_go_to_warmup():
    dates = {**DATES, "b7": None, "b5": pd.NaT}
    stream = build_stream(NAMES, dates, warmup_fraction=0.25)
    assert {"b5", "b7"} <= set(stream.warmup)
    assert "b5" not in stream.steps and "b7" not in stream.steps
    assert len(stream.warmup) >= 2


def test_families_stay_adjacent_and_on_one_side():
    stream = build_stream(NAMES, DATES, [["b1", "b6"]], warmup_fraction=0.25)  # family dated by b1
    assert {"b1", "b6"} <= set(stream.warmup)
    stream = build_stream(NAMES, DATES, [["b3", "b6"]], warmup_fraction=0.25)
    steps = list(stream.steps)
    assert steps.index("b6") == steps.index("b3") + 1


def test_random_order_keeps_warmup_and_permutes_steps_deterministically():
    chrono = build_stream(NAMES, DATES)
    first = build_stream(NAMES, DATES, order="random", seed=3)
    again = build_stream(NAMES, DATES, order="random", seed=3)
    other = build_stream(NAMES, DATES, order="random", seed=4)
    assert first.warmup == chrono.warmup
    assert sorted(first.steps) == sorted(chrono.steps)
    assert first == again and first.steps != other.steps


def test_invalid_options_raise():
    with pytest.raises(ValueError):
        build_stream(NAMES, DATES, order="reverse")
    with pytest.raises(ValueError):
        build_stream(NAMES, {name: None for name in NAMES})  # everything would be warm-up


def test_view_stream_reads_dates_from_the_view(dev_setup, tmp_path):
    groups = tmp_path / "groups.json"
    groups.write_text('{"groups": {}}')
    stream = view_stream(dev_setup.view.data, groups, warmup_fraction=0.3)
    assert stream.warmup == ("d0", "d1")
    assert stream.steps == ("d2", "d3", "d4", "d5")
    assert "sealed" not in stream.warmup + stream.steps


def test_shuffled_order_draws_warmup_and_steps_at_random():
    first = build_stream(NAMES, DATES, order="shuffled", seed=5)
    again = build_stream(NAMES, DATES, order="shuffled", seed=5)
    other = build_stream(NAMES, DATES, order="shuffled", seed=6)
    assert first == again and (first.warmup, first.steps) != (other.warmup, other.steps)
    assert sorted(first.warmup + first.steps) == NAMES and len(first.warmup) == 2
    dates = {**DATES, "b0": None}
    assert "b0" in build_stream(NAMES, dates, order="shuffled", seed=5).warmup + \
        build_stream(NAMES, dates, order="shuffled", seed=5).steps  # undated may be a step
    family = build_stream(NAMES, DATES, [["b3", "b6"]], order="shuffled", seed=5)
    assert ("b3" in family.warmup) == ("b6" in family.warmup)
