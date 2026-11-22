"""The development view hides sealed data from every existing loader."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from paiec.cl.dataview import StaleViewError, audit_view, build_view, cache_dir, load_view
from paiec.cl.holdout import Holdout
from paiec.prior import cache_dir as prior_cache_dir
from paiec.schema import load_benchmark, training_benchmarks

REVISION = "rev0"


def _write_benchmark(root, name, subjects):
    directory = root / name / "formatted_tables"
    directory.mkdir(parents=True)
    pd.DataFrame([{"benchmark_id": name, "response_type": "binary", "granularity": "item",
                   "release": "public", "release_date": "2024-01"}]).to_parquet(directory / "benchmarks.parquet")
    pd.DataFrame({"item_id": ["i0", "i1"], "content": ["q0", "q1"], "item_features": ["", ""]}).to_parquet(
        directory / "items.parquet")
    pd.DataFrame({"subject_id": subjects, "display_name": subjects}).to_parquet(directory / "subjects.parquet")
    pd.DataFrame([{"subject_id": s, "item_id": i, "response": 1.0, "trial": 1, "interactors": ""}
                  for s in subjects for i in ("i0", "i1")]).to_parquet(directory / "responses.parquet")


@pytest.fixture
def source(tmp_path):
    data = tmp_path / "payload" / "data"
    _write_benchmark(data, "old", ["s1", "s2", "future"])
    _write_benchmark(data, "plain", ["p1"])
    _write_benchmark(data, "new", ["n1"])
    (data / "manifest.json").write_text(json.dumps({"repo": "x", "revision": REVISION}))
    return data


def _holdout(revision=REVISION) -> Holdout:
    holdout = Holdout(
        version="cl_holdout_v1", data_revision=revision, rule={}, benchmark_cutoff="2025-01-01",
        sealed_benchmarks=["new"], development_benchmarks=["old", "plain"], undated_benchmarks=[],
        subject_cutoff="2025-01-01", sealed_subjects={"old": ["future"]}, groups_sha256="g",
    )
    holdout.sha256 = holdout.content_hash()
    return holdout


@pytest.mark.parametrize("copy", [False, True])
def test_view_removes_sealed_benchmarks_and_subjects(source, tmp_path, copy):
    view = build_view(_holdout(), source, tmp_path / "view", copy=copy)
    assert training_benchmarks(view.data) == ["old", "plain"]
    tables = load_benchmark(view.data, "old")
    assert set(tables.subjects.index) == {"s1", "s2"}
    assert set(tables.responses["subject_id"]) == {"s1", "s2"}
    assert set(load_benchmark(view.data, "plain").responses["subject_id"]) == {"p1"}
    audit = audit_view(view, _holdout())
    assert audit["leaked_benchmarks"] == [] and audit["leaked_subject_rows"] == 0
    assert (view.data / "plain" / "formatted_tables" / "items.parquet").is_symlink() is not copy
    assert view.manifest["filtered_tables"]["old/responses.parquet"] == {"rows_before": 6, "rows_after": 4}


def test_view_has_its_own_feature_cache(source, tmp_path):
    view = build_view(_holdout(), source, tmp_path / "view")
    assert cache_dir(view.data) == view.cache.resolve()
    assert prior_cache_dir(view.data).parent == view.cache.resolve()
    assert cache_dir(view.data) != cache_dir(source)


def test_view_keeps_revision_for_training_scripts(source, tmp_path):
    view = build_view(_holdout(), source, tmp_path / "view")
    assert json.loads((view.data / "manifest.json").read_text())["revision"] == REVISION


def test_view_refuses_overlap_and_wrong_revision(source, tmp_path):
    with pytest.raises(ValueError):
        build_view(_holdout(), source, source.parent)  # would share payload/cache
    with pytest.raises(ValueError):
        build_view(_holdout("other"), source, tmp_path / "view")


def test_load_view_detects_a_stale_view(source, tmp_path):
    build_view(_holdout(), source, tmp_path / "view")
    assert load_view(_holdout(), tmp_path / "view").manifest["revision"] == REVISION
    changed = _holdout()
    changed.sealed_subjects = {}
    changed.sha256 = changed.content_hash()
    with pytest.raises(StaleViewError):
        load_view(changed, tmp_path / "view")


def test_rebuild_replaces_the_previous_view(source, tmp_path):
    first = build_view(_holdout(), source, tmp_path / "view")
    second = build_view(_holdout(), source, tmp_path / "view")
    assert first.manifest == second.manifest
