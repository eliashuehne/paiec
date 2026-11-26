"""CL2 phase 0: targets, embedding cache and the probe (no language model needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from paiec.cl.text import embed as embed_module
from paiec.cl.text.probe import cross_predictions, probe, ridge_loo, scores, within_predictions
from paiec.cl.text.targets import benchmark_targets, centered


def synthetic(signal: float, benchmarks: int = 6, questions: int = 80, dim: int = 16, seed: int = 0):
    """Shifts that depend on a direction of the embedding with weight ``signal``; labels drawn from them."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=dim)
    rows, frames, xs = [], [], []
    for b in range(benchmarks):
        x = rng.normal(size=(questions, dim))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        shift = signal * 3.0 * (x @ direction) + (1 - signal) * rng.normal(size=questions)
        ids = [f"b{b}q{n}" for n in range(questions)]
        frames.append(pd.DataFrame({"benchmark": f"b{b}", "item_id": ids, "text": ids, "features": "",
                                    "level": 0.2, "shift": shift, "shift_variance": 0.05}))
        for item, s in zip(ids, shift):
            p = 1 / (1 + np.exp(-(0.2 + s)))
            rows += [{"benchmark": f"b{b}", "item_id": item, "start": 0.0, "label": float(rng.random() < p)}
                     for _ in range(10)]
        xs.append(x)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(rows), np.vstack(xs)


def test_centered_removes_each_benchmarks_weighted_mean():
    frame = pd.DataFrame({"benchmark": ["a", "a", "b"], "shift": [1.0, 3.0, 5.0], "shift_variance": [1.0, 1.0, 1.0]})
    assert np.allclose(centered(frame), [-1.0, 1.0, 0.0])


def test_ridge_loo_recovers_a_linear_map():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 5))
    y = x @ np.array([1.0, -2.0, 0.0, 0.5, 0.0])
    model = ridge_loo(x[:150], y[:150])
    assert np.corrcoef(model(x[150:]), y[150:])[0, 1] > 0.99


def test_probe_finds_signal_and_the_shuffled_control_does_not():
    questions, rows, x = synthetic(signal=0.9)
    y = centered(questions)
    benchmarks = questions["benchmark"].to_numpy()
    good = scores(questions, y, within_predictions(x, y, benchmarks, "ridge"), rows)
    control = scores(questions, y, within_predictions(x, y, benchmarks, "ridge", shuffle=True), rows)
    cross = scores(questions, y, cross_predictions(x, y, benchmarks), rows)
    assert good["spearman"] > 0.6 and good["room"] > 0.4
    assert abs(control["spearman"]) < 0.2 and control["room"] < 0.1
    assert cross["spearman"] > 0.6  # the same direction holds in every benchmark
    assert good["brier_oracle"] < good["brier_pred"] < good["brier_level"]


def test_no_signal_gives_no_room():
    questions, rows, x = synthetic(signal=0.0)
    table = probe(questions, rows, x, {}, centered(questions)).set_index("scenario")
    assert (table["room"] < 0.1).all() and set(table.index) == {
        "within_ridge", "within_knn", "within_strict", "within_shuffled", "cross_ridge"}


def test_embedding_cache_embeds_each_text_once(tmp_path, monkeypatch):
    calls = []

    def fake(model_name, texts, prefix, max_tokens, batch_size):
        calls.append(list(texts))
        return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)

    monkeypatch.setattr(embed_module, "_encode_sentence", fake)
    questions = pd.DataFrame({"text": ["a", "bb", "a"], "features": ["", "", ""]})
    first = embed_module.embed_questions(questions, "intfloat/multilingual-e5-small", out_dir=tmp_path,
                                         log=lambda *_: None)
    again = embed_module.embed_questions(questions, "intfloat/multilingual-e5-small", out_dir=tmp_path,
                                         log=lambda *_: None)
    assert np.array_equal(first, again) and first[0, 0] == first[2, 0] == 1
    assert calls == [["a", "bb"]] or calls == [["bb", "a"]]
    with pytest.raises(ValueError):
        embed_module.embed_questions(questions, "some/model", out_dir=tmp_path)


def test_benchmark_targets_map_shifts_to_item_ids(s2_setup_text):
    learner, data, name = s2_setup_text
    questions, rows = benchmark_targets(learner, data, name)
    assert questions["item_id"].is_unique and set(rows["item_id"]) <= set(questions["item_id"])
    easy = questions.set_index("item_id")["shift"]
    assert easy["i000"] > easy["i099"]  # the first 30 questions are easy


@pytest.fixture
def s2_setup_text(tmp_path):
    import json

    from paiec.cl.learners import MemoryLfHL
    from paiec.cl.learners.drift import KalmanBank
    from paiec.pooled_offset import PooledOffset

    from conftest import ITEMS, write_benchmark

    data = tmp_path / "data"
    write_benchmark(data, "b0", [f"s{k}" for k in range(4)], 0, "2020-01", easy=set(ITEMS[:30]))
    (data / "manifest.json").write_text(json.dumps({"revision": "rev0"}))
    learner = MemoryLfHL()
    learner.model = PooledOffset(level=0.0, tau=1.5, sigma=0.75, share=0.8, item_sigma=1.5)
    learner.bank = KalmanBank()
    return learner, data, "b0"


def test_merge_embeddings_adds_only_new_texts(tmp_path):
    frame = pd.DataFrame({"sha1": ["a", "b"], "embedding": [np.ones(2, np.float32), np.zeros(2, np.float32)]})
    assert embed_module.merge_embeddings("Qwen/Qwen2.5-0.5B", frame, out_dir=tmp_path) == 2
    assert embed_module.merge_embeddings("Qwen/Qwen2.5-0.5B", frame, out_dir=tmp_path) == 0
    assert len(pd.read_parquet(embed_module.cache_path("Qwen/Qwen2.5-0.5B", tmp_path))) == 2


def test_strict_folds_keep_near_twins_together():
    from paiec.cl.text.probe import twin_groups

    x = np.array([[1.0, 0.0], [1.0, 0.001], [0.0, 1.0], [0.6, 0.8]])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    groups = twin_groups(x, ["a", "b", "c", "c"])
    assert groups[0] == groups[1] and groups[2] == groups[3] and groups[0] != groups[2]


def test_few_label_probe_learns_more_with_more_questions():
    from paiec.cl.text.probe import few_label_probe, working_targets

    questions, rows, x = synthetic(signal=0.9, questions=150)
    y = centered(questions)
    noisy = working_targets(questions, rows, 2, np.random.default_rng(0))
    assert np.corrcoef(noisy[~np.isnan(noisy)], y[~np.isnan(noisy)])[0, 1] > 0.3  # noisy but informative
    table = few_label_probe(questions, rows, x, y, sizes=(5, 50), draws=2).set_index(["mode", "n"])
    assert table.loc[("shift", 50), "spearman"] > table.loc[("shift", 5), "spearman"]
    assert table.loc[("shift", 50), "spearman"] > table.loc[("labels", 50), "spearman"] > 0.2
