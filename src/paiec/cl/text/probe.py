"""Phase 0 probe: can question embeddings predict C's question shifts? (docs/cl.md, section 11)

Targets are the centred shifts (``targets.centered``): each benchmark's level
is given, so only the order of its questions is predicted, as in the report's
language-model pilot (appendix "app:lm").

* ``within``: 5-fold over the questions of one benchmark (ridge regression with
  leave-one-out choice of the penalty, and k nearest neighbours). This is the
  case of questions C has not kept, or never saw, in a benchmark it knows.
* ``cross``: leave one benchmark family out; ridge on all other benchmarks.
  This is the case of a new benchmark (S1).
* ``shuffled``: ``within`` with the embeddings permuted inside each benchmark
  (a control that must give about 0).
* ``within_strict``: ``within`` where questions with the same text, or with
  cosine above ``NEAR`` (near-identical variants of one template), share a
  fold. Many benchmarks are templated, so random folds let a question be
  predicted from its near-twin.

Scores, per benchmark and then averaged with equal weight:

* Spearman correlation of predicted and remembered shifts;
* Brier of the fit's labels with p = sigmoid(start + level + mean shift + y),
  for y = 0 (level only), y = the prediction, and y = the remembered shift (the
  oracle); ``room`` = (B_level - B_pred) / (B_level - B_oracle).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
NEAR = 0.995


def twin_groups(x: np.ndarray, texts, near: float = NEAR) -> np.ndarray:
    """Connected groups of questions with the same text or cosine above ``near``."""
    parent = list(range(len(x)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(*np.nonzero(np.triu(x @ x.T > near, 1))):
        parent[find(a)] = find(b)
    first = {}
    for k, text in enumerate(texts):
        if text in first:
            parent[find(k)] = find(first[text])
        else:
            first[text] = k
    return np.array([find(k) for k in range(len(x))])


def ridge_loo(x: np.ndarray, y: np.ndarray, alphas=ALPHAS):
    """Kernel ridge (linear kernel) with the penalty chosen by exact leave-one-out error."""
    kernel = x @ x.T
    values, vectors = np.linalg.eigh(kernel)
    projected = vectors.T @ y
    best = None
    for alpha in alphas:
        shrink = values / (values + alpha)
        fitted = vectors @ (shrink * projected)
        hat = np.einsum("ij,j,ij->i", vectors, shrink, vectors)
        loo = np.mean(((y - fitted) / np.maximum(1 - hat, 1e-9)) ** 2)
        if best is None or loo < best[0]:
            best = (loo, alpha)
    alpha = best[1]
    dual = vectors @ (projected / (values + alpha))
    return lambda z: (z @ x.T) @ dual


def knn(x: np.ndarray, y: np.ndarray, k: int = 10, prior: float = 1.0):
    """Similarity-weighted mean of the k nearest shifts, shrunk to 0 by ``prior`` pseudo-weight."""
    def predict(z):
        similarity = z @ x.T
        top = np.argpartition(-similarity, min(k, len(y) - 1), axis=1)[:, :k]
        weight = np.clip(np.take_along_axis(similarity, top, axis=1), 0, None)
        return (weight * y[top]).sum(1) / (weight.sum(1) + prior)
    return predict


def within_predictions(x: np.ndarray, y: np.ndarray, benchmarks: np.ndarray, method: str, folds: int = 5,
                       min_questions: int = 40, seed: int = 0, shuffle: bool = False,
                       texts=None) -> np.ndarray:
    """Out-of-fold predictions inside each benchmark; with ``texts``, near-twins share a fold."""
    prediction = np.full(len(y), np.nan)
    rng = np.random.default_rng(seed)
    for benchmark in np.unique(benchmarks):
        index = np.flatnonzero(benchmarks == benchmark)
        if len(index) < min_questions:
            continue
        features = x[index][rng.permutation(len(index))] if shuffle else x[index]
        if texts is None:
            assignment = rng.permutation(len(index)) % folds
        else:
            groups = twin_groups(x[index], [texts[i] for i in index])
            names = np.unique(groups)
            fold_of = dict(zip(names, rng.permutation(len(names)) % folds))
            assignment = np.array([fold_of[g] for g in groups])
        for fold in range(folds):
            train, test = assignment != fold, assignment == fold
            if not test.any() or train.sum() < 5:
                continue
            model = (ridge_loo if method == "ridge" else knn)(features[train], y[index][train])
            prediction[index[test]] = model(features[test])
    return prediction


def cross_predictions(x: np.ndarray, y: np.ndarray, families: np.ndarray, alphas=ALPHAS) -> np.ndarray:
    """Leave-one-family-out ridge (primal); for each family the penalty is the best on the other families."""
    d = x.shape[1]
    gram, moment = x.T @ x, x.T @ y
    names = np.unique(families)
    parts = {f: np.flatnonzero(families == f) for f in names}
    out_of_family = {}
    for alpha in alphas:
        prediction = np.zeros(len(y))
        for family, index in parts.items():
            xf = x[index]
            weights = np.linalg.solve(gram - xf.T @ xf + alpha * np.eye(d), moment - xf.T @ y[index])
            prediction[index] = xf @ weights
        out_of_family[alpha] = prediction
    chosen = np.zeros(len(y))
    for family, index in parts.items():
        others = np.ones(len(y), dtype=bool)
        others[index] = False
        alpha = min(alphas, key=lambda a: np.mean((out_of_family[a][others] - y[others]) ** 2))
        chosen[index] = out_of_family[alpha][index]
    return chosen


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def scores(questions: pd.DataFrame, y: np.ndarray, prediction: np.ndarray, rows: pd.DataFrame) -> dict:
    """Mean over benchmarks of Spearman and Brier (level only, prediction, oracle); share of the room."""
    frame = questions.assign(y=y, prediction=prediction, offset=questions["level"] + questions["shift"] - y).dropna(subset=["prediction"])
    per_question = frame.set_index(["benchmark", "item_id"])
    joined = rows.join(per_question[["y", "prediction", "offset"]], on=["benchmark", "item_id"], how="inner")
    results = []
    for benchmark, part in joined.groupby("benchmark"):
        base = part["start"] + part["offset"]
        label = part["label"].to_numpy()
        brier = {name: float(np.mean((sigmoid(base + shift) - label) ** 2))
                 for name, shift in (("level", 0.0), ("pred", part["prediction"]), ("oracle", part["y"]))}
        q = frame[frame["benchmark"] == benchmark]
        rho = q["y"].rank().corr(q["prediction"].rank()) if len(q) > 2 else np.nan
        results.append({"benchmark": benchmark, "spearman": rho, **brier})
    table = pd.DataFrame(results)
    room = (table["level"].mean() - table["pred"].mean()) / (table["level"].mean() - table["oracle"].mean())
    return {"benchmarks": len(table), "questions": len(frame), "spearman": table["spearman"].mean(),
            "positive": float((table["spearman"] > 0).mean()), "brier_level": table["level"].mean(),
            "brier_pred": table["pred"].mean(), "brier_oracle": table["oracle"].mean(), "room": room,
            "table": table}


def probe(questions: pd.DataFrame, rows: pd.DataFrame, x: np.ndarray, families: Mapping[str, str],
          y: np.ndarray) -> pd.DataFrame:
    """All scenarios for one embedding matrix ``x`` (rows aligned with ``questions``)."""
    benchmarks = questions["benchmark"].to_numpy()
    family = np.array([families.get(b, b) for b in benchmarks])
    runs = {
        "within_ridge": within_predictions(x, y, benchmarks, "ridge"),
        "within_knn": within_predictions(x, y, benchmarks, "knn"),
        "within_strict": within_predictions(x, y, benchmarks, "ridge", texts=questions["text"].tolist()),
        "within_shuffled": within_predictions(x, y, benchmarks, "ridge", shuffle=True),
        "cross_ridge": cross_predictions(x, y, family),
    }
    rows_out = []
    for name, prediction in runs.items():
        result = scores(questions, y, prediction, rows)
        result.pop("table")
        rows_out.append({"scenario": name, **result})
    return pd.DataFrame(rows_out)


__all__ = ["NEAR", "twin_groups", "ALPHAS", "cross_predictions", "knn", "probe", "ridge_loo", "scores", "within_predictions"]
