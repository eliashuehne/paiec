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


def working_targets(questions: pd.DataFrame, rows: pd.DataFrame, labels_per_question: int,
                    rng: np.random.Generator) -> np.ndarray:
    """A noisy shift per question from a few labels: mean of the Newton working responses.

    For a label y with base probability p = sigmoid(start + level + mean shift), the working response
    (y - p) / (p (1 - p)) is a one-label estimate of the question's shift (clipped to [-6, 6]).
    """
    key = pd.MultiIndex.from_frame(questions[["benchmark", "item_id"]])
    position = pd.Series(np.arange(len(questions)), index=key)
    joined = rows.join(position.rename("position"), on=["benchmark", "item_id"], how="inner")
    joined = joined.assign(_order=rng.random(len(joined))).sort_values(["position", "_order"])
    sampled = joined[joined.groupby("position").cumcount() < labels_per_question]
    where = sampled["position"].to_numpy()
    centre = questions["shift"].to_numpy() - centred_shift(questions)  # each benchmark's mean shift
    p = sigmoid(sampled["start"].to_numpy() + questions["level"].to_numpy()[where] + centre[where])
    response = np.clip((sampled["label"].to_numpy() - p) / np.maximum(p * (1 - p), 1e-3), -6, 6)
    means = pd.Series(response).groupby(where).mean()
    target = np.full(len(questions), np.nan)
    target[means.index.to_numpy()] = means.to_numpy()
    return target


def centred_shift(questions: pd.DataFrame) -> np.ndarray:
    from .targets import centered

    return centered(questions)


def few_label_probe(questions: pd.DataFrame, rows: pd.DataFrame, x: np.ndarray, y: np.ndarray,
                    sizes=(5, 10, 20, 50, 100), draws: int = 5, labels_per_question: int = 2,
                    strict: bool = True, seed: int = 0) -> pd.DataFrame:
    """A new benchmark's own head from its first ``n`` questions (no transfer from other benchmarks).

    ``shift`` mode trains on the remembered shifts of the n questions (optimistic); ``labels`` mode on
    ``labels_per_question`` labels each (what a run sees). Test questions exclude the training
    questions and, with ``strict``, their near-twins. Scores are averaged over ``draws``.
    """
    rng = np.random.default_rng(seed)
    benchmarks = questions["benchmark"].to_numpy()
    texts = questions["text"].tolist()
    groups = np.full(len(y), -1)
    for benchmark in np.unique(benchmarks):
        index = np.flatnonzero(benchmarks == benchmark)
        groups[index] = twin_groups(x[index], [texts[i] for i in index]) + index.min()
    results = []
    for draw in range(draws):
        noisy = working_targets(questions, rows, labels_per_question, rng)
        for n in sizes:
            for mode, target in (("shift", y), ("labels", noisy)):
                prediction = np.full(len(y), np.nan)
                for benchmark in np.unique(benchmarks):
                    index = np.flatnonzero(benchmarks == benchmark)
                    if len(index) < n + 20:
                        continue
                    train = rng.choice(index, size=n, replace=False)
                    train = train[~np.isnan(target[train])]
                    if len(train) < 3:
                        continue
                    blocked = set(groups[train]) if strict else set()
                    test = np.array([i for i in index if i not in set(train) and groups[i] not in blocked]
                                    if strict else np.setdiff1d(index, train))
                    if len(test) < 10:
                        continue
                    model = ridge_loo(x[train], target[train] - target[train].mean())
                    prediction[test] = model(x[test])
                result = scores(questions, y, prediction, rows)
                result.pop("table")
                results.append({"draw": draw, "n": n, "mode": mode, **result})
    table = pd.DataFrame(results)
    return table.groupby(["mode", "n"], as_index=False)[["benchmarks", "questions", "spearman", "positive",
                                                          "room"]].mean()


__all__ = ["ALPHAS", "NEAR", "cross_predictions", "few_label_probe", "knn", "probe", "ridge_loo", "scores",
           "twin_groups", "within_predictions", "working_targets"]
