"""Question embeddings from open models run locally (docs/cl.md, section 11).

Two kinds of model:

* ``sentence``: a sentence encoder (sentence-transformers), e.g.
  ``intfloat/multilingual-e5-small`` (queries take the prefix "query: ");
* ``decoder``: an open decoder LLM (transformers), e.g. ``Qwen/Qwen2.5-0.5B``;
  the embedding is the mean of the last hidden states over the tokens.

Embeddings are cached in ``<dir>/embeddings/<model>.parquet`` by the SHA-1 of
the text, so a question is embedded once per model. Every model must be
released before the holdout cutoffs (see ``MODELS``).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .targets import DEFAULT_DIR

# Model -> (kind, release date, prefix). Release dates are before the S2 cutoff (2025-02-27).
MODELS = {
    "intfloat/multilingual-e5-small": ("sentence", "2023-06", "query: "),
    "intfloat/multilingual-e5-base": ("sentence", "2023-06", "query: "),
    "BAAI/bge-small-en-v1.5": ("sentence", "2023-09", ""),
    "Qwen/Qwen2.5-0.5B": ("decoder", "2024-09", ""),
    "Qwen/Qwen2.5-1.5B": ("decoder", "2024-09", ""),
}


def text_of(text: str, features: str) -> str:
    return f"{features}\n{text}" if features else text


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


_LOADED: dict = {}


def _encode_sentence(model_name, texts, prefix, max_tokens, batch_size):
    from sentence_transformers import SentenceTransformer

    if model_name not in _LOADED:
        _LOADED[model_name] = SentenceTransformer(model_name, device=device())
    model = _LOADED[model_name]
    model.max_seq_length = max_tokens
    return model.encode([prefix + t for t in texts], batch_size=batch_size, normalize_embeddings=True,
                        show_progress_bar=False, convert_to_numpy=True)


def _encode_decoder(model_name, texts, max_tokens, batch_size):
    import torch
    from transformers import AutoModel, AutoTokenizer

    where = device()
    if model_name not in _LOADED:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.padding_side = "right"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        dtype = torch.float16 if where != "cpu" else torch.float32
        _LOADED[model_name] = (tokenizer, AutoModel.from_pretrained(model_name, dtype=dtype).to(where).eval())
    tokenizer, model = _LOADED[model_name]
    order = np.argsort([len(t) for t in texts])  # similar lengths in a batch: less padding
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            index = order[start : start + batch_size]
            batch = tokenizer([texts[i] for i in index], padding=True, truncation=True, max_length=max_tokens,
                              return_tensors="pt").to(where)
            hidden = model(**batch).last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            out[index] = torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy()
    return out


def cache_path(model_name: str, out_dir: Path = DEFAULT_DIR) -> Path:
    return Path(out_dir) / "embeddings" / (model_name.replace("/", "__") + ".parquet")


def merge_embeddings(model_name: str, frame: pd.DataFrame, out_dir: Path = DEFAULT_DIR) -> int:
    """Add (sha1, embedding) rows made elsewhere (e.g. on Colab) to a model's cache; returns rows added."""
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name!r}")
    path = cache_path(model_name, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["sha1", "embedding"])
    new = frame[~frame["sha1"].isin(set(cache["sha1"]))][["sha1", "embedding"]]
    pd.concat([cache, new], ignore_index=True).to_parquet(path)
    return len(new)


def embed_questions(questions: pd.DataFrame, model_name: str, *, out_dir: Path = DEFAULT_DIR,
                    max_tokens: int = 256, batch_size: int = 32, chunk: int = 2048, log=print) -> np.ndarray:
    """Embeddings aligned with ``questions`` (text + features); new texts are embedded and cached."""
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name!r}; known: {sorted(MODELS)}")
    kind, _, prefix = MODELS[model_name]
    texts = [text_of(t, f) for t, f in zip(questions["text"], questions["features"])]
    keys = [sha1(t) for t in texts]
    path = cache_path(model_name, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["sha1", "embedding"])
    known = dict(zip(cache["sha1"], cache["embedding"]))
    missing = sorted({k: t for k, t in zip(keys, texts) if k not in known}.items())
    for start in range(0, len(missing), chunk):
        part = missing[start : start + chunk]
        batch = [t for _, t in part]
        if kind == "sentence":
            vectors = _encode_sentence(model_name, batch, prefix, max_tokens, batch_size)
        else:
            vectors = _encode_decoder(model_name, batch, max_tokens, batch_size)
        known.update({k: v.astype(np.float32) for (k, _), v in zip(part, vectors)})
        pd.DataFrame({"sha1": list(known), "embedding": list(known.values())}).to_parquet(path)
        log(f"{model_name}: {min(start + chunk, len(missing))}/{len(missing)} new texts embedded")
    return np.stack([np.asarray(known[k], dtype=np.float32) for k in keys])


__all__ = ["MODELS", "cache_path", "embed_questions", "merge_embeddings", "sha1", "text_of"]
