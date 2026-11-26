"""CL2 phase 0: do open-model embeddings predict C's question shifts? (docs/cl.md, section 11)

    python scripts/cl/text_probe.py targets                      # once: C's shifts on the dev view
    python scripts/cl/text_probe.py embed --model intfloat/multilingual-e5-small
    python scripts/cl/text_probe.py evaluate --models intfloat/multilingual-e5-small Qwen/Qwen2.5-0.5B
    python scripts/cl/text_probe.py export     # texts for notebooks/cl2_embed_colab.ipynb (GPU models)
    python scripts/cl/text_probe.py import --model Qwen/Qwen2.5-0.5B --file Qwen__Qwen2.5-0.5B.parquet

Development view only. Targets and embeddings go to payload/cl/text/; results
to runs/cl/text/<time>_probe/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paiec.cl.dataview import DEFAULT_VIEW, load_view, subset_view  # noqa: E402
from paiec.cl.final import git_state  # noqa: E402
from paiec.cl.holdout import DEFAULT_PATH, load_holdout  # noqa: E402
from paiec.cl.learners import MemoryLfHL  # noqa: E402
from paiec.cl.learners.static import fit_lfhl  # noqa: E402
from paiec.cl.streams import view_stream  # noqa: E402
from paiec.cl.text.embed import MODELS, embed_questions, merge_embeddings, sha1, text_of  # noqa: E402
from paiec.cl.text.probe import few_label_probe, probe  # noqa: E402
from paiec.cl.text.targets import DEFAULT_DIR, build_targets, centered, load_targets  # noqa: E402
from paiec.folds import load_benchmark_groups  # noqa: E402

GROUPS = ROOT / "configs" / "lift" / "benchmark_groups.json"


def families() -> dict:
    return {member: group[0] for group in load_benchmark_groups(GROUPS) for member in group}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["targets", "embed", "evaluate", "export", "import"])
    parser.add_argument("--few", action="store_true", help="evaluate: the few-label probe instead")
    parser.add_argument("--file", type=Path, help="import: embeddings parquet (sha1, embedding) from Colab")
    parser.add_argument("--model", choices=sorted(MODELS))
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS))
    parser.add_argument("--max-questions", type=int, default=1000, help="targets: questions per benchmark")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--view", type=Path, default=DEFAULT_VIEW)
    parser.add_argument("--holdout", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()

    if args.step == "targets":
        holdout = load_holdout(args.holdout)
        view = load_view(holdout, args.view)
        stream = view_stream(view.data, GROUPS)
        learner = MemoryLfHL(max_questions=args.max_questions)
        learner.model = fit_lfhl(subset_view(view, stream.warmup), stream.warmup)
        out = build_targets(learner, view.data, [*stream.warmup, *stream.steps], args.dir)
        questions, _ = load_targets(args.dir)
        (out / "config.json").write_text(json.dumps({"git": git_state(), "holdout_sha256": holdout.sha256,
                                                     "max_questions": args.max_questions,
                                                     "warmup": list(stream.warmup)}, indent=2))
        print(f"{len(questions)} questions in {questions['benchmark'].nunique()} benchmarks -> {out}")
        return

    questions, rows = load_targets(args.dir)
    if args.step == "export":
        texts = sorted({sha1(t): t[:4000] for t in (text_of(a, b) for a, b in
                                                     zip(questions["text"], questions["features"]))}.items())
        out = args.dir / "export" / "texts.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(texts, columns=["sha1", "text"]).to_parquet(out)
        print(f"{len(texts)} texts (first 4,000 characters; models read 256 tokens) -> {out}")
        return
    if args.step == "import":
        if not (args.model and args.file):
            parser.error("--model and --file are required")
        added = merge_embeddings(args.model, pd.read_parquet(args.file), out_dir=args.dir)
        print(f"{added} embeddings added to the {args.model} cache")
        return
    if args.step == "embed":
        if not args.model:
            parser.error("--model is required")
        started = time.time()
        embed_questions(questions, args.model, out_dir=args.dir, max_tokens=args.max_tokens,
                        batch_size=args.batch_size)
        print(f"embedded {len(questions)} questions with {args.model} in {time.time() - started:.0f}s")
        return

    if not args.models:
        parser.error("--models is required")
    y = centered(questions).clip(-6, 6)  # a few shifts are ±30 (all systems right or wrong)
    groups = families()
    run_dir = ROOT / "runs" / "cl" / "text" / f"{time.strftime('%Y%m%d-%H%M%S')}_{'few' if args.few else 'probe'}"
    run_dir.mkdir(parents=True)
    results = []
    for model in args.models:
        x = embed_questions(questions, model, out_dir=args.dir, max_tokens=args.max_tokens, log=lambda *_: None)
        if args.few:
            results.append(few_label_probe(questions, rows, x, y).assign(model=model, scenario="few"))
        else:
            results.append(probe(questions, rows, x, groups, y).assign(model=model))
        print(f"{model} done", flush=True)
    table = pd.concat(results, ignore_index=True)
    table.to_csv(run_dir / "results.csv", index=False)
    (run_dir / "config.json").write_text(json.dumps({"git": git_state(), "models": args.models,
                                                     "max_tokens": args.max_tokens}, indent=2))
    columns = ["model", "scenario", *(["mode", "n"] if args.few else []), "benchmarks", "questions", "spearman",
               "positive", "room"]
    print(table[columns].round(3).to_string(index=False))
    print(f"\nwrote {run_dir}")


if __name__ == "__main__":
    main()
