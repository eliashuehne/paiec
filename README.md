# LfHL — Learning from a Handful of Labels

LfHL is our entry to the NeurIPS Predictive AI Evaluation Competition. It
predicts whether an AI system will answer an item correctly and adapts using
revealed labels from systems on the same benchmark.

- [Technical report](report/LfHL.pdf)
- [Codabench competition](https://www.codabench.org/competitions/17828/) and selected submission **#1038337** (development Brier ALC **0.133303**)
- [Competition rules and predictor interface](https://aims.stanford.edu/competition)

## Build the selected LfHL submission

From a fresh checkout, use Python 3.10 and initialize the organizers' baseline
submodule at its pinned commit (`cc88a95`). Submission #1038337 uses the `start035` variant. It sets the starting probability
to 0.35 before the Bayesian update, disables the text prior, and keeps the
fitted update parameters. The build uses the checked-in weights and needs no
training data.

```bash
git clone https://github.com/eliashuehne/paiec.git
cd paiec
git submodule update --init
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
python scripts/build_submission.py --artifacts artifacts/pooled_offset_start035.npz --zip dist/pooled_offset_start035.zip
```

The build writes `dist/pooled_offset_start035.zip` and runs the organizers' ZIP checker.
The archive contains `model.py` at its root, the NumPy runtime modules, and the
fitted weights. At scoring time it runs offline and uses Codabench's default
random label acquisition.

## Reproduce training and evaluation

The downloader pins public [Measurement DB](https://huggingface.co/datasets/aims-foundations/measurement-db)
revision `54074453`. Request dataset access through Hugging Face and authenticate
before downloading. Refit to a separate path to preserve the released weights.

```bash
hf auth login
python scripts/download_data.py
python scripts/train_submission.py --out dist/retrained/pooled_offset.npz
python scripts/calibrate_submission.py --artifacts dist/retrained/pooled_offset.npz --start 0.35 --no-text-prior --out dist/retrained/pooled_offset_start035.npz
python scripts/build_submission.py --artifacts dist/retrained/pooled_offset_start035.npz --zip dist/retrained/pooled_offset_start035.zip
python scripts/run_eval.py --predictors pooled_offset --pool-sizes 2
```

The last command reruns the two-system result for the default LfHL configuration in Table 1. Appendix A of the
[report](report/LfHL.pdf) gives the full evaluation and figure commands,
including the other pool sizes, acquisition experiments, and pooling ablations.

## Baseline and exploratory work

The [organizers' baseline](https://github.com/aims-foundations/paiec_baseline/blob/cc88a95/README.md) documents the submission
format, baseline predictors, and Codabench tooling. The feature-screening
instructions below are for exploratory work.

## Feature lift loop

A fast check of whether a feature helps on benchmarks the model has never seen,
before running the full harness. Usage, guards and current baselines are in
[docs/lift.md](docs/lift.md).

```bash
python scripts/lift/build_lift_sample.py
python scripts/lift/run_lift.py --features runs/features/items.parquet --columns n_chars
```

Subject features (identity, release date, size, family, provider) and the
release-date estimates, with their results, are in [docs/subjects.md](docs/subjects.md).

## Continual learning (class project)

Continual-learning extensions of LfHL, with a chronological held-out test, are
on branch `cl/main` and described in [docs/cl.md](docs/cl.md).
