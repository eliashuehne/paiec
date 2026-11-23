# Continual learning for PAIEC

Written in Simplified Technical English (ASD-STE100).

This document is the reference for the continual-learning (CL) work of the
INFO290T class project. It gives the purpose, the held-out test, the protocol,
the research directions and the experiment log. All CL work is on branch
`cl/main` and on feature branches from it. Branch `main` keeps the frozen
competition state of the [technical report](../report/LfHL.tex).

## 1. Purpose

LfHL predicts P(correct) for a system on a question of an unseen benchmark. It
fits its hyperparameters one time, with a grid search over the public
benchmarks. After that, it does not change.

The CL goal is a predictor that improves as benchmarks arrive in a stream. We
measure three properties:

- **Forward transfer.** Does the predictor score better on a new benchmark after
  it has seen more benchmarks?
- **Stability.** Does the predictor keep its performance on old benchmarks
  after it learns new ones?
- **Adaptation.** Does the predictor correct a shift in the data, for example
  the shift between public and platform data that the report found?

The report gives an important limit. Features learned on other benchmarks
improve ALC by 0.001 or less. Thus we expect small forward transfer on new
benchmarks (scenario S1). We expect larger gains where knowledge can be used
again (scenario S2).

## 2. Held-out test

### 2.1 Why we need it

The competition is closed. We cannot score on the hidden Codabench benchmarks.
Thus we make our own sealed test from the public Measurement DB, revision
`54074453`.

LfHL had no held-out test. Its cross-validation used all 160 benchmarks, and
`artifacts/*.npz` were trained on all of them. Thus:

- Do not score the released weights in `artifacts/` on the held-out test.
- Refit LfHL on the development benchmarks only. Use that refit as the
  baseline.

### 2.2 The rule (chronological)

The held-out test contains the newest benchmarks. CL learns from the past and
is tested on the future.

1. The universe is `paiec.schema.training_benchmarks` (160 benchmarks).
2. A unit is one benchmark family from `configs/lift/benchmark_groups.json`,
   or one benchmark without a family. A family never crosses the boundary.
3. The date of a unit is the earliest `release_date` of its members.
4. Sort the dated units by date. Seal the newest units until at least 20% of
   the benchmarks and at least 20% of the scoreable pairs are sealed.
5. Undated benchmarks stay in development.
6. Scenario S2: in the development benchmarks, the newest 20% of subjects (by
   `subjects.parquet.release_date`) are sealed "future systems".

`configs/cl/holdout.json` keeps the frozen result with a SHA-256 check.
`paiec.cl.holdout` makes and loads this file.

### 2.3 Rules for use

- Do all tuning and model selection on development benchmarks only. Use the
  development view for this: it is a copy of the data without the sealed
  benchmarks and pairs, so a development run cannot read them.

  ```bash
  python scripts/cl/make_dev_view.py        # payload/cl/dev/data (symlinks, about 2 s)
  python scripts/run_eval.py --data payload/cl/dev/data --predictors pooled_offset
  ```

  The view has its own feature cache (`payload/cl/dev/cache`). Do not put a
  view directly in `payload/`: it would then share `payload/cache` with the
  full data. For Google Drive or Colab, use `--copy --root <folder>`, because
  Drive does not keep symlinks.
- Score the held-out test only with `--final`. Each final run is recorded in
  `runs/cl/final_log.jsonl`.
- Score the held-out test in platform conditions: pools of M = 1, 2, 5 and all
  (M = 2 is the main result), random acquisition, at most 20 pairs per
  benchmark and 200 evaluation questions per pair.

### 2.4 Composition

Make or check the file with these commands:

```bash
python scripts/cl/make_holdout.py            # writes configs/cl/holdout.json (about 40 s)
python scripts/cl/make_holdout.py --check    # rebuilds and compares, writes nothing
```

The frozen file has SHA-256 `60088a8b799a…`. Of the 160 eligible
benchmarks, 142 have scoreable pairs. The other 18 have no scoreable pair. They
stay in development and have no effect on the result.

| | Benchmarks | Pairs | Mean accuracy | Release dates |
|---|---|---|---|---|
| S1 sealed | 31 of 142 (21.8%) | 448 of 1,720 (26.0%) | 0.546 | 2025-07-01 to 2026-06-01 |
| Development | 111 | 1,272 | 0.509 | 2016-03-01 to 2026-04-01 (6 undated) |

- **S1 cutoff:** 2025-07-01. The total of 1,720 pairs is the same as in the
  report.
- **S2 cutoff:** 2025-02-27. 136 of 671 dated development pairs (20.3%) in 27
  benchmarks are sealed. Exclude these pairs from all development work.
- **Known exception:** `ikp` (2026-04) stays in development because its family
  (`adaptivestep_family`) has an older member. This is correct: the family
  rule prevents leakage through shared questions.

Known shift between sealed and development benchmarks (share of benchmarks
with each domain tag):

| Domain | Development | Sealed |
|---|---|---|
| reasoning | 0.29 | 0.45 |
| education | 0.00 | 0.23 |
| agents_and_tool_use | 0.12 | 0.19 |
| science | 0.04 | 0.16 |
| mathematics | 0.08 | 0.13 |
| knowledge | 0.15 | 0.10 |
| safety | 0.14 | 0.10 |

The sealed benchmarks are newer and contain more reasoning, education and
agent benchmarks. Their mean accuracy is higher. This shift is real, and it is
similar to the shift between public and platform data in the report. A CL
method that adapts to it (direction B) has an advantage, and that is correct.
Do not change the held-out test to remove the shift.

## 3. Baseline to beat

The baseline is LfHL and its `start035` variant, refit on development
benchmarks only and scored one time on the held-out test (run
`runs/cl/final/20261122-110708_lfhl_baseline`, commit `e3ed39d`).

| ALC (B0) | M = 1 | M = 2 | M = 5 | M = all |
|---|---|---|---|---|
| S1, LfHL | **.2214** (.2676) | **.2173** | **.2121** | **.2047** |
| S1, LfHL start 0.35 | .2244 (.2800) | .2199 | .2142 | .2066 |
| S2, LfHL | **.1884** (.2170) | **.1857** | **.1831** | **.1809** |
| S2, LfHL start 0.35 | .2057 (.2853) | .1993 | .1938 | .1907 |

S1 has 448 pairs on 31 benchmarks. S2 has 136 pairs on 27 benchmarks. The
main value to beat is **S1, LfHL, M = 2: .2173**.

Findings:

- On S1, the budget-0 Brier score (.2676) is worse than a constant 0.5
  (.2500). The fitted start is too low for the newer benchmarks, which have a
  higher accuracy (section 2.4). Direction B targets this error.
- The start of 0.35 makes the result worse on both scenarios. On the platform
  the shift went down; on this held-out test it goes up. A fixed start cannot
  correct a shift whose direction is unknown.
- On S1, pooling gives more than in development (−.0041, −.0093, −.0167 for
  M = 2, 5, all).
- S2 is easier at budget 0 (.2170), because LfHL was fitted on the same
  benchmarks with older systems. Its text prior saw those questions. Direction
  C must be compared with this value, not with S1.

For context only, Table 1 of the report gives these cross-validated ALC values
on all 160 benchmarks: M = 1 .2096, M = 2 .2067, M = 5 .2026, M ≤ 20 .1968.
These values do not compare directly with held-out values.

## 4. Scenarios

| Scenario | Stream | What can transfer | Expected gain |
|---|---|---|---|
| S1: new benchmarks | One benchmark is one task | Hyperparameters, base rate, system identity | Small (≤ 0.001 in the report) |
| S2: new systems on seen benchmarks | New subjects arrive on old benchmarks | Question difficulty, benchmark level | Large (question oracle .133 against LfHL ≈ .20) |

S1 is the competition setting. S2 is outside the competition, but it is a
realistic case: a new model is released and is evaluated on old benchmarks.

## 5. Protocol

### 5.1 The CL problem

LfHL learns at two time scales. The CL work adds a third.

| Time scale | What arrives | What is learned | LfHL | CL work |
|---|---|---|---|---|
| In one pair | Revealed labels, budgets 1 to 31 | Pair, tag and question shifts | Laplace posterior | No change |
| In one run | One `labeled` list for several benchmarks | Base level ℓ, spread τ | Fixed | Direction B |
| Across benchmarks | A stream of benchmarks (tasks) | Hyperparameters, priors, memories | Grid search, one time | Directions A, C |

One task is one benchmark. The output is always P(correct). The input
distribution changes from task to task. This is domain-incremental learning
with drift over time.

### 5.2 Prequential stream

1. The stream contains the development benchmarks with scoreable pairs. A
   family is one unit and stays together.
2. **Order.** Chronological by the date of the unit (section 2.2). Two
   controls:
   - `random`: the same warm-up (the oldest units), with the steps in a seeded
     random order. This removes the drift inside the steps, but not the
     shift between the warm-up and the steps.
   - `shuffled`: all units in a seeded random order; the first units are the
     warm-up. This removes all drift.
3. **Warm-up.** The oldest units (25% of the benchmarks by default) and all
   undated units are the warm-up. Each learner starts with one offline fit on
   the warm-up (`start`). The warm-up is not scored.
4. **Steps.** For each later benchmark t, in order:
   1. Score t with the current state of the learner (prequential score).
   2. Call `observe(t)`.
5. **End scores (optional).** After the last step, score all stream benchmarks
   again. The end score minus the prequential score shows what later learning
   added or removed.
6. **Pairs.** The same selection as `scripts/run_eval.py`: the first 20 pairs
   by subject id, at most 200 evaluation questions per pair. Pool sizes M = 1
   and 2 by default.
7. **Mixed runs (`--run-size R`).** On the platform, one `labeled` list holds
   the labels of all benchmarks in the run. With R > 1, R consecutive steps
   make one run. Each benchmark's pairs are cut into the same seeded pools of
   M as before, and the j-th pool of each benchmark joins run j. All members
   of a run get the run's combined labels. Then the R benchmarks are observed
   in stream order. LfHL uses only the labels of its own benchmark, so its
   scores do not change (a test checks this to 1e-12).

All learners in one run see the same stream, so their scores pair up.

### 5.3 Memory rule

The memory rule defines CL. Each learner declares one memory class:

| Class | What the learner can keep between benchmarks | Learners |
|---|---|---|
| `parameters` | Its parameters and sufficient statistics. No raw data | A, B, Frozen LfHL |
| `memory` | Compact memories (posterior mean and variance for each system, question and family). Report the size | C |
| `replay` | A fixed-size buffer of raw examples. Report the size | D (later) |
| `all` | All past data | Refit LfHL only (the reference) |

The protocol enforces the rule. `observe` receives a data folder that contains
only benchmark t. Only a learner with class `all` also receives a folder with
all the benchmarks seen so far. These folders are symlink views of the
development view under `payload/cl/dev/subsets/`, and they share its feature
cache. Each learner reports its state size at each step.

## 6. Metrics

- Stream-average ALC (prequential).
- Forward-transfer curve: held-out ALC against the number of benchmarks seen.
- Backward transfer (BWT) on old benchmarks (S2).
- Memory size and update time for each step.

Two references:

- **Frozen LfHL** (memory class `parameters`). Fitted one time on the warm-up,
  then never changed. This is the lower bound: no plasticity.
- **Refit LfHL** (memory class `all`). Refitted from zero on the warm-up and
  benchmarks 1 to t, every k steps. This is the offline upper reference. It is
  not a CL method, because it keeps all past data.

A CL learner is good if it reaches Refit LfHL at a lower cost, or if it beats
it because it follows the drift. Refit LfHL gives equal weight to old and new
benchmarks.

Compare models with paired differences, a 95% bootstrap interval over
benchmarks, and the number of folds or seeds that improve, as in the report.

## 7. Directions

| Id | Direction | Hypothesis | Expected gain | Status |
|---|---|---|---|---|
| A | Online empirical Bayes | A sequential update of the starting level ℓ (Kalman bank) follows the drift and gets the budget-0 gain of Refit LfHL without keeping data | Up to Refit's −.0016 | Dev result: −.0012 alone, −.0015 with B (section 10) |
| B | Test-time adaptation in one run | The `labeled` list contains other benchmarks of the same run. They can set the base level ℓ, which replaces the hand-set 0.35 | Small to medium on shifted data, from budget 1 only | Dev result: −.0004 alone, −.0002 on top of A (section 10) |
| C | Persistent memory | Memories of benchmark level and question shifts give better priors than N(0, ·) when a benchmark comes back. System identity and family memories: later | None in S1 (C = A + B there), large in S2 | Dev result: −.0638 in S2 (section 10); memory policies in progress (7.4) |
| D | Continual meta-learned predictor | A neural process or set transformer, trained as a residual on LfHL with replay or EWC | Unknown; risk that it only copies LfHL | Not started |
| E | Acquisition bandit | A policy that buys questions other systems also buy makes question shifts active more often | Small to medium with pooling | Not started |

### 7.1 Direction B: run shift (`learners/run_adaptive.py`)

LfHL gives each benchmark an independent level, β_b ~ N(0, ρτ²). Learner
`run_adaptive` adds one shift that all benchmarks of a run share:

β_b = μ + e_b,  e_b ~ N(0, ρτ²),  μ ~ N(0, κ²)

- For a target on benchmark b, each other benchmark b' in `labeled` sends a
  Gaussian message about μ. The message comes from LfHL's posterior of β_b':
  the learner removes the prior N(0, ρτ²) and integrates β_b' out.
- The message of b itself is not used, because the labels of b already move
  β_b.
- The learner refits the posterior of b with all starts shifted by the mean
  of μ. It adds the variance of μ to the predictive variance.
- With κ = 0, or with no other benchmark in `labeled`, the prediction is
  exactly the LfHL prediction (a test checks this).
- At budget 0, `labeled` is empty. Thus B cannot change the budget-0 error
  of section 3.

**The continual part: κ.** If the drift is shared, the level deviations of
consecutive benchmarks are correlated. After each observed benchmark, the
learner calculates its deviation d (logit of the accuracy of its pairs minus
the mean start logit). κ² is a discounted mean of d_t · d_(t−1) (factor 0.95),
with a prior of κ0 = 0.25 worth 5 observations. The warm-up benchmarks, in date
order, give the first updates. The learner keeps 5 numbers (memory class
`parameters`). Use `--kappa <value>` to fix κ instead.

### 7.2 Direction A: drift of the starting level (`learners/drift.py`)

Refit LfHL improves mainly at budget 0, because its fitted level follows the
drift of the benchmarks (section 10). Learner `drift_lfhl` gets this without
keeping data. It adds a shift δ to every start and tracks δ along the stream:

δ_t = δ_(t−1) + w,  w ~ N(0, q)  (random walk)
d_b = δ_t + e_b,  e_b ~ N(0, R_b)  (one observed benchmark)

- d_b is the deviation of benchmark b, as in 7.1.
- R_b comes from the LfHL fit: ρτ² + (1 − ρ)τ² / (number of pairs).
- q is not known. A bank of Kalman filters runs, one for each q in
  {0, 0.003, 0.01, 0.03, 0.1, 0.3}. The weight of each filter follows its
  discounted predictive likelihood (factor 0.98).
- The prediction uses the mixture of the filters, one step ahead (mean, and
  variance plus q). The variance is added to the predictive variance.
- The warm-up benchmarks, in date order, give the first updates.
- Each filter keeps 3 numbers (memory class `parameters`).
- Without updates, the prediction is exactly the LfHL prediction (a test
  checks this). Unlike B, A changes the budget-0 predictions.

**A + B (`drift_run_lfhl`).** The run shift of B is added on top of δ. The
messages of B are relative to δ, and κ is learned from the residuals d_b − δ.

### 7.3 Direction C: memory, in scenario S2 (`learners/memory.py`, `s2.py`)

**S2 on the development data.** The newest 20% of dated scoreable pairs in the
development view (by subject release date, the same rule as the sealed S2)
are "new systems". The cutoff is 2024-12-20: 120 pairs on 29 benchmarks.
`python scripts/cl/run_s2.py --build` makes an old-systems view
(`payload/cl/dev_s2/`) without the new systems. Learners start and observe on
this view. The new systems are scored from the development view, three times
for each benchmark:

| Phase | When | Measures |
|---|---|---|
| `before` | Before the benchmark is observed | No memory of it |
| `after` | Right after `observe` | Fresh memory |
| `end` | After the whole stream | What is left of the memory |

Memory gain = after − before. Backward transfer (BWT) = end − after. The new
systems of warm-up benchmarks are scored `after` the warm-up and at the `end`.

**Learner `memory_lfhl`** (A + B, plus a memory; memory class `memory`).
On `observe(b)` it fits the LfHL posterior on the systems it can see on b (at
most 30 systems, the most active, and 3,000 questions) and keeps:

- the benchmark level: mean and variance of β_b;
- for each question: the shift m_q and its variance s_q.

The memory fit has no tag columns: with many systems for each question, the
question shift absorbs the tag effects, and tag columns make the fit very
slow. When b comes back with new systems, the memory is an informed prior:
each start is shifted by β̂_b + m_q, the level prior variance is the
remembered variance (through an equivalent `PoolPrior`, so no competition code
changes), and s_q is added to the predictive variance. On a benchmark without
memory, the learner is exactly A + B.

**Budget (`--budget <floats>`).** The memory keeps 2 + 2 × (number of
questions) floats for each benchmark. When the total is more than the budget,
the oldest benchmark is removed (FIFO). This makes forgetting measurable: BWT
as a function of the budget and of the time since the benchmark was observed.
Section 7.4 replaces FIFO with better policies.

### 7.4 Extension of C: what to keep in a small memory

**Problem.** With FIFO, the gain kept grows only about in proportion to the
memory (section 10, budget sweep): FIFO removes old benchmarks completely, so
their new systems get no memory at all.

**Two observations.**

1. Most question shifts are close to 0. A shift m_q ≈ 0 gives almost the same
   prior as no memory. The value of a remembered shift is about m_q²
   (`question_value`).
2. A shift is useful to 1–2 decimal places only. A float is too much.

**Policies (`MemoryLfHL(eviction=..., compress=...)`).**

| Policy | When the memory is over budget |
|---|---|
| `fifo` | Remove the oldest benchmark, whole |
| `informative` | Remove the question shifts with the smallest m_q², from any benchmark |
| `spread` | Give each benchmark the same number of question shifts (its largest ones) |
| `compress` (with any policy) | Keep each m_q as an 8-bit code on a grid between the benchmark's smallest and largest shift, and one shared variance for each benchmark. Cost: 1/4 float for each question instead of 2, plus 5 floats for each benchmark |

With `informative` and `spread`, a whole benchmark goes (FIFO) only when no
question shifts are left. A removed question shift does not come back. The
level of a benchmark is kept as long as possible, because it is only 2 floats.
Floats count the stored values; question ids are not counted.

**Learner names.** `run_s2.py` takes
`memory_lfhl[@<budget>][:fifo|informative|spread][:compress]`, for example
`memory_lfhl@25000:informative:compress`. All learners of a run share one
warm-up fit of LfHL, and the memory fit of a benchmark is computed once for
all learners (class cache `MemoryLfHL._remembered`).

**Measure.** `python scripts/cl/memory_curve.py <run folder>` writes, for each
learner, the floats kept at the end, C − Frozen at the end and after observe
(M = 2), and the share of the unlimited end gain that is kept.

**Result** (`runs/cl/s2/20261122-180507_s2_eviction_sweep`, M = 2). Share of
the unlimited end gain (−.0638) that is kept. The full memory is 376k floats
(47.6k compressed).

| Floats | `fifo` | `informative` | `spread` | `fifo` + 8-bit | `informative` + 8-bit | `spread` + 8-bit |
|---|---|---|---|---|---|---|
| 12.5k (3%) | 11% | 49% | 56% | 32% | **91%** | 89% |
| 25k (7%) | 12% | 62% | 70% | 36% | **98%** | **99%** |
| 50k (13%) | 25% | 75% | 80% | 100% (fits) | 100% (fits) | 100% (fits) |
| 100k (27%) | 32% | 92% | 90% | 100% (fits) | 100% (fits) | 100% (fits) |

1. **8-bit codes lose nothing measurable.** Compressed − full unlimited
   memory: −.0000 [−.0002, +.0002], at 1/8 of the floats.
2. **Choosing what to keep matters more than memory size.** With the same floats,
   `informative` and `spread` keep 4–5 times the gain of FIFO at 12.5k. They
   keep every benchmark's level and its largest shifts; FIFO keeps 5 benchmarks.
3. **`spread` and `informative` are not different.** `spread` − `informative`:
   −.0043 [−.0185, +.0123] at 12.5k, −.0047 [−.0208, +.0142] at 25k; with
   8-bit at 12.5k, `informative` − `spread` is −.0011 [−.0099, +.0058]. The
   intervals include 0.
4. **Together:** 8-bit plus `informative` keeps 91% of the gain with 3% of
   the floats (12.5k), and 98% with 7%. It is still a little worse than the
   unlimited memory: +.0057 [+.0030, +.0087].
5. **Cost of trimming.** With `informative` and `spread`, the newest benchmark
   is trimmed too, so the fresh gain (after) is smaller at small budgets
   (−.038 for `informative` at 12.5k, against −.064). FIFO keeps the newest
   benchmark whole but loses the old ones.
6. **Question ids are not counted** in the floats. If each kept question also
   costs one 32-bit id, the full memory is 564k, and 8-bit `informative` at
   12.5k is 60k (11%, not 3%): compression saves 2.4 times, not 8 times. A
   bitmap over the benchmark's question list (1 bit for each question) makes
   the id cost small again. The policies without compression keep few
   questions, so their share changes little (3.3% at 12.5k).

## 8. Code layout

```
src/paiec/cl/            CL subpackage. It imports from paiec. paiec never imports it.
  holdout.py             make, load and verify the held-out test
  contracts.py           ContinualLearner protocol (predict, observe, snapshot)
  streams.py             ordered benchmark streams and S2 subject splits
  protocol.py            prequential driver
  metrics.py             stream ALC, forward transfer, BWT
  registry.py            learner name to factory
  learners/              one file for each direction (static, online_hyper, ...)
scripts/cl/              command-line tools (make_holdout.py, run_stream.py)
configs/cl/              frozen held-out test and stream configurations
tests/cl/                tests for the CL subpackage
runs/cl/                 run output (not in git)
```

Reuse the existing harness. Do not copy it:

- Scoring: `paiec.evaluate.evaluate`, `score_pair`, `make_pools`.
- Data: `paiec.pairs.choose_pairs`, `paiec.schema.load_benchmark`,
  `training_benchmarks`.
- Folds and families: `paiec.folds.grouped_benchmark_folds`,
  `load_benchmark_groups`.
- Model: `paiec.pooled_offset.PooledOffset`, `paiec.pooling.PoolPosterior` and
  `PoolPrior`, `paiec.update.laplace_posterior`.

## 9. Conventions

- Do not change `src/paiec/*.py`, `submission/`, `artifacts/` or `report/`. If
  a hook is necessary, keep it small and backward-compatible, and make sure
  that all existing tests pass.
- A learner keeps all of its state on the instance. It sees benchmark t only
  after it is scored on t. A test checks this.
- Each run writes `config.json` (git commit, stream configuration, seeds) next
  to its results.
- Each row of the experiment log points to a run folder.
- Make one commit for each step. The author reviews each commit.

## 10. Experiment log

| Date | Branch / commit | Command | Run folder | Result | Verdict |
|---|---|---|---|---|---|
| 2026-11-22 | `cl/main`, C4a view | `run_eval.py --data payload/cl/dev/data --predictors pooled_offset --pool-sizes 1 2 5 all` | `runs/20261122-110443` | Dev 5-fold CV, 129 benchmarks, 1,195 pairs. ALC M=1 .2069, M=2 .2045, M=5 .2007, all .1956. Pooling gain −.0024 / −.0062 / −.0113 (report: −.0029 / −.0070 / −.0128); better in 5 of 5 folds at every M | Sanity check passed: the view and the harness reproduce the report's pattern |
| 2026-11-22 | `cl/main`, `e3ed39d` | `score_holdout.py --final --note "dev-only LfHL baseline"` | `runs/cl/final/20261122-110708_lfhl_baseline` | Final look 1. S1 ALC .2214 / .2173 / .2121 / .2047 (M = 1, 2, 5, all); S2 .1884 / .1857 / .1831 / .1809. S1 B0 .2676, worse than 0.5. Start 0.35 worse everywhere | Baseline set (section 3) |
| 2026-11-22 | `cl/main`, C5 (uncommitted at start) | `run_stream.py --learners frozen_lfhl refit_lfhl --end-scores` | `runs/cl/streams/20261122-113350_chronological_frozen_lfhl_refit_lfhl` | Same stream. Refit (every 10) − Frozen: −.0016 [−.0031, −.0003] (M = 1, better on 45/81), −.0013 [−.0025, −.0002] (M = 2, 44/81). Gain mostly at B0 (−.0067) and B1 (−.0030). By thirds of the stream: −.0012, −.0000, −.0042. Refitted ℓ moves from +0.2 (warm-up) to −0.2 (end); τ from 1.78 to 1.58. Cost: 2,039 s of refits against 73 s. End − prequential for Refit: −.0139 (in-sample: it was refitted on those benchmarks) | LfHL does improve with more benchmarks, mainly through its starting level. The drift is not monotonic (dev gets harder, the held-out test is easier). Target for A: reach the B0 gain without keeping the data |
| 2026-11-22 | `cl/main`, C5 + B (uncommitted) | `run_stream.py --learners frozen_lfhl run_adaptive --run-size 5 --end-scores` | `runs/cl/streams/20261122-115423_chronological_r5_frozen_lfhl_run_adaptive` | Dev stream: 29 warm-up, 81 steps, 807 pairs. Frozen .2117 / .2094 (M = 1, 2). B − Frozen: −.0004 [−.0007, −.0001] (M = 1, better on 54/81 benchmarks), −.0003 [−.0006, −.0001] (M = 2, 51/81). Gain at budgets 1 and 3 (−.0009, −.0007 at M = 1), zero at 31. Learned κ: mean 0.59, range 0–0.81. B0 is .2523 for both, worse than 0.5 | B helps a little; the interval excludes 0. B0 error remains (a job for A) |
| 2026-11-22 | `cl/main`, A (uncommitted) | `run_stream.py --learners frozen_lfhl drift_lfhl drift_run_lfhl --run-size 5 --end-scores` | `runs/cl/streams/20261122-122554_chronological_r5_frozen_lfhl_drift_lfhl_drift_run_lfhl` | Same stream. A − Frozen: −.0012 [−.0022, −.0004] (M = 1, 51/81), −.0010 [−.0017, −.0003] (M = 2). A + B − Frozen: −.0015 [−.0023, −.0007] (M = 1, 52/81), −.0012 [−.0018, −.0006] (M = 2). A + B − A: −.0002 [−.0004, −.0000] (M = 2). B0: −.0052 for both. Tracked δ: +0.44 (step 7), −0.48 (step 39), −0.35 (end). Cost: about 50 s of updates for the whole stream (Refit: 2,039 s) | A + B matches Refit LfHL (−.0016) with a narrower interval, at 2.5% of its update cost and without past data. A gives most of the gain; B adds a little on top |
| 2026-11-22 | `cl/main`, A (uncommitted) | `run_stream.py --learners frozen_lfhl drift_lfhl drift_run_lfhl --run-size 5 --order random --seed 1` | `runs/cl/streams/20261122-142956_random1_r5_frozen_lfhl_drift_lfhl_drift_run_lfhl` | Same warm-up, steps in random order. A − Frozen: −.0012 [−.0021, −.0004] (M = 1, 48/81). A + B − Frozen: −.0013 [−.0021, −.0005] (M = 1, 51/81) | The gain of A does not need the chronological order of the steps. Most of it corrects the shift between the old warm-up and the later benchmarks. B gives less (−.0001) without the order. Control `shuffled` follows |
| 2026-11-22 | `cl/main`, A (uncommitted) | same, `--order random --seed 2` | `runs/cl/streams/20261122-145049_random2_r5_frozen_lfhl_drift_lfhl_drift_run_lfhl` | A − Frozen: −.0006 [−.0012, +.0001] (M = 1, 51/81). A + B − Frozen: −.0006 [−.0012, +.0001] (M = 1, 51/81) | Smaller than seed 1 (−.0012) and the interval includes 0: the step order matters for part of the gain. Two random seeds: −.0012 and −.0006, against −.0012 in chronological order |
| 2026-11-22 | `cl/main`, A (uncommitted) | same, `--order shuffled --seed 1` and `--seed 2` | `runs/cl/streams/20261122-145457_shuffled1_r5_…`, `runs/cl/streams/20261122-151312_shuffled2_r5_…` | No drift at all (warm-up drawn at random too). A − Frozen (M = 1): +.0029 [−.0028, +.0093] (seed 1, 42/82); −.0014 [−.0039, +.0011] (seed 2, 56/82). A + B: +.0022 and −.0013 | Without drift, A gives no reliable gain (mean +.0008, both intervals include 0) and can cost. The chronological gain (−.0012, interval excludes 0) comes from a real shift. A is adaptation to distribution shift, not a general improvement |
| 2026-11-22 | `cl/main`, C (uncommitted) | `run_s2.py --learners frozen_lfhl drift_run_lfhl memory_lfhl --run-size 5` | `runs/cl/s2/20261122-145353_s2_chronological_r5_frozen_lfhl_drift_run_lfhl_memory_lfhl` | Dev S2, 120 new-system pairs on 29 benchmarks. ALC after observe (M = 2): Frozen .2020, A + B .2006, C .1382. C − Frozen: −.0638 [−.0815, −.0457], better on 26/29 benchmarks. Memory gain (after − before, 72 stream pairs): C −.0598, A + B −.0003. BWT (end − after): C .0000 (no budget), A + B +.0010 (its drift moved on). C at B0: .1459 against .2355 for Frozen. Memory at the end: 376k floats for 109 benchmarks; updates 0.1–2.5 s each | C gives a large gain when a benchmark comes back: about 40 times the S1 gains. With no budget nothing is forgotten. A + B shows a small plasticity cost (BWT +.0010). Next: budget sweep |
| 2026-11-22 | `cl/main`, C (uncommitted) | `run_s2.py --learners frozen_lfhl memory_lfhl@25000 memory_lfhl@50000 memory_lfhl@100000 memory_lfhl@200000 --run-size 5` | `runs/cl/s2/20261122-150853_s2_budget_sweep` | FIFO eviction, budget as share of the full memory (376k floats): 7%, 13%, 27%, 53%. C − Frozen at the end (M = 2): −.0074 [−.0224, +.0022], −.0160 [−.0340, +.0008], −.0202 [−.0389, −.0018], −.0228 [−.0410, −.0052]; no budget: −.0638. Gain kept at the end: 12%, 25%, 32%, 36%. Fresh memory (after, stream benchmarks): −.060 at every budget | FIFO forgets whole old benchmarks: the gain kept grows about in proportion to the memory, and even 53% of the memory keeps only 36% of the gain. Next: eviction that keeps the informative questions of every benchmark (section 7.3, extension 1) |
| 2026-11-22 | `cl/main`, C extension 1 (uncommitted) | `run_s2.py --learners frozen_lfhl memory_lfhl memory_lfhl:compress memory_lfhl@{12500,25000,50000,100000}:{fifo,informative,spread}[:compress] --run-size 5`; `memory_curve.py` | `runs/cl/s2/20261122-180507_s2_eviction_sweep` | 27 learners, one shared fit. Share of the unlimited end gain kept (M = 2) at 12.5k / 25k / 50k / 100k floats: FIFO 11 / 12 / 25 / 32%; `informative` 49 / 62 / 75 / 92%; `spread` 56 / 70 / 80 / 90%; with 8-bit codes `informative` 91 / 98 / 100 / 100%, `spread` 89 / 99 / 100 / 100%. Compressed unlimited memory: −.0638 at 47.6k floats (full: 376k). 8-bit `informative` at 12.5k: −.0581 [−.0739, −.0418], better on 26/29 benchmarks. Run time 2 h (one fit for each benchmark instead of one for each learner) | Choosing what to keep, plus compression, removes almost all of FIFO's forgetting: 91% of the gain with 3% of the memory. `spread` and `informative` are not different (intervals include 0). Question ids are not counted: with 32-bit ids, 8-bit `informative` at 12.5k is 11% of the memory, not 3%. Next: extension 2 (freshness: memories that change when the benchmark changes) |
