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
| C | Persistent memory | Memories of benchmark level and question shifts give better priors than N(0, ·) when a benchmark comes back. System identity and family memories: later | None in S1 (C = A + B there), large in S2 | Dev result: −.0642 in S2; 97% of it with 12% of the memory (7.4); revisits (7.5) |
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

Each row of the memory fit starts from the start logit of its own system, as
at prediction time. (Before C extension 2, every row used the start of one
reference system. The start logit is a system part plus a question part, and
the system part varies by 0.1–0.2 logit within a benchmark, so the remembered
level kept the reference system's offset, and memories fitted on different
systems were not comparable.)

The memory fit has no tag columns: with many systems for each question, the
question shift absorbs the tag effects, and tag columns make the fit very
slow. When b comes back with new systems, the memory is an informed prior:
each start is shifted by β̂_b + m_q, the level prior variance is the
remembered variance (through an equivalent `PoolPrior`, so no competition code
changes), and s_q is added to the predictive variance. On a benchmark without
memory, the learner is exactly A + B.

**Budget (`--budget <floats>`).** The memory keeps 2 + 2 × (number of
questions) floats for each benchmark, plus the cost of the question ids
(section 7.4). When the total is more than the budget,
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

**Question ids.** The memory must also store which questions it keeps. It
uses a bitmap over the benchmark's question list (1 bit for each question,
n_b / 32 floats) or a list of 32-bit indices (1 float for each kept question),
whichever is smaller (`BenchmarkMemory.id_floats`).

**Result with ids and own starts** (`runs/cl/s2/20261122-220842_s2_eviction_sweep_ids`, M = 2).
Share of the unlimited end gain (−.0642) that is kept. The full memory is now
434k floats with ids (105k compressed: 47.6k of codes and 57.8k of ids).

| Floats (share of 434k) | `fifo` | `informative` | `spread` | `informative` + 8-bit | `spread` + 8-bit |
|---|---|---|---|---|---|
| 12.5k (2.9%) | 10% | 45% | 50% | 62% | **72%** |
| 25k (5.8%) | 10% | 56% | 65% | 81% | **84%** |
| 50k (11.5%) | 21% | 71% | 77% | 96% | **97%** |

- With ids counted, compression saves 4 times (434k to 105k), not 8 times.
  Its gain at a fixed budget is still large: 62–72% against 45–50% at 12.5k.
- `spread` is ahead of `informative` at every budget (on 18–21 of 29
  benchmarks), but no single difference is significant (for example, 8-bit at
  12.5k: −.0061 [−.0225, +.0127]).
- Own starts against one reference start (unlimited memory, end, M = 2):
  −.0004 [−.0016, +.0008]. The fix is for correctness and for section 7.5;
  it does not change the S2 result.
- Recommended default: `spread` + 8-bit. About 50k floats (12% of the full
  memory) keep 97% of the gain.

**Learner names.** `run_s2.py` takes
`memory_lfhl[@<budget>][:fifo|informative|spread][:compress]`, for example
`memory_lfhl@25000:informative:compress`. All learners of a run share one
warm-up fit of LfHL, and the memory fit of a benchmark is computed once for
all learners (class cache `MemoryLfHL._remembered`).

**Measure.** `python scripts/cl/memory_curve.py <run folder>` writes, for each
learner, the floats kept at the end, C − Frozen at the end and after observe
(M = 2), and the share of the unlimited end gain that is kept.

**Result, before ids and own starts** (`runs/cl/s2/20261122-180507_s2_eviction_sweep`, M = 2). Share of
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
   questions, so their share changes little (3.3% at 12.5k). The budget now
   counts the ids (bitmap or index list).

### 7.5 Extension 2 of C: memories that must change (`waves.py`)

**Problem.** In S2, a benchmark comes back once, and its questions keep the
same difficulty. The memory never has to change, so S2 cannot show
staleness. In practice a benchmark comes back many times, with stronger
systems each time, and the questions that are hard can change (for example,
when the benchmark saturates).

**Protocol (`scripts/cl/run_waves.py`).** Each system of a development
benchmark goes to a wave by its release date. The cuts are the earliest dates
with 1/3 and 2/3 of the dated scoreable pairs before them (`wave_cuts`):
2024-03-08 and 2024-07-31. Undated systems are in wave 0. Systems per wave,
all benchmarks: 8,258 / 491 / 932. `run_waves.py --build` makes four views in
`payload/cl/dev_waves/`: `upto0`, `upto1` (all systems up to that wave) and
`only1`, `only2` (the systems of that wave only).

- Pass 0: `start` on the warm-up and `observe` of every step, wave 0 only.
- Pass w = 1, 2: for each run of 5 benchmarks (warm-up first, then the steps),
  score the wave-w systems (phase `wave<w>`) with the memory as it is, then
  `observe` the run with the wave-w systems only.
- A learner of memory class `all` observes all systems up to wave w instead.

So wave 1 measures a memory of wave 0; wave 2 measures what the learner does
with a second visit.

**Revisit policies (`MemoryLfHL(revisit=...)`).**

| Policy | When a remembered benchmark is observed again | CL role |
|---|---|---|
| `keep` | Nothing changes | All stability |
| `replace` (default) | The new fit replaces the memory | All plasticity |
| `consolidate` | Precision-weighted mean of old and new, question by question and for the level (`merge`) | Assumes nothing changes |
| `decay` | As `consolidate`, but the old variances grow by q first: a random walk of each shift between visits. q is learned by moment matching over the shared questions: E[(m_new − m_old)²] = s_old + s_new + q, starting from q = 0 with the weight of 100 questions (`drift_moments`); the level has its own q | Stability–plasticity set by the data |
| `bank` | As `decay`, but q and q_level are chosen on a grid by how well the old memory predicts the new systems' labels (below) | Stability–plasticity set by prediction |
| `memory_lfhl_all` | Refits the memory on all labels seen so far (memory class `all`) | Reference |

Questions only in the new fit are added; questions only in the old memory are
kept (with `decay`, with the larger variance). Budgets and compression apply
after the update. In S2 each benchmark is observed once, so the policy does
not change S2 results.

**Learner names.** Add the policy as a flag:
`memory_lfhl@25000:informative:compress:decay`. Flags may come in any order
(`registry.parse_spec`).

**Result** (`runs/cl/waves/20261122-205915_waves_revisit`, M = 2; wave 1: 201
pairs on 49 benchmarks, wave 2: 188 pairs on 36 benchmarks).

| Learner | Wave 1 − Frozen | Wave 2 − Frozen |
|---|---|---|
| A + B (no memory) | +.0000 [−.0004, +.0005] | +.0003 [−.0007, +.0013] |
| `keep` | −.0309 [−.0413, −.0209] | −.0371 [−.0541, −.0230] |
| `consolidate` | same as `keep` | −.0533 [−.0667, −.0415] |
| `decay` (q learned) | same as `keep` | −.0542 [−.0674, −.0428] |
| `replace` | same as `keep` | −.0559 [−.0692, −.0436] |
| `memory_lfhl_all` (keeps all labels) | −.0310 | **−.0587** [−.0730, −.0458] |
| `@25000:informative:compress:decay` | −.0227 | −.0417 [−.0557, −.0298] |

Paired at wave 2 (M = 2):

| Comparison | Difference | Better on |
|---|---|---|
| `replace` − `keep` | −.0188 [−.0291, −.0091] | 19/36 |
| `decay` − `keep` | −.0170 [−.0254, −.0093] | 21/36 |
| `decay` − `consolidate` | −.0008 [−.0018, −.0001] | 9/36 |
| `decay` − `replace` | +.0017 [−.0014, +.0050] | 9/36 |
| `memory_lfhl_all` − `replace` | −.0027 [−.0058, +.0001] | 18/36 |
| `memory_lfhl_all` − `decay` | −.0045 [−.0072, −.0017] | 19/36 |

1. **Memories go stale.** A memory that is never updated loses about a third
   of its value by the second visit: `keep` −.037 against −.054 to −.059 for
   the policies that update. Every update policy is much better than `keep`.
2. **The level drifts; by the moment test, the question shifts do not.**
   Learned q: 0 for the question shifts during the whole run; 1.08 (after 27
   revisits) then 0.49 (end) for the level. So `decay` is `consolidate` plus a
   fresh level, and that gives a small but significant gain over
   `consolidate` (−.0008).
3. **But `replace` is as good as `decay` or a little better** (+.0017, interval
   includes 0), although it uses only the newest systems. If the question
   shifts were truly stable, consolidation should win. Probable cause: the
   moment test trusts the fitted variances s_q. If the old memory is more
   wrong than s_q says (for example, because question difficulty depends on
   how strong the system is), the test sees "no drift" and consolidation keeps
   too much of the old memory.
4. **Keeping all labels is still best** (−.0587). It beats `decay` by −.0045
   (significant) and `replace` by −.0027 (borderline). That is the cost of not
   keeping data; it is smaller than the cost of never updating (−.019).
5. **With a 25k budget** (with ids, about 5% of the full memory), `decay`
   keeps 77% of the unlimited `decay` gain at wave 2.
6. A + B gives nothing here: the start level does not drift between waves of
   the same benchmark.

**q bank (`revisit="bank"`).** The moment test compares two fits and trusts
their variances. The bank tests the old memory against data. When benchmark b
comes back, the learner has the labels of the new systems (the rows of the new
fit). For every pair (q, q_level) on the grid {0, .02, .05, .1, .2, .5, 1, 2,
5}², it computes the mean log score of these labels under the old memory, with
the variance of each remembered shift grown by q and the level's by q_level
(`bank_scores`; probit predictive, plus the systems' own variance). Scores
add up over all revisits; the pair with the best total sets the merge (`merge`
with that q and q_level). Questions the old memory lacks get the prior
variance. The labels are the ones `observe` sees, so no test labels are used.

**Result of the bank** (`runs/cl/waves/20261123-181415_waves_bank`, wave 2, M = 2).

| Learner | Wave 2 − Frozen |
|---|---|
| `bank` | −.0535 [−.0668, −.0417] |
| `decay` | −.0542 |
| `replace` | −.0559 |
| `memory_lfhl_all` | −.0587 |
| `@50000:spread:compress:bank` | −.0515 |
| `@50000:spread:compress:replace` | −.0542 |

| Comparison | Difference | Better on |
|---|---|---|
| `bank` − `decay` | +.0007 [+.0001, +.0014] | 5/36 |
| `bank` − `replace` | +.0024 [−.0008, +.0059] | 7/36 |
| `memory_lfhl_all` − `bank` | −.0052 [−.0078, −.0027] | 23/36 |
| 50k `bank` − 50k `replace` | +.0028 [−.0002, +.0060] | 6/36 |

1. **The bank also chooses q = 0 for the question shifts**, at every revisit.
   q_level goes from 1.0 (first revisits) to 0.05 (end). So the labels agree
   with the moment test: the old memory, as it is, predicts the new systems'
   labels best. It is not over-confident.
2. **The bank does not beat `replace`, and is a little worse than `decay`.**
3. **Interpretation: relevance, not uncertainty.** q can only make the old
   memory less certain. With probit predictions, a larger variance only moves
   every prediction toward 0.5, and that costs log score unless the memory is
   badly wrong. The old memory is not badly wrong; the newer fit is simply
   *more relevant* to the next systems (`replace` − `keep`: −.0188), because
   the next systems are more like the newest ones (question difficulty
   depends on how strong the system is). A random-walk q cannot express "the
   newer systems are more like the future ones". Choosing the merge weight by
   its effect on the *next* visit would, but it needs both memories kept
   until then (twice the memory).
4. **Decision: `replace` stays the default revisit policy.** It is the
   simplest, it keeps no extra state, and no tested policy beats it. The cost
   of keeping no labels stays at about −.003 to −.005 (`memory_lfhl_all`).

### 7.6 CL1: the current model

**CL1** is the model at the end of directions A, B and C (commit after the q
bank, 2026-11-23):

- new benchmarks (S1): frozen LfHL + A (drift, `drift_lfhl`) + B (run shift,
  learned κ): `drift_run_lfhl`;
- benchmarks seen before (S2): C on top of A + B:
  `memory_lfhl@50000:spread:compress:replace` (8-bit question shifts,
  `spread` eviction, ids counted, newest fit on revisit).

The shared LfHL parameters (prior coefficients, τ, share) stay frozen after
the warm-up. Later models are compared with CL1.

**Final look 2: CL1 on the held-out test** (`runs/cl/final/20261123-195228_cl1`,
`scripts/cl/final_cl.py --final`). Every learner starts on the 29 warm-up
benchmarks and observes the 81 development steps. Then the sealed S2 pairs
are scored, then the 31 sealed S1 benchmarks by date, in mixed runs of 5 (each
run scored, then observed). `lfhl_dev` is LfHL fitted on all 129 development
benchmarks (the model of final look 1). A first try (`20261123-191127_cl1`)
stopped during S1 when the session ended; it wrote no scores (logged as
`aborted`).

ALC (M = 2):

| Learner | S1 (448 pairs, 31 benchmarks) | S2 (135 pairs, 26 benchmarks) |
|---|---|---|
| Frozen LfHL (warm-up) | .2139 | .1860 |
| `lfhl_dev` (static, all development) | .2173 | .1852 |
| CL1 S1: A + B | .2148 | .1876 |
| CL1 S2: C, 50k, 8-bit `spread`, `replace` | .2148 (= A + B) | **.1341** |
| C, no budget | .2148 | .1310 |

Paired differences (M = 2; 95% interval, bootstrap over benchmarks):

| Comparison | S1 | S2 |
|---|---|---|
| A + B − Frozen | +.0008 [+.0000, +.0018], 16/31 | +.0016 [−.0004, +.0034], 8/26 |
| A + B − `lfhl_dev` | −.0025 [−.0045, −.0004], 20/31 | +.0025 [+.0003, +.0045] |
| C (50k) − Frozen | (= A + B) | **−.0519 [−.0780, −.0289], 22/26** |
| C (50k) − `lfhl_dev` | | −.0511 [−.0758, −.0295], 23/26 |
| C (no budget) − Frozen | | −.0550 [−.0828, −.0310] |

1. **C holds on the held-out test.** −.052 against Frozen with 50k floats, on
   22 of 26 benchmarks; the budget keeps 94% of the unlimited gain (dev: 97%).
   ALC .134 is near the question oracle of the report (.133). C does not
   depend on the pool size (.1346 at M = 1, .1341 at M = all): the memory
   gives most of what pooling would.
2. **A + B does not hold.** In S1 it is a little worse than Frozen (+.0008,
   interval [.0000, +.0018]); its B0 is .2528 against .2471. A followed the
   development drift (benchmarks became harder: δ ≈ −0.35 at the end), and
   the held-out period went the other way (section 2.4: the held-out test is
   easier). `lfhl_dev`, fitted on all development data, is worse for the same
   reason (B0 .2676) and A + B beats it (−.0025). So adaptation to the latest
   drift helps when the drift continues and costs when it turns. The dev
   controls (section 10, `shuffled`) already showed that A has no gain without
   a shift; here the shift reversed.
3. **Use of the test.** This is the second look (first: LfHL baseline). No
   setting is changed because of it. A third look is for CL2 only.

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

## 11. CL2: an open language model that reads questions

**Why.** CL1 has no gain on new benchmarks (S1): C's memory is keyed by
question identity, and A's level tracking did not transfer to the held-out
test. Question difficulty is a property of the question (report: split-half
correlation .67; difficulty varies about 4 times more than ability), and the
text is available (4.7M questions, median 465 characters). The report found
that zero-shot ratings of open and hosted models give about 2% of the room,
and hashed text tokens (in LfHL's prior) do not transfer. It did not test a
model *trained on labels*. C produces such labels: about 188k remembered
question shifts.

**Design.** An existing open model, run by us, reads the questions; it stays
frozen. A small head learns, along the stream, to predict C's shifts from the
model's representation. C stays the fast memory (exact shifts); the head is
the slow memory (what generalises); consolidation moves knowledge from the
first to the second. Only phase 3 changes the language model's weights.

| Phase | What | Gate / output |
|---|---|---|
| 0. Feasibility | Embeddings of C's questions; predict the shifts (a) inside a benchmark, (b) in a new benchmark family | (b) ≥ 10% of the room to work on S1; (a) ≥ 30% to work on consolidation |
| 1. Reader | Learner with an online Bayesian linear head (exact, no forgetting); its prediction is the question prior; C overrides it | S1, S2, waves against CL1 (development data) |
| 2. Consolidation | Evict shifts the head predicts well (value (m_q − r_q)², not m_q²) | Budget curve against CL1 |
| 3. LLM fine-tuning | LoRA on a small open model (Colab), trained continually on C's memory: naive, replay, EWC | Forgetting curves; S1 gain if any |
| Final look 3 | CL2 against CL1, once | |

**Rules.** Development data only until final look 3. Every model must be
released before the S2 cutoff (2025-02-27): `embed.MODELS` lists the models
and their dates. The dependencies are the optional group `cl-llm`
(`pip install -e .[cl-llm]`).

### 11.1 Phase 0: do embeddings predict C's shifts? (`cl/text/`, `scripts/cl/text_probe.py`)

- **Targets** (`text_probe.py targets`): LfHL fitted on the stream's warm-up;
  for each development benchmark, C's memory fit (at most 1,000 questions,
  the most answered, and 30 systems) gives m_q and s_q. The shifts are
  relative to LfHL's start, which already uses the hashed text tokens, so a
  gain here is beyond the text features of the competition model.
- **Embeddings** (`text_probe.py embed --model ...`): features + question text,
  first 256 tokens, cached by SHA-1 in `payload/cl/text/embeddings/`. Sentence
  encoders (e5, bge) and decoder LLMs (Qwen2.5, mean of the last hidden
  states).
- **Probe** (`text_probe.py evaluate`): targets are the shifts minus their
  benchmark's mean (the level is given; only the order is predicted, as in
  the report's pilot).
  - `within_ridge` / `within_knn`: 5-fold over the questions of a benchmark
    (benchmarks with at least 40 questions).
  - `cross_ridge`: leave one benchmark family out.
  - `within_shuffled`: control, embeddings permuted inside each benchmark.
- **Scores**, per benchmark, then the mean: Spearman with the remembered
  shifts, and the share of the room, (B_level − B_pred) / (B_level − B_oracle),
  for the Brier score of the fit's labels with p = σ(start + level + mean
  shift + y). The oracle uses the remembered shifts (in-sample), so the room
  is an upper bound.
- `within_strict`: as `within_ridge`, but questions with the same text or
  cosine > .995 (near-identical variants of one template) share a fold.

**Result 1: `intfloat/multilingual-e5-small`** (`runs/cl/text/20261123-221611_probe`;
85,970 questions, 110 benchmarks; 1,456 s to embed on the M2).

| Scenario | Spearman | Benchmarks with ρ > 0 | Share of room |
|---|---|---|---|
| `within_ridge` (random folds) | .315 | 87% | 18.1% |
| `within_knn` | .293 | 89% | 13.6% |
| `within_strict` (near-twins share a fold) | .252 | 84% | 9.3% |
| `within_shuffled` (control) | −.050 | 15% | −1.5% |
| `cross_ridge` (new family) | −.014 | 42% | −2.3% |

Folds that keep looser groups together (cosine > .98) give .187 and 3.1%.
The median cosine between two questions of one benchmark is .923, and 52% of
questions have a neighbour above .98: many benchmarks are templates.

1. **Trained on labels, embeddings order the questions of a known benchmark**:
   Spearman .25–.32 against .12–.18 for the zero-shot ratings of the report,
   and 9–18% of the room against 2%. Much of it comes from near-identical
   variants of the same template.
2. **No transfer to a new benchmark family** with one global linear map
   (−2%). The direction of "hard" in embedding space is not shared across
   benchmarks.
3. **Gates:** (a) 9–18% < 30%; (b) −2% < 10%. e5-small does not pass either
   gate. Before stopping: a decoder LLM (Qwen2.5, Colab) and a few-label
   probe (a new benchmark's first labels set its own direction).

**Result 2: few-label probe** (`text_probe.py evaluate --few`,
`runs/cl/text/20261125-120211_few`; e5-small). A new benchmark gets its own
ridge head from its first n questions, with no transfer from other
benchmarks. `shift`: the n questions' remembered shifts (optimistic);
`labels`: 2 labels per question, as a run sees them (mean Newton working
response). Test questions exclude the n questions and their near-twins
(strict). Mean of 5 draws. The room is about .080 Brier (B_level .192,
B_oracle .111).

| n questions | ρ (`labels`) | Room (`labels`) | ρ (`shift`) | Room (`shift`) |
|---|---|---|---|---|
| 5 | .067 | 0.1% | .087 | 0.3% |
| 10 | .089 | 1.5% | .126 | 2.3% |
| 20 | .131 | 5.8% | .150 | 4.8% |
| 50 | .163 | 6.2% | .198 | 9.7% |
| 100 | .206 | 10.5% | .236 | 10.9% |

A benchmark's own labels do teach a head which questions are hard, but
slowly: 10% of the room needs about 100 labelled questions. An S1 run reveals
at most 31 labels per system, so the realistic gain is 1.5–6% of the room
(about .001–.005 Brier on the later budgets), and only after the first
labels. Gate (b) (≥ 10% in S1) is not met with e5-small.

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
| 2026-11-22 | `cl/main`, C extension 2 (uncommitted) | `run_waves.py --build`; `run_waves.py --run-size 5 --learners frozen_lfhl drift_run_lfhl memory_lfhl:keep memory_lfhl:replace memory_lfhl:consolidate memory_lfhl:decay memory_lfhl_all memory_lfhl@25000:informative:compress:decay` | `runs/cl/waves/20261122-205915_waves_revisit` | Three waves of systems (cuts 2024-03-08, 2024-07-31). Wave 2 − Frozen (M = 2): `keep` −.0371, `consolidate` −.0533, `decay` −.0542, `replace` −.0559, all labels −.0587, 25k `decay` −.0417. `replace` − `keep` −.0188 [−.0291, −.0091]; `decay` − `consolidate` −.0008 [−.0018, −.0001]; `decay` − `replace` +.0017 [−.0014, +.0050]; all − `decay` −.0045 [−.0072, −.0017]. Learned q: questions 0, level 0.49. A + B: +.0003. Run time 64 min | Memories go stale (never updating costs −.019). The level drifts; the moment test finds no question drift, but `replace` is not worse than `decay`, so the test probably trusts s_q too much. Next: learn q by predictive score (section 7.5) |
| 2026-11-22 | `cl/main`, C extension 2 (uncommitted) | `run_s2.py --run-size 5 --learners frozen_lfhl memory_lfhl memory_lfhl:compress memory_lfhl@{12500,25000,50000}:{fifo,informative,spread,informative:compress,spread:compress}`; `memory_curve.py` | `runs/cl/s2/20261122-220842_s2_eviction_sweep_ids` | Rerun of the eviction sweep with question ids in the budget and own starts. Full memory 434k floats (105k compressed). Share of the gain kept at 12.5k / 25k / 50k: FIFO 10 / 10 / 21%; `informative` 45 / 56 / 71%; `spread` 50 / 65 / 77%; 8-bit `informative` 62 / 81 / 96%; 8-bit `spread` 72 / 84 / 97%. `spread` − `informative` is negative at every budget, but no interval excludes 0. Own starts − reference start (unlimited): −.0004 [−.0016, +.0008] | With honest accounting, compression saves 4 times, not 8. Recommended C: `spread` + 8-bit, 97% of the gain at 12% of the memory |
| 2026-11-23 | `cl/main`, C extension 2 q bank (uncommitted) | `run_waves.py --run-size 5 --learners frozen_lfhl memory_lfhl:replace memory_lfhl:decay memory_lfhl:bank memory_lfhl_all memory_lfhl@50000:spread:compress:replace memory_lfhl@50000:spread:compress:bank` | `runs/cl/waves/20261123-181415_waves_bank` | Wave 2 − Frozen (M = 2): `bank` −.0535, `decay` −.0542, `replace` −.0559, all labels −.0587; 50k 8-bit `spread`: `bank` −.0515, `replace` −.0542. `bank` − `decay` +.0007 [+.0001, +.0014]; `bank` − `replace` +.0024 [−.0008, +.0059]; all − `bank` −.0052 [−.0078, −.0027]. Bank choice: q = 0 for questions at every revisit; q_level 1.0 then 0.05. Run time 23 min | Negative result: the labels also say the old memory is not over-confident, so a variance q cannot help. The newer fit is more relevant, not more certain. `replace` stays the default |
| 2026-11-23 | `cl/main`, CL1 (uncommitted final code) | `final_cl.py --final --name cl1` | `runs/cl/final/20261123-195228_cl1` | Final look 2. M = 2: S1 Frozen .2139, `lfhl_dev` .2173, A + B .2148 (A + B − Frozen +.0008 [+.0000, +.0018]; − `lfhl_dev` −.0025 [−.0045, −.0004]). S2 Frozen .1860, `lfhl_dev` .1852, C 50k .1341 (− Frozen −.0519 [−.0780, −.0289], 22/26), C unlimited .1310 | C transfers to the held-out test (94% of its gain within budget). A + B does not: the held-out period reversed the development drift. CL1 is final |
| 2026-11-23 | `cl/main`, CL2 phase 0 (uncommitted) | `text_probe.py targets`; `embed --model intfloat/multilingual-e5-small`; `evaluate` | `runs/cl/text/20261123-221611_probe` | 86k questions, 110 dev benchmarks; targets = C's shifts after LfHL's start. Within a benchmark: ridge ρ .315, 18.1% of the room (random folds); near-twins in one fold .252, 9.3%; kNN 13.6%; shuffled control −1.5%. New family: ρ −.014, −2.3% | Learning from labels beats the report's zero-shot ratings (2%) inside a benchmark, but much of it is template twins, and nothing transfers across families. e5-small fails both gates; next: Qwen2.5 (Colab), few-label probe |
| 2026-11-25 | `cl/main`, CL2 phase 0 (uncommitted) | `text_probe.py evaluate --few --models intfloat/multilingual-e5-small` | `runs/cl/text/20261125-120211_few` | Per-benchmark head from n questions, strict test set, 5 draws. 2 labels per question: ρ .067 / .089 / .131 / .163 / .206 and room 0.1 / 1.5 / 5.8 / 6.2 / 10.5% at n = 5 / 10 / 20 / 50 / 100; true shifts: room 0.3 / 2.3 / 4.8 / 9.7 / 10.9% | A few labels teach the head slowly; at S1 budgets (≤ 31 labels) 1.5–6% of the room. e5-small fails the S1 gate. Decisive test left: a decoder LLM (Qwen2.5 on Colab) |
