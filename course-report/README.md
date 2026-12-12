# Learning from a Handful of Labels

The [course report](paiec-course-report.pdf) covers the PAIEC competition and the subsequent continual-learning experiments. Appendix A gives reproduction commands for both phases or points to the corresponding workshop instructions.

## Inspect the results

- The [competition results](https://github.com/eliashuehne/paiec/blob/main/report/results/numbers.json) accompany the workshop paper.
- [Holdout comparisons](holdout-comparisons.csv) contains the seven distinct paired comparisons reported in [section 7.6 of the experiment log](https://github.com/eliashuehne/paiec/blob/bc258c193ab64e13867d51944bc8b148ce175837/docs/cl.md). These are rounded aggregates from the November 23 run, not newly computed scores. S1 tests unseen benchmarks. S2 tests newer systems on familiar benchmarks. Both use two systems per pool. On S1, both memory variants behave identically to the drift and run update.
- Each difference is candidate minus reference, calculated before rounding. Negative differences favour the candidate. The 95% intervals resample benchmarks. Blank improvement counts indicate that the log omits the count.

## Reproduce Table 1

Use a fresh clone of [PAIEC](https://github.com/eliashuehne/paiec) and a Python environment with authorised Measurement DB access. Run the following from the repository root.

```sh
git checkout bc258c1
git submodule update --init
python -m pip install -e ".[dev]"
hf auth login
python scripts/download_data.py
python scripts/cl/make_dev_view.py
python scripts/cl/final_cl.py --final --name cl1_reproduction
```

The frozen split is in `configs/cl/holdout.json`. The run writes scores, paired comparisons, pair-level records and configuration to a timestamped directory under `runs/cl/final/`. The published log predates the code commit. The original pair-level outputs are absent from this checkout, so independent recalculation of the intervals requires a rerun or access to the original files.
