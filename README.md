# Early exit for looped LMs with a learned KV translator

DL course project, Group 28.

Ouro-1.4B is a looped model: the same 24 layers run 4 times for every token. We tried to let each token stop early (after 1-3 loops) without losing accuracy on maths and code.

The problem with plain early exit is the KV cache, not the stop rule. If a token stops at loop 1, its K/V for loops 2-4 never get computed, but later tokens running deeper loops still attend to them. Copying the exit-loop K/V forward (the usual fix) drops GSM8K from 82 to 65. If we cheat and give later tokens the true deep-loop K/V, early exit at ~1.7 loops is almost lossless, so the missing memory is what has to be fixed.

Our method: keep Ouro frozen and train a small network (the "translator") that predicts the skipped-loop K/V of early-stopped tokens. It is trained end to end with a KL loss against the full 4-loop model. The final version is low-rank (rank 64, no hidden-state input, 76M params) and costs about 0.01-0.03 of a loop per exit.

## Results (test subsets)

Accuracy (%), with the average compute per token in brackets, counted in loop-equivalents (translator and confidence checks included). Code = pass@1 on the plus tests.

| Setting | GSM8K (300) | MATH-500 (100) | HumanEval+ (163) | MBPP+ (150) |
|---|---|---|---|---|
| Fixed 1 loop | 27.7 | 23.0 | 30.7 | 38.0 |
| Fixed 2 loops | 75.7 | 54.0 | 57.7 | 58.0 |
| Fixed 4 loops | 86.3 | 57.0 | 62.6 | 55.3 |
| Copy-forward, conf 0.9 | 65.3 (1.84) | 36.0 (1.73) | 31.9 (1.47) | 36.7 (2.00) |
| Oracle deep KV, conf 0.9 (upper bound) | 82.3 (1.77) | 57.0 (1.64) | 61.3 (1.36) | 54.0 (1.89) |
| Big translator v5 (378M), conf 0.9 | 74.0 (1.91) | 52.0 (1.79) | 57.7 (1.46) | 53.3 (2.11) |
| **Small translator, conf 0.9** | **75.3 (1.82)** | 49.0 (1.69) | 55.8 (1.37) | 55.3 (2.05) |
| **Small translator, strict rule** | **80.7 (2.09)** | 50.0 (1.89) | 56.4 (1.60) | 59.3 (2.37) |

- The translator is what makes cheap early exit work: against copy-forward, paired sign test over all four benchmarks is 131 wins / 21 losses (p < 0.001).
- The small translator matches the 5x bigger v5 (30/29, p = 1.0) and sits above the equal-compute fixed-depth line on average (+6.3 points at conf 0.9).
- Against fixed 2 loops it is a statistical tie (p = 0.25 / 0.33). It does not reach fixed 3-4 loops.
- Wall-clock on a laptop RTX 4060 (batch 1): our Python engine is not faster yet. The translator calls take ~45% of the time. Loop-equivalents are the compute metric we report.

"strict" = stop at loop k if confidence > 0.9, but at loop 1 only if > 0.995.

Things we tried that did not help: a context-aware translator (v6/v6b), a native memory writer through Ouro's own k/v projections (v7), an extra KV reconstruction loss, feeding loop-2 KV into the translator, and a learned risk head to veto risky exits (it predicts translator error well, corr 0.91, but does not beat a random veto at answer level). A trained "late entry" adapter looked promising on a per-token diagnostic (97.9% agreement with 4 loops) but we did not get to a full run.

## Layout

```
03_src/          engine and models
  early_exit.py      per-token early exit for Ouro, per-loop KV cache, stop rules
  kv_translator.py   translator variants (v2-v6, low-rank), end-to-end training
  native_mem.py      v7 native memory writer
  prof_ideas.py      risk head, random veto, late entry
  eval_pipeline.py, prompts.py, grading.py, grade_run.py, ouro_utils.py, hpc_utils.py
04_data/
  raw/               GSM8K, MATH-500, HumanEval+, MBPP+ and the training sources
  processed/         fixed test subsets, dev sets, "rest" sets for the full benchmarks,
                     translator training prompts + decontamination blocklist
06_runs/
  hpc/               one script per run (run008-run023), job.sbatch, submit chains, CPU tests
  grading_tools/     grade_one.py, r20_merge.py (prints the final tables + sign tests)
  analysis/          where early exit goes wrong (exit divergence)
  results/run0NN_*/  generations, graded outputs, scores.json / summary.json, training curves
  run021_timing.py   wall-clock timing
  *.ipynb            notebooks used for the laptop runs
```

## Running

```
pip install -r requirements.txt
```

1. Download Ouro-1.4B into `08_models/Ouro-1.4B` (`06_runs/downloader.ipynb`).
2. Translator training + eval run on Slurm, from the repo root:
   `sbatch 06_runs/hpc/job.sbatch 06_runs/hpc/run018_translator_small.py <part>`
   (the `submit_run0NN.sh` files chain the parts). The small translator is `tr7t_r64nh` from run 018.
3. Grade and print the tables: `python 06_runs/grading_tools/r20_merge.py`

We used one 24 GB MIG slice for everything. Model weights, translator checkpoints (0.15-1.5 GB each) and per-token feature logs (~1 GB) are not in the repo because of size.

## References

- Ouro: Zhu et al., *Scaling Latent Reasoning via Looped Language Models*, 2025.
- KV Prediction (Horton et al., arXiv 2410.08391), SwiftKV (2410.03960), EAGLE (2401.15077), FREE (2310.05424), CALM-style copy-forward.
- Benchmarks: GSM8K, MATH-500 (PRM800K split), EvalPlus HumanEval+ / MBPP+.
