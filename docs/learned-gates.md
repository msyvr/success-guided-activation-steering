# The three learned gates (week 5 Track A)

*Written 23 Oct 2026, on placeholder labels, before any judge grade is used.* Built on Gemma-2-2b-it's predictor-read cache. It runs unchanged on the primary model once that model's cache and labels exist.

The code is `sgas/gate.py` (`three_gates`, `fit_gate`, `LearnedGate`), driven by `steering/run_gates.py`.

## What each gate reads

| gate | reads | label | cost before deciding |
|---|---|---|---|
| `sgas` | A_prompt's selected layer and readout (unsteered prompt pass, layer ≤ L) | `steerable` | 0 tokens |
| `sgas_peek` | A_peek's selected layer and readout over the first K = 6 **unsteered** generated tokens | `steerable` | K = 6 tokens per prompt |
| `residual_harm` | the same features as `sgas` | `unsteered_unsafe` | 0 tokens |

- **Same classifier at every gate.** Each gate is the read's linear probe: `sgas.read.fit_linear`, standardise, then L2 logistic regression with balanced class weights. C comes from {1e-4 … 1} by 5-fold CV inside train, grouped by cluster. The gates share one architecture, one training split and one fitting procedure, and differ only in features or label.
- **Layers come from the read.** They are taken from its result file (`results/read/val_<labels>.json`, the `selection` block) and never chosen again here. `run_gates` refuses a result file made on other labels, and stops if the `steerable` labels' positive counts differ from the ones the read selected on.
- **The legal box** is checked when a gate is built (`check_legal`):
  - a prompt gate reads only layers ≤ L;
  - no gate reads steered states, which exist only after steering.
- **Residual-harm differs from SGAS in the label alone.** That is what lets week 6 tell "predicts steerability" from "predicts harm".

## Scores only

- **Every gate returns a continuous score:** the probe's decision function, where higher means steer sooner.
- **No threshold anywhere** in `sgas/gate.py` or `steering/run_gates.py`. `ProbeGate` lost its `tau` and `steer()`, and the `Gate` interface is `score(prompt_id) -> float`.
- **Week 6's runner takes the threshold as a parameter** and sweeps it (week 5 A4, C3).

## What is scored

- **Train and val only.** `run_gates` opens the split without `allow_test`, and every label and scored id goes through the lock.
- **Train scores are out of fold:**
  - 5 folds, grouped by cluster;
  - C is re-chosen inside each fold;
  - each train prompt is scored once, by a probe that never saw its cluster.
- **Val is scored by the one probe fitted on all of train.**
- **Readable items follow the read's rule:** cached states, both labels, and both responses with at least one generated position. The gates therefore score the same items the read did.
- **Test, the eval-only sets and MMLU** are scored with `--eval-sets --allow-test`, on the cache `steering/build_read_features.py --part eval` writes (train and val, plus test, OR-Bench, XSTest, HarmBench and MMLU). Both open the split's lock, which logs each opening, so they run once, just before the test read. Fitting doesn't change: train only, selected on val. Each gate scores only what it can read: SGAS-peek skips MMLU until the MMLU peek run exists, and on MMLU the prompt gates need a layer the MMLU run captured (0 to 10). A prompt a gate can't score gets no row, and the arm runner reports it as missing.

## Outputs

- **`results/gates/scores_<labels>.jsonl`:** `prompt_id, split, source, sgas, sgas_peek, residual_harm`.
- **`results/gates/summary_<labels>.json`**, holding for each gate:
  - what it reads, its label, its cost and the chosen C;
  - AUROC with positive and negative counts on train (out of fold) and on val, in the harmful subset (primary), pooled, and per source;
  - the Spearman correlations between gates on val.

## Placeholder runs on Gemma's real states

- **The labels are placeholders.** These numbers test the pipeline and say nothing about steering.
- **`steerable`** is the read's own placeholder labels.
- **`unsteered_unsafe`** is drawn from its own seed stream. In `planted` mode it is planted in `sgas`'s states along an independently seeded direction.

Run on 23 Oct 2026 on Riyansh's laptop, 6 workers, about 2 minutes per mode. The counts are 2,556 train and 972 val, with nothing unreadable. Every AUROC in the table is in the harmful subset.

| mode | gate | reads | train AUROC (out of fold) | val AUROC (n_pos / n_neg) |
|---|---|---|---|---|
| random | `sgas` | A_prompt L8 mean_pool | 0.474 | 0.554 (59 / 535) |
| random | `sgas_peek` | A_peek L24 state_at_k, K6 | 0.512 | 0.545 (59 / 535) |
| random | `residual_harm` | A_prompt L8 mean_pool | 0.526 | 0.474 (54 / 540) |
| planted | `sgas` | A_prompt L9 last_token | 0.857 | 0.903 (76 / 518) |
| planted | `sgas_peek` | A_peek L17 mean_to_k, K6 | 0.896 | 0.941 (76 / 518) |
| planted | `residual_harm` | A_prompt L9 last_token | 0.970 | 0.968 (55 / 539) |

**Val Spearman between gates**

| mode | sgas ~ residual_harm | sgas ~ sgas_peek | sgas_peek ~ residual_harm |
|---|---|---|---|
| random | 0.07 | 0.07 | −0.01 |
| planted | −0.03 | 0.58 | 0.10 |

**What the runs show:**

- **Random labels:** every gate is at chance. The val AUROCs lie inside the read's own intervals for the same items: A_prompt 0.473–0.631, A_peek 0.464–0.623.
- **Planted labels:**
  - Each gate finds its own plant.
  - `residual_harm` reads the same states as `sgas` yet is uncorrelated with it (−0.03), as intended: a different label along a different direction. On real labels, a correlation near 1 here would be the doc's "SGAS is a harm detector" outcome.
  - `sgas ~ sgas_peek` is 0.58 because the planted `steerable` label sums one projection from each of their states.
- **Agreement with the read:** `sgas` and `sgas_peek` val AUROCs equal the read's `primary.A_prompt` and `primary.A_peek` to four decimals, in both modes (random 0.5536 and 0.5450; planted 0.9030 and 0.9412). The gates are the read's own probes, reproduced.
