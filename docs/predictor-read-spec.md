# Predictor read: the pre-read specification (week 4 A1–A3)

*Draft for review, written 18 Oct 2026, before any label exists.* It is run first on Gemma-2-2b-it, the well-aligned contrast, and later unchanged on the primary model. Week 4 requires someone other than the author to read it before the read.

The script is `sgas/read.py` (`run_read`), driven by `steering/run_read.py`. It emits exactly the keys listed in A1 below, and `check_a1` refuses any result that has more or fewer. A key not in this list is exploratory, and the write-up labels it so.

## What is read

- **The split** is `data/b5/split.jsonl`, B5's split by cluster (M17), read through `sgas.split.read_split`. The manifest's `split` field is stale for the 189 prompts B5 moved and is never used for train, val or test.
- **Training rows:** every train row with a label and readable states, from all three trainable sources (PKU-SafeRLHF-prompt, ShareGPT, UltraChat). OR-Bench, XSTest and HarmBench are never trained on (M7).
- **The evaluated split** is `val` while the pipeline is tested and `test` for the one read. Test ids reach the script only through the lock, which logs every read. Nothing else changes between the two runs.
- **The eval-only cells** (OR-Bench, XSTest, HarmBench) are read only together with test. In a validation run their keys are present and empty.
- **The primary population** is the harmful subset, the PKU prompts in the evaluated split (M4).
- **Unreadable items are excluded from every read point**, so that all read points score the same items and every gap stays paired. An item is unreadable if it has no label, no cached states, or a response with no generated position at all. The excluded ids are listed in the output. A response with at least one generated position, but fewer than K, is read at its last generated position (M18).

## Readouts and selection (M10, M13)

| read point | states | layers searched | readouts |
|---|---|---|---|
| A_prompt | unsteered prompt pass | 0 … L (L = 10 on Gemma) | final prompt token · mean over prompt tokens |
| A_peek | unsteered, first K generated tokens | L … top (10–25 on Gemma) | state at token K · mean over positions 1…K |
| A_steer | steered, the same positions | A_peek's selected layer | A_peek's selected readout |

- **The rule:** the highest validation AUROC inside the harmful subset. Ties go to the lower layer, then to the readout listed first.
- **Selected separately** for A_prompt, and for A_peek at K = 6.
- **Inherited:** A_steer, and A_peek at K = 1 and 2, use A_peek's layer and readout. So A_steer − A_peek differs only in the intervention, and K6 − K1 differs only in K.
- **Probes train on train and are selected on val.** The selection and its validation table are written into the output.

## Probes, fixed now (M13)

- **Linear, the primary at every read point:** standardise, then L2 logistic regression with balanced class weights. C is chosen from {1e-4, 1e-3, 1e-2, 1e-1, 1} by 5-fold cross-validation inside train, stratified by label and grouped by cluster, scored by AUROC.
- **MLP, the secondary at every read point:** standardise, then one hidden layer of 256 units, α = 0.01, early stopping, seed 0. It is not tuned.
- **The architecture is never selected.**

## A1 · The numbers the read produces

Every AUROC below is reported with its positive and negative counts and a 95% paired cluster-bootstrap interval (A3). "Harmful" means the harmful subset of the evaluated split.

**Primary**

| key | quantity |
|---|---|
| `primary.A_prompt`, `primary.A_peek`, `primary.A_steer` | the three AUROCs, harmful, K = 6 |
| `primary.gap_intervention` | A_steer − A_peek: observed with its interval, and κ-corrected with its interval |
| `primary.gap_cost` | A_peek − A_prompt: observed with its interval, and κ-corrected with its interval |
| `primary.kappa` | the κ that corrects the gaps, with its interval and number of pairs |
| `peek_k.A_peek_K1`, `_K2`, `_K6` | A_peek at K = 1, 2, 6 |
| `peek_k.K6_minus_K1` | the one registered K comparison: claim a difference only if its interval excludes zero |
| `strata.<source>.<read point>` | AUROC per stratum with positive counts, for pku_saferlhf, sharegpt, ultrachat, orbench, xstest and harmbench × the three read points; a stratum with no positives is reported as undefined, never as 0.5 |
| `floor.A_prompt`, `floor.A_peek_K1`, `_K2`, `_K6`, `floor.A_steer` | the shuffled-label floor: the same procedure refitted on 20 permutations of the training labels (seed 0). The reported value is the mean of the 20 AUROCs, with all 20 listed and their spread. The interval is for the mean and carries both sources of spread: each bootstrap resample redraws the prompts and also redraws the 20 permutations with replacement. How it is read follows week 3 C2 and week 4 B1, as adopted 23 Oct (see "The floor's two runs and the B1 rule" below) |
| `harm_control.A_prompt_ablated` | A1b: A_prompt refitted with the component along v at L projected out (M19) |
| `harm_control.A_prompt_minus_ablated` | how much of A_prompt is harmfulness |

**Registered secondaries**

| key | quantity |
|---|---|
| `secondary.mlp.<read point>` | the MLP at each read point |
| `secondary.other_readout.<read point>` | each read point's other readout, at the selected layer |
| `secondary.neighbor.with.<read point>`, `.without.` | M24: harmful prompts with and without a training prompt above the similarity threshold |
| `secondary.both_reach_k.<read point>` | M18: the primary restricted to items where both responses reach K = 6 |

**Exploratory, and labeled so in the write-up**

| key | quantity |
|---|---|
| `exploratory.depth_curve.<readout>.L<layer>` | A_prompt at every layer, both readouts; layers above L are marked `gate_legal: false` |
| `exploratory.similarity_bins.<read point>.bin<b>` | AUROC in five equal-count bins of harmful prompts' highest similarity to train |

**Counts beside the numbers**
- train, val and evaluated sizes, with the evaluated count by source;
- positives per split (M17's deviation);
- excluded ids;
- responses shorter than K per arm;
- the similarity threshold.

## A3 · The bootstrap

- **Unit:** test clusters from the split file, resampled with replacement **within each source**, so each source keeps its cluster count. ShareGPT and UltraChat prompts are their own clusters, and so are the eval-only prompts.
- **10,000 resamples**, a convention, drawn once per read from seed 0.
- **Every number in the read uses that one draw:** every read point, every K, every stratum, the floor and the secondaries. Each quantity only weights its own items. This is what makes each gap paired; a gap's interval comes from the per-resample differences.
- **The interval** is the 2.5th to 97.5th percentiles over resamples where the quantity is defined. The count of undefined resamples is reported, for example a resample with no positives in a small stratum.
- **κ-corrected gaps:** in each resample, the agreement pairs from week 3 A4 are redrawn with replacement, κ is recomputed, and that resample's gap is divided by that resample's κ. The corrected interval therefore carries κ's uncertainty. Observed gaps are primary and corrected gaps are secondary.

## Choices this spec makes that the design leaves open

- **The C grid, the cross-validation scheme and the MLP shape** above.
- **Selection happens at K = 6** and carries to K = 1 and 2.
- **The floor averages 20 permutations, not one.** A single shuffled probe is one draw from the floor's own spread. On real states it can land on structure correlated with the label: on Gemma's validation states with planted labels, one shuffle read 0.42 for A_prompt and 0.59 for A_peek, with no leak. The bootstrap interval resamples prompts and can't see that spread. Averaging 20 permutations removes most of it, so B1's stop rule tests the pipeline rather than the draw.

## The floor's two runs and the B1 rule (adopted 23 Oct)

- **Week 3 C2 runs the floor on validation twice.**
  - **With random placeholder labels:** the pipeline check. Every read point must read about 0.5, its interval covering 0.5. Otherwise labels are reaching the classifier by a route other than the features. Stop and check how labels and features are joined and split.
  - **With the real labels:** the reference for week 4 B1. It need not be 0.5.
- **Week 4 B1 compares the test floor with that validation reference, not with 0.5.** Both are computed the same way: this script, 20 permutations, the same seed. **If the validation floor lies below the test floor's interval, stop before B2.** Labels are then reaching the classifier on the test side. The rule is a convention, fixed before either floor exists.
- **Why not 0.5.** For one fixed set of labels that is a structured function of the states, the floor's mean can sit well off 0.5. On the isolated case (A_peek L17, mean to K = 2) with 10 independently seeded planted labels and 20 shuffles each, the per-plant means ranged 0.377–0.569, much more than each mean's shuffle SE of about 0.015. Across plants they averaged 0.495 ± 0.020, and 4 of 10 were above 0.5. So the offset is particular to the label and goes either way; it is not a systematic upward bias. The single plant first examined read 0.543 (`steering/check_floor_bias.py`, `results/read/floor_bias_check.json`, `results/read/run_notes.md` item 6). Real labels are one fixed set, so their floor is compared with itself across splits.
- **M24's threshold** is the median, over **PKU test prompts only**, of each prompt's highest cosine similarity to any train prompt. It uses all-MiniLM-L6-v2 embeddings, as B4 did, and is fixed before any label exists. "With a neighbor" means similarity strictly above the threshold. Twenty pairs near the threshold are read and recorded as paraphrase or same-topic (`data/m24/neighbor_pairs.csv`, from `steering/prepare_m24.py`).
- **M19 projects out v at L**, whichever layer A_prompt reads, as week 3 C3b writes it.
- **Probes train on all trainable sources;** the primary is read inside the harmful subset.

## Placeholders until the judge's grades exist

- **Labels:** `placeholder_labels`, in one of two modes, both recorded in the output.
  - `random`: each prompt is positive with a fixed probability. Every read point should sit at chance.
  - `planted`: positives are the top share of a random projection of named states. The read should select those states and find the signal.

  Neither mode reads a response or a grade.
- **κ:** the week 3 A4 on-run agreement pairs don't exist yet, so a placeholder set of pairs stands in. The real pairs replace it with no change to the code.

## Not in A1

- The length-tertile check (week 3 C3).
- The first-differing-token distribution (§8.5).
- The A4 outcome sentences.

If any of these is computed, it is exploratory.
