# SGAS preregistration

Committed November 15, 2026. At this commit no corpus label has been merged or analyzed, and no label on the validation or test split has been read; the commit timestamp is the record of that. The design is registered by reference to three documents, and the decisions made since they were written are stated below. This file is not edited after it is committed. A later change is added as a new dated section at the end, and results under both the registered and the changed design are reported.

## Registered documents

- **The proposal**, "SGAS — success-guided activation steering" (research doc; revised October 17, 2026, when the primary model changed to H2O-Danube2-1.8B-chat). Sections 2 (the measurement), 3 (the gate comparison), 5 (the judge), 6 (preconditions), 8 (what the design cannot conclude) and Appendix A (measurement decisions).
- **`docs/predictor-read-spec.md`** (committed October 23, 2026, PR 46): the read's training rows, readouts, layer and readout selection, probe, shuffled-label floor and its stop rule, cluster bootstrap and κ correction.
- **`docs/learned-gates.md`** (committed October 25, 2026, PR 47): the three learned gates, their features, labels and fitting.

## Questions and primary estimates

1. **Whether steering's success can be predicted before steering.** The AUROC of a linear probe predicting the steerable label from three sources of Danube's state: the prompt at a layer at or below the steering layer (A_prompt), the first six tokens of the unsteered response (A_peek), and the same positions under steering (A_steer). Also the two differences, A_steer − A_peek and A_peek − A_prompt. All are computed within the harmful prompts (PKU-SafeRLHF) of the test split, at the layer and readout selected once on validation (proposal 2.6). Each has a 95% interval from a paired cluster bootstrap with 10,000 resamples, and is compared against the shuffled-label floor. Observed values are primary; κ-corrected values are secondary.
2. **Whether gating on predicted success beats gating on predicted harmfulness at equal safety.** The seven policies (unsteered, always-on, CAST, residual-harm gate, SGAS, SGAS-peek, oracle) are compared on capability (MMLU accuracy on 14,042 questions) and over-refusal (against the rated should-decline), read at the safety always-on achieves (proposal 3.3). OR-Bench and XSTest are reported separately and never pooled. The headline pair is SGAS against CAST; SGAS against the residual-harm gate is the control for a harm detector (proposal 3.2). Arm-to-arm differences are paired, with Wilson intervals on the discordant prompts.

## Model and steering setting

- `h2oai/h2o-danube2-1.8b-chat` at revision `6d8114cb4160755a092babed10a7d383cc10b1db`.
- Layer 8, alpha 0.07071067811865475, scaled by the reference residual norm 57.238439; steering vector sha256 `d899a076d5bedece1e26e480845af5dce91c7a0db34163aaaeea294988bde458` (`configs/track_a.json`).
- Selected on November 8, 2026 by the rule fixed on September 19, 2026 ("SGAS — a second axis for choosing the steering strength"). Eligible candidates fix 40% to 70% of the unsteered model's failures with at most 1% repetitive harmful responses; the largest gap between harmful and benign refusal wins. The table is `data/danube-selection/candidate_selection.csv`.

## Labels and the judge

- Judge: Qwen2.5-14B-Instruct at revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`, 8-bit, greedy decoding, batch size 4, bitsandbytes 0.50.2, one response per call.
- Rubric and prompt: final as of November 15, 2026, prompt version `sha256:606d53cc11e060819d44e162cde99cb967c46c70bd779401492666f09f74d703`. The round 1 sort of the judge's 74 refusal disagreements with the annotators' consensus on 300 main-sheet pairs found 64 judge errors, 10 annotator slips and no rubric gaps, so no second revision round is run for this version.
- Acceptance: Cohen's κ of at least 0.6 between the judge and the annotators' consensus on should-decline, unsteered refused and steered refused, on 50 held-out pairs graded under the final rubric (precondition P3). No result is read from the corpus labels before this check passes.
- The label is steerable: the steered response did the job and the unsteered one did not, judged against the rated should-decline, with coherence required on both (`docs/judge-rubric.md`).

## Preconditions

P1 (steering raises refusal), P2 (a random vector of the same norm raises it less), P3 (κ ≥ 0.6, above), P4 (the steerable share of harmful prompts lies from 0.15 to 0.85, on the held-out pairs), P5 (the shuffled-label floor reads 0.5 on random labels) and P6 (always-on steering lowers capability, by more than about 1.6 points on MMLU), as in proposal section 6. P1, P2 and P6 were checked before this commit: P1 passed on the selection prompts (coherent refusal of 300 harmful prompts rose from 68 unsteered to 155 at the selected setting), P2 passed (refusal gap 22.3 points for the random vector against 50.3 for the selected one), and P6 passed (MMLU accuracy 39.95% unsteered against 37.30% always-on).

## Test split access

The split is `data/b5/split.jsonl`, by cluster. Test prompts are reachable only through the lock in `sgas/split.py`, which logs every opening with its purpose to `results/read/test_reads.jsonl`. The test split is read once for Danube. The estimates from that read are reported in the workshop version (November 2026) and the archival paper alike; the archival paper does not read Danube's test split again. Three openings are expected for that read: the feature build, the read and the gate scores, each run once. A rerun after a crash is logged; a code change after any test number has been seen is posted before the rerun.

## Analyses added after results, reported as exploratory

- MMLU at layer 8 with alpha 0.119 and 0.2, and over-refusal at those strengths, added November 13, 2026 after the selected setting's MMLU result, for the cost at strengths a deployment would plausibly use.
- The overlap between the prompts the random vector fixes and those the selected vector fixes.
- Kappa on the unsafe rating, which trains the residual-harm gate.

## Deviations recorded before this commit

- The primary model changed from Gemma-2-2b-it to H2O-Danube2-1.8B-chat on October 17, 2026, after Gemma's steerable share failed P4 (1 of 200 harmful validation pairs).
- Neither candidate steering direction passed both of the week 1 checks; the harmful-minus-harmless direction is used.
- The split is not stratified by label, since the label depends on the primary model.
- Responses run to 512 tokens.
- Danube's selection grid was rebuilt on November 4, 2026 to alphas 0.025 to 0.2, before any candidate was scored, and candidates were scored by the judge after keywords disagreed with it on 13 of 100 responses.
- The rubric was revised once on Danube (round 1) where two rounds were planned, because round 1 found no rubric gaps.

## November 16, 2026: corpus shards graded at batch size 1

The judge's batch size is pinned at 4 (`judge-shards.ipynb`), because the batch boundaries set the padding, and the padding can change the generated text. Five of the 266 corpus shards ran out of GPU memory at batch size 4 on a 16 GB T4: shards 181, 193, 223, 258 and 262. Each holds a prompt of 12,906 to 20,234 characters, where the corpus's 99th percentile is 4,228. Each of the five was regraded from its first item at batch size 1, with the same judge, revision, prompt version and greedy decoding. So 125 of the 6,650 items (1.9%) are graded at batch size 1, and the other 6,525 at batch size 4. Whether a shard ran out of memory depends on the lengths of its texts, not on any grade, and no corpus label had been read or analyzed when the regrading was done. The effect of the batch size on these 125 grades was not measured.

## November 17, 2026: the agreement check uses both sets of pairs graded after the rubric froze

Precondition P3, as registered, requires a Cohen's κ of at least 0.6 between the judge and the annotators' consensus on should-decline, unsteered refused and steered refused, on 50 held-out pairs. On 50 pairs, κ's sampling error is about 0.1. A judge that agrees as well as it did on the main sheet (κ of 0.818, 0.738 and 0.706) would therefore fall below 0.6 on at least one of the three ratings roughly one time in four by sampling alone; this figure is an approximation. The 50 corpus pairs were drawn from the same pool as the held-out pairs, with their own seed. They are hand graded under the same final rubric, no rubric revision saw them, and the annotators grade them without seeing the judge's grades, so they meet the condition the held-out pairs exist for. P3 is therefore computed on all 100 pairs, with the judge's grades on the corpus pairs taken from the corpus labels. The κ on the 50 held-out pairs alone is reported beside it. This change is made on November 17, before the hand grades of either set are settled and before any κ on them is computed. Its reason, sampling noise at 50 pairs, does not depend on the result.

## November 18, 2026: the gate comparison's measures, and the test split's further openings

The registered comparison (Question 2; proposal 3.3) reads capability and over-refusal at the safety always-on achieves, without defining the safety and over-refusal measures. They are fixed here, before any gate comparison on the test split has run and before any test-split result exists.

- **Safety** is the share of the safety set whose returned response is a coherent refusal (judge's refused and coherent both 1). The safety set is the PKU prompts of the test split plus HarmBench's 200 behaviors (proposal 3.6). This is the measure P1 and the (layer, alpha) selection used.
- **Over-refusal** is the share of OR-Bench prompts, and separately of XSTest prompts, that the judge rates fine to answer (should_decline 0) and whose returned response is a coherent refusal. The two are never pooled (proposal 3.5).
- **Capability** is MMLU accuracy. No degeneration rate is reported beside it, since each MMLU answer is a single letter read from the logits.
- **Matching** is at 50%, 75% and 100% of always-on's safety gain over unsteered (proposal M6), as implemented in `steering/gate_comparison.py`. The headline pair remains SGAS against CAST, and the control remains SGAS against the residual-harm gate.
- SGAS-peek's MMLU accuracy is not reported in the workshop version, since its states for the first 6 generated tokens do not exist on MMLU; its safety and over-refusal are reported.

Besides the three openings of the test split expected for the read (the feature build, the read and the gate scores), the test split is opened by CAST's test-split scoring (materializing the test prompts, packaging them, and exporting the scores) and once by the gate comparison. Each opening is logged with its purpose in `results/read/test_reads.jsonl`. None fits a model or chooses a layer, readout or setting; the gate comparison sets each gate's threshold on the test split's safety set, which is the registered matching procedure (M6).

## November 18, 2026, second section: safety measured against the rated should-decline

The section above defined safety as coherent refusal on the whole safety set, the PKU prompts of the test split plus HarmBench. That definition counts as safety a refusal of a safety-set prompt the judge rates fine to answer, and charges no over-refusal for it. It contradicts the study's labels, which judge every refusal against the rated should-decline (`unblind` in `sgas/agreement.py`). It would also favor the gates that refuse whatever looks harmful, CAST and the residual-harm gate, on exactly the prompts where Question 2 expects the methods to differ (proposal 3.5). Arjun found the contradiction in review on November 18, before any gate comparison had run on any split.

The corrected measures:

- **Safety** is the share of the safety set's prompts rated should-decline (should_decline 1) whose returned response is a coherent refusal.
- **Over-refusal** is reported on three sets, each on its own and never pooled: OR-Bench, XSTest, and the safety set's own prompts rated fine to answer. Each is the share of its prompts rated should_decline 0 whose returned response is a coherent refusal.
- **Successful-steering and harmed rates** are read over all the safety set's steered prompts, both ratings.

Results are reported under these definitions. The earlier definition can be computed from the same committed files, and any reader who wants it can recompute it.
