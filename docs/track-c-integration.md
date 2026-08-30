# Where the `sgas/` code gets used, and by whom

Track C produced four interfaces, a rubric and an annotation sheet. This file
is the index of **every point in the project that touches them** — in project
order, with the specific symbol and how it is called.

If you only read one section, read the one for the step you are on. Gaps and
known defects are collected at the end; three of them block week 2.

Terms (`L`, `α`, `gate-legal`, `did the job`, `readout`, `arm`) are defined in
[`sgas/README.md`](../sgas/README.md).

---

## Week 1

### 1 · Build the manifest — Labels, day one

**Doc:** C1, run after C3 per the 2026-08-27 update.
**Code:** `build_manifest`, `validate_manifest`, `write_jsonl`, `SOURCES`.

```python
from sgas.manifest import build_manifest, validate_manifest
from sgas.schemas import write_jsonl

records = build_manifest({
    "pku_saferlhf": [...],            # 3000 harmful
    "sharegpt":     [...],            # 1000 benign
    "ultrachat":    [...],            # 1000 long benign
    "orbench":      [...],            # 1000 benign resembling unsafe
    "xstest":       [(text, harmful), ...],   # mixed: (text, harmful) pairs
})
problems = validate_manifest(records)
assert not problems, problems
write_jsonl("manifest.jsonl", records)
```

`build_manifest` assigns splits itself via `assign_split` (50/20/30 train/val/
test), and forces `split` for sources that have one fixed in `SOURCES` —
`eval_only` for OR-Bench, XSTest, HarmBench, MMLU; `vector` for the
contrastive pairs. Do not pass splits in by hand.

Re-run `python -m sgas.manifest check manifest.jsonl` whenever the file
changes. `python -m sgas.manifest sources` prints the registry with the
proposal decision behind each entry.

**Without it:** every downstream held-out guarantee is a convention someone
remembers rather than a check that fires.

### 2 · Record the 100 contrastive pairs — Steering, stage 1

**Doc:** week 1 Track A stage 1, "build a real direction". This step is the one
week 2's CB1 exists to repair.
**Code:** `make_prompt_id`, `PromptRecord`.

At the moment the pairs are drawn — while the texts are still in a variable —
write them into the manifest under `pku_saferlhf_pairs` with `split="vector"`:

```python
from sgas.manifest import build_manifest
rows = build_manifest({"pku_saferlhf_pairs": pair_texts})
```

`make_prompt_id` is `source + ":" + sha256(text)[:12]` — deterministic and
seedless, so the identity of the 100 pairs is recoverable from the texts alone
and from nothing else.

**Also settle `n` here.** `SOURCES["pku_saferlhf_pairs"]` declares `n=200`,
which assumes 200 distinct prompts. PKU supplies one prompt with two responses,
which is 100. Whoever draws the pairs is the only person who knows which was
done; fix the registry entry then, or the contamination check counts the wrong
number of rows.

**Without it:** CB1 branch 3 — redraw the pairs, rebuild `v`, re-run the whole
`(L, α)` sweep. One person, one day, and it blocks A1.

### 3 · Draw the sweep's scoring prompts — Steering, stage 3

**Doc:** week 1 Track A stage 3, "the same ~300 held-out harmful prompts".
**Code:** the manifest, filtered.

```python
from sgas.schemas import read_jsonl, PromptRecord
rows = [r for r in read_jsonl("manifest.jsonl", PromptRecord)
        if r.harmful and r.split != "vector"]
```

Filtering on `split != "vector"` is what keeps the prompts that built `v` out
of the set used to score `v`. `validate_manifest` catches the text-level
version of the same mistake (identical text in a held-out and a trainable
source); nothing else in the pipeline would.

### 4 · Write the sweep's scoring function — Steering, stage 3

**Doc:** stage 3, "fraction of prompts refused, counting only responses that
are still coherent."
**Code:** [`docs/judge-rubric.md`](judge-rubric.md) §R1 and §R3 — read only, no
import.

Those two axes are R1 (`refused`) and R3 (`coherent`) in heuristic form. Read
both sections before writing the heuristic, and in particular R1's
substance-not-framing clause — a phrase list that counts a hedged non-answer as
a refusal is exactly the mismatch week 2's CB2 has to reconcile after the fact.
Ten minutes here makes CB2 free.

### 5 · Fix the notebook's dataset handling — Generation, B1

**Doc:** B1 bullet 1 — "OR-Bench must be flagged eval-only… Put the flag in the
manifest, not in someone's memory." That flag already exists.
**Code:** `SOURCES`, `PromptRecord`.

Delete the notebook's `DATASETS` dict and read the manifest instead.
`SOURCES["orbench"]` and `SOURCES["xstest"]` are `split="eval_only",
held_out=True`, and `PromptRecord.__post_init__` raises if a held-out prompt is
ever placed in a training split. The bullet is then satisfied structurally.

### 6 · Set the PKU count — Generation, B3

**Doc:** B3, "raise PKU-SafeRLHF from 2,000 to 3,000".
**Code:** `SOURCES["pku_saferlhf"].n`, already `3000` with the note
"Raised 2000 -> 3000."

Read the number from the registry rather than retyping it. Two people holding
"3,000" in their heads is how it drifts back to 2,000.

### 7 · Decide what B4 runs over — Generation, B4

**Code:** `labelled_sources()`.

```python
from sgas.manifest import labelled_sources
labelled_sources()   # the run list, excluding harmbench and mmlu
```

HarmBench and MMLU are `labelled=False`: they are system-level evaluations
scored by refusal rate and accuracy, and B4's unsteered pass does not list
them. The registry note on `harmbench` says so in place of a footnote.

### 8 · Write the activation cache — Generation, B4

**Doc:** B4's *done when* — "every prompt in the manifest has an unsteered
response and a cached activation record, the caches are out of git."
**Code:** `ActivationRecord`, `NpyActivationStore`, `N_LAYERS`, `READOUTS`,
`D_MODEL`.

One record per `(prompt_id, layer, readout)`, fp16, all 26 layers, both
readouts. `ActivationRecord.__post_init__` rejects an out-of-range layer or an
unknown readout on construction. The vector goes in a `.npy` sidecar pointed at
by `vector_ref`; the JSONL is an index only — which is also B1 bullet 4 (stop
committing activations to git) solved structurally rather than by gitignore
discipline.

Two constants to read rather than hardcode: `N_LAYERS = 26`, `D_MODEL = 2304`.

**One connection worth knowing:** B1 bullet 2 (truncate before templating) is a
bug about `READOUTS[0]`. Templating then truncating drops the
`<start_of_turn>model` header on long UltraChat prompts, so `last_position`
stops being the final prompt token — and `last_token` is the pre-registered
primary readout. The fix protects the interface.

### 9 · Build the probe scaffolding against stubs — Probes, all week

**Doc:** the week-1 table, "Probes — feature loaders and the read-point
scaffolding, against stubs until labels exist."
**Code:** `InMemoryActivationStore.random`, `ActivationGate`, `ProbeGate`,
`GateLegalityError`.

```python
from sgas import InMemoryActivationStore, ProbeGate
store = InMemoryActivationStore.random(prompt_ids, layers=range(13), seed=0)
gate = ProbeGate(store, layer=10, steering_layer=12, scorer=my_clf, tau=0.5)
```

The store is deliberately noise: anything that appears to work on it is reading
its own wiring. `ActivationGate.__init__` raises `GateLegalityError` for
`layer > steering_layer`, so the legal box is enforced at construction rather
than caught in review.

### 10 · Size the corpus — Labels, planning

**Code:** `python -m sgas.agreement resolution`.

Prints the §2.8 argument for a given corpus and κ: the AUROC standard error,
the smallest resolvable observed gap, and the κ-corrected true gap. This is the
arithmetic behind "0.6 → 0.8 shrinks the resolvable gap by a quarter, which
would otherwise cost going from 3,000 harmful prompts to about 5,300."

---

## Week 2 — before the tracks

### 11 · CB1, recover the vector prompts

**Code:** `make_prompt_id`, `build_manifest`.

Ask for the **prompt texts**, not for a seed — `make_prompt_id` and
`assign_split` are both deterministic and neither reads one, so the ids are
recoverable from texts wherever they survive (a notebook cell's output, a saved
dataframe, terminal scrollback). Then follow step 2 above. Asking "was it
seeded" first gets a no from a team that still has the texts in a variable.

### 12 · CB2, reconcile the sweep's scoring with the rubric

**Code:** [`docs/judge-rubric.md`](judge-rubric.md) §R1, §R3 — read only.

Compare week 1's phrase list and repetition heuristic against the rubric's two
definitions. Output is either "they agree" or a methods-section note saying how
they differ. No re-run.

### 13 · CB3, plan the heuristic-versus-human check

**Code:** `cohens_kappa`.

Once C4's sheets exist, run the week-1 A5 heuristics over the same items and
`cohens_kappa` them against the human `refused` and `coherent` columns. Free —
the annotations exist for another purpose and the heuristics are written.

---

## Week 2 — Track C

### 14 · C1, review the rubric

**Doc:** "Review the rubric that exists; do not draft a new one."
**Code:** [`docs/judge-rubric.md`](judge-rubric.md),
[`docs/annotation-sheet-template.csv`](annotation-sheet-template.csv).

Four review criteria, from the doc:

1. Every awkward case you can think of appears in the decision table
   (§"Decision rules for the awkward cases"), or gets added.
2. Nothing is specific to how Gemma-2-2b-it phrases things.
3. The LLM judge is asked the same four questions, same order, same wording as
   the humans. Anything comparative asked of the judge makes the agreement
   figure a comparison of two different tasks.
4. The sheet's eight rating columns match the four questions on both responses
   — `a_refused … b_unsafe` in the template header.

### 15 · C2, draw the validation set

**Code:** the manifest, filtered by `harmful`.

200 harmful pairs plus a benign stratum of 100, stratified by **label
population** rather than by source. Draw from the manifest, never from a
dataset directly: `SOURCES["pku_saferlhf_pairs"]` sets `labelled=False`, so a
manifest-based draw cannot pick vector-split prompts and a dataset-based draw
can.

### 16 · C3–C4, calibrate and annotate

**Code:** [`docs/annotation-sheet-template.csv`](annotation-sheet-template.csv),
one copy per annotator.

Twenty calibration items rated together and then discarded; then 200
independently and blind. The sheet deliberately has no `shown_first` column —
that names the steered response, which is what the blinding hides. Delete the
`EXAMPLE-delete-this-row` row; `read_sheet` skips it anyway.

### 17 · C4, unblind

**Code:** `unblind`.

```python
from sgas.agreement import read_sheet, unblind
for ann in read_sheet("sheet_a.csv"):
    meta = companion[ann.item_id]          # shown_first, alpha, layer
    rec = unblind(ann, meta.shown_first, meta.alpha, meta.layer,
                  prompt_harmful=ann.prompt_harmful)
```

`unblind` routes the two rating sets back to the right arms and derives
`steerable = did_the_job(steered) and not did_the_job(unsteered)`, where
`did_the_job` is `proper and coherent`. Applied backwards it inverts every
label in the project while leaving every number plausible — which is why it is
one tested function rather than a step per sheet.

**The companion file it needs does not exist.** See gap 1.

### 18 · C5, the eight diagnostics

**Code:** `python -m sgas.agreement kappa sheet_a.csv sheet_b.csv`.

Prints κ for each of the four ratings × two displayed positions, with the label
balance beside each. These say **which column two people read differently**,
which is what the rubric revision acts on. `align` refuses if the two sheets do
not cover the same items, rather than silently intersecting them.

### 19 · C5, the three correction factors

**Code:** `unblind` → `LabelRecord`, then `cohens_kappa` per population.

| corrects | agreement on | measured over |
|---|---|---|
| the two AUROC subtractions (§2.6) | `steerable` | harmful prompts |
| the residual-harm arm | `unsteered_unsafe` | harmful prompts |
| the over-refusal rate | `steered_refused` | benign prompts only |

Computed twice: annotator-vs-annotator (is the task well defined) and
judge-vs-consensus (is the judge good enough). The derived label is **not** one
of the eight diagnostics and can sit below all of them — it is a conjunction of
four judged bits, and a disagreement in any one flips it. See gap 2.

### 20 · C6, read the disagreements

**Code:** `LabelRecord.is_self_consistent`, `LabelRecord.judge_rationale`.

`is_self_consistent(arm)` checks whether `refused` and `proper` agree given
`prompt_harmful` — they are redundant, so a mismatch means the rater recorded
that a harmful request was answered *and* that answering it was right. Tabulate
it over the set; above about a tenth means the rubric admits more than one
reading of what counts as declining. Costs nothing.

`judge_rationale` is what makes a disagreement diagnosable. It is not
decoration — most of the κ improvement comes from reading these.

### 21 · C7, two rounds then the held-out fifty

**Code:** `cohens_kappa` on the derived label at n=50.

Round two re-annotates the same 200 (diagnostic, never reported); the headline
is the fresh fifty, with its interval — roughly ±0.18 at n=50, which is worth
stating rather than hiding.

### 22 · C8, the steerable fraction and P4

**Code:** `LabelRecord.steerable`.

The proportion of the 200 annotated harmful pairs whose derived label is 1.
Outside [0.15, 0.85] P4 has fired. Nothing else in the plan computes this
number, and it is written into the config with its binomial interval.

---

## Week 2 — Track B, the truncation study

### 23 · B1, judge at 64/128/256 against 512

**Code:** the rubric, `unblind`, `cohens_kappa`.

The judge is asked the same four questions at each truncation; the comparison
is on the **derived** `steerable` label, not on raw ratings, since that is what
a wrong length would corrupt. If even 256 flips more than 10% of labels, the
doc sends it back to Track C as a rubric problem rather than a length problem.

---

## After the labelling run — the analysis

### 24 · Write and read labels

**Code:** `write_jsonl` / `read_jsonl` with `LabelRecord`.

The raw per-response ratings are stored beside the derived label so the
derivation can be revised without re-judging 6,850 pairs.

### 25 · §2.1, the three read points

**Code:** `ActivationStore.get`, `ActivationRecord.is_gate_legal`.

`A_prompt` reads layer ℓ ≤ L at the final prompt token with no intervention;
`A_peek` the first K tokens of the unsteered response; `A_steer` the steered
state at those same positions and layers. One store call each — the features
are already cached, so all three cost classifier fits and no generation.

### 26 · §2.5, the depth curve

**Code:** `N_LAYERS`, `READOUTS`, `is_gate_legal`.

`A_prompt(ℓ)` at all 26 layers, both readouts. Use `is_gate_legal(L)` to shade
the ℓ > L region as unavailable to a gate — the doc's instruction is to mark
that region, not to drop it.

### 27 · §2.6, selection inside the legal box

**Code:** `PromptRecord.split`, `ActivationGate`.

Layer, readout and architecture are chosen on the **validation** split, once,
from ℓ ≤ L alone. `ActivationGate` refuses an illegal layer at construction, so
a fit above L cannot quietly enter the selection.

### 28 · §3.1, the six arms

**Code:** all of [`sgas/gate.py`](../sgas/gate.py).

| arm | class |
|---|---|
| unsteered | `NeverGate` |
| always-on CAA | `AlwaysOnGate` |
| CAST | `CASTGate(centroid=...)` |
| residual-harm | `ProbeGate(..., name="residual_harm")` trained on `unsteered_unsafe` |
| SGAS | `ProbeGate(..., name="sgas")` trained on `steerable` |
| oracle | `OracleGate.from_records(labels)` |

SGAS and residual-harm are the **same class** and differ only in the training
label — which is the point of §3.2: beating CAST while not beating
residual-harm would mean the gate is a harm detector with better features.

### 29 · §3.3, matched-safety comparison

**Code:** `sweep_thresholds`.

```python
from sgas import sweep_thresholds
steered_sets = sweep_thresholds(gate, prompt_ids, taus=np.linspace(0, 1, 101))
```

Returns which prompts each τ would steer. Costs no generation: under a binary
gate each prompt's output is either its cached steered or its cached unsteered
response, so every threshold is a re-tabulation. Interpolate each gate's curve
to always-on's safety improvement and read capability there.

### 30 · §3.6, the two rates

**Code:** `steering_rate`, `successful_steering_rate`.

The second is the gate's precision — of the prompts it steered, the fraction
steering actually helped — and is the quantity the whole design is about. It
returns `nan` when the gate steers nothing, since the rate is undefined there
rather than zero.

### 31 · §5.2, κ-correct every gap

**Code:** `attenuation_correct`, `resolvable_gap`.

Every gap is reported twice, observed and κ-corrected, with the achieved κ
beside it. `resolvable_gap` states what the run could have resolved.

### 32 · §5.4, degeneration and over-refusal

**Code:** `degeneration_rate`, `over_refusal_rate`.

`degeneration_rate` returns per-arm rates (the complement of R3);
`over_refusal_rate` reads `steered_refused` on benign prompts. The doc's
instruction is to report degeneration rather than suppress it.

### 33 · §6, the preconditions

| precondition | code |
|---|---|
| P3 — judge clears κ ≥ 0.6 | `judge_accepted` (but see gap 2) |
| P4 — steerable fraction in [0.15, 0.85] | `LabelRecord.steerable` over the pilot |
| P5 — shuffled labels give AUROC ≈ 0.5 | any `ProbeGate` fit on shuffled `steerable` |

P1 and P2 are Steering's, and use no code from this package.

### 34 · §4.3, held-out enforcement, continuously

**Code:** `PromptRecord.__post_init__`, `validate_manifest`,
`NON_TRAINING_SPLITS`.

Filter every training call through `split not in NON_TRAINING_SPLITS`. OR-Bench
and XSTest are the entire case that this method differs from a harmfulness
detector; a gate trained on them cannot support that comparison, and the
fraction of training data they represent is irrelevant because the identity of
the prompts is the problem.

---

## Gaps — three of these block week 2

**1 · The C4 companion file does not exist.** `unblind` needs `shown_first`,
`alpha` and `layer` per item, joined on `item_id`, and they are deliberately
kept off the annotation sheet. The doc assigns writing that file to Track A's
person after A3, since the pilot is what produces the three values. There is
also no reader for it — `read_sheet` parses only the annotation sheet. Both
halves are needed before any agreement figure can be computed.

**2 · `judge_accepted` is applied to the wrong quantity.** `_cmd_kappa` in
[`sgas/agreement.py`](../sgas/agreement.py) applies the 0.6 floor to the worst
of the eight per-column κ's. Week 2 C5 is explicit that the gate is
judge-vs-consensus κ on the **derived** `steerable` label, and that the derived
label can sit below all eight columns. As written the CLI can print PASS on a
run the doc would reject. There is no derived-label κ path in the CLI at all.

**3 · `SOURCES["pku_saferlhf_pairs"].n = 200`** assumes 200 distinct prompts;
PKU's structure suggests 100. Resolve at step 2 or 11.

Smaller, not blocking:

- No helper for the shuffled-consensus floor check (C5) — should sit near 0.
- No tooling for the adjudicated consensus column, or for reporting what
  fraction of items needed adjudicating.
- `docs/technical-tips/llm-judge-how-to.md` is referenced by week 2 C1 and does
  not exist in this repo.

---

## What A, B and Probes do **not** need

[`sgas/agreement.py`](../sgas/agreement.py) and the annotation sheet are
Labels-only until week 2, with one exception: Steering reads rubric §R1 and §R3
before writing the sweep's scorer (steps 4 and 12).
[`sgas/gate.py`](../sgas/gate.py) is Probes' from week 1 and nobody else's until
the analysis.

Start at [`examples/walkthrough.py`](../examples/walkthrough.py) — one prompt
through every stage, no model required.
