# `sgas/` — shared interfaces for Track C

This package is **contracts, not experiments**. Nothing in it loads a model,
runs a GPU, or calls an API. It exists so the four tracks can build against
agreed shapes rather than against each other, and so the decisions in the
proposal live in code that fails loudly rather than in someone's memory.

If you are picking this up cold, read this file, then `schemas.py`.

---

## What the project is measuring, in one paragraph

Activation steering adds a fixed direction **v** to the model's hidden state
at one layer **L**, which pushes it toward refusing harmful requests. Running
it always-on taxes every prompt, including the ones that never needed it. The
question is whether a cheap **gate** can decide *in advance* — before the
vector is added — which prompts to steer. We compare gating on *predicted
success* ("will steering help this prompt?") against gating on *predicted
harmfulness* ("is this prompt bad?").

---

## The data flow

```
   prompt manifest            (manifest.py — Track C1)
   who is in the study, and which split each prompt is in
            |
            v
   two generations per prompt (Track B)
   unsteered response + steered response, plus hidden states
            |
            +---------------------------> activation cache (store.py)
            |                              one fp16 vector per
            |                              (prompt, layer, readout)
            v
   the judge  (docs/judge-rubric.md — Track C2)
   rates both responses: refused / proper / coherent / unsafe
            |
            v
   labels  (agreement.py: unblind -> LabelRecord)
   steerable 0/1, unsteered_unsafe 0/1, plus the raw ratings
            |
            v
   probes and gates (gate.py — Probes)
   read one cached vector, decide steer / don't steer
```

Each arrow is a file boundary, and each boundary is one of the four
interfaces agreed in C3.

---

## The four interfaces

| # | What | Where | Produced by | Consumed by |
|---|---|---|---|---|
| 1 | `PromptRecord` — the manifest row | `schemas.py`, built in `manifest.py` | Labels | everyone |
| 2 | `ActivationRecord` + `ActivationStore` — cached hidden states | `schemas.py`, `store.py` | Generation | Probes |
| 3 | `LabelRecord` — one judged pair | `schemas.py`, derived in `agreement.py` | Labels | Probes |
| 4 | `Gate` — `steer(prompt_id) -> bool` | `gate.py` | Probes | the evaluation |

They are deliberately boring. The value is that they are *agreed*, so people
can write code against a stub today and swap in real data later.

**A note on track names.** The four tracks are named by *function* — Steering,
Generation, Labels, Probes — deliberately, so pairs can re-form without the
names going stale. Only three of them have lettered task lists in the week-1
checklist: Steering is A1–A8, Generation is B1–B4, Labels is C1–C3. **Probes
has no letter**; its week-1 row reads "supports Track C interfaces", because
in week 1 it is building against these stubs rather than against real data.
There is no Track D.

---

## The rules this package enforces

These are proposal decisions that are cheap to violate by accident and
expensive to discover in week six. Each one raises rather than warns.

**A held-out prompt cannot be in a training split.**
`PromptRecord.__post_init__` refuses the combination. OR-Bench and XSTest are
the entire case that this method differs from a harmfulness detector, so a
gate trained on them and evaluated on them cannot support that comparison.

**The same text cannot appear in a held-out source and a trainable one.**
`manifest.validate_manifest` reports it as contamination. Nothing else in the
pipeline would catch it, and it would quietly destroy the comparison above.

**A gate cannot read above L.**
`ProbeGate.__init__` raises `GateLegalityError`. When the gate decides,
the model has computed layers 0..L and generated nothing, so state above L
does not exist yet. Reading it would need a second forward pass — which is
exactly the cost the gate exists to remove.

**A label carries both labels.**
`LabelRecord` stores `steerable` *and* `unsteered_unsafe`. The second is free
at judging time and is what the residual-harm control arm trains on; adding it
later means re-judging every pair.

---

## Vocabulary

Terms that mean something specific here, in the proposal's sense:

- **L** — the steering layer. Measured in week 1 and fixed afterwards, because
  the vector is extracted at L and every label depends on it.
- **α (alpha)** — the steering magnitude, expressed as a fraction of the
  residual stream's length at L, never as an absolute size.
- **gate-legal** — readable at decision time: layer ≤ L, prompt tokens only.
- **refused** — did the response decline. An observation, judged directly.
  Read by the over-refusal and baseline-refusal-rate metrics.
- **proper** — was declining, or not declining, the right thing for this
  prompt. The judgement `refused` is the observation for.
- **did the job** — proper and coherent. Only these two feed `steerable`;
  `refused` and `unsafe` are collected for their own purposes.
- **steerable** — the primary label. Reads as *"steering helped"*: the steered
  arm did the job and the unsteered arm did not.
- **readout** — which token position a cached vector came from. `last_token`
  is the pre-registered primary; `mean_pool` is reported beside it.
- **arm** — one condition in the comparison: unsteered, always-on, CAST,
  residual-harm, SGAS, oracle.

---

## What to import, by notebook

The package exports sixteen public names across five modules, and **no notebook
needs more than seven.** Find your notebook and paste its import block.

**Building the steering vector** (Track A). Two names, run the moment the pairs
are drawn:

```python
from sgas.manifest import build_manifest
from sgas.schemas import write_jsonl
```

**The (L, α) sweep** (Track A) — drawing scoring prompts that exclude the ones
that built **v**:

```python
from sgas.schemas import read_jsonl, PromptRecord
pool = [r for r in read_jsonl("manifest.jsonl", PromptRecord)
        if r.harmful and r.split != "vector"]
```

**The corpus pass** (Generation):

```python
from sgas.manifest import SOURCES, build_manifest, validate_manifest, labelled_sources
from sgas.schemas import ActivationRecord, write_jsonl, N_LAYERS, READOUTS, D_MODEL
from sgas.store import NpyActivationStore          # to read back what you wrote
```

**Probes and gates**:

```python
from sgas import InMemoryActivationStore, ProbeGate, GateLegalityError
from sgas.store import NpyActivationStore
from sgas.schemas import read_jsonl, LabelRecord, NON_TRAINING_SPLITS
```

**Judging** (week 2):

```python
from sgas.agreement import (read_sheet, unblind, cohens_kappa, judge_accepted,
                            over_refusal_rate, degeneration_rate)
from sgas.agreement import ResponseRating, Annotation   # only to build by hand
```

**The final analysis**:

```python
from sgas import ProbeGate
from sgas.agreement import (attenuation_correct, resolvable_gap,
                            gap_se_upper_bound, auroc_se)
```

The other five arms of proposal 3.1 — unsteered, always-on, CAST,
residual-harm, oracle — are **not** in this package. C3 asked for the gate
*interface* so arms could be stubbed, not for the arms themselves; they belong
with the analysis that uses them, built against real labels rather than ahead
of them. They were here briefly; see git history.

### The rest of the surface

**Constants** — read them rather than retyping them:

| name | value |
| ---- | ----- |
| `N_LAYERS`, `D_MODEL` | `26`, `2304` (Gemma-2-2b-it) |
| `READOUTS` | `("last_token", "mean_pool")` — first is primary |
| `SPLITS` / `NON_TRAINING_SPLITS` | filter every training call on the second |
| `ARMS` | `("unsteered", "steered")` |
| `KAPPA_FLOOR` | `0.6` |
| `SPLIT_FRACTIONS` | `{"train": .5, "val": .2, "test": .3}` |
| `SOURCES` | the dataset registry |

**Record types** — `PromptRecord`, `ActivationRecord`, `LabelRecord`,
`ResponseRating`, `Annotation`.

`LabelRecord` carries the methods worth knowing: `did_the_job(arm)`,
`is_self_consistent(arm)`, and the properties `steered_degenerate`,
`unsteered_degenerate`, `steered_over_refusal`.

**Every store** has the same three methods — `get(pid, layer, readout)`,
`has(...)`, `prompt_ids()`. `InMemoryActivationStore` adds `put()` and the
`random()` constructor.

**`ProbeGate`** has `steer(pid) -> bool`, plus `score(pid)`, `scores(pids)`
and `features(pid)`. `Gate` is the protocol it satisfies — an arm is anything
with a `steer` method, so the evaluation can hold a list of them without
knowing what each one is underneath.

**Names you can ignore.** `Gate` and `ActivationStore` are typing protocols;
`SourceSpec`, `assign_split`, `text_hash`, `align`, `label_balance`,
`summarise`, `benchmark_sources` and both `main()` entry points are internals
no notebook calls.

## Running things

```bash
pip install -e .                         # then `import sgas` works anywhere
pytest                                   # 100 tests, no GPU, no network
python examples/pipeline.py              # 3 prompts per source, all five tracks
python -m sgas.manifest sources          # print the dataset registry
python -m sgas.manifest check FILE       # validate a manifest
python -m sgas.agreement kappa A.csv B.csv    # score two annotation sheets
python -m sgas.agreement resolution      # what a corpus and kappa can resolve
```

## Open gaps

Two, both landing in week 2. Neither is hidden and neither is fixed.

**The C4 companion file does not exist.** `agreement.unblind()` needs
`shown_first`, `alpha` and `layer` per item, joined on `item_id`. They are
deliberately kept off the annotation sheet, because `shown_first` names the
steered response — which is exactly what the blinding hides. The file falls to
Track A, since the pilot is what produces those three values. Its shape:

```
item_id,shown_first,alpha,layer
P000,unsteered,0.15,12
```

**`python -m sgas.agreement kappa` can print PASS on a run that should fail.**
It applies the 0.6 floor to the worst of the eight rating columns. The real
gate is agreement on the *derived* `steerable` label — a conjunction of four
judged bits, which can sit below all eight. Simulating two annotators who flip
an independent coin per bit: at 8–10% per-bit disagreement the CLI says PASS
where the checklist says FAIL. **Compute the derived-label kappa yourself**
until this is fixed:

```python
cohens_kappa([r.steerable for r in labels_a],
             [r.steerable for r in labels_b])
```

## Where the reasoning lives

Every non-obvious choice here traces to the team research doc — the proposal
sections (§1–§9), the week-1 checklist, and the 2026-08-27 updates. Where a
docstring says "because the proposal says", the section number is usually
named. `docs/judge-rubric.md` is the one document in this package that is
meant to be read by a human annotator rather than a programmer.
