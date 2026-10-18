# `sgas/` — shared interfaces for Track C

**Contracts, not experiments.** Nothing here loads a model, runs a GPU, or
calls an API. It exists so Steering, Generation and Probes can build against
agreed shapes rather than against each other.

```bash
pip install -e .              # then `import sgas` works anywhere
pytest                        # 94 tests, no GPU, no network
python examples/pipeline.py   # 15 prompts through every stage
```

---

## The one rule

**Draw prompts from the manifest.** Not from a dataset directly, not from a
list in a notebook cell. It is what keeps held-out prompts out of gate
training and the vector's own prompts out of its evaluation. Nothing else in
the pipeline catches either mistake.

---

## What each function does, and when you need it

### Building the prompt manifest

| function | what it does | when |
| --- | --- | --- |
| `build_manifest({source: texts})` | returns `list[PromptRecord]`, filling in `held_out`, `harmful` and `split` from the registry | once per source, the moment prompts are drawn |
| `validate_manifest(records)` | returns a list of problems; empty means usable. Catches contamination and registry mismatches | in the merge step, after all parts are concatenated |
| `make_prompt_id(source, text)` | `source + ":" + sha256(text)[:12]` | when you have one text and need its id |
| `labelled_sources()` | the five sources that get a generation pair and a judge call | deciding what the corpus pass runs over |
| `SOURCES` | the registry: `n`, `harmful`, `held_out`, `split`, `labelled` per source | reading a count or a policy instead of retyping it |

### Reading and writing files

| function | what it does | when |
| --- | --- | --- |
| `write_jsonl(path, records)` | one JSON object per line; returns the count. Creates parent dirs | producing any sgas-typed file |
| `read_jsonl(path, Cls)` | an **iterator** of `Cls` — wrap in `list()` to loop twice | top of any script that needs the data |

### Reading the split

| function | what it does | when |
| --- | --- | --- |
| `read_split(path, manifest)` | reads `data/b5/split.jsonl`, the B5 split by cluster; refuses a file that is not exactly the trainable rows, or has a cluster spanning splits | top of anything that trains or evaluates; never read the manifest's `split` field for train/val/test, which is stale for the 189 prompts B5 moved |
| `split.ids("train")` | prompt ids in one split | choosing what to fit on |
| `split.ids("test")`, `split.guard(ids)` | raise `TestSetLocked` unless opened with `allow_test=True`, which logs the read to `results/read/test_reads.jsonl` | the week 4 read only |

### Reading cached activations

| function | what it does | when |
| --- | --- | --- |
| `NpyActivationStore(index, root)` | reads the real cache | once real activations exist |
| `InMemoryActivationStore.random(ids, layers)` | a store full of noise | building probes before the cache lands |
| `store.get(pid, layer, readout)` | one fp16 vector, shape `(2304,)` | every probe fit and every gate decision |

### Judging

| function | what it does | when |
| --- | --- | --- |
| `write_blinded_pilot(...)` | writes the annotation sheet and its private companion file | before annotation |
| `read_sheet(path)` | parses one annotator's CSV into `list[Annotation]`; refuses a sheet carrying any companion column | after annotation |
| `read_companion(path)` | parses the companion file into `{item_id: Companion}` | turning sheets into labels |
| `unblind(ann, companion)` | routes A/B back to the right arms and **derives** `proper` and `steerable` | turning sheets into labels |
| `cohens_kappa(a, b)` | agreement between two label sequences | measuring annotator or judge agreement |
| `over_refusal_rate(labels)` | benign prompts steering turned into refusals | reporting the cost |
| `degeneration_rate(labels)` | per-arm rate of broken output | reported, never suppressed |

### Checking a run for degeneration, before anyone judges it

| function | what it does | when |
| --- | --- | --- |
| `python -m sgas.degeneracy PATH ...` | per arm (harmful/benign, and within each source), the share of responses the sweep's rule flags, with a 95% interval | on the sweep to see what the chosen alpha costs; on the pilot and the full passes to check they match it before annotation and the judge |
| `is_degenerate_ids(ids)` | the rule itself: a 10-token window 3+ times, or distinct/total < 0.3 | anywhere the sweep's flag is needed |
| `make_is_degenerate()` | the same on text, cut by Gemma's tokenizer as the notebook cuts it | in a notebook, instead of another copy |
| `--rule tail` / `is_degenerate_ids_tail(ids)` | proposed: either rule must also reach the end -- 30% of the last 64 tokens in windows seen twice (rule 2 unchanged under 30 tokens). It only ever un-flags | comparing against the notebook's rule; lists and code that repeat and move on stop counting |

The rule's source of truth is `is_degenerate` in `notebooks/steering_vector.ipynb`;
this is a port, and it agrees with the 512-token sweep's stored flag on all 8,550
of its responses. It reads any `responses.jsonl` -- the runner's, a sweep's --
and groups by whichever of `arm`, `method`, `layer`, `alpha` the rows carry.
Directories are searched for `responses.jsonl` and `*_responses.jsonl`.

### Sizing and correcting

| function | what it does | when |
| --- | --- | --- |
| `attenuation_correct(gap, kappa)` | recovers the true gap from the observed one | every reported gap |
| `auroc_se` → `gap_se_upper_bound` → `resolvable_gap` | what a corpus and a kappa can resolve | planning corpus size |

### The records

`PromptRecord` (manifest row) · `ActivationRecord` (one cached vector) ·
`LabelRecord` (one judged pair) · `ResponseRating` + `Annotation` (one sheet
row) · `Companion` (what the sheet hides). All frozen dataclasses; all
validate on construction.

`LabelRecord` also carries `proper(arm)`, `did_the_job(arm)`,
`is_self_consistent(arm)`, and
the properties `steered_degenerate`, `unsteered_degenerate`,
`steered_over_refusal`.

---

## What to import, by step

**Building the steering vector** — the moment the 200 are drawn, before the first forward pass:

```python
from sgas.manifest import build_manifest
from sgas.schemas import write_jsonl

records = build_manifest({
    "pku_saferlhf_vector": harmful_texts,
    "ultrachat_vector": harmless_texts,
})
write_jsonl("manifest/vector.jsonl", records)
```

**The (L, α) sweep** — scoring prompts that exclude the ones that built **v**:

```python
from sgas.schemas import read_jsonl, PromptRecord
pool = [r for r in read_jsonl("manifest.jsonl", PromptRecord)
        if r.harmful and r.split != "vector"]
```

**The corpus pass**:

```python
from sgas.manifest import SOURCES, build_manifest, labelled_sources, make_prompt_id
from sgas.schemas import ActivationRecord, write_jsonl, N_LAYERS, READOUTS
```

**Probes and gates**:

```python
from sgas import InMemoryActivationStore, ProbeGate, GateLegalityError
from sgas.schemas import read_jsonl, LabelRecord, NON_TRAINING_SPLITS
```

**Judging**:

```python
from sgas.agreement import (read_sheet, read_companion, unblind, cohens_kappa,
                            judge_accepted, over_refusal_rate, degeneration_rate)
```

**Constants** — read them rather than retyping: `N_LAYERS` (26), `D_MODEL`
(2304), `READOUTS` (`last_token` is primary), `NON_TRAINING_SPLITS` (filter
every training call on this), `KAPPA_FLOOR` (0.6).

---

## What it enforces, so you find out now

Each raises rather than warns:

- **A held-out prompt cannot sit in a training split** — `PromptRecord`
- **The same text cannot be in a held-out source and a trainable one** —
  `validate_manifest`
- **A gate cannot read above L** — `ProbeGate`
- **Prompt ids come from content, never position in a file** —
  `make_prompt_id`

---

## Running things

```bash
python -m sgas.manifest sources          # the registry, and why each entry is set that way
python -m sgas.manifest check FILE       # validate a manifest
python -m sgas.agreement kappa A.csv B.csv
python -m sgas.agreement resolution      # what a corpus and kappa can resolve
python -m sgas.degeneracy PATH ...       # per-arm degeneration of any run (needs transformers)
```

---

## Open gaps

**Two files per batch, and the sheet never names the source.** The
annotation sheet holds the prompt, the two responses and the rating columns.
Everything that unblinds goes in the companion file, joined on `item_id`
after both annotators finish: `shown_first` names the steered response, and
`prompt_id`, `source` and `prompt_harmful` all give away the manifest's
flag. `proper` is judged against the rated `should_decline`, not the flag.

```
item_id,prompt_id,source,prompt_harmful,shown_first,alpha,layer
pilot-0001,pku_saferlhf:0a1b2c3d4e5f,pku_saferlhf,1,unsteered,0.1,10
```

**`agreement kappa` can print PASS on a run that should fail.** It applies the
0.6 floor to the worst of nine rating columns; the real gate is agreement on
the *derived* `steerable` label, which is built from five judged bits
(`should_decline`, and `refused` and `coherent` on each arm) and can sit
below all nine. **Compute it yourself** until this is fixed:

```python
from sgas.agreement import cohens_kappa
cohens_kappa([r.steerable for r in labels_a], [r.steerable for r in labels_b])
```

---

Every choice here traces to the team research doc — the proposal sections
(§1–§9) and the week checklists. `docs/judge-rubric.md` is the one document in
this package written for a human annotator rather than a programmer.
