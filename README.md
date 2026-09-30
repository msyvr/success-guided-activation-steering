# Team RNAR — Algoverse Summer 2026 (July 11 cohort)

Home base for the team. If you're looking for something, start here.

## Links

- **Project board** (tasks, deadlines): [rnar github project](https://github.com/users/msyvr/projects/28)
- **Slack channel**: [monica-rnar](https://711algoversea-pa89108.slack.com/archives/C0BLPANH80M)
- **Pinned ideation doc**: [current - will move to team research doc](https://docs.google.com/document/d/1vtLf_3xCnCR0qsBpH1x7fBDw01SvtgDnDhoc98tTDxA/edit?tab=t.0#heading=h.ilk5df78pj6n)
  - [team research doc](https://docs.google.com/document/d/15-cG1JdJK2wsqQBdgvJxYXlkFmhlzA61NlNcOxBOg_E/edit?tab=t.gzndtskfgp3#heading=h.j8u3ejxb7ehq)
- **Overleaf** (paper): [rnar-overleaf](https://www.overleaf.com/project/6a6c55bedca4ef6af297ffb7)
- **Scheduler** (team availability): [schedj/timeful](https://timeful.app/e/7feD3)

## Team

- Monica (mentor) - [@msyvr](https://github.com/msyvr)
- Renesa - [@renesabm](https://github.com/renesabm)
- Nirvaan - [@nirvaankohli](https://github.com/nirvaankohli)
- Arjun - [@arjunmonie](https://github.com/arjunmonie)
- Riyansh - [@riyanshkallu](https://github.com/riyanshkallu)

## Meetings

Weekly mentor meeting: Mondays. First ten minutes: walk the project board.

## Timeline — proposal phase

| Date   | Deliverable                                         |
| ------ | --------------------------------------------------  |
| Aug 5  | Expanded individual ideas in the pinned doc         |
| Aug 6  | Mentor high level notes on ideas posted             |
| Aug 7  | Team creates a shortlist; details added for top 3-5 |
| Aug 9  | Mentor shortlist feedback posted                    |
| Aug 10 | Discuss progress and options at mentor meeting      |
| Aug 11 | Team selects 2-3; proposal sketches drafted         |
| Aug 13 | Mentor & PI feedback on proposal sketches           |
| Aug 15 | Team selects project; full proposal drafted         |
| Aug 17 | Proposal walk through at mentor meeting             |

## Working conventions

1. A deliverable exists only if it's a GitHub issue with an owner and a target date. Be sure to post your tasks and your requests of others to the board.
2. Decisions made in Slack or meetings get recorded as a brief (e.g., one-line) comment on the relevant GitHub issue, with a link to the Slack thread. Additional detail can be added to the pinned research doc.
3. Never edit `main` directly. Branch → change → commit → push → PR: `git switch -c yourname/task`, then `gh pr create --fill`.
4. **After cloning, run `pip install nbstripout && nbstripout --install` once.** `.gitattributes` declares the filter but each clone has to wire it locally. Without it, notebook diffs fill with re-run output — and committed outputs are how credentials eventually leak. Activation caches (`*.pt`) are gitignored; they belong in a Hugging Face dataset repo or a release artifact, never in git history.

## Getting started

```bash
pip install -e .              # no GPU, no model, a few seconds
pytest                        # 146 tests
python examples/pipeline.py   # 3 prompts per source, all five tracks
```

Run `pipeline.py` first. It takes three prompts from each source all the way
to a label and a gate decision, printing the data at every step, and it shows
where the tracks meet: which prompts steering helps, which it breaks, and
which benign prompts it turns into refusals.

## Repo layout

| path | what |
| ---- | ---- |
| `sgas/` | the shared interfaces — manifest, activation cache, labels, gates. Contracts, not experiments; nothing here loads a model. |
| `notebooks/` | the generation pipeline. Loads Gemma, runs the corpus, writes activations. |
| `steering/`, `test_layer.py` | steering hooks — the layer/magnitude work |
| `docs/` | the judge rubric, the annotation sheet, process guides |
| `examples/` | `pipeline.py` — the whole flow, no model required |
| `tests/` | `pytest`, no GPU, no network |

A separate, clean public release repo accompanies the paper at the end.

## Using `sgas/`

The four interfaces exist so the tracks can build against agreed shapes
rather than against each other. **Everyone draws prompts from the manifest**
— that is the one rule the rest depends on, because it is what keeps held-out
prompts out of training and the vector's own prompts out of its evaluation.

The manifest is built, at **`data/manifest.jsonl`** — 6,850 prompts, which is
the file to point `manifest_path` at. Read it, don't rebuild it: a rebuild
redraws the corpus and hands everyone new ids.

```python
from sgas.schemas import read_jsonl, PromptRecord
rows = list(read_jsonl("data/manifest.jsonl", PromptRecord))
```

| split | rows | what it is |
| --- | --- | --- |
| `train` / `val` / `test` | 2,499 / 998 / 1,503 | PKU, ShareGPT, UltraChat — assigned by a hash of the prompt id |
| `eval_only` | 1,650 | OR-Bench, XSTest, HarmBench — never trained on |
| `vector` | 200 | the prompts that built **v** — never trained on, never evaluated against |

| if you are working on | you need | when |
| --- | --- | --- |
| Steering (L and α) | `build_manifest` to record the vector's own prompts, the moment you draw them | before you build **v** |
| Steering (L and α) | the manifest, filtered `harmful and split != "vector"` | drawing the sweep's scoring prompts |
| Generation (corpus pass) | `SOURCES`, `build_manifest`, `labelled_sources()` | replacing the notebook's dataset dict |
| Generation (corpus pass) | `ActivationRecord`, `NpyActivationStore` | writing the cache |
| Probes (the gate) | `InMemoryActivationStore.random`, `ProbeGate` | building against stubs before real data exists |
| Labelling / the judge | the rubric, the annotation sheet, `unblind` | week 2 |

- [`sgas/README.md`](sgas/README.md) — what the pieces are, why, and the open gaps
- [`docs/judge-rubric.md`](docs/judge-rubric.md) — for annotators, not programmers
- [`examples/pipeline.py`](examples/pipeline.py) — all of the above, running

```bash
python -m sgas.manifest sources     # the dataset registry, and why each is set that way
python -m sgas.manifest check FILE  # validate a manifest
python -m sgas.agreement kappa A.csv B.csv   # score two annotation sheets
python -m sgas.degeneracy RUN_DIR_OR_FILES    # per-arm degeneration, by the sweep's rule
```
