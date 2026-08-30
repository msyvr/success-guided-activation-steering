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
pytest                        # 100 tests
python examples/walkthrough.py    # one prompt through every stage
python examples/pipeline.py       # 3 prompts per source, all five tracks
```

Run the walkthrough first. It takes one prompt from the manifest to a
training label to a gate decision, printing the data at each step, and it is
the fastest way to see what the shared pieces do.

Then run `pipeline.py`, which does the same with three prompts from each
source and shows where the tracks meet: which prompts steering helps, which
it breaks, and which benign prompts it turns into refusals.

## Repo layout

| path | what |
| ---- | ---- |
| `sgas/` | the shared interfaces — manifest, activation cache, labels, gates. Contracts, not experiments; nothing here loads a model. |
| `notebooks/` | the generation pipeline. Loads Gemma, runs the corpus, writes activations. |
| `steering/`, `test_layer.py` | steering hooks — the layer/magnitude work |
| `docs/` | the judge rubric, the annotation sheet, process guides |
| `examples/` | runnable walkthroughs |
| `tests/` | `pytest`, no GPU, no network |

A separate, clean public release repo accompanies the paper at the end.

## Using `sgas/`

The four interfaces exist so the tracks can build against agreed shapes
rather than against each other. **Everyone draws prompts from the manifest**
— that is the one rule the rest depends on, because it is what keeps held-out
prompts out of training and the vector's own prompts out of its evaluation.

| if you are working on | you need | start at |
| --- | --- | --- |
| Steering (L and α) | `make_prompt_id` to record the vector's prompts; the manifest to draw sweep prompts | [docs/track-c-integration.md](docs/track-c-integration.md) steps 2–4 |
| Generation (the corpus pass) | `SOURCES`, `build_manifest`, `ActivationRecord` | steps 5–8 |
| Probes (the gate) | `InMemoryActivationStore.random`, `ProbeGate` | step 9 |
| Labelling / the judge | the rubric, the annotation sheet, `unblind` | steps 14–22 |

- [`sgas/README.md`](sgas/README.md) — what the pieces are and why, in one page
- [`docs/track-c-integration.md`](docs/track-c-integration.md) — every point in
  the project that uses them, with the exact call. Also lists the open gaps.
- [`docs/judge-rubric.md`](docs/judge-rubric.md) — for annotators, not programmers

```bash
python -m sgas.manifest sources     # the dataset registry, and why each is set that way
python -m sgas.manifest check FILE  # validate a manifest
python -m sgas.agreement kappa A.csv B.csv   # score two annotation sheets
```
