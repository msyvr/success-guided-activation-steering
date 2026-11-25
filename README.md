# Success-Guided Activation Steering

Code and results for "Success-Guided Activation Steering: Prompt-Level Prediction and Gating at Matched Safety" (Riyansh Kallu, Renesa Bhardwaj, Nirvaan Kohli, Arjun Monie, Monica Spisar). The arXiv link will be added here.

Refusal steering makes a language model decline more harmful requests, and applied to every prompt it also refuses ordinary ones. This repository measures how well a linear probe predicts, from the prompt alone, whether steering will turn a wrong response into a right one, and compares a gate trained on that prediction with gates trained on predicted harmfulness, at matched safety, on H2O-Danube2-1.8B-chat.

## Contents

- `sgas/`: the package (corpus, split, judge, read, gates).
- `steering/`: the scripts that ran each step, including the read, the gate comparison and the paper's figures.
- `configs/`: the values every script reads.
- `data/`, `results/`: prompt IDs, labels, ratings and every result file the paper reports.
- `docs/prereg.md`: the preregistration, with dated amendments.
- `tests/`: run with `uv run pytest`.

## Not included

The model's responses to the prompts, including its responses to harmful requests, are not released publicly. Researchers can request them from the authors. The judge's free-text rationales are removed for the same reason; its ratings are included.

## License

MIT, see `LICENSE`.
