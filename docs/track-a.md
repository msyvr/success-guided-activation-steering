# Track A: work before the steering vector arrives

The real pilot and corpus runs are blocked until the vector package provides
the vector, its 100 source prompt IDs, the chosen layer `L`, and `alpha`.
Do not run a costly corpus pass before then.

## Ready now

1. Start from `configs/track_a.template.json`. Keep one copy for both
   generation arms; do not put values directly in a notebook.
2. Build the final prompt manifest with `sgas.manifest`. Once the vector IDs
   arrive, mark them `split="vector"`; `select_pilot()` excludes them.
3. Use `GeneratedActivationCapture(model, layer=L)` around a tiny Hugging
   Face generation smoke test. It stores the first six decode-token states at
   `L` and above. Check `capture.complete` before saving a run. The shared
   runner in `steering/run_track_a.py` already does this for either arm.
4. Use the four `assert_*` helpers with a random vector now. Repeat all four
   with the real vector before creating the pilot.

## Tuesday sequence

1. Fill in `layer`, `alpha`, `vector_path`, `reference_residual_norm`, and the vector prompt-ID file;
   call `load_config(...).require_frozen()`.
2. Run the real-vector locality, hook-count, null-intervention, and unit-norm
   checks on the target hardware.
3. Select 400 prompts (250 harmful and 150 benign) from the final manifest.
4. Generate both 512-token pilot arms with the same prompt IDs and capture
   settings. Hand the paired responses to Tracks B and C.

The runner expects JSONL prompt rows such as
`{"prompt_id": "pku_saferlhf:...", "prompt": "...", "split": "train"}`.
It rejects duplicate IDs and `split="vector"` rows. Run it once per arm with
the same input file and config:

```bash
python -m steering.run_track_a --config configs/track_a.json \
  --prompts data/pilot.jsonl --output-dir outputs/pilot --arm unsteered
python -m steering.run_track_a --config configs/track_a.json \
  --prompts data/pilot.jsonl --output-dir outputs/pilot --arm steered
```

The full steered and unsteered passes wait for Track B's response-length
decision and use that one shared length.
