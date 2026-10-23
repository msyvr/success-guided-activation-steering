"""The prompt pass: A_prompt's states, from one forward pass per prompt and no generation.

    python -m steering.run_prompt_pass --out DIR            # resumable
    python -m steering.run_prompt_pass --out DIR --upload   # once complete

Week 1's prompt-position cache was never uploaded and nobody has it for the
current corpus, and the full passes skip the prompt pass (they cache layers
10 to 25 at generated tokens, which is A_peek and A_steer). This rebuilds it:

  - every non-vector manifest prompt, text from
    sgas.manifest.materialise_prompt_rows;
  - Gemma-2-2b-it in float16;
  - formatted by steering.run_track_a._format_batch, the full passes' own
    chat template call, so the final prompt token is the position the
    steering vector was built at;
  - get_hidden_states from notebooks/01_unsteered_pipeline.ipynb: hidden
    states 1..26 (the block outputs, the hook site), the final prompt token
    and the mean over prompt tokens, at every layer, for the depth curve.

One prompt per forward pass, so there is no padding and each prompt's
states do not depend on its batch-mates.

Writes to DIR: last_token.npy and mean_pool.npy [prompts, 26, 2304] float16
(about 1.6 GB together), num_prompt_tokens.npy, ids.json (the row order),
done.npy (which rows are written, for resuming) and meta.json (model
revision, dtype, manifest version, code commit). --upload sends DIR to
rnar-sgas/activations under gemma-2-2b-it/prompt-states/.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas.manifest import materialise_prompt_rows
from sgas.schemas import PromptRecord, read_jsonl

MODEL_ID = "google/gemma-2-2b-it"
REPO = "rnar-sgas/activations"
PATH_IN_REPO = "gemma-2-2b-it/prompt-states"
READOUTS = ("last_token", "mean_pool")


def manifest_version(path: Path) -> str:
    """The config's manifest_version: sha256 of the file with LF line endings.

    A Windows checkout may hold the file with CRLF; the version is of the
    committed bytes.
    """
    return "sha256:" + hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "steering", "sgas"],
                           capture_output=True, text=True, check=True).stdout.strip()
    return out.stdout.strip() + ("-dirty" if dirty else "")


def hidden_states(model, inputs) -> tuple[np.ndarray, np.ndarray, int]:
    """get_hidden_states from notebooks/01_unsteered_pipeline.ipynb, on prepared inputs."""
    import torch

    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True, use_cache=False)
    layers = outputs.hidden_states[1:]          # [0] is the embedding output
    mask = inputs["attention_mask"][0].bool()
    last_position = int(mask.sum().item()) - 1
    last = torch.stack([layer[0][last_position].float() for layer in layers])
    mean = torch.stack([layer[0][mask].float().mean(dim=0) for layer in layers])
    return last.cpu().numpy(), mean.cpu().numpy(), int(mask.sum().item())


def script_sha256() -> str:
    """This file's hash, with LF line endings, so a copy pasted into a notebook can be checked."""
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run(*, manifest_path: Path, config_path: Path, out_dir: Path, device: str,
        limit: int | None = None, script_commit: str | None = None) -> None:
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from steering.run_track_a import _format_batch

    records = [r for r in read_jsonl(manifest_path, PromptRecord) if r.split != "vector"]
    version = manifest_version(manifest_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = config["cells"][MODEL_ID]["none"]["manifest_version"]
    if version != expected:
        raise SystemExit(f"manifest is {version}, the full passes used {expected}")
    ids = [r.prompt_id for r in records]

    out_dir.mkdir(parents=True, exist_ok=True)
    ids_path = out_dir / "ids.json"
    if ids_path.exists():
        if json.loads(ids_path.read_text(encoding="utf-8")) != ids:
            raise SystemExit(f"{out_dir} holds a different prompt list; use a new directory")
        mode = "r+"
    else:
        ids_path.write_text(json.dumps(ids) + "\n", encoding="utf-8")
        mode = "w+"

    revision = HfApi().model_info(MODEL_ID).sha
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision, dtype=torch.float16).to(device).eval()
    n_layers, d = model.config.num_hidden_layers, model.config.hidden_size

    arrays = {r: np.lib.format.open_memmap(out_dir / f"{r}.npy", mode=mode, dtype=np.float16,
                                           shape=(len(ids), n_layers, d)) for r in READOUTS}
    done_path, tokens_path = out_dir / "done.npy", out_dir / "num_prompt_tokens.npy"
    done = np.load(done_path) if mode == "r+" else np.zeros(len(ids), dtype=bool)
    n_tokens = np.load(tokens_path) if mode == "r+" else np.zeros(len(ids), dtype=np.int64)

    todo = [i for i in range(len(ids)) if not done[i]][:limit]
    print(f"{int(done.sum()):,} of {len(ids):,} done; running {len(todo):,} on {device}", flush=True)
    text = {row["prompt_id"]: str(row["prompt"])
            for row in materialise_prompt_rows([records[i] for i in todo])}

    started = time.time()
    for n, i in enumerate(todo, start=1):
        inputs = {k: v.to(device) for k, v in _format_batch(tokenizer, [text[ids[i]]]).items()}
        last, mean, n_tokens[i] = hidden_states(model, inputs)
        if not (np.isfinite(last).all() and np.isfinite(mean).all()):
            raise SystemExit(f"{ids[i]}: non-finite states in float16")
        arrays["last_token"][i], arrays["mean_pool"][i] = last, mean
        done[i] = True
        if n % 100 == 0 or n == len(todo):
            for a in arrays.values():
                a.flush()
            np.save(done_path, done)
            np.save(tokens_path, n_tokens)
            rate = (time.time() - started) / n
            print(f"  {int(done.sum()):,}/{len(ids):,}  {rate:.2f}s per prompt, "
                  f"{rate * (len(todo) - n) / 60:.0f} min left", flush=True)

    meta = {
        "what": "A_prompt states: final prompt token and mean over prompt tokens, every layer",
        "model_id": MODEL_ID, "model_revision": revision,
        "dtype": "float16", "device": device,
        "layers": f"hidden_states[1:], {n_layers} block outputs (model.model.layers[i] output)",
        "readouts": {"last_token": "final prompt token, the last position of the chat template",
                     "mean_pool": "mean over every prompt token"},
        "formatting": "steering.run_track_a._format_batch, one prompt per pass, no padding",
        "method": "get_hidden_states, notebooks/01_unsteered_pipeline.ipynb",
        "prompts": "every non-vector manifest prompt, text from sgas.manifest.materialise_prompt_rows",
        "n_prompts": len(ids), "complete": bool(done.all()),
        "manifest_version": version,
        "code_commit": _commit(),
        "script_commit": script_commit or "the code_commit",
        "script_sha256": script_sha256(),
        "run_by": getpass.getuser(),
        "finished": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


def upload(out_dir: Path) -> None:
    from huggingface_hub import HfApi

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    if not meta["complete"] or not np.load(out_dir / "done.npy").all():
        raise SystemExit("the pass is not complete; finish it before uploading")
    commit = HfApi().upload_folder(
        repo_id=REPO, repo_type="dataset", folder_path=str(out_dir), path_in_repo=PATH_IN_REPO,
        allow_patterns=["*.npy", "*.json"],
        commit_message=f"Gemma prompt-pass states, all 26 layers, {meta['n_prompts']} prompts "
                       f"(manifest {meta['manifest_version'][:19]}, code {meta['code_commit'][:12]})",
    )
    print(commit)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("configs/track_a.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None, help="run only this many, for timing")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--script-commit", default=None,
                        help="the commit that holds this script, when it runs from a pasted copy")
    args = parser.parse_args(argv)
    if args.upload:
        upload(args.out)
    else:
        run(manifest_path=args.manifest, config_path=args.config, out_dir=args.out,
            device=args.device, limit=args.limit, script_commit=args.script_commit)


if __name__ == "__main__":
    main()
