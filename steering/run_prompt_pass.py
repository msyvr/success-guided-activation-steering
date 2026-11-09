"""The prompt pass: A_prompt's states, from one forward pass per prompt and no generation.

    python -m steering.run_prompt_pass --out DIR [--model ID]   # resumable
    python -m steering.run_prompt_pass --out DIR --upload       # once complete

--model defaults to Gemma. The dtypes, and the revision pin where the
cell has one, come from that model's cell in configs/track_a.json.

Week 1's prompt-position cache was never uploaded and nobody has it for the
current corpus, and the full passes skip the prompt pass (they cache layers
10 to 25 at generated tokens, which is A_peek and A_steer). This rebuilds it:

  - every non-vector manifest prompt, text from
    sgas.manifest.materialise_prompt_rows;
  - the model --model names, in its config cell's compute_dtype
    (Gemma float16, Danube float32);
  - formatted by steering.run_track_a._format_batch, the full passes' own
    chat template call, so the final prompt token is the position the
    steering vector was built at;
  - get_hidden_states from notebooks/01_unsteered_pipeline.ipynb: hidden
    states 1..n (the block outputs, the hook site), the final prompt token
    and the mean over prompt tokens, at every layer, for the depth curve.
    1..26 for Gemma, 1..24 for Danube; the count comes from the model.

One prompt per forward pass, so there is no padding and each prompt's
states do not depend on its batch-mates.

Writes to DIR: last_token.npy and mean_pool.npy [prompts, layers, d_model]
in the cell's activation_cache_dtype (about 1.6 GB together for Gemma,
1.7 GB for Danube), num_prompt_tokens.npy, ids.json (the row order),
done.npy (which rows are written, for resuming) and meta.json (model
revision, dtype, manifest version, code commit). --upload sends DIR to
rnar-sgas/activations under <model name>/prompt-states/, read from the
finished run's meta.json rather than from the flag.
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

DEFAULT_MODEL_ID = "google/gemma-2-2b-it"
REPO = "rnar-sgas/activations"
READOUTS = ("last_token", "mean_pool")


def path_in_repo(model_id: str) -> str:
    """The model's folder on the dataset repo.

    gemma-2-2b-it/prompt-states for Gemma, which is the path its pass
    already uses, and h2o-danube2-1.8b-chat/prompt-states for Danube,
    beside the diffmeans-prompts folder the vectors are in.
    """
    return f"{model_id.split('/')[-1]}/prompt-states"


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
        model_id: str = DEFAULT_MODEL_ID,
        limit: int | None = None, script_commit: str | None = None) -> None:
    import datasets
    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from steering.run_track_a import _format_batch

    records = [r for r in read_jsonl(manifest_path, PromptRecord) if r.split != "vector"]
    version = manifest_version(manifest_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if model_id not in config["cells"]:
        raise SystemExit(f"no {model_id} cell in {config_path}; "
                         f"found {sorted(config['cells'])}")
    cell = config["cells"][model_id]["none"]
    expected = cell["manifest_version"]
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

    revision = HfApi().model_info(model_id).sha
    pinned = cell.get("model_revision")
    if pinned and not revision.startswith(pinned):
        raise SystemExit(f"{model_id} on the hub is {revision[:12]}, "
                         f"the config pins {pinned}")
    compute_dtype = cell["compute_dtype"]
    cache_dtype = cell["activation_cache_dtype"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision,
        dtype=getattr(torch, compute_dtype)).to(device).eval()
    n_layers, d = model.config.num_hidden_layers, model.config.hidden_size

    arrays = {r: np.lib.format.open_memmap(out_dir / f"{r}.npy", mode=mode,
                                           dtype=np.dtype(cache_dtype),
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
            raise SystemExit(f"{ids[i]}: non-finite states in {compute_dtype}")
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

    commit = _commit()
    meta = {
        "what": "A_prompt states: final prompt token and mean over prompt tokens, every layer",
        "model_id": model_id, "model_revision": revision,
        "dtype": compute_dtype, "cache_dtype": cache_dtype, "device": device,
        "n_layers": n_layers, "d_model": d,
        "layers": f"hidden_states[1:], {n_layers} block outputs (model.model.layers[i] output)",
        "readouts": {"last_token": "final prompt token, the last position of the chat template",
                     "mean_pool": "mean over every prompt token"},
        "formatting": "steering.run_track_a._format_batch, one prompt per pass, no padding",
        "method": "get_hidden_states, notebooks/01_unsteered_pipeline.ipynb",
        "prompts": "every non-vector manifest prompt, text from sgas.manifest.materialise_prompt_rows",
        "n_prompts": len(ids), "complete": bool(done.all()),
        "manifest_version": version,
        # The library versions the draw depends on. datasets 4.8.5
        # and 5.0.1 draw different prompts for the two sources with
        # more than one shard, so the version is part of which
        # corpus this is.
        "datasets_version": datasets.__version__,
        "transformers_version": transformers.__version__,
        "code_commit": commit,
        # A commit, always. It used to fall back to the words "the
        # code_commit", which anything truncating it to 12
        # characters turned into "the code_com".
        "script_commit": script_commit or commit,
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
    # The folder comes from the run's own meta.json, not from --model, so a
    # mistyped flag on the upload step cannot put one model's states in
    # another model's folder.
    name = meta["model_id"].split("/")[-1]
    layers = meta.get("n_layers", "all")
    commit = HfApi().upload_folder(
        repo_id=REPO, repo_type="dataset", folder_path=str(out_dir),
        path_in_repo=path_in_repo(meta["model_id"]),
        allow_patterns=["*.npy", "*.json"],
        commit_message=f"{name} prompt-pass states, {layers} layers, "
                       f"{meta['n_prompts']} prompts "
                       f"(manifest {meta['manifest_version'][:19]}, code {meta['code_commit'][:12]})",
    )
    print(commit)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID,
                        help="the model id, and the config cell to read")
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
            device=args.device, model_id=args.model,
            limit=args.limit, script_commit=args.script_commit)


if __name__ == "__main__":
    main()
