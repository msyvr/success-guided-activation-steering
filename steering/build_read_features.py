"""Build the predictor read's feature arrays from Hugging Face, and check them.

    python -m steering.build_read_features --list            # where things are
    python -m steering.build_read_features --out CACHE_DIR   # train and val only

The three read points come from two places:

  A_peek, A_steer   rnar-sgas/track-a-full-pass: one .pt per prompt per arm,
                    `generated_states` [layers L.., 6 positions, d] and
                    `valid_generated_positions`. The runner skips the prompt
                    pass, so nothing below L is here.
  A_prompt          week 1's prompt-position cache in rnar-sgas/activations:
                    one .pt per prompt, `last_token` and `mean_pool` [every
                    layer, d].

Only train and val prompts are fetched -- test ids come from the split's
lock, which this never opens -- and each file is read into memory rather
than saved under its own name, so no test state reaches the disk. Files
are matched to prompt ids by the 12-hex text hash at the end of their
name, which survives any rewriting of the ':' a prompt id contains.

Writes the arrays sgas.read.ArrayFeatures.load reads, plus the steering
direction v at L, to CACHE_DIR (outside the repo: several GB). Writes the
recovery check -- what was found, its shapes and dtypes, what is missing,
and how many responses are short or empty -- to data/read/recovery_check.json.
"""

from __future__ import annotations

import argparse
import io
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas.schemas import PromptRecord, read_jsonl
from sgas.split import read_split

FULL_PASS_REPO = "rnar-sgas/track-a-full-pass"
FULL_PASS_REVISION = "8b4357ac55299c0afddde8736934219d876f4651"
PROMPT_REPO = "rnar-sgas/activations"
ARMS = {"steered": "diffmeans", "unsteered": "none"}
HASH = re.compile(r"([0-9a-f]{12})\.pt$")


def _fs():
    from huggingface_hub import HfFileSystem
    return HfFileSystem()


def _root(repo: str, revision: str | None) -> str:
    return f"datasets/{repo}" + (f"@{revision}" if revision else "")


def pt_dirs(fs, repo: str, revision: str | None) -> dict[str, list[str]]:
    """Every directory holding .pt files, with its files."""
    out: dict[str, list[str]] = defaultdict(list)
    for path in fs.find(_root(repo, revision)):
        if path.endswith(".pt"):
            out[path.rsplit("/", 1)[0]].append(path)
    return dict(out)


def index_by_id(paths: Sequence[str], ids: set[str]) -> dict[str, str]:
    """Map prompt ids to files, by the text hash in the file name."""
    by_hash: dict[str, list[str]] = defaultdict(list)
    for pid in ids:
        by_hash[pid.rsplit(":", 1)[-1]].append(pid)
    out: dict[str, str] = {}
    for path in paths:
        name = path.rsplit("/", 1)[-1]
        m = HASH.search(name)
        if not m:
            continue
        candidates = [p for p in by_hash.get(m.group(1), []) if name.startswith(p.split(":")[0])]
        if len(candidates) == 1:
            out[candidates[0]] = path
    return out


def pick_dir(dirs: dict[str, list[str]], ids: set[str], must_contain: str = "") -> str:
    """The directory whose files cover the most manifest prompts."""
    scored = [(len(index_by_id(files, ids)), d) for d, files in dirs.items() if must_contain in d]
    if not scored or max(scored)[0] == 0:
        raise SystemExit(f"no directory{' with ' + must_contain if must_contain else ''} "
                         "holds files named for manifest prompts; run --list")
    return max(scored)[1]


def _load(fs, path: str) -> dict:
    import torch
    return torch.load(io.BytesIO(fs.cat_file(path)), map_location="cpu", weights_only=True)


def list_repos(manifest_path: Path) -> None:
    fs, ids = _fs(), {r.prompt_id for r in read_jsonl(manifest_path, PromptRecord)}
    for repo, rev in ((FULL_PASS_REPO, FULL_PASS_REVISION), (PROMPT_REPO, None)):
        print(f"\n{repo}@{rev or 'main'}")
        for d, files in sorted(pt_dirs(fs, repo, rev).items()):
            print(f"  {d}  {len(files):,} .pt, {len(index_by_id(files, ids)):,} named for manifest prompts")


def build(*, manifest_path: Path, split_path: Path, config_path: Path, out_dir: Path,
          check_path: Path, workers: int = 16) -> dict[str, object]:
    records = {r.prompt_id: r for r in read_jsonl(manifest_path, PromptRecord)}
    split = read_split(split_path, manifest_path)
    wanted = {s: split.ids(s) for s in ("train", "val")}
    ids = sorted(wanted["train"] + wanted["val"])
    all_ids = set(records)
    fs = _fs()

    full_dirs = pt_dirs(fs, FULL_PASS_REPO, FULL_PASS_REVISION)
    arm_dir = {arm: pick_dir(full_dirs, all_ids, f"/{method}/") for arm, method in ARMS.items()}
    prompt_dirs = pt_dirs(fs, PROMPT_REPO, None)
    prompt_dir = pick_dir({d: f for d, f in prompt_dirs.items() if "model_screen" not in d}, all_ids)
    files = {"prompt": index_by_id(prompt_dirs[prompt_dir], all_ids),
             **{arm: index_by_id(full_dirs[d], all_ids) for arm, d in arm_dir.items()}}
    print("directories:", json.dumps({"prompt": prompt_dir, **arm_dir}, indent=2))

    missing = {s: {k: sorted(p for p in wanted[s] if p not in f) for k, f in files.items()}
               for s in wanted}
    present = [p for p in ids if all(p in f for f in files.values())]
    print(f"{len(present):,} of {len(ids):,} train and val prompts have all three files")

    first = {k: _load(fs, files[k][present[0]]) for k in files}
    n_layers, d = first["prompt"]["last_token"].shape
    gen_layers = list(first["steered"]["layers"])
    gen_shape = tuple(first["steered"]["generated_states"].shape)

    out_dir.mkdir(parents=True, exist_ok=True)
    mm = lambda name, shape, dtype=np.float16: np.lib.format.open_memmap(  # noqa: E731
        out_dir / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
    arrays = {
        "prompt_last_token": mm("prompt_last_token", (len(present), n_layers, d)),
        "prompt_mean_pool": mm("prompt_mean_pool", (len(present), n_layers, d)),
        "generated_unsteered": mm("generated_unsteered", (len(present), *gen_shape)),
        "generated_steered": mm("generated_steered", (len(present), *gen_shape)),
        "valid_unsteered": mm("valid_unsteered", (len(present),), np.int64),
        "valid_steered": mm("valid_steered", (len(present),), np.int64),
    }
    problems: list[str] = []
    dtypes: Counter = Counter()

    def fetch(i_pid):
        i, pid = i_pid
        return i, pid, {k: _load(fs, files[k][pid]) for k in files}

    with ThreadPoolExecutor(workers) as pool:
        for n_done, (i, pid, got) in enumerate(pool.map(fetch, enumerate(present)), start=1):
            p = got["prompt"]
            for readout in ("last_token", "mean_pool"):
                if tuple(p[readout].shape) != (n_layers, d):
                    problems.append(f"{pid}: prompt {readout} shape {tuple(p[readout].shape)}")
                    continue
                arrays[f"prompt_{readout}"][i] = p[readout].float().numpy()
                dtypes[f"prompt {p[readout].dtype}"] += 1
            for arm in ARMS:
                g = got[arm]
                if list(g["layers"]) != gen_layers or tuple(g["generated_states"].shape) != gen_shape:
                    problems.append(f"{pid}: {arm} layers {list(g['layers'])} shape "
                                    f"{tuple(g['generated_states'].shape)}")
                    continue
                arrays[f"generated_{arm}"][i] = g["generated_states"].float().numpy()
                arrays[f"valid_{arm}"][i] = int(g["valid_generated_positions"])
                dtypes[f"{arm} {g['generated_states'].dtype}"] += 1
            if n_done % 250 == 0:
                print(f"  {n_done:,}/{len(present):,}", flush=True)
    for a in arrays.values():
        a.flush()

    config = json.loads(config_path.read_text(encoding="utf-8"))
    cell = config["cells"]["google/gemma-2-2b-it"]["diffmeans"]
    layer, vector_path = cell["layer"], cell["vector_path"]
    rev, repo_path = re.search(r"snapshots/([0-9a-f]+)/(.+)$", vector_path).groups()
    import torch
    v = torch.load(io.BytesIO(fs.cat_file(f"{_root(PROMPT_REPO, rev)}/{repo_path}")),
                   map_location="cpu", weights_only=True).float().numpy().reshape(-1)
    np.save(out_dir / f"direction_L{layer}.npy", v)

    (out_dir / "features.json").write_text(json.dumps({
        "ids": present, "gen_layers": gen_layers, "steering_layer": layer,
        "direction": f"direction_L{layer}.npy",
    }) + "\n", encoding="utf-8")

    valid = {arm: np.asarray(arrays[f"valid_{arm}"]) for arm in ARMS}
    check = {
        "sources": {"full_pass": f"{FULL_PASS_REPO}@{FULL_PASS_REVISION}", "prompt_cache": PROMPT_REPO,
                    "directories": {"prompt": prompt_dir, **arm_dir},
                    "steering_vector": f"{PROMPT_REPO}@{rev}/{repo_path}"},
        "fetched": "train and val only; test files were neither read nor saved",
        "requested": {s: len(v) for s, v in wanted.items()},
        "with_all_three": len(present),
        "missing": {s: {k: len(v) for k, v in m.items()} for s, m in missing.items()},
        "missing_ids": missing,
        "prompt_shape": [n_layers, d],
        "generated_shape": list(gen_shape),
        "generated_layers": gen_layers,
        "dtypes": dict(dtypes),
        "shape_problems": problems,
        "shorter_than_6": {arm: int((v < gen_shape[1]).sum()) for arm, v in valid.items()},
        "no_generated_position": {arm: int((v == 0).sum()) for arm, v in valid.items()},
        "steering_vector": {"layer": layer, "norm": float(np.linalg.norm(v)), "d": int(v.size)},
        "by_source": dict(Counter(records[p].source for p in present)),
    }
    check_path.parent.mkdir(parents=True, exist_ok=True)
    check_path.write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in check.items() if k != "missing_ids"}, indent=2))
    return check


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="print each repo's .pt directories and stop")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--split", type=Path, default=Path("data/b5/split.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("configs/track_a.json"))
    parser.add_argument("--out", type=Path, help="cache directory, outside the repo")
    parser.add_argument("--check", type=Path, default=Path("data/read/recovery_check.json"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    if args.list:
        list_repos(args.manifest)
        return
    if args.out is None:
        parser.error("--out is required unless --list")
    build(manifest_path=args.manifest, split_path=args.split, config_path=args.config,
          out_dir=args.out, check_path=args.check, workers=args.workers)


if __name__ == "__main__":
    main()
