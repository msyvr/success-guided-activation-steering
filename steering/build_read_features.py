"""Build the predictor read's feature arrays, and check what was found.

    python -m steering.build_read_features --list                      # where things are
    python -m steering.build_read_features --out CACHE_DIR             # A_peek, A_steer
    python -m steering.build_read_features --out CACHE_DIR --part prompt --prompt-source DIR
    python -m steering.build_read_features --out CACHE_DIR --part prompt-placeholder  # noise, until then

The three read points come from two places:

  A_peek, A_steer   rnar-sgas/track-a-full-pass: one .pt per prompt per arm,
                    `generated_states` [layers L.., 6 positions, d] and
                    `valid_generated_positions`. The runner skips the prompt
                    pass, so nothing below L is here.
  A_prompt          a prompt-pass cache: one .pt per prompt, `last_token` and
                    `mean_pool` [every layer, d]. Week 1's was never uploaded
                    to any rnar-sgas repo (checked 18 Oct), so `--part prompt`
                    takes whichever directory the team supplies, local or on
                    the Hub, and runs after the generated part.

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
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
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
    data = Path(path).read_bytes() if fs is None else fs.cat_file(path)
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def list_repos(manifest_path: Path) -> None:
    fs, ids = _fs(), {r.prompt_id for r in read_jsonl(manifest_path, PromptRecord)}
    for repo, rev in ((FULL_PASS_REPO, FULL_PASS_REVISION), (PROMPT_REPO, None)):
        print(f"\n{repo}@{rev or 'main'}")
        for d, files in sorted(pt_dirs(fs, repo, rev).items()):
            print(f"  {d}  {len(files):,} .pt, {len(index_by_id(files, ids)):,} named for manifest prompts")


def _vector(fs, config_path: Path) -> tuple[int, str, np.ndarray]:
    """v at L, from the revision the config names (it was later deleted from main)."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cell = config["cells"]["google/gemma-2-2b-it"]["diffmeans"]
    rev, repo_path = re.search(r"snapshots/([0-9a-f]+)/(.+)$", cell["vector_path"]).groups()
    where = f"{_root(PROMPT_REPO, rev)}/{repo_path}"
    return int(cell["layer"]), where, _load(fs, where).float().numpy().reshape(-1)


def _write_check(check_path: Path, part: str, check: dict) -> None:
    existing = json.loads(check_path.read_text(encoding="utf-8")) if check_path.exists() else {}
    existing[part] = check
    check_path.parent.mkdir(parents=True, exist_ok=True)
    check_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def build_generated(*, manifest_path: Path, split_path: Path, config_path: Path, out_dir: Path,
                    check_path: Path, workers: int = 16) -> dict[str, object]:
    """A_peek and A_steer: both arms of the full pass, train and val only."""
    records = {r.prompt_id: r for r in read_jsonl(manifest_path, PromptRecord)}
    split = read_split(split_path, manifest_path)
    wanted = {s: split.ids(s) for s in ("train", "val")}
    ids = sorted(wanted["train"] + wanted["val"])
    fs = _fs()

    full_dirs = pt_dirs(fs, FULL_PASS_REPO, FULL_PASS_REVISION)
    arm_dir = {arm: pick_dir(full_dirs, set(records), f"/{method}/") for arm, method in ARMS.items()}
    files = {arm: index_by_id(full_dirs[d], set(records)) for arm, d in arm_dir.items()}
    missing = {s: {arm: sorted(p for p in wanted[s] if p not in f) for arm, f in files.items()}
               for s in wanted}
    present = [p for p in ids if all(p in f for f in files.values())]
    print(f"{len(present):,} of {len(ids):,} train and val prompts are in both arms", flush=True)

    first = _load(fs, files["steered"][present[0]])
    gen_layers = [int(x) for x in first["layers"]]
    gen_shape = tuple(first["generated_states"].shape)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {arm: np.lib.format.open_memmap(out_dir / f"generated_{arm}.npy", mode="w+",
                                             dtype=np.float16, shape=(len(present), *gen_shape))
              for arm in ARMS}
    valid = {arm: np.zeros(len(present), dtype=np.int64) for arm in ARMS}
    problems: list[str] = []
    dtypes: Counter = Counter()

    def fetch(pid: str) -> dict:
        return {arm: _load(fs, files[arm][pid]) for arm in ARMS}

    with ThreadPoolExecutor(workers) as pool:
        for i, got in enumerate(pool.map(fetch, present)):
            for arm, g in got.items():
                states = g["generated_states"]
                if [int(x) for x in g["layers"]] != gen_layers or tuple(states.shape) != gen_shape:
                    problems.append(f"{present[i]}: {arm} layers {list(g['layers'])} "
                                    f"shape {tuple(states.shape)}")
                    continue
                arrays[arm][i] = states.float().numpy()
                valid[arm][i] = int(g["valid_generated_positions"])
                dtypes[f"{arm} {states.dtype}"] += 1
            if (i + 1) % 250 == 0:
                print(f"  {i + 1:,}/{len(present):,}", flush=True)
    for arm in ARMS:
        arrays[arm].flush()
        np.save(out_dir / f"valid_{arm}.npy", valid[arm])

    layer, where, v = _vector(fs, config_path)
    np.save(out_dir / f"direction_L{layer}.npy", v)
    (out_dir / "features.json").write_text(json.dumps({
        "ids": present, "gen_layers": gen_layers, "steering_layer": layer,
        "direction": f"direction_L{layer}.npy",
    }) + "\n", encoding="utf-8")

    check = {
        "source": f"{FULL_PASS_REPO}@{FULL_PASS_REVISION}",
        "directories": arm_dir,
        "fetched": "train and val only; test files were neither read nor saved",
        "requested": {s: len(x) for s, x in wanted.items()},
        "in_both_arms": len(present),
        "missing": {s: {k: len(x) for k, x in m.items()} for s, m in missing.items()},
        "missing_ids": missing,
        "generated_shape": list(gen_shape),
        "generated_layers": gen_layers,
        "dtypes": dict(dtypes),
        "shape_problems": problems,
        "shorter_than_6": {arm: int((x < gen_shape[1]).sum()) for arm, x in valid.items()},
        "no_generated_position": {arm: int((x == 0).sum()) for arm, x in valid.items()},
        "steering_vector": {"from": where, "layer": layer, "norm": float(np.linalg.norm(v)),
                            "d": int(v.size)},
        "by_source": dict(Counter(records[p].source for p in present)),
    }
    _write_check(check_path, "generated", check)
    print(json.dumps({k: x for k, x in check.items() if k != "missing_ids"}, indent=2))
    return check


def build_prompt(*, source: str, out_dir: Path, check_path: Path,
                 workers: int = 16) -> dict[str, object]:
    """A_prompt: last_token and mean_pool at every layer, for the ids build_generated kept.

    `source` is a directory of per-prompt .pt files, local or on the Hub
    (`datasets/<repo>[@rev]/<path>`), each holding `last_token` and
    `mean_pool` as [layers, d].
    """
    ids = json.loads((out_dir / "features.json").read_text(encoding="utf-8"))["ids"]
    if (Path(source) / "ids.json").exists():
        return _build_prompt_from_arrays(Path(source), out_dir, ids, check_path)
    fs = None if Path(source).is_dir() else _fs()
    paths = ([str(p) for p in Path(source).glob("*.pt")] if fs is None
             else [p for p in fs.find(source) if p.endswith(".pt")])
    files = index_by_id(paths, set(ids))
    missing = sorted(p for p in ids if p not in files)
    if missing:
        raise SystemExit(f"{len(missing)} of {len(ids)} prompts have no prompt-pass file, "
                         f"first {missing[0]}; the read needs every one")

    n_layers, d = _load(fs, files[ids[0]])["last_token"].shape
    arrays = {r: np.lib.format.open_memmap(out_dir / f"prompt_{r}.npy", mode="w+",
                                           dtype=np.float16, shape=(len(ids), n_layers, d))
              for r in ("last_token", "mean_pool")}
    problems: list[str] = []
    dtypes: Counter = Counter()
    with ThreadPoolExecutor(workers) as pool:
        for i, got in enumerate(pool.map(lambda pid: _load(fs, files[pid]), ids)):
            for r, a in arrays.items():
                if tuple(got[r].shape) != (n_layers, d):
                    problems.append(f"{ids[i]}: {r} shape {tuple(got[r].shape)}")
                    continue
                a[i] = got[r].float().numpy()
                dtypes[f"{r} {got[r].dtype}"] += 1
    for a in arrays.values():
        a.flush()
    meta_path = out_dir / "features.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["prompt"] = source
    meta_path.write_text(json.dumps(meta) + "\n", encoding="utf-8")
    check = {"source": source, "prompts": len(ids), "prompt_shape": [int(n_layers), int(d)],
             "dtypes": dict(dtypes), "shape_problems": problems}
    _write_check(check_path, "prompt", check)
    print(json.dumps(check, indent=2))
    return check


def _build_prompt_from_arrays(source: Path, out_dir: Path, ids: list[str],
                              check_path: Path) -> dict[str, object]:
    """The prompt pass's own format (steering/run_prompt_pass.py): arrays plus ids.json.

    Only the rows for `ids` -- train and val -- are copied into the read's cache.
    """
    src_ids = json.loads((source / "ids.json").read_text(encoding="utf-8"))
    meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    done = np.load(source / "done.npy")
    if not meta.get("complete") or not done.all():
        raise SystemExit(f"{source} is an incomplete prompt pass")
    row = {pid: i for i, pid in enumerate(src_ids)}
    missing = [p for p in ids if p not in row]
    if missing:
        raise SystemExit(f"{len(missing)} prompts are not in the prompt pass, first {missing[0]}")
    take = np.array([row[p] for p in ids])
    shapes, finite = {}, True
    for r in ("last_token", "mean_pool"):
        src = np.load(source / f"{r}.npy", mmap_mode="r")
        dst = np.lib.format.open_memmap(out_dir / f"prompt_{r}.npy", mode="w+", dtype=np.float16,
                                        shape=(len(ids), *src.shape[1:]))
        for i in range(0, len(ids), 256):
            dst[i:i + 256] = src[take[i:i + 256]]
            finite &= bool(np.isfinite(np.asarray(dst[i:i + 256], dtype=np.float32)).all())
        dst.flush()
        shapes[r] = list(src.shape[1:])
    features_meta = json.loads((out_dir / "features.json").read_text(encoding="utf-8"))
    features_meta["prompt"] = f"{source} (prompt pass {meta['script_commit'][:12]}, {meta['device']})"
    (out_dir / "features.json").write_text(json.dumps(features_meta) + "\n", encoding="utf-8")
    check = {
        "source": "rnar-sgas/activations gemma-2-2b-it/prompt-states",
        "prompt_pass": {k: meta[k] for k in ("model_revision", "dtype", "device", "manifest_version",
                                             "code_commit", "script_commit", "script_sha256",
                                             "n_prompts", "finished")},
        "copied": f"{len(ids)} train and val rows of {len(src_ids)}",
        "prompt_shape": shapes, "all_finite": finite,
    }
    _write_check(check_path, "prompt", check)
    print(json.dumps(check, indent=2))
    return check


PLACEHOLDER_NOTE = ("PLACEHOLDER: A_prompt is seeded noise until the prompt-pass cache is found; "
                    "no A_prompt number from these features means anything")


def build_prompt_placeholder(*, out_dir: Path, n_layers: int = 26, seed: int = 0) -> None:
    """Noise in A_prompt's place, so the read runs end to end before the cache is found.

    features.json records it, run_read copies the warning into every result,
    and `--part prompt` overwrites both arrays and clears it.
    """
    meta_path = out_dir / "features.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    d = np.load(out_dir / "generated_steered.npy", mmap_mode="r").shape[-1]
    rng = np.random.default_rng(seed)
    for r in ("last_token", "mean_pool"):
        a = np.lib.format.open_memmap(out_dir / f"prompt_{r}.npy", mode="w+", dtype=np.float16,
                                      shape=(len(meta["ids"]), n_layers, d))
        for i in range(0, len(meta["ids"]), 256):
            a[i:i + 256] = rng.standard_normal((len(a[i:i + 256]), n_layers, d), dtype=np.float32)
        a.flush()
    meta["prompt"] = PLACEHOLDER_NOTE
    meta_path.write_text(json.dumps(meta) + "\n", encoding="utf-8")
    print(PLACEHOLDER_NOTE)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="print each repo's .pt directories and stop")
    parser.add_argument("--part", choices=("generated", "prompt", "prompt-placeholder"),
                        default="generated")
    parser.add_argument("--prompt-source", help="directory of prompt-pass .pt files, local or "
                                                "datasets/<repo>[@rev]/<path>")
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
    if args.part == "generated":
        build_generated(manifest_path=args.manifest, split_path=args.split, config_path=args.config,
                        out_dir=args.out, check_path=args.check, workers=args.workers)
    elif args.part == "prompt-placeholder":
        build_prompt_placeholder(out_dir=args.out)
    else:
        if not args.prompt_source:
            parser.error("--part prompt needs --prompt-source")
        build_prompt(source=args.prompt_source, out_dir=args.out, check_path=args.check,
                     workers=args.workers)


if __name__ == "__main__":
    main()
