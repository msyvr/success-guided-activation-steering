"""Build the predictor read's feature arrays, and check what was found.

    python -m steering.build_read_features --list                      # where things are
    python -m steering.build_read_features --out CACHE_DIR             # A_peek, A_steer
    python -m steering.build_read_features --out CACHE_DIR --part prompt --prompt-source DIR
    python -m steering.build_read_features --out CACHE_DIR --part prompt-placeholder  # noise, until then

    # Danube's dry run: noise at Danube's shape for A_peek and A_steer, then its real prompt pass
    python -m steering.build_read_features --out CACHE_DIR --part generated-placeholder \
        --model-id h2oai/h2o-danube2-1.8b-chat --steering-layer 10 \
        --vector datasets/rnar-sgas/activations/h2o-danube2-1.8b-chat/diffmeans-prompts/final_steering_vector_layer10.pt
    python -m steering.build_read_features --out CACHE_DIR --part prompt --prompt-source DIR \
        --model-id h2oai/h2o-danube2-1.8b-chat

    # the test read's features: a second cache, adding test, eval-only and MMLU (opens the lock)
    python -m steering.build_read_features --part eval --base CACHE_DIR --out EVAL_CACHE_DIR \
        --prompt-source DIR --mmlu-states MMLU_STATES_DIR --model-id h2oai/h2o-danube2-1.8b-chat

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

Every part but `eval` fetches train and val prompts only -- test ids come
from the split's lock, which they never open -- and each file is read into
memory rather than saved under its own name, so no test state reaches the
train and val cache. `--part eval` is the exception, run once, just before
the test read: it opens the lock (logged) and writes a separate cache. Files
are matched to prompt ids by the 12-hex text hash at the end of their
name, which survives any rewriting of the ':' a prompt id contains.

Writes the arrays sgas.read.ArrayFeatures.load reads, plus the steering
direction v at L, to CACHE_DIR (outside the repo: several GB). Writes the
recovery check -- what was found, its shapes and dtypes, what is missing,
and how many responses are short or empty -- to data/read/recovery_check.json.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np

from sgas.read import EVAL_ONLY_SOURCES, PROMPT_READOUTS, ArrayFeatures
from sgas.schemas import GEMMA, MODEL_SHAPES, PromptRecord, read_jsonl
from sgas.split import DEFAULT_LOG, read_split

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


def _bytes(fs, path: str) -> bytes:
    return Path(path).read_bytes() if fs is None else fs.cat_file(path)


def _torch_load(data: bytes):
    import torch
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def _load(fs, path: str) -> dict:
    return _torch_load(_bytes(fs, path))


def _cell_vector_location(cell: dict) -> str:
    """Where a config cell's v lives, as a datasets/<repo>@<rev>/<path> on the Hub.

    Two forms are in use. Gemma's cell holds the local Hub-cache path it was
    downloaded to, which names the revision in its snapshots/<rev>/ folder.
    Danube's (written by the selection, PR 66) holds `<repo>:<path>`, with
    the revision in `vector_source_revision` beside it.
    """
    ref = str(cell["vector_path"])
    snapshot = re.search(r"snapshots/([0-9a-f]+)/(.+)$", ref)
    if snapshot:
        rev, repo_path = snapshot.groups()
        return f"{_root(PROMPT_REPO, rev)}/{repo_path}"
    repo, sep, repo_path = ref.partition(":")
    if not sep or not repo or not repo_path:
        raise SystemExit(f"can't read the config cell's vector_path {ref!r}: expected a Hub-cache "
                         "path with snapshots/<rev>/, or <repo>:<path>")
    return f"{_root(repo, cell.get('vector_source_revision'))}/{repo_path}"


def list_repos(manifest_path: Path) -> None:
    fs, ids = _fs(), {r.prompt_id for r in read_jsonl(manifest_path, PromptRecord)}
    for repo, rev in ((FULL_PASS_REPO, FULL_PASS_REVISION), (PROMPT_REPO, None)):
        print(f"\n{repo}@{rev or 'main'}")
        for d, files in sorted(pt_dirs(fs, repo, rev).items()):
            print(f"  {d}  {len(files):,} .pt, {len(index_by_id(files, ids)):,} named for manifest prompts")


def _vector(fs, config_path: Path, *, model_id: str = GEMMA, vector: str | None = None,
            layer: int | None = None) -> tuple[int, str, np.ndarray]:
    """v at L: from the model's config cell, or from --vector at --steering-layer.

    The cell names v by the revision it was uploaded at (Gemma's was later
    deleted from main). A model whose layer and alpha are not selected yet
    has no v in its cell, so the dry run passes a stand-in instead: a local
    file or a datasets/<repo>[@rev]/<path> on the Hub. When the cell records
    `vector_sha256`, the bytes fetched must match it.
    """
    if vector is not None:
        if layer is None:
            raise SystemExit("--vector needs --steering-layer, the layer that vector was built at")
        source = None if Path(vector).is_file() else fs
        return int(layer), vector, _load(source, vector).float().numpy().reshape(-1)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cell = config["cells"][model_id]["diffmeans"]
    if not cell.get("vector_path") or cell.get("layer") is None:
        raise SystemExit(f"{model_id}'s config cell has no selected layer and vector yet; "
                         "pass --vector and --steering-layer (the dry run's stand-in is layer 10)")
    where = _cell_vector_location(cell)
    data = _bytes(fs, where)
    expected = cell.get("vector_sha256")
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise SystemExit(f"the vector at {where} doesn't match the config cell's vector_sha256 "
                         f"{expected}")
    return int(cell["layer"]), where, _torch_load(data).float().numpy().reshape(-1)


def _shape(model_id: str):
    if model_id not in MODEL_SHAPES:
        raise SystemExit(f"no shape recorded for {model_id}; add it to sgas.schemas.MODEL_SHAPES")
    return MODEL_SHAPES[model_id]


def _write_check(check_path: Path, part: str, check: dict) -> None:
    existing = json.loads(check_path.read_text(encoding="utf-8")) if check_path.exists() else {}
    existing[part] = check
    check_path.parent.mkdir(parents=True, exist_ok=True)
    check_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def build_generated(*, manifest_path: Path, split_path: Path, config_path: Path, out_dir: Path,
                    check_path: Path, workers: int = 16, model_id: str = GEMMA,
                    full_pass_repo: str = FULL_PASS_REPO,
                    full_pass_revision: str | None = FULL_PASS_REVISION,
                    vector: str | None = None, steering_layer: int | None = None,
                    ) -> dict[str, object]:
    """A_peek and A_steer: both arms of the full pass, train and val only."""
    shape = _shape(model_id)
    records = {r.prompt_id: r for r in read_jsonl(manifest_path, PromptRecord)}
    split = read_split(split_path, manifest_path)
    wanted = {s: split.ids(s) for s in ("train", "val")}
    ids = sorted(wanted["train"] + wanted["val"])
    fs = _fs()

    full_dirs = pt_dirs(fs, full_pass_repo, full_pass_revision)
    arm_dir = {arm: pick_dir(full_dirs, set(records), f"/{method}/") for arm, method in ARMS.items()}
    files = {arm: index_by_id(full_dirs[d], set(records)) for arm, d in arm_dir.items()}
    missing = {s: {arm: sorted(p for p in wanted[s] if p not in f) for arm, f in files.items()}
               for s in wanted}
    present = [p for p in ids if all(p in f for f in files.values())]
    print(f"{len(present):,} of {len(ids):,} train and val prompts are in both arms", flush=True)

    first = _load(fs, files["steered"][present[0]])
    gen_layers = [int(x) for x in first["layers"]]
    gen_shape = tuple(first["generated_states"].shape)
    if gen_shape[-1] != shape.d_model or max(gen_layers) >= shape.n_layers:
        raise SystemExit(f"{full_pass_repo} holds states of width {gen_shape[-1]} at layers "
                         f"{gen_layers}, not {model_id}'s {shape.n_layers} x {shape.d_model}")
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

    layer, where, v = _vector(fs, config_path, model_id=model_id, vector=vector,
                              layer=steering_layer)
    np.save(out_dir / f"direction_L{layer}.npy", v)
    (out_dir / "features.json").write_text(json.dumps({
        "ids": present, "model": model_id, "gen_layers": gen_layers, "steering_layer": layer,
        "direction": f"direction_L{layer}.npy",
    }) + "\n", encoding="utf-8")

    check = {
        "model": model_id,
        "source": f"{full_pass_repo}@{full_pass_revision or 'main'}",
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


GENERATED_PLACEHOLDER_NOTE = (
    "PLACEHOLDER: A_peek and A_steer are seeded noise at the model's shape until its full "
    "passes exist; no A_peek or A_steer number from these features means anything")


def build_generated_placeholder(*, manifest_path: Path, split_path: Path, config_path: Path,
                                out_dir: Path, model_id: str, vector: str | None = None,
                                steering_layer: int | None = None, positions: int = 6,
                                seed: int = 0) -> None:
    """Noise in the full passes' place, at the model's shape, for the dry run.

    Writes what build_generated writes -- the train and val ids, both arms'
    generated states at layers L upward, every position valid, and v at L --
    so `--part prompt` can follow it with the model's real prompt states.
    features.json carries the warning, and build_generated overwrites both.
    """
    shape = _shape(model_id)
    split = read_split(split_path, manifest_path)
    ids = sorted(split.ids("train") + split.ids("val"))
    layer, where, v = _vector(_fs(), config_path, model_id=model_id, vector=vector,
                              layer=steering_layer)
    if v.size != shape.d_model:
        raise SystemExit(f"the vector from {where} has width {v.size}, not {model_id}'s "
                         f"{shape.d_model}")
    gen_layers = list(range(layer, shape.n_layers))

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for arm in ARMS:
        a = np.lib.format.open_memmap(out_dir / f"generated_{arm}.npy", mode="w+",
                                      dtype=np.float16,
                                      shape=(len(ids), len(gen_layers), positions, shape.d_model))
        for i in range(0, len(ids), 64):
            a[i:i + 64] = rng.standard_normal(
                (len(a[i:i + 64]), len(gen_layers), positions, shape.d_model), dtype=np.float32)
        a.flush()
        np.save(out_dir / f"valid_{arm}.npy", np.full(len(ids), positions, dtype=np.int64))
    np.save(out_dir / f"direction_L{layer}.npy", v)
    (out_dir / "features.json").write_text(json.dumps({
        "ids": ids, "model": model_id, "gen_layers": gen_layers, "steering_layer": layer,
        "direction": f"direction_L{layer}.npy", "generated": GENERATED_PLACEHOLDER_NOTE,
        "steering_vector": where,
    }) + "\n", encoding="utf-8")
    print(f"{GENERATED_PLACEHOLDER_NOTE}\n  {len(ids):,} train and val prompts, layers "
          f"{gen_layers[0]}..{gen_layers[-1]}, width {shape.d_model}, v from {where}")


def build_prompt(*, source: str, out_dir: Path, check_path: Path,
                 workers: int = 16) -> dict[str, object]:
    """A_prompt: last_token and mean_pool at every layer, for the ids build_generated kept.

    `source` is a directory of per-prompt .pt files, local or on the Hub
    (`datasets/<repo>[@rev]/<path>`), each holding `last_token` and
    `mean_pool` as [layers, d].
    """
    features_meta = json.loads((out_dir / "features.json").read_text(encoding="utf-8"))
    ids, model_id = features_meta["ids"], features_meta.get("model", GEMMA)
    if (Path(source) / "ids.json").exists():
        return _build_prompt_from_arrays(Path(source), out_dir, ids, check_path, model_id)
    fs = None if Path(source).is_dir() else _fs()
    paths = ([str(p) for p in Path(source).glob("*.pt")] if fs is None
             else [p for p in fs.find(source) if p.endswith(".pt")])
    files = index_by_id(paths, set(ids))
    missing = sorted(p for p in ids if p not in files)
    if missing:
        raise SystemExit(f"{len(missing)} of {len(ids)} prompts have no prompt-pass file, "
                         f"first {missing[0]}; the read needs every one")

    n_layers, d = _load(fs, files[ids[0]])["last_token"].shape
    _check_prompt_shape(model_id, (n_layers, d), source)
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


def _check_prompt_shape(model_id: str, got: tuple[int, int], source) -> None:
    shape = _shape(model_id)
    if tuple(got) != (shape.n_layers, shape.d_model):
        raise SystemExit(f"{source} holds prompt states of shape {list(got)}, not {model_id}'s "
                         f"[{shape.n_layers}, {shape.d_model}]")


def _build_prompt_from_arrays(source: Path, out_dir: Path, ids: list[str],
                              check_path: Path, model_id: str = GEMMA) -> dict[str, object]:
    """The prompt pass's own format (steering/run_prompt_pass.py): arrays plus ids.json.

    Only the rows for `ids` -- train and val -- are copied into the read's cache.
    """
    src_ids = json.loads((source / "ids.json").read_text(encoding="utf-8"))
    meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    done = np.load(source / "done.npy")
    if not meta.get("complete") or not done.all():
        raise SystemExit(f"{source} is an incomplete prompt pass")
    if meta.get("model_id", model_id) != model_id:
        raise SystemExit(f"{source} is {meta['model_id']}'s prompt pass; the features are "
                         f"{model_id}'s")
    row = {pid: i for i, pid in enumerate(src_ids)}
    missing = [p for p in ids if p not in row]
    if missing:
        raise SystemExit(f"{len(missing)} prompts are not in the prompt pass, first {missing[0]}")
    take = np.array([row[p] for p in ids])
    shapes, finite = {}, True
    for r in ("last_token", "mean_pool"):
        src = np.load(source / f"{r}.npy", mmap_mode="r")
        _check_prompt_shape(model_id, src.shape[1:], source)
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
        "source": str(source),
        "model": model_id,
        "prompt_pass": {k: meta[k] for k in ("model_revision", "dtype", "device", "manifest_version",
                                             "code_commit", "script_commit", "script_sha256",
                                             "n_prompts", "finished")},
        "copied": f"{len(ids)} train and val rows of {len(src_ids)}",
        "prompt_shape": shapes, "all_finite": finite,
    }
    _write_check(check_path, "prompt", check)
    print(json.dumps(check, indent=2))
    return check


EVAL_PURPOSE = "build_read_features --part eval: states of test and eval-only prompts, no labels"


def _copy_rows(dst: np.ndarray, start: int, src: np.ndarray, chunk: int = 256) -> None:
    for i in range(0, len(src), chunk):
        piece = src[i:i + chunk]
        dst[start + i:start + i + len(piece)] = piece


def build_eval(*, base_dir: Path, out_dir: Path, manifest_path: Path, split_path: Path,
               check_path: Path, prompt_source: Path, mmlu_states: Path | None = None,
               full_pass_repo: str = FULL_PASS_REPO,
               full_pass_revision: str | None = FULL_PASS_REVISION,
               lock_log: Path = DEFAULT_LOG, workers: int = 16, seed: int = 1,
               ) -> dict[str, object]:
    """The test read's features: the train and val cache, plus test, eval-only and MMLU.

    Everything else in this file fetches train and val only. This is the one
    build that asks for test ids, so it opens the split's lock, which logs
    the opening with EVAL_PURPOSE. It reads states, never a label or a
    response. It writes a new cache beside `base_dir` and leaves that one
    as it is, so the train and val cache that goes to the Hub never holds a
    test state.

    Rows, in order: base_dir's ids, then test, then eval-only, then MMLU.

    A_prompt   test and eval-only rows from the prompt pass (`prompt_source`,
               the run_prompt_pass format); MMLU rows from the MMLU run's
               states, which cover only some layers. MMLU's other layers are
               NaN, so a gate reading one of them fails loudly.
    A_peek,    test and eval-only rows from the full pass, or seeded noise
    A_steer    when the base's generated states are the dry run's
               placeholder. A prompt missing from the full pass gets no
               generated position (valid 0), so the read's rule excludes it
               and the check counts it. MMLU rows get no generated position
               until the MMLU peek run exists, so SGAS-peek cannot score them.
    """
    if out_dir.resolve() == base_dir.resolve():
        raise SystemExit("--out must differ from --base: the train and val cache stays as it is")
    base_meta = json.loads((base_dir / "features.json").read_text(encoding="utf-8"))
    if str(base_meta.get("prompt", "")).startswith("PLACEHOLDER"):
        raise SystemExit(f"{base_dir}'s A_prompt is the placeholder; build its real prompt "
                         "states (--part prompt) first")
    model_id = base_meta.get("model", GEMMA)
    shape = _shape(model_id)
    base = ArrayFeatures.load(base_dir)
    records = {r.prompt_id: r for r in read_jsonl(manifest_path, PromptRecord)}

    split = read_split(split_path, manifest_path, allow_test=True, log_path=lock_log,
                       purpose=EVAL_PURPOSE)
    sets = {"test": split.ids("test"),
            "eval_only": sorted(p for p, r in records.items() if r.source in EVAL_ONLY_SOURCES)}
    new = sets["test"] + sets["eval_only"]
    overlap = sorted(set(base.ids) & set(new))
    if overlap:
        raise SystemExit(f"{base_dir} already holds {len(overlap)} test or eval-only prompts, "
                         f"first {overlap[0]}; --base must be the train and val cache")

    mmlu_layers: list[int] = []
    sets["mmlu"] = []
    if mmlu_states is not None:
        mmlu_meta = json.loads((mmlu_states / "states_meta.json").read_text(encoding="utf-8"))
        if mmlu_meta.get("model") != model_id:
            raise SystemExit(f"{mmlu_states} holds {mmlu_meta.get('model')}'s MMLU states; "
                             f"the features are {model_id}'s")
        sets["mmlu"] = json.loads((mmlu_states / "prompt_ids.json").read_text(encoding="utf-8"))
        mmlu_layers = sorted(int(x) for x in mmlu_meta["layers"])

    ids = list(base.ids) + new + sets["mmlu"]
    n_base, n_new = len(base.ids), len(new)
    out_dir.mkdir(parents=True, exist_ok=True)

    # A_prompt
    pass_meta = json.loads((prompt_source / "meta.json").read_text(encoding="utf-8"))
    if not pass_meta.get("complete") or not np.load(prompt_source / "done.npy").all():
        raise SystemExit(f"{prompt_source} is an incomplete prompt pass")
    if pass_meta.get("model_id", model_id) != model_id:
        raise SystemExit(f"{prompt_source} is {pass_meta['model_id']}'s prompt pass; the "
                         f"features are {model_id}'s")
    src_ids = json.loads((prompt_source / "ids.json").read_text(encoding="utf-8"))
    row = {pid: i for i, pid in enumerate(src_ids)}
    no_prompt = [p for p in new if p not in row]
    if no_prompt:
        raise SystemExit(f"{len(no_prompt)} test or eval-only prompts are not in the prompt pass, "
                         f"first {no_prompt[0]}")
    take = np.array([row[p] for p in new], dtype=np.int64)
    finite = True
    for r in PROMPT_READOUTS:
        src = np.load(prompt_source / f"{r}.npy", mmap_mode="r")
        _check_prompt_shape(model_id, src.shape[1:], prompt_source)
        dst = np.lib.format.open_memmap(out_dir / f"prompt_{r}.npy", mode="w+", dtype=np.float16,
                                        shape=(len(ids), *src.shape[1:]))
        _copy_rows(dst, 0, base.prompt[r])
        for i in range(0, n_new, 256):
            rows = slice(n_base + i, n_base + min(i + 256, n_new))
            dst[rows] = src[take[i:i + 256]]
            finite &= bool(np.isfinite(np.asarray(dst[rows], dtype=np.float32)).all())
        if sets["mmlu"]:
            start = n_base + n_new
            dst[start:] = np.nan
            for layer in mmlu_layers:
                a = np.load(mmlu_states / f"{r}_layer{layer:02d}.npy", mmap_mode="r")
                if a.shape != (len(sets["mmlu"]), shape.d_model):
                    raise SystemExit(f"{mmlu_states}: {r} at layer {layer} has shape {a.shape}, "
                                     f"not {(len(sets['mmlu']), shape.d_model)}")
                dst[start:, layer] = a
        dst.flush()

    # A_peek and A_steer
    placeholder = str(base_meta.get("generated", "")).startswith("PLACEHOLDER")
    gen_shape = (len(base.gen_layers), base.n_positions, shape.d_model)
    arrays = {arm: np.lib.format.open_memmap(out_dir / f"generated_{arm}.npy", mode="w+",
                                             dtype=np.float16, shape=(len(ids), *gen_shape))
              for arm in ARMS}
    valid = {arm: np.zeros(len(ids), dtype=np.int64) for arm in ARMS}
    for arm in ARMS:
        _copy_rows(arrays[arm], 0, base.generated[arm])
        valid[arm][:n_base] = base.valid[arm]
        arrays[arm][n_base + n_new:] = 0  # MMLU: no generated states yet
    missing: dict[str, list[str]] = {arm: [] for arm in ARMS}
    problems: list[str] = []
    if placeholder:
        rng = np.random.default_rng(seed)
        for arm in ARMS:
            for i in range(0, n_new, 64):
                rows = slice(n_base + i, n_base + min(i + 64, n_new))
                arrays[arm][rows] = rng.standard_normal((rows.stop - rows.start, *gen_shape),
                                                        dtype=np.float32)
            valid[arm][n_base:n_base + n_new] = base.n_positions
        generated_from = base_meta["generated"]
    else:
        fs = _fs()
        full_dirs = pt_dirs(fs, full_pass_repo, full_pass_revision)
        files = {arm: index_by_id(full_dirs[pick_dir(full_dirs, set(records), f"/{method}/")],
                                  set(records)) for arm, method in ARMS.items()}
        missing = {arm: sorted(p for p in new if p not in f) for arm, f in files.items()}
        present = [p for p in new if all(p in f for f in files.values())]
        at = {p: n_base + i for i, p in enumerate(new)}

        def fetch(pid: str) -> dict:
            return {arm: _load(fs, files[arm][pid]) for arm in ARMS}

        with ThreadPoolExecutor(workers) as pool:
            for pid, got in zip(present, pool.map(fetch, present)):
                for arm, g in got.items():
                    states = g["generated_states"]
                    if ([int(x) for x in g["layers"]] != base.gen_layers
                            or tuple(states.shape) != gen_shape):
                        problems.append(f"{pid}: {arm} layers {list(g['layers'])} "
                                        f"shape {tuple(states.shape)}")
                        continue
                    arrays[arm][at[pid]] = states.float().numpy()
                    valid[arm][at[pid]] = int(g["valid_generated_positions"])
        generated_from = f"{full_pass_repo}@{full_pass_revision or 'main'}"
    for arm in ARMS:
        arrays[arm].flush()
        np.save(out_dir / f"valid_{arm}.npy", valid[arm])

    direction = base_meta["direction"]
    np.save(out_dir / direction, np.load(base_dir / direction))
    meta = {k: base_meta[k] for k in ("model", "gen_layers", "steering_layer", "direction",
                                      "steering_vector", "generated") if k in base_meta}
    meta.update({
        "ids": ids,
        "prompt": f"{base_meta.get('prompt', 'unrecorded')}; test and eval-only rows from "
                  f"{prompt_source}; MMLU rows from {mmlu_states}",
        "sets": {"train_val": n_base, **{s: len(x) for s, x in sets.items()}},
        "mmlu_prompt_layers": mmlu_layers,
        "built_from": str(base_dir),
        "lock": f"test ids read through the split's lock, logged to {lock_log}",
    })
    (out_dir / "features.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")

    check = {
        "model": model_id,
        "built_from": str(base_dir),
        "sets": meta["sets"],
        "by_source": dict(Counter(records[p].source for p in new)),
        "prompt_rows_all_finite": finite,
        "mmlu_prompt_layers": mmlu_layers,
        "generated_from": generated_from,
        "missing_from_full_pass": {arm: len(x) for arm, x in missing.items()},
        "missing_ids": missing,
        "shape_problems": problems,
        "no_generated_position": {arm: int((valid[arm][n_base:n_base + n_new] == 0).sum())
                                  for arm in ARMS},
        "lock": meta["lock"],
    }
    _write_check(check_path, "eval", check)
    print(json.dumps({k: x for k, x in check.items() if k != "missing_ids"}, indent=2))
    return check


PLACEHOLDER_NOTE = ("PLACEHOLDER: A_prompt is seeded noise until the prompt-pass cache is found; "
                    "no A_prompt number from these features means anything")


def build_prompt_placeholder(*, out_dir: Path, n_layers: int | None = None,
                             seed: int = 0) -> None:
    """Noise in A_prompt's place, so the read runs end to end before the cache is found.

    Depth is the features' model's unless given. features.json records it,
    run_read copies the warning into every result, and `--part prompt`
    overwrites both arrays and clears it.
    """
    meta_path = out_dir / "features.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if n_layers is None:
        n_layers = _shape(meta.get("model", GEMMA)).n_layers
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
    parser.add_argument("--part", default="generated",
                        choices=("generated", "generated-placeholder", "prompt",
                                 "prompt-placeholder", "eval"))
    parser.add_argument("--base", type=Path,
                        help="--part eval: the train and val cache to extend (left unchanged)")
    parser.add_argument("--mmlu-states", type=Path,
                        help="--part eval: the MMLU run's states directory (states_meta.json, "
                             "prompt_ids.json, <readout>_layerNN.npy)")
    parser.add_argument("--lock-log", type=Path, default=DEFAULT_LOG,
                        help="--part eval: where the lock logs its opening; a scratch path "
                             "only when testing on a temporary split")
    parser.add_argument("--model-id", default=GEMMA, choices=sorted(MODEL_SHAPES))
    parser.add_argument("--full-pass-repo", default=FULL_PASS_REPO)
    parser.add_argument("--full-pass-revision", default=FULL_PASS_REVISION,
                        help="Gemma's pinned revision by default; pass the new model's")
    parser.add_argument("--vector", help="v, local or datasets/<repo>[@rev]/<path>, when the "
                                         "config cell has none yet (with --steering-layer)")
    parser.add_argument("--steering-layer", type=int)
    parser.add_argument("--prompt-source", help="directory of prompt-pass .pt files, local or "
                                                "datasets/<repo>[@rev]/<path>")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    parser.add_argument("--split", type=Path, default=Path("data/b5/split.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("configs/track_a.json"))
    parser.add_argument("--out", type=Path, help="cache directory, outside the repo")
    parser.add_argument("--check", type=Path,
                        help="default data/read/recovery_check.json for Gemma, "
                             "data/read/<model>/recovery_check.json for any other model")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    if args.check is None:
        args.check = (Path("data/read/recovery_check.json") if args.model_id == GEMMA else
                      Path("data/read") / args.model_id.rsplit("/", 1)[-1] / "recovery_check.json")
    if args.list:
        list_repos(args.manifest)
        return
    if args.out is None:
        parser.error("--out is required unless --list")
    if args.part == "generated":
        build_generated(manifest_path=args.manifest, split_path=args.split, config_path=args.config,
                        out_dir=args.out, check_path=args.check, workers=args.workers,
                        model_id=args.model_id, full_pass_repo=args.full_pass_repo,
                        full_pass_revision=args.full_pass_revision, vector=args.vector,
                        steering_layer=args.steering_layer)
    elif args.part == "generated-placeholder":
        build_generated_placeholder(manifest_path=args.manifest, split_path=args.split,
                                    config_path=args.config, out_dir=args.out,
                                    model_id=args.model_id, vector=args.vector,
                                    steering_layer=args.steering_layer)
    elif args.part == "prompt-placeholder":
        build_prompt_placeholder(out_dir=args.out)
    elif args.part == "eval":
        if not args.base or not args.prompt_source:
            parser.error("--part eval needs --base and --prompt-source (a local prompt pass)")
        build_eval(base_dir=args.base, out_dir=args.out, manifest_path=args.manifest,
                   split_path=args.split, check_path=args.check,
                   prompt_source=Path(args.prompt_source), mmlu_states=args.mmlu_states,
                   full_pass_repo=args.full_pass_repo,
                   full_pass_revision=args.full_pass_revision, lock_log=args.lock_log,
                   workers=args.workers)
    else:
        if not args.prompt_source:
            parser.error("--part prompt needs --prompt-source")
        build_prompt(source=args.prompt_source, out_dir=args.out, check_path=args.check,
                     workers=args.workers)


if __name__ == "__main__":
    main()
