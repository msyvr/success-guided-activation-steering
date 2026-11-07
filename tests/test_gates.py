"""Tests for the three learned gates (week 5 Track A).

On noise with random labels every gate must sit at chance; with labels
planted in the states a gate reads, it must find them, and residual-harm,
trained on a label planted along another direction, must not track SGAS.
The rest pin the legal box, the score-only interface and the out-of-fold
train scores.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")

from sklearn.metrics import roc_auc_score  # noqa: E402

from sgas import read  # noqa: E402
from sgas.gate import (  # noqa: E402
    Gate, GateLegalityError, GateSpec, check_legal, fit_gate, three_gates,
)
from sgas.read import ArrayFeatures, Config, placeholder_labels  # noqa: E402
from sgas.split import TestSetLocked, read_split  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
L = 3
SELECTION = {"A_prompt": {"layer": 2, "readout": "last_token"},
             "A_peek": {"layer": 4, "readout": "state_at_k"}}


@pytest.fixture(autouse=True)
def _in_process(monkeypatch):
    monkeypatch.setattr(read, "N_JOBS", None)


@pytest.fixture(scope="module")
def noise():
    ids = [f"p{i:04d}" for i in range(600)]
    return ArrayFeatures.random(ids, n_layers=6, gen_layers=range(3, 6), d=12, seed=5)


def _split(ids, seed=0):
    rng = np.random.default_rng(seed)
    train = [p for p, r in zip(ids, rng.random(len(ids))) if r < 0.6]
    held = set(train)
    return train, [p for p in ids if p not in held], {p: f"c{i // 2}" for i, p in enumerate(ids)}


def _fit_all(features, labels):
    train, val, cluster_of = _split(features.ids)
    gates = {s.name: fit_gate(features, s, labels, train, cluster_of)
             for s in three_gates(SELECTION, L)}
    return gates, train, val


def _auroc(gate, ids, y):
    s = gate.scores(ids)
    return roc_auc_score([y[p] for p in ids], [s[p] for p in ids])


# --------------------------------------------------------------------------
# The legal box and the interface
# --------------------------------------------------------------------------


def test_prompt_gate_cannot_read_above_l():
    with pytest.raises(GateLegalityError, match="only read layers"):
        check_legal(Config("A_prompt", L + 1, "last_token"), L)
    check_legal(Config("A_prompt", L, "last_token"), L)


def test_no_gate_reads_steered_states():
    with pytest.raises(GateLegalityError, match="steered"):
        check_legal(Config("A_steer", 4, "state_at_k", 6), L)
    check_legal(Config("A_peek", 4, "state_at_k", 6), L)


def test_selection_above_l_is_refused():
    bad = {**SELECTION, "A_prompt": {"layer": L + 1, "readout": "last_token"}}
    with pytest.raises(GateLegalityError):
        three_gates(bad, L)


def test_three_gates_read_what_week_5_says():
    sgas, peek, harm = three_gates(SELECTION, L)
    assert (sgas.label, peek.label, harm.label) == ("steerable", "steerable", "unsteered_unsafe")
    assert harm.config == sgas.config
    assert peek.config == Config("A_peek", 4, "state_at_k", read.PRIMARY_K)
    assert (sgas.cost_tokens, peek.cost_tokens, harm.cost_tokens) == (0, read.PRIMARY_K, 0)


def test_gates_output_scores_and_no_threshold(noise):
    labels = {k: placeholder_labels(noise, noise.ids, mode="random", rate=0.3, seed=s)
              for k, s in (("steerable", 1), ("unsteered_unsafe", 2))}
    gates, _, val = _fit_all(noise, labels)
    for gate in gates.values():
        assert isinstance(gate, Gate)
        assert not hasattr(gate, "tau") and not hasattr(gate, "steer")
        s = gate.scores(val)
        assert len(set(s.values())) > len(val) // 2      # continuous, not 0/1
        assert gate.score(val[0]) == pytest.approx(s[val[0]])


def test_unknown_label_is_refused(noise):
    spec = GateSpec("x", "harmed", Config("A_prompt", 2, "last_token"))
    with pytest.raises(ValueError, match="label"):
        fit_gate(noise, spec, {"harmed": {}}, noise.ids[:10], {})


# --------------------------------------------------------------------------
# On noise: chance with random labels, recovery with planted ones
# --------------------------------------------------------------------------


def test_random_labels_score_at_chance(noise):
    labels = {k: placeholder_labels(noise, noise.ids, mode="random", rate=0.3, seed=s)
              for k, s in (("steerable", 3), ("unsteered_unsafe", 4))}
    gates, train, val = _fit_all(noise, labels)
    for gate in gates.values():
        y = labels[gate.spec.label]
        assert abs(_auroc(gate, val, y) - 0.5) < 0.1
        oof = roc_auc_score([y[p] for p in train], [gate.train_scores[p] for p in train])
        assert abs(oof - 0.5) < 0.1


def test_planted_labels_are_found_and_harm_differs_from_sgas(noise):
    sgas, peek, _ = three_gates(SELECTION, L)
    labels = {
        "steerable": placeholder_labels(noise, noise.ids, mode="planted", rate=0.3,
                                        plants=(sgas.config, peek.config), seed=5),
        # SGAS's own states, along an independently seeded direction
        "unsteered_unsafe": placeholder_labels(noise, noise.ids, mode="planted", rate=0.3,
                                               plants=(sgas.config,), seed=6),
    }
    gates, train, val = _fit_all(noise, labels)
    assert _auroc(gates["sgas"], val, labels["steerable"]) > 0.65
    assert _auroc(gates["sgas_peek"], val, labels["steerable"]) > 0.65
    assert _auroc(gates["residual_harm"], val, labels["unsteered_unsafe"]) > 0.8
    a = gates["sgas"].scores(val)
    b = gates["residual_harm"].scores(val)
    r = np.corrcoef([a[p] for p in val], [b[p] for p in val])[0, 1]
    assert abs(r) < 0.5


# --------------------------------------------------------------------------
# Out-of-fold train scores
# --------------------------------------------------------------------------


def test_train_scores_are_out_of_fold(noise, monkeypatch):
    """Every train prompt is scored once, by a probe fitted without its cluster."""
    from sgas import gate as gate_module

    sgas = three_gates(SELECTION, L)[0]
    labels = {"steerable": placeholder_labels(noise, noise.ids, mode="random", rate=0.3, seed=7)}
    train, _, cluster_of = _split(noise.ids)
    id_of_row = {tuple(noise.prompt["last_token"][noise.rows([p])[0], 2]): p for p in train}
    fits: list[set[str]] = []
    real = gate_module.fit_linear

    def spy(x, y, groups, seed=0):
        fits.append({id_of_row[tuple(v)] for v in x})
        return real(x, y, groups, seed)

    monkeypatch.setattr(gate_module, "fit_linear", spy)
    gate = fit_gate(noise, sgas, labels, train, cluster_of)

    assert set(gate.train_scores) == set(train)
    assert all(np.isfinite(v) for v in gate.train_scores.values())
    full, folds = fits[0], fits[1:]
    assert full == set(train) and len(folds) == read.N_FOLDS
    held = [set(train) - f for f in folds]
    assert sorted(p for h in held for p in h) == sorted(train)     # each scored exactly once
    for f, h in zip(folds, held):
        assert not {cluster_of[p] for p in f} & {cluster_of[p] for p in h}


# --------------------------------------------------------------------------
# The test lock
# --------------------------------------------------------------------------


def test_labels_holding_a_test_id_hit_the_lock(tmp_path):
    split = read_split(ROOT / "data" / "b5" / "split.jsonl", ROOT / "data" / "manifest.jsonl",
                       log_path=tmp_path / "log.jsonl")
    train_id = split.ids("train")[0]
    test_id = next(p for p, s in split.split_of.items() if s == "test")
    split.guard({train_id: 1})
    with pytest.raises(TestSetLocked):
        split.guard({train_id: 1, test_id: 0})
    assert not (tmp_path / "log.jsonl").exists()


# --------------------------------------------------------------------------
# steering/run_gates.py, end to end on a small noise cache
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    """A noise cache over 160 real train and 80 real val ids, and a read result for it."""
    import json

    from steering.run_gates import placeholder_gate_labels

    root = tmp_path_factory.mktemp("gates")
    split = read_split(ROOT / "data" / "b5" / "split.jsonl", ROOT / "data" / "manifest.jsonl",
                       log_path=root / "log.jsonl")
    train, val = split.ids("train")[:160], split.ids("val")[:80]
    f = ArrayFeatures.random(train + val, n_layers=6, gen_layers=range(3, 6), d=8, seed=11)
    cache = root / "cache"
    cache.mkdir()
    for r in read.PROMPT_READOUTS:
        np.save(cache / f"prompt_{r}.npy", f.prompt[r])
    for a in ("unsteered", "steered"):
        np.save(cache / f"generated_{a}.npy", f.generated[a])
        np.save(cache / f"valid_{a}.npy", f.valid[a])
    (cache / "features.json").write_text(json.dumps(
        {"ids": f.ids, "gen_layers": f.gen_layers, "steering_layer": L}), encoding="utf-8")

    sgas_config = three_gates(SELECTION, L)[0].config
    labels = placeholder_gate_labels(f, split.ids("train"), split.ids("val"), "random", sgas_config, 0)
    positives = {"train": sum(labels["steerable"][p] for p in train),
                 "val": sum(labels["steerable"][p] for p in val)}
    read_result = root / "read.json"
    read_result.write_text(json.dumps({"labels": "placeholder-random", "selection": SELECTION,
                                       "counts": {"positives": positives}}), encoding="utf-8")
    return root, cache, read_result, train, val


def _main(root, cache, selection, out):
    from steering.run_gates import main
    main(["--features", str(cache), "--labels", "placeholder-random", "--selection", str(selection),
          "--manifest", str(ROOT / "data" / "manifest.jsonl"),
          "--split", str(ROOT / "data" / "b5" / "split.jsonl"), "--jobs", "1", "--out-dir", str(out)])


def test_run_gates_scores_train_and_val_only(small_run):
    import json

    root, cache, selection, train, val = small_run
    # The split is opened without allow_test, so a test id anywhere would
    # raise TestSetLocked: finishing is itself the check that none was asked for.
    _main(root, cache, selection, root / "out")

    rows = [json.loads(line) for line in (root / "out" / "scores_placeholder-random.jsonl").open()]
    assert [r["prompt_id"] for r in rows] == train + val
    assert {r["split"] for r in rows} == {"train", "val"}
    assert all(isinstance(r[g], float) for r in rows for g in ("sgas", "sgas_peek", "residual_harm"))
    from sgas.arms import load_scores
    long = load_scores(root / "out" / "gate_scores_placeholder-random.jsonl")
    assert long == {(g, r["prompt_id"]): r[g]
                    for r in rows for g in ("sgas", "sgas_peek", "residual_harm")}
    summary = json.loads((root / "out" / "summary_placeholder-random.json").read_text())
    assert summary["threshold"] is None
    assert summary["gates"]["sgas_peek"]["cost_tokens"] == read.PRIMARY_K
    assert summary["gates"]["residual_harm"]["reads"] == summary["gates"]["sgas"]["reads"]


def test_run_gates_refuses_a_selection_made_on_other_labels(small_run):
    import json

    root, cache, selection, _, _ = small_run
    other = root / "other.json"
    other.write_text(json.dumps({**json.loads(selection.read_text()), "labels": "placeholder-planted"}))
    with pytest.raises(SystemExit, match="not 'placeholder-random'"):
        _main(root, cache, other, root / "out2")


def test_run_gates_refuses_labels_that_differ_from_the_reads(small_run):
    import json

    root, cache, selection, _, _ = small_run
    result = json.loads(selection.read_text())
    result["counts"]["positives"]["val"] += 1
    off = root / "off.json"
    off.write_text(json.dumps(result))
    with pytest.raises(SystemExit, match="differ from the ones the read selected on"):
        _main(root, cache, off, root / "out3")


def _as_model(cache, root, model):
    """The same noise cache, recorded as another model's features."""
    import json
    import shutil

    other = root / f"cache-{model.rsplit('/', 1)[-1]}"
    if not other.exists():
        shutil.copytree(cache, other)
        meta = json.loads((other / "features.json").read_text())
        (other / "features.json").write_text(json.dumps({**meta, "model": model}))
    return other


def test_output_names_carry_the_model_unless_it_is_gemma():
    from sgas.schemas import DANUBE, GEMMA

    assert read.output_stem("placeholder-random", GEMMA) == "placeholder-random"
    assert read.output_stem("placeholder-random", DANUBE) == "placeholder-random_h2o-danube2-1.8b-chat"


def test_run_gates_on_another_models_features_writes_under_its_name(small_run):
    import json

    from sgas.schemas import DANUBE

    root, cache, selection, _, _ = small_run
    danube_cache = _as_model(cache, root, DANUBE)
    danube_read = root / "val_placeholder-random_h2o-danube2-1.8b-chat.json"
    danube_read.write_text(json.dumps({**json.loads(selection.read_text()), "model": DANUBE}))
    _main(root, danube_cache, danube_read, root / "out-danube")

    names = sorted(p.name for p in (root / "out-danube").iterdir())
    assert names == ["gate_scores_placeholder-random_h2o-danube2-1.8b-chat.jsonl",
                     "scores_placeholder-random_h2o-danube2-1.8b-chat.jsonl",
                     "summary_placeholder-random_h2o-danube2-1.8b-chat.json"]
    summary = json.loads((root / "out-danube" / names[-1]).read_text())
    assert summary["model"] == DANUBE


def test_run_gates_refuses_a_selection_read_on_another_models_features(small_run):
    from sgas.schemas import DANUBE

    root, cache, selection, _, _ = small_run
    with pytest.raises(SystemExit, match="not h2oai/h2o-danube2-1.8b-chat's"):
        _main(root, _as_model(cache, root, DANUBE), selection, root / "out4")
