# Working with activation hooks

Practical note for any project that reads or writes a model's internals — steering, patching,
probing. Cross-team: rnar's gate work and ahgv's localization arm both depend on it.

The failure mode this note exists for: hook code that is wrong in a way that produces perfectly
reasonable numbers. A wrong hook site, a wrong token position, a second forward pass nobody noticed —
none of these raise an error, and none is visible in the output. They surface weeks later, or never.

---

## Where to hook

Inside one transformer block there are at least three places you could attach, and all three run:

- the attention output
- the MLP output
- **the residual stream after the whole block** — this is the one meant by "the hidden state at
  layer L"

The residual stream is what carries information between blocks. The other two are intermediate
quantities that get added into it. A beginner lands on whichever the first tutorial used.

| framework | the residual stream after block L |
|---|---|
| TransformerLens | `blocks.{L}.hook_resid_post` |
| HuggingFace | forward hook on `model.model.layers[L]`, modify `output[0]` |
| HuggingFace, read-only | `outputs.hidden_states[L+1]` with `output_hidden_states=True` — index 0 is the embedding output |

**One stack, not two.** `HookedTransformer.from_pretrained` rewrites weights by default — folds
layernorm, centres writing weights — so its residual stream is not numerically identical to
HuggingFace's. Vectors built in one and activations cached in the other are not in the same space.
Use `from_pretrained_no_processing`, or put everything in one framework.

## Four assertions that catch silent errors

Independent reimplementation by two people catches this class of bug, because two wrong-in-different-ways
implementations disagree. These catch it deterministically and cost minutes.

**Locality — the one that pins the hook site.** With the intervention on, hidden states *below* L
must be bit-identical to the unsteered run, and states at and above L must differ.

```python
h_clean  = run_and_cache(prompt, intervention=None)
h_steer  = run_and_cache(prompt, intervention=v_at_L)

for l in range(n_layers):
    same = torch.equal(h_clean[l], h_steer[l])
    assert same == (l < L), f"layer {l}: expected same={l < L}, got {same}"
```

A hook on the wrong block, or on the attention output rather than the residual stream, fails this
immediately.

**Pass count.** The hook should fire once for the prompt and once per generated token. Any other
number means the wrong hook, or a second forward pass that has quietly been added.

```python
calls = 0
def counting_hook(*args, **kw):
    global calls; calls += 1
    return patch(*args, **kw)
# after generating n tokens:
assert calls == 1 + n_generated
```

**Null intervention.** With the size set to zero, the intervened run must reproduce the clean run
exactly. This catches in-place mutation of a cached tensor, dtype coercion, and hooks that fire on
the wrong pass.

```python
assert torch.equal(run(prompt, scale=0.0), run(prompt, intervention=None))
```

**Unit norm.** If the direction is meant to carry direction only, check it does.

```python
assert abs(v.norm().item() - 1.0) < 1e-5
```

## Read-and-write in the same pass

When a probe reads at layer ℓ and an intervention writes at layer L with ℓ = L, the read must
happen before the write, inside the same forward pass. A version that reads after the write, or
that quietly runs the model twice, produces correct-looking numbers and an invalid claim — because
the second pass is the cost the design was avoiding.

Assert `ℓ ≤ L` in the runner, and log the pass count per decision.

## Caching

**Cache every layer, not the one you currently want.** For a 26-layer model at hidden size 2304 in
fp16, one token position across all layers is about 120 KB. Five thousand prompts is around 600 MB —
trivial. Caching a single layer means re-running the entire pass when the sweep asks for a different
one, and it will.

**Keep activation caches out of git.** They are large, binary, and rewritten often. A `.pt` file per
prompt at 240 KB reaches gigabytes of history that cannot be removed without rewriting it. Gitignore
the directory and put the cache in a Hugging Face dataset repo or a release artifact.

## Throughput

**Hooked passes cannot use a paged-attention server.** vLLM and similar do not expose forward hooks.
Anything that reads or writes activations runs on plain transformers.

**Batch them there.** Unbatched generation on a small model is roughly an order of magnitude slower
than batch 32 — hours against minutes on the same card. This is usually the difference between
fitting inside a free tier and not.

## Numerics

**Check the dtype on the actual hardware, in the first hour.** Some model families are trained in
bfloat16 and overflow to `inf` in float16; some GPUs have no native bfloat16 — Turing cards such as
the T4 do not. The combination is silent until activations come back as `NaN`.

```python
out = model(tokens, output_hidden_states=True)
for i, h in enumerate(out.hidden_states):
    assert torch.isfinite(h).all(), f"non-finite values at layer {i}"
```

Float32 is the fallback that always works and costs memory and speed.

## Scaling an intervention across layers

The residual stream's magnitude grows with depth, because every block adds its outputs into it. Each
block then divides its input by that magnitude before computing on it, so what a block responds to is
direction, and a perturbation matters in proportion to its size *relative* to the stream.

So an intervention expressed as an absolute size is a different intervention at every depth, and a
comparison across layers would be measuring depth. Express it as a fraction of the stream's length at
that layer:

```python
norm_L = cache[hook_name].norm(dim=-1).mean().item()   # measure once per layer
scale  = alpha * norm_L                                 # alpha is the fraction you chose
h = h + scale * v                                       # v has unit length
```

Measure `norm_L` on data that is not used for training or evaluation, or the scale has been set on
the data.
