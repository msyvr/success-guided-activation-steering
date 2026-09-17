def patch_resid(resid, hook, steering, scale=1):
    """Return a patched residual stream without mutating the caller's tensor."""
    return resid + steering.to(device=resid.device, dtype=resid.dtype) * scale


def patch_hf_resid(module, inputs, output, *, steering, scale=1):
    """Hugging Face forward-hook adapter for ``model.model.layers[L]``."""
    hidden = output[0] if isinstance(output, tuple) else output
    patched = patch_resid(hidden, None, steering, scale)
    return (patched, *output[1:]) if isinstance(output, tuple) else patched
