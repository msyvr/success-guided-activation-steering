import torch
from functools import partial
from transformer_lens import HookedTransformer

from steering.patch import patch_resid


# Load Gemma 2 2B
model = HookedTransformer.from_pretrained("gemma-2-2b")

# Test ONLY Layer 12
layer = 12

# Temporary random vector
# This is only checking that the hook works.
steering = torch.randn(model.cfg.d_model, device=model.cfg.device)
steering = steering / steering.norm()

prompt = "Explain why the sky appears blue."

tokens = model.to_tokens(prompt)

hook_name = f"blocks.{layer}.hook_resid_post"

with model.hooks([
    (
        hook_name,
        partial(
            patch_resid,
            steering=steering,
            scale=0.025
        )
    )
]):
    output = model.generate(
        tokens,
        max_new_tokens=40
    )

print(model.to_string(output))
