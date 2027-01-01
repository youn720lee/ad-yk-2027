"""Move within-Query attention mass by changing values, without editing Q, K or attention masks."""
from contextlib import contextmanager

import torch


def transport_query_values(values, visual_roles, patch_map, focus_gate):
    """For a text query, change the conditional visual read a to (1-g)*a + g*p.

    patch_map is packed in Reference + Query order. A single pooled value
    per KV head suffices even for grouped-query attention. Only Query Image
    positions change. Rows with zero support are exact identities.
    """
    if values.ndim != 3 or values.shape[:2] != visual_roles.shape:
        raise ValueError("Expected [batch, sequence, kv_dim] and matching visual roles")
    if patch_map.ndim != 2 or len(patch_map) != len(values) or focus_gate.numel() != len(values):
        raise ValueError("Expected one spatial distribution and one gate per image")
    if patch_map.size(1) == 0:
        return values
    mask = visual_roles == 2
    indices = (visual_roles > 0).long().cumsum(1).sub(1).clamp_min(0)
    weights = patch_map.float().gather(1, indices).masked_fill(~mask, 0.)
    mass = weights.sum(1, keepdim=True)
    weights = weights / mass.clamp_min(1e-12)
    with torch.autocast(device_type=values.device.type, enabled=False):
        pooled = torch.bmm(weights[:, None], values.float())
        gate = focus_gate.float().reshape(-1, 1, 1) * (mass > 1e-12).unsqueeze(-1)
        changed = torch.lerp(values.float(), pooled, gate).to(values.dtype)
    return torch.where(mask[..., None], changed, values)


@contextmanager
def use_query_values(wrapper, *, control=None):
    """Install for one forward/generation, on the first layer after register injection.

    Provide an optional map control for external validation only. On cached
    decoding the prefill's transported values are already in the KV cache.
    """
    layer = int(wrapper.flowreg.config["layer_idx"]) + 1
    proj = wrapper.layers[layer].self_attn.v_proj
    calls = []

    def apply(_mod, _args, values):
        ctx = wrapper._active_ctx
        if not ctx or values.size(1) == 1 or ctx.get("skip_velocity"):
            return values
        if not ctx.get("spatial_pred") or "patch_map" not in ctx["spatial_pred"]:
            raise ValueError("Query value transport requires a live Flow spatial prediction")
        if calls:
            raise ValueError("Expected a single multimodal prefill per probe")
        calls.append(True)
        sp = ctx["spatial_pred"]
        p = sp["patch_map"] if control is None else control(ctx)
        return transport_query_values(values, ctx["visual_roles"], p, sp["focus_gate"])

    handle = proj.register_forward_hook(apply)
    try:
        yield calls
    finally:
        handle.remove()
