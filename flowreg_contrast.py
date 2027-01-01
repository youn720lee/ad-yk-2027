"""Test whether a spatial feature contrast matters at its original Query positions."""
from contextlib import contextmanager

import torch


def contrast_direction(compact, roles):
    """Center a predicted image distribution and bound its squared norm by 1."""
    if compact.ndim != 2 or roles.ndim != 2 or len(compact) != len(roles):
        raise ValueError("Expected compact maps [B,V] and visual roles [B,S]")
    if compact.size(1) == 0:
        return torch.zeros_like(roles, dtype=torch.float32)
    pos = (roles > 0).long().cumsum(1).sub(1).clamp_min(0)
    query = roles == 2
    mass = compact.float().gather(1, pos).masked_fill(~query, 0.)
    # This form also works for unnormalized weights. No support means no edit.
    mean = mass.sum(1, keepdim=True) / query.sum(1, keepdim=True).clamp_min(1)
    norm = mass.norm(dim=1, keepdim=True)
    return ((mass - mean) / norm.clamp_min(1e-12)).masked_fill(~query, 0.)


def write_contrast(hidden, roles, patch_map, gate, *, destination=None):
    """H' = H + g w (w^T H), w = (p - uniform) / ||p||, applied once after Flow.

    Text, Reference, registers and the mean Query feature are unchanged. The
    diagnostic control writes the *same* vector with a different spatial pattern
    of equal norm. It never enters the training path.
    """
    if hidden.ndim != 3 or hidden.shape[:2] != roles.shape or gate.numel() != len(roles):
        raise ValueError("Expected hidden [B,S,D], roles [B,S] and one gate per image")
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        read = contrast_direction(patch_map, roles)
        write = read
        if destination is not None:
            alt = contrast_direction(destination, roles)
            write = alt * (read.norm(dim=1, keepdim=True) / alt.norm(dim=1, keepdim=True).clamp_min(1e-12))
        vector = torch.bmm(read[:, None], hidden.float())
        update = (write * gate.float().reshape(-1, 1))[:, :, None] * vector
        return (hidden.float() + update).to(hidden.dtype)


def rotate_query(patch_map, compact_roles):
    """Rotate the prediction 180 degrees on the Query grid, preserving its histogram."""
    q = compact_roles == 2
    rank = q.long().cumsum(1) - 1
    last = (compact_roles > 0).long().sum(1, keepdim=True) - 1
    return patch_map.gather(1, (last - rank).masked_fill(~q, 0)).masked_fill(~q, 0.)


@contextmanager
def use_patch_contrast(wrapper, *, control=None, damp=False, rotate=False):
    """External validation only. Observe the actual L4 endpoint before entering L5."""
    layer = wrapper.layers[int(wrapper.flowreg.config["layer_idx"]) + 1]
    calls = []

    def intervene(_module, args, kwargs):
        ctx = wrapper._active_ctx
        h = args[0] if args else kwargs["hidden_states"]
        if not ctx or h.size(1) == 1 or ctx.get("skip_velocity"):
            return
        if calls:
            raise ValueError("Expected one multimodal prefill")
        calls.append(True)
        sp = ctx["spatial_pred"]
        p, dest = (sp["patch_map"], None) if control is None else control(ctx)
        if rotate:
            dest = rotate_query(p, ctx["vis_roles_compact"])
        gate = sp["focus_gate"]
        z = write_contrast(h, ctx["visual_roles"], p, -gate if damp else gate, destination=dest)
        if args:
            return (z, *args[1:]), kwargs
        return args, dict(kwargs, hidden_states=z)

    handle = layer.register_forward_pre_hook(intervene, with_kwargs=True)
    try:
        yield calls
    finally:
        handle.remove()
