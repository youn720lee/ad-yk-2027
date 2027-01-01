"""Spatial label marginalization, the patch delta, and standalone decoder probes."""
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


def region_logits(patch_map, coords, query):
    """Marginalize the SAME patch density over the row-major 3x3 regions.

    A patch on a boundary distributes mass by intersection area, even for a
    grid not divisible by three. The model uses no option text or GT here.
    """
    if not patch_map.size(1):
        return patch_map.new_zeros((len(patch_map), 9), dtype=torch.float32)
    with torch.autocast(device_type=patch_map.device.type, enabled=False):
        xy = coords.float()
        cell = 2 * xy.masked_fill(~query[..., None], 1.).amin(1, keepdim=True)
        edges = torch.arange(4, device=xy.device, dtype=xy.dtype) / 3
        lo = (xy - cell / 2)[..., None].maximum(edges[:-1])
        hi = (xy + cell / 2)[..., None].minimum(edges[1:])
        fraction = (hi - lo).clamp_min(0) / cell[..., None].clamp_min(1e-12)
        x, y = fraction.unbind(2)
        area = (y.unsqueeze(3) * x.unsqueeze(2)).flatten(2)
        p = patch_map.float().masked_fill(~query, 0.)
        bins = (p[..., None] * area).sum(1)
        return bins.clamp_min(1e-12).log()


def write_patch_delta(hidden, roles, patch_map, prior, gate):
    """Add only the change in local contrast due to the paired residual.

    With centered, bounded directions x (after scatter) and y (before),
    apply H + g (xx^T - yy^T) H. The sum/difference form gives exact
    identity when x=y and never materializes a square sequence matrix.
    """
    if hidden.ndim != 3 or hidden.shape[:2] != roles.shape or gate.numel() != len(roles):
        raise ValueError("Expected hidden [B,S,D], roles [B,S] and one gate per row")
    if prior.shape != patch_map.shape:
        raise ValueError("Patch posterior and prior must have the same packed shape")
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        x = contrast_direction(patch_map, roles)
        y = contrast_direction(prior, roles)
        basis = torch.stack((x - y, (x + y) * .5), dim=1)
        h = hidden.float()
        pair = torch.bmm(basis, h).flip(1) * gate.float().reshape(-1, 1, 1)
        return torch.baddbmm(h, basis.transpose(1, 2), pair).to(hidden.dtype)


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
