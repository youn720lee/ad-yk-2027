"""Mid-Layer Privileged Register Flow Matching (FlowReg v1 & v2) for Qwen3-VL.

Implements one unified architecture supporting four strictly controlled modes:
- ``oracle``: Step-0 zero-training upper bound (inject frozen self-teacher targets x_1).
- ``static``: Trainable registers + cross-attention block with QA loss only (lambda=0).
- ``mse``   : Identical parameter capacity trained with 1-step deterministic L2 alignment.
- ``flow``  : Proposed Rectified Flow Matching ODE transporting registers from initial
              full-image states H_R^(l) (or Gaussian prior) onto the frozen LLM's native
              defect-focused semantic-visual manifold x_1^(l).

FlowReg v2 (Anti-Collapse Null-Equilibrium Factorized Register Flow) adds three tightly
coupled mathematical properties inside the same Layer-l operator (100% backward compatible
with v1 checkpoints via default config values ``use_gate=False, num_slots=1``):
1. Question-Conditioned Visual-Aware Transport Gate ``g_theta(H_V^role, q) in [0, 1]^K``:
   modulates the ODE velocity ``dx/dt = g_theta * v_theta(...)`` so object-understanding
   queries (OA/OC) and normal regions stay on the frozen backbone's identity manifold.
2. 4-Slot Factorized Register Subspaces (``num_slots=4``, K = 4 x 6 tokens):
   explicitly partitions Status / Spatial / Geometry / Photometry subspaces with learned
   slot embeddings and exact per-slot teacher tokenization.
3. Anti-Collapse Regularization & Diagnostics:
   inter-slot orthogonality loss, class-aware cross-sample EMA dispersion bank, and
   Shannon effective rank (``erank``) monitoring to prevent Register Mode Collapse.
"""
from collections import deque
from contextlib import contextmanager
import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from flowreg_action import FlowAction
from flowreg_contrast import region_logits, write_patch_delta


MODES = ("oracle", "static", "mse", "flow")
SOURCES = ("bridge", "noise")
SOLVERS = ("euler", "heun")
SLOT_KEYS = ("status", "spatial", "geometry", "photometry")
REGIONS_9 = (
    "top left", "top center", "top right",
    "middle left", "center", "middle right",
    "bottom left", "bottom center", "bottom right",
)


def subspace_slices(num_registers):
    """Partition K >= 3 registers into 3 Platonic subspaces: (R_eq, R_sp, R_mo)."""
    k_len = int(num_registers)
    if k_len < 3:
        return ((0, k_len),)
    k1 = max(1, k_len // 3)
    k2 = min(k_len - 1, max(k1 + 1, 2 * (k_len // 3)))
    return ((0, k1), (k1, k2), (k2, k_len))


def resolve_region_9_index(location=None, bbox_norm=None):
    """Map canonical 3x3 region text or [0, 1000] bbox center to an index in {0..8} (or None)."""
    loc_s = str(location or "").strip().lower().replace("-", " ").replace("_", " ")
    loc_s = " ".join(loc_s.split())
    if loc_s:
        if loc_s in ("middle", "middle center", "centre", "central"):
            return 4
        # Match compound labels before the standalone "center". In grid
        # order, "center" otherwise absorbs every "bottom center" target.
        if loc_s in REGIONS_9:
            return REGIONS_9.index(loc_s)
        for name in sorted(REGIONS_9, key=len, reverse=True):
            if re.search(r"\b" + re.escape(name) + r"\b", loc_s):
                return REGIONS_9.index(name)
    if isinstance(bbox_norm, (list, tuple)) and len(bbox_norm) == 4:
        x1, y1, x2, y2 = [float(v) for v in bbox_norm]
        scale = 1000.0 if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5 else 1.0
        cx = min(0.9999, max(0.0, 0.5 * (x1 + x2) / scale))
        cy = min(0.9999, max(0.0, 0.5 * (y1 + y2) / scale))
        return 3 * int(3.0 * cy) + int(3.0 * cx)
    return None


class _StopAfterLayer(Exception):
    """Internal control-flow signal to stop frozen teacher extraction right after layer l."""


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def sinusoidal_timestep_embedding(t, dim):
    """Standard sinusoidal embedding for continuous flow time t in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _modulate(x, shift, scale):
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def validate_shared_defect_evidence(*, mode="flow", num_registers=24, num_blocks=4, platonic_subspaces=False, **_):
    if mode != "flow" or not platonic_subspaces or int(num_registers) != 24 or int(num_blocks) < 2:
        raise ValueError("Shared Defect Evidence requires mode='flow', platonic_subspaces=True, K=24 and num_blocks >= 2")


def validate_patch_contribution(*, mode, platonic_subspaces, use_l0_comparison, num_registers, num_blocks,
                                shared_defect_evidence=False, **_):
    if shared_defect_evidence:
        raise ValueError("Patch contribution and Shared Defect Evidence are mutually exclusive")
    if mode != "flow" or not platonic_subspaces or not use_l0_comparison or num_registers != 24 or num_blocks < 2:
        raise ValueError("Patch contribution requires flow, Platonic subspaces, L0 comparison, K=24 and >=2 blocks")


def _patch_contribution(attention, residual, coords, query_mask):
    """Leave one aligned Query residual out of the fixed-attention local comparison.

    Returns the normalized map, a fallback flag and the moment-matched box (cx, cy, w, h).
    Neither the matching nor the attention is recomputed for individual deletions.
    """
    a = attention.float() * query_mask
    mass = a.sum(-1, keepdim=True)
    supported = mass > 1e-12
    a = torch.where(supported, a / mass.clamp_min(1e-12), 0.)
    z = a.unsqueeze(-1) * residual.float()
    # ||d||² - ||d - z_i||² for all patches, d = sum(z_i).
    scores = (z * (2 * z.sum(1, keepdim=True) - z)).sum(-1).relu()
    total = scores.sum(-1, keepdim=True)
    fallback = total <= 1e-12
    p = torch.where(fallback, a, scores / total.clamp_min(1e-12))
    return p, fallback.squeeze(-1), _patch_box(p, coords, query_mask, supported)


def _patch_box(p, coords, query_mask, supported):
    # Query coordinates are cell centers. Use the full grid, even under Top-K.
    cell = 2 * coords.masked_fill(~query_mask.unsqueeze(-1), 1.0).amin(1)
    center = (p.unsqueeze(-1) * coords).sum(1)
    variance = (p.unsqueeze(-1) * (coords - center[:, None]).square()).sum(1)
    extent = (12 * variance + cell.square()).clamp_min(1e-12).sqrt().clamp_max(1.)
    box = torch.cat((center, extent), -1)
    return torch.where(supported, box, box.new_tensor([0.5, 0.5, 1., 1.]))


def _scatter_scores(a, x):
    """Leave-one-out drop in weighted scatter for each Spatial row.

    a: [B,8,V] normalized on visible Query patches, x: [B,V,D] residuals.
    Refit the mean after a deletion, retaining the other original weights.
    Use batched products to avoid materializing [B,8,V,D].
    """
    mu = a @ x
    dist2 = (x.square().sum(-1)[:, None] + mu.square().sum(-1, keepdim=True)
             - 2 * (mu @ x.transpose(-1, -2))).clamp_min(0)
    score = a * dist2 / (1 - a).clamp_min(1e-7)
    # At the largest weight, subtracting nearly identical norms and dividing
    # by 1-a can lose precision. Use the equivalent two-group scatter there.
    idx = a.argmax(-1, keepdim=True)
    rest = a.scatter(-1, idx, 0.)
    mass = rest.sum(-1, keepdim=True)
    xi = x.gather(1, idx.expand(-1, -1, x.size(-1)))
    mean_rest = (rest @ x) / mass.clamp_min(1e-12)
    top = a.gather(-1, idx) * mass * (xi - mean_rest).square().sum(-1, keepdim=True)
    return torch.where(mass > 1e-12, score.scatter(-1, idx, top), 0.)


def _paired_scatter(attention, residual, coords, query_mask):
    """Pool unnormalized scores for one Box, retain one read per Morphology row."""
    dtype = torch.float64 if residual.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=residual.device.type, enabled=False):
        weights = attention.to(dtype) * query_mask[:, None]
        mass = weights.sum(-1, keepdim=True)
        a = torch.where(mass > 1e-12, weights / mass.clamp_min(1e-12), 0.)
        # Translate before computing squared distances for numerical stability.
        # Subtract a valid patch first so a constant residual gives exact zeros.
        x = residual.to(dtype)
        first = query_mask.long().argmax(1)[:, None, None]
        valid = query_mask.unsqueeze(-1)
        x = (x - x.gather(1, first.expand(-1, 1, x.size(-1)))) * valid
        x = (x - x.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)) * valid
        scores = _scatter_scores(a, x)
        row_mass = scores.sum(-1, keepdim=True)
        paired = torch.where(row_mass > 1e-12, scores / row_mass.clamp_min(1e-12), 0.)
        merged = scores.sum(1)
        total = merged.sum(-1, keepdim=True)
        fallback = total <= 1e-12
        base = weights.mean(1)
        base_mass = base.sum(-1, keepdim=True)
        supported = base_mass > 1e-12
        base = torch.where(supported, base / base_mass.clamp_min(1e-12), 0.)
        p = torch.where(fallback, base, merged / total.clamp_min(1e-12))
        box = _patch_box(p, coords, query_mask, supported | ~fallback)
        return p, fallback.squeeze(-1), box, paired


def _read_morphology(probs, query_mask, focus_gate, patch_map):
    """Mix visible Query mass with shared [B,V] or paired [B,8,V] maps."""
    start = 2 * probs.size(-2) // 3
    if query_mask.size(-2) > 1:
        query_mask = query_mask[..., start:, :]
    rows = probs[..., start:, :]
    query = rows * query_mask
    maps = patch_map[:, None, :] if patch_map.ndim == 2 else patch_map
    weights = maps[:, None] * query_mask
    mass = weights.sum(-1, keepdim=True)
    weights = weights / mass.clamp_min(1e-12)
    gate = focus_gate[:, None, None, None] * (mass > 1e-12)
    updated = rows + gate * (query.sum(-1, keepdim=True) * weights - query)
    return torch.cat((probs[..., :start, :], updated.to(probs.dtype)), dim=-2)


def _shared_defect_evidence(logits, probs, query_mask, focus_gate):
    """Redistribute post-zoom Query mass using agreement measured BEFORE zoom.

    logits/probs: [B, H, 24, V]. query_mask: [B, 1, 1 or 24, V], including
    padding and any per-register exclusions. Only the agreement is detached.
    """
    with torch.no_grad():
        # A row without Query keys contributes zero, even for a fully masked image.
        raw = logits.float().masked_fill(~query_mask, torch.finfo(torch.float32).min)
        maps = raw.softmax(dim=-1) * query_mask
        eq, sp, mo = (group.mean(dim=-2, keepdim=True) for group in maps.chunk(3, dim=-2))
        weight = (torch.minimum(sp, mo) - eq).relu() * focus_gate[:, None, None, None]

    start = logits.size(-2) // 3
    if query_mask.size(-2) > 1:
        query_mask = query_mask[..., start:, :]
        weight = weight * query_mask
    rows = probs[..., start:, :]
    query = rows * query_mask
    # sum(weight) <= 1. Add and remove equal mass within each visible Query row.
    delta = query.sum(-1, keepdim=True) * weight - weight.sum(-1, keepdim=True) * query
    return torch.cat((probs[..., :start, :], (rows + delta).to(probs.dtype)), dim=-2)


class AdaLNFlowBlock(nn.Module):
    """Lightweight AdaLN-Zero block: register self-attn -> [optional prompt cross-attn] -> visual cross-attn -> FFN."""

    def __init__(self, dim, num_heads=8, mlp_ratio=2.5, use_prompt_attn=False):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"flow_dim {dim} must be divisible by num_heads {num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_prompt_attn = bool(use_prompt_attn)

        self.norm1 = RMSNorm(dim)
        self.self_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.self_out = nn.Linear(dim, dim, bias=False)

        if self.use_prompt_attn:
            self.norm_prompt = RMSNorm(dim)
            self.norm_prompt_kv = RMSNorm(dim)
            self.prompt_q = nn.Linear(dim, dim, bias=False)
            self.prompt_kv = nn.Linear(dim, 2 * dim, bias=False)
            self.prompt_out = nn.Linear(dim, dim, bias=False)
        else:
            self.norm_prompt = None
            self.norm_prompt_kv = None
            self.prompt_q = None
            self.prompt_kv = None
            self.prompt_out = None

        self.norm2 = RMSNorm(dim)
        self.norm_vis = RMSNorm(dim)
        self.cross_q = nn.Linear(dim, dim, bias=False)
        self.cross_kv = nn.Linear(dim, 2 * dim, bias=False)
        self.cross_out = nn.Linear(dim, dim, bias=False)

        self.norm3 = RMSNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden, bias=False),
            nn.SiLU(),
            nn.Linear(hidden, dim, bias=False),
        )

        # Keep shifts/scales at 0 and small nonzero gates (0.1) so cross-attention features
        # reach out_proj on step 1 while out_proj=0 guarantees exact v_theta == 0 at step 0.
        n_mod = 12 if self.use_prompt_attn else 9
        gate_slots = (2, 5, 8, 11) if self.use_prompt_attn else (2, 5, 8)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, n_mod * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        with torch.no_grad():
            for gate_slot in gate_slots:
                self.ada[1].bias[gate_slot * dim : (gate_slot + 1) * dim].fill_(0.1)

    def _mha(self, q, k, v, key_mask=None, evidence=None, return_spatial=False):
        bsz, nq, _ = q.shape
        nk = k.shape[1]
        q = q.view(bsz, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if key_mask is not None:
            if key_mask.ndim == 2:
                attn_mask = key_mask[:, None, None, :]
            elif key_mask.ndim == 3:
                attn_mask = key_mask[:, None, :, :]
            elif key_mask.ndim == 4:
                attn_mask = key_mask
            else:
                raise ValueError(f"Unsupported key_mask ndim={key_mask.ndim}")
        additive = attn_mask is not None and torch.is_floating_point(attn_mask)
        if additive or return_spatial:
            # Use the same probabilities for the visual read and the pre-zoom Spatial map.
            # cuBLAS also avoids Blackwell CUTLASS FMHA hangs on float additive zoom masks.
            logits = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.head_dim)))
            if additive:
                probs = torch.softmax(logits + attn_mask.to(dtype=q.dtype), dim=-1)
            elif attn_mask is not None:
                masked = logits.float().masked_fill(~attn_mask, torch.finfo(torch.float32).min)
                probs = masked.softmax(-1) * attn_mask
            else:
                probs = logits.float().softmax(-1)
            if evidence is not None:
                visible, gate, patch_map = evidence
                if patch_map is not None:
                    probs = _read_morphology(probs, visible, gate, patch_map)
                else:
                    probs = _shared_defect_evidence(logits, probs, visible, gate)
            out = torch.matmul(probs.to(v.dtype), v)
            if return_spatial:
                _, (start, end), _ = subspace_slices(nq)
                return out.transpose(1, 2).contiguous().view(bsz, nq, self.dim), probs[:, :, start:end]
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return out.transpose(1, 2).contiguous().view(bsz, nq, self.dim)

    def forward(self, x, cond, vis_kv, vis_mask=None, prompt_kv=None, prompt_mask=None, evidence=None,
                return_spatial=False):
        if self.use_prompt_attn:
            s1, sc1, g1, sp, scp, gp, s2, sc2, g2, s3, sc3, g3 = self.ada(cond).chunk(12, dim=-1)
        else:
            s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada(cond).chunk(9, dim=-1)

        # 1. Self-attention among the K register tokens
        h = _modulate(self.norm1(x), s1, sc1)
        q, k, v = self.self_qkv(h).chunk(3, dim=-1)
        x = x + g1.unsqueeze(1) * self.self_out(self._mha(q, k, v))

        # 1b. Task-agnostic user-prompt cross-attention
        if self.use_prompt_attn and prompt_kv is not None and prompt_kv.shape[1] > 0:
            has_p = prompt_mask.any(dim=1) if prompt_mask is not None else torch.ones((x.shape[0],), device=x.device, dtype=torch.bool)
            if has_p.any():
                safe_mask = prompt_mask.clone() if prompt_mask is not None else None
                if safe_mask is not None and (~has_p).any():
                    safe_mask[~has_p, 0] = True
                hp = _modulate(self.norm_prompt(x), sp, scp)
                qp = self.prompt_q(hp)
                kp, vp = self.prompt_kv(self.norm_prompt_kv(prompt_kv)).chunk(2, dim=-1)
                p_delta = self.prompt_out(self._mha(qp, kp, vp, key_mask=safe_mask))
                x = x + (gp * has_p.float().unsqueeze(-1)).unsqueeze(1) * p_delta

        # 2. Cross-attention from K registers to visual tokens [H_ref, H_query] (optionally Dual-Focus Global + Top-K)
        attention = None
        if vis_kv is not None and vis_kv.shape[1] > 0:
            h = _modulate(self.norm2(x), s2, sc2)
            q = self.cross_q(h)
            kv = self.cross_kv(self.norm_vis(vis_kv))
            k, v = kv.chunk(2, dim=-1)
            visual = self._mha(q, k, v, key_mask=vis_mask, evidence=evidence, return_spatial=return_spatial)
            if return_spatial:
                visual, attention = visual
            x = x + g2.unsqueeze(1) * self.cross_out(visual)

        # 3. Feed-forward network
        h = _modulate(self.norm3(x), s3, sc3)
        x = x + g3.unsqueeze(1) * self.ffn(h)
        return (x, attention) if return_spatial else x


def _pool_role_visual_summary(vis_encoded, vis_roles=None, vis_mask=None):
    """Pool query mean and (query - ref) visual difference in flow_dim space."""
    bsz, n_vis, dim = vis_encoded.shape
    device = vis_encoded.device
    if n_vis == 0:
        z = torch.zeros((bsz, dim), device=device, dtype=torch.float32)
        return z, z

    v = vis_encoded.float()
    if vis_roles is None:
        if vis_mask is not None:
            w = vis_mask.float().unsqueeze(-1)
            q_mean = (v * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        else:
            q_mean = v.mean(dim=1)
        return q_mean, torch.zeros_like(q_mean)

    valid = vis_mask if vis_mask is not None else torch.ones((bsz, n_vis), device=device, dtype=torch.bool)
    q_mask = ((vis_roles == 2) & valid).float().unsqueeze(-1)
    r_mask = ((vis_roles == 1) & valid).float().unsqueeze(-1)
    any_mask = valid.float().unsqueeze(-1)

    q_cnt = q_mask.sum(dim=1)
    r_cnt = r_mask.sum(dim=1)
    any_mean = (v * any_mask).sum(dim=1) / any_mask.sum(dim=1).clamp_min(1.0)
    q_mean = torch.where(q_cnt > 0, (v * q_mask).sum(dim=1) / q_cnt.clamp_min(1.0), any_mean)
    r_mean = (v * r_mask).sum(dim=1) / r_cnt.clamp_min(1.0)
    vis_diff = torch.where(r_cnt > 0, q_mean - r_mean, torch.zeros_like(q_mean))
    return q_mean, vis_diff


def _normalized_2d_coords(n_tok, grid_hw=None, device=None):
    """Build normalized 2D patch coordinates (u, v) in [-1, 1]^2 for a visual span of length n_tok."""
    n_tok = int(n_tok)
    if n_tok <= 0:
        return torch.zeros((0, 2), device=device, dtype=torch.float32)
    if (
        grid_hw is not None
        and len(grid_hw) == 2
        and int(grid_hw[0]) > 0
        and int(grid_hw[1]) > 0
        and int(grid_hw[0]) * int(grid_hw[1]) == n_tok
    ):
        gh, gw = int(grid_hw[0]), int(grid_hw[1])
    else:
        gh = max(1, int(round(math.sqrt(n_tok))))
        gw = max(1, math.ceil(n_tok / gh))
    ys = (2.0 * torch.arange(gh, device=device, dtype=torch.float32) + 1.0) / float(gh) - 1.0
    xs = (2.0 * torch.arange(gw, device=device, dtype=torch.float32) + 1.0) / float(gw) - 1.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)[:n_tok]


def build_2d_fourier_features(coords_2d, num_bands=8):
    """Encode 2D patch coordinates (u, v) in [-1, 1]^2 into [N, 2 + 4*num_bands] multiscale Fourier features."""
    c = coords_2d.float()
    if c.shape[0] == 0:
        return torch.zeros((0, 2 + 4 * int(num_bands)), device=c.device, dtype=torch.float32)
    exps = 0.5 * torch.arange(int(num_bands), device=c.device, dtype=torch.float32)
    freqs = (2.0 ** exps) * math.pi  # [F]
    ang_u = c[:, 0:1] * freqs.unsqueeze(0)
    ang_v = c[:, 1:2] * freqs.unsqueeze(0)
    return torch.cat([c, torch.sin(ang_u), torch.cos(ang_u), torch.sin(ang_v), torch.cos(ang_v)], dim=-1)


def build_query_patch_coords_01(bsz, max_v, vis_roles=None, vis_mask=None, span_grids=None, device=None):
    """Build [B, max_V, 2] Query patch coordinates in [0, 1]^2 + [B, max_V] boolean Query mask."""
    coords = torch.zeros((int(bsz), int(max_v), 2), device=device, dtype=torch.float32)
    q_valid = torch.zeros((int(bsz), int(max_v)), device=device, dtype=torch.bool)
    if max_v <= 0:
        return coords, q_valid
    valid = (
        vis_mask.bool()
        if (vis_mask is not None and vis_mask.shape == (int(bsz), int(max_v)))
        else torch.ones((int(bsz), int(max_v)), device=device, dtype=torch.bool)
    )
    for b in range(int(bsz)):
        g_info = span_grids[b] if (span_grids is not None and b < len(span_grids)) else None
        q_hw = g_info.get("qry") if isinstance(g_info, dict) else None
        if vis_roles is not None:
            q_idx = ((vis_roles[b] == 2) & valid[b]).nonzero(as_tuple=False).squeeze(-1)
        else:
            q_idx = valid[b].nonzero(as_tuple=False).squeeze(-1)
        nq = int(q_idx.numel())
        if nq > 0:
            pq_01 = 0.5 * (_normalized_2d_coords(nq, grid_hw=q_hw, device=device) + 1.0)
            coords[b, q_idx] = pq_01.clamp(0.0, 1.0)
            q_valid[b, q_idx] = True
    return coords, q_valid


def apply_latent_patch_perturbation(h0, visual_roles, span_grids=None, latent_ops=None):
    """Seam-free post-ViT 2D patch-grid compositional perturbation (omission / duplication / misplacement).

    Operates directly on Layer-0 visual token embeddings `h0` (never pixels!), producing zero CutPaste
    edge artifacts while exposing consistent structural/count anomalies to both FlowReg and Layers 0..35.
    """
    if latent_ops is None or visual_roles is None or not any(op is not None for op in latent_ops):
        return h0
    bsz = h0.shape[0]
    dim = h0.shape[-1]
    out = h0.clone()
    for b in range(min(bsz, len(latent_ops))):
        spec = latent_ops[b]
        if not spec:
            continue
        q_idx = (visual_roles[b] == 2).nonzero(as_tuple=False).squeeze(-1)
        nq = int(q_idx.numel())
        if nq < 9:
            continue
        g_info = span_grids[b] if (span_grids is not None and b < len(span_grids)) else None
        q_hw = g_info.get("qry") if isinstance(g_info, dict) else None
        if (
            q_hw is not None
            and len(q_hw) == 2
            and int(q_hw[0]) >= 3
            and int(q_hw[1]) >= 3
            and int(q_hw[0]) * int(q_hw[1]) == nq
        ):
            gh, gw = int(q_hw[0]), int(q_hw[1])
        else:
            gh = max(3, int(round(math.sqrt(nq))))
            gw = max(3, nq // gh)
        usable = gh * gw
        if usable > nq or gh < 3 or gw < 3:
            continue

        hq_flat = h0[b, q_idx[:usable]].clone()
        grid = hq_flat.view(gh, gw, dim)

        def _box_to_rc(box_1000, bh_force=None, bw_force=None):
            x1, y1, x2, y2 = [float(v) for v in box_1000]
            c1 = min(gw - 1, max(0, int(round(x1 * gw / 1000.0))))
            r1 = min(gh - 1, max(0, int(round(y1 * gh / 1000.0))))
            if bh_force is not None and bw_force is not None:
                bh, bw = min(gh, max(1, int(bh_force))), min(gw, max(1, int(bw_force)))
            else:
                c2_raw = min(gw, max(c1 + 1, int(round(x2 * gw / 1000.0))))
                r2_raw = min(gh, max(r1 + 1, int(round(y2 * gh / 1000.0))))
                bw = min(max(1, gw // 2), max(1, c2_raw - c1))
                bh = min(max(1, gh // 2), max(1, r2_raw - r1))
            r1 = min(max(0, r1), gh - bh)
            c1 = min(max(0, c1), gw - bw)
            return r1, r1 + bh, c1, c1 + bw

        op_kind = str(spec.get("op", "omission"))
        dr1, dr2, dc1, dc2 = _box_to_rc(spec["dst_box"])
        bh, bw = dr2 - dr1, dc2 - dc1
        sr1, sr2, sc1, sc2 = _box_to_rc(spec["src_box"], bh_force=bh, bw_force=bw)

        if op_kind == "omission":
            # Replace foreground component block with clean background tokens from the same real image
            bg_block = h0[b, q_idx[:usable]].view(gh, gw, dim)[sr1:sr2, sc1:sc2].clone()
            grid[dr1:dr2, dc1:dc2] = bg_block
        elif op_kind == "duplication":
            # Duplicate a clean foreground component block onto another region (triggers MassL0 excess)
            fg_block = h0[b, q_idx[:usable]].view(gh, gw, dim)[sr1:sr2, sc1:sc2].clone()
            grid[dr1:dr2, dc1:dc2] = fg_block
        elif op_kind == "misplacement":
            # Swap two blocks inside the query grid (preserves appearance while violating spatial layout)
            src_blk = h0[b, q_idx[:usable]].view(gh, gw, dim)[sr1:sr2, sc1:sc2].clone()
            dst_blk = h0[b, q_idx[:usable]].view(gh, gw, dim)[dr1:dr2, dc1:dc2].clone()
            grid[dr1:dr2, dc1:dc2] = src_blk
            grid[sr1:sr2, sc1:sc2] = dst_blk

        out[b, q_idx[:usable]] = grid.reshape(usable, dim)
    return out


def _resolve_span_grid_hw(thw_row, n_tok):
    """Infer exact merged LLM visual token (H, W) grid from Qwen3-VL image_grid_thw = [T, H_g, W_g]."""
    if thw_row is None or int(n_tok) <= 0:
        return None
    t_g, h_g, w_g = int(thw_row[0]), int(thw_row[1]), int(thw_row[2])
    if t_g != 1 or h_g <= 0 or w_g <= 0:
        return None
    raw_patches = h_g * w_g
    ratio = raw_patches / float(n_tok)
    merge = max(1, int(round(math.sqrt(max(1.0, ratio)))))
    if (h_g % merge == 0) and (w_g % merge == 0):
        gh, gw = h_g // merge, w_g // merge
        if gh * gw == int(n_tok):
            return (gh, gw)
    return None


def _mad_outlier_zscore(vals_1d):
    """Dimensionless outlier-centered MAD z-score `[N]` (`0` at median; exact `0` when `N < 4`)."""
    if vals_1d.numel() < 4:
        return torch.zeros_like(vals_1d)
    med = vals_1d.median()
    mad = (vals_1d - med).abs().median()
    return (vals_1d - med) / (1.4826 * mad + 1e-5)


def _affine_debiased_2d_displacement(p_src, matched_p_dst):
    """Robust IRLS affine- & softmax-shrinkage-invariant 2D structural displacement `[H, N, 2]`.

    Cancels finite-temperature softmax shrinkage toward the image centroid as well as global 2D
    translation, scale, rotation, and aspect shift between Random 1-Shot Reference and Query,
    using Cauchy-IRLS inlier reweighting so localized swapped/shifted parts do not tilt the fit.
    """
    n_pts = int(p_src.shape[0])
    n_heads = int(matched_p_dst.shape[0])
    p_b = p_src.unsqueeze(0).expand(n_heads, n_pts, 2)  # [H, N, 2]

    def _solve_weighted(weights_hn):
        w_sum = weights_hn.sum(dim=1, keepdim=True).clamp_min(1e-6)
        w_norm = weights_hn / w_sum  # [H, N]
        mu_p = (w_norm.unsqueeze(-1) * p_b).sum(dim=1, keepdim=True)  # [H, 1, 2]
        mu_m = (w_norm.unsqueeze(-1) * matched_p_dst).sum(dim=1, keepdim=True)  # [H, 1, 2]
        p_c = p_b - mu_p
        m_c = matched_p_dst - mu_m
        w_scaled = w_norm * float(max(1, n_pts))
        u = p_c[..., 0]
        v = p_c[..., 1]
        wu = w_scaled * u
        wv = w_scaled * v
        g00 = (wu * u).sum(dim=1) + 1e-3
        g01 = (wu * v).sum(dim=1)
        g11 = (wv * v).sum(dim=1) + 1e-3
        det = (g00 * g11 - g01 * g01).clamp_min(1e-6)
        inv00 = (g11 / det).unsqueeze(-1)
        inv01 = (-g01 / det).unsqueeze(-1)
        inv11 = (g00 / det).unsqueeze(-1)
        rhs0 = (wu.unsqueeze(-1) * m_c).sum(dim=1)
        rhs1 = (wv.unsqueeze(-1) * m_c).sum(dim=1)
        a0 = inv00 * rhs0 + inv01 * rhs1
        a1 = inv01 * rhs0 + inv11 * rhs1
        pred_m = u.unsqueeze(-1) * a0.unsqueeze(1) + v.unsqueeze(-1) * a1.unsqueeze(1)
        return m_c - pred_m

    w_init = torch.ones((n_heads, n_pts), device=p_src.device, dtype=torch.float32)
    res = _solve_weighted(w_init)
    if n_pts < 6:
        return res
    for _ in range(2):
        mag = res.detach().norm(dim=-1)  # [H, N]
        med = mag.median(dim=-1, keepdim=True).values
        mad = (mag - med).abs().median(dim=-1, keepdim=True).values
        z_out = (mag - med).clamp_min(0.0) / (1.4826 * mad + 1e-4)
        w_inlier = 1.0 / (1.0 + z_out.pow(2))
        res = _solve_weighted(w_inlier)
    return res


class CrossImageComparisonBlock(nn.Module):
    """Trainable L0 post-ViT Cross-Image Comparison Attention (O(N) Flash/SDPA memory).

    Supports legacy unidirectional (`Query - Attn(Query, Ref)`), symmetric bidirectional
    (`Query <-> Ref`), and 2D geometry-aware alignment (`spatial_geom=True`):
      1. Mean-centered bidirectional appearance residuals (`D - mean(D)`): cancels global
         pose/illumination floor on multi-view normal images while sharpening local defects.
      2. Translation-invariant 2D spatial displacement residuals (`Delta_p - mean(Delta_p)`):
         computed in O(N) inside the same FlashAttention value tensor (`head_dim = app + 2`),
         capturing misaligned, opened, deformed, or misplaced components with intact textures.
      3. Global compositional moment shift (`Delta_mu, Delta_sigma`): captures component count
         and proportion mismatches (missing/extra parts).
    Cleanly outputs 0 when no reference image is present (single-image VISION samples).
    """

    def __init__(
        self,
        hidden_size,
        out_dim,
        cmp_dim=512,
        num_heads=8,
        bidirectional=False,
        spatial_geom=False,
        robust_snr=False,
        mass_conservation=False,
        self_context=False,
        spatial_mass=False,
    ):
        super().__init__()
        if cmp_dim % num_heads != 0:
            raise ValueError(f"cmp_dim ({cmp_dim}) must be divisible by num_heads ({num_heads})")
        self.cmp_dim = int(cmp_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.cmp_dim // self.num_heads
        self.bidirectional = bool(bidirectional)
        self.spatial_geom = bool(spatial_geom)
        self.robust_snr = bool(robust_snr)
        self.mass_conservation = bool(mass_conservation)
        self.self_context = bool(self_context)
        self.spatial_mass = bool(spatial_mass)
        if self.spatial_geom and self.head_dim < 4:
            raise ValueError(f"spatial_geom requires head_dim >= 4, got {self.head_dim}")

        self.norm = RMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, self.cmp_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.cmp_dim, bias=False)
        if self.robust_snr:
            # Johnson-Lindenstrauss isometric init (W_K = W_Q orthogonal) preserves ViT correspondence from Step 0
            with torch.no_grad():
                nn.init.orthogonal_(self.q_proj.weight, gain=2.0)
                self.k_proj.weight.copy_(self.q_proj.weight)

        if self.spatial_geom:
            self.app_head_dim = self.head_dim - 2
            self.app_dim = self.num_heads * self.app_head_dim
            self.comp_dim = min(32, self.cmp_dim)
            self.v_proj = nn.Linear(hidden_size, self.app_dim, bias=False)
            self.pos_qk = nn.Linear(2, self.cmp_dim, bias=False)
            nn.init.normal_(self.pos_qk.weight, mean=0.0, std=0.02)
            self.comp_proj = nn.Linear(2 * self.app_dim, self.comp_dim, bias=False)
            fuse_in_dim = 2 * self.cmp_dim + self.comp_dim
        else:
            self.app_head_dim = self.head_dim
            self.app_dim = self.cmp_dim
            self.comp_dim = 0
            self.v_proj = nn.Linear(hidden_size, self.cmp_dim, bias=False)
            self.pos_qk = None
            self.comp_proj = None
            fuse_in_dim = 2 * self.cmp_dim

        self.fuse = nn.Sequential(
            nn.Linear(fuse_in_dim, self.cmp_dim),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(self.cmp_dim, out_dim, bias=False)
        # Exact zero initialization so Step 0 remains an exact identity matching Baseline
        nn.init.zeros_(self.out_proj.weight)

        if self.self_context:
            self.self_q_proj = nn.Linear(hidden_size, self.cmp_dim, bias=False)
            self.self_k_proj = nn.Linear(hidden_size, self.cmp_dim, bias=False)
            with torch.no_grad():
                nn.init.orthogonal_(self.self_q_proj.weight, gain=2.0)
                self.self_k_proj.weight.copy_(self.self_q_proj.weight)
            self.self_fuse = nn.Sequential(
                nn.Linear(2 * self.app_dim, self.cmp_dim),
                nn.SiLU(),
            )
        else:
            self.self_q_proj = None
            self.self_k_proj = None
            self.self_fuse = None

        if self.bidirectional:
            self.fuse_ref = nn.Sequential(
                nn.Linear(fuse_in_dim, self.cmp_dim),
                nn.SiLU(),
            )
            self.out_proj_ref = nn.Linear(self.cmp_dim, out_dim, bias=False)
            nn.init.zeros_(self.out_proj_ref.weight)
        else:
            self.fuse_ref = None
            self.out_proj_ref = None

        if self.mass_conservation:
            mass_hid = max(32, self.cmp_dim // 4)
            mass_in_dim = (6 * self.num_heads) if self.spatial_mass else (2 * self.num_heads)
            use_mass_bias = not self.spatial_mass
            self.spatial_logit_scale = (
                nn.Parameter(torch.tensor(math.log(20.0), dtype=torch.float32))
                if self.spatial_mass
                else None
            )
            self.mass_proj_r = nn.Sequential(
                nn.Linear(mass_in_dim, mass_hid, bias=use_mass_bias),
                nn.SiLU(),
                nn.Linear(mass_hid, out_dim, bias=False),
            )
            nn.init.zeros_(self.mass_proj_r[2].weight)
            self.mass_proj_q = nn.Sequential(
                nn.Linear(mass_in_dim, mass_hid, bias=use_mass_bias),
                nn.SiLU(),
                nn.Linear(mass_hid, out_dim, bias=False),
            )
            nn.init.zeros_(self.mass_proj_q[2].weight)
        else:
            self.spatial_logit_scale = None
            self.mass_proj_r = None
            self.mass_proj_q = None

    def _compute_self_context_query(self, hq, vq_2d, q_hw, device):
        """Radius-excluded intra-query local self-contextual innovation (immune to cross-SKU brand clashes)."""
        nq = int(hq.shape[0])
        if (not self.self_context) or self.self_fuse is None or nq < 4:
            return None, None
        pq = _normalized_2d_coords(nq, grid_hw=q_hw, device=device)  # [N_q, 2]
        d2 = (pq[:, None, :] - pq[None, :, :]).pow(2).sum(dim=-1)
        r2_excl = (8.5 / float(max(nq, 12))) if nq >= 16 else 1e-6
        valid_nb = d2 > r2_excl
        non_diag = ~torch.eye(nq, device=device, dtype=torch.bool)
        valid_nb = torch.where(valid_nb.any(dim=-1, keepdim=True), valid_nb, non_diag)
        qs = self.self_q_proj(hq).view(nq, self.num_heads, self.head_dim).transpose(0, 1)  # [H, N_q, d]
        ks = self.self_k_proj(hq).view(nq, self.num_heads, self.head_dim).transpose(0, 1)  # [H, N_q, d]
        vs = vq_2d.view(nq, self.num_heads, self.app_head_dim).transpose(0, 1)  # [H, N_q, d_v]
        # Pure cuBLAS GEMM + finite -1e9 mask (zero host sync, zero SM103 float32 masked FMHA kernel hang)
        scale_s = 1.0 / math.sqrt(float(self.head_dim))
        logits_s = torch.matmul(qs, ks.transpose(-2, -1)) * scale_s
        logits_s = logits_s.masked_fill(~valid_nb.unsqueeze(0), -1.0e9)
        attn_s = torch.softmax(logits_s, dim=-1)
        matched_self = torch.matmul(attn_s, vs).transpose(0, 1).contiguous().view(nq, self.app_dim)
        raw_self = vq_2d - matched_self
        diff_self = raw_self - raw_self.mean(dim=0, keepdim=True)
        if self.robust_snr:
            mags_s = diff_self.detach().norm(dim=-1)
            z_s = _mad_outlier_zscore(mags_s)
            diff_self = diff_self * torch.sigmoid(z_s - 1.0).unsqueeze(-1)
            sal_self = F.softplus(z_s)
        else:
            sal_self = diff_self.detach().norm(dim=-1)
        feat_self = self.self_fuse(torch.cat([diff_self, diff_self.abs()], dim=-1))
        return feat_self, sal_self

    def forward_with_saliency(self, h_vis_l0, vis_roles=None, vis_mask=None, span_grids=None, residual_out=None):
        bsz, max_v, _ = h_vis_l0.shape
        device = h_vis_l0.device
        out = torch.zeros((bsz, max_v, self.out_proj.out_features), device=device, dtype=torch.float32)
        sal = torch.zeros((bsz, max_v), device=device, dtype=torch.float32)
        if max_v == 0 or vis_roles is None:
            return out, sal

        valid = vis_mask if vis_mask is not None else torch.ones((bsz, max_v), device=device, dtype=torch.bool)
        h0 = self.norm(h_vis_l0.float())

        for b in range(bsz):
            q_idx = ((vis_roles[b] == 2) & valid[b]).nonzero(as_tuple=False).squeeze(-1)
            r_idx = ((vis_roles[b] == 1) & valid[b]).nonzero(as_tuple=False).squeeze(-1)
            if q_idx.numel() == 0:
                continue
            g_info = span_grids[b] if (span_grids is not None and b < len(span_grids)) else None
            q_hw = g_info.get("qry") if isinstance(g_info, dict) else None
            r_hw = g_info.get("ref") if isinstance(g_info, dict) else None

            if r_idx.numel() == 0:
                if self.self_context and not self.spatial_geom:
                    hq_only = h0[b, q_idx]
                    vq_only = self.v_proj(hq_only)
                    feat_s, sal_s = self._compute_self_context_query(hq_only, vq_only, q_hw, device)
                    if feat_s is not None:
                        out[b, q_idx] = self.out_proj(feat_s)
                        sal[b, q_idx] = sal_s
                continue

            hq = h0[b, q_idx]  # [N_q, D]
            hr = h0[b, r_idx]  # [N_r, D]
            nq, nr = hq.shape[0], hr.shape[0]

            if not self.spatial_geom:
                qq = self.q_proj(hq).view(1, nq, self.num_heads, self.head_dim).transpose(1, 2)
                kr = self.k_proj(hr).view(1, nr, self.num_heads, self.head_dim).transpose(1, 2)
                vr_2d = self.v_proj(hr)
                vr = vr_2d.view(1, nr, self.num_heads, self.head_dim).transpose(1, 2)
                matched_r = F.scaled_dot_product_attention(qq, kr, vr)
                matched_r = matched_r.transpose(1, 2).contiguous().view(nq, self.cmp_dim)

                vq_2d = self.v_proj(hq)
                raw_diff_q = vq_2d - matched_r
                if residual_out is not None:
                    residual_out[b, q_idx] = raw_diff_q.float()
                if self.robust_snr:
                    diff_q = raw_diff_q - raw_diff_q.mean(dim=0, keepdim=True)
                    mags_q = diff_q.detach().norm(dim=-1)
                    if nq >= 4:
                        z_q = _mad_outlier_zscore(mags_q)
                        # Outlier-centered smooth SNR gate (z=0 -> 0.27, z=1 -> 0.50, z=3 -> 0.88):
                        # suppresses background/pose floor while preserving localized anomalies of any scale (<50% area)
                        snr_gate = torch.sigmoid(z_q - 1.0).unsqueeze(-1)
                        diff_q = diff_q * snr_gate
                        sal[b, q_idx] = F.softplus(z_q)
                    else:
                        sal[b, q_idx] = mags_q
                else:
                    diff_q = raw_diff_q
                    sal[b, q_idx] = diff_q.detach().norm(dim=-1)
                feat_q = self.fuse(torch.cat([diff_q, diff_q.abs()], dim=-1))
                if self.self_context:
                    feat_s, sal_s = self._compute_self_context_query(hq, vq_2d, q_hw, device)
                    if feat_s is not None:
                        feat_q = feat_q + feat_s
                        sal[b, q_idx] = 0.5 * (sal[b, q_idx] + sal_s)
                out[b, q_idx] = self.out_proj(feat_q)

                if self.bidirectional and self.fuse_ref is not None and self.out_proj_ref is not None:
                    qr = self.q_proj(hr).view(1, nr, self.num_heads, self.head_dim).transpose(1, 2)
                    kq = self.k_proj(hq).view(1, nq, self.num_heads, self.head_dim).transpose(1, 2)
                    vq = vq_2d.view(1, nq, self.num_heads, self.head_dim).transpose(1, 2)
                    matched_q = F.scaled_dot_product_attention(qr, kq, vq)
                    matched_q = matched_q.transpose(1, 2).contiguous().view(nr, self.cmp_dim)

                    raw_diff_r = vr_2d - matched_q
                    if self.robust_snr:
                        diff_r = raw_diff_r - raw_diff_r.mean(dim=0, keepdim=True)
                        mags_r = diff_r.detach().norm(dim=-1)
                        if nr >= 4:
                            z_r = _mad_outlier_zscore(mags_r)
                            # Symmetric outlier-centered SNR gate on Ref->Query: suppresses 3D pose floor
                            # while lighting up missing/displaced components present in Ref but absent in Query
                            snr_gate_r = torch.sigmoid(z_r - 1.25).unsqueeze(-1)
                            diff_r = diff_r * snr_gate_r
                            sal[b, r_idx] = F.softplus(z_r)
                        else:
                            sal[b, r_idx] = mags_r
                    else:
                        diff_r = raw_diff_r
                        sal[b, r_idx] = diff_r.detach().norm(dim=-1)
                    feat_r = self.fuse_ref(torch.cat([diff_r, diff_r.abs()], dim=-1))
                    out[b, r_idx] = self.out_proj_ref(feat_r)

                if self.mass_conservation and self.mass_proj_r is not None and self.mass_proj_q is not None:
                    qr_m = self.q_proj(hr).view(1, nr, self.num_heads, self.head_dim).transpose(1, 2)
                    kq_m = self.k_proj(hq).view(1, nq, self.num_heads, self.head_dim).transpose(1, 2)
                    if self.spatial_mass and self.spatial_logit_scale is not None:
                        ot_temp = self.spatial_logit_scale.float().exp().clamp(2.0, 50.0)
                        qq_ot = F.normalize(qq[0], dim=-1, eps=1e-6)
                        kr_ot = F.normalize(kr[0], dim=-1, eps=1e-6)
                        logits_qr = torch.matmul(qq_ot, kr_ot.transpose(-2, -1)) * ot_temp  # [H, N_q, N_r]
                        qr_ot = F.normalize(qr_m[0], dim=-1, eps=1e-6)
                        kq_ot = F.normalize(kq_m[0], dim=-1, eps=1e-6)
                        logits_rq = torch.matmul(qr_ot, kq_ot.transpose(-2, -1)) * ot_temp  # [H, N_r, N_q]
                    else:
                        scale = 1.0 / math.sqrt(float(self.head_dim))
                        logits_qr = torch.matmul(qq[0], kr[0].transpose(-2, -1)) * scale  # [H, N_q, N_r]
                        logits_rq = torch.matmul(qr_m[0], kq_m[0].transpose(-2, -1)) * scale  # [H, N_r, N_q]
                    attn_qr = torch.softmax(logits_qr, dim=-1)
                    # Per-head Reference patch mass excess (+1 = duplicated in Query) / deficit (-1 = missing in Query)
                    mass_r = torch.tanh((float(nr) / float(max(1, nq))) * attn_qr.sum(dim=1).transpose(0, 1) - 1.0)
                    attn_rq = torch.softmax(logits_rq, dim=-1)
                    mass_q = torch.tanh((float(nq) / float(max(1, nr))) * attn_rq.sum(dim=1).transpose(0, 1) - 1.0)

                    if self.spatial_mass:
                        pq_m = _normalized_2d_coords(nq, grid_hw=q_hw, device=device)
                        pr_m = _normalized_2d_coords(nr, grid_hw=r_hw, device=device)
                        matched_pr_m = torch.matmul(attn_qr, pr_m.unsqueeze(0).expand(self.num_heads, -1, -1))
                        raw_disp_q_m = _affine_debiased_2d_displacement(pq_m, matched_pr_m)
                        disp_q_m = torch.tanh(3.0 * raw_disp_q_m.permute(1, 0, 2).reshape(nq, 2 * self.num_heads))

                        matched_pq_m = torch.matmul(attn_rq, pq_m.unsqueeze(0).expand(self.num_heads, -1, -1))
                        raw_disp_r_m = _affine_debiased_2d_displacement(pr_m, matched_pq_m)
                        disp_r_m = torch.tanh(3.0 * raw_disp_r_m.permute(1, 0, 2).reshape(nr, 2 * self.num_heads))
                        mass_in_r = torch.cat([mass_r, mass_r.abs(), disp_r_m, disp_r_m.abs()], dim=-1)
                        mass_in_q = torch.cat([mass_q, mass_q.abs(), disp_q_m, disp_q_m.abs()], dim=-1)
                    else:
                        disp_q_m = None
                        disp_r_m = None
                        mass_in_r = torch.cat([mass_r, mass_r.abs()], dim=-1)
                        mass_in_q = torch.cat([mass_q, mass_q.abs()], dim=-1)

                    if self.robust_snr:
                        if nr >= 4:
                            z_mass_r = _mad_outlier_zscore(mass_r.detach().abs().mean(dim=-1))
                            # Unit-Z saliency parity for diagnostic L0 peak tracking; keep mass_r ungated because
                            # global mass/fill/compartment conservation (>30% patch area) exceeds MAD outlier breakdown!
                            sal[b, r_idx] = torch.maximum(sal[b, r_idx], F.softplus(z_mass_r))
                            if disp_r_m is not None:
                                z_disp_r = _mad_outlier_zscore(disp_r_m.detach().norm(dim=-1))
                                sal[b, r_idx] = torch.maximum(sal[b, r_idx], F.softplus(z_disp_r))
                        if nq >= 4:
                            z_mass_q = _mad_outlier_zscore(mass_q.detach().abs().mean(dim=-1))
                            sal[b, q_idx] = torch.maximum(sal[b, q_idx], F.softplus(z_mass_q))
                            if disp_q_m is not None:
                                z_disp_q = _mad_outlier_zscore(disp_q_m.detach().norm(dim=-1))
                                sal[b, q_idx] = torch.maximum(sal[b, q_idx], F.softplus(z_disp_q))
                    else:
                        sal[b, r_idx] = sal[b, r_idx] + 0.5 * mass_r.detach().abs().mean(dim=-1)
                        sal[b, q_idx] = sal[b, q_idx] + 0.5 * mass_q.detach().abs().mean(dim=-1)

                    out[b, r_idx] = out[b, r_idx] + self.mass_proj_r(mass_in_r)
                    out[b, q_idx] = out[b, q_idx] + self.mass_proj_q(mass_in_q)
                continue

            pq = _normalized_2d_coords(nq, grid_hw=q_hw, device=device)  # [N_q, 2]
            pr = _normalized_2d_coords(nr, grid_hw=r_hw, device=device)  # [N_r, 2]

            pos_q = self.pos_qk(pq)
            pos_r = self.pos_qk(pr)
            qq = (self.q_proj(hq) + pos_q).view(1, nq, self.num_heads, self.head_dim).transpose(1, 2)
            kr = (self.k_proj(hr) + pos_r).view(1, nr, self.num_heads, self.head_dim).transpose(1, 2)

            vq_2d = self.v_proj(hq)  # [N_q, app_dim]
            vr_2d = self.v_proj(hr)  # [N_r, app_dim]
            pr_heads = pr.view(1, 1, nr, 2).expand(1, self.num_heads, nr, 2)
            vr_aug = torch.cat(
                [vr_2d.view(1, nr, self.num_heads, self.app_head_dim).transpose(1, 2), pr_heads],
                dim=-1,
            )  # [1, H, N_r, head_dim]
            out_qr = F.scaled_dot_product_attention(qq, kr, vr_aug).transpose(1, 2).contiguous()  # [1, N_q, H, head_dim]
            matched_r = out_qr[0, :, :, : self.app_head_dim].reshape(nq, self.app_dim)
            matched_pr = out_qr[0, :, :, self.app_head_dim :]  # [N_q, H, 2]

            raw_diff_q = vq_2d - matched_r
            if residual_out is not None:
                residual_out[b, q_idx] = raw_diff_q.float()
            diff_q = raw_diff_q - raw_diff_q.mean(dim=0, keepdim=True)
            raw_disp_q = (pq.unsqueeze(1) - matched_pr).reshape(nq, 2 * self.num_heads)
            disp_q = raw_disp_q - raw_disp_q.mean(dim=0, keepdim=True)

            # Global compositional moment shift (mean + std difference across the whole object)
            mu_diff = vq_2d.mean(dim=0) - vr_2d.mean(dim=0)
            std_q = (vq_2d - vq_2d.mean(dim=0, keepdim=True)).pow(2).mean(dim=0).add(1e-6).sqrt()
            std_r = (vr_2d - vr_2d.mean(dim=0, keepdim=True)).pow(2).mean(dim=0).add(1e-6).sqrt()
            comp_vec = self.comp_proj(torch.cat([mu_diff, std_q - std_r], dim=-1))  # [comp_dim]
            comp_q = comp_vec.unsqueeze(0).expand(nq, -1)

            sal[b, q_idx] = (diff_q.detach().pow(2).sum(dim=-1) + disp_q.detach().pow(2).sum(dim=-1)).sqrt()
            feat_q = self.fuse(torch.cat([diff_q, diff_q.abs(), disp_q, disp_q.abs(), comp_q], dim=-1))
            out[b, q_idx] = self.out_proj(feat_q)

            if self.bidirectional and self.fuse_ref is not None and self.out_proj_ref is not None:
                qr = (self.q_proj(hr) + pos_r).view(1, nr, self.num_heads, self.head_dim).transpose(1, 2)
                kq = (self.k_proj(hq) + pos_q).view(1, nq, self.num_heads, self.head_dim).transpose(1, 2)
                pq_heads = pq.view(1, 1, nq, 2).expand(1, self.num_heads, nq, 2)
                vq_aug = torch.cat(
                    [vq_2d.view(1, nq, self.num_heads, self.app_head_dim).transpose(1, 2), pq_heads],
                    dim=-1,
                )
                out_rq = F.scaled_dot_product_attention(qr, kq, vq_aug).transpose(1, 2).contiguous()
                matched_q = out_rq[0, :, :, : self.app_head_dim].reshape(nr, self.app_dim)
                matched_pq = out_rq[0, :, :, self.app_head_dim :]

                raw_diff_r = vr_2d - matched_q
                diff_r = raw_diff_r - raw_diff_r.mean(dim=0, keepdim=True)
                raw_disp_r = (pr.unsqueeze(1) - matched_pq).reshape(nr, 2 * self.num_heads)
                disp_r = raw_disp_r - raw_disp_r.mean(dim=0, keepdim=True)
                comp_r = (-comp_vec).unsqueeze(0).expand(nr, -1)

                sal[b, r_idx] = (diff_r.detach().pow(2).sum(dim=-1) + disp_r.detach().pow(2).sum(dim=-1)).sqrt()
                feat_r = self.fuse_ref(torch.cat([diff_r, diff_r.abs(), disp_r, disp_r.abs(), comp_r], dim=-1))
                out[b, r_idx] = self.out_proj_ref(feat_r)
        return out, sal

    def forward(self, h_vis_l0, vis_roles=None, vis_mask=None, span_grids=None):
        out, _ = self.forward_with_saliency(
            h_vis_l0, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids
        )
        return out


def compute_l0_spatial_peak_ratios(ctx):
    """Compute dimensionless Bidirectional Layer-0 Spatial Peak-to-Median Outlier Ratios `[B]`.

    Uses `vis_saliency` from `CrossImageComparisonBlock` (`BiSNR + MassL0`):
      - High on localized physical surface defects (Query patch Top-5% >> Query Median).
      - High on missing/duplicated/misplaced logical anomalies (Ref/Query `BiSNR + MassL0` Top-5% >> Median).
      - Low on intact or globally rotated/glare normal images where residual is diffuse across patches.
    Returns `None` when L0 saliency is unavailable so callers cleanly fall back to transport ratios.
    """
    if not isinstance(ctx, dict):
        return None
    sal = ctx.get("vis_saliency")
    if not torch.is_tensor(sal) or sal.ndim != 2 or sal.shape[1] < 4:
        return None
    roles = ctx.get("vis_roles_compact")
    mask = ctx.get("vis_mask_compact")
    bsz, max_v = sal.shape
    device = sal.device
    valid = mask.bool() if (torch.is_tensor(mask) and mask.shape == sal.shape) else torch.ones((bsz, max_v), device=device, dtype=torch.bool)
    has_roles = torch.is_tensor(roles) and roles.shape == sal.shape

    def _span_peak_ratio(vals_1d):
        n = int(vals_1d.numel())
        if n < 4:
            return 0.0
        vmax = float(vals_1d.max().item())
        if vmax <= 1e-6:
            return 0.0
        k = max(1, min(16, math.ceil(0.05 * n)))
        top_mean = float(torch.topk(vals_1d, k=k, largest=True, sorted=False).values.mean().item())
        med = float(vals_1d.median().item())
        return top_mean / (med + 1e-5)

    ratios = []
    any_pos = False
    for b in range(bsz):
        row_s = sal[b].detach().float()
        if has_roles:
            q_vals = row_s[(roles[b] == 2) & valid[b]]
            r_vals = row_s[(roles[b] == 1) & valid[b]]
            rq = _span_peak_ratio(q_vals)
            rr = _span_peak_ratio(r_vals)
            rb = max(rq, rr) if (q_vals.numel() >= 4 or r_vals.numel() >= 4) else _span_peak_ratio(row_s[valid[b]])
        else:
            rb = _span_peak_ratio(row_s[valid[b]])
        if rb > 0.0:
            any_pos = True
        ratios.append(rb)
    if not any_pos:
        return None
    return torch.tensor(ratios, device=device, dtype=torch.float32)


def build_dual_focus_visual_mask(vis_mask, vis_saliency, num_registers, topk):
    """Build [B, K, V] attention mask splitting registers into K//2 Global + (K - K//2) Top-K Focus.

    Guarantees >= 1 valid key per register (cleanly falls back to `vis_mask` when `vis_saliency`
    is inactive, e.g. single-image VISION samples, or when total visual tokens <= topk).
    """
    if vis_mask is None or topk <= 0 or num_registers < 2 or vis_saliency is None:
        return vis_mask
    bsz, max_v = vis_mask.shape
    if max_v <= topk:
        return vis_mask
    half = num_registers // 2
    focus_2d = vis_mask.clone()
    for b in range(bsz):
        valid_idx = vis_mask[b].nonzero(as_tuple=False).squeeze(-1)
        if valid_idx.numel() <= topk:
            continue
        sal_v = vis_saliency[b, valid_idx]
        if float(sal_v.max().item()) <= 1e-6:
            continue
        top_rel = torch.topk(sal_v, k=int(topk), largest=True, sorted=False).indices
        chosen = valid_idx[top_rel]
        row = torch.zeros((max_v,), device=vis_mask.device, dtype=torch.bool)
        row[chosen] = True
        focus_2d[b] = row

    dual = vis_mask[:, None, :].expand(bsz, num_registers, max_v).clone()
    dual[:, half:, :] = focus_2d[:, None, :].expand(bsz, num_registers - half, max_v)
    return dual


class SpatialApertureHead(nn.Module):
    """Differentiable mid-ODE spatial aperture predictor on the R_sp coordinate subspace.

    Predicts:
      - `anom_logit` `[B]`: anomaly focus gate `g_focus = sigmoid(anom_logit)` (`~0` on normal/object, `~1` on defect).
      - `box_cxcywh` `[B, 4]` & `box_xyxy` `[B, 4]` in `[0, 1]^4`: localized anomaly aperture coordinates.
      - `grid_logits` `[B, 9]`: canonical 3x3 spatial region logits (`top left` .. `bottom right`).
    Modulates Blocks `(mid+1)..end` via smooth C^infty hyperbolic zoom bias `B_zoom` on Query tokens
    while leaving `R_eq` and Reference tokens at `0.0` (100% uniform global context preserved).
    """

    def __init__(self, flow_dim, patch_contribution=False):
        super().__init__()
        hid = max(64, int(flow_dim) // 2)
        self.norm = RMSNorm(flow_dim)
        self.mlp = nn.Sequential(
            nn.Linear(flow_dim, hid),
            nn.SiLU(),
        )
        self.anom_head = nn.Linear(hid, 1)
        self.box_head = None if patch_contribution else nn.Linear(hid, 4)
        self.grid_head = nn.Linear(hid, len(REGIONS_9))
        # Initialize focus gate calm (~0.27) and initial aperture broad-centered (cx=0.5, cy=0.5, w=h~0.62)
        nn.init.normal_(self.anom_head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.anom_head.bias, -1.0)
        if self.box_head is not None:
            nn.init.normal_(self.box_head.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.box_head.bias.copy_(torch.tensor([0.0, 0.0, 0.40, 0.40], dtype=torch.float32))
        nn.init.normal_(self.grid_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.grid_head.bias)
        # Learnable zoom gain (`softplus(1.95) ~ 2.08`)
        self.log_zoom_gain = nn.Parameter(torch.tensor(1.95, dtype=torch.float32))

    def forward(self, h_sp, patch_box=None):
        pooled = self.norm(h_sp.float()).mean(dim=1)  # [B, flow_dim]
        feat = self.mlp(pooled)
        anom_logit = self.anom_head(feat).squeeze(-1)  # [B]
        if self.box_head is None:
            cx, cy, bw, bh = patch_box.unbind(-1)
        else:
            raw_box = self.box_head(feat)  # [B, 4]
            cx = torch.sigmoid(raw_box[:, 0])
            cy = torch.sigmoid(raw_box[:, 1])
            bw = 0.06 + 0.94 * torch.sigmoid(raw_box[:, 2])
            bh = 0.06 + 0.94 * torch.sigmoid(raw_box[:, 3])
        x1 = (cx - 0.5 * bw).clamp(0.0, 1.0)
        y1 = (cy - 0.5 * bh).clamp(0.0, 1.0)
        x2 = (cx + 0.5 * bw).clamp(0.0, 1.0)
        y2 = (cy + 0.5 * bh).clamp(0.0, 1.0)
        box_cxcywh = torch.stack([cx, cy, bw, bh], dim=-1)
        box_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
        grid_logits = self.grid_head(feat) if self.grid_head is not None else feat.new_zeros((len(feat), 9))
        return {
            "anom_logit": anom_logit,
            "focus_gate": torch.sigmoid(anom_logit),
            "box_cxcywh": box_cxcywh,
            "box_xyxy": box_xyxy,
            "grid_logits": grid_logits,
        }

    def build_zoom_attn_mask(self, spatial_pred, k_len, base_vis_mask, qry_coords_01, qry_valid_mask):
        """Construct NaN-safe float additive SDPA mask `[B, K, V]` for mid-to-late ODE blocks."""
        if qry_coords_01 is None or qry_valid_mask is None or k_len < 3:
            return base_vis_mask
        bsz, max_v, _ = qry_coords_01.shape
        if max_v == 0:
            return base_vis_mask

        cxcywh = spatial_pred["box_cxcywh"]  # [B, 4]
        focus_g = spatial_pred["focus_gate"]  # [B]
        cx = cxcywh[:, 0:1]
        cy = cxcywh[:, 1:2]
        rx = 0.5 * cxcywh[:, 2:3] + 0.05
        ry = 0.5 * cxcywh[:, 3:4] + 0.05

        du = (qry_coords_01[:, :, 0] - cx) / rx
        dv = (qry_coords_01[:, :, 1] - cy) / ry
        d_box = du.pow(2) + dv.pow(2)  # [B, V]
        # Smooth C^infty potential in (-3.0, +1.0]: non-zero gradient everywhere on [0, 1]^2!
        phi = 1.0 - 4.0 * torch.tanh(0.25 * d_box)
        gain = F.softplus(self.log_zoom_gain)
        q_bias = (gain * focus_g.unsqueeze(-1)) * phi  # [B, V]
        q_bias = torch.where(qry_valid_mask, q_bias, torch.zeros_like(q_bias))

        (_, _), (s_sp, e_sp), (s_mo, e_mo) = subspace_slices(k_len)
        bias_3d = torch.zeros((bsz, k_len, max_v), device=q_bias.device, dtype=torch.float32)
        bias_3d[:, s_sp:e_sp, :] = 0.40 * q_bias.unsqueeze(1)
        bias_3d[:, s_mo:e_mo, :] = 1.00 * q_bias.unsqueeze(1)

        if base_vis_mask is None:
            return bias_3d
        if torch.is_floating_point(base_vis_mask):
            return base_vis_mask + bias_3d
        mask_bool = (
            base_vis_mask[:, None, :].expand(bsz, k_len, max_v)
            if base_vis_mask.ndim == 2
            else base_vis_mask.bool()
        )
        has_any = mask_bool.any(dim=-1, keepdim=True)
        safe_bool = torch.where(has_any, mask_bool, torch.ones_like(mask_bool))
        return torch.where(safe_bool, bias_3d, torch.full_like(bias_3d, -1.0e9))


class RegisterVelocityNet(nn.Module):
    """Conditional (symmetric L0 / DeepStack multi-scale / Platonic Spatial-Zoom) velocity field in float32."""

    def __init__(
        self,
        hidden_size,
        num_registers=24,
        flow_dim=1024,
        num_blocks=4,
        num_heads=8,
        condition_on_question=False,
        use_gate=False,
        num_slots=1,
        use_l0_comparison=False,
        bidirectional_l0=False,
        spatial_l0=False,
        robust_snr_l0=False,
        mass_l0=False,
        pos2d=False,
        prompt_cross_attn=False,
        saliency_topk=0,
        deepstack_l0=False,
        self_context_l0=False,
        spatial_mass_l0=False,
        platonic_subspaces=False,
        shared_defect_evidence=False,
        patch_contribution=False,
        paired_scatter=False,
        patch_delta=False,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_registers = int(num_registers)
        self.flow_dim = int(flow_dim)
        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.prompt_cross_attn = bool(prompt_cross_attn)
        self.condition_on_question = bool(condition_on_question or self.prompt_cross_attn)
        self.use_gate = bool(use_gate)
        self.num_slots = int(num_slots)
        self.use_l0_comparison = bool(use_l0_comparison)
        self.bidirectional_l0 = bool(bidirectional_l0)
        self.spatial_l0 = bool(spatial_l0)
        self.robust_snr_l0 = bool(robust_snr_l0)
        self.mass_l0 = bool(mass_l0)
        self.pos2d = bool(pos2d)
        self.pos2d_bands = 8
        self.saliency_topk = max(0, int(saliency_topk))
        self.deepstack_l0 = bool(deepstack_l0)
        self.self_context_l0 = bool(self_context_l0)
        self.spatial_mass_l0 = bool(spatial_mass_l0)
        self.platonic_subspaces = bool(platonic_subspaces) and (self.num_registers >= 3)
        self.shared_defect_evidence = bool(shared_defect_evidence)
        self.paired_scatter = bool(paired_scatter)
        self.patch_delta = bool(patch_delta)
        if self.patch_delta and not self.paired_scatter:
            raise ValueError("patch_delta requires paired_scatter")
        self.patch_contribution = bool(patch_contribution or paired_scatter)
        if self.patch_contribution:
            validate_patch_contribution(mode="flow", platonic_subspaces=platonic_subspaces,
                                        use_l0_comparison=use_l0_comparison, num_registers=num_registers,
                                        num_blocks=num_blocks, shared_defect_evidence=shared_defect_evidence)
        if self.num_slots < 1 or self.num_registers % self.num_slots != 0:
            raise ValueError(
                f"num_registers ({self.num_registers}) must be divisible by num_slots ({self.num_slots})"
            )

        self.x_in = nn.Sequential(RMSNorm(hidden_size), nn.Linear(hidden_size, flow_dim, bias=False))
        self.vis_in = nn.Sequential(RMSNorm(hidden_size), nn.Linear(hidden_size, flow_dim, bias=False))
        if self.deepstack_l0:
            self.ds_l0_norm = RMSNorm(hidden_size)
            self.ds_norms = nn.ModuleList([RMSNorm(hidden_size) for _ in range(3)])
            self.ds_scale_logits = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.ds_fine_proj = nn.Sequential(RMSNorm(hidden_size), nn.Linear(hidden_size, flow_dim, bias=False))
            nn.init.normal_(self.ds_fine_proj[1].weight, mean=0.0, std=0.02)
        else:
            self.ds_l0_norm = None
            self.ds_norms = None
            self.ds_scale_logits = None
            self.ds_fine_proj = None

        if self.use_l0_comparison:
            cmp_dim = min(512, max(64, flow_dim // 2))
            cmp_heads = num_heads if (cmp_dim % num_heads == 0) else 4
            self.l0_compare = CrossImageComparisonBlock(
                hidden_size=hidden_size,
                out_dim=flow_dim,
                cmp_dim=cmp_dim,
                num_heads=cmp_heads,
                bidirectional=self.bidirectional_l0,
                spatial_geom=self.spatial_l0,
                robust_snr=self.robust_snr_l0,
                mass_conservation=self.mass_l0,
                self_context=self.self_context_l0,
                spatial_mass=self.spatial_mass_l0,
            )
        else:
            self.l0_compare = None
        self.reg_pos = nn.Parameter(torch.randn(1, num_registers, flow_dim) * 0.02)
        if self.platonic_subspaces:
            self.subspace_emb = nn.Embedding(3, flow_dim)
            nn.init.normal_(self.subspace_emb.weight, mean=0.0, std=0.02)
            sub_ids = torch.zeros(num_registers, dtype=torch.long)
            (_, _), (s_sp, e_sp), (s_mo, e_mo) = subspace_slices(num_registers)
            sub_ids[s_sp:e_sp] = 1
            sub_ids[s_mo:e_mo] = 2
            self.register_buffer("subspace_ids", sub_ids, persistent=False)
            self.spatial_head = SpatialApertureHead(flow_dim, patch_contribution=self.patch_contribution)
            if self.patch_delta:
                # Preserve the legacy RNG stream for all shared weights. Region
                # logits now come from the density, with no independent head.
                self.spatial_head.grid_head = None
        else:
            self.subspace_emb = None
            self.register_buffer("subspace_ids", torch.zeros(num_registers, dtype=torch.long), persistent=False)
            self.spatial_head = None

        if self.num_slots > 1:
            self.slot_emb = nn.Embedding(self.num_slots, flow_dim)
            nn.init.normal_(self.slot_emb.weight, mean=0.0, std=0.02)
            slot_ids = torch.arange(num_registers, dtype=torch.long) // (num_registers // self.num_slots)
            self.register_buffer("slot_ids", slot_ids, persistent=False)
        else:
            self.slot_emb = None
            self.register_buffer("slot_ids", torch.zeros(num_registers, dtype=torch.long), persistent=False)

        # Visual role embedding: 0=unused/generic, 1=normal reference image, 2=query image
        self.vis_role_emb = nn.Embedding(3, flow_dim)
        nn.init.zeros_(self.vis_role_emb.weight)
        if self.pos2d:
            self.vis_pos_proj = nn.Linear(2 + 4 * self.pos2d_bands, flow_dim, bias=False)
            nn.init.normal_(self.vis_pos_proj.weight, mean=0.0, std=0.02)
        else:
            self.vis_pos_proj = None

        self.time_mlp = nn.Sequential(
            nn.Linear(flow_dim, flow_dim),
            nn.SiLU(),
            nn.Linear(flow_dim, flow_dim),
        )
        if self.condition_on_question or self.use_gate:
            self.q_proj = nn.Sequential(RMSNorm(hidden_size), nn.Linear(hidden_size, flow_dim, bias=False))
            nn.init.normal_(self.q_proj[1].weight, mean=0.0, std=0.02 if (self.use_gate or self.prompt_cross_attn) else 0.0)
        else:
            self.q_proj = None

        if self.prompt_cross_attn:
            self.q_token_in = nn.Sequential(RMSNorm(hidden_size), nn.Linear(hidden_size, flow_dim, bias=False))
        else:
            self.q_token_in = None

        if self.use_gate:
            self.gate_net = nn.Sequential(
                nn.Linear(3 * flow_dim, flow_dim // 2),
                nn.SiLU(),
                nn.Linear(flow_dim // 2, num_registers),
            )
            nn.init.zeros_(self.gate_net[2].weight)
            nn.init.zeros_(self.gate_net[2].bias)
        else:
            self.gate_net = None

        self.blocks = nn.ModuleList([
            AdaLNFlowBlock(flow_dim, num_heads=num_heads, use_prompt_attn=self.prompt_cross_attn)
            for _ in range(num_blocks)
        ])
        self.out_norm = RMSNorm(flow_dim)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(flow_dim, 2 * flow_dim))
        self.out_proj = nn.Linear(flow_dim, hidden_size, bias=False)
        # Exact zero initialization: v_theta == 0 at step 0 -> identity start matching Baseline!
        nn.init.zeros_(self.out_ada[1].weight)
        nn.init.zeros_(self.out_ada[1].bias)
        nn.init.zeros_(self.out_proj.weight)

    def encode_visual_with_saliency(
        self,
        h_vis,
        vis_roles=None,
        h_vis_l0=None,
        vis_mask=None,
        span_grids=None,
        h_vis_deepstack=None,
    ):
        if h_vis is None or h_vis.shape[1] == 0:
            return None, None
        v = self.vis_in(h_vis.float())
        has_ds = (
            self.deepstack_l0
            and torch.is_tensor(h_vis_deepstack)
            and h_vis_deepstack.ndim == 4
            and h_vis_deepstack.shape[1] > 0
            and h_vis_deepstack.shape[2] == v.shape[1]
        )
        if has_ds and self.ds_fine_proj is not None and self.ds_norms is not None:
            n_fine = min(2, len(self.ds_norms), int(h_vis_deepstack.shape[1]))
            ds_fine = sum(self.ds_norms[i](h_vis_deepstack[:, i].float()) for i in range(n_fine)) / float(n_fine)
            v = v + self.ds_fine_proj(ds_fine)
        if vis_roles is not None:
            v = v + self.vis_role_emb(vis_roles.clamp(0, 2))
        if self.pos2d and self.vis_pos_proj is not None:
            bsz, max_v, _ = v.shape
            valid = vis_mask if vis_mask is not None else torch.ones((bsz, max_v), device=v.device, dtype=torch.bool)
            pos_rows = []
            for b in range(bsz):
                row_pos = torch.zeros((max_v, self.flow_dim), device=v.device, dtype=torch.float32)
                g_info = span_grids[b] if (span_grids is not None and b < len(span_grids)) else None
                r_hw = g_info.get("ref") if isinstance(g_info, dict) else None
                q_hw = g_info.get("qry") if isinstance(g_info, dict) else None
                if vis_roles is not None:
                    r_idx = ((vis_roles[b] == 1) & valid[b]).nonzero(as_tuple=False).squeeze(-1)
                    q_idx = ((vis_roles[b] == 2) & valid[b]).nonzero(as_tuple=False).squeeze(-1)
                    if r_idx.numel() > 0:
                        ref_spans = g_info.get("ref_spans") if isinstance(g_info, dict) else None
                        if (
                            isinstance(ref_spans, list)
                            and len(ref_spans) >= 2
                            and sum(int(cnt) for cnt, _ in ref_spans) == int(r_idx.numel())
                        ):
                            off_r = 0
                            for cnt_i, hw_i in ref_spans:
                                cnt_i = int(cnt_i)
                                if cnt_i > 0:
                                    sub_idx = r_idx[off_r : off_r + cnt_i]
                                    pr_i = _normalized_2d_coords(cnt_i, grid_hw=hw_i, device=v.device)
                                    row_pos[sub_idx] = self.vis_pos_proj(build_2d_fourier_features(pr_i, self.pos2d_bands))
                                    off_r += cnt_i
                        else:
                            pr = _normalized_2d_coords(r_idx.numel(), grid_hw=r_hw, device=v.device)
                            row_pos[r_idx] = self.vis_pos_proj(build_2d_fourier_features(pr, self.pos2d_bands))
                    if q_idx.numel() > 0:
                        pq = _normalized_2d_coords(q_idx.numel(), grid_hw=q_hw, device=v.device)
                        row_pos[q_idx] = self.vis_pos_proj(build_2d_fourier_features(pq, self.pos2d_bands))
                else:
                    v_idx = valid[b].nonzero(as_tuple=False).squeeze(-1)
                    if v_idx.numel() > 0:
                        pv = _normalized_2d_coords(v_idx.numel(), grid_hw=q_hw, device=v.device)
                        row_pos[v_idx] = self.vis_pos_proj(build_2d_fourier_features(pv, self.pos2d_bands))
                pos_rows.append(row_pos)
            v = v + torch.stack(pos_rows, dim=0)
        sal = None
        residual = v.new_zeros((*v.shape[:2], self.l0_compare.app_dim)) if self.patch_contribution else None
        if self.use_l0_comparison and self.l0_compare is not None and h_vis_l0 is not None:
            if has_ds and self.ds_l0_norm is not None and self.ds_norms is not None:
                n_ds = min(len(self.ds_norms), int(h_vis_deepstack.shape[1]))
                w_ms = torch.softmax(self.ds_scale_logits[: 1 + n_ds], dim=0)
                h_cmp_in = w_ms[0] * self.ds_l0_norm(h_vis_l0.float())
                for i_ds in range(n_ds):
                    h_cmp_in = h_cmp_in + w_ms[1 + i_ds] * self.ds_norms[i_ds](h_vis_deepstack[:, i_ds].float())
            else:
                h_cmp_in = h_vis_l0
            delta_l0, sal = self.l0_compare.forward_with_saliency(
                h_cmp_in, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids, residual_out=residual
            )
            v = v + delta_l0
        # Keep residuals in this example's encoded context through ODE, group expansion
        # and GRPO replay. Only the patch operator reads the suffix, never the VLM.
        if residual is not None:
            v = torch.cat((v, residual), dim=-1)
        return v, sal

    def encode_visual(
        self,
        h_vis,
        vis_roles=None,
        h_vis_l0=None,
        vis_mask=None,
        span_grids=None,
        h_vis_deepstack=None,
    ):
        v, _ = self.encode_visual_with_saliency(
            h_vis,
            vis_roles=vis_roles,
            h_vis_l0=h_vis_l0,
            vis_mask=vis_mask,
            span_grids=span_grids,
            h_vis_deepstack=h_vis_deepstack,
        )
        return v

    def encode_question_tokens(self, q_tokens):
        if not self.prompt_cross_attn or self.q_token_in is None or q_tokens is None or q_tokens.shape[1] == 0:
            return None
        return self.q_token_in(q_tokens.float())

    def compute_gate(self, vis_encoded, vis_roles=None, vis_mask=None, q_summary=None):
        """Return per-register transport gate g in [0, 1] of shape [B, K, 1] (or None if ungated)."""
        if self.gate_net is None:
            return None
        if vis_encoded is not None:
            q_mean, vis_diff = _pool_role_visual_summary(vis_encoded[..., :self.flow_dim], vis_roles=vis_roles, vis_mask=vis_mask)
            bsz = vis_encoded.shape[0]
            device = vis_encoded.device
        elif q_summary is not None:
            bsz = q_summary.shape[0]
            device = q_summary.device
            q_mean = torch.zeros((bsz, self.flow_dim), device=device, dtype=torch.float32)
            vis_diff = q_mean
        else:
            raise ValueError("compute_gate requires vis_encoded or q_summary")

        if self.q_proj is not None and q_summary is not None:
            q_vec = self.q_proj(q_summary.float())
        else:
            q_vec = torch.zeros((bsz, self.flow_dim), device=device, dtype=torch.float32)

        gate_in = torch.cat([q_vec, q_mean, vis_diff], dim=-1)
        return torch.sigmoid(self.gate_net(gate_in)).unsqueeze(-1)

    def _prepare_query_coords(self, vis_encoded, vis_roles=None, vis_mask=None, span_grids=None):
        if (not self.platonic_subspaces) or self.spatial_head is None or vis_encoded is None or vis_encoded.shape[1] == 0:
            return None, None
        vm_2d = vis_mask if (vis_mask is not None and vis_mask.ndim == 2 and not torch.is_floating_point(vis_mask)) else None
        return build_query_patch_coords_01(
            vis_encoded.shape[0],
            vis_encoded.shape[1],
            vis_roles=vis_roles,
            vis_mask=vm_2d,
            span_grids=span_grids,
            device=vis_encoded.device,
        )

    def _subspace_sigma_mult(self, k_len, subspace_eta_mult, device):
        if subspace_eta_mult is None or k_len < 3:
            return None
        vals = [float(x) for x in subspace_eta_mult]
        if len(vals) != 3:
            raise ValueError(f"Expected 3-tuple subspace_eta_mult=(m_eq, m_sp, m_mo), got {subspace_eta_mult}")
        (s0, e0), (s1, e1), (s2, e2) = subspace_slices(k_len)
        mult = torch.ones((1, k_len, 1), device=device, dtype=torch.float32)
        mult[:, s0:e0, :] = vals[0]
        mult[:, s1:e1, :] = vals[1]
        mult[:, s2:e2, :] = vals[2]
        return mult

    def forward_encoded(
        self,
        x_t,
        t,
        vis_encoded,
        vis_mask=None,
        q_summary=None,
        gate=None,
        prompt_encoded=None,
        prompt_mask=None,
        vis_saliency=None,
        qry_coords_01=None,
        qry_valid_mask=None,
        return_spatial=False,
    ):
        """Evaluate velocity using pre-projected visual & prompt context (with optional Mid-Depth Spatial Zoom)."""
        k_len = x_t.shape[1]
        x = self.x_in(x_t.float()) + self.reg_pos[:, :k_len, :]
        if self.subspace_emb is not None:
            x = x + self.subspace_emb(self.subspace_ids[:k_len]).unsqueeze(0)
        if self.slot_emb is not None:
            x = x + self.slot_emb(self.slot_ids[:k_len]).unsqueeze(0)
        cond = self.time_mlp(sinusoidal_timestep_embedding(t, self.flow_dim))
        if self.condition_on_question and self.q_proj is not None and q_summary is not None:
            cond = cond + self.q_proj(q_summary.float())
        eff_vis_mask = (
            build_dual_focus_visual_mask(vis_mask, vis_saliency, k_len, self.saliency_topk)
            if (self.saliency_topk > 0 and vis_saliency is not None and vis_mask is not None and vis_mask.ndim == 2)
            else vis_mask
        )
        spatial_pred = None
        use_zoom = self.platonic_subspaces and (self.spatial_head is not None) and (k_len >= 3) and (len(self.blocks) >= 1)
        residual = None
        if self.patch_contribution and vis_encoded is not None:
            vis_encoded, residual = vis_encoded.split((self.flow_dim, self.l0_compare.app_dim), dim=-1)
        if use_zoom:
            mid_idx = max(0, (len(self.blocks) // 2) - 1)
            read_patches = (self.patch_contribution and residual is not None and residual.size(1) > 0
                            and qry_coords_01 is not None and qry_valid_mask is not None)
            for b_i in range(mid_idx + 1):
                capture = read_patches and b_i == mid_idx
                x = self.blocks[b_i](
                    x, cond, vis_encoded, vis_mask=eff_vis_mask, prompt_kv=prompt_encoded, prompt_mask=prompt_mask,
                    return_spatial=capture,
                )
                if capture:
                    x, attention = x
            (_, _), (s_sp, e_sp), (_, _) = subspace_slices(k_len)
            patch_box = None
            morphology_map = None
            if read_patches and self.paired_scatter:
                # Average heads only. Keep the Spatial row index until the paired visual read.
                patch_map, fallback, patch_box, morphology_map = _paired_scatter(
                    attention.mean(1), residual, qry_coords_01, qry_valid_mask
                )
            elif read_patches:
                patch_map, fallback, patch_box = _patch_contribution(
                    attention.mean((1, 2)), residual, qry_coords_01, qry_valid_mask
                )
                morphology_map = patch_map
            elif self.patch_contribution:
                # A text-only input has no image coordinates.
                patch_box = x.new_tensor([0.5, 0.5, 1., 1.]).expand(x.size(0), -1)
            spatial_pred = self.spatial_head(x[:, s_sp:e_sp, :], patch_box)
            if read_patches:
                spatial_pred.update(patch_map=patch_map, patch_fallback=fallback)
                if self.paired_scatter and return_spatial:
                    spatial_pred["paired_patch_maps"] = morphology_map
                if self.patch_delta and return_spatial:
                    # The prior is the pre-scatter Spatial read on this very trajectory.
                    prior = (attention.mean(1).float() * qry_valid_mask[:, None]).mean(1)
                    prior = prior / prior.sum(1, keepdim=True).clamp_min(1e-12)
                    spatial_pred["patch_prior"] = torch.where(fallback[:, None], patch_map, prior)
                    spatial_pred["grid_logits"] = region_logits(patch_map, qry_coords_01, qry_valid_mask)
            zoom_mask = self.spatial_head.build_zoom_attn_mask(
                spatial_pred, k_len, eff_vis_mask, qry_coords_01, qry_valid_mask
            )
            evidence = None
            if (
                (self.shared_defect_evidence or read_patches) and k_len == 24
                and qry_coords_01 is not None and qry_valid_mask is not None
                and (eff_vis_mask is None or not torch.is_floating_point(eff_vis_mask))
            ):
                # Use visibility before the zoom mask's all-empty-row fallback.
                visible = qry_valid_mask[:, None, :]
                if eff_vis_mask is not None:
                    base = eff_vis_mask[:, None, :] if eff_vis_mask.ndim == 2 else eff_vis_mask
                    visible = visible & base.bool()
                focus = spatial_pred["focus_gate"]
                if read_patches:
                    focus = focus * ~fallback
                evidence = (visible[:, None], focus, morphology_map)
            for b_i in range(mid_idx + 1, len(self.blocks)):
                x = self.blocks[b_i](
                    x, cond, vis_encoded, vis_mask=zoom_mask, prompt_kv=prompt_encoded, prompt_mask=prompt_mask,
                    evidence=evidence if b_i == mid_idx + 1 else None,
                )
        else:
            for block in self.blocks:
                x = block(x, cond, vis_encoded, vis_mask=eff_vis_mask, prompt_kv=prompt_encoded, prompt_mask=prompt_mask)
        shift, scale = self.out_ada(cond).chunk(2, dim=-1)
        x = _modulate(self.out_norm(x), shift, scale)
        v = self.out_proj(x)
        if gate is not None:
            v = v * gate[:, :k_len, :]
        if return_spatial:
            return v, spatial_pred
        return v

    def forward(
        self,
        x_t,
        t,
        h_vis,
        vis_roles=None,
        vis_mask=None,
        q_summary=None,
        h_vis_l0=None,
        span_grids=None,
        q_tokens=None,
        q_mask=None,
        h_vis_deepstack=None,
        return_spatial=False,
    ):
        vis_encoded, vis_sal = self.encode_visual_with_saliency(
            h_vis,
            vis_roles=vis_roles,
            h_vis_l0=h_vis_l0,
            vis_mask=vis_mask,
            span_grids=span_grids,
            h_vis_deepstack=h_vis_deepstack,
        )
        qry_c, qry_m = self._prepare_query_coords(
            vis_encoded, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids
        )
        prompt_encoded = self.encode_question_tokens(q_tokens)
        gate = self.compute_gate(vis_encoded, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary)
        return self.forward_encoded(
            x_t, t, vis_encoded, vis_mask=vis_mask, q_summary=q_summary, gate=gate,
            prompt_encoded=prompt_encoded, prompt_mask=q_mask, vis_saliency=vis_sal,
            qry_coords_01=qry_c, qry_valid_mask=qry_m, return_spatial=return_spatial,
        )

    def integrate_encoded(
        self,
        x_init,
        vis_encoded,
        vis_roles=None,
        vis_mask=None,
        q_summary=None,
        prompt_encoded=None,
        prompt_mask=None,
        vis_saliency=None,
        steps=4,
        solver="euler",
        return_gate=False,
        span_grids=None,
        qry_coords_01=None,
        qry_valid_mask=None,
        return_spatial=False,
    ):
        """Integrate velocity field from t=0 to t=1 reusing pre-encoded visual & prompt features."""
        if steps < 1:
            raise ValueError("ODE integration steps must be >= 1")
        if solver not in SOLVERS:
            raise ValueError(f"Unsupported solver {solver}; expected one of {SOLVERS}")
        gate = self.compute_gate(vis_encoded, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary)
        if qry_coords_01 is None and self.platonic_subspaces:
            qry_coords_01, qry_valid_mask = self._prepare_query_coords(
                vis_encoded, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids
            )
        eff_vis_mask = (
            build_dual_focus_visual_mask(vis_mask, vis_saliency, x_init.shape[1], self.saliency_topk)
            if (self.saliency_topk > 0 and vis_saliency is not None and vis_mask is not None and vis_mask.ndim == 2)
            else vis_mask
        )
        x = x_init.float()
        bsz = x.shape[0]
        dt = 1.0 / float(steps)
        last_spatial = None
        for step in range(steps):
            is_last = (step == steps - 1)
            t0 = torch.full((bsz,), step * dt, device=x.device, dtype=torch.float32)
            if solver == "heun":
                v0 = self.forward_encoded(
                    x, t0, vis_encoded, vis_mask=eff_vis_mask, q_summary=q_summary, gate=gate,
                    prompt_encoded=prompt_encoded, prompt_mask=prompt_mask, vis_saliency=None,
                    qry_coords_01=qry_coords_01, qry_valid_mask=qry_valid_mask, return_spatial=False,
                )
                x_pred = x + dt * v0
                t1 = torch.full((bsz,), (step + 1) * dt, device=x.device, dtype=torch.float32)
                if is_last and return_spatial:
                    v1, last_spatial = self.forward_encoded(
                        x_pred, t1, vis_encoded, vis_mask=eff_vis_mask, q_summary=q_summary, gate=gate,
                        prompt_encoded=prompt_encoded, prompt_mask=prompt_mask, vis_saliency=None,
                        qry_coords_01=qry_coords_01, qry_valid_mask=qry_valid_mask, return_spatial=True,
                    )
                else:
                    v1 = self.forward_encoded(
                        x_pred, t1, vis_encoded, vis_mask=eff_vis_mask, q_summary=q_summary, gate=gate,
                        prompt_encoded=prompt_encoded, prompt_mask=prompt_mask, vis_saliency=None,
                        qry_coords_01=qry_coords_01, qry_valid_mask=qry_valid_mask, return_spatial=False,
                    )
                x = x + 0.5 * dt * (v0 + v1)
            else:
                if is_last and return_spatial:
                    v0, last_spatial = self.forward_encoded(
                        x, t0, vis_encoded, vis_mask=eff_vis_mask, q_summary=q_summary, gate=gate,
                        prompt_encoded=prompt_encoded, prompt_mask=prompt_mask, vis_saliency=None,
                        qry_coords_01=qry_coords_01, qry_valid_mask=qry_valid_mask, return_spatial=True,
                    )
                else:
                    v0 = self.forward_encoded(
                        x, t0, vis_encoded, vis_mask=eff_vis_mask, q_summary=q_summary, gate=gate,
                        prompt_encoded=prompt_encoded, prompt_mask=prompt_mask, vis_saliency=None,
                        qry_coords_01=qry_coords_01, qry_valid_mask=qry_valid_mask, return_spatial=False,
                    )
                x = x + dt * v0
        if return_gate and return_spatial:
            return x, gate, last_spatial
        if return_gate:
            return x, gate
        if return_spatial:
            return x, last_spatial
        return x

    def integrate(
        self,
        x_init,
        h_vis,
        vis_roles=None,
        vis_mask=None,
        q_summary=None,
        h_vis_l0=None,
        q_tokens=None,
        q_mask=None,
        steps=4,
        solver="euler",
        return_gate=False,
        span_grids=None,
        h_vis_deepstack=None,
        return_spatial=False,
    ):
        """Integrate dx/dt = g_theta * v_theta(x, t | H_vis, Delta_L0, H_prompt) from t=0 to t=1."""
        vis_encoded, vis_sal = self.encode_visual_with_saliency(
            h_vis,
            vis_roles=vis_roles,
            h_vis_l0=h_vis_l0,
            vis_mask=vis_mask,
            span_grids=span_grids,
            h_vis_deepstack=h_vis_deepstack,
        )
        qry_c, qry_m = self._prepare_query_coords(
            vis_encoded, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids
        )
        prompt_encoded = self.encode_question_tokens(q_tokens)
        return self.integrate_encoded(
            x_init,
            vis_encoded,
            vis_roles=vis_roles,
            vis_mask=vis_mask,
            q_summary=q_summary,
            prompt_encoded=prompt_encoded,
            prompt_mask=q_mask,
            vis_saliency=vis_sal,
            steps=steps,
            solver=solver,
            return_gate=return_gate,
            span_grids=span_grids,
            qry_coords_01=qry_c,
            qry_valid_mask=qry_m,
            return_spatial=return_spatial,
        )

    def _expand_encoded_context(
        self,
        target_bsz,
        vis_encoded,
        vis_roles=None,
        vis_mask=None,
        q_summary=None,
        prompt_encoded=None,
        prompt_mask=None,
        vis_saliency=None,
        gate=None,
        qry_coords_01=None,
        qry_valid_mask=None,
    ):
        """Broadcast B=1 pre-encoded visual/prompt context across G trajectories without copying ViT/L0 work."""
        def _exp(t):
            if t is None or t.shape[0] == target_bsz:
                return t
            if t.shape[0] == 1:
                return t.expand(target_bsz, *t.shape[1:])
            raise ValueError(f"Cannot broadcast batch {t.shape[0]} to {target_bsz}")

        base_tuple = (
            _exp(vis_encoded),
            _exp(vis_roles),
            _exp(vis_mask),
            _exp(q_summary),
            _exp(prompt_encoded),
            _exp(prompt_mask),
            _exp(vis_saliency),
            _exp(gate),
        )
        if qry_coords_01 is not None or qry_valid_mask is not None:
            return (*base_tuple, _exp(qry_coords_01), _exp(qry_valid_mask))
        return base_tuple

    def _drift_step_encoded(
        self,
        x_cur,
        step_idx,
        dt,
        vis_encoded,
        eff_vis_mask=None,
        q_summary=None,
        gate=None,
        prompt_encoded=None,
        prompt_mask=None,
        solver="euler",
        qry_coords_01=None,
        qry_valid_mask=None,
        return_spatial=False,
    ):
        """Compute deterministic single-step ODE drift endpoint mu_theta(x_s, t_s)."""
        bsz = x_cur.shape[0]
        t0 = torch.full((bsz,), step_idx * dt, device=x_cur.device, dtype=torch.float32)
        if solver == "heun":
            v0 = self.forward_encoded(
                x_cur, t0, vis_encoded, vis_mask=eff_vis_mask, q_summary=q_summary, gate=gate,
                prompt_encoded=prompt_encoded, prompt_mask=prompt_mask, vis_saliency=None,
                qry_coords_01=qry_coords_01, qry_valid_mask=qry_valid_mask, return_spatial=False,
            )
            x_pred = x_cur + dt * v0
            t1 = torch.full((bsz,), (step_idx + 1) * dt, device=x_cur.device, dtype=torch.float32)
            if return_spatial:
                v1, sp = self.forward_encoded(
                    x_pred, t1, vis_encoded, vis_mask=eff_vis_mask, q_summary=q_summary, gate=gate,
                    prompt_encoded=prompt_encoded, prompt_mask=prompt_mask, vis_saliency=None,
                    qry_coords_01=qry_coords_01, qry_valid_mask=qry_valid_mask, return_spatial=True,
                )
                return x_cur + 0.5 * dt * (v0 + v1), sp
            v1 = self.forward_encoded(
                x_pred, t1, vis_encoded, vis_mask=eff_vis_mask, q_summary=q_summary, gate=gate,
                prompt_encoded=prompt_encoded, prompt_mask=prompt_mask, vis_saliency=None,
                qry_coords_01=qry_coords_01, qry_valid_mask=qry_valid_mask, return_spatial=False,
            )
            return x_cur + 0.5 * dt * (v0 + v1)
        if return_spatial:
            v0, sp = self.forward_encoded(
                x_cur, t0, vis_encoded, vis_mask=eff_vis_mask, q_summary=q_summary, gate=gate,
                prompt_encoded=prompt_encoded, prompt_mask=prompt_mask, vis_saliency=None,
                qry_coords_01=qry_coords_01, qry_valid_mask=qry_valid_mask, return_spatial=True,
            )
            return x_cur + dt * v0, sp
        v0 = self.forward_encoded(
            x_cur, t0, vis_encoded, vis_mask=eff_vis_mask, q_summary=q_summary, gate=gate,
            prompt_encoded=prompt_encoded, prompt_mask=prompt_mask, vis_saliency=None,
            qry_coords_01=qry_coords_01, qry_valid_mask=qry_valid_mask, return_spatial=False,
        )
        return x_cur + dt * v0

    def rollout_sde_encoded(
        self,
        x_init,
        vis_encoded,
        vis_roles=None,
        vis_mask=None,
        q_summary=None,
        prompt_encoded=None,
        prompt_mask=None,
        vis_saliency=None,
        steps=4,
        solver="euler",
        sde_eta=0.18,
        sde_decay=0.70,
        branch_steps=(0, 1),
        antithetic=True,
        generator=None,
        span_grids=None,
        subspace_eta_mult=None,
        return_spatial=False,
    ):
        """Sample G early-branching Flow-SDE register trajectories with exact Gaussian log-probabilities."""
        if steps < 1:
            raise ValueError("SDE integration steps must be >= 1")
        if solver not in SOLVERS:
            raise ValueError(f"Unsupported solver {solver}; expected one of {SOLVERS}")
        x = x_init.float()
        bsz, k_len, _ = x.shape
        gate = self.compute_gate(vis_encoded, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary)
        qry_c_1, qry_m_1 = self._prepare_query_coords(
            vis_encoded, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids
        )
        if qry_c_1 is not None:
            (
                vis_e, _, mask_e, q_sum_e, prompt_e, p_mask_e, vis_sal_e, gate_e, qry_c_e, qry_m_e
            ) = self._expand_encoded_context(
                bsz, vis_encoded, vis_roles, vis_mask, q_summary, prompt_encoded, prompt_mask, vis_saliency, gate,
                qry_coords_01=qry_c_1, qry_valid_mask=qry_m_1,
            )
        else:
            (
                vis_e, _, mask_e, q_sum_e, prompt_e, p_mask_e, vis_sal_e, gate_e
            ) = self._expand_encoded_context(
                bsz, vis_encoded, vis_roles, vis_mask, q_summary, prompt_encoded, prompt_mask, vis_saliency, gate
            )
            qry_c_e = qry_m_e = None
        eff_vis_mask = (
            build_dual_focus_visual_mask(mask_e, vis_sal_e, k_len, self.saliency_topk)
            if (self.saliency_topk > 0 and vis_sal_e is not None and mask_e is not None and mask_e.ndim == 2)
            else mask_e
        )
        rms_0 = x.detach().pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(1e-8).sqrt()
        branch_tuple = tuple(sorted(set(int(s) for s in branch_steps if 0 <= int(s) < int(steps))))
        if not branch_tuple or float(sde_eta) <= 0.0:
            zero_lp = torch.zeros((bsz,), device=x.device, dtype=torch.float32)
            if return_spatial:
                pred, last_sp = self.integrate_encoded(
                    x, vis_e, vis_roles=None, vis_mask=mask_e, q_summary=q_sum_e,
                    prompt_encoded=prompt_e, prompt_mask=p_mask_e, vis_saliency=vis_sal_e,
                    steps=steps, solver=solver, return_gate=False,
                    qry_coords_01=qry_c_e, qry_valid_mask=qry_m_e, return_spatial=True,
                )
                return pred, zero_lp, [], gate_e, last_sp
            pred = self.integrate_encoded(
                x, vis_e, vis_roles=None, vis_mask=mask_e, q_summary=q_sum_e,
                prompt_encoded=prompt_e, prompt_mask=p_mask_e, vis_saliency=vis_sal_e,
                steps=steps, solver=solver, return_gate=False,
                qry_coords_01=qry_c_e, qry_valid_mask=qry_m_e, return_spatial=False,
            )
            return pred, zero_lp, [], gate_e

        dt = 1.0 / float(steps)
        sqrt_dt = math.sqrt(dt)
        branch_rank = {s: idx for idx, s in enumerate(branch_tuple)}
        sub_mult = self._subspace_sigma_mult(k_len, subspace_eta_mult, x.device)
        trajectory = []
        step_logps = []
        last_spatial = None
        for step in range(steps):
            want_sp = bool(return_spatial and (step == steps - 1))
            if want_sp:
                mu, last_spatial = self._drift_step_encoded(
                    x, step, dt, vis_e, eff_vis_mask=eff_vis_mask, q_summary=q_sum_e,
                    gate=gate_e, prompt_encoded=prompt_e, prompt_mask=p_mask_e, solver=solver,
                    qry_coords_01=qry_c_e, qry_valid_mask=qry_m_e, return_spatial=True,
                )
            else:
                mu = self._drift_step_encoded(
                    x, step, dt, vis_e, eff_vis_mask=eff_vis_mask, q_summary=q_sum_e,
                    gate=gate_e, prompt_encoded=prompt_e, prompt_mask=p_mask_e, solver=solver,
                    qry_coords_01=qry_c_e, qry_valid_mask=qry_m_e, return_spatial=False,
                )
            if step in branch_rank:
                rk = branch_rank[step]
                sigma = float(sde_eta) * (float(sde_decay) ** rk) * rms_0  # [B, 1, 1]
                if sub_mult is not None:
                    sigma = sigma * sub_mult  # [B, K, 1]
                if bool(antithetic) and bsz >= 2:
                    half = bsz // 2
                    eps_h = torch.randn((half, *x.shape[1:]), dtype=torch.float32, device=x.device, generator=generator)
                    if bsz % 2 == 0:
                        eps = torch.cat([eps_h, -eps_h], dim=0)
                    else:
                        eps_1 = torch.randn((1, *x.shape[1:]), dtype=torch.float32, device=x.device, generator=generator)
                        eps = torch.cat([eps_h, -eps_h, eps_1], dim=0)
                else:
                    eps = torch.randn(x.shape, dtype=torch.float32, device=x.device, generator=generator)
                x_next = mu + sigma * sqrt_dt * eps
                var = (sigma.pow(2) * dt).clamp_min(1e-12)
                # CLT unit-variance normalization (1 / sqrt(K * D)) prevents 1/(K*D) gradient vanishing
                scale_nd = math.sqrt(float(x.shape[1] * x.shape[2]))
                lp_step = -0.5 * scale_nd * ((x_next - mu).pow(2) / var).mean(dim=(1, 2))
                step_logps.append(lp_step)
                trajectory.append({
                    "step": int(step),
                    "x_cur": x.detach(),
                    "x_next": x_next.detach(),
                    "sigma": sigma.detach(),
                    "eps": eps.detach(),
                })
                x = x_next
            else:
                x = mu

        total_logp = torch.stack(step_logps, dim=0).mean(dim=0)
        if return_spatial:
            return x, total_logp, trajectory, gate_e, last_spatial
        return x, total_logp, trajectory, gate_e

    def rollout_sde(
        self,
        x_init,
        h_vis,
        vis_roles=None,
        vis_mask=None,
        q_summary=None,
        h_vis_l0=None,
        span_grids=None,
        q_tokens=None,
        q_mask=None,
        steps=4,
        solver="euler",
        sde_eta=0.18,
        sde_decay=0.70,
        branch_steps=(0, 1),
        antithetic=True,
        generator=None,
        h_vis_deepstack=None,
        subspace_eta_mult=None,
        return_spatial=False,
    ):
        """Encode Layer-0/4 visual & prompt features once (B=1) and branch G Flow-SDE trajectories."""
        vis_encoded, vis_sal = self.encode_visual_with_saliency(
            h_vis,
            vis_roles=vis_roles,
            h_vis_l0=h_vis_l0,
            vis_mask=vis_mask,
            span_grids=span_grids,
            h_vis_deepstack=h_vis_deepstack,
        )
        prompt_encoded = self.encode_question_tokens(q_tokens)
        return self.rollout_sde_encoded(
            x_init,
            vis_encoded,
            vis_roles=vis_roles,
            vis_mask=vis_mask,
            q_summary=q_summary,
            prompt_encoded=prompt_encoded,
            prompt_mask=q_mask,
            vis_saliency=vis_sal,
            steps=steps,
            solver=solver,
            sde_eta=sde_eta,
            sde_decay=sde_decay,
            branch_steps=branch_steps,
            antithetic=antithetic,
            generator=generator,
            span_grids=span_grids,
            subspace_eta_mult=subspace_eta_mult,
            return_spatial=return_spatial,
        )

    def recompute_sde_endpoint(
        self,
        x_init,
        trajectory,
        traj_indices=None,
        h_vis=None,
        vis_roles=None,
        vis_mask=None,
        q_summary=None,
        h_vis_l0=None,
        span_grids=None,
        q_tokens=None,
        q_mask=None,
        steps=4,
        solver="euler",
        h_vis_deepstack=None,
        return_spatial=False,
    ):
        """Differentiably replay recorded Flow-SDE noise realizations under live theta_flow (Pathwise Flow-GRPO).

        At `ppo_ep == 0` (when parameters equal rollout parameters), reproduces `rollout_sde` bit-for-bit
        while preserving full first-order autograd through Layer-4 `RegisterVelocityNet` (including
        `SpatialApertureHead` zoom bias) and Layer-0/DeepStack `CrossImageComparisonBlock`.
        """
        if steps < 1:
            raise ValueError("SDE integration steps must be >= 1")
        if solver not in SOLVERS:
            raise ValueError(f"Unsupported solver {solver}; expected one of {SOLVERS}")
        vis_enc, vis_sal = self.encode_visual_with_saliency(
            h_vis,
            vis_roles=vis_roles,
            h_vis_l0=h_vis_l0,
            vis_mask=vis_mask,
            span_grids=span_grids,
            h_vis_deepstack=h_vis_deepstack,
        )
        qry_c_1, qry_m_1 = self._prepare_query_coords(
            vis_enc, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids
        )
        prompt_enc = self.encode_question_tokens(q_tokens)
        gate = self.compute_gate(vis_enc, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary)

        if traj_indices is not None:
            idx_list = [int(i) for i in traj_indices]
        elif trajectory:
            idx_list = list(range(int(trajectory[0]["x_cur"].shape[0])))
        else:
            idx_list = list(range(int(x_init.shape[0])))
        m_bsz = len(idx_list)
        if m_bsz == 0:
            return (x_init[:0].float(), None) if return_spatial else x_init[:0].float()

        if x_init.shape[0] == 1:
            x = x_init.float().expand(m_bsz, -1, -1).contiguous()
        else:
            idx_t_init = torch.tensor(idx_list, device=x_init.device, dtype=torch.long)
            x = x_init.float().index_select(0, idx_t_init)
        k_len = x.shape[1]

        if qry_c_1 is not None:
            (
                vis_e, _, mask_e, q_sum_e, prompt_e, p_mask_e, vis_sal_e, gate_e, qry_c_e, qry_m_e
            ) = self._expand_encoded_context(
                m_bsz, vis_enc, vis_roles, vis_mask, q_summary, prompt_enc, q_mask, vis_sal, gate,
                qry_coords_01=qry_c_1, qry_valid_mask=qry_m_1,
            )
        else:
            (
                vis_e, _, mask_e, q_sum_e, prompt_e, p_mask_e, vis_sal_e, gate_e
            ) = self._expand_encoded_context(
                m_bsz, vis_enc, vis_roles, vis_mask, q_summary, prompt_enc, q_mask, vis_sal, gate
            )
            qry_c_e = qry_m_e = None
        eff_vis_mask = (
            build_dual_focus_visual_mask(mask_e, vis_sal_e, k_len, self.saliency_topk)
            if (self.saliency_topk > 0 and vis_sal_e is not None and mask_e is not None and mask_e.ndim == 2)
            else mask_e
        )

        noise_by_step = {}
        idx_t = torch.tensor(idx_list, device=x.device, dtype=torch.long)
        for tr in (trajectory or ()):
            s_idx = int(tr["step"])
            sig_raw = tr["sigma"].float().to(x.device)
            sig_sel = (
                sig_raw.index_select(0, idx_t)
                if sig_raw.shape[0] > 1
                else sig_raw.expand(m_bsz, *sig_raw.shape[1:])
            )
            if "eps" in tr:
                eps_sel = tr["eps"].float().to(x.device).index_select(0, idx_t)
                noise_by_step[s_idx] = (eps_sel, sig_sel)

        dt = 1.0 / float(steps)
        sqrt_dt = math.sqrt(dt)
        last_spatial = None
        for step in range(steps):
            want_sp = bool(return_spatial and (step == steps - 1))
            if want_sp:
                mu, last_spatial = self._drift_step_encoded(
                    x, step, dt, vis_e, eff_vis_mask=eff_vis_mask, q_summary=q_sum_e,
                    gate=gate_e, prompt_encoded=prompt_e, prompt_mask=p_mask_e, solver=solver,
                    qry_coords_01=qry_c_e, qry_valid_mask=qry_m_e, return_spatial=True,
                )
            else:
                mu = self._drift_step_encoded(
                    x, step, dt, vis_e, eff_vis_mask=eff_vis_mask, q_summary=q_sum_e,
                    gate=gate_e, prompt_encoded=prompt_e, prompt_mask=p_mask_e, solver=solver,
                    qry_coords_01=qry_c_e, qry_valid_mask=qry_m_e, return_spatial=False,
                )
            if step in noise_by_step:
                eps_s, sig_s = noise_by_step[step]
                x = mu + sig_s * sqrt_dt * eps_s
            else:
                x = mu
        if return_spatial:
            return x, last_spatial
        return x

    def evaluate_sde_logprob(
        self,
        trajectory,
        h_vis,
        vis_roles=None,
        vis_mask=None,
        q_summary=None,
        h_vis_l0=None,
        span_grids=None,
        q_tokens=None,
        q_mask=None,
        steps=4,
        solver="euler",
        ref_velocity_net=None,
        h_vis_deepstack=None,
    ):
        """Differentiably score recorded Flow-SDE transitions (+ exact closed-form Gaussian KL to ref)."""
        if not trajectory:
            device = h_vis.device if h_vis is not None else next(self.parameters()).device
            z = torch.zeros((1,), device=device, dtype=torch.float32)
            return z, z

        bsz = trajectory[0]["x_cur"].shape[0]
        k_len = trajectory[0]["x_cur"].shape[1]
        dt = 1.0 / float(steps)

        vis_enc, vis_sal = self.encode_visual_with_saliency(
            h_vis,
            vis_roles=vis_roles,
            h_vis_l0=h_vis_l0,
            vis_mask=vis_mask,
            span_grids=span_grids,
            h_vis_deepstack=h_vis_deepstack,
        )
        qry_c_1, qry_m_1 = self._prepare_query_coords(
            vis_enc, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids
        )
        prompt_enc = self.encode_question_tokens(q_tokens)
        gate = self.compute_gate(vis_enc, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary)
        if qry_c_1 is not None:
            (
                vis_e, _, mask_e, q_sum_e, prompt_e, p_mask_e, vis_sal_e, gate_e, qry_c_e, qry_m_e
            ) = self._expand_encoded_context(
                bsz, vis_enc, vis_roles, vis_mask, q_summary, prompt_enc, q_mask, vis_sal, gate,
                qry_coords_01=qry_c_1, qry_valid_mask=qry_m_1,
            )
        else:
            (
                vis_e, _, mask_e, q_sum_e, prompt_e, p_mask_e, vis_sal_e, gate_e
            ) = self._expand_encoded_context(
                bsz, vis_enc, vis_roles, vis_mask, q_summary, prompt_enc, q_mask, vis_sal, gate
            )
            qry_c_e = qry_m_e = None
        eff_vis_mask = (
            build_dual_focus_visual_mask(mask_e, vis_sal_e, k_len, self.saliency_topk)
            if (self.saliency_topk > 0 and vis_sal_e is not None and mask_e is not None and mask_e.ndim == 2)
            else mask_e
        )

        ref_ctx = None
        if ref_velocity_net is not None:
            with torch.no_grad():
                r_vis, r_sal = ref_velocity_net.encode_visual_with_saliency(
                    h_vis,
                    vis_roles=vis_roles,
                    h_vis_l0=h_vis_l0,
                    vis_mask=vis_mask,
                    span_grids=span_grids,
                    h_vis_deepstack=h_vis_deepstack,
                )
                r_qc_1, r_qm_1 = ref_velocity_net._prepare_query_coords(
                    r_vis, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids
                )
                r_prompt = ref_velocity_net.encode_question_tokens(q_tokens)
                r_gate = ref_velocity_net.compute_gate(r_vis, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary)
                if r_qc_1 is not None:
                    (
                        r_vis_e, _, r_mask_e, r_qsum_e, r_prompt_e, r_pmask_e, r_sal_e, r_gate_e, r_qc_e, r_qm_e
                    ) = ref_velocity_net._expand_encoded_context(
                        bsz, r_vis, vis_roles, vis_mask, q_summary, r_prompt, q_mask, r_sal, r_gate,
                        qry_coords_01=r_qc_1, qry_valid_mask=r_qm_1,
                    )
                else:
                    (
                        r_vis_e, _, r_mask_e, r_qsum_e, r_prompt_e, r_pmask_e, r_sal_e, r_gate_e
                    ) = ref_velocity_net._expand_encoded_context(
                        bsz, r_vis, vis_roles, vis_mask, q_summary, r_prompt, q_mask, r_sal, r_gate
                    )
                    r_qc_e = r_qm_e = None
                r_eff_mask = (
                    build_dual_focus_visual_mask(r_mask_e, r_sal_e, k_len, ref_velocity_net.saliency_topk)
                    if (ref_velocity_net.saliency_topk > 0 and r_sal_e is not None and r_mask_e is not None and r_mask_e.ndim == 2)
                    else r_mask_e
                )
                ref_ctx = (r_vis_e, r_eff_mask, r_qsum_e, r_gate_e, r_prompt_e, r_pmask_e, r_qc_e, r_qm_e)

        step_logps = []
        step_kls = []
        scale_nd = math.sqrt(float(k_len * trajectory[0]["x_cur"].shape[2]))
        for tr in trajectory:
            s_idx = int(tr["step"])
            x_cur = tr["x_cur"].float()
            x_next = tr["x_next"].float()
            sigma = tr["sigma"].float()
            var = (sigma.pow(2) * dt).clamp_min(1e-12)
            mu = self._drift_step_encoded(
                x_cur, s_idx, dt, vis_e, eff_vis_mask=eff_vis_mask, q_summary=q_sum_e,
                gate=gate_e, prompt_encoded=prompt_e, prompt_mask=p_mask_e, solver=solver,
                qry_coords_01=qry_c_e, qry_valid_mask=qry_m_e, return_spatial=False,
            )
            lp = -0.5 * scale_nd * ((x_next - mu).pow(2) / var).mean(dim=(1, 2))
            step_logps.append(lp)
            if ref_ctx is not None:
                with torch.no_grad():
                    mu_ref = ref_velocity_net._drift_step_encoded(
                        x_cur, s_idx, dt, ref_ctx[0], eff_vis_mask=ref_ctx[1], q_summary=ref_ctx[2],
                        gate=ref_ctx[3], prompt_encoded=ref_ctx[4], prompt_mask=ref_ctx[5], solver=solver,
                        qry_coords_01=ref_ctx[6], qry_valid_mask=ref_ctx[7], return_spatial=False,
                    )
                kl = 0.5 * ((mu - mu_ref).pow(2) / var).mean(dim=(1, 2))
                step_kls.append(kl)

        mean_logp = torch.stack(step_logps, dim=0).mean(dim=0)
        if step_kls:
            mean_kl = torch.stack(step_kls, dim=0).mean(dim=0)
        else:
            mean_kl = torch.zeros_like(mean_logp)
        return mean_logp, mean_kl


class LatentQueryReadout(nn.Module):
    """Post-ODE conflict-free latent readout: transported registers verify prompt options against visual cues.

    Decoupled from v_theta so Flow Matching (L_flow against image-level R*) has zero gradient conflict
    with user-question conditioning, while performing 2-hop evidence-to-option verification in continuous
    latent space before Layers 5..35 decode the answer token.
    """

    def __init__(self, hidden_size, flow_dim=1024, num_heads=8, mlp_ratio=2.0):
        super().__init__()
        if flow_dim % num_heads != 0:
            raise ValueError(f"flow_dim ({flow_dim}) must be divisible by num_heads ({num_heads})")
        self.flow_dim = int(flow_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.flow_dim // self.num_heads

        self.r_in = nn.Sequential(RMSNorm(hidden_size), nn.Linear(hidden_size, self.flow_dim, bias=False))
        self.q_kv = nn.Sequential(RMSNorm(hidden_size), nn.Linear(hidden_size, 2 * self.flow_dim, bias=False))

        self.norm_rq = RMSNorm(self.flow_dim)
        self.rq_q = nn.Linear(self.flow_dim, self.flow_dim, bias=False)
        self.rq_out = nn.Linear(self.flow_dim, self.flow_dim, bias=False)

        self.norm_rv = RMSNorm(self.flow_dim)
        self.norm_vis_kv = RMSNorm(self.flow_dim)
        self.rv_q = nn.Linear(self.flow_dim, self.flow_dim, bias=False)
        self.rv_kv = nn.Linear(self.flow_dim, 2 * self.flow_dim, bias=False)
        self.rv_out = nn.Linear(self.flow_dim, self.flow_dim, bias=False)

        self.norm_ffn = RMSNorm(self.flow_dim)
        hid = int(self.flow_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(self.flow_dim, hid, bias=False),
            nn.SiLU(),
            nn.Linear(hid, self.flow_dim, bias=False),
        )
        self.out_norm = RMSNorm(self.flow_dim)
        self.out_proj = nn.Linear(self.flow_dim, hidden_size, bias=False)
        # Exact zero initialization: Step 0 remains an exact identity matching Baseline
        nn.init.zeros_(self.out_proj.weight)

    def _mha(self, q, k, v, key_mask=None):
        bsz, nq, _ = q.shape
        nk = k.shape[1]
        q = q.view(bsz, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if key_mask is not None:
            attn_mask = key_mask[:, None, None, :] if key_mask.ndim == 2 else key_mask[:, None, :, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return out.transpose(1, 2).contiguous().view(bsz, nq, self.flow_dim)

    def forward(self, r_transported, q_tokens, q_mask=None, vis_encoded=None, vis_mask=None):
        if q_tokens is None or q_tokens.shape[1] == 0:
            return torch.zeros_like(r_transported, dtype=torch.float32)
        has_q = (
            q_mask.any(dim=1)
            if q_mask is not None
            else torch.ones((r_transported.shape[0],), device=r_transported.device, dtype=torch.bool)
        )
        if not has_q.any():
            return torch.zeros_like(r_transported, dtype=torch.float32)

        safe_q_mask = q_mask.clone() if q_mask is not None else None
        if safe_q_mask is not None and (~has_q).any():
            safe_q_mask[~has_q, 0] = True

        r = self.r_in(r_transported.float())
        kq, vq = self.q_kv(q_tokens.float()).chunk(2, dim=-1)
        r = r + self.rq_out(self._mha(self.rq_q(self.norm_rq(r)), kq, vq, key_mask=safe_q_mask))

        if vis_encoded is not None and vis_encoded.shape[1] > 0:
            has_v = (
                vis_mask.any(dim=1)
                if vis_mask is not None
                else torch.ones((r.shape[0],), device=r.device, dtype=torch.bool)
            )
            if has_v.any():
                safe_v_mask = vis_mask.clone() if vis_mask is not None else None
                if safe_v_mask is not None and (~has_v).any():
                    safe_v_mask[~has_v, 0] = True
                kv, vv = self.rv_kv(self.norm_vis_kv(vis_encoded[..., :self.flow_dim].float())).chunk(2, dim=-1)
                v_delta = self.rv_out(self._mha(self.rv_q(self.norm_rv(r)), kv, vv, key_mask=safe_v_mask))
                r = r + has_v.float()[:, None, None] * v_delta

        r = r + self.ffn(self.norm_ffn(r))
        delta = self.out_proj(self.out_norm(r))
        return delta * has_q.float()[:, None, None]


def compute_slot_orthogonality_loss(delta_r, num_slots=4):
    """Penalize off-diagonal cosine similarity between the M register slot centroids.

    Returns ``(ortho_loss_tensor, mean_abs_offdiag_cosine_float)``.
    """
    if num_slots <= 1:
        z = delta_r.new_zeros(())
        return z, 0.0
    bsz, k_len, dim = delta_r.shape
    if k_len % num_slots != 0:
        z = delta_r.new_zeros(())
        return z, 0.0
    per_slot = k_len // num_slots
    slots = delta_r.float().view(bsz, num_slots, per_slot, dim).mean(dim=2)  # [B, M, D]
    norms = slots.norm(dim=-1, keepdim=True)
    # Avoid NaN gradients when delta_r is exactly zero at step 0
    safe_slots = slots / norms.clamp_min(1e-6)
    gram = torch.bmm(safe_slots, safe_slots.transpose(1, 2))  # [B, M, M]
    eye = torch.eye(num_slots, device=delta_r.device, dtype=torch.bool).unsqueeze(0)
    off = gram.masked_select(~eye)
    ortho_loss = off.pow(2).mean()
    mean_abs_cos = float(off.detach().abs().mean().item())
    return ortho_loss, mean_abs_cos


@torch.no_grad()
def compute_effective_rank(delta_r):
    """Roy & Vetterli (2007) Shannon effective rank of transported registers in [1, K]."""
    mat = delta_r.detach().float()
    if mat.ndim == 3:
        mat = mat[0]
    if mat.norm().item() < 1e-8:
        return 0.0
    sv = torch.linalg.svdvals(mat)
    total = sv.sum().item()
    if total <= 1e-12:
        return 0.0
    p = (sv / total).clamp_min(1e-12)
    entropy = -(p * p.log()).sum().item()
    return float(math.exp(entropy))


class RegisterDispersionBank:
    """Class-aware ring buffer preventing cross-sample mode collapse onto a single attractor.

    Stores detached unit transport directions ``(u, defect_label)`` from recent defective
    images and penalizes cosine similarity above ``margin`` between DIFFERENT defect classes.
    Uses negligible memory (``max_size x D`` floats) and zero extra forward passes.
    """

    def __init__(self, max_size=48, margin=0.25):
        self.max_size = int(max_size)
        self.margin = float(margin)
        self.entries = deque(maxlen=self.max_size)

    def loss_and_update(self, delta_r, class_label):
        """Compute differentiable dispersion loss for current defective delta_r, then enqueue."""
        if not class_label:
            return delta_r.new_zeros(())
        vec = delta_r.float().mean(dim=(0, 1))  # [D]
        norm = vec.norm().clamp_min(1e-6)
        u = vec / norm

        neg_vecs = [v for (v, lbl) in self.entries if lbl != class_label]
        if neg_vecs and norm.item() > 1e-5:
            bank = torch.stack(neg_vecs, dim=0).to(device=u.device, dtype=torch.float32)
            sims = torch.mv(bank, u)  # [N_neg]
            loss = F.relu(sims - self.margin).pow(2).mean()
        else:
            loss = delta_r.new_zeros(())

        if norm.item() > 1e-5:
            self.entries.append((u.detach().cpu(), str(class_label)))
        return loss


def slice_spatial_prediction(spatial_pred, row_idx):
    """Slice a single row `b` out of a batched `SpatialApertureHead` prediction dict."""
    if not isinstance(spatial_pred, dict):
        return None
    i = int(row_idx)
    return {
        k: (v[i] if (torch.is_tensor(v) and v.ndim >= 1 and i < v.shape[0]) else v)
        for k, v in spatial_pred.items()
    }


def compute_spatial_aperture_loss(spatial_pred_b, record):
    """Supervise `SpatialApertureHead` with presence BCE (all images) + Box L1/GIoU + 3x3 Region CE (defective)."""
    if not isinstance(spatial_pred_b, dict) or not isinstance(record, dict):
        return None
    anom_logit = spatial_pred_b["anom_logit"].float().view(())
    is_def = bool(record.get("defective"))
    target_pres = anom_logit.new_ones(()) if is_def else anom_logit.new_zeros(())
    loss = F.binary_cross_entropy_with_logits(anom_logit, target_pres)
    if not is_def:
        return loss

    bbox_n = record.get("bbox_norm")
    if isinstance(bbox_n, (list, tuple)) and len(bbox_n) == 4:
        raw_vals = [float(v) for v in bbox_n]
        scale = 1000.0 if max(abs(v) for v in raw_vals) > 1.5 else 1.0
        gx1, gy1 = max(0.0, min(1.0, raw_vals[0] / scale)), max(0.0, min(1.0, raw_vals[1] / scale))
        gx2, gy2 = max(0.0, min(1.0, raw_vals[2] / scale)), max(0.0, min(1.0, raw_vals[3] / scale))
        if gx2 < gx1:
            gx1, gx2 = gx2, gx1
        if gy2 < gy1:
            gy1, gy2 = gy2, gy1
        if (gx2 - gx1) > 1e-3 and (gy2 - gy1) > 1e-3:
            pred_xyxy = spatial_pred_b["box_xyxy"].float().view(4)
            gt_xyxy = pred_xyxy.new_tensor([gx1, gy1, gx2, gy2])
            l1_box = F.l1_loss(pred_xyxy, gt_xyxy)

            px1, py1, px2, py2 = pred_xyxy[0], pred_xyxy[1], pred_xyxy[2], pred_xyxy[3]
            ix1 = torch.maximum(px1, gt_xyxy[0])
            iy1 = torch.maximum(py1, gt_xyxy[1])
            ix2 = torch.minimum(px2, gt_xyxy[2])
            iy2 = torch.minimum(py2, gt_xyxy[3])
            inter = (ix2 - ix1).clamp_min(0.0) * (iy2 - iy1).clamp_min(0.0)
            area_p = (px2 - px1).clamp_min(1e-4) * (py2 - py1).clamp_min(1e-4)
            area_g = (gt_xyxy[2] - gt_xyxy[0]) * (gt_xyxy[3] - gt_xyxy[1])
            union = (area_p + area_g - inter).clamp_min(1e-4)
            iou = inter / union

            ex1 = torch.minimum(px1, gt_xyxy[0])
            ey1 = torch.minimum(py1, gt_xyxy[1])
            ex2 = torch.maximum(px2, gt_xyxy[2])
            ey2 = torch.maximum(py2, gt_xyxy[3])
            area_c = ((ex2 - ex1) * (ey2 - ey1)).clamp_min(1e-4)
            giou = iou - (area_c - union) / area_c
            loss = loss + l1_box + (1.0 - giou)

    reg_idx = resolve_region_9_index(location=record.get("location"), bbox_norm=bbox_n)
    if reg_idx is not None and "grid_logits" in spatial_pred_b:
        g_logits = spatial_pred_b["grid_logits"].float().view(1, len(REGIONS_9))
        g_tgt = torch.tensor([int(reg_idx)], device=g_logits.device, dtype=torch.long)
        loss = loss + 0.50 * F.cross_entropy(g_logits, g_tgt)
    return loss


class PlatonicAlignmentBank:
    """Platonic Representation Alignment (Huh et al., ICML 2024; REPA, ICLR 2025) for Layer-4 Registers.

    Prevents pointwise L2 velocity regression from collapsing K=24 registers onto a 2D mean subspace
    (`erank ~ 2.5`) by aligning:
      1. 3-Subspace Directional Cosine Geometry (`R_eq`, `R_sp`, `R_mo`) with Step-0 smooth floor.
      2. Cross-Image Relational Neighborhood KL (`D_KL(p_T || p_S)`) over a FIFO Teacher memory bank.
      3. Teacher-Matched `[K, K]` Token Gram Geometry + Inter-Subspace Orthogonality (expands `erank`).
    Requires zero extra GPU forward passes (reuses cached stationary Teacher `x1*`).
    """

    def __init__(self, max_size=256, tau_teacher=0.12, tau_student=0.15):
        self.max_size = int(max_size)
        self.tau_teacher = max(1e-3, float(tau_teacher))
        self.tau_student = max(1e-3, float(tau_student))
        self.bank = deque(maxlen=self.max_size)

    def loss_and_update(self, delta_student, delta_teacher, update_bank=True):
        ds = delta_student.float()
        dt = delta_teacher.detach().float()
        if ds.ndim == 3:
            ds = ds[0]
        if dt.ndim == 3:
            dt = dt[0]
        k_len, _ = ds.shape
        dt_norm_rms = dt.pow(2).mean().sqrt().item()
        if dt_norm_rms <= 1e-6:
            return ds.new_zeros(())

        slices = subspace_slices(k_len)
        n_sub = len(slices)
        u_s_list = []
        u_t_list = []
        dir_terms = []
        for s_i, e_i in slices:
            v_s = ds[s_i:e_i].mean(dim=0)
            v_t = dt[s_i:e_i].mean(dim=0)
            t_len_l2 = (v_t.pow(2).sum() + 1e-12).sqrt()
            # Smooth Step-0 floor (0.10 * ||v_t||) prevents 1/eps gradient spike when v_s == 0 at Step 0!
            eps_s = torch.clamp(0.10 * t_len_l2.detach(), min=1e-3)
            u_s = v_s / (v_s.pow(2).sum() + eps_s.pow(2)).sqrt()
            u_t = v_t / t_len_l2
            u_s_list.append(u_s)
            u_t_list.append(u_t)
            dir_terms.append(1.0 - torch.dot(u_s, u_t))
        loss_dir = torch.stack(dir_terms).mean()

        inv_sqrt_m = 1.0 / math.sqrt(float(n_sub))
        z_s = torch.cat(u_s_list, dim=-1) * inv_sqrt_m  # [n_sub * D]
        z_t = torch.cat(u_t_list, dim=-1) * inv_sqrt_m

        if len(self.bank) >= 4:
            hist = torch.stack(list(self.bank), dim=0).to(device=ds.device, dtype=torch.float32)
            cands = torch.cat([z_t.unsqueeze(0), hist], dim=0)  # [1 + M, n_sub * D]
            logits_t = torch.mv(cands, z_t) / self.tau_teacher
            logits_s = torch.mv(cands, z_s) / self.tau_student
            p_t = F.softmax(logits_t, dim=0)
            log_p_s = F.log_softmax(logits_s, dim=0)
            loss_rel = self.tau_student * F.kl_div(log_p_s.unsqueeze(0), p_t.unsqueeze(0), reduction="batchmean")
        else:
            loss_rel = ds.new_zeros(())

        # Teacher-Guided [K, K] Token Gram Matching + Inter-Subspace Orthogonality
        row_t_l2 = (dt.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
        eps_row = torch.clamp(0.10 * row_t_l2.mean().detach(), min=1e-3)
        u_rows_s = ds / (ds.pow(2).sum(dim=-1, keepdim=True) + eps_row.pow(2)).sqrt()
        u_rows_t = dt / row_t_l2
        if k_len >= 2:
            gram_s = torch.mm(u_rows_s, u_rows_s.t())
            gram_t = torch.mm(u_rows_t, u_rows_t.t())
            off_mask = ~torch.eye(k_len, device=ds.device, dtype=torch.bool)
            off_s = gram_s.masked_select(off_mask)
            off_t = gram_t.masked_select(off_mask)
            ceil_t = torch.clamp(off_t.abs(), min=0.35)
            loss_gram = (off_s - off_t).pow(2).mean() + F.relu(off_s.abs() - ceil_t).pow(2).mean()
        else:
            loss_gram = ds.new_zeros(())

        if n_sub >= 2:
            sub_mat = torch.stack(u_s_list, dim=0)
            sub_gram = torch.mm(sub_mat, sub_mat.t())
            sub_off = sub_gram.masked_select(~torch.eye(n_sub, device=ds.device, dtype=torch.bool))
            loss_gram = loss_gram + F.relu(sub_off.abs() - 0.20).pow(2).mean()

        if update_bank and float(z_t.norm().item()) > 0.25:
            self.bank.append(z_t.detach().cpu())
        return loss_dir + 0.50 * loss_rel + 0.50 * loss_gram


def locate_visual_spans(input_ids_1d, vision_start_id, vision_end_id, image_token_id):
    """Locate visual token roles (1=ref, 2=query) and the register insertion index after last image."""
    ids = input_ids_1d.tolist()
    ends = [i for i, tok in enumerate(ids) if tok == vision_end_id]
    if not ends:
        img_pos = [i for i, tok in enumerate(ids) if tok == image_token_id]
        if not img_pos:
            raise ValueError("No visual tokens found in input_ids; cannot place registers")
        insert_pos = img_pos[-1] + 1
        roles = [2 if tok == image_token_id else 0 for tok in ids]
        return insert_pos, roles

    insert_pos = ends[-1] + 1
    starts = [i for i, tok in enumerate(ids) if tok == vision_start_id]
    spans = []
    for end_idx in ends:
        matching_starts = [s for s in starts if s < end_idx]
        start_idx = matching_starts[-1] if matching_starts else 0
        spans.append((start_idx, end_idx))

    roles = [0] * len(ids)
    for span_idx, (s, e) in enumerate(spans):
        role = 2 if span_idx == len(spans) - 1 else 1
        for pos in range(s, e + 1):
            if ids[pos] == image_token_id:
                roles[pos] = role
    return insert_pos, roles


def _contiguous_role_counts(roles_1d, target_role, input_ids_row=None, vision_end_id=None):
    """Count token lengths of each distinct image span matching `target_role` (supports 1..M reference images)."""
    counts = []
    cur = 0
    ids_list = input_ids_row.tolist() if torch.is_tensor(input_ids_row) else list(input_ids_row or [])
    for idx, r in enumerate(roles_1d):
        if int(r) == int(target_role):
            cur += 1
        elif ids_list and vision_end_id is not None and ids_list[idx] == int(vision_end_id) and cur > 0:
            counts.append(cur)
            cur = 0
    if cur > 0:
        counts.append(cur)
    return counts


def insert_register_tokens(inputs, reg_token_ids, vision_start_id, vision_end_id, image_token_id):
    """Insert K register placeholder tokens right after the query image's <|vision_end|>."""
    input_ids = inputs["input_ids"]
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    reg_ids = torch.as_tensor(reg_token_ids, dtype=input_ids.dtype, device=device)
    k = int(reg_ids.numel())
    if k < 1:
        raise ValueError("num_registers must be >= 1")

    new_ids_list, new_mask_list, role_list, reg_slices, span_grids = [], [], [], [], []
    extra_seq_keys = [key for key in ("mm_token_type_ids", "token_type_ids") if key in inputs]
    new_extras = {key: [] for key in extra_seq_keys}

    attn_mask = inputs.get("attention_mask")
    if attn_mask is None:
        attn_mask = torch.ones_like(input_ids)

    grid_thw = inputs.get("image_grid_thw")
    grid_cursor = 0
    n_grid_rows = int(grid_thw.shape[0]) if (torch.is_tensor(grid_thw) and grid_thw.ndim == 2) else 0

    for b in range(bsz):
        ins, roles = locate_visual_spans(input_ids[b], vision_start_id, vision_end_id, image_token_id)
        ref_counts = _contiguous_role_counts(roles, 1, input_ids_row=input_ids[b], vision_end_id=vision_end_id)
        n_qry_tok = sum(1 for r in roles if r == 2)
        ref_hw = qry_hw = None
        ref_spans = []
        for n_ri in ref_counts:
            hw_i = _resolve_span_grid_hw(grid_thw[grid_cursor], n_ri) if grid_cursor < n_grid_rows else None
            ref_spans.append((int(n_ri), hw_i))
            grid_cursor += 1
        if len(ref_spans) == 1:
            ref_hw = ref_spans[0][1]
        if n_qry_tok > 0:
            if grid_cursor < n_grid_rows:
                qry_hw = _resolve_span_grid_hw(grid_thw[grid_cursor], n_qry_tok)
            grid_cursor += 1
        span_grids.append({"ref": ref_hw, "ref_spans": ref_spans, "qry": qry_hw})

        row_ids = torch.cat([input_ids[b, :ins], reg_ids, input_ids[b, ins:]], dim=0)
        row_mask = torch.cat([
            attn_mask[b, :ins],
            torch.ones((k,), dtype=attn_mask.dtype, device=device),
            attn_mask[b, ins:],
        ], dim=0)
        row_roles = roles[:ins] + [0] * k + roles[ins:]
        new_ids_list.append(row_ids)
        new_mask_list.append(row_mask)
        role_list.append(torch.tensor(row_roles, dtype=torch.long, device=device))
        reg_slices.append((ins, ins + k))
        for key in extra_seq_keys:
            src = inputs[key][b]
            new_extras[key].append(torch.cat([
                src[:ins],
                torch.zeros((k,), dtype=src.dtype, device=device),
                src[ins:],
            ], dim=0))

    new_inputs = dict(inputs)
    new_inputs["input_ids"] = torch.stack(new_ids_list, dim=0)
    new_inputs["attention_mask"] = torch.stack(new_mask_list, dim=0)
    for key in extra_seq_keys:
        new_inputs[key] = torch.stack(new_extras[key], dim=0)
    new_inputs.pop("position_ids", None)
    meta = dict(
        orig_seq_len=seq_len,
        new_seq_len=seq_len + k,
        num_registers=k,
        reg_slices=reg_slices,
        visual_roles=torch.stack(role_list, dim=0),
        span_grids=span_grids,
    )
    return new_inputs, meta


def strip_register_tokens(sequences, reg_slices):
    """Remove the K inserted register positions from generated token IDs."""
    bsz = sequences.shape[0]
    n_slices = len(reg_slices)
    if bsz != n_slices:
        if bsz % n_slices != 0:
            raise ValueError(f"Batch mismatch between sequences ({bsz}) and reg_slices ({n_slices})")
        rep = bsz // n_slices
        reg_slices = [s for s in reg_slices for _ in range(rep)]
    out = []
    for b, (start, end) in enumerate(reg_slices):
        seq = sequences[b]
        out.append(torch.cat([seq[:start], seq[end:]], dim=0))
    return torch.stack(out, dim=0)


def default_placeholder_token_id(tokenizer):
    """Select a clean, single-token neutral placeholder (never EOS/BOS/vision special token)."""
    for candidate in (" .", ".", " ", ","):
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    pad = getattr(tokenizer, "pad_token_id", None)
    return int(pad) if pad is not None else 0


def _config_vision_ids(model, tokenizer=None):
    cfg = model.config
    vs = getattr(cfg, "vision_start_token_id", None)
    ve = getattr(cfg, "vision_end_token_id", None)
    im = getattr(cfg, "image_token_id", None)
    if tokenizer is not None:
        if vs is None:
            vs = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        if ve is None:
            ve = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        if im is None:
            im = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    return int(vs), int(ve), int(im)


def _decoder_layers(base_model):
    root = base_model.get_base_model() if hasattr(base_model, "get_base_model") else base_model
    candidates = [
        lambda m: m.model.language_model.layers,
        lambda m: m.language_model.model.layers,
        lambda m: m.language_model.layers,
        lambda m: m.model.layers,
    ]
    for fn in candidates:
        try:
            layers = fn(root)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return layers
        except AttributeError:
            continue
    raise AttributeError("Could not locate decoder layers on Qwen3-VL model")


def _text_backbone(base_model):
    """Locate the Qwen3VLTextModel owner module of `.layers` (where `._deepstack_process` lives)."""
    root = base_model.get_base_model() if hasattr(base_model, "get_base_model") else base_model
    candidates = [
        lambda m: m.model.language_model,
        lambda m: m.language_model.model,
        lambda m: m.language_model,
        lambda m: m.model,
        lambda m: m,
    ]
    for fn in candidates:
        try:
            obj = fn(root)
            layers = getattr(obj, "layers", None)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return obj
        except AttributeError:
            continue
    return None


def _embed_tokens(base_model):
    emb = base_model.get_input_embeddings()
    if emb is None:
        raise AttributeError("Base model has no input embedding module")
    return emb


def get_text_hidden_size(base_model):
    cfg = base_model.config
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
        return int(text_cfg.hidden_size)
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    return int(_embed_tokens(base_model).weight.shape[1])


@torch.no_grad()
def extract_teacher_targets_multi_layer(base_model, teacher_inputs, layer_indices, num_registers):
    """Capture last-K hidden states across multiple layers in a single frozen teacher pass."""
    layers = _decoder_layers(base_model)
    unique_layers = sorted(set(int(i) for i in layer_indices))
    if not unique_layers:
        return {}
    max_layer = unique_layers[-1]
    captured = {}
    handles = []

    def make_hook(idx):
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] > 1:
                captured[idx] = hidden[:, -num_registers:, :].detach().float()
                if idx == max_layer:
                    raise _StopAfterLayer()
            return output
        return hook

    was_training = base_model.training
    base_model.eval()
    try:
        for idx in unique_layers:
            handles.append(layers[idx].register_forward_hook(make_hook(idx)))
        try:
            base_model(**teacher_inputs, use_cache=False)
        except _StopAfterLayer:
            pass
    finally:
        for h in handles:
            h.remove()
        if was_training:
            base_model.train()
    if set(captured) != set(unique_layers):
        raise RuntimeError(f"Missing teacher captures: expected {unique_layers}, got {sorted(captured)}")
    return captured


def _extract_visual_context(hidden_states, visual_roles):
    """Pack per-sample visual hidden states into [B, max_V, D] + roles + boolean mask."""
    bsz, _, dim = hidden_states.shape
    device = hidden_states.device
    vis_chunks, role_chunks, lengths = [], [], []
    for b in range(bsz):
        mask = visual_roles[b] > 0
        vis_chunks.append(hidden_states[b, mask, :])
        role_chunks.append(visual_roles[b, mask])
        lengths.append(int(mask.sum().item()))
    max_v = max(lengths) if lengths else 0
    if max_v == 0:
        return (
            torch.zeros((bsz, 0, dim), device=device, dtype=hidden_states.dtype),
            torch.zeros((bsz, 0), device=device, dtype=torch.long),
            torch.zeros((bsz, 0), device=device, dtype=torch.bool),
        )
    padded_v = torch.zeros((bsz, max_v, dim), device=device, dtype=hidden_states.dtype)
    padded_r = torch.zeros((bsz, max_v), device=device, dtype=torch.long)
    valid = torch.zeros((bsz, max_v), device=device, dtype=torch.bool)
    for b, (v, r, n) in enumerate(zip(vis_chunks, role_chunks, lengths)):
        if n > 0:
            padded_v[b, :n] = v
            padded_r[b, :n] = r
            valid[b, :n] = True
    return padded_v, padded_r, valid


def _extract_question_context(hidden_states, reg_slices, attention_mask=None, target_lengths=None):
    """Extract prompt-only post-register question & candidate-option tokens + mean summary (zero answer leak)."""
    bsz, seq_len, dim = hidden_states.shape
    device = hidden_states.device
    chunks, lengths, summaries = [], [], []
    for b, (_, reg_end) in enumerate(reg_slices):
        t_len = max(0, int(target_lengths[b])) if target_lengths is not None else 0
        prompt_end = max(reg_end, seq_len - t_len)
        if reg_end >= prompt_end:
            chunks.append(hidden_states.new_zeros((0, dim)))
            lengths.append(0)
            summaries.append(torch.zeros((dim,), device=device, dtype=hidden_states.dtype))
            continue
        tail = hidden_states[b, reg_end:prompt_end, :]
        if attention_mask is not None:
            m = attention_mask[b, reg_end:prompt_end].bool()
            tail = tail[m] if m.any() else tail
        chunks.append(tail)
        lengths.append(int(tail.shape[0]))
        summaries.append(tail.mean(dim=0))

    max_q = max(lengths) if lengths else 0
    padded_q = torch.zeros((bsz, max_q, dim), device=device, dtype=hidden_states.dtype)
    q_mask = torch.zeros((bsz, max_q), device=device, dtype=torch.bool)
    for b, (ch, n) in enumerate(zip(chunks, lengths)):
        if n > 0:
            padded_q[b, :n] = ch
            q_mask[b, :n] = True
    return padded_q, q_mask, torch.stack(summaries, dim=0)


def _extract_question_summary(hidden_states, reg_slices, attention_mask=None, target_lengths=None):
    """Mean-pool prompt-only post-register question tokens at layer l."""
    _, _, summaries = _extract_question_context(
        hidden_states, reg_slices, attention_mask=attention_mask, target_lengths=target_lengths
    )
    return summaries


def apply_trust_ball_bound(h_r, delta_r, max_ratio):
    """Direction-preserving radial Trust-Ball saturation: ||delta_bounded||_rms < max_ratio * ||h_r||_rms.

    Preserves 100% of register cosine geometry and effective rank (`erank`) while guaranteeing
    registers never grow into high-norm attention sinks that starve raw visual tokens in Layers 5..35.
    """
    max_ratio = float(max_ratio)
    hr_f = h_r.float()
    dr_f = delta_r.float()
    if max_ratio <= 0.0:
        return hr_f + dr_f, dr_f
    hr_rms = hr_f.detach().pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(1e-6).sqrt()
    cap = max_ratio * hr_rms
    dr_rms = dr_f.pow(2).mean(dim=(1, 2), keepdim=True).add(1e-12).sqrt()
    scale = (cap * torch.tanh(dr_rms / cap.clamp_min(1e-6))) / dr_rms
    bounded_delta = dr_f * scale
    return hr_f + bounded_delta, bounded_delta


class FlowRegModule(nn.Module):
    """Trainable parameter container (register embeddings + RegisterVelocityNet) for saving/loading."""

    def __init__(
        self,
        hidden_size,
        num_registers=24,
        layer_idx=12,
        mode="flow",
        flow_dim=1024,
        num_blocks=4,
        num_heads=8,
        ode_steps=4,
        solver="euler",
        flow_source="bridge",
        noise_sigma=0.05,
        condition_on_question=False,
        use_gate=False,
        num_slots=1,
        use_l0_comparison=False,
        bidirectional_l0=False,
        spatial_l0=False,
        robust_snr_l0=False,
        mass_l0=False,
        pos2d=False,
        max_transport_ratio=0.0,
        query_readout=False,
        prompt_cross_attn=False,
        saliency_topk=0,
        deepstack_l0=False,
        self_context_l0=False,
        spatial_mass_l0=False,
        platonic_subspaces=False,
        placeholder_token_id=0,
        init_register_embeds=None,
        shared_defect_evidence=False,
        patch_contribution=False,
        paired_scatter=False,
        patch_delta=False,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Invalid mode {mode}; expected one of {MODES}")
        if flow_source not in SOURCES:
            raise ValueError(f"Invalid flow_source {flow_source}; expected one of {SOURCES}")
        if solver not in SOLVERS:
            raise ValueError(f"Invalid solver {solver}; expected one of {SOLVERS}")
        eff_cond_q = bool(condition_on_question or prompt_cross_attn)
        self.config = dict(
            hidden_size=int(hidden_size),
            num_registers=int(num_registers),
            layer_idx=int(layer_idx),
            mode=str(mode),
            flow_dim=int(flow_dim),
            num_blocks=int(num_blocks),
            num_heads=int(num_heads),
            ode_steps=int(ode_steps),
            solver=str(solver),
            flow_source=str(flow_source),
            noise_sigma=float(noise_sigma),
            condition_on_question=eff_cond_q,
            use_gate=bool(use_gate),
            num_slots=int(num_slots),
            use_l0_comparison=bool(use_l0_comparison),
            bidirectional_l0=bool(bidirectional_l0),
            spatial_l0=bool(spatial_l0),
            robust_snr_l0=bool(robust_snr_l0),
            mass_l0=bool(mass_l0),
            pos2d=bool(pos2d),
            max_transport_ratio=max(0.0, float(max_transport_ratio)),
            query_readout=bool(query_readout),
            prompt_cross_attn=bool(prompt_cross_attn),
            saliency_topk=max(0, int(saliency_topk)),
            deepstack_l0=bool(deepstack_l0),
            self_context_l0=bool(self_context_l0),
            spatial_mass_l0=bool(spatial_mass_l0),
            platonic_subspaces=bool(platonic_subspaces) and (int(num_registers) >= 3),
            placeholder_token_id=int(placeholder_token_id),
        )
        if shared_defect_evidence:
            validate_shared_defect_evidence(**self.config)
            self.config["shared_defect_evidence"] = True
        if patch_contribution or paired_scatter:
            validate_patch_contribution(**self.config)
            self.config["patch_contribution"] = True
        if paired_scatter:
            self.config["paired_scatter"] = True
        if patch_delta:
            if not paired_scatter:
                raise ValueError("patch_delta requires paired_scatter")
            self.config["patch_delta"] = True
        if init_register_embeds is not None:
            init = init_register_embeds.detach().float().clone()
            if init.shape != (num_registers, hidden_size):
                raise ValueError(f"Expected init_register_embeds shape {(num_registers, hidden_size)}, got {tuple(init.shape)}")
        else:
            init = torch.zeros((num_registers, hidden_size), dtype=torch.float32)
        self.register_embeds = nn.Parameter(init)
        self.velocity_net = (
            None
            if mode == "oracle"
            else RegisterVelocityNet(
                hidden_size=hidden_size,
                num_registers=num_registers,
                flow_dim=flow_dim,
                num_blocks=num_blocks,
                num_heads=num_heads,
                condition_on_question=eff_cond_q,
                use_gate=use_gate,
                num_slots=num_slots,
                use_l0_comparison=use_l0_comparison,
                bidirectional_l0=bidirectional_l0,
                spatial_l0=spatial_l0,
                robust_snr_l0=robust_snr_l0,
                mass_l0=mass_l0,
                pos2d=pos2d,
                prompt_cross_attn=prompt_cross_attn,
                saliency_topk=saliency_topk,
                deepstack_l0=deepstack_l0,
                self_context_l0=self_context_l0,
                spatial_mass_l0=spatial_mass_l0,
                platonic_subspaces=platonic_subspaces,
                shared_defect_evidence=shared_defect_evidence,
                patch_contribution=patch_contribution,
                paired_scatter=paired_scatter,
                patch_delta=patch_delta,
            )
        )
        self.query_readout = (
            LatentQueryReadout(hidden_size=hidden_size, flow_dim=flow_dim, num_heads=num_heads)
            if (mode != "oracle" and bool(query_readout))
            else None
        )

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "flowreg_config.json").write_text(
            json.dumps(self.config, indent=2, sort_keys=True), encoding="utf-8"
        )
        torch.save(self.state_dict(), directory / "flowreg_weights.pt")

    @classmethod
    def from_pretrained(cls, directory, map_location="cpu", *, enable_shared_defect_evidence=False):
        directory = Path(directory)
        cfg = json.loads((directory / "flowreg_config.json").read_text(encoding="utf-8"))
        if enable_shared_defect_evidence:
            cfg["shared_defect_evidence"] = True
        # Backward compatible with v1/v2/v3/v4 checkpoints missing newer flags
        cfg.setdefault("use_gate", False)
        cfg.setdefault("num_slots", 1)
        cfg.setdefault("use_l0_comparison", False)
        cfg.setdefault("bidirectional_l0", False)
        cfg.setdefault("spatial_l0", False)
        cfg.setdefault("robust_snr_l0", False)
        cfg.setdefault("mass_l0", False)
        cfg.setdefault("pos2d", False)
        cfg.setdefault("max_transport_ratio", 0.0)
        cfg.setdefault("query_readout", False)
        if "option_cross_attn" in cfg and "prompt_cross_attn" not in cfg:
            cfg["prompt_cross_attn"] = bool(cfg.pop("option_cross_attn"))
        cfg.setdefault("prompt_cross_attn", False)
        cfg.setdefault("saliency_topk", 0)
        cfg.setdefault("deepstack_l0", False)
        cfg.setdefault("self_context_l0", False)
        cfg.setdefault("spatial_mass_l0", False)
        cfg.setdefault("platonic_subspaces", False)
        module = cls(**cfg)
        state = torch.load(directory / "flowreg_weights.pt", map_location=map_location, weights_only=True)
        module.load_state_dict(state, strict=True)
        return module


def resample_sequence_states(seq_3d, target_len):
    """Adaptively resample [B, L, D] full-evidence states onto [B, K, D] without pad/truncation loss."""
    bsz, cur_len, dim = seq_3d.shape
    target_len = int(target_len)
    if cur_len == target_len:
        return seq_3d
    if cur_len == 1:
        return seq_3d.expand(bsz, target_len, dim).contiguous()
    # Linear interpolation along sequence length preserves full narrative ordering (appearance -> impact)
    trans = seq_3d.float().transpose(1, 2)  # [B, D, L]
    pooled = F.interpolate(trans, size=target_len, mode="linear", align_corners=False)
    return pooled.transpose(1, 2).contiguous()


def make_fixed_length_tokens(tokenizer, text, num_tokens, pad_token_id):
    """Tokenize grounded summary text to exact length K for legacy fixed-length teacher extraction."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) >= num_tokens:
        return ids[:num_tokens]
    return ids + [int(pad_token_id)] * (num_tokens - len(ids))


def make_factorized_teacher_tokens(tokenizer, slot_facts, num_registers, pad_token_id):
    """Tokenize 4 disentangled semantic slots (Status/Spatial/Geometry/Photometry) to exact K tokens."""
    per_slot = num_registers // len(SLOT_KEYS)
    if per_slot * len(SLOT_KEYS) != num_registers:
        raise ValueError(f"num_registers ({num_registers}) must be divisible by {len(SLOT_KEYS)} for factorized teacher")
    out = []
    for key in SLOT_KEYS:
        text = " " + str(slot_facts.get(key, ""))
        out.extend(make_fixed_length_tokens(tokenizer, text, per_slot, pad_token_id))
    return out


def concise_summary(record):
    """Compact debiased defect/normal summary that fits cleanly within K=24 tokens."""
    if not record.get("defective"):
        return "Normal: no defect visible; surface matches normal reference."
    dtype = record.get("defect_type") or "surface defect"
    loc = record.get("location") or "surface"
    size_l = record.get("size_label") or "visible"
    shape = record.get("shape") or "irregular"
    orient = record.get("orientation")
    shape_text = f"{orient} {shape}" if (shape == "elongated" and orient) else shape
    contrast = record.get("contrast") or ""
    if "darker" in contrast:
        short_c = "darker"
    elif "brighter" in contrast:
        short_c = "brighter"
    else:
        short_c = "similar brightness"
    if record.get("photometric_salient", True):
        tone = record.get("tone") or "discolored"
        return f"Defect: {dtype} at {loc} ({size_l}, {shape_text}, {tone}, {short_c})."
    regime = record.get("anomaly_regime") or "physical"
    return f"{regime.capitalize()} defect: {dtype} at {loc} ({size_l}, {shape_text}, {short_c})."


def load_zoom_crop(image_path, zoom_crop, min_edge=384, max_edge=768):
    """Crop the ground-truth defect region and upscale small defects for crystal-clear Teacher vision."""
    from PIL import Image

    with Image.open(image_path) as photo:
        img = photo.convert("RGB")
    if zoom_crop is not None:
        img = img.crop(tuple(int(v) for v in zoom_crop))
    longest = max(img.size)
    if longest < min_edge:
        scale = min_edge / max(1, longest)
    elif longest > max_edge:
        scale = max_edge / longest
    else:
        scale = 1.0
    if abs(scale - 1.0) > 1e-3:
        img = img.resize(
            (max(1, round(img.width * scale)), max(1, round(img.height * scale))),
            Image.Resampling.BICUBIC,
        )
    return img


def build_teacher_inputs(
    processor,
    record,
    num_registers,
    pad_token_id,
    teacher_mode="visual_semantic",
    num_slots=1,
    include_full_query=False,
    device="cuda:0",
):
    """Construct Privileged Self-Teacher inputs whose final K tokens define x_1^(l)."""
    from PIL import Image

    if teacher_mode not in ("register_aligned", "visual_semantic", "visual_only"):
        raise ValueError(f"Unsupported teacher_mode: {teacher_mode}")
    canon_ref = record.get("_canonical_ref") if ("_canonical_ref" in record) else record.get("ref")

    if teacher_mode == "register_aligned":
        # Position-Aligned Register Teacher: places privileged zoomed view & spatial/regime cue BEFORE the
        # full inspection image, then places exact K register tokens immediately after `<|vision_end|>`
        # (matching Student's syntactic & M-RoPE register slot 1-to-1 with zero BPE subword interpolation!).
        images = []
        content = []
        rich_ev = str(record.get("rich_evidence") or "").strip()
        cue_txt = rich_ev if rich_ev else concise_summary(record)
        bbox_n = record.get("bbox_norm")
        loc_txt = str(record.get("location") or "").strip()
        if record.get("defective"):
            if record.get("zoom_crop") is not None and record.get("anomaly_regime") != "logical":
                images.append(load_zoom_crop(record["image"], record.get("zoom_crop")))
                content.append({"type": "text", "text": "Privileged zoomed anomaly view:"})
                content.append({"type": "image"})
            box_prefix = ""
            if isinstance(bbox_n, (list, tuple)) and len(bbox_n) == 4:
                b4 = [int(round(float(v))) for v in bbox_n]
                box_prefix = f"Box: [{b4[0]}, {b4[1]}, {b4[2]}, {b4[3]}]" + (f" ({loc_txt}). " if loc_txt else ". ")
            elif loc_txt:
                box_prefix = f"Region: {loc_txt}. "
            content.append({"type": "text", "text": f"Grounded inspection cue: {box_prefix}{cue_txt}"})
        else:
            content.append({"type": "text", "text": f"Grounded inspection cue: Box: none. {cue_txt}"})

        if canon_ref is not None:
            with Image.open(canon_ref) as ref_im:
                images.append(ref_im.convert("RGB"))
            content.append({"type": "text", "text": "Inspect the product using this normal reference image."})
            content.append({"type": "image"})

        with Image.open(record["image"]) as q_im:
            images.append(q_im.convert("RGB"))
        content.append({"type": "text", "text": "Here is the product image to inspect."})
        content.append({"type": "image"})

        prompt = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=False,
        )
        raw_inp = processor(text=[prompt], images=images, return_tensors="pt")
        inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in raw_inp.items()}

        # Slice immediately after the last `<|vision_end|>` (the Full Query Image!) and append exact K registers
        ve_id = getattr(processor.tokenizer, "convert_tokens_to_ids", lambda _t: None)("<|vision_end|>")
        ids_1d = inputs["input_ids"][0]
        if isinstance(ve_id, int) and ve_id >= 0:
            ve_hits = (ids_1d == ve_id).nonzero(as_tuple=False)
            if ve_hits.numel() > 0:
                cut = int(ve_hits[-1].item()) + 1
                inputs["input_ids"] = inputs["input_ids"][:, :cut]
                if "attention_mask" in inputs:
                    inputs["attention_mask"] = inputs["attention_mask"][:, :cut]
                for key in ("mm_token_type_ids", "token_type_ids"):
                    if key in inputs:
                        inputs[key] = inputs[key][:, :cut]

        k_reg = int(num_registers)
        reg_tail = torch.full((1, k_reg), int(pad_token_id), dtype=inputs["input_ids"].dtype, device=device)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], reg_tail], dim=1)
        inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(reg_tail)], dim=1)
        for key in ("mm_token_type_ids", "token_type_ids"):
            if key in inputs:
                inputs[key] = torch.cat([inputs[key], inputs[key].new_zeros(reg_tail.shape)], dim=1)
        inputs.pop("position_ids", None)
        inputs["_evidence_span_len"] = k_reg
        if record.get("_latent_op") is not None:
            inputs["_latent_op"] = record["_latent_op"]
        return inputs

    images = []
    content = []
    if canon_ref is not None:
        with Image.open(canon_ref) as ref_im:
            images.append(ref_im.convert("RGB"))
        content.append({"type": "text", "text": "Normal reference product image:"})
        content.append({"type": "image"})

    if record.get("defective"):
        if include_full_query and record.get("zoom_crop") is not None:
            images.append(load_zoom_crop(record["image"], zoom_crop=None, min_edge=384, max_edge=768))
            content.append({"type": "text", "text": "Full inspection product image:"})
            content.append({"type": "image"})
        images.append(load_zoom_crop(record["image"], record.get("zoom_crop")))
        content.append({"type": "text", "text": "Zoomed-in view of the manufacturing defect:"})
        content.append({"type": "image"})
    else:
        with Image.open(record["image"]) as q_im:
            images.append(q_im.convert("RGB"))
        content.append({"type": "text", "text": "Inspection product image:"})
        content.append({"type": "image"})

    evidence_span_len = num_registers
    if teacher_mode == "visual_semantic":
        content.append({"type": "text", "text": "Grounded inspection evidence:"})
        rich_ev = str(record.get("rich_evidence") or "").strip()
        slot_facts = record.get("slot_facts")
        if rich_ev and int(num_slots) == 1:
            bbox_n = record.get("bbox_norm")
            loc_txt = str(record.get("location") or "").strip()
            if (
                record.get("defective")
                and isinstance(bbox_n, (list, tuple))
                and len(bbox_n) == 4
                and not rich_ev.startswith("Box:")
            ):
                b4 = [max(0, min(1000, int(round(float(v))))) for v in bbox_n]
                box_hdr = f"Box: [{b4[0]}, {b4[1]}, {b4[2]}, {b4[3]}]" + (f" ({loc_txt}). " if loc_txt else ". ")
                rich_ev = box_hdr + rich_ev
            # Tokenize FULL untruncated rich_evidence (zero " . . ." padding, zero DA truncation!)
            full_ids = processor.tokenizer.encode(" " + rich_ev, add_special_tokens=False)[:160]
            if not full_ids:
                full_ids = [int(pad_token_id)]
            tail_ids = full_ids
            evidence_span_len = len(full_ids)
        elif int(num_slots) == len(SLOT_KEYS) and slot_facts and (num_registers % len(SLOT_KEYS) == 0):
            tail_ids = make_factorized_teacher_tokens(processor.tokenizer, slot_facts, num_registers, pad_token_id)
        else:
            tail_text = " " + concise_summary(record)
            tail_ids = make_fixed_length_tokens(processor.tokenizer, tail_text, num_registers, pad_token_id)
    else:
        content.append({"type": "text", "text": "Inspect the region carefully for any defect."})
        tail_ids = make_fixed_length_tokens(processor.tokenizer, " Inspection evidence summary:", num_registers, pad_token_id)

    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    raw_inp = processor(text=[prompt], images=images, return_tensors="pt")
    inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in raw_inp.items()}
    tail_tensor = torch.tensor([tail_ids], dtype=inputs["input_ids"].dtype, device=device)

    inputs["input_ids"] = torch.cat([inputs["input_ids"], tail_tensor], dim=1)
    inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(tail_tensor)], dim=1)
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in inputs:
            inputs[key] = torch.cat([inputs[key], inputs[key].new_zeros(tail_tensor.shape)], dim=1)
    inputs.pop("position_ids", None)
    inputs["_evidence_span_len"] = int(evidence_span_len)
    if record.get("_latent_op") is not None:
        inputs["_latent_op"] = record["_latent_op"]
    return inputs


THINKING_INSTRUCTION_SUFFIX = (
    "First write concise visual inspection evidence inside <think>...</think>, "
    "then output the final choice on a new line as 'Answer: <letter>'."
)


def build_student_chat(query_path, ref_path, question, options=None, thinking=False, ref_labels=None):
    """Build the EXACT evaluate_full_qwen.py chat format (plus optional Thinking & Multi/Labeled References)."""
    content = []
    if isinstance(ref_path, (list, tuple)):
        ref_list = [r for r in ref_path if r is not None]
    elif ref_path is not None:
        ref_list = [ref_path]
    else:
        ref_list = []

    lbl_list = list(ref_labels) if isinstance(ref_labels, (list, tuple)) else (
        [ref_labels] if ref_labels is not None else []
    )
    has_any_label = any(bool(str(x).strip()) for x in lbl_list if x is not None)

    if len(ref_list) == 1 and not has_any_label:
        # 100% bit-identical official MMAD 1-shot prompt
        content.extend([
            {"type": "text", "text": "Inspect the product using this normal reference image."},
            {"type": "image", "image": str(ref_list[0])},
        ])
    elif len(ref_list) >= 1:
        for idx_r, r_item in enumerate(ref_list):
            lbl_i = str(lbl_list[idx_r]).strip() if (idx_r < len(lbl_list) and lbl_list[idx_r] is not None) else ""
            if len(ref_list) == 1:
                hdr_r = f"Reference image ({lbl_i}):"
            else:
                hdr_r = f"Reference image {idx_r + 1}" + (f" ({lbl_i}):" if lbl_i else ":")
            content.extend([
                {"type": "text", "text": hdr_r},
                {"type": "image", "image": str(r_item)},
            ])

    if options is not None:
        opts = "\n".join(f"{k}. {v}" for k, v in options.items())
        tail = THINKING_INSTRUCTION_SUFFIX if thinking else "Reply with the option letter only."
        prompt_text = f"{question}\n{opts}\n{tail}"
    else:
        prompt_text = str(question)
    content.extend([
        {"type": "text", "text": "Here is the product image to inspect."},
        {"type": "image", "image": str(query_path)},
        {"type": "text", "text": prompt_text},
    ])
    return [{"role": "user", "content": content}]


class FlowRegWrapper(nn.Module):
    """Drop-in wrapper around frozen Qwen3VLForConditionalGeneration with mid-layer Register Flow.

    Compatible with both training loops and the unchanged ``scripts/mmad/evaluate_full_qwen.py``
    evaluator (via ``generate()`` transparently inserting and stripping the K register tokens).
    """

    def __init__(self, base_model, flowreg: FlowRegModule, tokenizer=None):
        super().__init__()
        self.base_model = base_model
        self.flowreg = flowreg
        self.tokenizer = tokenizer
        self.vision_start_id, self.vision_end_id, self.image_token_id = _config_vision_ids(base_model, tokenizer)
        self.layers = _decoder_layers(base_model)
        self.text_backbone = _text_backbone(base_model)
        self.embed_module = _embed_tokens(base_model)
        layer_idx = self.flowreg.config["layer_idx"]
        if not (0 <= layer_idx < len(self.layers)):
            raise ValueError(f"layer_idx={layer_idx} out of range for {len(self.layers)} decoder layers")

        self._active_ctx = None

    @property
    def device(self):
        return next(self.base_model.parameters()).device

    @property
    def config(self):
        return self.base_model.config

    @property
    def generation_config(self):
        return self.base_model.generation_config

    def _placeholder_ids(self):
        cfg = self.flowreg.config
        return [cfg["placeholder_token_id"]] * cfg["num_registers"]

    def _embed_hook(self, _module, _args, output):
        ctx = self._active_ctx
        if ctx is None or ctx.get("_prefill_done", False) or output.shape[1] <= 1:
            return output
        if ctx.get("use_trainable_embeds", True) is False:
            return output
        reg_embeds = self.flowreg.register_embeds.to(device=output.device, dtype=output.dtype)
        pieces = []
        for b, (start, end) in enumerate(ctx["reg_slices"]):
            pieces.append(torch.cat([output[b, :start, :], reg_embeds, output[b, end:, :]], dim=0))
        return torch.stack(pieces, dim=0)

    def _l0_pre_hook(self, _module, args, kwargs):
        ctx = self._active_ctx
        if ctx is None or ctx.get("_prefill_done", False):
            return
        h0 = args[0] if args else kwargs.get("hidden_states")
        if h0 is None or h0.shape[1] <= 1:
            return
        latent_ops = ctx.get("latent_ops")
        has_ops = bool(latent_ops) and any(op is not None for op in latent_ops)
        if has_ops and ctx.get("visual_roles") is not None:
            h0 = apply_latent_patch_perturbation(
                h0, ctx["visual_roles"], span_grids=ctx.get("span_grids"), latent_ops=latent_ops
            )
        if not ctx.get("capture_last_k"):
            h_vis_l0, _, _ = _extract_visual_context(h0.detach(), ctx["visual_roles"])
            ctx["h_vis_l0"] = h_vis_l0
        if has_ops:
            if args:
                return (h0, *args[1:]), kwargs
            new_kw = dict(kwargs)
            new_kw["hidden_states"] = h0
            return args, new_kw

    def _layer_hook(self, _module, _args, output):
        ctx = self._active_ctx
        if ctx is None or ctx.get("_prefill_done", False):
            return output
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        if hidden.shape[1] <= 1:
            return output

        if ctx.get("capture_last_k"):
            k = ctx["capture_last_k"]
            ctx["captured"] = hidden[:, -k:, :].detach().float()
            raise _StopAfterLayer()

        reg_slices = ctx["reg_slices"]
        h_r = torch.stack([hidden[b, s:e, :] for b, (s, e) in enumerate(reg_slices)], dim=0)
        h_vis, vis_roles, vis_mask = _extract_visual_context(hidden, ctx["visual_roles"])
        h_vis_l0 = ctx.get("h_vis_l0")
        ds_list = ctx.get("_ds_list")
        h_vis_deepstack = torch.stack(ds_list, dim=1) if ds_list else None
        ctx["h_vis_deepstack"] = h_vis_deepstack
        span_grids = ctx.get("span_grids")
        q_tokens = q_mask = q_summary = None
        vnet = self.flowreg.velocity_net
        q_readout = self.flowreg.query_readout
        need_q = (
            (vnet is not None and (vnet.condition_on_question or vnet.use_gate or vnet.prompt_cross_attn))
            or (q_readout is not None)
        )
        if need_q:
            q_tokens, q_mask, q_summary = _extract_question_context(
                hidden,
                reg_slices,
                attention_mask=ctx.get("attention_mask"),
                target_lengths=ctx.get("target_lengths"),
            )

        if ctx.get("capture_l4_context", False):
            ctx["l4_context"] = dict(
                h_r=h_r.detach().float(),
                h_vis=h_vis.detach(),
                vis_roles=vis_roles.detach() if vis_roles is not None else None,
                vis_mask=vis_mask.detach() if vis_mask is not None else None,
                h_vis_l0=h_vis_l0.detach() if h_vis_l0 is not None else None,
                h_vis_deepstack=h_vis_deepstack.detach() if h_vis_deepstack is not None else None,
                span_grids=span_grids,
                q_tokens=q_tokens.detach() if q_tokens is not None else None,
                q_mask=q_mask.detach() if q_mask is not None else None,
                q_summary=q_summary.detach() if q_summary is not None else None,
            )
            if ctx.get("stop_at_l4", False):
                raise _StopAfterLayer()

        mode = ctx.get("mode", self.flowreg.config["mode"])
        gate_tensor = None
        vis_sal = None
        spatial_pred = None
        if ctx.get("override_registers") is not None:
            ovr = ctx["override_registers"].to(device=hidden.device)
            if isinstance(ovr, FlowAction):
                if not self.flowreg.config.get("patch_delta"):
                    raise ValueError("Unexpected spatial override for a register-only model")
                spatial_pred = dict(patch_map=ovr.patch_map, patch_prior=ovr.patch_prior, focus_gate=ovr.focus_gate)
                ovr = ovr.registers
            elif self.flowreg.config.get("patch_delta"):
                raise ValueError("Each GRPO trajectory requires its own patch map and gate")
            injected = ovr.to(dtype=hidden.dtype)
            delta_tensor = ovr.float() - h_r.float()
            transport_norm = delta_tensor.detach().pow(2).mean().sqrt().item()
        elif ctx.get("skip_velocity", False):
            delta_tensor = torch.zeros_like(h_r.float())
            injected = h_r
            transport_norm = 0.0
        elif mode == "oracle":
            injected = ctx["oracle_target"].to(device=hidden.device, dtype=hidden.dtype)
            delta_tensor = injected.float() - h_r.float()
            transport_norm = delta_tensor.detach().pow(2).mean().sqrt().item()
        elif mode == "static":
            if ctx.get("skip_velocity", False):
                delta_tensor = torch.zeros_like(h_r.float())
                injected = h_r
            else:
                t0 = torch.zeros((hidden.shape[0],), device=hidden.device, dtype=torch.float32)
                vis_enc, vis_sal = vnet.encode_visual_with_saliency(
                    h_vis,
                    vis_roles=vis_roles,
                    h_vis_l0=h_vis_l0,
                    vis_mask=vis_mask,
                    span_grids=span_grids,
                    h_vis_deepstack=h_vis_deepstack,
                )
                qry_c, qry_m = vnet._prepare_query_coords(
                    vis_enc, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids
                )
                prompt_enc = vnet.encode_question_tokens(q_tokens)
                gate_tensor = vnet.compute_gate(vis_enc, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary)
                delta_tensor, spatial_pred = vnet.forward_encoded(
                    h_r, t0, vis_enc, vis_mask=vis_mask, q_summary=q_summary, gate=gate_tensor,
                    prompt_encoded=prompt_enc, prompt_mask=q_mask, vis_saliency=vis_sal,
                    qry_coords_01=qry_c, qry_valid_mask=qry_m, return_spatial=True,
                )
                pred = h_r.float() + delta_tensor
                if q_readout is not None and q_tokens is not None:
                    pred = pred + q_readout(pred, q_tokens, q_mask=q_mask, vis_encoded=vis_enc, vis_mask=vis_mask)
                pred, delta_tensor = apply_trust_ball_bound(
                    h_r, pred - h_r.float(), self.flowreg.config.get("max_transport_ratio", 0.0)
                )
                injected = pred.to(hidden.dtype)
            transport_norm = delta_tensor.detach().pow(2).mean().sqrt().item()
        elif mode == "mse":
            t0 = torch.zeros((hidden.shape[0],), device=hidden.device, dtype=torch.float32)
            vis_enc, vis_sal = vnet.encode_visual_with_saliency(
                h_vis,
                vis_roles=vis_roles,
                h_vis_l0=h_vis_l0,
                vis_mask=vis_mask,
                span_grids=span_grids,
                h_vis_deepstack=h_vis_deepstack,
            )
            qry_c, qry_m = vnet._prepare_query_coords(
                vis_enc, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids
            )
            prompt_enc = vnet.encode_question_tokens(q_tokens)
            gate_tensor = vnet.compute_gate(vis_enc, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary)
            delta_tensor, spatial_pred = vnet.forward_encoded(
                h_r, t0, vis_enc, vis_mask=vis_mask, q_summary=q_summary, gate=gate_tensor,
                prompt_encoded=prompt_enc, prompt_mask=q_mask, vis_saliency=vis_sal,
                qry_coords_01=qry_c, qry_valid_mask=qry_m, return_spatial=True,
            )
            pred = h_r.float() + delta_tensor
            if ctx.get("teacher_target") is not None:
                target = ctx["teacher_target"].to(device=hidden.device, dtype=torch.float32)
                if target.shape[0] == 1 and pred.shape[0] > 1:
                    target = target.expand(pred.shape[0], -1, -1)
                t_null = ctx.get("teacher_is_null")
                if t_null is not None:
                    null_mask = t_null.to(device=hidden.device, dtype=torch.bool).view(-1, 1, 1)
                    target = torch.where(null_mask, h_r.detach().float(), target)
                scale_b = target.pow(2).mean(dim=(1, 2)).clamp_min(1e-4)
                mse_b = (pred - target).pow(2).mean(dim=(1, 2)) / scale_b
                ctx["align_loss"] = mse_b.mean()
                if ctx.get("teacher_weights") is not None:
                    w_b = ctx["teacher_weights"].to(device=mse_b.device, dtype=mse_b.dtype)
                    ctx["align_loss_weighted_sum"] = (mse_b * w_b).sum()
            if q_readout is not None and q_tokens is not None:
                pred = pred + q_readout(pred, q_tokens, q_mask=q_mask, vis_encoded=vis_enc, vis_mask=vis_mask)
            pred, delta_tensor = apply_trust_ball_bound(
                h_r, pred - h_r.float(), self.flowreg.config.get("max_transport_ratio", 0.0)
            )
            injected = pred.to(hidden.dtype)
            transport_norm = delta_tensor.detach().pow(2).mean().sqrt().item()
        elif mode == "flow":
            cfg = self.flowreg.config
            # Pre-project visual, DeepStack multi-scale L0 residual/saliency, and user-prompt features ONCE per batch
            vis_enc, vis_sal = vnet.encode_visual_with_saliency(
                h_vis,
                vis_roles=vis_roles,
                h_vis_l0=h_vis_l0,
                vis_mask=vis_mask,
                span_grids=span_grids,
                h_vis_deepstack=h_vis_deepstack,
            )
            qry_c, qry_m = vnet._prepare_query_coords(
                vis_enc, vis_roles=vis_roles, vis_mask=vis_mask, span_grids=span_grids
            )
            prompt_enc = vnet.encode_question_tokens(q_tokens)
            # 1. Flow Matching loss against self-teacher target (or Null-Equilibrium R_0 on intact normal images)
            if ctx.get("teacher_target") is not None:
                x1 = ctx["teacher_target"].to(device=hidden.device, dtype=torch.float32)
                if x1.shape[0] == 1 and hidden.shape[0] > 1:
                    x1 = x1.expand(hidden.shape[0], -1, -1)
                t_null = ctx.get("teacher_is_null")
                if t_null is not None:
                    null_mask = t_null.to(device=hidden.device, dtype=torch.bool).view(-1, 1, 1)
                    x1 = torch.where(null_mask, h_r.detach().float(), x1)
                scale_b = x1.pow(2).mean(dim=(1, 2)).clamp_min(1e-4)
                rms_b = scale_b.sqrt()[:, None, None]
                if cfg["flow_source"] == "noise":
                    x0_fm = torch.randn_like(x1) * rms_b
                else:
                    hr_rms = h_r.detach().float().pow(2).mean(dim=(1, 2)).clamp_min(1e-4).sqrt()[:, None, None]
                    sigma = cfg["noise_sigma"] * hr_rms
                    x0_fm = h_r.detach().float() + sigma * torch.randn_like(x1)
                if ctx.get("teacher_t") is not None:
                    t = ctx["teacher_t"].to(device=hidden.device, dtype=torch.float32)
                else:
                    t = torch.rand((hidden.shape[0],), device=hidden.device, dtype=torch.float32)
                t_view = t[:, None, None]
                x_t = (1.0 - t_view) * x0_fm + t_view * x1
                u_target = x1 - x0_fm
                gate_fm = vnet.compute_gate(vis_enc, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary)
                v_pred = vnet.forward_encoded(
                    x_t, t, vis_enc, vis_mask=vis_mask, q_summary=q_summary, gate=gate_fm,
                    prompt_encoded=prompt_enc, prompt_mask=q_mask, vis_saliency=vis_sal,
                    qry_coords_01=qry_c, qry_valid_mask=qry_m, return_spatial=False,
                )
                mse_b = (v_pred - u_target).pow(2).mean(dim=(1, 2)) / scale_b
                ctx["align_loss"] = mse_b.mean()
                if ctx.get("teacher_weights") is not None:
                    w_b = ctx["teacher_weights"].to(device=mse_b.device, dtype=mse_b.dtype)
                    ctx["align_loss_weighted_sum"] = (mse_b * w_b).sum()

            # 2. ODE integration from t=0 to t=1 reusing pre-encoded visual features
            if cfg["flow_source"] == "noise":
                if self.training and ctx.get("ode_noise", False):
                    x_init = torch.randn_like(h_r.float()) * h_r.detach().float().pow(2).mean().clamp_min(1e-4).sqrt()
                else:
                    x_init = torch.zeros_like(h_r.float())
            else:
                x_init = h_r.float()
            steps = ctx.get("ode_steps", cfg["ode_steps"])
            solver = ctx.get("solver", cfg["solver"])
            pred, gate_tensor, spatial_pred = vnet.integrate_encoded(
                x_init,
                vis_enc,
                vis_roles=vis_roles,
                vis_mask=vis_mask,
                q_summary=q_summary,
                prompt_encoded=prompt_enc,
                prompt_mask=q_mask,
                vis_saliency=vis_sal,
                steps=steps,
                solver=solver,
                return_gate=True,
                span_grids=span_grids,
                qry_coords_01=qry_c,
                qry_valid_mask=qry_m,
                return_spatial=True,
            )
            # 3. Optional Post-ODE readout + Radial Trust-Ball displacement bound
            if q_readout is not None and q_tokens is not None:
                pred = pred + q_readout(pred, q_tokens, q_mask=q_mask, vis_encoded=vis_enc, vis_mask=vis_mask)
            pred, delta_tensor = apply_trust_ball_bound(
                h_r, pred - h_r.float(), cfg.get("max_transport_ratio", 0.0)
            )
            injected = pred.to(hidden.dtype)
            transport_norm = delta_tensor.detach().pow(2).mean().sqrt().item()
        else:
            raise ValueError(f"Unknown mode: {mode}")

        ctx["transport_norm"] = transport_norm
        ctx["delta_tensor"] = delta_tensor
        ctx["spatial_pred"] = spatial_pred
        ctx["gate_tensor"] = gate_tensor
        ctx["gate_mean"] = float(gate_tensor.detach().mean().item()) if gate_tensor is not None else 1.0
        ctx["vis_saliency"] = vis_sal.detach().float() if torch.is_tensor(vis_sal) else None
        ctx["vis_roles_compact"] = vis_roles.detach() if torch.is_tensor(vis_roles) else None
        ctx["vis_mask_compact"] = vis_mask.detach() if vis_mask is not None else None
        ctx["captured_reg_before"] = h_r.detach().float()
        ctx["captured_reg_after"] = injected.detach().float()
        if ctx.get("track_prefill_once", False):
            ctx["_prefill_done"] = True

        pieces = []
        for b, (start, end) in enumerate(reg_slices):
            pieces.append(torch.cat([hidden[b, :start, :], injected[b], hidden[b, end:, :]], dim=0))
        new_hidden = torch.stack(pieces, dim=0)
        if (self.flowreg.config.get("patch_delta") and not ctx.get("skip_velocity")
                and mode == "flow" and h_vis.size(1) > 0):
            new_hidden = write_patch_delta(new_hidden, ctx["visual_roles"], spatial_pred["patch_map"],
                                           spatial_pred["patch_prior"], spatial_pred["focus_gate"])
        return (new_hidden, *output[1:]) if is_tuple else new_hidden

    @contextmanager
    def _hooks(self, ctx):
        layer_idx = self.flowreg.config["layer_idx"]
        self._active_ctx = ctx
        h_emb = self.embed_module.register_forward_hook(self._embed_hook)
        h_l0 = None
        has_ops = bool(ctx.get("latent_ops") and any(op is not None for op in ctx["latent_ops"]))
        need_l0 = (
            (self.flowreg.config.get("use_l0_comparison", False) and not ctx.get("capture_last_k"))
            or has_ops
        )
        if need_l0:
            h_l0 = self.layers[0].register_forward_pre_hook(self._l0_pre_hook, with_kwargs=True)

        need_ds = (
            (self.flowreg.config.get("deepstack_l0", False) and not ctx.get("capture_last_k"))
            or has_ops
        )
        orig_deepstack = None
        tb = self.text_backbone
        if need_ds and tb is not None and hasattr(tb, "_deepstack_process"):
            orig_deepstack = tb._deepstack_process

            def _wrapped_deepstack(hidden_states, visual_pos_masks, visual_embeds):
                active = self._active_ctx
                if (
                    active is None
                    or active.get("_prefill_done", False)
                    or hidden_states is None
                    or hidden_states.shape[1] <= 1
                    or visual_pos_masks is None
                    or visual_embeds is None
                ):
                    return orig_deepstack(hidden_states, visual_pos_masks, visual_embeds)
                ops_now = active.get("latent_ops")
                has_ops_now = bool(ops_now and any(op is not None for op in ops_now))
                roles_now = active.get("visual_roles")
                want_ds_capture = (
                    self.flowreg.config.get("deepstack_l0", False)
                    and (not active.get("capture_last_k"))
                    and (roles_now is not None)
                )
                if (not has_ops_now) and want_ds_capture:
                    vis_counts = active.get("_vis_counts")
                    if vis_counts is None:
                        vis_counts = [int(c) for c in (roles_now > 0).sum(dim=1).tolist()]
                        active["_vis_counts"] = vis_counts
                    if sum(vis_counts) == int(visual_embeds.shape[0]):
                        ve_det = visual_embeds.detach()
                        max_v_ds = max(vis_counts) if vis_counts else 0
                        ds_vis = ve_det.new_zeros((int(hidden_states.shape[0]), max_v_ds, int(ve_det.shape[-1])))
                        off_v = 0
                        for b_ds, n_v in enumerate(vis_counts):
                            if n_v > 0:
                                ds_vis[b_ds, :n_v] = ve_det[off_v : off_v + n_v]
                                off_v += n_v
                        active.setdefault("_ds_list", []).append(ds_vis)
                        return orig_deepstack(hidden_states, visual_pos_masks, visual_embeds)

                pos_2d = (
                    visual_pos_masks.squeeze(-1) if visual_pos_masks.ndim == 3 else visual_pos_masks
                ).to(device=hidden_states.device, dtype=torch.bool)
                ds_full = torch.zeros_like(hidden_states)
                ds_full[pos_2d, :] = visual_embeds.to(device=ds_full.device, dtype=ds_full.dtype)
                if has_ops_now and roles_now is not None:
                    ds_full = apply_latent_patch_perturbation(
                        ds_full,
                        roles_now,
                        span_grids=active.get("span_grids"),
                        latent_ops=ops_now,
                    )
                    visual_embeds = ds_full[pos_2d, :]
                if want_ds_capture:
                    ds_vis, _, _ = _extract_visual_context(ds_full.detach(), roles_now)
                    active.setdefault("_ds_list", []).append(ds_vis)
                return orig_deepstack(hidden_states, visual_pos_masks, visual_embeds)

            tb._deepstack_process = _wrapped_deepstack

        h_lay = self.layers[layer_idx].register_forward_hook(self._layer_hook)
        try:
            yield ctx
        finally:
            if orig_deepstack is not None and tb is not None:
                tb._deepstack_process = orig_deepstack
            h_emb.remove()
            if h_l0 is not None:
                h_l0.remove()
            h_lay.remove()
            self._active_ctx = None

    @torch.no_grad()
    def extract_teacher_target(self, teacher_inputs):
        """Run frozen base model up to layer_idx and adaptively resample full evidence onto K registers."""
        k = self.flowreg.config["num_registers"]
        t_inp = dict(teacher_inputs)
        span_len = int(t_inp.pop("_evidence_span_len", k))
        lat_op = t_inp.pop("_latent_op", None)
        ctx = dict(capture_last_k=max(1, span_len), use_trainable_embeds=False)
        if lat_op is not None:
            _, roles = locate_visual_spans(
                t_inp["input_ids"][0], self.vision_start_id, self.vision_end_id, self.image_token_id
            )
            n_q = sum(1 for r in roles if r == 2)
            grid_thw = t_inp.get("image_grid_thw")
            q_hw = None
            if torch.is_tensor(grid_thw) and grid_thw.ndim == 2 and grid_thw.shape[0] >= 1:
                q_hw = _resolve_span_grid_hw(grid_thw[-1], n_q)
            ctx["visual_roles"] = torch.tensor([roles], dtype=torch.long, device=t_inp["input_ids"].device)
            ctx["span_grids"] = [{"ref": None, "qry": q_hw}]
            ctx["latent_ops"] = [lat_op]
        was_training = self.base_model.training
        self.base_model.eval()
        try:
            with self._hooks(ctx):
                try:
                    self.base_model(**t_inp, use_cache=False)
                except _StopAfterLayer:
                    pass
        finally:
            if was_training:
                self.base_model.train()
        if "captured" not in ctx:
            raise RuntimeError("Teacher layer hook did not fire; verify layer_idx and model forward path")
        return resample_sequence_states(ctx["captured"], k)

    def forward_with_registers(
        self,
        inputs,
        teacher_target=None,
        teacher_weights=None,
        teacher_t=None,
        teacher_is_null=None,
        oracle_target=None,
        target_lengths=None,
        mode=None,
        ode_steps=None,
        solver=None,
        use_trainable_embeds=None,
        skip_velocity=False,
        override_registers=None,
        capture_l4_context=False,
        stop_at_l4=False,
        **forward_kwargs,
    ):
        """Insert K registers, run forward with mid-layer hook, and return (outputs, diagnostics)."""
        inputs_clean = dict(inputs)
        latent_ops = inputs_clean.pop("_latent_ops", None)
        single_op = inputs_clean.pop("_latent_op", None)
        if latent_ops is None and single_op is not None:
            latent_ops = [single_op] * int(inputs_clean["input_ids"].shape[0])
        new_inputs, meta = insert_register_tokens(
            inputs_clean,
            self._placeholder_ids(),
            self.vision_start_id,
            self.vision_end_id,
            self.image_token_id,
        )
        effective_mode = mode or self.flowreg.config["mode"]
        if use_trainable_embeds is None:
            use_trainable_embeds = effective_mode != "oracle"
        ctx = dict(
            reg_slices=meta["reg_slices"],
            visual_roles=meta["visual_roles"],
            span_grids=meta["span_grids"],
            latent_ops=latent_ops,
            attention_mask=new_inputs["attention_mask"],
            target_lengths=target_lengths,
            mode=effective_mode,
            teacher_target=teacher_target,
            teacher_weights=teacher_weights,
            teacher_is_null=teacher_is_null,
            teacher_t=teacher_t,
            oracle_target=oracle_target,
            use_trainable_embeds=use_trainable_embeds,
            skip_velocity=skip_velocity,
            override_registers=override_registers,
            capture_l4_context=bool(capture_l4_context),
            stop_at_l4=bool(stop_at_l4),
        )
        if ode_steps is not None:
            ctx["ode_steps"] = ode_steps
        if solver is not None:
            ctx["solver"] = solver
        outputs = None
        with self._hooks(ctx):
            try:
                outputs = self.base_model(**new_inputs, **forward_kwargs)
            except _StopAfterLayer:
                if not stop_at_l4:
                    raise
        return outputs, ctx, meta

    def forward(self, **inputs):
        outputs, _, _ = self.forward_with_registers(inputs)
        return outputs

    @torch.inference_mode()
    def generate(self, override_registers=None, skip_velocity=False, **inputs):
        """Drop-in replacement for Qwen3VLForConditionalGeneration.generate() (speculative-decoding safe)."""
        inputs_clean = dict(inputs)
        latent_ops = inputs_clean.pop("_latent_ops", None)
        single_op = inputs_clean.pop("_latent_op", None)
        if latent_ops is None and single_op is not None:
            latent_ops = [single_op] * int(inputs_clean["input_ids"].shape[0])
        new_inputs, meta = insert_register_tokens(
            inputs_clean,
            self._placeholder_ids(),
            self.vision_start_id,
            self.vision_end_id,
            self.image_token_id,
        )
        ctx = dict(
            reg_slices=meta["reg_slices"],
            visual_roles=meta["visual_roles"],
            span_grids=meta["span_grids"],
            latent_ops=latent_ops,
            attention_mask=new_inputs["attention_mask"],
            mode=self.flowreg.config["mode"],
            use_trainable_embeds=self.flowreg.config["mode"] != "oracle",
            override_registers=override_registers,
            skip_velocity=bool(skip_velocity),
            track_prefill_once=True,
        )
        with self._hooks(ctx):
            gen_out = self.base_model.generate(**new_inputs)
        if hasattr(gen_out, "sequences"):
            gen_out.sequences = strip_register_tokens(gen_out.sequences, meta["reg_slices"])
            return gen_out
        return strip_register_tokens(gen_out, meta["reg_slices"])
