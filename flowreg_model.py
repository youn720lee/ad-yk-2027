"""Mid-Layer Privileged Register Flow Matching (FlowReg) for Qwen3-VL.

Implements one unified architecture supporting four strictly controlled modes:
- ``oracle``: Step-0 zero-training upper bound (inject frozen self-teacher targets x_1).
- ``static``: Trainable registers + cross-attention block with QA loss only (lambda=0).
- ``mse``   : Identical parameter capacity trained with 1-step deterministic L2 alignment.
- ``flow``  : Proposed Rectified Flow Matching ODE transporting registers from initial
              full-image states H_R^(l) (or Gaussian prior) onto the frozen LLM's native
              defect-focused semantic-visual manifold x_1^(l).
"""
from contextlib import contextmanager
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


MODES = ("oracle", "static", "mse", "flow")
SOURCES = ("bridge", "noise")
SOLVERS = ("euler", "heun")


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


class AdaLNFlowBlock(nn.Module):
    """Lightweight AdaLN-Zero block: register self-attn -> visual cross-attn -> FFN."""

    def __init__(self, dim, num_heads=8, mlp_ratio=2.5):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"flow_dim {dim} must be divisible by num_heads {num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = RMSNorm(dim)
        self.self_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.self_out = nn.Linear(dim, dim, bias=False)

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

        # 9 modulation vectors: (shift, scale, gate) x 3 sub-layers.
        # Keep shifts/scales at 0 and small nonzero gates (0.1) so cross-attention features
        # reach out_proj on step 1 while out_proj=0 guarantees exact v_theta == 0 at step 0.
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        with torch.no_grad():
            for gate_slot in (2, 5, 8):
                self.ada[1].bias[gate_slot * dim : (gate_slot + 1) * dim].fill_(0.1)

    def _mha(self, q, k, v, key_mask=None):
        bsz, nq, _ = q.shape
        nk = k.shape[1]
        q = q.view(bsz, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, nk, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if key_mask is not None:
            # key_mask: [B, nk] boolean True where valid -> broadcast [B, 1, 1, nk]
            attn_mask = key_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return out.transpose(1, 2).contiguous().view(bsz, nq, self.dim)

    def forward(self, x, cond, vis_kv, vis_mask=None):
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada(cond).chunk(9, dim=-1)

        # 1. Self-attention among the K register tokens
        h = _modulate(self.norm1(x), s1, sc1)
        q, k, v = self.self_qkv(h).chunk(3, dim=-1)
        x = x + g1.unsqueeze(1) * self.self_out(self._mha(q, k, v))

        # 2. Cross-attention from K registers to visual tokens [H_ref, H_query]
        if vis_kv is not None and vis_kv.shape[1] > 0:
            h = _modulate(self.norm2(x), s2, sc2)
            q = self.cross_q(h)
            kv = self.cross_kv(self.norm_vis(vis_kv))
            k, v = kv.chunk(2, dim=-1)
            x = x + g2.unsqueeze(1) * self.cross_out(self._mha(q, k, v, key_mask=vis_mask))

        # 3. Feed-forward network
        h = _modulate(self.norm3(x), s3, sc3)
        x = x + g3.unsqueeze(1) * self.ffn(h)
        return x


class RegisterVelocityNet(nn.Module):
    """Conditional velocity field v_theta(x_t, t | H_vis, [H_Q]) operating in float32."""

    def __init__(
        self,
        hidden_size,
        num_registers=24,
        flow_dim=1024,
        num_blocks=4,
        num_heads=8,
        condition_on_question=False,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_registers = int(num_registers)
        self.flow_dim = int(flow_dim)
        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.condition_on_question = bool(condition_on_question)

        self.x_in = nn.Sequential(RMSNorm(hidden_size), nn.Linear(hidden_size, flow_dim, bias=False))
        self.vis_in = nn.Sequential(RMSNorm(hidden_size), nn.Linear(hidden_size, flow_dim, bias=False))
        self.reg_pos = nn.Parameter(torch.randn(1, num_registers, flow_dim) * 0.02)
        # Visual role embedding: 0=unused/generic, 1=normal reference image, 2=query image
        self.vis_role_emb = nn.Embedding(3, flow_dim)
        nn.init.zeros_(self.vis_role_emb.weight)

        self.time_mlp = nn.Sequential(
            nn.Linear(flow_dim, flow_dim),
            nn.SiLU(),
            nn.Linear(flow_dim, flow_dim),
        )
        if self.condition_on_question:
            self.q_proj = nn.Sequential(RMSNorm(hidden_size), nn.Linear(hidden_size, flow_dim, bias=False))
            nn.init.zeros_(self.q_proj[1].weight)
        else:
            self.q_proj = None

        self.blocks = nn.ModuleList([AdaLNFlowBlock(flow_dim, num_heads=num_heads) for _ in range(num_blocks)])
        self.out_norm = RMSNorm(flow_dim)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(flow_dim, 2 * flow_dim))
        self.out_proj = nn.Linear(flow_dim, hidden_size, bias=False)
        # Exact zero initialization: v_theta == 0 at step 0 -> identity start matching Baseline!
        nn.init.zeros_(self.out_ada[1].weight)
        nn.init.zeros_(self.out_ada[1].bias)
        nn.init.zeros_(self.out_proj.weight)

    def encode_visual(self, h_vis, vis_roles=None):
        if h_vis is None or h_vis.shape[1] == 0:
            return None
        v = self.vis_in(h_vis.float())
        if vis_roles is not None:
            v = v + self.vis_role_emb(vis_roles.clamp(0, 2))
        return v

    def forward_encoded(self, x_t, t, vis_encoded, vis_mask=None, q_summary=None):
        """Evaluate velocity using pre-projected visual context (fast across ODE steps)."""
        x = self.x_in(x_t.float()) + self.reg_pos[:, :x_t.shape[1], :]
        cond = self.time_mlp(sinusoidal_timestep_embedding(t, self.flow_dim))
        if self.q_proj is not None and q_summary is not None:
            cond = cond + self.q_proj(q_summary.float())
        for block in self.blocks:
            x = block(x, cond, vis_encoded, vis_mask=vis_mask)
        shift, scale = self.out_ada(cond).chunk(2, dim=-1)
        x = _modulate(self.out_norm(x), shift, scale)
        return self.out_proj(x)

    def forward(self, x_t, t, h_vis, vis_roles=None, vis_mask=None, q_summary=None):
        vis_encoded = self.encode_visual(h_vis, vis_roles=vis_roles)
        return self.forward_encoded(x_t, t, vis_encoded, vis_mask=vis_mask, q_summary=q_summary)

    def integrate(self, x_init, h_vis, vis_roles=None, vis_mask=None, q_summary=None, steps=4, solver="euler"):
        """Integrate dx/dt = v_theta(x, t | H_vis) from t=0 to t=1."""
        if steps < 1:
            raise ValueError("ODE integration steps must be >= 1")
        if solver not in SOLVERS:
            raise ValueError(f"Unsupported solver {solver}; expected one of {SOLVERS}")
        vis_encoded = self.encode_visual(h_vis, vis_roles=vis_roles)
        x = x_init.float()
        bsz = x.shape[0]
        dt = 1.0 / float(steps)
        for step in range(steps):
            t0 = torch.full((bsz,), step * dt, device=x.device, dtype=torch.float32)
            v0 = self.forward_encoded(x, t0, vis_encoded, vis_mask=vis_mask, q_summary=q_summary)
            if solver == "heun":
                x_pred = x + dt * v0
                t1 = torch.full((bsz,), (step + 1) * dt, device=x.device, dtype=torch.float32)
                v1 = self.forward_encoded(x_pred, t1, vis_encoded, vis_mask=vis_mask, q_summary=q_summary)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x + dt * v0
        return x


def locate_visual_spans(input_ids_1d, vision_start_id, vision_end_id, image_token_id):
    """Locate visual token roles (1=ref, 2=query) and the register insertion index after last image."""
    ids = input_ids_1d.tolist()
    ends = [i for i, tok in enumerate(ids) if tok == vision_end_id]
    if not ends:
        # Fallback if a mock/test input has image_token_id without explicit vision_end_id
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
        # Last span is always the query image (role=2); earlier span(s) are reference image(s) (role=1).
        role = 2 if span_idx == len(spans) - 1 else 1
        for pos in range(s, e + 1):
            if ids[pos] == image_token_id:
                roles[pos] = role
    return insert_pos, roles


def insert_register_tokens(inputs, reg_token_ids, vision_start_id, vision_end_id, image_token_id):
    """Insert K register placeholder tokens right after the query image's <|vision_end|>.

    Returns ``(new_inputs, meta)`` where ``new_inputs`` is ready for Qwen3VLForConditionalGeneration
    (letting ``get_rope_index`` compute exact 3D M-RoPE automatically), and ``meta`` stores
    register slices and visual role masks for the mid-layer hook.
    """
    input_ids = inputs["input_ids"]
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    reg_ids = torch.as_tensor(reg_token_ids, dtype=input_ids.dtype, device=device)
    k = int(reg_ids.numel())
    if k < 1:
        raise ValueError("num_registers must be >= 1")

    new_ids_list, new_mask_list, role_list, reg_slices = [], [], [], []
    extra_seq_keys = [key for key in ("mm_token_type_ids", "token_type_ids") if key in inputs]
    new_extras = {key: [] for key in extra_seq_keys}

    attn_mask = inputs.get("attention_mask")
    if attn_mask is None:
        attn_mask = torch.ones_like(input_ids)

    for b in range(bsz):
        ins, roles = locate_visual_spans(input_ids[b], vision_start_id, vision_end_id, image_token_id)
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
    # Force Qwen3VLModel to recompute 3D M-RoPE positions for the extended sequence.
    new_inputs.pop("position_ids", None)
    meta = dict(
        orig_seq_len=seq_len,
        new_seq_len=seq_len + k,
        num_registers=k,
        reg_slices=reg_slices,
        visual_roles=torch.stack(role_list, dim=0),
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
    if pad is not None:
        return int(pad)
    return 0


def _decoder_layers(base_model):
    """Resolve Qwen3VLTextModel decoder layers across Qwen3VL wrappers or mock models."""
    if hasattr(base_model, "model") and hasattr(base_model.model, "language_model"):
        return base_model.model.language_model.layers
    if hasattr(base_model, "language_model") and hasattr(base_model.language_model, "layers"):
        return base_model.language_model.layers
    raise AttributeError("Could not locate language_model.layers on base model")


def _embed_tokens(base_model):
    if hasattr(base_model, "get_input_embeddings"):
        emb = base_model.get_input_embeddings()
        if emb is not None:
            return emb
    if hasattr(base_model, "model") and hasattr(base_model.model, "language_model"):
        return base_model.model.language_model.embed_tokens
    raise AttributeError("Could not locate embed_tokens on base model")


def _config_vision_ids(base_model, tokenizer=None):
    cfg = getattr(base_model, "config", None)
    image_id = getattr(cfg, "image_token_id", None)
    vstart_id = getattr(cfg, "vision_start_token_id", None)
    vend_id = getattr(cfg, "vision_end_token_id", None)
    if tokenizer is not None:
        if image_id is None:
            image_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        if vstart_id is None:
            vstart_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        if vend_id is None:
            vend_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    if image_id is None or vstart_id is None or vend_id is None:
        raise ValueError(f"Missing vision token IDs: start={vstart_id}, end={vend_id}, image={image_id}")
    return int(vstart_id), int(vend_id), int(image_id)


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


def _extract_question_summary(hidden_states, reg_slices, attention_mask=None):
    """Mean-pool post-register question tokens at layer l (only when condition_on_question=True)."""
    bsz, seq_len, dim = hidden_states.shape
    summaries = []
    for b, (_, reg_end) in enumerate(reg_slices):
        if reg_end >= seq_len:
            summaries.append(torch.zeros((dim,), device=hidden_states.device, dtype=hidden_states.dtype))
            continue
        tail = hidden_states[b, reg_end:, :]
        if attention_mask is not None:
            m = attention_mask[b, reg_end:].bool()
            tail = tail[m] if m.any() else tail
        summaries.append(tail.mean(dim=0))
    return torch.stack(summaries, dim=0)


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
        placeholder_token_id=0,
        init_register_embeds=None,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Invalid mode {mode}; expected one of {MODES}")
        if flow_source not in SOURCES:
            raise ValueError(f"Invalid flow_source {flow_source}; expected one of {SOURCES}")
        if solver not in SOLVERS:
            raise ValueError(f"Invalid solver {solver}; expected one of {SOLVERS}")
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
            condition_on_question=bool(condition_on_question),
            placeholder_token_id=int(placeholder_token_id),
        )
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
                condition_on_question=condition_on_question,
            )
        )

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "flowreg_config.json").write_text(
            json.dumps(self.config, indent=2, sort_keys=True), encoding="utf-8"
        )
        torch.save(self.state_dict(), directory / "flowreg_weights.pt")

    @classmethod
    def from_pretrained(cls, directory, map_location="cpu"):
        directory = Path(directory)
        cfg = json.loads((directory / "flowreg_config.json").read_text(encoding="utf-8"))
        module = cls(**cfg)
        state = torch.load(directory / "flowreg_weights.pt", map_location=map_location, weights_only=True)
        module.load_state_dict(state, strict=True)
        return module


def make_fixed_length_tokens(tokenizer, text, num_tokens, pad_token_id):
    """Tokenize grounded summary text to exact length K for Privileged Self-Teacher extraction."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) >= num_tokens:
        return ids[:num_tokens]
    return ids + [int(pad_token_id)] * (num_tokens - len(ids))


def concise_summary(record):
    """Compact grounded defect/normal summary that fits cleanly within K=24 tokens."""
    if not record.get("defective"):
        return "Normal: no defect visible; surface matches normal reference."
    dtype = record.get("defect_type") or "surface defect"
    loc = record.get("location") or "surface"
    size_l = record.get("size_label") or "visible"
    shape = record.get("shape") or "irregular"
    orient = record.get("orientation")
    shape_text = f"{orient} {shape}" if (shape == "elongated" and orient) else shape
    tone = record.get("tone") or "discolored"
    contrast = record.get("contrast") or ""
    if "darker" in contrast:
        short_c = "darker"
    elif "brighter" in contrast:
        short_c = "brighter"
    else:
        short_c = "similar brightness"
    return f"Defect: {dtype} at {loc} ({size_l}, {shape_text}, {tone}, {short_c})."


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
    device="cuda:0",
):
    """Construct Privileged Self-Teacher inputs whose final K tokens define x_1^(l)."""
    from PIL import Image

    if teacher_mode not in ("visual_semantic", "visual_only"):
        raise ValueError(f"Unsupported teacher_mode: {teacher_mode}")

    images = []
    content = []
    if record.get("ref") is not None:
        with Image.open(record["ref"]) as ref_im:
            images.append(ref_im.convert("RGB"))
        content.append({"type": "text", "text": "Normal reference product image:"})
        content.append({"type": "image"})

    if record.get("defective"):
        images.append(load_zoom_crop(record["image"], record.get("zoom_crop")))
        content.append({"type": "text", "text": "Zoomed-in view of the manufacturing defect:"})
        content.append({"type": "image"})
    else:
        with Image.open(record["image"]) as q_im:
            images.append(q_im.convert("RGB"))
        content.append({"type": "text", "text": "Inspection product image:"})
        content.append({"type": "image"})

    if teacher_mode == "visual_semantic":
        content.append({"type": "text", "text": "Grounded inspection evidence:"})
        tail_text = " " + concise_summary(record)
    else:
        content.append({"type": "text", "text": "Inspect the region carefully for any defect."})
        tail_text = " Inspection evidence summary:"

    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(text=[prompt], images=images, return_tensors="pt").to(device)
    tail_ids = make_fixed_length_tokens(processor.tokenizer, tail_text, num_registers, pad_token_id)
    tail_tensor = torch.tensor([tail_ids], dtype=inputs["input_ids"].dtype, device=device)

    inputs = dict(inputs)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], tail_tensor], dim=1)
    inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(tail_tensor)], dim=1)
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in inputs:
            inputs[key] = torch.cat([inputs[key], inputs[key].new_zeros(tail_tensor.shape)], dim=1)
    inputs.pop("position_ids", None)
    return inputs


def build_student_chat(query_path, ref_path, question, options):
    """Build the EXACT evaluate_full_qwen.py chat format (handles optional ref cleanly)."""
    opts = "\n".join(f"{k}. {v}" for k, v in options.items())
    content = []
    if ref_path is not None:
        content.extend([
            {"type": "text", "text": "Inspect the product using this normal reference image."},
            {"type": "image", "image": str(ref_path)},
        ])
    content.extend([
        {"type": "text", "text": "Here is the product image to inspect."},
        {"type": "image", "image": str(query_path)},
        {"type": "text", "text": f"{question}\n{opts}\nReply with the option letter only."},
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
        if ctx is None or output.shape[1] <= 1:
            return output
        if ctx.get("use_trainable_embeds", True) is False:
            return output
        reg_embeds = self.flowreg.register_embeds.to(device=output.device, dtype=output.dtype)
        pieces = []
        for b, (start, end) in enumerate(ctx["reg_slices"]):
            pieces.append(torch.cat([output[b, :start, :], reg_embeds, output[b, end:, :]], dim=0))
        return torch.stack(pieces, dim=0)

    def _layer_hook(self, _module, _args, output):
        ctx = self._active_ctx
        if ctx is None:
            return output
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        if hidden.shape[1] <= 1:
            # Autoregressive decode step (token length 1): registers are already in KV cache.
            return output

        # Teacher-extraction mode: capture last K tokens and stop early.
        if ctx.get("capture_last_k"):
            k = ctx["capture_last_k"]
            ctx["captured"] = hidden[:, -k:, :].detach().float()
            raise _StopAfterLayer()

        reg_slices = ctx["reg_slices"]
        h_r = torch.stack([hidden[b, s:e, :] for b, (s, e) in enumerate(reg_slices)], dim=0)
        h_vis, vis_roles, vis_mask = _extract_visual_context(hidden, ctx["visual_roles"])
        q_summary = None
        if self.flowreg.velocity_net is not None and self.flowreg.velocity_net.condition_on_question:
            q_summary = _extract_question_summary(hidden, reg_slices, ctx.get("attention_mask"))

        mode = ctx.get("mode", self.flowreg.config["mode"])
        if mode == "oracle":
            injected = ctx["oracle_target"].to(device=hidden.device, dtype=hidden.dtype)
            transport_norm = (injected.float() - h_r.float()).pow(2).mean().sqrt().item()
        elif mode == "static":
            # Static ablation: pass registers through 1-step cross-attn block with QA loss only
            # (or identity if skip_velocity is requested).
            if ctx.get("skip_velocity", False):
                injected = h_r
            else:
                t0 = torch.zeros((hidden.shape[0],), device=hidden.device, dtype=torch.float32)
                delta = self.flowreg.velocity_net(
                    h_r, t0, h_vis, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary
                )
                injected = (h_r.float() + delta).to(hidden.dtype)
            transport_norm = (injected.float() - h_r.float()).pow(2).mean().sqrt().item()
        elif mode == "mse":
            t0 = torch.zeros((hidden.shape[0],), device=hidden.device, dtype=torch.float32)
            delta = self.flowreg.velocity_net(
                h_r, t0, h_vis, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary
            )
            pred = h_r.float() + delta
            injected = pred.to(hidden.dtype)
            if ctx.get("teacher_target") is not None:
                target = ctx["teacher_target"].to(device=hidden.device, dtype=torch.float32)
                scale = target.pow(2).mean().clamp_min(1e-4)
                ctx["align_loss"] = F.mse_loss(pred, target) / scale
            transport_norm = delta.detach().pow(2).mean().sqrt().item()
        elif mode == "flow":
            cfg = self.flowreg.config
            # 1. Flow Matching loss against privileged self-teacher target (training only)
            if ctx.get("teacher_target") is not None:
                x1 = ctx["teacher_target"].to(device=hidden.device, dtype=torch.float32)
                scale = x1.pow(2).mean().clamp_min(1e-4)
                rms_x1 = scale.sqrt()
                if cfg["flow_source"] == "noise":
                    x0_fm = torch.randn_like(x1) * rms_x1
                else:
                    sigma = cfg["noise_sigma"] * h_r.detach().float().pow(2).mean().clamp_min(1e-4).sqrt()
                    x0_fm = h_r.detach().float() + sigma * torch.randn_like(x1)
                t = torch.rand((hidden.shape[0],), device=hidden.device, dtype=torch.float32)
                t_view = t[:, None, None]
                x_t = (1.0 - t_view) * x0_fm + t_view * x1
                u_target = x1 - x0_fm
                v_pred = self.flowreg.velocity_net(
                    x_t, t, h_vis, vis_roles=vis_roles, vis_mask=vis_mask, q_summary=q_summary
                )
                ctx["align_loss"] = F.mse_loss(v_pred, u_target) / scale

            # 2. ODE integration from t=0 to t=1 to obtain transported registers
            if cfg["flow_source"] == "noise":
                # Deterministic zero start at eval; Gaussian start during training
                if self.training and ctx.get("ode_noise", False):
                    x_init = torch.randn_like(h_r.float()) * h_r.detach().float().pow(2).mean().clamp_min(1e-4).sqrt()
                else:
                    x_init = torch.zeros_like(h_r.float())
            else:
                x_init = h_r.float()
            steps = ctx.get("ode_steps", cfg["ode_steps"])
            solver = ctx.get("solver", cfg["solver"])
            pred = self.flowreg.velocity_net.integrate(
                x_init, h_vis, vis_roles=vis_roles, vis_mask=vis_mask,
                q_summary=q_summary, steps=steps, solver=solver,
            )
            injected = pred.to(hidden.dtype)
            transport_norm = (pred.detach() - h_r.detach().float()).pow(2).mean().sqrt().item()
        else:
            raise ValueError(f"Unknown mode: {mode}")

        ctx["transport_norm"] = transport_norm
        ctx["captured_reg_before"] = h_r.detach().float()
        ctx["captured_reg_after"] = injected.detach().float()

        # Out-of-place splice so autograd & gradient checkpointing stay 100% intact.
        pieces = []
        for b, (start, end) in enumerate(reg_slices):
            pieces.append(torch.cat([hidden[b, :start, :], injected[b], hidden[b, end:, :]], dim=0))
        new_hidden = torch.stack(pieces, dim=0)
        return (new_hidden, *output[1:]) if is_tuple else new_hidden

    @contextmanager
    def _hooks(self, ctx):
        layer_idx = self.flowreg.config["layer_idx"]
        self._active_ctx = ctx
        h_emb = self.embed_module.register_forward_hook(self._embed_hook)
        h_lay = self.layers[layer_idx].register_forward_hook(self._layer_hook)
        try:
            yield ctx
        finally:
            h_emb.remove()
            h_lay.remove()
            self._active_ctx = None

    @torch.no_grad()
    def extract_teacher_target(self, teacher_inputs):
        """Run frozen base model up to layer_idx and capture the final K summary hidden states."""
        k = self.flowreg.config["num_registers"]
        ctx = dict(capture_last_k=k, use_trainable_embeds=False)
        was_training = self.base_model.training
        self.base_model.eval()
        try:
            with self._hooks(ctx):
                try:
                    self.base_model(**teacher_inputs, use_cache=False)
                except _StopAfterLayer:
                    pass
        finally:
            if was_training:
                self.base_model.train()
        if "captured" not in ctx:
            raise RuntimeError("Teacher layer hook did not fire; verify layer_idx and model forward path")
        return ctx["captured"]

    def forward_with_registers(
        self,
        inputs,
        teacher_target=None,
        oracle_target=None,
        mode=None,
        ode_steps=None,
        solver=None,
        use_trainable_embeds=None,
        skip_velocity=False,
        **forward_kwargs,
    ):
        """Insert K registers, run forward with mid-layer hook, and return (outputs, diagnostics)."""
        new_inputs, meta = insert_register_tokens(
            inputs,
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
            attention_mask=new_inputs["attention_mask"],
            mode=effective_mode,
            teacher_target=teacher_target,
            oracle_target=oracle_target,
            use_trainable_embeds=use_trainable_embeds,
            skip_velocity=skip_velocity,
        )
        if ode_steps is not None:
            ctx["ode_steps"] = ode_steps
        if solver is not None:
            ctx["solver"] = solver
        with self._hooks(ctx):
            outputs = self.base_model(**new_inputs, **forward_kwargs)
        return outputs, ctx, meta

    def forward(self, **inputs):
        outputs, _, _ = self.forward_with_registers(inputs)
        return outputs

    @torch.inference_mode()
    def generate(self, **inputs):
        """Drop-in replacement for Qwen3VLForConditionalGeneration.generate().

        Transparently inserts K registers before prefill and strips them from the returned
        token sequences so callers slicing ``ids[:, orig_len:]`` work identically to baseline.
        """
        new_inputs, meta = insert_register_tokens(
            inputs,
            self._placeholder_ids(),
            self.vision_start_id,
            self.vision_end_id,
            self.image_token_id,
        )
        ctx = dict(
            reg_slices=meta["reg_slices"],
            visual_roles=meta["visual_roles"],
            attention_mask=new_inputs["attention_mask"],
            mode=self.flowreg.config["mode"],
            use_trainable_embeds=self.flowreg.config["mode"] != "oracle",
        )
        with self._hooks(ctx):
            sequences = self.base_model.generate(**new_inputs)
        return strip_register_tokens(sequences, meta["reg_slices"])
