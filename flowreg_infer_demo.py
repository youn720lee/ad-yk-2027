"""Interactive & CLI Server Demo for FlowReg (81.97%) and Cascaded-FlowGRPO.

Supports arbitrary industrial product images on the GPU server with or without a normal reference image:
  - 2-Image Reference-Guided Mode (`--image query.png --ref normal.png`):
    Activates Layer-0 Cross-Image Comparison (`BiSNR + MassL0`) + Layer-4 Register Flow (`K=24`).
  - 1-Image Standalone Inspection Mode (`--image query.png`, omitting `--ref`):
    Runs single-image inspection gracefully (`L0` cross-residual = 0, Layer-4 `2D Fourier + K=24` Flow active).

Shares ONE `Qwen3-VL-8B-Instruct` backbone in VRAM across `FlowReg`, `Cascaded-FlowGRPO`, and optional
`Qwen3-VL-8B Baseline` via named PEFT adapters (`~0.5 GB` extra memory for side-by-side comparison).

Usage examples (from project root on B300 server):
  # 1) Auto inspection suite WITH normal reference image
  python -u scripts/ad-yk-2027/flowreg_infer_demo.py \
    --image data/mmad/DS-MVTec/capsule/test/crack/000.png \
    --ref   data/mmad/DS-MVTec/capsule/train/good/000.png \
    --save-vis runs/demo_out/capsule_crack.png

  # 2) Auto inspection suite WITHOUT normal reference image (single-image mode)
  python -u scripts/ad-yk-2027/flowreg_infer_demo.py \
    --image data/mmad/VisA/pcb1/test/bad/0000.JPG \
    --save-vis runs/demo_out/pcb1_single.png

  # 3) Custom MCQ or free-form question
  python -u scripts/ad-yk-2027/flowreg_infer_demo.py \
    --image path/to/query.png --ref path/to/normal.png \
    --question "What type of defect is visible?" \
    --options "A:Scratch" "B:Crack" "C:Dent" "D:Contamination"

  # 4) Interactive server loop (load 8B model once, test many images with/without ref instantly)
  python -u scripts/ad-yk-2027/flowreg_infer_demo.py --interactive
"""
import argparse
from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
import re
import shlex
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from PIL import Image, ImageDraw
import torch

from flowreg_eval_fast import (
    _disable_adapter_ctx,
    apply_max_pixels_to_processor,
    extract_option_logprob_dict,
    parse_prediction,
    parse_spatial_commitment,
    parse_thinking_prediction,
    resolve_option_letter_ids,
    resolve_reference_rel,
    verify_latent_spatial_consistency,
)
from flowreg_model import (
    FlowRegModule,
    FlowRegWrapper,
    build_student_chat,
    compute_l0_spatial_peak_ratios,
)


DEFAULT_BASE_MODEL = Path("models/Qwen3-VL-8B-Instruct")
DEFAULT_FLOWREG_CKPT = Path("runs/flowreg-v3/flow-L4-K24-GroundedFlow-LoRA16/best_direct")
DEFAULT_CASCADED_CKPT = Path("runs/flowreg-v3/flow-L4-K24-Cascaded-FlowGRPO-v2/best_direct")
LEGACY_CASCADED_CKPT = Path("runs/flowreg-v3/flow-L4-K24-Cascaded-FlowGRPO/best_direct")
DEFAULT_MMAD_IMAGES = Path("data/mmad")
DEFAULT_MMAD_JSON = Path("data/mmad/mmad.json")

DEFAULT_AD_QUESTION = "Is there any defect in the object?"
DEFAULT_AD_OPTIONS = {"A": "No.", "B": "Yes."}

DEFAULT_DL_QUESTION = "There is a defect in the object. Where is the defect?"
DEFAULT_DL_OPTIONS = {
    "A": "In the top-left region.",
    "B": "In the top-right region.",
    "C": "In the center region.",
    "D": "In the bottom-left region.",
    "E": "In the bottom-right region.",
}

def build_grounded_diagnosis_prompt(
    is_defective,
    ad_direct,
    ad_thinking,
    dl_direct=None,
    has_ref=True,
    lang="ko",
):
    """Build a verdict-locked synthesis prompt grounded on Stage 1-3 FlowReg/Cascaded-FlowGRPO visual evidence."""
    p_def = 100.0 * float(ad_direct["probs"].get("B", 0.0))
    p_norm = 100.0 * float(ad_direct["probs"].get("A", 0.0))
    cue_raw = str(ad_thinking.get("rationale") or "").strip()
    boxes_px = ad_thinking.get("boxes_px") or []
    dl_txt = str(dl_direct.get("pred_text") or "").strip() if isinstance(dl_direct, dict) else ""
    is_ko = str(lang).lower().startswith("ko")

    if is_ko:
        ref_ctx = "정상 기준 이미지 및 검사 대상 이미지를" if has_ref else "검사 대상 이미지를"
        if is_defective:
            loc_str = f"영역={dl_txt or '미지정'}, 픽셀좌표={boxes_px if boxes_px else '미검출'}"
            return (
                f"{ref_ctx} 확인하고, 아래 잠재 레지스터 검사 모듈의 확정 판정 결과를 바탕으로 한국어 종합 소견을 작성하세요.\n"
                f"- 확정 판정: 불량 (DEFECTIVE, 불량 확률 {p_def:.1f}%)\n"
                f"- 검출 위치: {loc_str}\n"
                f"- 시각적 불량 근거: {cue_raw}\n"
                f"출력 형식(확정 판정을 절대 번복하지 말 것):\n"
                f"(1) 부품 종류: [이미지에서 관찰되는 부품/재질 1줄]\n"
                f"(2) 최종 판정: 불량 (확신도 {p_def:.1f}%)\n"
                f"(3) 검출 소견: [위 검출 위치와 시각적 불량 근거를 자연스러운 한국어 1~2문장으로 요약]"
            )
        return (
            f"{ref_ctx} 확인하고, 아래 잠재 레지스터 검사 모듈의 확정 판정 결과를 바탕으로 한국어 종합 소견을 작성하세요.\n"
            f"- 확정 판정: 정상 (NORMAL, 정상 확률 {p_norm:.1f}%)\n"
            f"- 시각적 확인 근거: {cue_raw}\n"
            f"출력 형식(확정 판정을 절대 번복하지 말 것):\n"
            f"(1) 부품 종류: [이미지에서 관찰되는 부품/재질 1줄]\n"
            f"(2) 최종 판정: 정상 (확신도 {p_norm:.1f}%)\n"
            f"(3) 검출 소견: [정상 외형 유지 상태를 한국어 1문장으로 요약]"
        )

    if is_defective:
        loc_str = f"region={dl_txt or 'unspecified'}, box_px={boxes_px if boxes_px else 'none'}"
        return (
            f"Inspect the image(s) and summarize the verified anomaly inspection findings concisely.\n"
            f"- Verified Verdict: DEFECTIVE ({p_def:.1f}% confidence)\n"
            f"- Detected Location: {loc_str}\n"
            f"- Visual Evidence: {cue_raw}\n"
            f"Write 3 concise lines: (1) Component type, (2) Final Verdict: DEFECTIVE ({p_def:.1f}%), "
            f"(3) Anomaly Summary integrating the detected location and visual evidence without contradicting the verdict."
        )
    return (
        f"Inspect the image(s) and summarize the verified anomaly inspection findings concisely.\n"
        f"- Verified Verdict: NORMAL ({p_norm:.1f}% confidence)\n"
        f"Write 3 concise lines: (1) Component type, (2) Final Verdict: NORMAL ({p_norm:.1f}%), "
        f"(3) Brief confirmation that the component surface and structure appear intact."
    )

_BOX_COORD_RE = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)
_OPT_PREFIX_RE = re.compile(r"^\s*\(?([A-Ea-e])\)?\s*[:.\-)]\s*(.+?)\s*$")


def parse_cli_options(raw_options):
    """Parse CLI `--options` list or JSON dict into ordered `{'A': ..., 'B': ...}`."""
    if not raw_options:
        return None
    if isinstance(raw_options, dict):
        return {str(k).strip().upper(): str(v).strip() for k, v in raw_options.items() if str(v).strip()}
    items = [str(x).strip() for x in raw_options if str(x).strip()]
    if not items:
        return None
    if len(items) == 1 and items[0].startswith("{"):
        parsed = json.loads(items[0])
        if not isinstance(parsed, dict) or len(parsed) < 2:
            raise ValueError("JSON --options must be a dict with at least 2 choices")
        return {str(k).strip().upper(): str(v).strip() for k, v in parsed.items()}

    letters = "ABCDE"
    out = {}
    for idx, item in enumerate(items):
        m = _OPT_PREFIX_RE.match(item)
        if m:
            out[m.group(1).upper()] = m.group(2).strip()
        else:
            if idx >= len(letters):
                raise ValueError(f"At most {len(letters)} options (A-E) supported; got {len(items)}")
            out[letters[idx]] = item
    if len(out) < 2:
        raise ValueError("Provide at least 2 MCQ options (e.g. --options 'A:No.' 'B:Yes.')")
    return dict(sorted(out.items()))


def extract_boxes_from_text(raw_text, image_size=None):
    """Extract normalized `[0..1000]` boxes (and optional pixel boxes for `image_size=(W, H)`) from `<think>`."""
    txt = str(raw_text or "")
    think_part = txt.split("</think>", 1)[0] if "</think>" in txt else txt
    commitment = parse_spatial_commitment(txt) if "</think>" in txt else "free_text"

    norm_boxes = []
    px_boxes = []
    for m in _BOX_COORD_RE.finditer(think_part):
        vals = [float(m.group(i)) for i in range(1, 5)]
        # Support either [0, 1] fractional or [0, 1000] Qwen/FlowReg normalized coordinates
        if max(abs(v) for v in vals) <= 1.05 and any(0.0 < v < 1.0 for v in vals):
            vals = [v * 1000.0 for v in vals]
        x1 = max(0.0, min(1000.0, vals[0]))
        y1 = max(0.0, min(1000.0, vals[1]))
        x2 = max(0.0, min(1000.0, vals[2]))
        y2 = max(0.0, min(1000.0, vals[3]))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        if (x2 - x1) < 3.0 or (y2 - y1) < 3.0:
            continue
        b_norm = [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]
        if b_norm not in norm_boxes:
            norm_boxes.append(b_norm)
            if image_size is not None:
                w_px, h_px = int(image_size[0]), int(image_size[1])
                px_boxes.append([
                    int(round(x1 * w_px / 1000.0)),
                    int(round(y1 * h_px / 1000.0)),
                    int(round(x2 * w_px / 1000.0)),
                    int(round(y2 * h_px / 1000.0)),
                ])
    return {
        "commitment": commitment,
        "boxes_norm_1000": norm_boxes,
        "boxes_px": px_boxes,
    }


def resolve_image_path(path_Like, mmad_images_root=DEFAULT_MMAD_IMAGES):
    """Resolve a direct filesystem image path or an MMAD-relative path (`DS-MVTec/...`)."""
    if path_Like is None:
        return None
    s = str(path_Like).strip()
    if not s or s.lower() in ("none", "null", "-"):
        return None
    p = Path(s)
    if p.is_file():
        return p.resolve()
    if mmad_images_root is not None:
        cand = Path(mmad_images_root) / s
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"Image file not found: {s}")


def parse_reference_specs(raw_refs, mmad_images_root=DEFAULT_MMAD_IMAGES):
    """Parse 0, 1, or M reference arguments, each optionally tagged as `'label=path/to/ref.jpg'`.

    Returns `(ref_paths_or_None, ref_labels_or_None)` where:
      - 0 refs -> `(None, None)`
      - 1 unlabeled ref -> `(Path, None)` (100% backward-compatible with single-path callers)
      - 1 labeled ref or >=2 refs -> `([Path, ...], [label_or_empty, ...])`
    """
    if raw_refs is None:
        return None, None
    if isinstance(raw_refs, (str, Path)):
        items = [str(raw_refs).strip()]
    else:
        items = [str(x).strip() for x in raw_refs if x is not None and str(x).strip()]
    items = [s for s in items if s and s.lower() not in ("none", "null", "-")]
    if not items:
        return None, None

    paths = []
    labels = []
    for item in items:
        # First check if the literal string is already a valid path (handles filenames containing '=')
        try:
            direct_p = resolve_image_path(item, mmad_images_root=mmad_images_root)
            paths.append(direct_p)
            labels.append("")
            continue
        except FileNotFoundError:
            pass

        if "=" in item:
            lhs, rhs = item.split("=", 1)
            lhs_s, rhs_s = lhs.strip(), rhs.strip()
            if lhs_s and rhs_s:
                paths.append(resolve_image_path(rhs_s, mmad_images_root=mmad_images_root))
                labels.append(lhs_s)
                continue

        # Fall through to standard FileNotFoundError with clean message
        paths.append(resolve_image_path(item, mmad_images_root=mmad_images_root))
        labels.append("")

    if len(paths) == 1 and not labels[0]:
        return paths[0], None
    return paths, labels


def lookup_auto_mmad_reference(query_path, mmad_images_root=DEFAULT_MMAD_IMAGES, mmad_json_path=DEFAULT_MMAD_JSON, template="similar"):
    """Optional helper (`--auto-mmad-ref`): find 1-shot normal reference if `query_path` belongs to MMAD."""
    q_res = Path(query_path).resolve()
    root_res = Path(mmad_images_root).resolve()
    j_path = Path(mmad_json_path)
    if not j_path.is_file() or not root_res.is_dir():
        return None
    try:
        rel = q_res.relative_to(root_res).as_posix()
    except ValueError:
        return None
    data = json.loads(j_path.read_text(encoding="utf-8"))
    row = data.get(rel)
    if not row:
        return None
    ref_rel = resolve_reference_rel(row, template=template)
    if not ref_rel:
        return None
    ref_full = root_res / ref_rel
    return ref_full.resolve() if ref_full.is_file() else None


def resolve_flowreg_checkpoint(ckpt_path):
    """Resolve exact FlowReg checkpoint dir, or gracefully locate latest stage/step checkpoint if still training.

    Returns `(resolved_dir_or_None, status_note)`:
      - `(Path, 'exact')` when `ckpt_path / 'flowreg_weights.pt'` exists.
      - `(Path, 'in_progress:<subdir>')` when parent run dir exists and has an intermediate checkpoint.
      - `(None, 'missing')` when training output does not exist yet.
    """
    if ckpt_path is None:
        return None, "disabled"
    s = str(ckpt_path).strip()
    if not s or s.lower() in ("none", "null", "off"):
        return None, "disabled"
    p = Path(s)
    if (p / "flowreg_weights.pt").is_file():
        return p.resolve(), "exact"

    run_dir = p if p.is_dir() else p.parent
    if run_dir.is_dir():
        for tag in ("best_direct", "best", "final", "best_think", "stage_3_end", "stage_2_end", "stage_1_end"):
            cand = run_dir / tag
            if (cand / "flowreg_weights.pt").is_file():
                note = "exact" if cand.resolve() == p.resolve() else f"fallback:{tag}"
                return cand.resolve(), note
        step_ckpts = sorted(
            d for d in run_dir.glob("checkpoint-*") if (d / "flowreg_weights.pt").is_file()
        )
        if step_ckpts:
            latest = step_ckpts[-1]
            return latest.resolve(), f"in_progress:{latest.name}"
    return None, "missing"


def _split_after_last_vision_end(prompt_str, vision_end_token="<|vision_end|>"):
    pos = prompt_str.rfind(vision_end_token)
    if pos < 0:
        return None, None
    cut = pos + len(vision_end_token)
    return prompt_str[:cut], prompt_str[cut:]


def prepare_image_prompt_bundle(processor, query_path, ref_path, specs, ref_labels=None):
    """Encode `(query_path, optional 1..M ref_path)` ONCE for 1..N prompt specs.

    Works identically for:
      - Multi-Reference inputs (`ref_path=[r1, r2, ...]` -> `[r1_pil, ..., query_pil]`)
      - 2-image Reference-Guided inputs (`ref_path` provided -> `[ref_pil, query_pil]`)
      - 1-image Standalone inputs (`ref_path is None` -> `[query_pil]`)
    """
    if not specs:
        raise ValueError("specs must contain at least 1 prompt specification")

    with Image.open(query_path) as q_im:
        query_pil = q_im.convert("RGB")
    query_size = query_pil.size  # (W, H)

    if isinstance(ref_path, (list, tuple)):
        ref_list = [Path(r) for r in ref_path if r is not None]
    elif ref_path is not None:
        ref_list = [Path(ref_path)]
    else:
        ref_list = []

    ref_pils = []
    ref_sizes = []
    for rp in ref_list:
        with Image.open(rp) as r_im:
            rp_pil = r_im.convert("RGB")
        ref_pils.append(rp_pil)
        ref_sizes.append(rp_pil.size)

    if ref_pils:
        ref_size = ref_sizes[0]
        imgs = ref_pils + [query_pil]
        expected_ve = len(ref_pils) + 1
    else:
        ref_size = None
        imgs = [query_pil]
        expected_ve = 1

    eff_ref_arg = ref_list if (len(ref_list) >= 2 or ref_labels) else (ref_list[0] if ref_list else None)

    prompt_strs = []
    for sp in specs:
        chat = build_student_chat(
            query_path=query_path,
            ref_path=eff_ref_arg,
            question=sp["question"],
            options=sp.get("options"),
            thinking=bool(sp.get("thinking", False)),
            ref_labels=ref_labels,
        )
        prompt_strs.append(
            processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        )

    enc0 = processor(text=[prompt_strs[0]], images=imgs, return_tensors="pt")
    encoded_list = [{k: v for k, v in enc0.items()}]

    prefix0_str, _ = _split_after_last_vision_end(prompt_strs[0])
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    ids0 = enc0["input_ids"][0]
    ve_positions = (ids0 == ve_id).nonzero(as_tuple=False) if ve_id is not None else torch.empty((0, 1))
    can_reuse = (
        prefix0_str is not None
        and ve_positions.numel() >= expected_ve
        and hasattr(processor, "tokenizer")
    )
    if can_reuse:
        cut_tok = int(ve_positions[-1].item()) + 1
        prefix_ids = ids0[:cut_tok]
        extra_seq_keys = [k for k in ("mm_token_type_ids", "token_type_ids") if k in enc0]
        prefix_extras = {k: enc0[k][0, :cut_tok] for k in extra_seq_keys}
        pv = enc0.get("pixel_values")
        grid = enc0.get("image_grid_thw")
    else:
        prefix_ids = None
        extra_seq_keys = []
        prefix_extras = {}
        pv = None
        grid = None

    def _encode_prompt_str(p_s):
        if can_reuse:
            p_pre, suf_str = _split_after_last_vision_end(p_s)
            if p_pre == prefix0_str and suf_str is not None:
                suf_ids = processor.tokenizer.encode(suf_str, add_special_tokens=False)
                suf_t = torch.tensor(suf_ids, dtype=prefix_ids.dtype)
                full_ids = torch.cat([prefix_ids, suf_t], dim=0).unsqueeze(0)
                inp_d = {
                    "input_ids": full_ids,
                    "attention_mask": torch.ones_like(full_ids),
                }
                if pv is not None:
                    inp_d["pixel_values"] = pv
                if grid is not None:
                    inp_d["image_grid_thw"] = grid
                for k in extra_seq_keys:
                    pe = prefix_extras[k]
                    inp_d[k] = torch.cat([pe, pe.new_zeros(suf_t.shape)], dim=0).unsqueeze(0)
                return inp_d
        enc_i = processor(text=[p_s], images=imgs, return_tensors="pt")
        return {k: v for k, v in enc_i.items()}

    for p_s in prompt_strs[1:]:
        encoded_list.append(_encode_prompt_str(p_s))

    def _encode_followup_question(q_text):
        chat_f = build_student_chat(
            query_path=query_path,
            ref_path=eff_ref_arg,
            question=q_text,
            options=None,
            thinking=False,
            ref_labels=ref_labels,
        )
        p_str_f = processor.apply_chat_template(chat_f, tokenize=False, add_generation_prompt=True)
        return _encode_prompt_str(p_str_f)

    lbl_out = [str(x) for x in (ref_labels or [])] if ref_list else []
    return {
        "query_path": str(query_path),
        "ref_path": str(ref_list[0]) if len(ref_list) == 1 else ([str(p) for p in ref_list] if ref_list else None),
        "ref_paths": [str(p) for p in ref_list],
        "ref_labels": lbl_out,
        "has_reference": len(ref_list) > 0,
        "query_size": query_size,
        "ref_size": ref_size,
        "ref_sizes": [list(sz) for sz in ref_sizes],
        "inputs_list": encoded_list,
        "encode_followup": _encode_followup_question,
    }


class ModelSlot:
    """Descriptor for one model configuration sharing the loaded Qwen3-VL backbone."""

    def __init__(self, key, label, flowreg_module=None, adapter_name=None, ckpt_dir=None, status="exact"):
        self.key = str(key)
        self.label = str(label)
        self.flowreg_module = flowreg_module
        self.adapter_name = adapter_name
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else None
        self.status = str(status)


class FlowRegDemoEngine:
    """Multi-model inference engine sharing ONE base VLM across FlowReg & Cascaded-FlowGRPO."""

    def __init__(
        self,
        base_model,
        processor,
        slots,
        device=None,
    ):
        self.base_model = base_model
        self.processor = processor
        self.slots = list(slots)
        if not self.slots:
            raise ValueError("FlowRegDemoEngine requires at least one active ModelSlot")
        self.device = device or next(base_model.parameters()).device
        self.letter_ids = resolve_option_letter_ids(processor.tokenizer)
        pad_id = getattr(processor.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(processor.tokenizer, "eos_token_id", 0)
        self.pad_token_id = int(pad_id or 0)

        first_flow = next((s.flowreg_module for s in self.slots if s.flowreg_module is not None), None)
        self.wrapper = (
            FlowRegWrapper(self.base_model, first_flow, tokenizer=processor.tokenizer).eval()
            if first_flow is not None
            else None
        )

    @classmethod
    def from_checkpoints(
        cls,
        base_dir=DEFAULT_BASE_MODEL,
        flowreg_ckpt=DEFAULT_FLOWREG_CKPT,
        cascaded_ckpt=DEFAULT_CASCADED_CKPT,
        include_baseline=False,
        max_pixels=1003520,
        attn_impl="sdpa",
        strict_ckpts=False,
    ):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        base_dir = Path(base_dir).resolve()
        flow_dir, flow_note = resolve_flowreg_checkpoint(flowreg_ckpt)
        casc_dir, casc_note = resolve_flowreg_checkpoint(cascaded_ckpt)
        if (
            casc_dir is None
            and not strict_ckpts
            and cascaded_ckpt is not None
            and str(cascaded_ckpt) == str(DEFAULT_CASCADED_CKPT)
        ):
            leg_dir, leg_note = resolve_flowreg_checkpoint(LEGACY_CASCADED_CKPT)
            if leg_dir is not None:
                casc_dir, casc_note = leg_dir, f"v1:{leg_note}"

        if strict_ckpts:
            if flowreg_ckpt is not None and flow_dir is None:
                raise FileNotFoundError(f"FlowReg checkpoint not found: {flowreg_ckpt}")
            if cascaded_ckpt is not None and casc_dir is None:
                raise FileNotFoundError(f"Cascaded-FlowGRPO checkpoint not found: {cascaded_ckpt}")

        if flow_dir is None and casc_dir is None and not include_baseline:
            raise FileNotFoundError(
                f"Neither FlowReg ({flowreg_ckpt}) nor Cascaded-FlowGRPO ({cascaded_ckpt}) exists yet. "
                f"Check paths or pass --include-baseline."
            )

        if casc_dir is None and cascaded_ckpt is not None and casc_note == "missing":
            print(
                f"[Demo Note] Cascaded-FlowGRPO checkpoint not ready yet ({cascaded_ckpt}); "
                f"running available model(s) first.",
                flush=True,
            )
        elif casc_dir is not None and casc_note != "exact":
            print(
                f"[Demo Note] Cascaded-FlowGRPO using latest available checkpoint: {casc_dir} ({casc_note})",
                flush=True,
            )

        processor = AutoProcessor.from_pretrained(base_dir, local_files_only=True)
        apply_max_pixels_to_processor(processor, max_pixels)
        processor.tokenizer.padding_side = "left"

        base_model = Qwen3VLForConditionalGeneration.from_pretrained(
            base_dir,
            dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map={"": 0} if torch.cuda.is_available() else "cpu",
            local_files_only=True,
        ).eval()
        for p in base_model.parameters():
            p.requires_grad_(False)
        device = next(base_model.parameters()).device

        peft_loaded = False
        slots = []
        if include_baseline:
            slots.append(ModelSlot("baseline", "Qwen3-VL-8B (Baseline)", None, None, base_dir, "pretrained"))

        candidates = []
        if flow_dir is not None:
            candidates.append(("flowreg", "FlowReg (Stage 1, 81.97%)", flow_dir, flow_note))
        if casc_dir is not None and (flow_dir is None or casc_dir.resolve() != flow_dir.resolve()):
            lbl = "Cascaded-FlowGRPO (Stage 2)"
            if casc_note != "exact":
                lbl += f" [{casc_note}]"
            candidates.append(("cascaded", lbl, casc_dir, casc_note))

        for key, label, c_dir, note in candidates:
            f_mod = FlowRegModule.from_pretrained(c_dir, map_location=device).to(device).eval()
            for p in f_mod.parameters():
                p.requires_grad_(False)
            lora_dir = c_dir / "lora_adapter"
            adapter_name = None
            if lora_dir.is_dir():
                from peft import PeftModel
                adapter_name = key
                if not peft_loaded:
                    base_model = PeftModel.from_pretrained(
                        base_model, lora_dir, adapter_name=adapter_name, is_trainable=False
                    ).eval()
                    peft_loaded = True
                else:
                    base_model.load_adapter(str(lora_dir), adapter_name=adapter_name, is_trainable=False)
            slots.append(ModelSlot(key, label, f_mod, adapter_name, c_dir, note))

        return cls(base_model=base_model, processor=processor, slots=slots, device=device)

    @contextmanager
    def _activate_slot(self, slot: ModelSlot):
        if slot.adapter_name is not None and hasattr(self.base_model, "set_adapter"):
            self.base_model.set_adapter(slot.adapter_name)
            adapter_ctx = nullcontext()
        else:
            adapter_ctx = _disable_adapter_ctx(self.base_model)

        with adapter_ctx:
            if slot.flowreg_module is not None:
                if self.wrapper is None:
                    self.wrapper = FlowRegWrapper(
                        self.base_model, slot.flowreg_module, tokenizer=self.processor.tokenizer
                    ).eval()
                else:
                    self.wrapper.base_model = self.base_model
                    self.wrapper.flowreg = slot.flowreg_module
                yield self.wrapper
            else:
                yield self.base_model

    def _to_device(self, inputs_dict):
        return {
            k: (v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in inputs_dict.items()
            if k != "position_ids"
        }

    @torch.inference_mode()
    def predict_mcq_direct(self, slot: ModelSlot, inputs_cpu, options):
        """1-Token Direct inference returning prediction, exact option probabilities, transport_norm, and L0 peak."""
        t0 = time.perf_counter()
        inp_gpu = self._to_device(inputs_cpu)
        with self._activate_slot(slot) as active_model:
            if isinstance(active_model, FlowRegWrapper):
                out, ctx, _ = active_model.forward_with_registers(inp_gpu, use_cache=False, logits_to_keep=1)
                tnorm = float(ctx.get("transport_norm", 0.0))
                l0_peaks = compute_l0_spatial_peak_ratios(ctx)
                l0_peak = float(l0_peaks[0].item()) if (torch.is_tensor(l0_peaks) and l0_peaks.numel() > 0) else None
            else:
                out = active_model(**inp_gpu, use_cache=False)
                tnorm = None
                l0_peak = None
        logits_1d = out.logits[0, -1, :].float()
        lp_dict = extract_option_logprob_dict(logits_1d, options, self.letter_ids) or {}
        probs = {k: float(math.exp(v)) for k, v in lp_dict.items()}
        if probs:
            ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            pred = ranked[0][0]
            top1 = ranked[0][1]
            top2 = ranked[1][1] if len(ranked) > 1 else 0.0
            margin = top1 - top2
        else:
            top_id = int(logits_1d.argmax().item())
            raw_tok = self.processor.tokenizer.decode([top_id], skip_special_tokens=True)
            pred, _ = parse_prediction(raw_tok, options)
            top1 = 0.0
            margin = 0.0
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "pred": pred,
            "pred_text": options.get(pred, ""),
            "confidence": round(top1, 4),
            "margin": round(margin, 4),
            "probs": {k: round(v, 4) for k, v in probs.items()},
            "transport_norm": round(tnorm, 4) if tnorm is not None else None,
            "l0_peak_ratio": round(l0_peak, 3) if l0_peak is not None else None,
            "latency_ms": round(ms, 1),
        }

    @torch.inference_mode()
    def predict_mcq_thinking(self, slot: ModelSlot, inputs_cpu, options, query_size=None, max_new_tokens=128):
        """Grounded `<think>...</think>\\nAnswer: X` inference + normalized/pixel bounding box extraction."""
        t0 = time.perf_counter()
        inp_gpu = self._to_device(inputs_cpu)
        prompt_len = int(inp_gpu["input_ids"].shape[1])
        with self._activate_slot(slot) as active_model:
            gen_out = active_model.generate(
                **inp_gpu,
                do_sample=False,
                num_beams=1,
                max_new_tokens=int(max_new_tokens),
                pad_token_id=self.pad_token_id,
            )
        seqs = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
        gen_ids = seqs[0, prompt_len:]
        raw_text = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        pred, cleaned = parse_thinking_prediction(raw_text, options)
        box_info = extract_boxes_from_text(cleaned, image_size=query_size)
        rationale = cleaned.split("</think>", 1)[0].replace("<think>", "").strip() if "</think>" in cleaned else cleaned
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "pred": pred,
            "pred_text": options.get(pred, ""),
            "rationale": rationale,
            "raw_output": cleaned,
            "spatial_commitment": box_info["commitment"],
            "boxes_norm_1000": box_info["boxes_norm_1000"],
            "boxes_px": box_info["boxes_px"],
            "latency_ms": round(ms, 1),
        }

    @torch.inference_mode()
    def generate_freeform(self, slot: ModelSlot, inputs_cpu, max_new_tokens=160, probe_flow_stats=False, use_clean_multilingual_head=False):
        """Open-ended visual inspection response generation (plus optional Layer-0/4 latent flow telemetry)."""
        t0 = time.perf_counter()
        inp_gpu = self._to_device(inputs_cpu)
        prompt_len = int(inp_gpu["input_ids"].shape[1])
        tnorm = None
        l0_peak = None
        if use_clean_multilingual_head:
            with _disable_adapter_ctx(self.base_model):
                gen_out = self.base_model.generate(
                    **inp_gpu,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=int(max_new_tokens),
                    pad_token_id=self.pad_token_id,
                )
        else:
            with self._activate_slot(slot) as active_model:
                if probe_flow_stats and isinstance(active_model, FlowRegWrapper):
                    _, ctx_p, _ = active_model.forward_with_registers(
                        inp_gpu, stop_at_l4=True, use_cache=False
                    )
                    tnorm = float(ctx_p.get("transport_norm", 0.0))
                    l0_peaks = compute_l0_spatial_peak_ratios(ctx_p)
                    l0_peak = float(l0_peaks[0].item()) if (torch.is_tensor(l0_peaks) and l0_peaks.numel() > 0) else None
                gen_out = active_model.generate(
                    **inp_gpu,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=int(max_new_tokens),
                    pad_token_id=self.pad_token_id,
                )
        seqs = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
        gen_ids = seqs[0, prompt_len:]
        text = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "response": text,
            "transport_norm": round(tnorm, 4) if tnorm is not None else None,
            "l0_peak_ratio": round(l0_peak, 3) if l0_peak is not None else None,
            "latency_ms": round(ms, 1),
        }

    def inspect_image(
        self,
        query_path,
        ref_path=None,
        question=None,
        options=None,
        lang="en",
        max_new_tokens=160,
        adaptive_margin=0.22,
        ref_labels=None,
    ):
        """Run end-to-end demo across all loaded slots (`FlowReg`, `Cascaded-FlowGRPO`, optional `Baseline`)."""
        has_ref = bool(ref_path) if isinstance(ref_path, (list, tuple)) else (ref_path is not None)
        if question is None and options is None:
            mode = "auto_suite"
            specs = [
                {"tag": "ad_direct", "question": DEFAULT_AD_QUESTION, "options": DEFAULT_AD_OPTIONS, "thinking": False},
                {"tag": "ad_think", "question": DEFAULT_AD_QUESTION, "options": DEFAULT_AD_OPTIONS, "thinking": True},
                {"tag": "dl_direct", "question": DEFAULT_DL_QUESTION, "options": DEFAULT_DL_OPTIONS, "thinking": False},
            ]
        elif options is not None:
            mode = "custom_mcq"
            q_str = str(question or DEFAULT_AD_QUESTION).strip()
            specs = [
                {"tag": "mcq_direct", "question": q_str, "options": options, "thinking": False},
                {"tag": "mcq_think", "question": q_str, "options": options, "thinking": True},
            ]
        else:
            mode = "custom_open"
            specs = [
                {"tag": "open_custom", "question": str(question).strip(), "options": None, "thinking": False},
            ]

        bundle = prepare_image_prompt_bundle(
            self.processor, query_path, ref_path, specs, ref_labels=ref_labels
        )
        q_size = bundle["query_size"]
        inp_list = bundle["inputs_list"]

        results_by_model = {}
        for slot in self.slots:
            if mode == "auto_suite":
                ad_dir = self.predict_mcq_direct(slot, inp_list[0], DEFAULT_AD_OPTIONS)
                ad_th = self.predict_mcq_thinking(
                    slot, inp_list[1], DEFAULT_AD_OPTIONS, query_size=q_size, max_new_tokens=min(128, max_new_tokens)
                )
                if float(ad_dir["margin"]) >= float(adaptive_margin):
                    final_ad_pred = ad_dir["pred"]
                    route_note = f"1-Token Direct accepted (margin {ad_dir['margin']:.2f} >= {adaptive_margin:.2f})"
                else:
                    sig_ratio = ad_dir["l0_peak_ratio"] if ad_dir["l0_peak_ratio"] is not None else ad_dir["transport_norm"]
                    final_ad_pred, gate_tag = verify_latent_spatial_consistency(
                        ad_dir["pred"], ad_dir["confidence"], ad_th["pred"], ad_th["raw_output"],
                        transport_ratio=sig_ratio, median_transport_ratio=None,
                    )
                    route_note = f"Routed to <think> ({gate_tag})"
                is_defective = (final_ad_pred == "B")
                dl_dir = self.predict_mcq_direct(slot, inp_list[2], DEFAULT_DL_OPTIONS) if is_defective else None
                diag_prompt = build_grounded_diagnosis_prompt(
                    is_defective=is_defective,
                    ad_direct=ad_dir,
                    ad_thinking=ad_th,
                    dl_direct=dl_dir,
                    has_ref=has_ref,
                    lang=lang,
                )
                diag_inp = bundle["encode_followup"](diag_prompt)
                open_res = self.generate_freeform(
                    slot,
                    diag_inp,
                    max_new_tokens=max_new_tokens,
                    probe_flow_stats=False,
                    use_clean_multilingual_head=True,
                )
                results_by_model[slot.key] = {
                    "label": slot.label,
                    "ckpt_dir": str(slot.ckpt_dir) if slot.ckpt_dir else None,
                    "status": slot.status,
                    "verdict": "DEFECTIVE (불량)" if is_defective else "NORMAL (정상)",
                    "is_defective": is_defective,
                    "route": route_note,
                    "ad_direct": ad_dir,
                    "ad_thinking": ad_th,
                    "dl_direct": dl_dir,
                    "open_diagnosis": open_res["response"],
                    "open_latency_ms": open_res["latency_ms"],
                }
            elif mode == "custom_mcq":
                m_dir = self.predict_mcq_direct(slot, inp_list[0], options)
                m_th = self.predict_mcq_thinking(
                    slot, inp_list[1], options, query_size=q_size, max_new_tokens=min(144, max_new_tokens)
                )
                if float(m_dir["margin"]) >= float(adaptive_margin):
                    final_p = m_dir["pred"]
                    route_note = f"1-Token Direct accepted (margin {m_dir['margin']:.2f} >= {adaptive_margin:.2f})"
                else:
                    final_p, gate_tag = verify_latent_spatial_consistency(
                        m_dir["pred"], m_dir["confidence"], m_th["pred"], m_th["raw_output"],
                        transport_ratio=None, median_transport_ratio=None,
                    )
                    route_note = f"Routed to <think> ({gate_tag})"
                results_by_model[slot.key] = {
                    "label": slot.label,
                    "ckpt_dir": str(slot.ckpt_dir) if slot.ckpt_dir else None,
                    "status": slot.status,
                    "question": specs[0]["question"],
                    "options": options,
                    "final_pred": final_p,
                    "final_text": options.get(final_p, ""),
                    "route": route_note,
                    "direct": m_dir,
                    "thinking": m_th,
                }
            else:
                op = self.generate_freeform(
                    slot, inp_list[0], max_new_tokens=max_new_tokens, probe_flow_stats=True
                )
                box_info = extract_boxes_from_text(op["response"], image_size=q_size)
                results_by_model[slot.key] = {
                    "label": slot.label,
                    "ckpt_dir": str(slot.ckpt_dir) if slot.ckpt_dir else None,
                    "status": slot.status,
                    "question": specs[0]["question"],
                    "response": op["response"],
                    "transport_norm": op["transport_norm"],
                    "l0_peak_ratio": op["l0_peak_ratio"],
                    "boxes_norm_1000": box_info["boxes_norm_1000"],
                    "boxes_px": box_info["boxes_px"],
                    "latency_ms": op["latency_ms"],
                }

        return {
            "mode": mode,
            "query_path": bundle["query_path"],
            "ref_path": bundle["ref_path"],
            "ref_paths": bundle["ref_paths"],
            "ref_labels": bundle["ref_labels"],
            "has_reference": bundle["has_reference"],
            "query_size": list(bundle["query_size"]),
            "ref_size": list(bundle["ref_size"]) if bundle["ref_size"] else None,
            "ref_sizes": bundle["ref_sizes"],
            "models": results_by_model,
        }


def _prob_bar(prob_val, width=16):
    filled = int(round(max(0.0, min(1.0, float(prob_val))) * width))
    return "#" * filled + "." * (width - filled)


def format_demo_report(report):
    """Render a clean, readable terminal comparison report across loaded models."""
    lines = []
    sep = "=" * 100
    sub = "-" * 100
    lines.append(sep)
    ref_paths = report.get("ref_paths") or ([report["ref_path"]] if report.get("ref_path") else [])
    ref_labels = report.get("ref_labels") or []
    ref_sizes = report.get("ref_sizes") or ([report["ref_size"]] if report.get("ref_size") else [])
    if report["has_reference"] and ref_paths:
        parts_r = []
        for idx_r, rp in enumerate(ref_paths):
            lbl_r = ref_labels[idx_r] if (idx_r < len(ref_labels) and ref_labels[idx_r]) else ""
            sz_r = ref_sizes[idx_r] if idx_r < len(ref_sizes) else None
            sz_txt = f" ({sz_r[0]}x{sz_r[1]})" if sz_r else ""
            tag_txt = f"[{lbl_r}] " if lbl_r else ""
            parts_r.append(f"{tag_txt}{rp}{sz_txt}")
        ref_desc = "  |  ".join(parts_r)
    else:
        ref_desc = "NONE (Single-Image Standalone Mode — 양품 참조 미사용)"
    lines.append(f"  Query Image     : {report['query_path']} ({report['query_size'][0]}x{report['query_size'][1]})")
    lines.append(f"  Reference(s)    : {ref_desc}")
    lines.append(f"  Inspection Mode : {report['mode']}")
    lines.append(sep)

    for m_key, m_res in report["models"].items():
        lines.append(f"  >>> [{m_res['label']}]")
        if report["mode"] == "auto_suite":
            d = m_res["ad_direct"]
            th = m_res["ad_thinking"]
            dl = m_res["dl_direct"]
            p_no = d["probs"].get("A", 0.0) * 100.0
            p_yes = d["probs"].get("B", 0.0) * 100.0
            flow_str = f"||dR||_rms={d['transport_norm']:.4f}" if d["transport_norm"] is not None else "||dR||_rms=N/A"
            if d["l0_peak_ratio"] is not None:
                flow_str += f" | L0_peak={d['l0_peak_ratio']:.2f}x"
            lines.append(
                f"    1) 판정 (Verdict)   : {m_res['verdict']}  [{m_res['route']}]"
            )
            lines.append(
                f"       1-Token Direct   : P(Normal/A)={p_no:5.1f}%  P(Defective/B)={p_yes:5.1f}%  "
                f"| {flow_str} | {d['latency_ms']:.0f} ms"
            )
            box_str = (
                f"norm={th['boxes_norm_1000']} -> px={th['boxes_px']}"
                if th["boxes_norm_1000"]
                else f"commitment={th['spatial_commitment']}"
            )
            lines.append(f"    2) 잠재 근거 (<think>): {th['rationale']}  (Answer: {th['pred']} | {box_str})")
            if m_res["is_defective"] and isinstance(dl, dict):
                lines.append(
                    f"    3) 3x3 영역 위치(DL) : {dl['pred']}. {dl['pred_text']} (conf={100.0 * dl['confidence']:.1f}%)"
                )
            else:
                lines.append("    3) 3x3 영역 위치(DL) : 해당 없음 (정상 판정)")
            lines.append(f"    4) 종합 소견        : {m_res['open_diagnosis']}")
        elif report["mode"] == "custom_mcq":
            d = m_res["direct"]
            th = m_res["thinking"]
            lines.append(f"    Question            : {m_res['question']}")
            lines.append(f"    Final Choice        : ({m_res['final_pred']}) {m_res['final_text']}  [{m_res['route']}]")
            flow_str = f"||dR||_rms={d['transport_norm']:.4f}" if d["transport_norm"] is not None else "no-flow"
            if d["l0_peak_ratio"] is not None:
                flow_str += f", L0_peak={d['l0_peak_ratio']:.2f}x"
            lines.append(f"    1-Token Direct      : ({d['pred']}) conf={100.0*d['confidence']:.1f}% | {flow_str} | {d['latency_ms']:.0f} ms")
            for k_opt, txt_opt in m_res["options"].items():
                pv = d["probs"].get(k_opt, 0.0)
                mark = "<--" if k_opt == d["pred"] else ""
                lines.append(f"       {k_opt}. [{_prob_bar(pv)}] {100.0*pv:5.1f}%  {txt_opt} {mark}")
            box_str = f" | Box(px)={th['boxes_px']}" if th["boxes_px"] else ""
            lines.append(f"    Grounded <think>    : {th['rationale']} -> Answer: {th['pred']}{box_str} ({th['latency_ms']:.0f} ms)")
        else:
            flow_str = f"||dR||_rms={m_res['transport_norm']:.4f}" if m_res["transport_norm"] is not None else "no-flow"
            if m_res["l0_peak_ratio"] is not None:
                flow_str += f", L0_peak={m_res['l0_peak_ratio']:.2f}x"
            lines.append(f"    Question            : {m_res['question']}")
            lines.append(f"    Latent Telemetry    : {flow_str} | {m_res['latency_ms']:.0f} ms")
            if m_res["boxes_px"]:
                lines.append(f"    Detected Box (px)   : {m_res['boxes_px']}")
            lines.append(f"    Response            : {m_res['response']}")
        lines.append(sub)
    return "\n".join(lines)


def _fit_panel(im: Image.Image, target_h=440):
    w, h = im.size
    scale = float(target_h) / float(max(1, h))
    new_w = max(80, int(round(w * scale)))
    return im.resize((new_w, target_h), Image.Resampling.BILINEAR), scale


def render_demo_card_image(report, out_path):
    """Save a visual side-by-side PNG card (`[Normal Ref (if given)] | [Query + 3x3 Grid + Model Boxes]`)."""
    out_p = Path(out_path)
    if out_p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        out_p = out_p / f"{Path(report['query_path']).stem}_demo.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)

    panel_h = 420
    with Image.open(report["query_path"]) as q_raw:
        q_orig = q_raw.convert("RGB")
    q_panel, q_scale = _fit_panel(q_orig, target_h=panel_h)
    q_draw = ImageDraw.Draw(q_panel)

    # Subtle 3x3 spatial grid lines on Query panel
    qw, qh = q_panel.size
    for frac in (1.0 / 3.0, 2.0 / 3.0):
        gx = int(round(qw * frac))
        gy = int(round(qh * frac))
        q_draw.line([(gx, 0), (gx, qh)], fill=(200, 210, 225), width=1)
        q_draw.line([(0, gy), (qw, gy)], fill=(200, 210, 225), width=1)

    palette = {
        "flowreg": (56, 189, 248),     # Sky blue
        "cascaded": (16, 185, 129),    # Emerald green
        "baseline": (251, 191, 36),    # Amber
    }
    summary_rows = []
    for idx_m, (m_key, m_res) in enumerate(report["models"].items()):
        color = palette.get(m_key, (244, 114, 182))
        boxes_px = []
        if report["mode"] == "auto_suite":
            boxes_px = (m_res["ad_thinking"].get("boxes_px") or []) if m_res.get("is_defective") else []
            tn = m_res["ad_direct"].get("transport_norm")
            summary_rows.append(
                (color, f"[{m_res['label']}] {m_res['verdict']} | P(Def)={100.0*m_res['ad_direct']['probs'].get('B', 0.0):.1f}% | dR={tn} | Box={boxes_px or 'none'}")
            )
        elif report["mode"] == "custom_mcq":
            boxes_px = m_res["thinking"].get("boxes_px") or []
            tn = m_res["direct"].get("transport_norm")
            summary_rows.append(
                (color, f"[{m_res['label']}] Ans=({m_res['final_pred']}) {m_res['final_text']} | conf={100.0*m_res['direct']['confidence']:.1f}% | dR={tn}")
            )
        else:
            boxes_px = m_res.get("boxes_px") or []
            tn = m_res.get("transport_norm")
            short_resp = " ".join(str(m_res.get("response", "")).split())[:95]
            summary_rows.append((color, f"[{m_res['label']}] dR={tn} | {short_resp}"))

        for bx in boxes_px:
            sx1 = max(0, min(qw - 1, int(round(bx[0] * q_scale)) + idx_m * 2))
            sy1 = max(0, min(qh - 1, int(round(bx[1] * q_scale)) + idx_m * 2))
            sx2 = max(sx1 + 2, min(qw - 1, int(round(bx[2] * q_scale)) + idx_m * 2))
            sy2 = max(sy1 + 2, min(qh - 1, int(round(bx[3] * q_scale)) + idx_m * 2))
            q_draw.rectangle([sx1, sy1, sx2, sy2], outline=color, width=3)

    ref_paths = report.get("ref_paths") or ([report["ref_path"]] if report.get("ref_path") else [])
    if report["has_reference"] and ref_paths:
        if len(ref_paths) == 1:
            with Image.open(ref_paths[0]) as r_raw:
                r_panel, _ = _fit_panel(r_raw.convert("RGB"), target_h=panel_h)
        else:
            sub_h = max(80, (panel_h - 6 * (len(ref_paths) - 1)) // len(ref_paths))
            sub_panels = []
            max_w = 180
            for rp in ref_paths:
                with Image.open(rp) as r_raw:
                    sp, _ = _fit_panel(r_raw.convert("RGB"), target_h=sub_h)
                sub_panels.append(sp)
                max_w = max(max_w, sp.size[0])
            r_panel = Image.new("RGB", (max_w, panel_h), (15, 23, 42))
            y_cur = 0
            for sp in sub_panels:
                r_panel.paste(sp, ((max_w - sp.size[0]) // 2, min(panel_h - sp.size[1], y_cur)))
                y_cur += sp.size[1] + 6
    else:
        r_panel = Image.new("RGB", (260, panel_h), (30, 41, 59))
        rd = ImageDraw.Draw(r_panel)
        rd.rectangle([12, 12, 248, panel_h - 12], outline=(71, 85, 105), width=2)
        rd.text((34, panel_h // 2 - 18), "NO NORMAL REFERENCE", fill=(148, 163, 184))
        rd.text((38, panel_h // 2 + 4), "(Single-Image Mode)", fill=(100, 116, 139))

    pad = 16
    header_h = 40
    footer_h = 26 * max(1, len(summary_rows)) + 20
    canvas_w = max(680, r_panel.size[0] + q_panel.size[0] + pad * 3)
    canvas_h = header_h + panel_h + footer_h + pad * 2
    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    cd = ImageDraw.Draw(canvas)

    ref_hdr = "Normal Reference (Provided)" if report["has_reference"] else "Normal Reference (Omitted)"
    cd.text((pad, 12), ref_hdr, fill=(148, 163, 184))
    cd.text((pad * 2 + r_panel.size[0], 12), f"Query Inspection Image ({Path(report['query_path']).name})", fill=(248, 250, 252))

    canvas.paste(r_panel, (pad, header_h))
    canvas.paste(q_panel, (pad * 2 + r_panel.size[0], header_h))

    y_txt = header_h + panel_h + 14
    for col, line_s in summary_rows:
        # Ensure ASCII-safe fallback for PIL's built-in bitmap font
        safe_s = line_s.encode("ascii", errors="ignore").decode("ascii")
        cd.rectangle([pad, y_txt + 2, pad + 10, y_txt + 12], fill=col)
        cd.text((pad + 18, y_txt), safe_s, fill=(226, 232, 240))
        y_txt += 24

    canvas.save(out_p)
    return out_p


def run_interactive_loop(engine: FlowRegDemoEngine, args):
    """Interactive REPL on GPU server: test any image (with or without normal ref) in <0.5s/image."""
    print("=" * 100, flush=True)
    print("  FlowReg & Cascaded-FlowGRPO Interactive Server Demo (Model Resident in GPU VRAM)", flush=True)
    print("  Loaded Models : " + "  |  ".join(s.label for s in engine.slots), flush=True)
    print("  Input Format  : <query_image_path> [optional_normal_ref_path]", flush=True)
    print("                  - 이미지 1개만 입력 -> 양품 없이 단일 이미지 검사 모드", flush=True)
    print("                  - 이미지 2개 입력   -> [검사 이미지] [양품 참조 이미지] 비교 검사 모드", flush=True)
    print("                  - 종료하려면 'q' 또는 'exit' 입력", flush=True)
    print("=" * 100, flush=True)

    step_idx = 0
    while True:
        try:
            raw_line = input("\n[Demo] 이미지 경로 입력 (<query> [optional_ref]) > ").strip()
        except EOFError:
            break
        if not raw_line:
            continue
        if raw_line.lower() in ("q", "quit", "exit"):
            break

        try:
            parts = shlex.split(raw_line)
            q_path = resolve_image_path(parts[0], mmad_images_root=args.mmad_images)
            r_path, r_labels = (
                parse_reference_specs(parts[1:], mmad_images_root=args.mmad_images)
                if len(parts) >= 2
                else (None, None)
            )
            if r_path is None and args.auto_mmad_ref:
                r_path = lookup_auto_mmad_reference(
                    q_path, mmad_images_root=args.mmad_images, mmad_json_path=args.mmad_json
                )

            q_custom = input("[Demo] 질문 입력 (엔터 시 자동 종합 진단 / 자유 질문 / 객관식) > ").strip()
            opts_custom = None
            if q_custom:
                opt_line = input("[Demo] 객관식 보기 (자유 서술이면 그냥 엔터 / 예: A:No. B:Yes.) > ").strip()
                if opt_line:
                    opts_custom = parse_cli_options(shlex.split(opt_line))
            else:
                q_custom = None

            rep = engine.inspect_image(
                query_path=q_path,
                ref_path=r_path,
                question=q_custom,
                options=opts_custom,
                lang=args.lang,
                max_new_tokens=args.max_new_tokens,
                adaptive_margin=args.adaptive_margin,
                ref_labels=r_labels,
            )
            print(format_demo_report(rep), flush=True)

            if args.save_vis is not None:
                step_idx += 1
                vis_target = Path(args.save_vis)
                if vis_target.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    vis_target = vis_target.with_name(f"{vis_target.stem}_{step_idx:02d}{vis_target.suffix}")
                saved_p = render_demo_card_image(rep, vis_target)
                print(f"  [Saved Visual Card] -> {saved_p}", flush=True)
        except Exception as exc:
            print(f"  [Input Error] {exc}", flush=True)


def build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", type=str, default=None, help="검사할 제품 이미지 경로 (파일 경로 또는 data/mmad 상대 경로)")
    p.add_argument("--ref", nargs="+", default=None,
                   help="선택 사항: 1~N개 참조 이미지 경로 (단독 경로 또는 '상태설명=파일경로' 형식 지원, 생략 시 단일 이미지 모드)")
    p.add_argument("--auto-mmad-ref", action="store_true", default=False,
                   help="--ref 미지정 시 MMAD 소속 이미지면 mmad.json의 similar 정상 참조를 자동 매칭")
    p.add_argument("--interactive", action="store_true", default=False,
                   help="모델을 VRAM에 상주시킨 채 여러 이미지를 연속으로 입력·테스트하는 대화형 모드")

    p.add_argument("--question", type=str, default=None,
                   help="선택 사항: 직접 물어볼 질문 (미지정 시 불량 판정 + <think> 박스 + 위치 + 종합 소견 자동 실행)")
    p.add_argument("--options", nargs="+", default=None,
                   help="선택 사항: 객관식 보기 (예: --options 'A:No.' 'B:Yes.' 또는 'A:Scratch' 'B:Crack' 'C:Dent')")
    p.add_argument("--lang", choices=("en", "ko"), default="ko",
                   help="종합 자유 소견 출력 언어 (기본값 ko: 한국어 소견 출력; 객관식·<think>는 학습 규격 유지)")

    p.add_argument("--base", type=Path, default=DEFAULT_BASE_MODEL, help="Qwen3-VL-8B-Instruct 백본 경로")
    p.add_argument("--flowreg", type=str, default=str(DEFAULT_FLOWREG_CKPT),
                   help="1단계 FlowReg (81.97%%) 체크포인트 경로 ('none' 입력 시 비활성)")
    p.add_argument("--cascaded", type=str, default=str(DEFAULT_CASCADED_CKPT),
                   help="2단계 Cascaded-FlowGRPO 체크포인트 경로 (학습 중이면 최신 스테이지 자동 로드, 없으면 자동 생략)")
    p.add_argument("--include-baseline", action="store_true", default=False,
                   help="순정 Qwen3-VL-8B Baseline 결과도 함께 나란히 비교 출력 (추가 VRAM 0 MB)")
    p.add_argument("--strict-ckpts", action="store_true", default=False,
                   help="지정한 두 체크포인트가 모두 정확히 존재하지 않으면 즉시 에러 종료")

    p.add_argument("--max-pixels", type=int, default=1003520, help="~1MP 표준 해상도 예산 (EMIT/EGVLR/FlowReg 동일)")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--adaptive-margin", type=float, default=0.22)
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--mmad-images", type=Path, default=DEFAULT_MMAD_IMAGES)
    p.add_argument("--mmad-json", type=Path, default=DEFAULT_MMAD_JSON)
    p.add_argument("--save-vis", type=Path, default=None, help="시각화 비교 카드(.png) 저장 파일 또는 폴더 경로")
    p.add_argument("--save-json", type=Path, default=None, help="구조화된 추론 결과(.json) 저장 경로")
    return p


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.interactive and not args.image:
        parser.error("Provide --image <query_image_path> (with optional --ref <normal_image_path>), or pass --interactive.")

    cli_options = parse_cli_options(args.options) if args.options else None
    engine = FlowRegDemoEngine.from_checkpoints(
        base_dir=args.base,
        flowreg_ckpt=args.flowreg,
        cascaded_ckpt=args.cascaded,
        include_baseline=args.include_baseline,
        max_pixels=args.max_pixels,
        attn_impl=args.attn_impl,
        strict_ckpts=args.strict_ckpts,
    )

    if args.interactive and not args.image:
        run_interactive_loop(engine, args)
        return 0

    q_path = resolve_image_path(args.image, mmad_images_root=args.mmad_images)
    r_path, r_labels = parse_reference_specs(args.ref, mmad_images_root=args.mmad_images) if args.ref else (None, None)
    if r_path is None and args.auto_mmad_ref:
        r_path = lookup_auto_mmad_reference(
            q_path, mmad_images_root=args.mmad_images, mmad_json_path=args.mmad_json
        )

    report = engine.inspect_image(
        query_path=q_path,
        ref_path=r_path,
        question=args.question,
        options=cli_options,
        lang=args.lang,
        max_new_tokens=args.max_new_tokens,
        adaptive_margin=args.adaptive_margin,
        ref_labels=r_labels,
    )
    print(format_demo_report(report), flush=True)

    if args.save_vis is not None:
        vis_p = render_demo_card_image(report, args.save_vis)
        print(f"  [Saved Visual Card] -> {vis_p}", flush=True)
    if args.save_json is not None:
        out_j = Path(args.save_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [Saved JSON Report] -> {out_j}", flush=True)

    if args.interactive:
        run_interactive_loop(engine, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
