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
from datetime import datetime
import json
import glob
import math
import os
from pathlib import Path
import re
import shlex
import sys
import textwrap
import time
import unicodedata

try:
    import readline as _readline
except ImportError:
    _readline = None

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from PIL import Image, ImageDraw, ImageFont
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
PLATONIC_FLOWREG_CKPT = Path("runs/flowreg-v3/flow-L4-K24-FlowReg-Platonic-v5/best_direct")
DEFAULT_CASCADED_CKPT = Path("runs/flowreg-v3/flow-L4-K24-Cascaded-FlowGRPO-v2/best_direct")
PLATONIC_CASCADED_CKPT = Path("runs/flowreg-v3/flow-L4-K24-Cascaded-FlowGRPO-Platonic-v5-expC/best_rl_direct")
EXPC_5180_CASCADED_CKPT = Path("runs/flowreg-v3/flow-L4-K24-Cascaded-FlowGRPO-5180-expC/best_rl_direct")
LEGACY_CASCADED_CKPT = Path("runs/flowreg-v3/flow-L4-K24-Cascaded-FlowGRPO/best_direct")
DEFAULT_MMAD_IMAGES = Path("data/mmad")
DEFAULT_MMAD_JSON = Path("data/mmad/mmad.json")
DEFAULT_AUTO_SAVE_DIR = Path("runs/demo_out")

DEFAULT_OPEN_QUESTION = "참조 이미지와 비교하여 검사 이미지의 상태를 상세히 설명해 주세요."
DEFAULT_FILL_QUESTION = (
    "What is the vertical liquid fill height percentage (from 0% at the bottom inner glass rim "
    "to 100% at the top inner glass rim) inside the circular flowmeter sight-glass?"
)
DEFAULT_FLOWMETER_NOTE = (
    "Measurement rule: Measure the VERTICAL HEIGHT percentage along a linear 0%-to-100% vertical ruler "
    "spanning the inner circular glass window (0% = bottom inner glass rim, 100% = top inner glass rim; "
    "ignore the outer metallic bezel). "
    "Liquid fills from the bottom (0%) upward, and ONLY the pale greenish (olive-green) region is filled liquid "
    "(if the liquid meniscus is slightly tilted, read its midpoint vertical height). "
    "Exclude any white foam or bubbles floating on top—measure strictly at the top boundary of the pale green liquid below the foam. "
    "Any dark navy-tinted region darker than the pale green liquid is empty unfilled space, not liquid."
)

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
DEMO_OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_OPT_PREFIX_RE = re.compile(r"^\s*\(?([A-Za-z])\)?\s*[:.\-)]\s*(.+?)\s*$")
_DEMO_THINK_ANS_RE = re.compile(r"(?i)answer\s*[:\-]\s*\(?([A-Z])\)?(?:\b|$|[.)])")
_DEMO_DIRECT_ANS_RE = re.compile(r"^(?:(?i:answer)\s*:\s*)?\(?([A-Z])(?:\s*$|[.):])")
_PCT_RANGE_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%?\s*(?:~|-|–|to)\s*(-?\d+(?:\.\d+)?)\s*%", re.IGNORECASE)
_PCT_SINGLE_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")
_STEP_GRID_SHORTCUT_RE = re.compile(r"^(?:grid|step)?\s*(\d+)\s*%?\s*(?:step|단위|간격)?$", re.IGNORECASE)


def build_fill_step_options(step_pct: int = 5) -> dict:
    """Build uniform `0% .. 100%` MCQ options at `step_pct` increments (e.g. `5%` -> 21 options `A..U`)."""
    step = int(step_pct)
    if step <= 0 or 100 % step != 0:
        raise ValueError(f"fill-step must divide 100 evenly (e.g. 5, 10, 20, 25), got {step_pct}")
    levels = list(range(0, 101, step))
    if len(levels) > len(DEMO_OPTION_LETTERS):
        raise ValueError(
            f"fill-step={step}% requires {len(levels)} options, exceeding {len(DEMO_OPTION_LETTERS)} (A-Z; use step >= 4)"
        )
    out = {}
    for idx, pct in enumerate(levels):
        letter = DEMO_OPTION_LETTERS[idx]
        if pct == 0:
            out[letter] = "0% (empty)"
        elif pct == 100:
            out[letter] = "100% (completely full)"
        else:
            out[letter] = f"{pct}% filled"
    return out


def parse_option_pct_anchors(options: dict):
    """If all MCQ options represent percentage values/ranges, return `{letter: float_pct}`; else `None`."""
    if not options or len(options) < 2:
        return None
    anchors = {}
    for k_opt, raw_txt in options.items():
        txt = str(raw_txt or "")
        m_rng = _PCT_RANGE_RE.search(txt)
        if m_rng:
            anchors[k_opt] = 0.5 * (float(m_rng.group(1)) + float(m_rng.group(2)))
            continue
        m_sng = _PCT_SINGLE_RE.search(txt)
        if m_sng:
            anchors[k_opt] = float(m_sng.group(1))
            continue
        return None
    return anchors


def resolve_ground_truth_pct(gt_arg, query_path=None, is_pct_task=False):
    """Resolve explicit `--gt` percentage or infer from percentage-named files (`035_circle.jpg` -> `35.0`)."""
    if gt_arg is not None:
        s = str(gt_arg).strip()
        if not s or s.lower() in ("none", "null", "-", "off", "no"):
            return None
        m_num = re.search(r"-?\d+(?:\.\d+)?", s)
        if m_num:
            return round(float(m_num.group(0)), 2)
        return None

    if not is_pct_task or query_path is None:
        return None

    stem = Path(query_path).stem
    m_explicit = re.search(r"(?:^|[_\s-])(\d{1,3}(?:\.\d+)?)\s*(?:%|pct|percent)(?:$|[_\s-])", stem, re.IGNORECASE)
    if m_explicit:
        val = float(m_explicit.group(1))
        if 0.0 <= val <= 100.0:
            return round(val, 2)

    m_tagged = re.search(r"(?:liquid|fill|level|gt)[_-](\d{1,3}(?:\.\d+)?)(?:$|[_-])", stem, re.IGNORECASE)
    if m_tagged:
        val = float(m_tagged.group(1))
        if 0.0 <= val <= 100.0:
            return round(val, 2)

    for tok in re.split(r"[_\s.-]+", stem):
        if re.fullmatch(r"(?:0\d\d|100)", tok):
            val = float(int(tok))
            if 0.0 <= val <= 100.0:
                return round(val, 2)
    return None


def compute_numeric_option_expectation(options: dict, probs: dict):
    """If all MCQ options represent percentage values/ranges, compute continuous Soft-Bin Expectation & Top-2 Interpolation."""
    if not options or not probs or len(options) < 2:
        return None
    anchors = parse_option_pct_anchors(options)
    if anchors is None:
        return None

    total_p = sum(max(0.0, float(probs.get(k, 0.0))) for k in anchors)
    if total_p <= 1e-6:
        return None

    weights = {k: max(0.0, float(probs.get(k, 0.0))) / total_p for k in anchors}
    expected_pct = sum(weights[k] * anchors[k] for k in anchors)
    variance = sum(weights[k] * ((anchors[k] - expected_pct) ** 2) for k in anchors)
    std_pct = math.sqrt(max(0.0, variance))

    ranked = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
    if len(ranked) >= 2 and (ranked[0][1] + ranked[1][1]) > 1e-6:
        k1, w1 = ranked[0]
        k2, w2 = ranked[1]
        top2_interp_pct = (w1 * anchors[k1] + w2 * anchors[k2]) / (w1 + w2)
    else:
        top2_interp_pct = expected_pct

    return {
        "unit": "%",
        "anchors": {k: round(v, 2) for k, v in anchors.items()},
        "expected_pct": round(expected_pct, 2),
        "top2_interp_pct": round(top2_interp_pct, 2),
        "std_pct": round(std_pct, 2),
    }


def _parse_demo_direct_prediction(raw_tok: str, options: dict) -> str:
    pred, _ = parse_prediction(raw_tok, options)
    if pred:
        return pred
    m = _DEMO_DIRECT_ANS_RE.match(str(raw_tok or "").strip())
    return m.group(1).upper() if (m and m.group(1).upper() in options) else ""


def _parse_demo_thinking_prediction(raw_text: str, options: dict):
    pred, cleaned = parse_thinking_prediction(raw_text, options)
    if pred:
        return pred, cleaned
    after_think = cleaned.split("</think>")[-1].strip() if "</think>" in cleaned else cleaned
    matches = _DEMO_THINK_ANS_RE.findall(after_think)
    if matches and matches[-1].upper() in options:
        return matches[-1].upper(), cleaned
    d_pred = _parse_demo_direct_prediction(after_think, options)
    if d_pred:
        return d_pred, cleaned
    last_line = after_think.splitlines()[-1].strip() if after_think else ""
    m_end = re.search(r"\b([A-Z])\.?$", last_line)
    if m_end and m_end.group(1) in options:
        return m_end.group(1), cleaned
    return "", cleaned


def parse_cli_options(raw_options):
    """Parse CLI `--options` list or JSON dict into ordered `{'A': ..., 'B': ...}` (up to 26 choices A-Z)."""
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

    letters = DEMO_OPTION_LETTERS
    out = {}
    for idx, item in enumerate(items):
        m = _OPT_PREFIX_RE.match(item)
        if m:
            out[m.group(1).upper()] = m.group(2).strip()
        else:
            if idx >= len(letters):
                raise ValueError(f"At most {len(letters)} options (A-Z) supported; got {len(items)}")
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
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    if not s or s.lower() in ("none", "null", "-"):
        return None
    p = Path(os.path.expanduser(s))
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
        for tag in ("best_rl_direct", "best_direct", "best_rl", "best", "final", "best_rl_think", "best_think", "stage_3_end", "stage_2_end", "stage_1_end"):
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
    first_chat_content = None
    for idx_sp, sp in enumerate(specs):
        chat = build_student_chat(
            query_path=query_path,
            ref_path=eff_ref_arg,
            question=sp["question"],
            options=sp.get("options"),
            thinking=bool(sp.get("thinking", False)),
            ref_labels=ref_labels,
        )
        if idx_sp == 0 and chat and isinstance(chat[0], dict):
            first_chat_content = list(chat[0].get("content") or [])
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

    sent_blocks = []
    for blk in (first_chat_content or []):
        if blk.get("type") == "image":
            sent_blocks.append(f"<IMAGE: {Path(str(blk.get('image', ''))).name}>")
        elif blk.get("type") == "text":
            sent_blocks.append(str(blk.get("text", "")).strip())
    sent_prompt_full = "\n".join(b for b in sent_blocks if b)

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
        "sent_prompt_blocks": sent_blocks,
        "sent_prompt_text": sent_prompt_full,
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


def format_param_count(num_params: int) -> str:
    n = int(num_params)
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


def count_slot_parameters(base_model, slot: ModelSlot) -> dict:
    """Count active backbone, FlowReg, and Upper-LoRA parameters for `slot`."""
    base_params = 0
    all_lora_params = 0
    named_lora_params = 0
    tag = f".{slot.adapter_name}." if slot.adapter_name else None
    for name, p in base_model.named_parameters():
        numel = int(p.numel())
        if "lora_" in name:
            all_lora_params += numel
            if tag and tag in name:
                named_lora_params += numel
        else:
            base_params += numel

    if slot.adapter_name is not None:
        lora_params = named_lora_params if named_lora_params > 0 else all_lora_params
    else:
        lora_params = 0

    flow_params = (
        int(sum(int(p.numel()) for p in slot.flowreg_module.parameters()))
        if slot.flowreg_module is not None
        else 0
    )
    added = flow_params + lora_params
    total = base_params + added
    added_pct = (100.0 * float(added) / float(max(1, total))) if total > 0 else 0.0
    params_str = (
        f"{format_param_count(total)} (+{format_param_count(added)}, {added_pct:.2f}%)"
        if added > 0
        else f"{format_param_count(total)} (base frozen)"
    )
    return {
        "params_base": int(base_params),
        "params_flow": int(flow_params),
        "params_lora": int(lora_params),
        "params_added": int(added),
        "params_total": int(total),
        "params_added_pct": round(added_pct, 3),
        "params_str": params_str,
    }


def _infer_arch_dims(base_model):
    """Extract ViT & LLM dimensions dynamically from real Qwen3-VL or mock test backbones."""
    cfg = getattr(base_model, "config", None)
    tcfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    vcfg = getattr(cfg, "vision_config", None) if cfg is not None else None

    hidden_size = int(getattr(tcfg, "hidden_size", 0) or 0)
    if hidden_size <= 0 and hasattr(base_model, "get_input_embeddings"):
        emb = base_model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            hidden_size = int(emb.weight.shape[1])
    if hidden_size <= 0:
        hidden_size = 4096

    vocab_size = int(getattr(tcfg, "vocab_size", 0) or 0)
    if vocab_size <= 0 and hasattr(base_model, "get_input_embeddings"):
        emb = base_model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            vocab_size = int(emb.weight.shape[0])
    if vocab_size <= 0:
        vocab_size = 151936

    num_layers = int(getattr(tcfg, "num_hidden_layers", 0) or 0)
    if num_layers <= 0 and hasattr(base_model, "decoder_layers"):
        num_layers = len(base_model.decoder_layers)
    if num_layers <= 0:
        num_layers = 36

    num_heads = int(getattr(tcfg, "num_attention_heads", 0) or 32)
    num_kv_heads = int(getattr(tcfg, "num_key_value_heads", 0) or min(8, num_heads))
    head_dim = int(getattr(tcfg, "head_dim", 0) or max(1, hidden_size // max(1, num_heads)))
    inter_size = int(getattr(tcfg, "intermediate_size", 0) or (3 * hidden_size))

    vit_depth = int(getattr(vcfg, "depth", 32) if vcfg is not None else (32 if hidden_size >= 1024 else 2))
    vit_dim = int(getattr(vcfg, "hidden_size", 1152) if vcfg is not None else min(1152, hidden_size * 2))
    vit_inter = int(getattr(vcfg, "intermediate_size", 4304) if vcfg is not None else (vit_dim * 4))
    merge_sz = int(getattr(vcfg, "spatial_merge_size", 2) if vcfg is not None else 2)

    return {
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "inter_size": inter_size,
        "vit_depth": vit_depth,
        "vit_dim": vit_dim,
        "vit_inter": vit_inter,
        "merge_sz": merge_sz,
        "image_token_id": int(getattr(cfg, "image_token_id", 151655) or 151655),
        "vision_end_id": int(getattr(cfg, "vision_end_token_id", 151653) or 151653),
    }


def estimate_call_gflops(
    base_model,
    slot: ModelSlot,
    inputs_dict,
    generated_tokens: int = 1,
    include_vision: bool = True,
    stop_at_l4: bool = False,
    logits_kept: int = 1,
) -> dict:
    """Analytical input-aware forward FLOPs (`GFLOPs = FLOPs / 1e9`, `1 MAC = 2 FLOPs`)."""
    arch = _infer_arch_dims(base_model)
    ids = inputs_dict["input_ids"]
    seq_len = int(ids.shape[1])
    img_tok_id = arch["image_token_id"]
    ve_id = arch["vision_end_id"]

    ids_1d = ids[0].tolist()
    ve_indices = [i for i, t in enumerate(ids_1d) if t == ve_id]
    if len(ve_indices) >= 2:
        last_prev_ve = ve_indices[-2]
        n_ref_tok = sum(1 for t in ids_1d[: last_prev_ve + 1] if t == img_tok_id)
        n_qry_tok = sum(1 for t in ids_1d[last_prev_ve + 1 :] if t == img_tok_id)
    else:
        n_ref_tok = 0
        n_qry_tok = sum(1 for t in ids_1d if t == img_tok_id)
    n_vis_tok = n_ref_tok + n_qry_tok

    # 1. Frozen ViT FLOPs
    vision_flops = 0.0
    if include_vision and n_vis_tok > 0:
        grid_thw = inputs_dict.get("image_grid_thw")
        if torch.is_tensor(grid_thw) and grid_thw.ndim == 2 and grid_thw.shape[1] == 3:
            raw_patches = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item())
        else:
            raw_patches = n_vis_tok * (arch["merge_sz"] ** 2)
        dv = float(arch["vit_dim"])
        dv_ff = float(arch["vit_inter"])
        lv = float(arch["vit_depth"])
        # Linear QKV + Out + MLP + windowed/full attention (avg window ~64..full)
        attn_win = min(float(max(1, raw_patches)), 256.0)
        per_vit_layer = 2.0 * raw_patches * (4.0 * dv * dv + 2.0 * dv * dv_ff) + 4.0 * raw_patches * attn_win * dv
        merger_flops = 2.0 * n_vis_tok * ((arch["merge_sz"] ** 2) * dv * arch["hidden_size"] + arch["hidden_size"] ** 2)
        vision_flops = lv * per_vit_layer + merger_flops

    # 2. FlowReg (L0 BiSNR+Mass + L4 4-Step ODE) FLOPs
    flow_flops = 0.0
    k_reg = 0
    if slot.flowreg_module is not None:
        fcfg = slot.flowreg_module.config
        k_reg = int(fcfg.get("num_registers", 24))
        df = float(fcfg.get("flow_dim", 1024))
        n_blk = int(fcfg.get("num_blocks", 4))
        s_ode = int(fcfg.get("ode_steps", 4))
        d_llm = float(arch["hidden_size"])
        n_txt = max(1, seq_len - n_vis_tok)

        if bool(fcfg.get("use_l0_comparison")) and n_ref_tok > 0 and n_qry_tok > 0:
            dc = min(512.0, max(64.0, df / 2.0))
            # Q, K, V projections + bidirectional cross-attention + SiLU fuse + out_proj
            l0_proj = 2.0 * (n_ref_tok + n_qry_tok) * (3.0 * d_llm * dc + 2.0 * dc * dc + dc * df)
            l0_attn = 2.0 * (4.0 * float(n_qry_tok) * float(n_ref_tok) * dc)
            flow_flops += l0_proj + l0_attn

        # Pre-projection of visual & prompt context once + S ODE evaluations of n_blk AdaLN-Zero blocks
        pre_proj = 2.0 * n_vis_tok * (d_llm * df) + 2.0 * n_txt * (d_llm * df)
        topk = int(fcfg.get("saliency_topk", 64) or 0)
        eff_vis_keys = (0.5 * n_vis_tok + 0.5 * min(n_vis_tok, topk)) if topk > 0 else float(n_vis_tok)
        per_ada_blk = (
            2.0 * k_reg * (4.0 * df * df + 2.0 * df * df + 2.0 * df * df + 2.0 * df * (2.5 * df))
            + 4.0 * (k_reg * k_reg + k_reg * n_txt + k_reg * eff_vis_keys) * df
            + 2.0 * df * (12.0 * df)
        )
        ode_step_flops = 2.0 * k_reg * (d_llm * df + df * d_llm) + n_blk * per_ada_blk
        flow_flops += pre_proj + s_ode * ode_step_flops

    # 3. LLM Decoder FLOPs (Prefill + Cached Autoregressive Decode)
    d = float(arch["hidden_size"])
    d_attn = float(arch["num_heads"] * arch["head_dim"])
    d_kv = float(arch["num_kv_heads"] * arch["head_dim"])
    d_ff = float(arch["inter_size"])
    n_layers_active = min(5, arch["num_layers"]) if stop_at_l4 else arch["num_layers"]
    l_pre = seq_len + k_reg

    per_tok_layer_lin = 2.0 * (d * (d_attn + 2.0 * d_kv + d_attn) + 3.0 * d * d_ff)
    if slot.adapter_name is not None:
        # Upper-LoRA r=16 across q,k,v,o on layers 5..N-1
        per_tok_layer_lin += 2.0 * 4.0 * (2.0 * d * 16.0)

    prefill_flops = (
        float(n_layers_active) * (l_pre * per_tok_layer_lin + 2.0 * (l_pre ** 2) * d_attn)
        + (0.0 if stop_at_l4 else 2.0 * float(max(1, logits_kept)) * d * float(arch["vocab_size"]))
    )

    decode_steps = 0 if stop_at_l4 else max(0, int(generated_tokens) - 1)
    decode_flops = 0.0
    if decode_steps > 0:
        avg_ctx = float(l_pre) + 0.5 * float(decode_steps)
        per_dec_tok = (
            float(arch["num_layers"]) * (per_tok_layer_lin + 4.0 * avg_ctx * d_attn)
            + 2.0 * d * float(arch["vocab_size"])
        )
        decode_flops = float(decode_steps) * per_dec_tok

    llm_flops = prefill_flops + decode_flops
    total_flops = vision_flops + flow_flops + llm_flops
    return {
        "total_gflops": total_flops / 1e9,
        "vision_gflops": vision_flops / 1e9,
        "flow_gflops": flow_flops / 1e9,
        "llm_gflops": llm_flops / 1e9,
    }


def _sync_and_reset_cuda_peak(device):
    if device is not None and getattr(device, "type", "cpu") == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _sync_and_read_cuda_vram_gb(device) -> dict:
    if device is not None and getattr(device, "type", "cpu") == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        scale = float(1024 ** 3)
        return {
            "vram_alloc_gb": round(float(torch.cuda.memory_allocated(device)) / scale, 2),
            "vram_peak_gb": round(float(torch.cuda.max_memory_allocated(device)) / scale, 2),
            "vram_reserved_gb": round(float(torch.cuda.memory_reserved(device)) / scale, 2),
        }
    return {"vram_alloc_gb": 0.0, "vram_peak_gb": 0.0, "vram_reserved_gb": 0.0}


def resolve_dated_run_dir(base_dir=DEFAULT_AUTO_SAVE_DIR, run_tag=None, min_index=2, now_dt=None) -> Path:
    """Resolve `runs/demo_out/YYMMDD_0xx` run folder (e.g. `261230_002`, auto-incrementing when `'auto'`)."""
    root = Path(base_dir) if base_dir is not None else Path(DEFAULT_AUTO_SAVE_DIR)
    dt = now_dt if isinstance(now_dt, datetime) else datetime.now()
    yymmdd = dt.strftime("%y%m%d")
    if run_tag and str(run_tag).strip().lower() not in ("auto", "next", "new"):
        tag_s = str(run_tag).strip()
        if re.fullmatch(r"\d{1,4}", tag_s):
            return root / f"{yymmdd}_{int(tag_s):03d}"
        return root / tag_s
    idx = max(1, int(min_index))
    while (root / f"{yymmdd}_{idx:03d}").exists():
        idx += 1
    return root / f"{yymmdd}_{idx:03d}"


def build_timestamped_vis_path(save_target=DEFAULT_AUTO_SAVE_DIR, prefix="demo", now_dt=None) -> Path:
    """Build a `.png` output path (`YYMMDD_0xx/<name>.png` or timestamped `<stem>_YYYYMMDD_HHMMSS_mmm.png`)."""
    dt = now_dt if isinstance(now_dt, datetime) else datetime.now()
    ts = f"{dt.strftime('%Y%m%d_%H%M%S')}_{dt.microsecond // 1000:03d}"

    target = Path(save_target) if save_target is not None else Path(DEFAULT_AUTO_SAVE_DIR)
    if target.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        base_dir = target.parent
        stem = target.stem
        ext = target.suffix
        base_dir.mkdir(parents=True, exist_ok=True)
        # Keep clean exact filename inside numbered run folders (`261230_002/oneshot_10pct_ref100_q050.png`) unless it already exists
        if re.fullmatch(r"\d{6}_\d{3,4}", base_dir.name) and not target.exists():
            return target
        cand = base_dir / f"{stem}_{ts}{ext}"
    else:
        base_dir = target
        stem = str(prefix or "demo").strip() or "demo"
        ext = ".png"
        base_dir.mkdir(parents=True, exist_ok=True)
        cand = base_dir / f"{stem}_{ts}{ext}"

    if not cand.exists():
        return cand
    idx = 2
    while True:
        alt = base_dir / f"{stem}_{ts}_{idx}{ext}"
        if not alt.exists():
            return alt
        idx += 1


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
        self.letter_ids = resolve_option_letter_ids(processor.tokenizer, letters=tuple(DEMO_OPTION_LETTERS))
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
        # Always keep a zero-overhead Baseline slot descriptor ready so `--interactive` can toggle
        # `include-baseline` ON/OFF anytime without reloading the 8B backbone in GPU VRAM.
        existing_base = next((s for s in self.slots if s.key == "baseline"), None)
        self.baseline_slot = existing_base or ModelSlot("baseline", "Qwen3-VL-8B (Baseline)", None, None, None, "pretrained")
        self._param_cache = {}

    def _slot_param_info(self, slot: ModelSlot) -> dict:
        if slot.key not in self._param_cache:
            self._param_cache[slot.key] = count_slot_parameters(self.base_model, slot)
        return self._param_cache[slot.key]

    def get_active_slots(self, include_baseline=None):
        """Return active slots, allowing dynamic zero-reload `include_baseline` toggling."""
        if include_baseline is None:
            return list(self.slots)
        non_base = [s for s in self.slots if s.key != "baseline"]
        if bool(include_baseline):
            return [self.baseline_slot] + non_base
        return non_base if non_base else [self.baseline_slot]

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
        if (
            not strict_ckpts
            and flowreg_ckpt is not None
            and str(flowreg_ckpt) == str(DEFAULT_FLOWREG_CKPT)
        ):
            plat_f_dir, plat_f_note = resolve_flowreg_checkpoint(PLATONIC_FLOWREG_CKPT)
            if plat_f_dir is not None:
                flow_dir, flow_note = plat_f_dir, plat_f_note
            else:
                flow_dir, flow_note = resolve_flowreg_checkpoint(flowreg_ckpt)
        else:
            flow_dir, flow_note = resolve_flowreg_checkpoint(flowreg_ckpt)

        if (
            not strict_ckpts
            and cascaded_ckpt is not None
            and str(cascaded_ckpt) == str(DEFAULT_CASCADED_CKPT)
        ):
            casc_dir, casc_note = None, "missing"
            for cand_c in (PLATONIC_CASCADED_CKPT, DEFAULT_CASCADED_CKPT, EXPC_5180_CASCADED_CKPT, LEGACY_CASCADED_CKPT):
                c_d, c_n = resolve_flowreg_checkpoint(cand_c)
                if c_d is not None:
                    casc_dir, casc_note = c_d, c_n
                    break
        else:
            casc_dir, casc_note = resolve_flowreg_checkpoint(cascaded_ckpt)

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
    def predict_mcq_direct(self, slot: ModelSlot, inputs_cpu, options, include_vision_flops=True):
        """1-Token Direct inference returning prediction, exact option probabilities, transport_norm, L0 peak, and telemetry."""
        inp_gpu = self._to_device(inputs_cpu)
        _sync_and_reset_cuda_peak(self.device)
        t0 = time.perf_counter()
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
        vram = _sync_and_read_cuda_vram_gb(self.device)
        ms = (time.perf_counter() - t0) * 1000.0
        flops = estimate_call_gflops(
            self.base_model, slot, inp_gpu, generated_tokens=1, include_vision=include_vision_flops, logits_kept=1
        )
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
            pred = _parse_demo_direct_prediction(raw_tok, options)
            top1 = 0.0
            margin = 0.0
        return {
            "pred": pred,
            "pred_text": options.get(pred, ""),
            "confidence": round(top1, 4),
            "margin": round(margin, 4),
            "probs": {k: round(v, 4) for k, v in probs.items()},
            "transport_norm": round(tnorm, 4) if tnorm is not None else None,
            "l0_peak_ratio": round(l0_peak, 3) if l0_peak is not None else None,
            "latency_ms": round(ms, 1),
            "generated_tokens": 1,
            "gflops": round(flops["total_gflops"], 6),
            "flow_gflops": round(flops["flow_gflops"], 6),
            **vram,
        }

    @torch.inference_mode()
    def predict_mcq_thinking(self, slot: ModelSlot, inputs_cpu, options, query_size=None, max_new_tokens=128, include_vision_flops=True):
        """Grounded `<think>...</think>\\nAnswer: X` inference + normalized/pixel bounding box extraction & telemetry."""
        inp_gpu = self._to_device(inputs_cpu)
        prompt_len = int(inp_gpu["input_ids"].shape[1])
        _sync_and_reset_cuda_peak(self.device)
        t0 = time.perf_counter()
        with self._activate_slot(slot) as active_model:
            gen_out = active_model.generate(
                **inp_gpu,
                do_sample=False,
                num_beams=1,
                max_new_tokens=int(max_new_tokens),
                pad_token_id=self.pad_token_id,
            )
        vram = _sync_and_read_cuda_vram_gb(self.device)
        ms = (time.perf_counter() - t0) * 1000.0
        seqs = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
        gen_ids = seqs[0, prompt_len:]
        n_gen = max(1, int(gen_ids.numel()))
        flops = estimate_call_gflops(
            self.base_model, slot, inp_gpu, generated_tokens=n_gen, include_vision=include_vision_flops, logits_kept=1
        )
        raw_text = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        pred, cleaned = _parse_demo_thinking_prediction(raw_text, options)
        box_info = extract_boxes_from_text(cleaned, image_size=query_size)
        rationale = cleaned.split("</think>", 1)[0].replace("<think>", "").strip() if "</think>" in cleaned else cleaned
        return {
            "pred": pred,
            "pred_text": options.get(pred, ""),
            "rationale": rationale,
            "raw_output": cleaned,
            "spatial_commitment": box_info["commitment"],
            "boxes_norm_1000": box_info["boxes_norm_1000"],
            "boxes_px": box_info["boxes_px"],
            "latency_ms": round(ms, 1),
            "generated_tokens": n_gen,
            "gflops": round(flops["total_gflops"], 6),
            "flow_gflops": round(flops["flow_gflops"], 6),
            **vram,
        }

    @torch.inference_mode()
    def generate_freeform(
        self,
        slot: ModelSlot,
        inputs_cpu,
        max_new_tokens=160,
        probe_flow_stats=False,
        use_clean_multilingual_head=False,
        include_vision_flops=True,
    ):
        """Open-ended visual inspection response generation (plus Layer-0/4 latent flow & hardware telemetry)."""
        inp_gpu = self._to_device(inputs_cpu)
        prompt_len = int(inp_gpu["input_ids"].shape[1])
        tnorm = None
        l0_peak = None
        probe_gflops = 0.0
        probe_flow_gflops = 0.0
        _sync_and_reset_cuda_peak(self.device)
        t0 = time.perf_counter()
        if use_clean_multilingual_head:
            eff_slot = self.baseline_slot
            with _disable_adapter_ctx(self.base_model):
                gen_out = self.base_model.generate(
                    **inp_gpu,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=int(max_new_tokens),
                    pad_token_id=self.pad_token_id,
                )
        else:
            eff_slot = slot
            with self._activate_slot(slot) as active_model:
                if probe_flow_stats and isinstance(active_model, FlowRegWrapper):
                    _, ctx_p, _ = active_model.forward_with_registers(
                        inp_gpu, stop_at_l4=True, use_cache=False
                    )
                    tnorm = float(ctx_p.get("transport_norm", 0.0))
                    l0_peaks = compute_l0_spatial_peak_ratios(ctx_p)
                    l0_peak = float(l0_peaks[0].item()) if (torch.is_tensor(l0_peaks) and l0_peaks.numel() > 0) else None
                    pf = estimate_call_gflops(
                        self.base_model, slot, inp_gpu, generated_tokens=1, include_vision=True, stop_at_l4=True
                    )
                    probe_gflops = pf["total_gflops"]
                    probe_flow_gflops = pf["flow_gflops"]
                gen_out = active_model.generate(
                    **inp_gpu,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=int(max_new_tokens),
                    pad_token_id=self.pad_token_id,
                )
        vram = _sync_and_read_cuda_vram_gb(self.device)
        ms = (time.perf_counter() - t0) * 1000.0
        seqs = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
        gen_ids = seqs[0, prompt_len:]
        n_gen = max(1, int(gen_ids.numel()))
        flops = estimate_call_gflops(
            self.base_model, eff_slot, inp_gpu, generated_tokens=n_gen, include_vision=include_vision_flops, logits_kept=1
        )
        text = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return {
            "response": text,
            "transport_norm": round(tnorm, 4) if tnorm is not None else None,
            "l0_peak_ratio": round(l0_peak, 3) if l0_peak is not None else None,
            "latency_ms": round(ms, 1),
            "generated_tokens": n_gen,
            "gflops": round(flops["total_gflops"] + probe_gflops, 6),
            "flow_gflops": round(flops["flow_gflops"] + probe_flow_gflops, 6),
            **vram,
        }

    def _aggregate_slot_telemetry(self, slot: ModelSlot, call_records: list) -> dict:
        pinfo = self._slot_param_info(slot)
        total_ms = max(0.1, sum(float(r.get("latency_ms", 0.0)) for r in call_records if r))
        total_gf = sum(float(r.get("gflops", 0.0)) for r in call_records if r)
        flow_gf = sum(float(r.get("flow_gflops", 0.0)) for r in call_records if r)
        total_tok = sum(int(r.get("generated_tokens", 0)) for r in call_records if r)
        peak_vram = max((float(r.get("vram_peak_gb", 0.0)) for r in call_records if r), default=0.0)
        alloc_vram = max((float(r.get("vram_alloc_gb", 0.0)) for r in call_records if r), default=0.0)
        res_vram = max((float(r.get("vram_reserved_gb", 0.0)) for r in call_records if r), default=0.0)

        primary_ms = float(call_records[0].get("latency_ms", total_ms)) if call_records else total_ms
        primary_gf = float(call_records[0].get("gflops", total_gf)) if call_records else total_gf
        fps_total = 1000.0 / max(1e-3, total_ms)
        fps_primary = 1000.0 / max(1e-3, primary_ms)
        tok_per_s = 1000.0 * float(max(1, total_tok)) / max(1e-3, total_ms)
        return {
            **pinfo,
            "gflops": round(total_gf, 6),
            "tflops": round(total_gf / 1000.0, 6),
            "primary_gflops": round(primary_gf, 6),
            "flow_gflops": round(flow_gf, 6),
            "vram_alloc_gb": round(alloc_vram, 2),
            "vram_peak_gb": round(peak_vram, 2),
            "vram_reserved_gb": round(res_vram, 2),
            "latency_ms": round(total_ms, 1),
            "primary_latency_ms": round(primary_ms, 1),
            "fps": round(fps_total, 2),
            "primary_fps": round(fps_primary, 2),
            "generated_tokens": int(total_tok),
            "tokens_per_sec": round(tok_per_s, 1),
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
        include_baseline=None,
        gt=None,
        mcq_thinking=None,
        ref_note=None,
    ):
        """Run end-to-end demo across active slots (`FlowReg`, `Cascaded-FlowGRPO`, optional `Baseline`)."""
        has_ref = bool(ref_path) if isinstance(ref_path, (list, tuple)) else (ref_path is not None)
        note_clean = str(ref_note).strip() if (ref_note is not None and str(ref_note).strip()) else ""
        display_ref_labels = list(ref_labels) if isinstance(ref_labels, (list, tuple)) else ([str(ref_labels)] if ref_labels else None)
        prompt_ref_labels = display_ref_labels
        if has_ref and note_clean:
            n_refs = len(ref_path) if isinstance(ref_path, (list, tuple)) else 1
            base_lbls = list(display_ref_labels) if display_ref_labels else [""] * n_refs
            while len(base_lbls) < n_refs:
                base_lbls.append("")
            prompt_ref_labels = [
                (f"{lb}; {note_clean}" if lb else note_clean)
                for lb in base_lbls
            ]

        pct_anchors = parse_option_pct_anchors(options) if options is not None else None
        is_pct_mcq = pct_anchors is not None
        run_mcq_think = bool(mcq_thinking) if mcq_thinking is not None else (not is_pct_mcq)

        if question is None and options is None:
            mode = "auto_suite"
            specs = [
                {"tag": "ad_direct", "question": DEFAULT_AD_QUESTION, "options": DEFAULT_AD_OPTIONS, "thinking": False},
                {"tag": "ad_think", "question": DEFAULT_AD_QUESTION, "options": DEFAULT_AD_OPTIONS, "thinking": True},
                {"tag": "dl_direct", "question": DEFAULT_DL_QUESTION, "options": DEFAULT_DL_OPTIONS, "thinking": False},
            ]
        elif options is not None:
            mode = "custom_mcq"
            q_base = str(question or DEFAULT_AD_QUESTION).strip()
            q_str = f"Domain rule: {note_clean}\n{q_base}" if note_clean else q_base
            specs = [{"tag": "mcq_direct", "question": q_str, "options": options, "thinking": False}]
            if run_mcq_think:
                specs.append({"tag": "mcq_think", "question": q_str, "options": options, "thinking": True})
        else:
            mode = "custom_open"
            q_base = str(question).strip()
            q_str = f"Domain rule: {note_clean}\n{q_base}" if note_clean else q_base
            specs = [
                {"tag": "open_custom", "question": q_str, "options": None, "thinking": False},
            ]

        t_prep0 = time.perf_counter()
        bundle = prepare_image_prompt_bundle(
            self.processor, query_path, ref_path, specs, ref_labels=prompt_ref_labels
        )
        if display_ref_labels is not None:
            bundle["ref_labels"] = [str(x) for x in display_ref_labels]
        elif has_ref and note_clean:
            bundle["ref_labels"] = [_truncate_display(note_clean, 44)] * len(bundle["ref_paths"])
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0
        q_size = bundle["query_size"]
        inp_list = bundle["inputs_list"]
        gt_pct = resolve_ground_truth_pct(gt, query_path=query_path, is_pct_task=(is_pct_mcq or mode == "custom_open"))

        active_slots = self.get_active_slots(include_baseline=include_baseline)
        results_by_model = {}
        for slot in active_slots:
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
                calls = [ad_dir, ad_th] + ([dl_dir] if dl_dir is not None else []) + [open_res]
                telem = self._aggregate_slot_telemetry(slot, calls)
                results_by_model[slot.key] = {
                    "label": slot.label,
                    "ckpt_dir": str(slot.ckpt_dir) if slot.ckpt_dir else None,
                    "status": slot.status,
                    "verdict": "DEFECTIVE (불량)" if is_defective else "NORMAL (정상)",
                    "is_defective": is_defective,
                    "route": route_note,
                    "ad_options": dict(DEFAULT_AD_OPTIONS),
                    "dl_options": dict(DEFAULT_DL_OPTIONS),
                    "ad_direct": ad_dir,
                    "ad_thinking": ad_th,
                    "dl_direct": dl_dir,
                    "open_diagnosis": open_res["response"],
                    "open_latency_ms": open_res["latency_ms"],
                    "telemetry": telem,
                }
            elif mode == "custom_mcq":
                m_dir = self.predict_mcq_direct(slot, inp_list[0], options)
                if run_mcq_think and len(inp_list) > 1:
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
                    telem = self._aggregate_slot_telemetry(slot, [m_dir, m_th])
                else:
                    m_th = None
                    final_p = m_dir["pred"]
                    route_note = "1-Token Direct"
                    telem = self._aggregate_slot_telemetry(slot, [m_dir])
                telem["e2e_latency_ms"] = round(prep_ms + float(telem["latency_ms"]), 1)
                cont_est = compute_numeric_option_expectation(options, m_dir["probs"])
                pred_pct = round(float(pct_anchors[final_p]), 2) if (is_pct_mcq and final_p in pct_anchors) else None
                interp_pct = float(cont_est["expected_pct"]) if isinstance(cont_est, dict) else None
                gt_metrics = None
                if gt_pct is not None and pred_pct is not None:
                    s_err = round(pred_pct - gt_pct, 2)
                    i_err = round(interp_pct - gt_pct, 2) if interp_pct is not None else None
                    gt_metrics = {
                        "gt_pct": gt_pct,
                        "pred_pct": pred_pct,
                        "interp_pct": round(interp_pct, 2) if interp_pct is not None else None,
                        "signed_error_pct": s_err,
                        "abs_error_pct": round(abs(s_err), 2),
                        "interp_signed_error_pct": i_err,
                        "interp_abs_error_pct": round(abs(i_err), 2) if i_err is not None else None,
                    }
                results_by_model[slot.key] = {
                    "label": slot.label,
                    "ckpt_dir": str(slot.ckpt_dir) if slot.ckpt_dir else None,
                    "status": slot.status,
                    "question": specs[0]["question"],
                    "options": dict(options),
                    "final_pred": final_p,
                    "final_text": options.get(final_p, ""),
                    "pred_pct": pred_pct,
                    "gt_metrics": gt_metrics,
                    "continuous_estimate": cont_est,
                    "route": route_note,
                    "direct": m_dir,
                    "thinking": m_th,
                    "telemetry": telem,
                }
            else:
                op = self.generate_freeform(
                    slot, inp_list[0], max_new_tokens=max_new_tokens, probe_flow_stats=True
                )
                box_info = extract_boxes_from_text(op["response"], image_size=q_size)
                telem = self._aggregate_slot_telemetry(slot, [op])
                telem["e2e_latency_ms"] = round(prep_ms + float(telem["latency_ms"]), 1)
                m_pct = _PCT_SINGLE_RE.search(op["response"] or "")
                pred_pct = round(float(m_pct.group(1)), 2) if m_pct else None
                gt_metrics = None
                if gt_pct is not None and pred_pct is not None:
                    s_err = round(pred_pct - gt_pct, 2)
                    gt_metrics = {
                        "gt_pct": gt_pct,
                        "pred_pct": pred_pct,
                        "interp_pct": None,
                        "signed_error_pct": s_err,
                        "abs_error_pct": round(abs(s_err), 2),
                        "interp_signed_error_pct": None,
                        "interp_abs_error_pct": None,
                    }
                results_by_model[slot.key] = {
                    "label": slot.label,
                    "ckpt_dir": str(slot.ckpt_dir) if slot.ckpt_dir else None,
                    "status": slot.status,
                    "question": specs[0]["question"],
                    "response": op["response"],
                    "pred_pct": pred_pct,
                    "gt_metrics": gt_metrics,
                    "transport_norm": op["transport_norm"],
                    "l0_peak_ratio": op["l0_peak_ratio"],
                    "boxes_norm_1000": box_info["boxes_norm_1000"],
                    "boxes_px": box_info["boxes_px"],
                    "latency_ms": op["latency_ms"],
                    "telemetry": telem,
                }

        for m_val in results_by_model.values():
            if "telemetry" in m_val and "e2e_latency_ms" not in m_val["telemetry"]:
                m_val["telemetry"]["e2e_latency_ms"] = round(prep_ms + float(m_val["telemetry"].get("latency_ms", 0.0)), 1)

        return {
            "mode": mode,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "prep_latency_ms": round(prep_ms, 1),
            "gt_pct": gt_pct,
            "ref_note": note_clean or None,
            "sent_prompt_blocks": bundle.get("sent_prompt_blocks") or [],
            "sent_prompt_text": bundle.get("sent_prompt_text") or "",
            "query_path": bundle["query_path"],
            "ref_path": bundle["ref_path"],
            "ref_paths": bundle["ref_paths"],
            "ref_labels": bundle["ref_labels"],
            "has_reference": bundle["has_reference"],
            "query_size": list(bundle["query_size"]),
            "ref_size": list(bundle["ref_size"]) if bundle["ref_size"] else None,
            "ref_sizes": bundle["ref_sizes"],
            "question": specs[0]["question"] if mode != "auto_suite" else None,
            "options": dict(options) if (mode == "custom_mcq" and options) else None,
            "models": results_by_model,
        }


DEFAULT_MCQ_QUESTION = "참조 이미지와 비교할 때 검사 이미지의 상태에 가장 부합하는 항목은 무엇입니까?"
DEFAULT_MCQ_OPTIONS = {
    "A": "Normal / 기준 상태와 동일",
    "B": "Abnormal / 기준 대비 변화 또는 불량 존재",
}
_INLINE_OPT_SPLIT_RE = re.compile(r"(?:^|\s+)(?=\(?[A-Za-z]\)?\s*[:.\-)])")


def format_options_inline(options: dict) -> str:
    if not options:
        return "(none)"
    return "  |  ".join(f"[{k}] {v}" for k, v in options.items())


def parse_flexible_options_text(raw_text: str) -> dict:
    """Terminal-friendly option parser supporting `5%` step shortcut, comma, pipe, semicolon, inline `A: ... B: ...`, shlex, or JSON."""
    s = str(raw_text or "").strip()
    if not s:
        raise ValueError("Empty options input.")
    m_step = _STEP_GRID_SHORTCUT_RE.match(s)
    if m_step:
        return build_fill_step_options(int(m_step.group(1)))
    if s.startswith("{"):
        return parse_cli_options([s])

    for sep in ("|", ";", ","):
        if sep in s:
            chunks = [c.strip().strip("'\"") for c in s.split(sep) if c.strip().strip("'\"")]
            if len(chunks) >= 2:
                return parse_cli_options(chunks)

    inline_parts = [p.strip().strip("'\"") for p in _INLINE_OPT_SPLIT_RE.split(s) if p and p.strip().strip("'\"")]
    if len(inline_parts) >= 2 and all(_OPT_PREFIX_RE.match(p) for p in inline_parts):
        return parse_cli_options(inline_parts)

    try:
        toks = shlex.split(s)
    except ValueError:
        toks = [t for t in s.split() if t]
    return parse_cli_options(toks)


def apply_options_edit(current_options: dict, raw_input: str) -> dict:
    """Apply replace, incremental add (`+ ...`), single-letter update (`B: ...`), or delete (`- C`) to options."""
    s = str(raw_input or "").strip()
    if not s:
        return dict(current_options)

    cur = dict(sorted((current_options or {}).items()))

    # 1. Incremental ADD (`+ 새 보기` or `+ 보기1, 보기2` or `+ D:새 보기`)
    if s.startswith("+") or s.lower().startswith("add "):
        body = s[1:].strip() if s.startswith("+") else s[4:].strip()
        if not body:
            raise ValueError("추가할 보기 내용을 입력해 주세요 (예: + 약 75% 채움)")
        chunks = [body]
        for sep in ("|", ";", ","):
            if sep in body:
                chunks = [c.strip().strip("'\"") for c in body.split(sep) if c.strip().strip("'\"")]
                break
        for ch_item in chunks:
            m = _OPT_PREFIX_RE.match(ch_item)
            if m:
                cur[m.group(1).upper()] = m.group(2).strip()
            else:
                next_letter = next((L for L in DEMO_OPTION_LETTERS if L not in cur), None)
                if next_letter is None:
                    raise ValueError(f"최대 {len(DEMO_OPTION_LETTERS)}개(A-J)까지 보기를 추가할 수 있습니다.")
                cur[next_letter] = ch_item.strip("'\"")
        return dict(sorted(cur.items()))

    # 2. Incremental DELETE (`- C` or `del C` or `- C, D`) with clean A..N re-indexing
    if s.startswith("-") or s.lower().startswith("del "):
        body = s[1:].strip() if s.startswith("-") else s[4:].strip()
        rem_keys = {tok.strip(".,()[]: ").upper() for tok in re.split(r"[\s,|;]+", body) if tok.strip()}
        kept_vals = [v for k, v in sorted(cur.items()) if k not in rem_keys]
        if len(kept_vals) < 2:
            raise ValueError("객관식 보기는 최소 2개 이상 남아야 합니다.")
        return {DEMO_OPTION_LETTERS[i]: v for i, v in enumerate(kept_vals)}

    # 3. Single-option in-place edit or append when only ONE `X: text` item is given (e.g. `D:약 75% 채움` or `B:약 55% 채움`)
    if not any(sep in s for sep in ("|", ";", ",")) and not s.startswith("{"):
        inline_parts = [p.strip() for p in _INLINE_OPT_SPLIT_RE.split(s) if p and p.strip()]
        if len(inline_parts) == 1:
            m_single = _OPT_PREFIX_RE.match(inline_parts[0])
            if m_single:
                cur[m_single.group(1).upper()] = m_single.group(2).strip().strip("'\"")
                if len(cur) < 2:
                    raise ValueError("객관식 보기는 최소 2개 이상이어야 합니다.")
                return dict(sorted(cur.items()))

    # 4. Full replacement (`A:..., B:..., C:...` or `35%, 50%, 100%`)
    return parse_flexible_options_text(s)


def _split_terminal_ref_tokens(raw_line: str) -> list:
    """Split terminal reference input supporting unquoted Korean labels (`100% 채움=/path/a.jpg, 35% 채움=/path/b.jpg`)."""
    s = str(raw_line or "").strip()
    if not s:
        return []
    for sep in ("|", ";", ","):
        if sep in s:
            return [c.strip().strip("'\"") for c in s.split(sep) if c.strip().strip("'\"")]

    if s.count("=") == 1:
        try:
            toks = shlex.split(s)
        except ValueError:
            toks = [s]
        if len(toks) == 1:
            return toks
        # Unquoted single `label with spaces=path`
        lhs, rhs = s.split("=", 1)
        if lhs.strip() and rhs.strip() and " " not in rhs.strip():
            return [f"{lhs.strip()}={rhs.strip().strip(chr(39) + chr(34))}"]

    try:
        return shlex.split(s)
    except ValueError:
        return [t.strip() for t in s.split() if t.strip()]


def _prob_bar(prob_val, width=16):
    filled = int(round(max(0.0, min(1.0, float(prob_val))) * width))
    return "#" * filled + "." * (width - filled)


def format_telemetry_line(telem: dict) -> str:
    """Format `VRAM / GFLOPs / Params / FPS (Latency)` into a single terminal-safe ASCII line."""
    if not isinstance(telem, dict):
        return "Telemetry unavailable"
    peak_gb = float(telem.get("vram_peak_gb", 0.0))
    alloc_gb = float(telem.get("vram_alloc_gb", 0.0))
    if peak_gb > 0.0 or alloc_gb > 0.0:
        vram_str = f"peak={peak_gb:.2f} GB (alloc={alloc_gb:.2f} GB)"
    else:
        vram_str = "peak=0.00 GB (CPU)"

    gf = float(telem.get("gflops", 0.0))
    tf = float(telem.get("tflops", gf / 1000.0))
    flow_gf = float(telem.get("flow_gflops", 0.0))
    flops_str = f"{gf:,.1f} GFLOPs ({tf:.3f} TF, Flow={flow_gf:.1f} GF)"

    params_str = str(telem.get("params_str") or format_param_count(telem.get("params_total", 0)))

    lat_ms = float(telem.get("latency_ms", 0.0))
    fps = float(telem.get("fps", 0.0))
    prim_ms = float(telem.get("primary_latency_ms", lat_ms))
    prim_fps = float(telem.get("primary_fps", fps))
    tok_s = float(telem.get("tokens_per_sec", 0.0))
    if abs(lat_ms - prim_ms) > 1.0:
        speed_str = f"{lat_ms:.1f} ms ({fps:.2f} FPS | 1-tok={prim_ms:.1f} ms, {prim_fps:.2f} FPS | {tok_s:.1f} tok/s)"
    else:
        speed_str = f"{lat_ms:.1f} ms ({fps:.2f} FPS | {tok_s:.1f} tok/s)"

    return f"VRAM: {vram_str} | FLOPs: {flops_str} | Params: {params_str} | Speed: {speed_str}"


_STAGE_SHORT_NAMES = {
    "baseline": "Qwen (Baseline)",
    "flowreg": "Stage 1 (FlowReg)",
    "cascaded": "Stage 2 (Cascaded-FlowGRPO)",
}
_ANSI_RESET = "\033[0m"
_ANSI_BOLD = "\033[1m"
_STAGE_ANSI = {
    "baseline": "\033[1;33m",  # Bold Amber/Yellow
    "flowreg": "\033[1;36m",   # Bold Cyan
    "cascaded": "\033[1;32m",  # Bold Green
}


def _stdout_supports_color() -> bool:
    return bool(hasattr(sys.stdout, "isatty") and sys.stdout.isatty() and not os.environ.get("NO_COLOR"))


def _short_stage_title(m_key: str, m_res: dict) -> str:
    return _STAGE_SHORT_NAMES.get(str(m_key), str(m_res.get("label") or m_key))


def _char_display_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _display_width(text: str) -> int:
    return sum(_char_display_width(ch) for ch in str(text or ""))


def _truncate_display(text: str, max_cols: int) -> str:
    s = " ".join(str(text or "").split())
    if _display_width(s) <= max_cols:
        return s
    out = []
    used = 0
    budget = max(1, max_cols - 3)
    for ch in s:
        w = _char_display_width(ch)
        if used + w > budget:
            break
        out.append(ch)
        used += w
    return "".join(out) + "..."


def _pad_display(text: str, width: int, align: str = "left") -> str:
    s = _truncate_display(text, width)
    pad = max(0, int(width) - _display_width(s))
    if align == "right":
        return (" " * pad) + s
    if align == "center":
        left = pad // 2
        return (" " * left) + s + (" " * (pad - left))
    return s + (" " * pad)


def _wrap_display_lines(text: str, max_cols: int, max_lines: int = 4) -> list:
    s = " ".join(str(text or "").split())
    if not s:
        return ["-"]
    lines = []
    cur = []
    cur_w = 0
    for word in s.split(" "):
        w_len = _display_width(word)
        sep_w = 1 if cur else 0
        if cur and (cur_w + sep_w + w_len) <= max_cols:
            cur.append(word)
            cur_w += sep_w + w_len
        elif not cur and w_len <= max_cols:
            cur = [word]
            cur_w = w_len
        else:
            if cur:
                lines.append(" ".join(cur))
                cur = []
                cur_w = 0
            if w_len <= max_cols:
                cur = [word]
                cur_w = w_len
            else:
                chunk = []
                cw = 0
                for ch in word:
                    chw = _char_display_width(ch)
                    if cw + chw > max_cols and chunk:
                        lines.append("".join(chunk))
                        chunk = [ch]
                        cw = chw
                    else:
                        chunk.append(ch)
                        cw += chw
                if chunk:
                    cur = ["".join(chunk)]
                    cur_w = cw
    if cur:
        lines.append(" ".join(cur))
    if len(lines) > max_lines:
        kept = lines[:max_lines]
        kept[-1] = _truncate_display(kept[-1], max(4, max_cols - 3))
        if not kept[-1].endswith("..."):
            kept[-1] = _truncate_display(kept[-1] + "...", max_cols)
        return kept
    return lines or ["-"]


def _extract_headline_pct(text: str) -> str:
    s = str(text or "")
    m_est = re.search(r"(?:fill|level|filled|percentage|충전율|수위|약)\D{0,18}(-?\d+(?:\.\d+)?)\s*%", s, re.IGNORECASE)
    if m_est:
        return f"{m_est.group(1)}%"
    m_any = _PCT_SINGLE_RE.search(s)
    return f"{m_any.group(1)}%" if m_any else "-"


def _compact_speed_vram(telem: dict) -> str:
    if not isinstance(telem, dict):
        return "-"
    ms = float(telem.get("e2e_latency_ms", telem.get("latency_ms", 0.0)))
    pk = float(telem.get("vram_peak_gb", 0.0))
    v_tag = f"{pk:.2f} GB" if pk > 0.0 else "CPU"
    return f"{ms:.1f} ms / {v_tag}"


def _format_pct_val(val) -> str:
    if val is None:
        return "-"
    f = float(val)
    return f"{int(round(f))}%" if abs(f - round(f)) < 1e-4 else f"{f:.1f}%"


def format_compact_sent_prompt(report: dict) -> list:
    """Format the exact verbatim VLM prompt (collapsing 10+ option lines into a readable range preview)."""
    raw_txt = str(report.get("sent_prompt_text") or "").strip()
    if not raw_txt:
        return []
    raw_lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
    opt_re = re.compile(r"^[A-Z]\.\s+.+$")
    opt_lines = [ln for ln in raw_lines if opt_re.match(ln)]
    out = []
    emitted_opts = False
    for ln in raw_lines:
        if opt_re.match(ln):
            if not emitted_opts:
                if len(opt_lines) > 6:
                    preview = f"{opt_lines[0]}  |  {opt_lines[1]}  |  ...  |  {opt_lines[-2]}  |  {opt_lines[-1]}  ({len(opt_lines)} options)"
                else:
                    preview = "  |  ".join(opt_lines)
                out.append(f"   Options: {preview}")
                emitted_opts = True
        else:
            out.append(f"   {ln}")
    return out


def format_final_summary_box(report: dict, use_color: bool = False, show_prompt: bool = False) -> list:
    """Build a concise comparison table showing Sent Query, PRED, GT, Error, Inference Time, and VRAM."""
    mode = report.get("mode")
    models = report.get("models") or {}
    gt_pct = report.get("gt_pct")
    c_bold = _ANSI_BOLD if use_color else ""
    c_rst = _ANSI_RESET if use_color else ""
    prompt_lines = format_compact_sent_prompt(report) if show_prompt else []

    if mode == "custom_mcq":
        has_cont = any(isinstance(m.get("continuous_estimate"), dict) for m in models.values())
        if has_cont:
            w_m, w_pred, w_cont, w_gt, w_err, w_time, w_vram = 28, 10, 10, 8, 23, 11, 10
            cols = [w_m, w_pred, w_cont, w_gt, w_err, w_time, w_vram]
            rule = "-" * (sum(cols) + 3 * len(cols) + 1)
            q_name = Path(report.get("query_path", "")).name
            ref_paths = report.get("ref_paths") or []
            ref_labels = report.get("ref_labels") or []
            if report.get("has_reference") and ref_paths:
                raw_rt = ref_labels[0] if (ref_labels and ref_labels[0]) else Path(ref_paths[0]).name
                r_tag = _truncate_display(raw_rt, 42)
            else:
                r_tag = "Zero-Shot (None)"
            gt_hdr_tag = _format_pct_val(gt_pct)
            out = [
                rule,
                f" FINAL RESULT SUMMARY  |  Query: {q_name}  |  Ref: {r_tag}  |  GT: {gt_hdr_tag}",
            ]
            if prompt_lines:
                out.append(" [Sent Query / VLM Input Prompt]")
                out.extend(prompt_lines)
            out.extend([
                rule,
                f" {_pad_display('Model', w_m)} | {_pad_display('PRED', w_pred, 'right')} | "
                f"{_pad_display('Interp', w_cont, 'right')} | {_pad_display('GT', w_gt, 'right')} | "
                f"{_pad_display('Error (|PRED-GT|)', w_err, 'right')} | {_pad_display('Time', w_time, 'right')} | "
                f"{_pad_display('VRAM', w_vram, 'right')}",
                rule,
            ])
            for m_key, m_res in models.items():
                st_name = _short_stage_title(m_key, m_res)
                pred_s = _format_pct_val(m_res.get("pred_pct"))
                c_est = m_res.get("continuous_estimate") or {}
                cont_s = f"{float(c_est['expected_pct']):.1f}%" if "expected_pct" in c_est else "-"
                gt_s = _format_pct_val(gt_pct)
                gtm = m_res.get("gt_metrics")
                if isinstance(gtm, dict):
                    ie = gtm.get("interp_abs_error_pct")
                    ie_txt = f" (보간 {ie:.1f}%p)" if ie is not None else ""
                    err_s = f"{gtm['abs_error_pct']:.1f}%p{ie_txt}"
                else:
                    err_s = "-"
                telem = m_res.get("telemetry") or {}
                ms = float(telem.get("e2e_latency_ms", telem.get("latency_ms", 0.0)))
                pk = float(telem.get("vram_peak_gb", 0.0))
                t_s = f"{ms:.1f} ms"
                v_s = f"{pk:.2f} GB" if pk > 0.0 else "CPU"
                out.append(
                    f" {_pad_display(st_name, w_m)} | {_pad_display(pred_s, w_pred, 'right')} | "
                    f"{_pad_display(cont_s, w_cont, 'right')} | {_pad_display(gt_s, w_gt, 'right')} | "
                    f"{_pad_display(err_s, w_err, 'right')} | {_pad_display(t_s, w_time, 'right')} | "
                    f"{_pad_display(v_s, w_vram, 'right')}"
                )
            out.append(rule)
            return out

        w_m, w_ans, w_aux, w_spd = 28, 34, 20, 26
        rule = "-" * (w_m + w_ans + w_aux + w_spd + 13)
        out = [
            rule,
            " FINAL RESULT SUMMARY",
            rule,
            f" {_pad_display('Model', w_m)} | {_pad_display('PRED', w_ans)} | {_pad_display('Confidence', w_aux, 'right')} | {_pad_display('Time / VRAM', w_spd, 'right')}",
            rule,
        ]
        for m_key, m_res in models.items():
            st_name = _short_stage_title(m_key, m_res)
            d = m_res["direct"]
            ans_str = f"[{m_res['final_pred']}] {m_res['final_text']}"
            aux_str = f"{100.0 * float(d['confidence']):5.1f}%"
            spd_str = _compact_speed_vram(m_res.get("telemetry"))
            out.append(
                f" {_pad_display(st_name, w_m)} | {_pad_display(ans_str, w_ans)} | "
                f"{_pad_display(aux_str, w_aux, 'right')} | {_pad_display(spd_str, w_spd, 'right')}"
            )
        out.append(rule)
        return out

    if mode == "custom_open":
        w_m, w_pct, w_ans, w_spd = 28, 10, 44, 26
        b_top = "+" + "=" * (w_m + 2) + "+" + "=" * (w_pct + 2) + "+" + "=" * (w_ans + 2) + "+" + "=" * (w_spd + 2) + "+"
        b_mid = "+" + "-" * (w_m + 2) + "+" + "-" * (w_pct + 2) + "+" + "-" * (w_ans + 2) + "+" + "-" * (w_spd + 2) + "+"
        inner_w = len(b_top) - 2
        title = _pad_display(">>> FINAL RESULT SUMMARY  (Qwen vs Stage 1 vs Stage 2 최종 결과 한눈에 비교) <<<", inner_w, "center")
        out = [
            b_top,
            f"|{c_bold}{title}{c_rst}|",
            b_mid,
            f"| {_pad_display('Model', w_m)} | {_pad_display('핵심 수치', w_pct, 'center')} | {_pad_display('Final Response (최종 답변 요약)', w_ans)} | {_pad_display('Speed / VRAM', w_spd)} |",
            b_mid,
        ]
        items_m = list(models.items())
        for idx_m, (m_key, m_res) in enumerate(items_m):
            st_name = _short_stage_title(m_key, m_res)
            pct_badge = _extract_headline_pct(m_res.get("response", ""))
            ans_lines = _wrap_display_lines(m_res.get("response", ""), w_ans, max_lines=3)
            spd_str = _compact_speed_vram(m_res.get("telemetry"))
            c_row = _STAGE_ANSI.get(m_key, "") if use_color else ""
            for li, a_ln in enumerate(ans_lines):
                col_m = _pad_display(st_name if li == 0 else "", w_m)
                col_p = _pad_display(pct_badge if li == 0 else "", w_pct, "center")
                col_a = _pad_display(a_ln, w_ans)
                col_s = _pad_display(spd_str if li == 0 else "", w_spd)
                out.append(f"| {c_row}{col_m}{c_rst} | {c_row}{col_p}{c_rst} | {c_row}{col_a}{c_rst} | {col_s} |")
            if idx_m + 1 < len(items_m):
                out.append(b_mid)
        out.append(b_top)
        return out

    # auto_suite mode
    w_m, w_vrd, w_pdef, w_loc, w_spd = 28, 18, 10, 24, 26
    b_top = "+" + "=" * (w_m + 2) + "+" + "=" * (w_vrd + 2) + "+" + "=" * (w_pdef + 2) + "+" + "=" * (w_loc + 2) + "+" + "=" * (w_spd + 2) + "+"
    b_mid = "+" + "-" * (w_m + 2) + "+" + "-" * (w_vrd + 2) + "+" + "-" * (w_pdef + 2) + "+" + "-" * (w_loc + 2) + "+" + "-" * (w_spd + 2) + "+"
    inner_w = len(b_top) - 2
    title = _pad_display(">>> FINAL RESULT SUMMARY  (Qwen vs Stage 1 vs Stage 2 최종 판정 한눈에 비교) <<<", inner_w, "center")
    out = [
        b_top,
        f"|{c_bold}{title}{c_rst}|",
        b_mid,
        f"| {_pad_display('Model', w_m)} | {_pad_display('Final Verdict', w_vrd)} | {_pad_display('P(Defect)', w_pdef, 'right')} | {_pad_display('Location / Box(px)', w_loc)} | {_pad_display('Speed / VRAM', w_spd)} |",
        b_mid,
    ]
    for m_key, m_res in models.items():
        st_name = _short_stage_title(m_key, m_res)
        p_yes = 100.0 * float(m_res["ad_direct"]["probs"].get("B", 0.0))
        dl = m_res.get("dl_direct")
        boxes_px = m_res["ad_thinking"].get("boxes_px") or []
        if m_res.get("is_defective"):
            dl_short = f"({dl['pred']}) {dl['pred_text']}" if isinstance(dl, dict) else "Defective"
            loc_str = f"{dl_short} {boxes_px[0]}" if boxes_px else dl_short
        else:
            loc_str = "- (정상)"
        spd_str = _compact_speed_vram(m_res.get("telemetry"))
        c_row = _STAGE_ANSI.get(m_key, "") if use_color else ""
        out.append(
            f"| {c_row}{_pad_display(st_name, w_m)}{c_rst} | {c_row}{_pad_display(m_res['verdict'], w_vrd)}{c_rst} | "
            f"{c_row}{_pad_display(f'{p_yes:.1f}%', w_pdef, 'right')}{c_rst} | {_pad_display(loc_str, w_loc)} | {_pad_display(spd_str, w_spd)} |"
        )
    out.append(b_top)
    return out


def format_demo_report(report, use_color=False, concise=False):
    """Render a clean, SSH-terminal-friendly comparison report across loaded models."""
    if concise:
        return "\n".join(format_final_summary_box(report, use_color=False, show_prompt=True))
    lines = []
    sep = "=" * 116
    sub = "-" * 116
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
        ref_desc = "NONE (Single-Image Standalone Mode — 참조 미사용)"

    mode_labels = {
        "custom_open": "question (자유 질문 응답 모드)",
        "custom_mcq": "question-options (객관식 후보 비교 모드)",
        "auto_suite": "auto_suite (자동 종합 불량 진단 모드)",
    }
    has_base = "baseline" in (report.get("models") or {})
    if report.get("timestamp"):
        lines.append(f"  Timestamp       : {report['timestamp']}")
    lines.append(f"  Query Image     : {report['query_path']} ({report['query_size'][0]}x{report['query_size'][1]})")
    lines.append(f"  Reference(s)    : {ref_desc}")
    lines.append(
        f"  Inspection Mode : {mode_labels.get(report['mode'], report['mode'])}  "
        f"|  Include-Baseline: {'ON' if has_base else 'OFF'}"
    )
    if report.get("sent_prompt_text"):
        lines.append("  Sent VLM Prompt :")
        for p_ln in format_compact_sent_prompt(report):
            lines.append(f"                 {p_ln}")
    elif report.get("question"):
        lines.append(f"  Question        : {report['question']}")
    if report.get("options"):
        lines.append("  Candidate Pool  : (선정 여부와 무관한 전체 입력 보기 목록)")
        for k_opt, txt_opt in report["options"].items():
            lines.append(f"                    [{k_opt}] {txt_opt}")
    lines.append(sep)

    for m_key, m_res in report["models"].items():
        short_lbl = _short_stage_title(m_key, m_res)
        c_row = _STAGE_ANSI.get(m_key, "") if use_color else ""
        c_rst = _ANSI_RESET if use_color else ""
        lines.append(f"  >>> {c_row}[{short_lbl}]{c_rst}  ({m_res['label']})")
        if "telemetry" in m_res:
            lines.append(f"    [Metrics] {format_telemetry_line(m_res['telemetry'])}")

        if report["mode"] == "auto_suite":
            d = m_res["ad_direct"]
            th = m_res["ad_thinking"]
            dl = m_res["dl_direct"]
            ad_opts = m_res.get("ad_options") or DEFAULT_AD_OPTIONS
            dl_opts = m_res.get("dl_options") or DEFAULT_DL_OPTIONS
            p_no = d["probs"].get("A", 0.0) * 100.0
            p_yes = d["probs"].get("B", 0.0) * 100.0
            flow_str = f"||dR||_rms={d['transport_norm']:.4f}" if d["transport_norm"] is not None else "||dR||_rms=N/A"
            if d["l0_peak_ratio"] is not None:
                flow_str += f" | L0_peak={d['l0_peak_ratio']:.2f}x"
            lines.append(
                f"    1) 판정 (Verdict)   : {c_row}{m_res['verdict']}{c_rst}  [{m_res['route']}]"
            )
            lines.append(
                f"       1-Token Direct   : P(A:{ad_opts.get('A', 'No.')})={p_no:5.1f}%  "
                f"P(B:{ad_opts.get('B', 'Yes.')})={p_yes:5.1f}%  | {flow_str} | {d['latency_ms']:.0f} ms"
            )
            box_str = (
                f"norm={th['boxes_norm_1000']} -> px={th['boxes_px']}"
                if th["boxes_norm_1000"]
                else f"commitment={th['spatial_commitment']}"
            )
            lines.append(f"    2) 잠재 근거 (<think>): {th['rationale']}  (Answer: {th['pred']} | {box_str})")
            if m_res["is_defective"] and isinstance(dl, dict):
                lines.append(
                    f"    3) 3x3 영역 위치(DL) : ({dl['pred']}) {dl['pred_text']} (conf={100.0 * dl['confidence']:.1f}%)"
                )
                for k_dl, txt_dl in dl_opts.items():
                    pv_dl = dl["probs"].get(k_dl, 0.0)
                    mark_dl = " <-- [SELECTED]" if k_dl == dl["pred"] else ""
                    lines.append(f"         [{k_dl}] [{_prob_bar(pv_dl, 12)}] {100.0*pv_dl:5.1f}%  {txt_dl}{mark_dl}")
            else:
                lines.append("    3) 3x3 영역 위치(DL) : 해당 없음 (정상 판정)")
            lines.append(f"    4) 종합 소견        : {m_res['open_diagnosis']}")
        elif report["mode"] == "custom_mcq":
            d = m_res["direct"]
            th = m_res["thinking"]
            final_p = m_res["final_pred"]
            lines.append(f"    Selected Option     : {c_row}({final_p}) {m_res['final_text']}{c_rst}  [{m_res['route']}]")
            flow_str = f"||dR||_rms={d['transport_norm']:.4f}" if d["transport_norm"] is not None else "no-flow"
            if d["l0_peak_ratio"] is not None:
                flow_str += f", L0_peak={d['l0_peak_ratio']:.2f}x"
            lines.append(
                f"    1-Token Direct      : ({d['pred']}) {m_res['options'].get(d['pred'], '')} "
                f"(conf={100.0*d['confidence']:.1f}%) | {flow_str} | {d['latency_ms']:.0f} ms"
            )
            lines.append("    All Candidate Options (전체 보기별 확률 및 최종 선정 표시):")
            for k_opt, txt_opt in m_res["options"].items():
                pv = d["probs"].get(k_opt, 0.0)
                tags = []
                if k_opt == final_p:
                    tags.append("SELECTED")
                if k_opt == d["pred"] and d["pred"] != final_p:
                    tags.append("1-Tok Top1")
                if isinstance(th, dict) and k_opt == th.get("pred") and th.get("pred") != final_p:
                    tags.append("<think> Top1")
                mark = f"  <-- [{' / '.join(tags)}]" if tags else ""
                row_txt = f"       [{k_opt}] [{_prob_bar(pv)}] {100.0*pv:5.1f}%  {txt_opt}{mark}"
                lines.append(f"{c_row}{row_txt}{c_rst}" if k_opt == final_p else row_txt)
            c_est = m_res.get("continuous_estimate")
            if isinstance(c_est, dict):
                lines.append(
                    f"    Continuous Estimate : {c_row}{c_est['expected_pct']:.1f}%{c_rst} (±{c_est['std_pct']:.1f}%p, Soft-Bin Expectation)  "
                    f"|  Top-2 Local Interp: {c_row}{c_est['top2_interp_pct']:.1f}%{c_rst}"
                )
            gtm = m_res.get("gt_metrics")
            if isinstance(gtm, dict):
                ie_s = f" | Interp Error: {gtm['interp_abs_error_pct']:.1f}%p" if gtm.get("interp_abs_error_pct") is not None else ""
                lines.append(
                    f"    GT & Error          : GT={gtm['gt_pct']:.1f}% | PRED={gtm['pred_pct']:.1f}% | Error={gtm['abs_error_pct']:.1f}%p ({gtm['signed_error_pct']:+.1f}%p){ie_s}"
                )
            if isinstance(th, dict):
                box_str = f" | Box(px)={th['boxes_px']}" if th.get("boxes_px") else ""
                th_opt_txt = m_res["options"].get(th.get("pred", ""), "")
                lines.append(
                    f"    Grounded <think>    : {th.get('rationale', '')} -> Answer: ({th.get('pred', '')}) {th_opt_txt}{box_str} ({th.get('latency_ms', 0.0):.0f} ms)"
                )
        else:
            flow_str = f"||dR||_rms={m_res['transport_norm']:.4f}" if m_res["transport_norm"] is not None else "no-flow"
            if m_res["l0_peak_ratio"] is not None:
                flow_str += f", L0_peak={m_res['l0_peak_ratio']:.2f}x"
            lines.append(f"    Latent Telemetry    : {flow_str} | {m_res['latency_ms']:.0f} ms")
            if m_res["boxes_px"]:
                lines.append(f"    Detected Box (px)   : {m_res['boxes_px']}")
            lines.append(f"    Response            : {c_row}{m_res['response']}{c_rst}")
        lines.append(sub)

    # Always append the crystal-clear side-by-side scoreboard at the bottom so it sits right above the prompt!
    lines.extend(format_final_summary_box(report, use_color=use_color))
    return "\n".join(lines)


_FONT_CACHE = {}
_CJK_BOLD_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKkr-Bold.otf",
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf",
    "C:/Windows/Fonts/malgunbd.ttf",
)
_CJK_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKkr-Regular.otf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
    "/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "C:/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/gulim.ttc",
)
_ASCII_BOLD_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)
_ASCII_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


def _get_card_font(size=14, bold=False):
    """Return `(PIL_Font, supports_unicode)` with automatic Linux/Windows Bold & Regular CJK font discovery."""
    key = (int(size), bool(bold))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    cjk_list = (_CJK_BOLD_FONT_CANDIDATES + _CJK_FONT_CANDIDATES) if bold else _CJK_FONT_CANDIDATES
    for fp in cjk_list:
        if os.path.isfile(fp):
            try:
                fnt = ImageFont.truetype(fp, int(size))
                _FONT_CACHE[key] = (fnt, True)
                return _FONT_CACHE[key]
            except Exception:
                continue
    asc_list = (_ASCII_BOLD_FONT_CANDIDATES + _ASCII_FONT_CANDIDATES) if bold else _ASCII_FONT_CANDIDATES
    for fp in asc_list:
        if os.path.isfile(fp):
            try:
                fnt = ImageFont.truetype(fp, int(size))
                _FONT_CACHE[key] = (fnt, False)
                return _FONT_CACHE[key]
            except Exception:
                continue
    try:
        default_fnt = ImageFont.load_default(size=int(size))
    except TypeError:
        default_fnt = ImageFont.load_default()
    _FONT_CACHE[key] = (default_fnt, False)
    return _FONT_CACHE[key]


def _sanitize_card_text(text: str, supports_unicode: bool) -> str:
    s = " ".join(str(text or "").split())
    if supports_unicode:
        return s
    return s.encode("ascii", errors="replace").decode("ascii")


def _fit_panel(im: Image.Image, target_h=400):
    w, h = im.size
    scale = float(target_h) / float(max(1, h))
    new_w = max(80, int(round(w * scale)))
    return im.resize((new_w, target_h), Image.Resampling.BILINEAR), scale


def render_demo_card_image(report, out_path):
    """Save a clean, pure-white engineering evaluation sheet PNG (PRED, GT, Error, Time, VRAM)."""
    out_p = Path(out_path)
    if out_p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        out_p = build_timestamped_vis_path(out_p, prefix=Path(report["query_path"]).stem)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    font_title, uni_ok = _get_card_font(16, bold=True)
    font_tbl_hdr, _ = _get_card_font(13, bold=True)
    font_tbl_val, _ = _get_card_font(14, bold=True)
    font_tbl_reg, _ = _get_card_font(13, bold=False)
    font_hdr, _ = _get_card_font(13, bold=True)
    font_body, _ = _get_card_font(12, bold=False)
    font_small, _ = _get_card_font(11, bold=False)

    bg_white = (255, 255, 255)
    bg_subtle = (248, 250, 252)
    bg_track = (241, 245, 249)
    ink_main = (17, 24, 39)
    ink_sub = (75, 85, 99)
    ink_muted = (107, 114, 128)
    border_light = (209, 213, 219)
    border_mid = (156, 163, 175)
    bar_sel = (191, 219, 254)
    bar_unsel = (226, 232, 240)

    panel_h = 300
    with Image.open(report["query_path"]) as q_raw:
        q_orig = q_raw.convert("RGB")
    q_panel, q_scale = _fit_panel(q_orig, target_h=panel_h)
    q_draw = ImageDraw.Draw(q_panel)
    qw, qh = q_panel.size

    models_items = list(report["models"].items())
    box_colors = {
        "baseline": (107, 114, 128),
        "flowreg": (37, 99, 235),
        "cascaded": (15, 118, 110),
    }
    for idx_m, (m_key, m_res) in enumerate(models_items):
        b_col = box_colors.get(m_key, (55, 65, 81))
        if report["mode"] == "auto_suite":
            boxes_px = (m_res["ad_thinking"].get("boxes_px") or []) if m_res.get("is_defective") else []
        elif report["mode"] == "custom_mcq":
            th_d = m_res.get("thinking")
            boxes_px = (th_d.get("boxes_px") or []) if isinstance(th_d, dict) else []
        else:
            boxes_px = m_res.get("boxes_px") or []
        for bx in boxes_px:
            sx1 = max(0, min(qw - 1, int(round(bx[0] * q_scale)) + idx_m * 2))
            sy1 = max(0, min(qh - 1, int(round(bx[1] * q_scale)) + idx_m * 2))
            sx2 = max(sx1 + 2, min(qw - 1, int(round(bx[2] * q_scale)) + idx_m * 2))
            sy2 = max(sy1 + 2, min(qh - 1, int(round(bx[3] * q_scale)) + idx_m * 2))
            q_draw.rectangle([sx1, sy1, sx2, sy2], outline=b_col, width=2)

    ref_paths = report.get("ref_paths") or ([report["ref_path"]] if report.get("ref_path") else [])
    ref_labels = report.get("ref_labels") or []
    if report["has_reference"] and ref_paths:
        if len(ref_paths) == 1:
            with Image.open(ref_paths[0]) as r_raw:
                r_panel, _ = _fit_panel(r_raw.convert("RGB"), target_h=panel_h)
            ref_caption = f"Reference: {ref_labels[0]}" if (ref_labels and ref_labels[0]) else f"Reference: {Path(ref_paths[0]).name}"
        else:
            gap_r = 10
            sub_panels = []
            for rp in ref_paths[:3]:
                with Image.open(rp) as r_raw:
                    sp, _ = _fit_panel(r_raw.convert("RGB"), target_h=panel_h)
                sub_panels.append(sp)
            tot_rw = sum(sp.size[0] for sp in sub_panels) + gap_r * (len(sub_panels) - 1)
            r_panel = Image.new("RGB", (tot_rw, panel_h), bg_white)
            rx_off = 0
            for sp in sub_panels:
                r_panel.paste(sp, (rx_off, 0))
                rx_off += sp.size[0] + gap_r
            lbl_join = ", ".join(lb for lb in ref_labels if lb) or f"{len(ref_paths)} images"
            ref_caption = f"Reference ({lbl_join})"
    else:
        r_panel = Image.new("RGB", (240, panel_h), bg_subtle)
        rd = ImageDraw.Draw(r_panel)
        rd.rectangle([0, 0, 239, panel_h - 1], outline=border_light, width=1)
        rd.text((48, panel_h // 2 - 16), "Zero-Shot Mode", fill=ink_sub, font=font_hdr)
        rd.text((54, panel_h // 2 + 6), "(No Reference)", fill=ink_muted, font=font_body)
        ref_caption = "Reference: None (Zero-Shot)"

    gt_pct = report.get("gt_pct")
    qry_name = Path(report["query_path"]).name
    qry_caption = f"Query: {qry_name}" + (f"   |   GT: {_format_pct_val(gt_pct)}" if gt_pct is not None else "")

    n_cols = max(1, len(models_items))
    pad = 24
    col_gap = 16
    min_card_w = 360 if n_cols >= 3 else 420
    canvas_w = max(
        n_cols * min_card_w + (n_cols - 1) * col_gap + pad * 2,
        r_panel.size[0] + q_panel.size[0] + pad * 2 + 32,
        960,
    )
    card_w = (canvas_w - pad * 2 - col_gap * (n_cols - 1)) // n_cols

    # Sent Query / Prompt box lines for individual white report card
    prompt_box_lines = []
    wrap_p_w = max(84, (canvas_w - pad * 2 - 24) // 7)
    for raw_pl in format_compact_sent_prompt(report):
        clean_pl = _sanitize_card_text(raw_pl.strip(), uni_ok)
        for w_pl in textwrap.wrap(clean_pl, width=wrap_p_w):
            prompt_box_lines.append(w_pl)
    prompt_box_lines = prompt_box_lines[:9]
    prompt_box_h = (26 + len(prompt_box_lines) * 17 + 10) if prompt_box_lines else 0

    # Summary Table dimensions (booktabs-style clean white table)
    tbl_hdr_h = 32
    tbl_row_h = 32
    tbl_h = tbl_hdr_h + tbl_row_h * len(models_items) + 2

    # Bottom compact candidate distribution height
    n_opts = len(report.get("options") or {})
    if report["mode"] == "custom_mcq" and n_opts > 0:
        opt_cols_per_card = 2 if n_opts > 11 else 1
        opt_rows = math.ceil(n_opts / float(opt_cols_per_card))
        dist_h = 34 + opt_rows * 19 + 12
    elif report["mode"] == "custom_open":
        dist_h = 112
    else:
        dist_h = 124

    top_title_h = 40
    img_cap_h = 24
    gap_sec = 18
    canvas_h = (
        pad
        + top_title_h
        + img_cap_h
        + panel_h
        + gap_sec
        + (prompt_box_h + gap_sec if prompt_box_h > 0 else 0)
        + tbl_h
        + gap_sec
        + dist_h
        + pad
    )

    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_white)
    cd = ImageDraw.Draw(canvas)

    # 1. Clean Top Header Rule
    y_cur = pad
    mode_tag = "Zero-Shot" if not report.get("has_reference") else "1-Shot Reference-Guided"
    step_note = ""
    if report.get("options"):
        step_note = f"  ({len(report['options'])} candidates)"
    hdr_left = f"Inspection Summary — {mode_tag}{step_note}"
    cd.text((pad, y_cur), _sanitize_card_text(hdr_left, uni_ok), fill=ink_main, font=font_title)
    if report.get("timestamp"):
        ts_s = _sanitize_card_text(report["timestamp"], uni_ok)
        cd.text((canvas_w - pad - len(ts_s) * 7, y_cur + 3), ts_s, fill=ink_muted, font=font_body)
    cd.line([(pad, y_cur + 28), (canvas_w - pad, y_cur + 28)], fill=border_mid, width=1)
    y_cur += top_title_h

    # 2. Clean Reference & Query Images on White
    img_gap = 28
    tot_iw = r_panel.size[0] + q_panel.size[0] + img_gap
    ix0 = max(pad, (canvas_w - tot_iw) // 2)
    qx0 = ix0 + r_panel.size[0] + img_gap

    cd.text((ix0, y_cur), _sanitize_card_text(ref_caption, uni_ok)[:56], fill=ink_sub, font=font_hdr)
    cd.text((qx0, y_cur), _sanitize_card_text(qry_caption, uni_ok)[:56], fill=ink_main, font=font_hdr)
    y_img = y_cur + img_cap_h
    canvas.paste(r_panel, (ix0, y_img))
    canvas.paste(q_panel, (qx0, y_img))
    cd.rectangle([ix0 - 1, y_img - 1, ix0 + r_panel.size[0], y_img + panel_h], outline=border_light, width=1)
    cd.rectangle([qx0 - 1, y_img - 1, qx0 + q_panel.size[0], y_img + panel_h], outline=border_mid, width=1)
    y_cur = y_img + panel_h + gap_sec

    # 2b. Clean Verbatim Sent Query / Prompt Box on Individual Card
    if prompt_box_h > 0:
        cd.rectangle([pad, y_cur, canvas_w - pad, y_cur + prompt_box_h], fill=bg_subtle, outline=border_light, width=1)
        cd.text((pad + 12, y_cur + 6), "Sent Query / VLM Input Prompt", fill=ink_main, font=font_hdr)
        py = y_cur + 26
        for pl_txt in prompt_box_lines:
            cd.text((pad + 12, py), pl_txt, fill=ink_sub, font=font_small)
            py += 17
        y_cur += prompt_box_h + gap_sec

    # 3. Concise Engineering Summary Table (PRED, Interp, GT, Error, Time, VRAM)
    tx0, tx1 = pad, canvas_w - pad
    tw = tx1 - tx0
    cd.rectangle([tx0, y_cur, tx1, y_cur + tbl_hdr_h], fill=bg_subtle)
    cd.line([(tx0, y_cur), (tx1, y_cur)], fill=border_mid, width=1)
    cd.line([(tx0, y_cur + tbl_hdr_h), (tx1, y_cur + tbl_hdr_h)], fill=border_light, width=1)

    has_pct_mcq = report["mode"] == "custom_mcq" and any(isinstance(m.get("continuous_estimate"), dict) for _, m in models_items)
    if has_pct_mcq:
        col_specs = [
            ("Model", 0.28),
            ("PRED", 0.12),
            ("Interp (%)", 0.13),
            ("GT", 0.10),
            ("Error (|PRED - GT|)", 0.17),
            ("Inference Time", 0.10),
            ("Peak VRAM", 0.10),
        ]
    elif report["mode"] == "custom_mcq":
        col_specs = [
            ("Model", 0.30),
            ("PRED", 0.32),
            ("Confidence", 0.14),
            ("Inference Time", 0.12),
            ("Peak VRAM", 0.12),
        ]
    elif report["mode"] == "custom_open":
        col_specs = [
            ("Model", 0.28),
            ("PRED", 0.14),
            ("GT / Error", 0.18),
            ("Response Summary", 0.20),
            ("Inference Time", 0.10),
            ("Peak VRAM", 0.10),
        ]
    else:
        col_specs = [
            ("Model", 0.28),
            ("PRED Verdict", 0.22),
            ("P(Defect)", 0.14),
            ("Region", 0.16),
            ("Inference Time", 0.10),
            ("Peak VRAM", 0.10),
        ]

    col_xs = []
    acc_x = tx0 + 12
    for c_title, frac in col_specs:
        col_xs.append(int(round(acc_x)))
        cd.text((int(round(acc_x)), y_cur + 8), _sanitize_card_text(c_title, uni_ok), fill=ink_sub, font=font_tbl_hdr)
        acc_x += (tw - 24) * frac

    ry = y_cur + tbl_hdr_h
    for idx_r, (m_key, m_res) in enumerate(models_items):
        if idx_r % 2 == 1:
            cd.rectangle([tx0, ry + 1, tx1, ry + tbl_row_h], fill=(252, 252, 253))
        st_name = _sanitize_card_text(_short_stage_title(m_key, m_res), uni_ok)
        telem = m_res.get("telemetry") or {}
        ms = float(telem.get("e2e_latency_ms", telem.get("latency_ms", 0.0)))
        pk = float(telem.get("vram_peak_gb", 0.0))
        time_s = f"{ms:.1f} ms"
        vram_s = f"{pk:.2f} GB" if pk > 0.0 else "CPU"

        if has_pct_mcq:
            pred_s = _format_pct_val(m_res.get("pred_pct"))
            c_est = m_res.get("continuous_estimate") or {}
            interp_s = f"{float(c_est['expected_pct']):.1f}%" if "expected_pct" in c_est else "-"
            gt_s = _format_pct_val(gt_pct)
            gtm = m_res.get("gt_metrics")
            if isinstance(gtm, dict):
                ie = gtm.get("interp_abs_error_pct")
                err_s = f"{gtm['abs_error_pct']:.1f}%p" + (f" (interp {ie:.1f}%p)" if ie is not None else "")
            else:
                err_s = "-"
            cells = [st_name, pred_s, interp_s, gt_s, err_s, time_s, vram_s]
        elif report["mode"] == "custom_mcq":
            ans_s = _sanitize_card_text(f"[{m_res['final_pred']}] {m_res['final_text']}", uni_ok)[:28]
            conf_s = f"{100.0 * float(m_res['direct']['confidence']):.1f}%"
            cells = [st_name, ans_s, conf_s, time_s, vram_s]
        elif report["mode"] == "custom_open":
            pred_s = _extract_headline_pct(m_res.get("response", ""))
            gtm = m_res.get("gt_metrics")
            ge_s = f"GT {_format_pct_val(gt_pct)} / {gtm['abs_error_pct']:.1f}%p" if isinstance(gtm, dict) else (_format_pct_val(gt_pct) if gt_pct is not None else "-")
            resp_s = _sanitize_card_text(m_res.get("response", ""), uni_ok)[:24]
            cells = [st_name, pred_s, ge_s, resp_s, time_s, vram_s]
        else:
            p_def = f"{100.0 * float(m_res['ad_direct']['probs'].get('B', 0.0)):.1f}%"
            dl = m_res.get("dl_direct")
            reg_s = f"({dl['pred']}) {dl['pred_text']}"[:18] if (m_res.get("is_defective") and isinstance(dl, dict)) else "-"
            cells = [st_name, _sanitize_card_text(m_res["verdict"], uni_ok), p_def, _sanitize_card_text(reg_s, uni_ok), time_s, vram_s]

        for ci, val_txt in enumerate(cells):
            f_use = font_tbl_val if ci in (0, 1) else font_tbl_reg
            cd.text((col_xs[ci], ry + 7), _sanitize_card_text(val_txt, uni_ok), fill=ink_main, font=f_use)
        ry += tbl_row_h
        cd.line([(tx0, ry), (tx1, ry)], fill=border_light if idx_r + 1 < len(models_items) else border_mid, width=1)

    y_cur = ry + gap_sec

    # 4. Clean White Detail Panels (Candidate Distribution / Concise Notes)
    for idx_m, (m_key, m_res) in enumerate(models_items):
        cx0 = pad + idx_m * (card_w + col_gap)
        cx1 = cx0 + card_w
        cy0 = y_cur
        cy1 = cy0 + dist_h

        cd.rectangle([cx0, cy0, cx1, cy1], fill=bg_white, outline=border_light, width=1)
        cd.rectangle([cx0 + 1, cy0 + 1, cx1 - 1, cy0 + 28], fill=bg_subtle)
        cd.line([(cx0, cy0 + 28), (cx1, cy0 + 28)], fill=border_light, width=1)
        st_lbl = _sanitize_card_text(_short_stage_title(m_key, m_res), uni_ok)
        cd.text((cx0 + 10, cy0 + 6), st_lbl, fill=ink_main, font=font_hdr)

        if report["mode"] == "custom_mcq" and n_opts > 0:
            opts_items = list(m_res["options"].items())
            final_p = m_res["final_pred"]
            opt_cols = 2 if n_opts > 11 else 1
            n_rows_col = math.ceil(n_opts / float(opt_cols))
            inner_pad = 10
            sub_col_w = (card_w - inner_pad * 2 - (10 if opt_cols == 2 else 0)) // opt_cols

            for oi, (k_opt, txt_opt) in enumerate(opts_items):
                c_idx = oi // n_rows_col
                r_idx = oi % n_rows_col
                bx0 = cx0 + inner_pad + c_idx * (sub_col_w + 10)
                by0 = cy0 + 34 + r_idx * 19
                pv = max(0.0, min(1.0, float(m_res["direct"]["probs"].get(k_opt, 0.0))))
                is_sel = (k_opt == final_p)

                cd.rectangle([bx0, by0, bx0 + sub_col_w, by0 + 15], fill=bg_track)
                fill_w = max(2, int(round(sub_col_w * pv))) if pv > 0.003 else 0
                if fill_w > 0:
                    cd.rectangle([bx0, by0, bx0 + fill_w, by0 + 15], fill=bar_sel if is_sel else bar_unsel)
                if is_sel:
                    cd.rectangle([bx0, by0, bx0 + sub_col_w, by0 + 15], outline=ink_main, width=1)

                short_t = _sanitize_card_text(str(txt_opt).replace(" (completely full)", "").replace(" filled", "").replace(" (empty)", ""), uni_ok)
                max_ch = 11 if opt_cols == 2 else 26
                if len(short_t) > max_ch:
                    short_t = short_t[: max_ch - 1] + "."
                lbl_s = f"{k_opt}:{short_t} {100.0 * pv:4.1f}%"
                t_col = ink_main if is_sel else ink_sub
                cd.text((bx0 + 4, by0 + 1), lbl_s, fill=t_col, font=font_small)
        elif report["mode"] == "custom_open":
            resp_c = _sanitize_card_text(m_res.get("response", ""), uni_ok)
            ry_d = cy0 + 36
            for r_ln in textwrap.wrap(resp_c, width=max(24, (card_w - 20) // 7))[:3]:
                cd.text((cx0 + 10, ry_d), r_ln, fill=ink_sub, font=font_body)
                ry_d += 20
        else:
            diag_c = _sanitize_card_text(m_res.get("open_diagnosis", ""), uni_ok)
            ry_d = cy0 + 36
            for d_ln in textwrap.wrap(diag_c, width=max(24, (card_w - 20) // 7))[:4]:
                cd.text((cx0 + 10, ry_d), d_ln, fill=ink_sub, font=font_small)
                ry_d += 18

    canvas.save(out_p)
    return out_p


def _setup_terminal_readline():
    """Enable Linux SSH `readline` arrow-key editing + `Tab` file-path completion (including `label=path`)."""
    if _readline is None or not sys.stdin.isatty():
        return
    try:
        def _path_completer(text, state):
            prefix_lbl = ""
            lookup = text
            if "=" in text:
                lhs, rhs = text.split("=", 1)
                prefix_lbl = lhs + "="
                lookup = rhs
            expanded = os.path.expanduser(lookup)
            matches = glob.glob(expanded + "*")
            out = []
            for m in sorted(matches):
                disp = m + ("/" if os.path.isdir(m) else "")
                if lookup.startswith("~"):
                    home = os.path.expanduser("~")
                    if disp.startswith(home):
                        disp = "~" + disp[len(home):]
                out.append(prefix_lbl + disp)
            return out[state] if state < len(out) else None

        _readline.set_completer_delims(" \t\n;,|\"'")
        _readline.set_completer(_path_completer)
        doc = getattr(_readline, "__doc__", "") or ""
        if "libedit" in doc:
            _readline.parse_and_bind("bind ^I rl_complete")
        else:
            _readline.parse_and_bind("tab: complete")
    except Exception:
        pass


_BENCH_MODEL_TITLES = {
    "baseline": "Qwen3-VL-8B (Baseline)",
    "flowreg": "FlowReg (Stage 1)",
    "cascaded": "Cascaded-FlowGRPO (Stage 2)",
}


def _default_ref_label_for_gt(gt_val: float) -> str:
    g = int(round(float(gt_val)))
    if g >= 99:
        return (
            "100% vertical fill height: pale greenish liquid fills the entire inner glass height from 0% bottom rim "
            "to 100% top rim, with no white foam and no dark navy empty space"
        )
    if g == 35:
        return (
            "35% vertical fill height: pale greenish liquid fills from 0% bottom inner rim up to 35% vertical height, "
            "while the upper 65% dark navy region is empty space"
        )
    if 50 <= g <= 53:
        return (
            f"{g}% vertical fill height: pale greenish liquid fills from 0% bottom inner rim up to {g}% vertical height, "
            f"while the bright white foam above {g}% is excluded"
        )
    return (
        f"{g}% vertical fill height: pale greenish liquid fills from 0% bottom inner rim up to {g}% vertical height "
        f"(top white foam excluded, darker navy region is empty space)"
    )


def _format_sec_ko(total_ms: float) -> str:
    sec = max(0.001, float(total_ms) / 1000.0)
    return f"{sec:.1f}초" if sec >= 1.0 else f"{sec:.2f}초"


def format_benchmark_dual_tables(bench_result: dict) -> str:
    """Format BOTH (1) Continuous Interpolated % and (2) Discrete Option % 3-window summary tables."""
    step_pct = bench_result["step_pct"]
    win_gts = bench_result["window_gts"]
    pass_mae = bench_result["pass_mae"]
    n_win = len(win_gts)

    win_hdrs = [f"창 {i + 1} ({g:g}%)" for i, g in enumerate(win_gts)]
    w_cond = 10
    w_mod = 28
    w_win = 11
    w_mae = 10
    w_sec = 9
    w_vram = 10
    w_pass = 6

    def _render_one_table(title_ko: str, rows_key: str) -> list:
        total_w = (
            w_cond + w_mod + n_win * w_win + w_mae + w_sec + w_vram + w_pass
            + 3 * (6 + n_win) + 1
        )
        rule = "-" * total_w
        drule = "=" * total_w
        hdr_cells = [
            _pad_display("조건", w_cond),
            _pad_display("모델", w_mod),
            *[_pad_display(wh, w_win, "right") for wh in win_hdrs],
            _pad_display("평균 오차", w_mae, "right"),
            _pad_display("시간", w_sec, "right"),
            _pad_display("VRAM", w_vram, "right"),
            _pad_display("판정", w_pass, "center"),
        ]
        lines = [
            drule,
            f" [{step_pct}% 단위] {title_ko}   (판정 기준: 평균 오차 <= {pass_mae:.1f}%p -> O)",
            rule,
            " " + " | ".join(hdr_cells),
            rule,
        ]
        rows = bench_result[rows_key]
        prev_cond = None
        for r in rows:
            if prev_cond is not None and r["condition"] != prev_cond:
                lines.append(rule)
            prev_cond = r["condition"]
            w_Txts = [_pad_display(f"{v:.1f}%", w_win, "right") for v in r["preds"]]
            vram_txt = f"{r['vram_gb']:.2f} GB" if r["vram_gb"] > 0.0 else "CPU"
            row_cells = [
                _pad_display(r["condition"], w_cond),
                _pad_display(r["model"], w_mod),
                *w_Txts,
                _pad_display(f"{r['mae']:.1f}%p", w_mae, "right"),
                _pad_display(_format_sec_ko(r["total_ms"]), w_sec, "right"),
                _pad_display(vram_txt, w_vram, "right"),
                _pad_display(r["verdict"], w_pass, "center"),
            ]
            lines.append(" " + " | ".join(row_cells))
        lines.append(drule)
        return lines

    out_lines = []
    out_lines.extend(_render_one_table("1) 보간 수치 기준 (Soft-Bin 연속 보간 %)", "interp_rows"))
    out_lines.append("")
    out_lines.extend(_render_one_table("2) 보기 수치 기준 (객관식 선정 구간 %)", "discrete_rows"))
    return "\n".join(out_lines)


def build_benchmark_tsv(bench_result: dict) -> str:
    """Build Excel / Confluence copy-pasteable TSV containing both Interpolated and Discrete tables."""
    win_gts = bench_result["window_gts"]
    win_cols = [f"창 {i + 1} (GT {int(round(g))}%)" for i, g in enumerate(win_gts)]
    hdr = "\t".join(["기준", "조건", "모델", *win_cols, "평균 오차", "시간", "VRAM", "판정"])
    lines = [hdr]
    for kind_lbl, key in (("보간 수치", "interp_rows"), ("보기 수치", "discrete_rows")):
        for r in bench_result[key]:
            vram_s = f"{r['vram_gb']:.2f} GB" if r["vram_gb"] > 0.0 else "CPU"
            p_cols = [f"{v:.1f}%" for v in r["preds"]]
            lines.append("\t".join([
                kind_lbl,
                r["condition"],
                r["model"],
                *p_cols,
                f"{r['mae']:.1f}%p",
                _format_sec_ko(r["total_ms"]),
                vram_s,
                r["verdict"],
            ]))
    return "\n".join(lines) + "\n"


def render_benchmark_summary_image(bench_result: dict, out_path: Path) -> Path:
    """Render a clean pure-white engineering report PNG showing the 3 windows and both summary tables."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    font_title, uni_ok = _get_card_font(17, bold=True)
    font_sec, _ = _get_card_font(14, bold=True)
    font_th, _ = _get_card_font(13, bold=True)
    font_td_b, _ = _get_card_font(13, bold=True)
    font_td, _ = _get_card_font(13, bold=False)
    font_cap, _ = _get_card_font(12, bold=False)

    bg_white = (255, 255, 255)
    bg_hdr = (243, 244, 246)
    bg_zebra = (250, 251, 252)
    ink_main = (17, 24, 39)
    ink_sub = (75, 85, 99)
    ink_pass = (15, 118, 110)
    ink_fail = (185, 28, 28)
    border_mid = (156, 163, 175)
    border_light = (218, 222, 228)

    win_paths = [Path(p) for p in bench_result["window_paths"]]
    win_gts = bench_result["window_gts"]
    n_win = len(win_paths)

    thumb_h = 190
    thumbs = []
    for wp in win_paths:
        with Image.open(wp) as im_w:
            tp, _ = _fit_panel(im_w.convert("RGB"), target_h=thumb_h)
        thumbs.append(tp)

    pad = 26
    canvas_w = max(1080, sum(t.size[0] for t in thumbs) + 24 * max(0, n_win - 1) + pad * 2)
    n_rows_each = len(bench_result["interp_rows"])
    row_h = 31
    hdr_h = 33
    single_tbl_h = 28 + hdr_h + n_rows_each * row_h + 10
    canvas_h = pad + 42 + 24 + thumb_h + 24 + single_tbl_h * 2 + 20 + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_white)
    cd = ImageDraw.Draw(canvas)

    y = pad
    step_pct = bench_result["step_pct"]
    pass_mae = bench_result["pass_mae"]
    title_s = f"Flowmeter Fill-Level Inspection Summary ({step_pct}% Step Grid, Pass Criterion: Mean Error <= {pass_mae:.1f}%p)"
    cd.text((pad, y), _sanitize_card_text(title_s, uni_ok), fill=ink_main, font=font_title)
    cd.line([(pad, y + 28), (canvas_w - pad, y + 28)], fill=border_mid, width=1)
    y += 42

    # Top row: Window 1, Window 2, Window 3 thumbnails on white
    img_gap = 28
    tot_tw = sum(t.size[0] for t in thumbs) + img_gap * max(0, n_win - 1)
    ix = max(pad, (canvas_w - tot_tw) // 2)
    for idx_w, (tp, gt_w) in enumerate(zip(thumbs, win_gts)):
        cap_w = f"창 {idx_w + 1}: {win_paths[idx_w].name}  (GT {int(round(gt_w))}%)"
        cd.text((ix, y), _sanitize_card_text(cap_w, uni_ok), fill=ink_main, font=font_cap)
        canvas.paste(tp, (ix, y + 22))
        cd.rectangle([ix - 1, y + 21, ix + tp.size[0], y + 22 + thumb_h], outline=border_light, width=1)
        ix += tp.size[0] + img_gap
    y += 22 + thumb_h + 24

    win_hdrs = [f"창 {i + 1} ({g:g}%)" for i, g in enumerate(win_gts)]
    win_frac = 0.30 / float(max(1, n_win))
    col_specs = [
        ("조건", 0.11),
        ("모델", 0.27),
        *[(wh, win_frac) for wh in win_hdrs],
        ("평균 오차", 0.10),
        ("시간", 0.08),
        ("VRAM", 0.08),
        ("판정", 0.06),
    ]

    def _draw_table(y_top: int, sec_title: str, rows: list) -> int:
        cd.text((pad, y_top), _sanitize_card_text(sec_title, uni_ok), fill=ink_main, font=font_sec)
        yt = y_top + 26
        tx0, tx1 = pad, canvas_w - pad
        tw = tx1 - tx0
        cd.rectangle([tx0, yt, tx1, yt + hdr_h], fill=bg_hdr)
        cd.line([(tx0, yt), (tx1, yt)], fill=border_mid, width=1)
        cd.line([(tx0, yt + hdr_h), (tx1, yt + hdr_h)], fill=border_mid, width=1)

        c_xs = []
        ax = tx0 + 10
        for cname, cfrac in col_specs:
            c_xs.append(int(round(ax)))
            cd.text((int(round(ax)), yt + 8), _sanitize_card_text(cname, uni_ok), fill=ink_sub, font=font_th)
            ax += (tw - 20) * cfrac

        ry_cur = yt + hdr_h
        for r_idx, r in enumerate(rows):
            if r_idx % 2 == 1:
                cd.rectangle([tx0, ry_cur + 1, tx1, ry_cur + row_h], fill=bg_zebra)
            vram_s = f"{r['vram_gb']:.2f} GB" if r["vram_gb"] > 0.0 else "CPU"
            cells = [
                r["condition"],
                r["model"],
                *[f"{v:.1f}%" for v in r["preds"]],
                f"{r['mae']:.1f}%p",
                _format_sec_ko(r["total_ms"]),
                vram_s,
                r["verdict"],
            ]
            for ci, c_val in enumerate(cells):
                is_verdict = (ci == len(cells) - 1)
                f_cell = font_td_b if (ci in (0, 1, len(cells) - 4) or is_verdict) else font_td
                col_ink = (ink_pass if c_val == "O" else ink_fail) if is_verdict else ink_main
                cd.text((c_xs[ci], ry_cur + 7), _sanitize_card_text(c_val, uni_ok), fill=col_ink, font=f_cell)
            ry_cur += row_h
            is_group_end = (r_idx + 1 == len(rows)) or (rows[r_idx + 1]["condition"] != r["condition"])
            cd.line([(tx0, ry_cur), (tx1, ry_cur)], fill=border_mid if is_group_end else border_light, width=1)
        return ry_cur + 18

    y = _draw_table(y, f"1. 보간 수치 기준 (Soft-Bin Continuous Interpolation, {step_pct}% Grid)", bench_result["interp_rows"])
    _ = _draw_table(y, f"2. 보기 수치 기준 (Selected Discrete Option, {step_pct}% Grid)", bench_result["discrete_rows"])

    canvas.save(out_p)
    return out_p


def run_fill_benchmark(
    engine: FlowRegDemoEngine,
    window_specs: list,
    step_pct: int,
    out_dir: Path,
    include_baseline: bool = True,
    ref_note: str = DEFAULT_FLOWMETER_NOTE,
    all_refs: bool = False,
    pass_mae: float = 10.0,
    save_cards: bool = True,
    print_each: bool = False,
) -> dict:
    """Run multi-window Zero-Shot + 1-Shot (including Ref==Query 100%->100%) benchmark in one GPU load."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    options = build_fill_step_options(step_pct)
    question = DEFAULT_FILL_QUESTION

    windows = []
    for ws in window_specs:
        s = str(ws).strip()
        if "=" in s and not Path(s).is_file():
            g_str, p_str = s.split("=", 1)
            w_path = resolve_image_path(p_str)
            g_val = resolve_ground_truth_pct(g_str, w_path, is_pct_task=True)
        else:
            w_path = resolve_image_path(s)
            g_val = resolve_ground_truth_pct(None, w_path, is_pct_task=True)
        if g_val is None:
            raise ValueError(f"Cannot infer GT % from '{ws}'; pass as 'GT=path' (e.g. '100=./path/img.jpg').")
        windows.append({"path": w_path, "gt": float(g_val)})

    # Build reference conditions: always '참조 없음' + '100% 참조' (or highest-GT window), plus others if all_refs=True
    conditions = [{"name": "참조 없음", "tag": "zeroshot", "ref_path": None, "ref_labels": None}]
    sorted_by_gt = sorted(windows, key=lambda x: (abs(x["gt"] - 100.0), -x["gt"]))
    ref_candidates = windows if all_refs else [sorted_by_gt[0]]
    seen_ref_paths = set()
    for rc in ref_candidates:
        rp_str = str(rc["path"])
        if rp_str in seen_ref_paths:
            continue
        seen_ref_paths.add(rp_str)
        g_int = int(round(rc["gt"]))
        conditions.append({
            "name": f"{g_int}% 참조",
            "tag": f"oneshot_ref{g_int:03d}",
            "ref_path": [rc["path"]],
            "ref_labels": [_default_ref_label_for_gt(rc["gt"])],
        })

    # 1-pass silent CUDA kernel warm-up so Stage 1 & Stage 2 have fair steady-state timings
    _ = engine.inspect_image(
        query_path=windows[0]["path"],
        ref_path=conditions[-1]["ref_path"],
        question=question,
        options=options,
        ref_labels=conditions[-1]["ref_labels"],
        include_baseline=include_baseline,
        gt=windows[0]["gt"],
        ref_note=ref_note,
    )

    active_slots = engine.get_active_slots(include_baseline=include_baseline)
    interp_rows = []
    discrete_rows = []

    for cond in conditions:
        per_window_reports = []
        for w_idx, w_item in enumerate(windows):
            rep = engine.inspect_image(
                query_path=w_item["path"],
                ref_path=cond["ref_path"],
                question=question,
                options=options,
                ref_labels=cond["ref_labels"],
                include_baseline=include_baseline,
                gt=w_item["gt"],
                ref_note=ref_note,
            )
            per_window_reports.append((w_item, rep))
            saved_card_p = None
            if save_cards:
                q_int = int(round(w_item["gt"]))
                card_name = f"{cond['tag']}_{step_pct}pct_w{w_idx + 1}_gt{q_int:03d}.png"
                saved_card_p = render_demo_card_image(rep, out_dir / card_name)
            if print_each:
                print(format_demo_report(rep, concise=True), flush=True)
                if saved_card_p is not None:
                    print(f" [Saved Individual Demo Image] -> {saved_card_p}\n", flush=True)

        for slot in active_slots:
            m_title = _BENCH_MODEL_TITLES.get(slot.key, slot.label)
            interp_preds = []
            disc_preds = []
            interp_errs = []
            disc_errs = []
            total_ms = 0.0
            max_vram = 0.0

            for w_item, rep in per_window_reports:
                m_res = rep["models"][slot.key]
                c_est = m_res.get("continuous_estimate") or {}
                p_disc = round(float(m_res.get("pred_pct") or 0.0), 1)
                p_int = round(float(c_est.get("expected_pct", p_disc)), 1)
                gt_v = float(w_item["gt"])

                interp_preds.append(p_int)
                disc_preds.append(p_disc)
                interp_errs.append(abs(p_int - gt_v))
                disc_errs.append(abs(p_disc - gt_v))

                telem = m_res.get("telemetry") or {}
                total_ms += float(telem.get("e2e_latency_ms", telem.get("latency_ms", 0.0)))
                max_vram = max(max_vram, float(telem.get("vram_peak_gb", 0.0)))

            mae_int = round(sum(interp_errs) / float(max(1, len(interp_errs))), 1)
            mae_disc = round(sum(disc_errs) / float(max(1, len(disc_errs))), 1)

            interp_rows.append({
                "condition": cond["name"],
                "model": m_title,
                "preds": interp_preds,
                "mae": mae_int,
                "total_ms": round(total_ms, 1),
                "vram_gb": round(max_vram, 2),
                "verdict": "O" if mae_int <= float(pass_mae) else "X",
            })
            discrete_rows.append({
                "condition": cond["name"],
                "model": m_title,
                "preds": disc_preds,
                "mae": mae_disc,
                "total_ms": round(total_ms, 1),
                "vram_gb": round(max_vram, 2),
                "verdict": "O" if mae_disc <= float(pass_mae) else "X",
            })

    result = {
        "step_pct": int(step_pct),
        "pass_mae": float(pass_mae),
        "ref_note": ref_note,
        "window_paths": [str(w["path"]) for w in windows],
        "window_gts": [w["gt"] for w in windows],
        "interp_rows": interp_rows,
        "discrete_rows": discrete_rows,
    }
    tsv_path = out_dir / f"summary_table_{step_pct}pct.tsv"
    json_path = out_dir / f"summary_table_{step_pct}pct.json"
    tsv_path.write_text(build_benchmark_tsv(result), encoding="utf-8")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["saved_files"] = {
        "tsv": str(tsv_path),
        "json": str(json_path),
    }
    return result


class InteractiveSessionState:
    """Sticky session configuration persisted across consecutive GPU inference runs."""

    def __init__(
        self,
        mode="question",
        include_baseline=False,
        question=DEFAULT_OPEN_QUESTION,
        options=None,
        auto_save=True,
        save_target=DEFAULT_AUTO_SAVE_DIR,
    ):
        self.mode = self.normalize_mode(mode)
        self.include_baseline = bool(include_baseline)
        self.question = str(question or DEFAULT_OPEN_QUESTION).strip()
        self.options = dict(options) if options else dict(DEFAULT_MCQ_OPTIONS)
        self.auto_save = bool(auto_save)
        self.save_target = Path(save_target) if save_target is not None else Path(DEFAULT_AUTO_SAVE_DIR)
        self.last_query_path = None
        self.last_ref_path = None
        self.last_ref_labels = None
        self.last_ref_display = "NONE (단일 이미지 모드)"

    @staticmethod
    def normalize_mode(raw_mode: str) -> str:
        s = str(raw_mode or "").strip().lower()
        if s in ("1", "q", "question", "open", "custom_open"):
            return "question"
        if s in ("2", "o", "opt", "options", "question-options", "mcq", "custom_mcq"):
            return "question-options"
        if s in ("3", "a", "auto", "suite", "auto_suite"):
            return "auto"
        raise ValueError(f"Unknown mode '{raw_mode}'. Choose 1 (question), 2 (question-options), or 3 (auto).")

    def effective_question_and_options(self):
        if self.mode == "auto":
            return None, None
        if self.mode == "question":
            return self.question, None
        return self.question, dict(self.options)


def _edit_mode_prompt(state: InteractiveSessionState, input_fn=input):
    print(
        "  [Mode 선택] 1: question (자유 질문)  |  2: question-options (질문 + 객관식 보기)  |  3: auto (자동 불량 종합 진단)",
        flush=True,
    )
    ans = input_fn(f"  > 모드 입력 (1/2/3) [현재: {state.mode}, Enter=유지] : ").strip()
    if ans:
        prev_mode = state.mode
        state.mode = InteractiveSessionState.normalize_mode(ans)
        if state.mode == "question-options" and prev_mode != "question-options" and state.question == DEFAULT_OPEN_QUESTION:
            state.question = DEFAULT_MCQ_QUESTION


def _edit_baseline_prompt(state: InteractiveSessionState, input_fn=input):
    cur = "ON" if state.include_baseline else "OFF"
    ans = input_fn(
        f"  > 순정 Qwen3-VL-8B Baseline 동시 비교 (include-baseline) (y/n) [현재: {cur}, Enter=유지] : "
    ).strip().lower()
    if ans in ("y", "yes", "1", "on", "true"):
        state.include_baseline = True
    elif ans in ("n", "no", "0", "off", "false"):
        state.include_baseline = False
    elif ans:
        raise ValueError("y 또는 n 으로 입력해 주세요 (그냥 Enter 시 기존 설정 유지).")


def _edit_question_prompt(state: InteractiveSessionState, input_fn=input):
    print(f"  [현재 Question] {state.question}", flush=True)
    ans = input_fn("  > 새 질문 입력 [Enter=현재 질문 그대로 유지] : ").strip()
    if ans:
        state.question = ans


def _edit_options_prompt(state: InteractiveSessionState, input_fn=input):
    print("  [현재 등록된 전체 후보 Options (최대 A~Z 26개 — 0%~100% 5% 단위 21개 A~U 완벽 지원)]", flush=True)
    for k_opt, v_opt in state.options.items():
        print(f"    [{k_opt}] {v_opt}", flush=True)
    print(
        "  [보기 입력 방법]\n"
        "    - 5% 단위 자동생성: 5%  (0%, 5%, 10%, ..., 100% 총 21개 보기 A~U 즉시 생성; 10% 또는 20%도 가능)\n"
        "    - 전체 새로 입력 : 약 35% 채움, 약 50% 채움, 약 100% 가득 참  (또는 A:35%, B:50%, C:100%)\n"
        "    - 뒤에 보기 추가 : + 약 75% 채움  (여러 개 추가: + 약 75% 채움, 약 90% 채움)\n"
        "    - 특정 보기 수정 : B:약 55% 채움  |  특정 보기 삭제 : - C",
        flush=True,
    )
    ans = input_fn("  > 보기 입력/추가/삭제 [Enter=현재 보기 그대로 유지] : ").strip()
    if ans:
        state.options = apply_options_edit(state.options, ans)
        print(f"  [업데이트된 전체 보기] {format_options_inline(state.options)}", flush=True)


def run_setup_wizard(state: InteractiveSessionState, input_fn=input):
    """Initial / on-demand interactive configuration wizard (pressing Enter keeps every existing value)."""
    print("-" * 104, flush=True)
    print("  [초기/세션 설정 마법사] 각 항목을 설정하세요 (수정하지 않고 그냥 Enter를 누르면 현재 값 유지)", flush=True)
    _edit_mode_prompt(state, input_fn=input_fn)
    _edit_baseline_prompt(state, input_fn=input_fn)
    if state.mode in ("question", "question-options"):
        _edit_question_prompt(state, input_fn=input_fn)
    if state.mode == "question-options":
        _edit_options_prompt(state, input_fn=input_fn)
    print("-" * 104, flush=True)


def _print_sticky_status_bar(engine: FlowRegDemoEngine, state: InteractiveSessionState):
    active_labels = "  |  ".join(s.label for s in engine.get_active_slots(include_baseline=state.include_baseline))
    print("\n" + "+" + "-" * 102 + "+", flush=True)
    print(
        f"|  Mode: {state.mode:<17} | Include-Baseline: {'ON ' if state.include_baseline else 'OFF'} "
        f"| Auto-Save: {'ON -> ' + str(state.save_target) + '/<timestamp>.png' if state.auto_save else 'OFF'}",
        flush=True,
    )
    print(f"|  Active GPU Models : {active_labels}", flush=True)
    if state.mode in ("question", "question-options"):
        print(f"|  Sticky Question   : {state.question}", flush=True)
    if state.mode == "question-options":
        print(f"|  Candidate Options : {format_options_inline(state.options)}", flush=True)
    if state.last_query_path is not None:
        print(f"|  Previous Input    : {state.last_query_path}", flush=True)
        print(f"|  Previous Ref(s)   : {state.last_ref_display}", flush=True)
    print(
        "|  언제든 설정 변경  : [m] 모드변경  [q] 질문수정  [o] 전체보기확인/수정  [b] Baseline 토글  [r] Ref만교체실행  [s] 전체설정  [exit] 종료",
        flush=True,
    )
    print("+" + "-" * 102 + "+", flush=True)


def _format_ref_display(ref_path, ref_labels) -> str:
    if ref_path is None:
        return "NONE (단일 이미지 모드)"
    r_list = list(ref_path) if isinstance(ref_path, (list, tuple)) else [ref_path]
    lbls = list(ref_labels or [])
    out = []
    for i, rp in enumerate(r_list):
        lb = lbls[i] if (i < len(lbls) and lbls[i]) else ""
        out.append(f"[{lb}] {rp}" if lb else str(rp))
    return "  |  ".join(out)


def _prompt_and_update_reference(state: InteractiveSessionState, args, query_path: Path, input_fn=input):
    ref_hint = f"Enter=이전 유지 ({state.last_ref_display})" if state.last_query_path is not None else "Enter=참조 없음(단일 이미지)"
    raw_ref = input_fn(
        f"[2] Reference 이미지 경로 ('라벨=경로' 또는 여러장 콤마구분, 'none'=참조해제, {ref_hint}) > "
    ).strip()
    if not raw_ref:
        if state.last_query_path is not None:
            return state.last_ref_path, state.last_ref_labels
        if args.auto_mmad_ref:
            auto_r = lookup_auto_mmad_reference(
                query_path, mmad_images_root=args.mmad_images, mmad_json_path=args.mmad_json
            )
            return auto_r, None
        return None, None

    if raw_ref.lower() in ("none", "null", "-", "clear", "off", "0"):
        return None, None

    ref_tokens = _split_terminal_ref_tokens(raw_ref)
    return parse_reference_specs(ref_tokens, mmad_images_root=args.mmad_images)


def run_interactive_loop(engine: FlowRegDemoEngine, args, input_fn=input, run_wizard=None):
    """GPU-resident interactive SSH terminal session with sticky settings, live metrics, and timestamped auto-save."""
    if input_fn is input:
        _setup_terminal_readline()

    init_opts = parse_cli_options(args.options) if args.options else None
    if getattr(args, "mode", None):
        init_mode = args.mode
    elif init_opts is not None:
        init_mode = "question-options"
    else:
        init_mode = "question"

    init_question = args.question or (
        DEFAULT_MCQ_QUESTION if InteractiveSessionState.normalize_mode(init_mode) == "question-options" else DEFAULT_OPEN_QUESTION
    )
    save_target = args.save_vis if args.save_vis is not None else getattr(args, "save_dir", DEFAULT_AUTO_SAVE_DIR)
    auto_save = not bool(getattr(args, "no_auto_save", False))

    state = InteractiveSessionState(
        mode=init_mode,
        include_baseline=bool(args.include_baseline),
        question=init_question,
        options=init_opts,
        auto_save=auto_save,
        save_target=save_target,
    )

    print("=" * 104, flush=True)
    print("  FlowReg & Cascaded-FlowGRPO Interactive GPU Terminal (Model Resident in VRAM — Zero Reload)", flush=True)
    print(f"  Device        : {engine.device}  |  Tab 키 경로 자동완성 지원", flush=True)
    print("  Loaded Pool   : " + "  |  ".join([engine.baseline_slot.label] + [s.label for s in engine.slots if s.key != "baseline"]), flush=True)
    print("=" * 104, flush=True)

    do_wizard = (not getattr(args, "no_wizard", False)) if run_wizard is None else bool(run_wizard)
    if do_wizard:
        try:
            run_setup_wizard(state, input_fn=input_fn)
        except EOFError:
            return state
        except KeyboardInterrupt:
            print("\n  [초기 설정 건너뜀 — 기본 설정으로 시작합니다.]", flush=True)
        except Exception as exc:
            print(f"  [설정 입력 오류 — 기본값 유지] {exc}", flush=True)

    while True:
        _print_sticky_status_bar(engine, state)
        q_hint = f" [Enter=이전 Input 유지: {Path(state.last_query_path).name}]" if state.last_query_path else ""
        try:
            raw_line = input_fn(
                f"[1] Input 이미지 경로 (또는 설정 명령 m/q/o/b/r/s/exit){q_hint} > "
            ).strip()
        except EOFError:
            print("\n  [세션 종료]", flush=True)
            break
        except KeyboardInterrupt:
            print("\n  [입력 취소 — 모델은 GPU VRAM에 그대로 유지됩니다. 종료하려면 'exit' 입력]", flush=True)
            continue

        cmd_low = raw_line.lower()
        if cmd_low in ("exit", "quit", "/exit", "/quit"):
            print("  [세션 종료]", flush=True)
            break

        if cmd_low in ("h", "?", "help", "/help"):
            print(
                "  [명령어 안내]\n"
                "    m : 모드 변경 (1: question / 2: question-options / 3: auto)\n"
                "    q : 질문(Question) 수정 (Enter 시 기존 질문 유지)\n"
                "    o : 전체 후보 보기(Options) 목록 확인 및 수정 (question-options 모드로 전환/유지)\n"
                "    b : include-baseline (Qwen3-VL-8B 순정 비교) ON/OFF 즉시 토글 (재로딩 없음)\n"
                "    r : 현재 Input 이미지는 그대로 두고 Reference 이미지만 바꿔서 즉시 재실행\n"
                "    s : 전체 설정 마법사 다시 열기\n"
                "    exit : 프로그램 종료",
                flush=True,
            )
            continue

        try:
            if cmd_low in ("m", "/mode", "mode"):
                _edit_mode_prompt(state, input_fn=input_fn)
                if state.mode in ("question", "question-options"):
                    _edit_question_prompt(state, input_fn=input_fn)
                if state.mode == "question-options":
                    _edit_options_prompt(state, input_fn=input_fn)
                continue
            if cmd_low in ("q", "/question", "question"):
                _edit_question_prompt(state, input_fn=input_fn)
                continue
            if cmd_low in ("o", "/options", "options") or cmd_low.startswith("o ") or raw_line.startswith("+"):
                if state.mode != "question-options" and state.question == DEFAULT_OPEN_QUESTION:
                    state.question = DEFAULT_MCQ_QUESTION
                state.mode = "question-options"
                inline_opt_arg = ""
                if cmd_low.startswith("o "):
                    inline_opt_arg = raw_line[2:].strip()
                elif raw_line.startswith("+"):
                    inline_opt_arg = raw_line
                if inline_opt_arg:
                    state.options = apply_options_edit(state.options, inline_opt_arg)
                    print(f"  [업데이트된 전체 보기] {format_options_inline(state.options)}", flush=True)
                else:
                    _edit_options_prompt(state, input_fn=input_fn)
                continue
            if cmd_low in ("b", "/baseline", "baseline"):
                state.include_baseline = not state.include_baseline
                print(
                    f"  [Include-Baseline 토글 완료] -> {'ON (Baseline 동시 비교)' if state.include_baseline else 'OFF'} (GPU 재로딩 0초)",
                    flush=True,
                )
                continue
            if cmd_low in ("s", "/setup", "setup"):
                run_setup_wizard(state, input_fn=input_fn)
                continue

            if cmd_low in ("r", "/ref", "ref"):
                if state.last_query_path is None:
                    print("  [안내] 먼저 [1] Input 이미지 경로를 1회 이상 입력해 주세요.", flush=True)
                    continue
                q_path = state.last_query_path
                r_path, r_labels = _prompt_and_update_reference(state, args, q_path, input_fn=input_fn)
            elif not raw_line:
                if state.last_query_path is None:
                    continue
                q_path = state.last_query_path
                r_path, r_labels = _prompt_and_update_reference(state, args, q_path, input_fn=input_fn)
            else:
                # Allow either `<query_path>` alone (then prompt for `[2] Reference`) OR `<query_path> <ref_spec...>` inline
                inline_parts = []
                try:
                    inline_parts = shlex.split(raw_line)
                except ValueError:
                    inline_parts = [raw_line]

                # First check if the whole line is a single existing file path (e.g. path containing spaces)
                single_path = None
                try:
                    single_path = resolve_image_path(raw_line, mmad_images_root=args.mmad_images)
                except FileNotFoundError:
                    single_path = None

                if single_path is not None or len(inline_parts) <= 1:
                    q_path = single_path or resolve_image_path(inline_parts[0], mmad_images_root=args.mmad_images)
                    r_path, r_labels = _prompt_and_update_reference(state, args, q_path, input_fn=input_fn)
                else:
                    q_path = resolve_image_path(inline_parts[0], mmad_images_root=args.mmad_images)
                    if len(inline_parts) == 2 and inline_parts[1].lower() in ("none", "null", "-", "clear", "off", "0"):
                        r_path, r_labels = None, None
                    else:
                        r_path, r_labels = parse_reference_specs(inline_parts[1:], mmad_images_root=args.mmad_images)

            state.last_query_path = q_path
            state.last_ref_path = r_path
            state.last_ref_labels = r_labels
            state.last_ref_display = _format_ref_display(r_path, r_labels)

            eff_q, eff_opts = state.effective_question_and_options()
            rep = engine.inspect_image(
                query_path=q_path,
                ref_path=r_path,
                question=eff_q,
                options=eff_opts,
                lang=args.lang,
                max_new_tokens=args.max_new_tokens,
                adaptive_margin=args.adaptive_margin,
                ref_labels=r_labels,
                include_baseline=state.include_baseline,
                gt=getattr(args, "gt", None),
                ref_note=getattr(args, "ref_note", None),
            )
            use_concise = bool(getattr(args, "concise", False) or getattr(args, "fill_step", None) is not None) and not bool(getattr(args, "verbose", False))
            print(format_demo_report(rep, use_color=(input_fn is input and _stdout_supports_color()), concise=use_concise), flush=True)

            if state.auto_save:
                ts_vis_path = build_timestamped_vis_path(state.save_target, prefix="demo")
                saved_p = render_demo_card_image(rep, ts_vis_path)
                print(f"  [Auto-Saved Timestamped Visual Card] -> {saved_p}", flush=True)
        except KeyboardInterrupt:
            print("\n  [실행 취소 — GPU 모델 유지 중]", flush=True)
        except Exception as exc:
            print(f"  [Error] {exc}", flush=True)

    return state


def build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", type=str, default=None, help="검사할 제품 이미지 경로 (파일 경로 또는 data/mmad 상대 경로)")
    p.add_argument("--ref", nargs="+", default=None,
                   help="선택 사항: 1~N개 참조 이미지 경로 (단독 경로 또는 '영문상태설명=파일경로' 형식 지원, 생략 시 제로샷)")
    p.add_argument("--ref-note", type=str, default=None,
                   help="선택 사항: 참조 이미지 및 도메인 물리 규칙 영문 부연 설명 (예: 'In this flowmeter, the bright region indicates filled liquid.')")
    p.add_argument("--run-tag", type=str, default=None,
                   help="저장 하위 폴더 태그 (예: '261230_002' 또는 'auto' 지정 시 runs/demo_out/YYMMDD_0xx 폴더에 저장)")
    p.add_argument("--auto-mmad-ref", action="store_true", default=False,
                   help="--ref 미지정 시 MMAD 소속 이미지면 mmad.json의 similar 정상 참조를 자동 매칭")
    p.add_argument("--interactive", action="store_true", default=False,
                   help="모델을 GPU VRAM에 상주시킨 채 input/ref 이미지와 모드를 실시간 변경·테스트하는 터미널 대화형 모드")
    p.add_argument("--mode", choices=("question", "question-options", "options", "auto"), default=None,
                   help="초기 검사 모드 선택 (question: 자유 질문, question-options: 객관식 후보 보기, auto: 자동 종합 불량 진단)")
    p.add_argument("--no-wizard", action="store_true", default=False,
                   help="--interactive 시작 시 초기 설정 마법사를 건너뛰고 즉시 이미지 입력 프롬프트로 진입")

    p.add_argument("--question", type=str, default=None,
                   help="선택 사항: 직접 물어볼 질문 (미지정 시 모드별 기본 질문 또는 자동 진단 실행)")
    p.add_argument("--options", nargs="+", default=None,
                   help="선택 사항: 객관식 보기 (최대 A~Z 26개 지원; 예: --options 'A:0%%' 'B:5%%' ... 'U:100%%')")
    p.add_argument("--fill-step", type=int, default=None,
                   help="유량/충전율 0%%~100%% 등간격 객관식 보기 자동 생성 (예: --fill-step 5 또는 --fill-step 10)")
    p.add_argument("--bench-windows", nargs="+", default=None,
                   help="다중 창 일괄 비교표 모드 (예: --bench-windows ./data/gtr_demo/100_circle.jpg ./data/gtr_demo/035_circle.jpg ./data/gtr_demo/050_circle.jpg)")
    p.add_argument("--bench-steps", nargs="+", type=int, default=None,
                   help="--bench-windows 실행 시 테스트할 %% 간격 목록 (예: --bench-steps 5 10)")
    p.add_argument("--bench-all-refs", action="store_true", default=False,
                   help="--bench-windows 실행 시 참조 없음 + 100%% 참조 외에 35%% 참조, 50%% 참조 조건까지 모두 표에 포함")
    p.add_argument("--pass-mae", type=float, default=10.0,
                   help="--bench-windows 판정(O/X) 평균 오차 기준 %%p (기본값: 10.0%%p 이하 시 O)")
    p.add_argument("--no-ref-note", action="store_true", default=False,
                   help="--bench-windows 실행 시 기본 영문 유량계 도메인 설명 주입 비활성화")
    p.add_argument("--gt", type=str, default=None,
                   help="선택 사항: 실제 정답 수위/GT %% (예: --gt 35; 미지정 시 035_circle.jpg 같은 파일명에서 자동 추출)")
    p.add_argument("--concise", action="store_true", default=False,
                   help="터미널에 PRED, GT, 오차, 추론시간, VRAM 핵심 요약표만 간명하게 출력 (--fill-step 사용 시 기본 활성)")
    p.add_argument("--verbose", action="store_true", default=False,
                   help="--fill-step 사용 시에도 전체 보기별 상세 확률 바를 터미널에 함께 출력")
    p.add_argument("--lang", choices=("en", "ko"), default="ko",
                   help="종합 자유 소견 출력 언어 (기본값 ko: 한국어 소견 출력; 객관식·<think>는 학습 규격 유지)")

    p.add_argument("--base", type=Path, default=DEFAULT_BASE_MODEL, help="Qwen3-VL-8B-Instruct 백본 경로")
    p.add_argument("--flowreg", type=str, default=str(DEFAULT_FLOWREG_CKPT),
                   help="1단계 FlowReg (81.97%%) 체크포인트 경로 ('none' 입력 시 비활성)")
    p.add_argument("--cascaded", type=str, default=str(DEFAULT_CASCADED_CKPT),
                   help="2단계 Cascaded-FlowGRPO 체크포인트 경로 (학습 중이면 최신 스테이지 자동 로드, 없으면 자동 생략)")
    p.add_argument("--include-baseline", action="store_true", default=False,
                   help="순정 Qwen3-VL-8B Baseline 결과도 함께 나란히 비교 출력 (추가 VRAM 0 MB, 세션 중 'b'로 토글 가능)")
    p.add_argument("--strict-ckpts", action="store_true", default=False,
                   help="지정한 두 체크포인트가 모두 정확히 존재하지 않으면 즉시 에러 종료")

    p.add_argument("--max-pixels", type=int, default=1003520, help="~1MP 표준 해상도 예산 (EMIT/EGVLR/FlowReg 동일)")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--adaptive-margin", type=float, default=0.22)
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--mmad-images", type=Path, default=DEFAULT_MMAD_IMAGES)
    p.add_argument("--mmad-json", type=Path, default=DEFAULT_MMAD_JSON)
    p.add_argument("--save-dir", type=Path, default=DEFAULT_AUTO_SAVE_DIR,
                   help="자동 시간명 이미지 저장 기본 폴더 (기본값: runs/demo_out -> demo_YYYYMMDD_HHMMSS_mmm.png)")
    p.add_argument("--no-auto-save", action="store_true", default=False,
                   help="자동 시간명 결과 이미지(.png) 저장을 비활성화")
    p.add_argument("--save-vis", type=Path, default=None,
                   help="시각화 비교 카드(.png) 저장 폴더 또는 접두 파일 경로 (자동으로 시간명 타임스탬프 부여)")
    p.add_argument("--save-json", type=Path, default=None, help="구조화된 추론 결과(.json) 저장 경로")
    return p


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.interactive and not args.image and not args.bench_windows:
        parser.error("Provide --image <query_image_path>, --bench-windows <w1 w2 w3>, or --interactive.")

    if args.bench_windows:
        if not args.include_baseline:
            args.include_baseline = True
        engine = FlowRegDemoEngine.from_checkpoints(
            base_dir=args.base,
            flowreg_ckpt=args.flowreg,
            cascaded_ckpt=args.cascaded,
            include_baseline=args.include_baseline,
            max_pixels=args.max_pixels,
            attn_impl=args.attn_impl,
            strict_ckpts=args.strict_ckpts,
        )
        run_out_dir = resolve_dated_run_dir(
            args.save_dir,
            run_tag=args.run_tag if args.run_tag else "auto",
            min_index=2,
        )
        steps_list = list(args.bench_steps) if args.bench_steps else ([int(args.fill_step)] if args.fill_step else [5, 10])
        eff_note = "" if args.no_ref_note else (args.ref_note if args.ref_note is not None else DEFAULT_FLOWMETER_NOTE)
        print(f"  [Unified Output Folder] -> {run_out_dir}", flush=True)
        for st_pct in steps_list:
            bres = run_fill_benchmark(
                engine=engine,
                window_specs=args.bench_windows,
                step_pct=int(st_pct),
                out_dir=run_out_dir,
                include_baseline=args.include_baseline,
                ref_note=eff_note,
                all_refs=bool(args.bench_all_refs),
                pass_mae=float(args.pass_mae),
                save_cards=(not args.no_auto_save),
                print_each=True,
            )
            print("\n" + format_benchmark_dual_tables(bres), flush=True)
            print(
                f"  [Saved {st_pct}% Summary Text] TSV: {bres['saved_files']['tsv']}  |  JSON: {bres['saved_files']['json']}\n",
                flush=True,
            )
        return 0

    if args.fill_step is not None and not args.options:
        cli_options = build_fill_step_options(args.fill_step)
        if not args.question:
            args.question = DEFAULT_FILL_QUESTION
        args.options = [f"{k}:{v}" for k, v in cli_options.items()]
    else:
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

    if args.run_tag:
        run_sub = resolve_dated_run_dir(args.save_dir, run_tag=args.run_tag, min_index=2)
        args.save_dir = run_sub
        if args.save_vis is not None and not args.save_vis.is_absolute() and len(args.save_vis.parts) == 1:
            args.save_vis = run_sub / args.save_vis

    if args.interactive and not args.image:
        run_interactive_loop(engine, args)
        return 0

    q_path = resolve_image_path(args.image, mmad_images_root=args.mmad_images)
    r_path, r_labels = parse_reference_specs(args.ref, mmad_images_root=args.mmad_images) if args.ref else (None, None)
    if r_path is None and args.auto_mmad_ref:
        r_path = lookup_auto_mmad_reference(
            q_path, mmad_images_root=args.mmad_images, mmad_json_path=args.mmad_json
        )

    eff_q = args.question
    eff_opts = cli_options
    if args.mode is not None:
        norm_m = InteractiveSessionState.normalize_mode(args.mode)
        if norm_m == "auto":
            eff_q, eff_opts = None, None
        elif norm_m == "question":
            eff_q = eff_q or DEFAULT_OPEN_QUESTION
            eff_opts = None
        elif norm_m == "question-options":
            eff_q = eff_q or DEFAULT_MCQ_QUESTION
            eff_opts = eff_opts or dict(DEFAULT_MCQ_OPTIONS)

    report = engine.inspect_image(
        query_path=q_path,
        ref_path=r_path,
        question=eff_q,
        options=eff_opts,
        lang=args.lang,
        max_new_tokens=args.max_new_tokens,
        adaptive_margin=args.adaptive_margin,
        ref_labels=r_labels,
        include_baseline=args.include_baseline,
        gt=args.gt,
        ref_note=args.ref_note,
    )
    use_concise = bool(args.concise or args.fill_step is not None) and (not bool(args.verbose))
    print(format_demo_report(report, use_color=_stdout_supports_color(), concise=use_concise), flush=True)

    if args.save_vis is not None or not args.no_auto_save:
        vis_target = build_timestamped_vis_path(
            args.save_vis if args.save_vis is not None else args.save_dir,
            prefix="demo",
        )
        vis_p = render_demo_card_image(report, vis_target)
        print(f"  [Auto-Saved Timestamped Visual Card] -> {vis_p}", flush=True)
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
