"""Industrial box adaptation of CycleGRPO (Zhang et al., ECCV 2026, section 3).

Each caption and its K grounding samples come from the current LoRA policy.
The industrial study shares the clipped, token-averaged optimizer with the
other arms; this is not an official checkpoint or the original training run.
"""
from collections import Counter
import json
import re

from task import iou


CAPTION_PROMPT = (
    "Describe the manufacturing defect inside the cyan outline so that another inspector "
    "can find it in an unmarked copy of this photograph. Write one concise English "
    "description of its visible appearance. Do not mention the outline or give numerical coordinates."
)
GROUND_PROMPT = (
    "Find the defect described below in this unmarked inspection photograph. "
    "Return one JSON array [x1, y1, x2, y2] for its tight bounding box. "
    "Use integer coordinates from 0 to 1000 relative to the full image, x increasing right, "
    "y increasing down.\nDefect description: "
)
COORDINATES = re.compile(
    r"\d+(?:\.\d+)?(?:\s*[,;]\s*\d+(?:\.\d+)?){3}"
    r"|[\[(]\s*\d+\s*,\s*\d+\s*[\])]\s*(?:to|and|[-,;])?\s*[\[(]\s*\d+\s*,\s*\d+\s*[\])]",
    flags=re.I,
)


def parse_box(text):
    """Accept just one box, including the common Qwen bbox_2d JSON wrapper."""
    text = text.strip()
    fence = re.fullmatch(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60", text, re.I | re.S)
    try:
        box = json.loads(fence[1] if fence else text)
    except (ValueError, RecursionError):
        return None
    if isinstance(box, list) and len(box) == 1 and isinstance(box[0], dict):
        box = box[0]
    if isinstance(box, dict):
        if not set(box) <= {"bbox_2d", "label"}:
            return None
        box = box.get("bbox_2d")
    if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
        return None
    x1, y1, x2, y2 = box
    return box if 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000 else None


def caption_and_reference(photo, target):
    """Mark only the caption-stage image; score against the tight unpadded target."""
    from PIL import ImageDraw

    w, h = photo.size
    if len(target) != 4 or any(type(value) is not int for value in target):
        raise ValueError(f"Expected an original-pixel xyxy box, got {target}")
    x1, y1, x2, y2 = target
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"Box {target} is outside original image size {photo.size}")
    marked = photo.copy()
    line = max(1, round(min(w, h) / 512))
    outline = (max(0, x1 - line), max(0, y1 - line), min(w - 1, x2 + line - 1),
               min(h - 1, y2 + line - 1))
    ImageDraw.Draw(marked).rectangle(outline, outline=(0, 255, 255), width=line)
    # Preserve sub-unit widths for small targets. Only generated boxes are quantized.
    gold = [1000*x1/w, 1000*y1/h, 1000*x2/w, 1000*y2/h]
    return marked, gold


def encode(processor, photo, text):
    content = [{"type": "image"}, {"type": "text", "text": text}]
    chat = processor.apply_chat_template([{"role": "user", "content": content}],
                                         tokenize=False, add_generation_prompt=True)
    return processor(text=[chat], images=[photo], return_tensors="pt").to("cuda:0")


def cycle_credit(scores):
    """Standardize captions per region and localizations within each caption's samples."""
    from morphology_grpo import advantages

    caption_rewards = [sum(children) / len(children) for children in scores]
    box_rewards = [[parent * iou_value for iou_value in children]
                   for children, parent in zip(scores, caption_rewards)]
    return caption_rewards, box_rewards, advantages(caption_rewards), [advantages(group) for group in box_rewards]


def group_step(args, actor, processor, rows, optimizer, params, sampling, verifying):
    from PIL import Image
    from cycle_optimization import update_samples
    from train_policy import generate

    if args.grounding_rollouts < 2 or args.group_size < 2:
        raise ValueError("CycleGRPO requires at least two caption and two grounding rollouts per group")
    samples, stats = [], Counter()
    for row in rows:
        with Image.open(row["original_image"]) as source:
            if list(source.size) != list(row["original_size"]):
                raise ValueError(f"Original dimensions changed: {row['original_image']}")
            photo = source.convert("RGB")
        marked, gold = caption_and_reference(photo, row["target_box"])
        cap_input = encode(processor, marked, CAPTION_PROMPT)
        caps = generate(actor, cap_input, sampling, args.group_size, args.rollout_chunk)
        scores, loc_samples = [], []
        for ids in caps:
            caption = processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            usable = bool(caption) and COORDINATES.search(caption) is None
            stats["valid_captions"] += int(usable)
            stats["caption_tokens"] += len(ids)
            # No gold box, overlay, type label or mask is exposed to the inverse prompt.
            # An invalid caption still consumes its K rollouts, all with zero reward.
            loc_input = encode(processor, photo, GROUND_PROMPT + (caption if usable else "(unspecified)"))
            predictions = generate(actor, loc_input, sampling, args.grounding_rollouts, args.rollout_chunk)
            child_ious = []
            for box_ids in predictions:
                box = parse_box(processor.decode(box_ids, skip_special_tokens=True))
                score = iou(gold, box) if usable and box is not None else 0.0
                child_ious.append(score)
                stats["grounding_tokens"] += len(box_ids)
                stats["parseable_boxes"] += int(box is not None)
                stats["positive_iou_rollouts"] += int(score > 0)
            scores.append(child_ious)
            loc_samples.append((loc_input, predictions))
        cap_r, loc_r, cap_adv, loc_adv = cycle_credit(scores)
        stats["groups"] += 1
        stats["caption_rollouts"] += len(caps)
        stats["caption_reward_sum"] += sum(cap_r)
        stats["flat_caption_groups"] += int(not any(cap_adv))
        samples.extend((cap_input, ids, a) for ids, a in zip(caps, cap_adv) if a)
        for (loc_input, box_ids), rewards, weights in zip(loc_samples, loc_r, loc_adv):
            stats["grounding_rollouts"] += len(rewards)
            stats["localization_reward_sum"] += sum(rewards)
            stats["flat_grounding_groups"] += int(not any(weights))
            samples.extend((loc_input, ids, a) for ids, a in zip(box_ids, weights) if a)

    total_tokens = stats["caption_tokens"] + stats["grounding_tokens"]
    stats["rollouts"] = stats["caption_rollouts"] + stats["grounding_rollouts"]
    grad, updates = update_samples(args, actor, optimizer, params, samples, total_tokens)
    stats["optimizer_updates"] = updates
    return dict(grade_sums=dict(stats), grad_norm=grad, generated_tokens=total_tokens,
                reward_mean=(stats["caption_reward_sum"] + stats["localization_reward_sum"]) / stats["rollouts"])
