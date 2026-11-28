"""Tianchi QA and per-generated-item evidence verification."""
import hashlib
import json
import math
import random
import re


REGIONS = ("top left", "top center", "top right", "middle left", "center",
           "middle right", "bottom left", "bottom center", "bottom right")
BOX = re.compile(r"<evidence>\s*defect\s*\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]\s*</evidence>")
NONE = re.compile(r"<evidence>\s*none\s*</evidence>")
ANSWER = re.compile(r"<answer>\s*([A-D])\s*</answer>")
GUIDE = ("Report up to three distinct visible defect regions before the choice. "
         "For each use <evidence>defect [x1,y1,x2,y2]</evidence> with integer "
         "corners in 0..1000 in the inspection image. If none is visible use "
         "<evidence>none</evidence>. Finish with <answer>LETTER</answer>.")


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w*h / (area(a) + area(b) - w*h)


def example(row, epoch=0):
    from pathlib import Path
    name = Path(row["image"]).name
    key = int.from_bytes(hashlib.sha256((row["group"] + "/" + name).encode()).digest()[:8], "big")
    rng = random.Random(key + epoch)
    boxes = sorted({tuple(b) for b in row["boxes"]}, key=lambda b: (-area(b), b))
    kind = (key + epoch) % 3
    if kind == 0:
        question = "Does the inspection image contain a visible manufacturing defect?"
        choices = ["Yes", "No"]
        truth = choices[0 if boxes else 1]
    elif kind == 1:
        question = "How many distinct annotated defect regions are visible in the inspection image?"
        choices = ["None", "One", "Two", "Three or more"]
        truth = choices[min(len(boxes), 3)]
    else:
        question = ("Divide the inspection image into a 3 by 3 grid. Which cell contains "
                    "the center of the largest defect bounding box? If there is no visible "
                    "defect, select No defect. Break area ties by the smallest x1, then y1, x2, y2.")
        if boxes:
            x1, y1, x2, y2 = boxes[0]
            col, line = min(2, 3 * (x1+x2) // 2000), min(2, 3 * (y1+y2) // 2000)
            truth = REGIONS[3*line + col]
            cells = [truth] + rng.sample([s for s in REGIONS if s != truth], 2)
        else:
            truth = "No defect"
            cells = rng.sample(REGIONS, 3)
        choices = ["No defect", *cells]
    rng.shuffle(choices)
    options = dict(zip("ABCD", choices))
    gold = next(k for k, v in options.items() if v == truth)
    spans = ["<evidence>defect " + json.dumps(b, separators=(",", ":")) + "</evidence>" for b in boxes[:3]]
    target = "\n".join((spans or ["<evidence>none</evidence>"]) + [f"<answer>{gold}</answer>"])
    return question, options, gold, target


def messages(row, question, options, direct=False):
    opts = "\n".join(f"{k}. {v}" for k, v in options.items())
    guide = "Reply with the option letter only." if direct else GUIDE
    return [{"role": "user", "content": [
        {"type": "text", "text": "Inspect the product using this normal reference image."},
        {"type": "image", "image": row["ref"]},
        {"type": "text", "text": "Here is the product image to inspect."},
        {"type": "image", "image": row["image"]},
        {"type": "text", "text": f"{question}\n{opts}\n{guide}"},
    ]}]


def parse(text, options):
    items = []
    for match in BOX.finditer(text):
        a, b, c, d = map(int, match.groups())
        if 0 <= a < c <= 1000 and 0 <= b < d <= 1000:
            items.append((match.start(), match.end(), (a, b, c, d)))
    answers = list(ANSWER.finditer(text))
    pred = answers[0][1] if len(answers) == 1 and answers[0][1] in options else None
    fmt = False
    if pred is not None and not text[answers[0].end():].strip():
        prefix = text[:answers[0].start()].strip()
        fmt = bool(NONE.fullmatch(prefix)) or (
            1 <= len(items) <= 3 and len(items) == len(list(BOX.finditer(prefix)))
            and not BOX.sub("", prefix).strip()
        )
    return pred, fmt, items


def grade(tokenizer, sampled_ids, row, gold, options, judge=None, verify=True):
    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    text = decode(sampled_ids)
    pred, fmt, items = parse(text, options)
    correct = int(pred == gold)
    gates = [0] * len(sampled_ids)
    stats = dict(correct=correct, format=int(fmt), n_items=len(items),
                 n_supported=0, n_unsupported=0, n_unjudged=0)
    if verify and items:
        # Match the sampled token boundaries, even when generation picks a
        # non-canonical BPE segmentation. Boundary-crossing tokens stay neutral.
        ends = [0] + [len(decode(sampled_ids[:n])) for n in range(1, len(sampled_ids)+1)]
        for start, end, box in items:
            if judge is None:
                supported = any(iou(box, gt) >= 0.5 for gt in row["boxes"])
            else:
                supported = judge(row["image"], box)
            if supported is None:
                stats["n_unjudged"] += 1
                continue
            stats["n_supported" if supported else "n_unsupported"] += 1
            for t, (left, right) in enumerate(zip(ends, ends[1:])):
                if start <= left < right <= end:
                    gates[t] = 1 if supported else -1
    return 0.9*correct + 0.1*int(fmt), gates, stats


class FrozenJudge:
    def __init__(self, checkpoint):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint, torch_dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="sdpa", local_files_only=True,
        ).requires_grad_(False).eval()

    def __call__(self, path, box):
        import torch
        from PIL import Image, ImageDraw
        with Image.open(path) as im:
            im = im.convert("RGB")
        w, h = im.size
        x1, y1 = min(w-1, box[0]*w//1000), min(h-1, box[1]*h//1000)
        x2, y2 = max(x1, math.ceil(box[2]*w/1000)-1), max(y1, math.ceil(box[3]*h/1000)-1)
        # Mark the full image first, then retain context on every side.
        ImageDraw.Draw(im).rectangle((x1,y1,x2,y2), outline="red", width=1)
        px, py = max(64, (x2-x1+1)//2), max(64, (y2-y1+1)//2)
        crop = im.crop((max(0,x1-px), max(0,y1-py), min(w,x2+px+1), min(h,y2+py+1)))
        scale = min(2.0, 768/max(crop.size))
        crop = crop.resize((max(1, round(crop.width*scale)), max(1, round(crop.height*scale))),
                           Image.Resampling.BICUBIC)
        msg = [{"role":"user", "content":[{"type":"image"},
            {"type":"text", "text":"Inspect the fabric inside the red rectangle. "
             "Does it show a visible manufacturing defect? Ignore the red line itself. Reply Yes or No."}]}]
        prompt = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inp = self.processor(text=[prompt], images=[crop], return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inp, do_sample=False, num_beams=1, max_new_tokens=8)
        response = self.processor.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        match = re.match(r"^(yes|no)\b", response, re.I)
        return match[1].lower() == "yes" if match else None
