"""Read-only Exp C replay for the offline MMAD demo.

Query maps use a per-image display scale. Patch runs expose the actual
spatial readout, including its fallback, instead of the L0 comparison.
SpatialApertureHead predicts an internal zoom region, not a detector box.
"""
from contextlib import closing, contextmanager
import json
import math
from pathlib import Path
import sqlite3


def require(ok, message):
    if not ok:
        raise ValueError(message)


class _Capture:
    """Observe the successful generate() prefill without a second forward pass."""
    snapshot = None

    @contextmanager
    def _hooks(self, ctx):
        self.snapshot = None
        with super()._hooks(ctx):
            yield ctx
        if ctx.get("_prefill_done"):
            self.snapshot = {k: ctx.get(k) for k in (
                "vis_saliency", "vis_roles_compact", "vis_mask_compact", "span_grids", "spatial_pred")}


def _query_map(ctx):
    import torch

    require(ctx, "no prefill captured")
    roles, mask = ctx.get("vis_roles_compact"), ctx.get("vis_mask_compact")
    spatial = ctx.get("spatial_pred") or {}
    if "patch_map" in spatial:
        sal = spatial["patch_map"]
        fallback = spatial.get("patch_fallback")
        require(torch.is_tensor(fallback) and fallback.dtype == torch.bool and fallback.shape == (1,),
                "missing or invalid patch fallback flag")
        source = dict(kind="patch_contribution", fallback=fallback.item())
    else:
        sal = ctx.get("vis_saliency")
        source = dict(kind="flowreg_query_saliency")
    require(torch.is_tensor(sal) and sal.ndim == 2 and sal.shape[0] == 1, "no single-image Query map")
    require(all(torch.is_tensor(t) and t.shape == sal.shape for t in (roles, mask)), "missing visual roles/mask")
    grids = ctx.get("span_grids")
    require(grids and len(grids) == 1 and grids[0].get("qry"), "missing Query grid")
    # insert_register_tokens resolves (height, width) from the actual merged
    # image_grid_thw. Visual token packing preserves row-major patch order.
    h, w = map(int, grids[0]["qry"])
    x = sal[0, (roles[0] == 2) & mask[0].bool()].detach().cpu()
    require(h > 0 and w > 0 and h * w == x.numel(), "Query patch count differs from grid")
    require(torch.isfinite(x).all().item(), "non-finite Query saliency")
    # argmax returns the first exact maximum. A weaker patch may also round
    # to 255, so never recover the peak from the display bytes.
    peak_index = int(x.argmax().item())
    x = x.double()
    low, high = torch.aminmax(x)
    require((high - low).item() > 1e-6, "flat Query saliency")
    values = ((x - low) / (high - low) * 255).round().to(torch.uint8).tolist()
    require(values[peak_index] == 255, "Query peak inconsistent with display scale")
    return dict(h=h, w=w, values=values, peak_index=peak_index, **source)


def _focus_box(ctx):
    """Read the final ODE aperture. The focus gate is not a detection confidence."""
    import torch

    spatial = ctx.get("spatial_pred") if ctx else None
    require(isinstance(spatial, dict), "no spatial prediction")
    gate, box = spatial.get("focus_gate"), spatial.get("box_xyxy")
    require(torch.is_tensor(gate) and gate.shape == (1,), "no single focus gate")
    require(torch.is_tensor(box) and box.shape == (1, 4), "no single spatial aperture")
    gate = float(gate.item())
    require(math.isfinite(gate) and 0.5 <= gate <= 1.0, "low or invalid focus gate")
    xyxy = [float(v) for v in box[0].detach().cpu().tolist()]
    x1, y1, x2, y2 = xyxy
    require(all(map(math.isfinite, xyxy)) and 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1,
            "invalid aperture coordinates")
    return dict(xyxy=xyxy, kind="spatial_aperture", gate=gate)


def _checkpoint(run_dir, images_root):
    from build_flowgrpo_demo import DIGEST, PATCH_ROOT, check_run, read
    from evaluate_adapter import file_hash

    out, tag = check_run(run_dir)
    ckpt = (run_dir / "C/best_direct").resolve(strict=True)
    require(file_hash(ckpt / "flowreg_weights.pt") == tag["flowreg_weights_sha256"],
            "on-disk Exp C weights differ from the selected checkpoint")
    config = read(ckpt / "flowreg_config.json")
    if run_dir.name == PATCH_ROOT.name:
        require(config.get("patch_contribution") and not config.get("shared_defect_evidence"),
                "expected Exp C with Patch Contribution")
    else:
        require(config.get("shared_defect_evidence") and not config.get("patch_contribution"),
                "expected Exp C with Shared Defect Evidence")
    require((ckpt / "lora_adapter/adapter_config.json").is_file(), "missing Exp C LoRA")
    # flowreg_cd.py uses the evaluator defaults below. Refuse a different
    # recorded model or decoding protocol instead of silently approximating it.
    base = Path("models/Qwen3-VL-8B-Instruct").resolve(strict=True)
    path = out / "answers.sqlite"
    if path.exists():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT value FROM settings").fetchall()
            require(len(rows) == 1, "missing or ambiguous evaluation settings")
            cfg = json.loads(rows[0][0])
        expected = dict(mode="flowreg", evaluator="flowreg_eval_fast.py", annotation_sha256=DIGEST,
                        images=str(images_root.resolve(strict=True)), per_source=0,
                        base=str(base), flowreg_path=str(ckpt), flowreg_config=config,
                        flowreg_weights_sha256=tag["flowreg_weights_sha256"],
                        template="random", max_pixels=1003520, thinking=False, max_new_tokens=16,
                        lora_scale=1.0, adaptive_think_margin=0, null_anchor_alpha=0,
                        semantic_residual_alpha=0, prompt_lookup_tokens=0,
                        ode_steps=config["ode_steps"], solver=config["solver"])
        for key, value in expected.items():
            require(cfg.get(key) == value, f"unsupported Direct settings ({key})")
    return ckpt, base


def _load(run_dir, images_root, ev):
    import torch
    require(torch.cuda.is_available(), "CUDA unavailable")
    ckpt, base = _checkpoint(run_dir, images_root)
    from peft import PeftModel
    from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

    class ReplayModel(_Capture, ev.FlowRegWrapper):
        pass

    # Mirror flowreg_eval_fast.run_eval's local-only loader without invoking
    # run_eval, which opens the official output database for writing.
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    ev.apply_max_pixels_to_processor(processor, 1003520)
    processor.tokenizer.padding_side = "left"
    pad = processor.tokenizer.pad_token_id
    if pad is None:
        pad = processor.tokenizer.eos_token_id
    backbone = Qwen3VLForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": 0}, local_files_only=True).eval()
    device = next(backbone.parameters()).device
    backbone = PeftModel.from_pretrained(backbone, ckpt / "lora_adapter", local_files_only=True).eval()
    module = ev.FlowRegModule.from_pretrained(ckpt, map_location=device).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    return ReplayModel(backbone, module, tokenizer=tokenizer).eval(), processor, pad


def _replay(ev, loaded, item, entry, images_root):
    model, processor, pad = loaded
    key, idx = item["image"], item["idx"]
    require(type(idx) is int and 0 <= idx < len(entry["conversation"]), "invalid question index")
    question = entry["conversation"][idx]
    require(question["Question"] == item["q"], "different question")
    # MMAD builds a separate one-turn prompt for each question. Run the full
    # processor for this one only, then restore the original DB index.
    prompt_entry = dict(entry, conversation=[question])
    prompt_entry.pop("mask_path", None)
    qa, = ev.preprocess_image_questions(processor, images_root, key, prompt_entry,
                                        allow_prefix_cache=False, thinking=False, template="random")
    qa["idx"] = idx
    require(qa["ref"] == item["ref"] and qa["options"] == item["en"], "different reference/options")
    row, = ev.generate_batch_with_oom_fallback(model, processor, [qa], pad, max_new_tokens=16)
    require(row[:5] == (key, idx, item["ref"], item["task"], item["gold"]), "different replay row")
    require(row[5] and row[5] == item["pred"], f"Direct prediction mismatch ({row[5]!r})")
    return model.snapshot


def _attach(item, ctx):
    # A missing or unusable output must not suppress the other one.
    outputs = [("map", _query_map)]
    if item.get("t") in ("AD", "DL", "DC", "DD", "DA") and "/test/bad/" in item["image"]:
        outputs.append(("bbox", _focus_box))
    for name, extract in outputs:
        try:
            item[name] = extract(ctx)
        except (ValueError, TypeError, IndexError, AttributeError) as exc:
            print("SKIP", name, item["image"], item["idx"], exc)


def make_replayer(run_dir, annotation, images_root):
    """Load once. True means Direct matched. The map and box are independent."""
    import flowreg_eval_fast as ev
    from build_flowgrpo_demo import PATCH_ROOT

    images_root = Path(images_root)
    loaded = _load(Path(run_dir), images_root, ev)
    model = loaded[0]

    def replay(item):
        item.pop("map", None)
        item.pop("bbox", None)
        model.snapshot = None
        try:
            ctx = _replay(ev, loaded, item, annotation[item["image"]], images_root)
            if Path(run_dir).name == PATCH_ROOT.name:
                require(ctx and "patch_map" in (ctx.get("spatial_pred") or {}), "missing Patch Contribution map")
            _attach(item, ctx)
            return True
        except (ValueError, TypeError, IndexError, KeyError, OSError) as exc:
            print("SKIP replay", item.get("image"), item.get("idx"), type(exc).__name__, exc)
            return False
        finally:
            # No CUDA tensors should persist between independently selected rows.
            model.snapshot = None

    return replay


def add_maps(items, run_dir, annotation, images_root):
    """Add verified maps and apertures without changing any recorded answer."""
    for item in items:
        item.pop("map", None)
        item.pop("bbox", None)
    if not items:
        print("Verified Query maps: 0 / 0")
        print("Verified focus boxes: 0 / 0")
        return
    try:
        replay = make_replayer(run_dir, annotation, images_root)
        for item in items:
            replay(item)
    except Exception as exc:
        print("SKIP remaining replays:", type(exc).__name__, exc)
    print("Verified Query maps:", sum("map" in item for item in items), "/", len(items))
    print("Verified focus boxes:", sum("bbox" in item for item in items), "/", len(items))
