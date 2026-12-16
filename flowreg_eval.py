"""Evaluate a trained FlowReg checkpoint using the unchanged full-MMAD baseline evaluator.

Mirrors evaluate_adapter.py: verifies the exact SHA-256 of scripts/mmad/evaluate_full_qwen.py
and baseline settings, attaches FlowRegWrapper cleanly in place of PeftModel, and produces
answers.sqlite, scores.csv, and evaluation_receipt.json compatible with mmad_paired_analysis.py.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path

from evaluate_adapter import BASE_RUN, baseline_settings, file_hash, patched_evaluator
from flowreg_model import FlowRegModule, FlowRegWrapper


def flowreg_files(path):
    cfg = path / "flowreg_config.json"
    weights = path / "flowreg_weights.pt"
    if not cfg.is_file() or not weights.is_file():
        raise SystemExit(f"Missing flowreg_config.json or flowreg_weights.pt in {path}")
    return {cfg.name: file_hash(cfg), weights.name: file_hash(weights)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", type=Path, default=Path("scripts/mmad/evaluate_full_qwen.py"))
    parser.add_argument("--baseline-db", type=Path, default=Path(BASE_RUN) / "answers.sqlite")
    parser.add_argument("--flowreg", type=Path, required=True, help="Directory with flowreg_config.json & flowreg_weights.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ode-steps", type=int, default=None, help="Optional override for inference ODE steps S")
    parser.add_argument("--solver", choices=("euler", "heun"), default=None)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    src = args.evaluator.resolve(strict=True)
    baseline_db = args.baseline_db.resolve(strict=True)
    ckpt = args.flowreg.resolve(strict=True)
    out = args.out.resolve()
    if out == baseline_db.parent or out.is_relative_to(baseline_db.parent):
        raise SystemExit("Use an output directory outside the completed base run.")

    expected = baseline_settings(baseline_db, src)
    files = flowreg_files(ckpt)
    cfg = json.loads((ckpt / "flowreg_config.json").read_text(encoding="utf-8"))
    eff_steps = args.ode_steps if args.ode_steps is not None else cfg["ode_steps"]
    eff_solver = args.solver if args.solver is not None else cfg["solver"]

    revision = {
        "flowreg_files_sha256": files,
        "flowreg_path": str(ckpt),
        "flowreg_mode": cfg["mode"],
        "flowreg_layer_idx": cfg["layer_idx"],
        "flowreg_num_registers": cfg["num_registers"],
        "flowreg_ode_steps": eff_steps,
        "flowreg_solver": eff_solver,
        "evaluation_wrapper_sha256": file_hash(Path(__file__)),
        "flowreg_model_sha256": file_hash(Path(__file__).with_name("flowreg_model.py")),
        "torch_version": importlib.metadata.version("torch"),
    }
    code = patched_evaluator(src)

    def run_settings(original):
        config = json.loads(original)
        if config != expected:
            changes = sorted(k for k in config.keys() | expected.keys() if config.get(k) != expected.get(k))
            raise SystemExit("Base and FlowReg evaluation settings differ: " + ", ".join(changes))
        config.update(revision)
        return json.dumps(config, sort_keys=True)

    def attach(base_model):
        from transformers import AutoTokenizer
        device = next(base_model.parameters()).device
        lora_dir = ckpt / "lora_adapter"
        if lora_dir.is_dir():
            from peft import PeftModel
            base_model = PeftModel.from_pretrained(base_model, lora_dir).eval()
        module = FlowRegModule.from_pretrained(ckpt, map_location=device).to(device).eval()
        if args.ode_steps is not None:
            module.config["ode_steps"] = int(args.ode_steps)
        if args.solver is not None:
            module.config["solver"] = str(args.solver)
        tok = None
        name_or_path = getattr(getattr(base_model, "config", None), "_name_or_path", None)
        if name_or_path:
            try:
                tok = AutoTokenizer.from_pretrained(name_or_path, local_files_only=True)
            except Exception:
                tok = None
        return FlowRegWrapper(base_model, module, tokenizer=tok).eval()

    print(f"Baseline evaluator SHA-256: {expected['runner_sha256']}", flush=True)
    print(f"FlowReg checkpoint: {ckpt} (mode={cfg['mode']}, L={cfg['layer_idx']}, K={cfg['num_registers']}, S={eff_steps}/{eff_solver})", flush=True)
    print(f"Output: {out}", flush=True)
    if args.check_only:
        return

    import fcntl
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".flowreg-evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Evaluation already running in {out}")
        exec(code, {
            "__name__": "__main__",
            "__file__": str(src),
            "_adapter_output": out,
            "_adapter_run_settings": run_settings,
            "_attach_adapter": attach,
        })

    # Write completion receipt once scores.csv and full answers.sqlite exist.
    scores_csv = out / "scores.csv"
    if scores_csv.is_file():
        receipt = dict(
            revision,
            scores_sha256=file_hash(scores_csv),
            answers_db_exists=(out / "answers.sqlite").is_file(),
        )
        (out / "evaluation_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
