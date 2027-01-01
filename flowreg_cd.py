"""Train FlowReg and Cascaded GRPO, then run MMAD Random 1-Shot. Legacy runs include Exp D."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

from evaluate_adapter import file_hash
from flowreg_diagnose_mmad import load_answers, load_db_settings, print_paired_block
from flowreg_eval_fast import OFFICIAL_MMAD_SHA256
from flowreg_model import validate_patch_contribution, validate_shared_defect_evidence

CODE = Path(__file__).resolve().parent
ROOT = Path("runs/flowreg-v3")
MMAD = Path("data/mmad/official-20261022/mmad.json")
EXPERIMENTS = {"C": "--cascade-rl", "D": "--mixed-rl"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def find_stage1(explicit, hashes, *, patch_contribution=False, paired_scatter=False, patch_delta=False):
    candidates = [explicit] if explicit else sorted(ROOT.glob("*/best_direct"))
    matches = []
    for ckpt in candidates:
        try:
            cfg = read(ckpt / "flowreg_config.json")
            if cfg.get("shared_defect_evidence") or (ckpt.parent / "checkpoint_provenance.json").exists():
                raise ValueError("not an original Stage 1 checkpoint")
            if cfg.get("patch_contribution", False) != patch_contribution:
                raise ValueError("wrong Stage 1 patch_contribution setting")
            if cfg.get("paired_scatter", False) != paired_scatter:
                raise ValueError("wrong Stage 1 paired_scatter setting")
            if cfg.get("patch_delta", False) != patch_delta:
                raise ValueError("wrong Stage 1 patch_delta setting")
            validate = validate_patch_contribution if patch_contribution else validate_shared_defect_evidence
            validate(**cfg)
            if cfg.get("layer_idx") != 4 or not (ckpt / "flowreg_weights.pt").is_file():
                raise ValueError("expected Layer 4 FlowReg weights")
            if not (ckpt / "lora_adapter" / "adapter_config.json").is_file():
                raise ValueError("missing Stage 1 LoRA adapter")
            run = ckpt.parent / "run.json"
            if patch_contribution or not explicit or run.is_file():
                meta = read(run)
                if meta.get("stage") or any(meta.get(f"{k}_sha256") != hashes[k] for k in ("train", "val")):
                    raise ValueError("Stage 2 run or different training/validation data")
                if not (ckpt.parent / "final" / "flowreg_weights.pt").is_file():
                    raise ValueError("Stage 1 has not finished")
            matches.append(ckpt)
        except (OSError, ValueError) as exc:
            print(f"Skip {ckpt}: {exc}", flush=True)
    if len(matches) != 1:
        if patch_contribution:
            raise SystemExit(f"Expected a complete Patch Contribution Stage 1 checkpoint at {explicit}")
        raise SystemExit(f"Expected one compatible Stage 1 checkpoint. Found: {[str(p) for p in matches]}. "
                         "Specify --stage1 PATH_TO_STAGE1/best_direct. Stage 1 will not be retrained.")
    return matches[0].resolve()


def run(script, *args):
    cmd = [sys.executable, "-u", str(CODE / script), *map(str, args)]
    print("\n+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def retrain_stage1(source, out, data, hashes, *, paired_scatter=False, patch_delta=False):
    """Replay the recorded v5 configuration from the base model, never its weights."""
    from flowreg_train import options

    if not source.is_file():
        raise SystemExit(f"Missing Stage 1 run.json: {source}. Specify --stage1-run PATH_TO_RUN_JSON")
    meta = read(source)
    old = meta["args"]
    if (meta.get("stage") or old.get("patch_contribution") or old.get("paired_scatter")
            or old.get("patch_delta") or old.get("shared_defect_evidence")
            or old.get("layer_idx") != 4 or Path(old["data_dir"]).resolve() != data.resolve()
            or any(meta.get(f"{k}_sha256") != hashes[k] for k in ("train", "val"))):
        raise SystemExit(f"Expected the original Stage 1 run with matching train and val manifests: {source}")
    validate_patch_contribution(**old)
    argv = ["flow", "--out", str(out), "--data-dir", str(data)]
    for name in ("grounded_flow", "platonic_flow"):
        if old.get(name):
            argv.append("--" + name.replace("_", "-"))

    # Match flowreg_train.run's recorded keys. Throughput/logging flags are not in v5 run.json.
    def resolved():
        transient = {"log_every", "workers", "prefetch", "micro_batch_images", "max_micro_tokens"}
        return {k: str(v) if isinstance(v, Path) else v for k, v in vars(options(argv)).items()
                if not k.startswith("_") and k not in transient}

    defaults = resolved()
    # Architecture switches postdate the original v5 metadata.
    expected = dict(old, out=str(out), data_dir=str(data), patch_contribution=True,
                    paired_scatter=paired_scatter, patch_delta=patch_delta)
    argv.append("--paired-scatter" if paired_scatter else "--patch-contribution")
    if patch_delta:
        argv.append("--patch-delta")
    for key, value in expected.items():
        if key not in defaults:
            raise SystemExit(f"Unknown Stage 1 argument: {key}")
        if defaults[key] == value or key in ("patch_contribution", "paired_scatter", "patch_delta"):
            continue
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            argv.append("--" + flag if value else "--no-" + flag.removeprefix("use-"))
        else:
            argv.extend(("--" + flag, str(value)))
    actual = resolved()
    changed = [k for k, v in actual.items() if k not in expected or expected[k] != v]
    if changed:
        raise SystemExit(f"Stage 1 argument mismatch: {changed}")
    run("flowreg_train.py", *argv)
    if read(out / "run.json")["args"] != expected:
        raise SystemExit(f"Stage 1 training configuration changed in {out}")
    stage1 = find_stage1(out / "best_direct", hashes, patch_contribution=True,
                         paired_scatter=paired_scatter, patch_delta=patch_delta)
    step = read(stage1 / "selection.json")["step"]
    print(f"Stage 1 / best_direct selected validation step {step}", flush=True)
    if step == 0:
        print("WARNING: Stage 1 validation selected the initial weights before any FlowReg update.", flush=True)
    return stage1


def evaluate(root, exp, mode, *, patch_contribution=False, paired_scatter=False, patch_delta=False):
    train = root / exp
    tag = "best_think" if mode == "thinking" else "best_direct"
    ckpt = train / tag
    selection = read(train / "checkpoint_provenance.json")["tags"][tag]
    print(f"Exp {exp} / {tag} selected validation step {selection['step']}", flush=True)
    if selection["step"] == 0:
        print("WARNING: Step 0 is the pre-GRPO policy. No RL updates in this checkpoint.", flush=True)
    cfg = read(ckpt / "flowreg_config.json")
    if (cfg.get("patch_contribution", False) != patch_contribution
            or cfg.get("paired_scatter", False) != paired_scatter
            or cfg.get("patch_delta", False) != patch_delta
            or cfg.get("shared_defect_evidence", False) != (not patch_contribution)):
        raise SystemExit(f"Wrong evidence configuration: {ckpt}")
    if paired_scatter and not (ckpt / "lora_adapter" / "adapter_config.json").is_file():
        raise SystemExit(f"Missing Stage 2 LoRA adapter in {ckpt}")
    out = root / "mmad" / f"{exp}-{mode}"
    flags = ["--thinking"] if mode == "thinking" else []
    run("flowreg_eval_fast.py", "--flowreg", ckpt, "--out", out, "--template", "random",
        "--max-pixels", "1003520", "--per-source", "0", *flags)
    receipt = read(out / "evaluation_receipt.json")
    expected = dict(completed_images=8366, completed_qas=39670, template="random", max_pixels=1003520,
                    thinking=mode == "thinking", annotation_sha256=OFFICIAL_MMAD_SHA256,
                    flowreg_weights_sha256=selection["flowreg_weights_sha256"])
    if paired_scatter:
        expected.update(mode="flowreg", flowreg_path=str(ckpt.resolve()), adaptive_think_margin=0.0)
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise SystemExit(f"Unexpected evaluation receipt in {out}")
    return out / "answers.sqlite"


def verify_decoding_inputs(direct_db, thinking_db):
    """Check evaluation inputs only. Direct and Thinking can select different checkpoints."""
    def inputs(db):
        return {k: (r["task"], r["gold"], r["ref"]) for k, r in load_answers(db).items()}

    direct = inputs(direct_db)
    if len(direct) != 39670 or not all(ref for _, _, ref in direct.values()) or direct != inputs(thinking_db):
        raise SystemExit("Direct and Thinking must cover the same 39,670 questions, labels and reference images")
    print("Direct and Thinking matched on 39,670 questions, labels and reference images.", flush=True)


def compare_previous(root, mode, current):
    """Optional post-evaluation comparison, using existing outputs only."""
    from flowreg_diagnose_mmad import TASKS, bootstrap_paired_ci, compute_mmad_matrix

    old_root = root.parent / "paired-scatter"
    previous = old_root / "mmad" / f"C-{mode}" / "answers.sqlite"
    if not previous.is_file():
        print(f"No historical {mode} answers. Skipping the paired report.", flush=True)
        return
    required = dict(completed_images=8366, completed_qas=39670, template="random", max_pixels=1003520,
                    thinking=mode == "thinking", annotation_sha256=OFFICIAL_MMAD_SHA256,
                    mode="flowreg", adaptive_think_margin=0.)
    runs, configs, matrices = [], [], []
    for parent, path, enabled in [(root, current, True), (old_root, previous, False)]:
        cfg = load_db_settings(path)
        receipt = read(path.parent / "evaluation_receipt.json")
        run_meta = read(parent / "C" / "run.json")
        model = cfg.get("flowreg_config", {})
        if (any(receipt.get(k) != v for k, v in required.items())
                or any(cfg.get(k) != v for k, v in required.items() if not k.startswith("completed_"))
                or not model.get("paired_scatter") or model.get("patch_delta", False) != enabled
                or not receipt.get("flowreg_weights_sha256")
                or cfg.get("flowreg_weights_sha256") != receipt["flowreg_weights_sha256"]):
            raise ValueError(f"Unexpected protocol or checkpoint in {path}")
        keys = ("evaluator_sha256", "max_new_tokens", "per_source", "base", "lora_scale", "ode_steps",
                "solver", "null_consistent_verify", "null_anchor_alpha", "semantic_residual_alpha",
                "think_fusion_weight")
        configs.append(tuple(cfg[k] for k in keys) + (run_meta["train_sha256"], run_meta["val_sha256"]))
        records = load_answers(path)
        if len(records) != 39670 or len({k[0] for k in records}) != 8366 or not all(r["ref"] for r in records.values()):
            raise ValueError(f"Missing items in {path}")
        matrix = compute_mmad_matrix(records)
        if abs(matrix["Average"]["Average"] - float(receipt["macro7_avg"])) > 1.e-5:
            raise ValueError(f"Score mismatch in {path}")
        runs.append(records)
        matrices.append(matrix)
    new, old = runs
    if configs[0] != configs[1] or new.keys() != old.keys() or any(
            new[k][field] != old[k][field] for k in new for field in ("raw_task", "gold", "ref")):
        raise ValueError("Unmatched settings, questions, labels or reference images")
    intervals, _ = bootstrap_paired_ci(new, old, n_boot=3000)
    print(f"\n{mode}: new run minus historical paired scatter (includes grid-label fix).", flush=True)
    report = dict(mode=mode, comparison="run difference including label correction", images=8366, questions=39670,
                  resamples=3000, unit="images within source", scores={})
    for task in (*TASKS, "Average"):
        a, b = (mat["Average"][task] for mat in matrices)
        lo, hi = intervals[task]
        report["scores"][task] = dict(current=a, previous=b, delta_pp=a-b, ci95_pp=[lo, hi])
        print(f"  {task:23} {a:6.2f} vs {b:6.2f}  {a-b:+6.2f} pp  95% CI [{lo:+.2f}, {hi:+.2f}]", flush=True)
    dest = current.parent / "paired_vs_previous.json"
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Paired report: {dest}", flush=True)


def compare(root, mode, db_c, db_d):
    c, d = load_answers(db_c), load_answers(db_d)
    if len(c) != 39670 or c.keys() != d.keys() or any(
        (r["task"], r["gold"]) != (d[k]["task"], d[k]["gold"]) for k, r in c.items()
    ):
        raise SystemExit("Exp C and D must cover the same 39,670 questions with matching labels")
    report = StringIO()
    with redirect_stdout(report):
        print_paired_block("Exp C", c, "Exp D", d, n_boot=3000, cfg_a=load_db_settings(db_c),
                           cfg_b=load_db_settings(db_d), strict_protocol=True)
    path = root / "mmad" / f"paired-{mode}.txt"
    path.write_text(report.getvalue(), encoding="utf-8")
    print(report.getvalue(), f"Report: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--stage1", type=Path, help="Existing Stage 1 best_direct directory (auto if unique)")
    source.add_argument("--retrain-patch", action="store_true",
                        help="Retrain Stage 1 with Patch Contribution, then use its best_direct for C and D")
    source.add_argument("--retrain-paired", action="store_true",
                        help="Retrain Stage 1 with paired scatter, train only Exp C and evaluate both modes by default")
    source.add_argument("--retrain-delta", action="store_true",
                        help="Retrain Stage 1 with a shared spatial distribution and patch delta, then only Exp C and both decodes")
    parser.add_argument("--stage1-run", type=Path, help="Original Stage 1 run.json for retraining")
    parser.add_argument("--decode", choices=("direct", "thinking", "both"))
    args = parser.parse_args()
    delta = args.retrain_delta
    paired = args.retrain_paired or delta
    retrain = args.retrain_patch or paired
    if args.stage1_run and not retrain:
        parser.error("--stage1-run requires a Stage 1 retraining mode")
    data = ROOT / "data"
    counts = read(data / "counts.json")
    if counts["train_images"] != 5180 or file_hash(MMAD) != OFFICIAL_MMAD_SHA256:
        raise SystemExit("Expected the 5,180-image cohort and the official MMAD annotation")
    hashes = counts["manifest_sha256"]
    if retrain:
        root = ROOT / ("patch-delta" if delta else "paired-scatter" if paired else "patch-contribution")
        original = args.stage1_run or ROOT / "flow-L4-K24-FlowReg-Platonic-v5" / "run.json"
        stage1 = retrain_stage1(original, root / "A", data, hashes, paired_scatter=paired, patch_delta=delta)
    else:
        stage1 = find_stage1(args.stage1, hashes)
    digest = file_hash(stage1 / "flowreg_weights.pt")
    if not retrain:
        root = ROOT / "shared-evidence" / digest[:12]
    print(f"Stage 1: {stage1}\nOutputs: {root}", flush=True)
    experiments = ("C",) if paired else tuple(EXPERIMENTS)
    for exp in experiments:
        out = root / exp
        flags = [] if retrain else ["--shared-defect-evidence"]
        run("flowreg_grpo.py", EXPERIMENTS[exp], *flags, "--init-ckpt", stage1,
            "--data-dir", data, "--out", out)
        saved = read(out / "run.json")
        if saved["init_weights_sha256"] != digest or Path(saved["args"]["init_ckpt"]) != stage1:
            raise SystemExit(f"Stage 1 mismatch in {out}")
        if retrain:
            expected = dict(cascade_rl=exp == "C", mixed_rl=exp == "D",
                            patch_contribution=True, paired_scatter=paired, shared_defect_evidence=False,
                            max_unseen_images=0, steps=180, direct_prompts_per_step=4, think_prompts_per_step=4)
            if (saved["args"].get("patch_delta", False) != delta
                    or any(saved["args"].get(k) != v for k, v in expected.items())
                    or read(out / "checkpoint_provenance.json")["init_weights_sha256"] != digest
                    or any(saved.get(f"{k}_sha256") != hashes[k] for k in ("train", "val"))):
                raise SystemExit(f"Stage 2 protocol mismatch in {out}")
    decode = args.decode or ("both" if paired else "direct")
    modes = ("direct", "thinking") if decode == "both" else (decode,)
    if paired:
        dbs = [evaluate(root, "C", mode, patch_contribution=True, paired_scatter=True,
                        patch_delta=delta) for mode in modes]
        if decode == "both":
            verify_decoding_inputs(*dbs)
        if delta:
            for mode, db in zip(modes, dbs):
                try:
                    compare_previous(root, mode, db)
                except (OSError, ValueError, KeyError, TypeError, sqlite3.DatabaseError) as exc:
                    print(f"Paired {mode} report skipped: {exc}", flush=True)
    else:
        for mode in modes:
            dbs = [evaluate(root, exp, mode, patch_contribution=retrain) for exp in experiments]
            compare(root, mode, *dbs)


if __name__ == "__main__":
    main()
