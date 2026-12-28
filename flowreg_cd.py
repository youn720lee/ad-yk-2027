"""Train Exp C and D from one FlowReg checkpoint, then run paired MMAD Random 1-Shot."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys

from evaluate_adapter import file_hash
from flowreg_diagnose_mmad import load_answers, load_db_settings, print_paired_block
from flowreg_eval_fast import OFFICIAL_MMAD_SHA256
from flowreg_model import validate_shared_defect_evidence

CODE = Path(__file__).resolve().parent
ROOT = Path("runs/flowreg-v3")
MMAD = Path("data/mmad/official-20261022/mmad.json")
EXPERIMENTS = {"C": "--cascade-rl", "D": "--mixed-rl"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def find_stage1(explicit, hashes):
    candidates = [explicit] if explicit else sorted(ROOT.glob("*/best_direct"))
    matches = []
    for ckpt in candidates:
        try:
            cfg = read(ckpt / "flowreg_config.json")
            if cfg.get("shared_defect_evidence") or (ckpt.parent / "checkpoint_provenance.json").exists():
                raise ValueError("not an original Stage 1 checkpoint")
            validate_shared_defect_evidence(**cfg)
            if cfg.get("layer_idx") != 4 or not (ckpt / "flowreg_weights.pt").is_file():
                raise ValueError("expected Layer 4 FlowReg weights")
            if not (ckpt / "lora_adapter" / "adapter_config.json").is_file():
                raise ValueError("missing Stage 1 LoRA adapter")
            run = ckpt.parent / "run.json"
            if not explicit or run.is_file():
                meta = read(run)
                if meta.get("stage") or any(meta.get(f"{k}_sha256") != hashes[k] for k in ("train", "val")):
                    raise ValueError("Stage 2 run or different training/validation data")
                if not (ckpt.parent / "final" / "flowreg_weights.pt").is_file():
                    raise ValueError("Stage 1 has not finished")
            matches.append(ckpt)
        except (OSError, ValueError) as exc:
            print(f"Skip {ckpt}: {exc}", flush=True)
    if len(matches) != 1:
        raise SystemExit(f"Expected one compatible Stage 1 checkpoint. Found: {[str(p) for p in matches]}. "
                         "Specify --stage1 PATH_TO_STAGE1/best_direct. Stage 1 will not be retrained.")
    return matches[0].resolve()


def run(script, *args):
    cmd = [sys.executable, "-u", str(CODE / script), *map(str, args)]
    print("\n+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def evaluate(root, exp, mode):
    train = root / exp
    tag = "best_think" if mode == "thinking" else "best_direct"
    ckpt = train / tag
    selection = read(train / "checkpoint_provenance.json")["tags"][tag]
    print(f"Exp {exp} / {tag} selected validation step {selection['step']}", flush=True)
    if selection["step"] == 0:
        print("WARNING: Step 0 is the pre-GRPO policy. No RL updates in this checkpoint.", flush=True)
    if not read(ckpt / "flowreg_config.json").get("shared_defect_evidence"):
        raise SystemExit(f"Shared Defect Evidence missing: {ckpt}")
    out = root / "mmad" / f"{exp}-{mode}"
    flags = ["--thinking"] if mode == "thinking" else []
    run("flowreg_eval_fast.py", "--flowreg", ckpt, "--out", out, "--template", "random",
        "--max-pixels", "1003520", "--per-source", "0", *flags)
    receipt = read(out / "evaluation_receipt.json")
    expected = dict(completed_images=8366, completed_qas=39670, template="random", max_pixels=1003520,
                    thinking=mode == "thinking", annotation_sha256=OFFICIAL_MMAD_SHA256,
                    flowreg_weights_sha256=selection["flowreg_weights_sha256"])
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise SystemExit(f"Unexpected evaluation receipt in {out}")
    return out / "answers.sqlite"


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
    parser.add_argument("--stage1", type=Path, help="Existing Stage 1 best_direct directory (auto if unique)")
    parser.add_argument("--decode", choices=("direct", "thinking", "both"), default="direct")
    args = parser.parse_args()
    data = ROOT / "data"
    counts = read(data / "counts.json")
    if counts["train_images"] != 5180 or file_hash(MMAD) != OFFICIAL_MMAD_SHA256:
        raise SystemExit("Expected the 5,180-image cohort and the official MMAD annotation")
    stage1 = find_stage1(args.stage1, counts["manifest_sha256"])
    digest = file_hash(stage1 / "flowreg_weights.pt")
    root = ROOT / "shared-evidence" / digest[:12]
    print(f"Stage 1: {stage1}\nOutputs: {root}", flush=True)
    for exp, preset in EXPERIMENTS.items():
        out = root / exp
        run("flowreg_grpo.py", preset, "--shared-defect-evidence", "--init-ckpt", stage1,
            "--data-dir", data, "--out", out)
        saved = read(out / "run.json")
        if saved["init_weights_sha256"] != digest or Path(saved["args"]["init_ckpt"]) != stage1:
            raise SystemExit(f"Stage 1 mismatch in {out}")
    for mode in (("direct", "thinking") if args.decode == "both" else (args.decode,)):
        compare(root, mode, evaluate(root, "C", mode), evaluate(root, "D", mode))


if __name__ == "__main__":
    main()
