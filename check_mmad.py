"""Read-only stdlib audit of MMAD answers.sqlite DBs and RL checkpoint step provenance on B300.

Run from the B300 project root (requires zero GPU and zero external dependencies):
    python -B scripts/ad-yk-2027/check_mmad.py
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import mean

DIGEST = "c219c6b0c8794c017519d398374b72522fe18649d0fbac1bc0c563501de08143"
TASKS = (
    "Anomaly Detection",
    "Defect Classification",
    "Defect Localization",
    "Defect Description",
    "Defect Analysis",
    "Object Classification",
    "Object Analysis",
)
SOURCES = ("GoodsAD", "MVTec-AD", "MVTec-LOCO", "VisA")

DEFAULT_DBS = (
    # Track A: Official Main-Track 1-Shot (--template random, max_pixels=1003520)
    Path("runs/mmad-full-qwen3vl8b-1shot-v1/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/baseline-qwen3vl8b-1mp-random/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-GroundedFlow-1mp-random-direct/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-Cascaded-FlowGRPO-5180-expB-1mp-random-direct/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-Cascaded-FlowGRPO-5180-expC-1mp-random-adaptive22/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-Cascaded-FlowGRPO-5180-expC-1mp-random-think/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-Cascaded-FlowGRPO-5180-expD-1mp-random-adaptive22/answers.sqlite"),
    # Track B: Retrieved / Similar 1-Shot+ (--template similar, max_pixels=1003520)
    Path("runs/flowreg-v3/mmad/baseline-qwen3vl8b-1mp-similar/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-GroundedFlow-1mp-similar-direct/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-Cascaded-FlowGRPO-1mp-similar-direct/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-Cascaded-FlowGRPO-v2-1mp-similar-direct/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-Cascaded-FlowGRPO-5180-expB-1mp-similar-direct/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-Cascaded-FlowGRPO-5180-expC-1mp-similar-adaptive22/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-Cascaded-FlowGRPO-5180-expC-1mp-similar-think/answers.sqlite"),
    Path("runs/flowreg-v3/mmad/flow-L4-K24-Cascaded-FlowGRPO-5180-expD-1mp-similar-adaptive22/answers.sqlite"),
)

DEFAULT_RL_RUNS = (
    Path("runs/flowreg-v3/flow-L4-K24-Cascaded-FlowGRPO"),
    Path("runs/flowreg-v3/flow-L4-K24-Cascaded-FlowGRPO-v2"),
    Path("runs/flowreg-v3/flow-L4-K24-Cascaded-FlowGRPO-5180-expB"),
    Path("runs/flowreg-v3/flow-L4-K24-Cascaded-FlowGRPO-5180-expC"),
    Path("runs/flowreg-v3/flow-L4-K24-Cascaded-FlowGRPO-5180-expD"),
)


def canonical(name):
    return "Object Analysis" if name in ("Object Structure", "Object Details") else name


def product(path):
    parts = path.split("/")
    return parts[1], parts[-1].split("_")[0]


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_labels(raw):
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected the MMAD 2026-10-22 annotation used by ad-yk-2027")
    rows = json.loads(raw)
    labels, refs = {}, {}
    for image, row in rows.items():
        refs[image] = (row["random_templates"][0], row["similar_templates"][0])
        for i, q in enumerate(row["conversation"]):
            labels[image, i] = (canonical(q["type"]), q["Answer"])
    if (len(refs), len(labels)) != (8366, 39670):
        raise ValueError("Unexpected image or question count")
    diff = {im for im, (a, b) in refs.items() if a != b}
    goods = [im for im in refs if im.startswith("GoodsAD/")]
    print(
        f"Different references (random vs similar): {len(diff)}/{len(refs)} images, "
        f"{sum(im in diff for im, _ in labels)}/{len(labels)} questions"
    )
    for j, policy in enumerate(("random", "similar")):
        hits = sum(product(im) == product(refs[im][j]) for im in goods)
        print(f"GoodsAD same product ({policy}): {hits}/{len(goods)} ({100.0 * hits / len(goods):.2f}%)")
    return labels, refs


def audit_rl_checkpoint_provenance(run_dir):
    """Identify which exact training step `best_rl` / `best_direct` came from via SHA-256 + val-*.json."""
    rd = Path(run_dir)
    if not rd.is_dir():
        return
    prov_path = rd / "checkpoint_provenance.json"
    tag_names = [t for t in ("best_rl", "best_rl_direct", "best_rl_think", "best", "best_direct") if (rd / t / "flowreg_weights.pt").is_file()]
    if not tag_names and not prov_path.is_file():
        return
    print(f"\n[RL Provenance] {rd}")
    if prov_path.is_file():
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        for t_name, meta in sorted((prov.get("tags") or {}).items()):
            print(
                f"  {t_name:15s} : step={meta.get('step')} | joint={meta.get('joint_val')} | "
                f"direct={meta.get('direct_val')} | think={meta.get('think_val')} | "
                f"sha256={str(meta.get('flowreg_weights_sha256', ''))[:16]}..."
            )
    else:
        run_j = rd / "run.json"
        init_sha = json.loads(run_j.read_text(encoding="utf-8")).get("init_weights_sha256") if run_j.is_file() else None
        for t_name in tag_names:
            t_sha = sha256_file(rd / t_name / "flowreg_weights.pt")
            matched_tags = []
            if init_sha == t_sha:
                matched_tags.append("Step 0 (init_ckpt)")
            for cand in sorted(rd.iterdir()):
                if cand.is_dir() and cand.name != t_name:
                    cw = cand / "flowreg_weights.pt"
                    if cw.is_file() and sha256_file(cw) == t_sha:
                        matched_tags.append(cand.name)
            print(f"  {t_name:15s} SHA256 : {t_sha[:16]}... -> matches: {matched_tags or ['unmatched intermediate']}")
    val_files = sorted((rd / "metrics").glob("val-[0-9]*.json")) if (rd / "metrics").is_dir() else []
    if val_files:
        val_summary = [
            f"step={json.loads(vf.read_text(encoding='utf-8')).get('step')}:{float(json.loads(vf.read_text(encoding='utf-8')).get('Macro Avg', 0.0)):.2f}%"
            for vf in val_files
        ]
        print(f"  Val-Direct curve   : {' | '.join(val_summary)}")
    tval_files = sorted((rd / "metrics").glob("val-think-[0-9]*.json")) if (rd / "metrics").is_dir() else []
    if tval_files:
        tval_summary = [
            f"step={json.loads(vf.read_text(encoding='utf-8')).get('step')}:{float(json.loads(vf.read_text(encoding='utf-8')).get('Macro Avg', 0.0)):.2f}%"
            for vf in tval_files
        ]
        print(f"  Val-Think curve    : {' | '.join(tval_summary)}")


def audit(path, labels, refs):
    print(f"\n{path}")
    if not path.is_file():
        print("Missing file. No score.")
        return False
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        cfg = {}
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='settings'").fetchone():
            settings = db.execute("SELECT value FROM settings").fetchall()
            if settings:
                cfg = json.loads(settings[0][0])
        print(
            "Recorded settings:",
            {k: cfg.get(k, "unknown") for k in ("template", "max_pixels", "thinking", "adaptive_think_margin", "max_new_tokens", "per_source")},
        )
        if cfg.get("annotation_sha256", DIGEST) != DIGEST:
            raise ValueError("Annotation digest mismatch")
        answers = db.execute("SELECT image,idx,ref,task,gold,pred FROM answers").fetchall()
    seen, used = set(), {}
    cells = defaultdict(list)
    for im, idx, ref, task, gold, pred in answers:
        key = im, idx
        task = canonical(task)
        if key in seen or labels.get(key) != (task, gold):
            raise ValueError("Duplicate or mismatched question, task or answer key")
        seen.add(key)
        if not ref or used.setdefault(im, ref) != ref:
            raise ValueError("Missing or inconsistent normal reference")
        source = im.split("/")[0]
        if source == "DS-MVTec":
            source = "MVTec-AD"
        group = ("good" in im) if task == TASKS[0] else None
        cells[source, task, group].append(int(pred == gold))
    print(f"Coverage: {len(used)}/{len(refs)} images, {len(seen)}/{len(labels)} questions")
    matches = Counter({name: sum(ref == refs[im][j] for im, ref in used.items()) for j, name in enumerate(("random", "similar"))})
    print("Reference path matches (policies overlap):", dict(matches))
    if len(seen) != len(labels):
        print("Incomplete. No full score.")
        return False
    scores = {}
    for s in SOURCES:
        for t in TASKS:
            groups = (True, False) if t == TASKS[0] else (None,)
            scores[s, t] = 100.0 * mean(mean(cells[s, t, g]) for g in groups)
    avgs = [mean(scores[s, t] for s in SOURCES) for t in TASKS]
    print("AD DC DL DD DA OC OA:", " ".join(f"{v:.4f}" for v in avgs))
    print("Source averages:", {s: round(mean(scores[s, t] for t in TASKS), 4) for s in SOURCES})
    print(f"Macro-7: {mean(avgs):.6f}%")
    if max(matches.values()) != len(refs) or (cfg.get("template") and matches[cfg["template"]] != len(refs)):
        print("Warning: reference paths differ from the expected policy.")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=Path("data/mmad/official-20261022/mmad.json"))
    parser.add_argument("db", nargs="*", type=Path)
    args = parser.parse_args(argv)
    labels, refs = load_labels(args.json.read_bytes())
    for rl_dir in DEFAULT_RL_RUNS:
        audit_rl_checkpoint_provenance(rl_dir)
    paths = args.db or list(DEFAULT_DBS)
    any_ok = False
    for path in paths:
        try:
            if audit(path, labels, refs):
                any_ok = True
        except (ValueError, sqlite3.Error, OSError) as exc:
            print("No verified score:", exc)
    return 0 if any_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
