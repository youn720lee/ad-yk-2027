"""Fast CPU paired statistical test & error forensics comparing FlowReg vs Baseline/SFT on MMAD.

Runs in ~5 seconds without GPU. Reads answers.sqlite files + mmad.json and prints:
  1. Exact paired task & source deltas with 95% image-cluster bootstrap CI and McNemar p-values
  2. AD normal vs defective breakdown per source (false-alarm vs miss diagnosis)
  3. DC regression forensics: top wrong option texts FlowReg prefers, missed gold texts,
     per-category deltas, and concrete regression cases
  4. OA sub-task breakdown (Object Analysis / Object Details / Object Structure) & regressions
  5. DD & MVTec-LOCO regression breakdown + letter bias check
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
import sys


TASKS = (
    "Anomaly Detection",
    "Defect Analysis",
    "Defect Classification",
    "Defect Description",
    "Defect Localization",
    "Object Analysis",
    "Object Classification",
)
SOURCES = ("GoodsAD", "MVTec-AD", "MVTec-LOCO", "VisA")


def canonical_source(image_rel):
    src = str(image_rel).split("/", 1)[0]
    return "MVTec-AD" if src == "DS-MVTec" else src


def canonical_task(raw_task):
    if raw_task in ("Object Structure", "Object Details"):
        return "Object Analysis"
    return raw_task


def category_of(image_rel):
    parts = str(image_rel).split("/")
    return parts[1] if len(parts) > 1 else "unknown"


def load_db_settings(db_path):
    """Read optional provenance `settings` JSON from an evaluation SQLite DB."""
    p = Path(db_path)
    if not p.is_file():
        return {}
    uri = f"{p.resolve().as_uri()}?mode=ro"
    try:
        con = sqlite3.connect(uri, uri=True, timeout=15.0)
    except sqlite3.OperationalError:
        con = sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro&immutable=1", uri=True, timeout=15.0)
    try:
        has_tbl = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='settings'"
        ).fetchone()
        if not has_tbl:
            return {}
        rows = con.execute("SELECT value FROM settings").fetchall()
        if not rows:
            return {}
        return json.loads(rows[0][0])
    except Exception:
        return {}
    finally:
        con.close()


def load_answers(db_path):
    p = Path(db_path)
    if not p.is_file():
        hint = ""
        runs_dir = Path("runs")
        if runs_dir.is_dir():
            found = sorted(str(x) for x in runs_dir.glob("flowreg*/mmad/*/answers.sqlite"))
            if found:
                hint = "\nFound existing FlowReg MMAD DBs:\n  - " + "\n  - ".join(found)
        raise SystemExit(
            f"Database file not found yet: {p}\n"
            f"Make sure flowreg_eval.py has been started and has finished loading the model (~15s).{hint}"
        )
    # Open read-only with busy timeout so we can safely inspect an in-progress evaluation DB.
    uri = f"{p.resolve().as_uri()}?mode=ro"
    try:
        con = sqlite3.connect(uri, uri=True, timeout=15.0)
    except sqlite3.OperationalError:
        con = sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro&immutable=1", uri=True, timeout=15.0)
    rows = con.execute(
        "SELECT image, idx, ref, task, gold, pred, raw FROM answers ORDER BY image, idx"
    ).fetchall()
    con.close()
    out = {}
    for img, idx, ref, task, gold, pred, raw in rows:
        out[(img, int(idx))] = {
            "image": img,
            "idx": int(idx),
            "ref": str(ref or ""),
            "raw_task": task,
            "task": canonical_task(task),
            "source": canonical_source(img),
            "category": category_of(img),
            "normal": "good" in img,
            "gold": gold,
            "pred": pred,
            "raw": raw,
            "correct": int(pred == gold),
        }
    return out


def audit_protocol_parity(label_a, rec_a, label_b, rec_b, cfg_a=None, cfg_b=None, strict=False):
    """Verify normal-reference image parity (`ref` column) and `max_pixels`/`template` parity between two runs."""
    cfg_a = cfg_a or {}
    cfg_b = cfg_b or {}
    common = sorted(rec_a.keys() & rec_b.keys())
    n_tot = len(common)
    same_ref = sum(rec_a[k].get("ref", "") == rec_b[k].get("ref", "") for k in common)
    ref_ok = (same_ref == n_tot)

    mp_a, mp_b = cfg_a.get("max_pixels"), cfg_b.get("max_pixels")
    mp_mismatch = (mp_a is not None and mp_b is not None and int(mp_a) != int(mp_b))
    tmpl_a = cfg_a.get("template", "unknown")
    tmpl_b = cfg_b.get("template", "unknown")
    is_matched = ref_ok and (not mp_mismatch)

    desc_a = f"template={tmpl_a}, max_pixels={mp_a if mp_a is not None else 'unknown'}"
    desc_b = f"template={tmpl_b}, max_pixels={mp_b if mp_b is not None else 'unknown'}"
    pct = 100.0 * same_ref / max(1, n_tot)
    if is_matched:
        msg = (
            f"Protocol Parity : MATCHED (identical reference images on {same_ref:,}/{n_tot:,} QAs [100.00%] | "
            f"{label_a}: {desc_a} | {label_b}: {desc_b})"
        )
    else:
        msg = (
            f"[PROTOCOL MISMATCH WARNING] Reference images match on only {same_ref:,}/{n_tot:,} QAs ({pct:.2f}%)! "
            f"{label_a}({desc_a}) vs {label_b}({desc_b}). "
            f"Evaluate both models with identical --template and --max-pixels for pure model delta."
        )
    if strict and not is_matched:
        raise SystemExit(msg)
    return {
        "matched": is_matched,
        "same_ref": same_ref,
        "total": n_tot,
        "message": msg,
    }


def mcnemar_exact_p(n10, n01):
    """Two-sided exact binomial McNemar p-value without scipy dependency."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Normal approx with continuity correction for very large n; exact log-sum otherwise
    if n > 2000:
        z = (abs(n10 - n01) - 1.0) / math.sqrt(n)
        return math.erfc(z / math.sqrt(2.0))
    log2n = n * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        log_p = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2n
        tail += math.exp(log_p)
    return min(1.0, 2.0 * tail)


def compute_mmad_matrix(records):
    """Compute exact 4x7 source-by-task score matrix matching evaluate_full_qwen.py."""
    sums = defaultdict(int)
    cnts = defaultdict(int)
    ad_sums = defaultdict(int)
    ad_cnts = defaultdict(int)
    for r in records.values():
        s, t, c = r["source"], r["task"], r["correct"]
        if t == "Anomaly Detection":
            ad_sums[(s, r["normal"])] += c
            ad_cnts[(s, r["normal"])] += 1
        else:
            sums[(s, t)] += c
            cnts[(s, t)] += 1

    mat = {}
    for s in SOURCES:
        mat[s] = {}
        n_acc = ad_sums[(s, True)] / max(1, ad_cnts[(s, True)])
        d_acc = ad_sums[(s, False)] / max(1, ad_cnts[(s, False)])
        mat[s]["Anomaly Detection"] = 50.0 * (n_acc + d_acc)
        for t in TASKS:
            if t == "Anomaly Detection":
                continue
            mat[s][t] = 100.0 * sums[(s, t)] / max(1, cnts[(s, t)])
        mat[s]["Average"] = sum(mat[s][t] for t in TASKS) / len(TASKS)

    avg_row = {}
    for t in TASKS:
        avg_row[t] = sum(mat[s][t] for s in SOURCES) / len(SOURCES)
    avg_row["Average"] = sum(avg_row[t] for t in TASKS) / len(TASKS)
    mat["Average"] = avg_row
    return mat


def bootstrap_paired_ci(rec_a, rec_b, n_boot=3000, seed=20271215):
    """Image-clustered within-source bootstrap matching mmad_paired_analysis.py."""
    keys = sorted(rec_a.keys())
    if keys != sorted(rec_b.keys()):
        raise ValueError("Answer key sets differ between compared databases.")

    # Aggregate per-image counts for super-fast vectorized bootstrap
    # Channels per image: [ad_norm_c, ad_norm_n, ad_def_c, ad_def_n, (task_c, task_n)*6]
    other_tasks = [t for t in TASKS if t != "Anomaly Detection"]
    task_to_i = {t: i for i, t in enumerate(other_tasks)}

    by_source_imgs = defaultdict(list)
    img_buckets = {}
    for k in keys:
        ra, rb = rec_a[k], rec_b[k]
        img = ra["image"]
        if img not in img_buckets:
            # shape: (2 models, 2 + 6 = 8 slots) for correct & count (count identical across models)
            img_buckets[img] = [ra["source"], np.zeros((2, 8), dtype=np.float64), np.zeros(8, dtype=np.float64)]
            by_source_imgs[ra["source"]].append(img)
        _, corr, cnt = img_buckets[img]
        if ra["task"] == "Anomaly Detection":
            slot = 0 if ra["normal"] else 1
        else:
            slot = 2 + task_to_i[ra["task"]]
        corr[0, slot] += ra["correct"]
        corr[1, slot] += rb["correct"]
        cnt[slot] += 1.0

    rng = np.random.default_rng(seed)
    # Build per-source arrays
    src_data = {}
    for s in SOURCES:
        imgs = sorted(by_source_imgs[s])
        c_arr = np.stack([img_buckets[im][1] for im in imgs], axis=0)  # [N_s, 2, 8]
        n_arr = np.stack([img_buckets[im][2] for im in imgs], axis=0)  # [N_s, 8]
        src_data[s] = (c_arr, n_arr)

    # Vectorized bootstrap in chunks to keep memory tiny
    task_diffs = np.zeros((n_boot, len(TASKS) + 1), dtype=np.float64)
    src_diffs = np.zeros((n_boot, len(SOURCES)), dtype=np.float64)
    chunk = 500
    for start in range(0, n_boot, chunk):
        b_sz = min(chunk, n_boot - start)
        # scores: [b_sz, 4 sources, 2 models, 7 tasks]
        sc = np.zeros((b_sz, len(SOURCES), 2, len(TASKS)), dtype=np.float64)
        for si, s in enumerate(SOURCES):
            c_arr, n_arr = src_data[s]
            n_s = c_arr.shape[0]
            idx = rng.integers(0, n_s, size=(b_sz, n_s))
            c_sum = c_arr[idx].sum(axis=1)  # [b_sz, 2, 8]
            n_sum = np.maximum(n_arr[idx].sum(axis=1), 1e-9)  # [b_sz, 8]
            # AD balanced
            ad_norm = c_sum[:, :, 0] / n_sum[:, None, 0]
            ad_def = c_sum[:, :, 1] / n_sum[:, None, 1]
            sc[:, si, :, 0] = 50.0 * (ad_norm + ad_def)
            for ti, t in enumerate(other_tasks):
                sc[:, si, :, 1 + ti] = 100.0 * (c_sum[:, :, 2 + ti] / n_sum[:, None, 2 + ti])
        # reorder tasks to match TASKS order: TASKS[0]=AD, others = TASKS[1:]
        diff_st = sc[:, :, 0, :] - sc[:, :, 1, :]  # [b_sz, 4, 7]
        task_avg_diff = diff_st.mean(axis=1)       # [b_sz, 7]
        src_avg_diff = diff_st.mean(axis=2)        # [b_sz, 4]
        mmad_avg_diff = task_avg_diff.mean(axis=1) # [b_sz]
        task_diffs[start:start + b_sz, :len(TASKS)] = task_avg_diff
        task_diffs[start:start + b_sz, len(TASKS)] = mmad_avg_diff
        src_diffs[start:start + b_sz, :] = src_avg_diff

    task_ci = {}
    for i, t in enumerate(TASKS):
        lo, hi = np.percentile(task_diffs[:, i], [2.5, 97.5])
        task_ci[t] = (float(lo), float(hi))
    lo, hi = np.percentile(task_diffs[:, len(TASKS)], [2.5, 97.5])
    task_ci["Average"] = (float(lo), float(hi))

    src_ci = {}
    for si, s in enumerate(SOURCES):
        lo, hi = np.percentile(src_diffs[:, si], [2.5, 97.5])
        src_ci[s] = (float(lo), float(hi))
    return task_ci, src_ci


def print_paired_block(label_a, rec_a, label_b, rec_b, n_boot=3000, cfg_a=None, cfg_b=None, strict_protocol=False):
    parity = audit_protocol_parity(label_a, rec_a, label_b, rec_b, cfg_a=cfg_a, cfg_b=cfg_b, strict=strict_protocol)
    mat_a = compute_mmad_matrix(rec_a)
    mat_b = compute_mmad_matrix(rec_b)
    task_ci, src_ci = bootstrap_paired_ci(rec_a, rec_b, n_boot=n_boot)

    keys = sorted(rec_a.keys())
    diff_all = sum(rec_a[k]["pred"] != rec_b[k]["pred"] for k in keys)
    n10_all = sum(rec_a[k]["correct"] == 1 and rec_b[k]["correct"] == 0 for k in keys)
    n01_all = sum(rec_a[k]["correct"] == 0 and rec_b[k]["correct"] == 1 for k in keys)
    p_all = mcnemar_exact_p(n10_all, n01_all)

    print(f"\n=== Paired Comparison: {label_a} - {label_b} (N={len(keys):,}, B={n_boot} image-cluster bootstrap) ===")
    print(parity["message"])
    print(
        f"Overall flips: only_{label_a}={n10_all}, only_{label_b}={n01_all}, "
        f"net={n10_all - n01_all:+d}, McNemar p={p_all:.3e} | pred differs on {100.0 * diff_all / len(keys):.2f}%"
    )
    print(f"{'Task':24s} | {'Diff':>7s} | {'95% CI':>18s} | {label_a:>8s} | {label_b:>8s} | {'only1/only2':>11s} | {'p-val':>9s}")
    print("-" * 102)
    for t in TASKS:
        tk = [k for k in keys if rec_a[k]["task"] == t]
        n10 = sum(rec_a[k]["correct"] == 1 and rec_b[k]["correct"] == 0 for k in tk)
        n01 = sum(rec_a[k]["correct"] == 0 and rec_b[k]["correct"] == 1 for k in tk)
        p = mcnemar_exact_p(n10, n01)
        va, vb = mat_a["Average"][t], mat_b["Average"][t]
        lo, hi = task_ci[t]
        print(f"{t:24s} | {va - vb:+6.2f}p | [{lo:+6.2f}, {hi:+6.2f}] | {va:7.2f}% | {vb:7.2f}% | {n10:5d}/{n01:<5d} | {p:9.2e}")
    va, vb = mat_a["Average"]["Average"], mat_b["Average"]["Average"]
    lo, hi = task_ci["Average"]
    print("-" * 102)
    print(f"{'MMAD Average':24s} | {va - vb:+6.2f}p | [{lo:+6.2f}, {hi:+6.2f}] | {va:7.2f}% | {vb:7.2f}% | {n10_all:5d}/{n01_all:<5d} | {p_all:9.2e}")

    print("\n-- By Source --")
    for s in SOURCES:
        va, vb = mat_a[s]["Average"], mat_b[s]["Average"]
        lo, hi = src_ci[s]
        print(f"  {s:12s}: {va - vb:+6.2f} pp [{lo:+6.2f}, {hi:+6.2f}]  ({va:6.2f}% vs {vb:6.2f}%)")


def print_ad_balance(rec_flow, rec_base):
    print("\n=== Anomaly Detection: Normal vs Defective Accuracy (FlowReg vs Baseline) ===")
    print(f"{'Source':12s} | {'Norm Base':>9s} {'Norm Flow':>9s} {'dNorm':>7s} | {'Def Base':>9s} {'Def Flow':>9s} {'dDef':>7s}")
    print("-" * 74)
    for s in SOURCES:
        ks_n = [k for k, r in rec_base.items() if r["source"] == s and r["task"] == "Anomaly Detection" and r["normal"]]
        ks_d = [k for k, r in rec_base.items() if r["source"] == s and r["task"] == "Anomaly Detection" and not r["normal"]]
        if not ks_n and not ks_d:
            continue
        bn = 100.0 * sum(rec_base[k]["correct"] for k in ks_n) / max(1, len(ks_n)) if ks_n else float("nan")
        fn = 100.0 * sum(rec_flow[k]["correct"] for k in ks_n) / max(1, len(ks_n)) if ks_n else float("nan")
        bd = 100.0 * sum(rec_base[k]["correct"] for k in ks_d) / max(1, len(ks_d)) if ks_d else float("nan")
        fd = 100.0 * sum(rec_flow[k]["correct"] for k in ks_d) / max(1, len(ks_d)) if ks_d else float("nan")
        print(f"{s:12s} | {bn:8.2f}% {fn:8.2f}% {fn - bn:+6.2f}p | {bd:8.2f}% {fd:8.2f}% {fd - bd:+6.2f}p")


def print_letter_bias(rec_flow, rec_base, tasks=("Defect Classification", "Defect Description", "Object Analysis")):
    print("\n=== Letter Prediction Distribution & Gold-Letter Accuracy ===")
    for t in tasks:
        ks = [k for k, r in rec_base.items() if r["task"] == t]
        bc = Counter(rec_base[k]["pred"] for k in ks)
        fc = Counter(rec_flow[k]["pred"] for k in ks)
        gc = Counter(rec_base[k]["gold"] for k in ks)
        letters = sorted(gc.keys())
        print(f"[{t}] (n={len(ks)})")
        parts_b = " ".join(f"{l}:{100*bc[l]/len(ks):4.1f}%" for l in letters)
        parts_f = " ".join(f"{l}:{100*fc[l]/len(ks):4.1f}%" for l in letters)
        parts_g = " ".join(f"{l}:{100*gc[l]/len(ks):4.1f}%" for l in letters)
        print(f"  Gold dist : {parts_g}")
        print(f"  Base pred : {parts_b}")
        print(f"  Flow pred : {parts_f}")


def print_task_forensics(rec_flow, rec_base, mmad_data, task_name, top_k=12, show_examples=8):
    ks = [k for k, r in rec_base.items() if r["task"] == task_name]
    regressed = [k for k in ks if rec_base[k]["correct"] == 1 and rec_flow[k]["correct"] == 0]
    fixed = [k for k in ks if rec_base[k]["correct"] == 0 and rec_flow[k]["correct"] == 1]

    print(f"\n=== Error Forensics: {task_name} (regressed={len(regressed)}, fixed={len(fixed)}, net={len(fixed)-len(regressed):+d}) ===")

    # 1. Sub-task breakdown if OA
    if task_name == "Object Analysis":
        by_sub = defaultdict(list)
        for k in ks:
            by_sub[rec_base[k]["raw_task"]].append(k)
        print("-- Sub-task breakdown --")
        for sub, sks in sorted(by_sub.items()):
            ba = 100.0 * sum(rec_base[k]["correct"] for k in sks) / len(sks)
            fa = 100.0 * sum(rec_flow[k]["correct"] for k in sks) / len(sks)
            print(f"  {sub:18s} (n={len(sks):4d}): Base {ba:6.2f}% -> Flow {fa:6.2f}% ({fa - ba:+6.2f} pp)")

    # 2. Worst & Best categories
    by_cat = defaultdict(list)
    for k in ks:
        by_cat[(rec_base[k]["source"], rec_base[k]["category"])].append(k)
    cat_rows = []
    for (src, cat), cks in by_cat.items():
        ba = 100.0 * sum(rec_base[k]["correct"] for k in cks) / len(cks)
        fa = 100.0 * sum(rec_flow[k]["correct"] for k in cks) / len(cks)
        cat_rows.append((fa - ba, src, cat, len(cks), ba, fa))
    cat_rows.sort()
    print("-- Worst 10 categories (FlowReg - Baseline) --")
    for diff, src, cat, n, ba, fa in cat_rows[:10]:
        print(f"  {src:10s} / {cat:22s} (n={n:3d}): Base {ba:5.1f}% -> Flow {fa:5.1f}% ({diff:+6.1f} pp)")
    print("-- Best 6 categories (FlowReg - Baseline) --")
    for diff, src, cat, n, ba, fa in cat_rows[-6:][::-1]:
        print(f"  {src:10s} / {cat:22s} (n={n:3d}): Base {ba:5.1f}% -> Flow {fa:5.1f}% ({diff:+6.1f} pp)")

    # 3. Option text pattern analysis on regressions (requires mmad_data)
    if mmad_data is not None:
        wrong_opt_counts = Counter()
        missed_gold_counts = Counter()
        pair_counts = Counter()
        for img, idx in regressed:
            q = mmad_data[img]["conversation"][idx]
            opts = q["Options"]
            f_pred = rec_flow[(img, idx)]["pred"]
            gold = rec_base[(img, idx)]["gold"]
            w_txt = opts.get(f_pred, "<INVALID>").strip()
            g_txt = opts.get(gold, "").strip()
            wrong_opt_counts[w_txt] += 1
            missed_gold_counts[g_txt] += 1
            pair_counts[(g_txt, w_txt)] += 1

        print(f"-- Top {top_k} WRONG options chosen by FlowReg (on Base✓ -> Flow✗ regressions) --")
        for txt, cnt in wrong_opt_counts.most_common(top_k):
            print(f"  {cnt:4d}x | {txt[:95]}")
        print(f"-- Top {top_k} GOLD -> WRONG confusion pairs --")
        for (gt, wt), cnt in pair_counts.most_common(top_k):
            print(f"  {cnt:4d}x | GOLD: {gt[:44]:44s}  ==>  FLOW: {wt[:44]}")

        # Concrete examples stratified across sources
        print(f"-- Sample {show_examples} verbatim regressions (Base✓ -> Flow✗) --")
        by_src_reg = defaultdict(list)
        for k in regressed:
            by_src_reg[rec_base[k]["source"]].append(k)
        picked = []
        idx_i = 0
        srcs = sorted(by_src_reg.keys())
        while len(picked) < show_examples and any(by_src_reg[s] for s in srcs):
            s = srcs[idx_i % len(srcs)]
            if by_src_reg[s]:
                picked.append(by_src_reg[s].pop(0))
            idx_i += 1
        for img, idx in picked:
            q = mmad_data[img]["conversation"][idx]
            opts = q["Options"]
            gold = rec_base[(img, idx)]["gold"]
            fp = rec_flow[(img, idx)]["pred"]
            print(f"  * [{canonical_source(img)}/{category_of(img)}] {img} (q#{idx})")
            print(f"    Q   : {q['Question'][:110]}")
            print(f"    GOLD: {gold}. {opts.get(gold, '')[:100]}  (Baseline ✓)")
            print(f"    FLOW: {fp}. {opts.get(fp, '<INVALID>')[:100]}  (FlowReg ✗)")


def print_partial_block(label_a, rec_a, label_b, rec_b, total_expected=39670):
    """Print live apples-to-apples paired comparison on whatever images are finished so far."""
    common = sorted(rec_a.keys() & rec_b.keys())
    if not common:
        print("No completed questions yet in FlowReg database.")
        return
    imgs_done = len({k[0] for k in common})
    pct = 100.0 * len(common) / max(1, total_expected)
    sources_seen = sorted({rec_a[k]["source"] for k in common})
    n10_all = sum(rec_a[k]["correct"] == 1 and rec_b[k]["correct"] == 0 for k in common)
    n01_all = sum(rec_a[k]["correct"] == 0 and rec_b[k]["correct"] == 1 for k in common)
    diff_all = sum(rec_a[k]["pred"] != rec_b[k]["pred"] for k in common)
    p_all = mcnemar_exact_p(n10_all, n01_all)

    print(f"\n=== LIVE PARTIAL CHECK: {label_a} vs {label_b} ===")
    print(f"Progress : {len(common):,}/{total_expected:,} QAs ({pct:5.2f}%) | {imgs_done:,}/8,366 images | Sources so far: {', '.join(sources_seen)}")
    print(f"Flips    : only_{label_a}={n10_all}, only_{label_b}={n01_all}, net={n10_all - n01_all:+d}, McNemar p={p_all:.3e} | pred differs {100.0 * diff_all / len(common):.2f}%")
    print(f"{'Task':24s} | {'N':>6s} | {'Diff':>7s} | {label_a:>8s} | {label_b:>8s} | {'only1/only2':>11s} | {'p-val':>9s}")
    print("-" * 88)

    task_means_a, task_means_b = [], []
    for t in TASKS:
        tk = [k for k in common if rec_a[k]["task"] == t]
        if not tk:
            continue
        if t == "Anomaly Detection":
            norm_k = [k for k in tk if rec_a[k]["normal"]]
            def_k = [k for k in tk if not rec_a[k]["normal"]]
            if norm_k and def_k:
                va = 50.0 * (sum(rec_a[k]["correct"] for k in norm_k) / len(norm_k) + sum(rec_a[k]["correct"] for k in def_k) / len(def_k))
                vb = 50.0 * (sum(rec_b[k]["correct"] for k in norm_k) / len(norm_k) + sum(rec_b[k]["correct"] for k in def_k) / len(def_k))
            else:
                va = 100.0 * sum(rec_a[k]["correct"] for k in tk) / len(tk)
                vb = 100.0 * sum(rec_b[k]["correct"] for k in tk) / len(tk)
        else:
            va = 100.0 * sum(rec_a[k]["correct"] for k in tk) / len(tk)
            vb = 100.0 * sum(rec_b[k]["correct"] for k in tk) / len(tk)
        task_means_a.append(va)
        task_means_b.append(vb)
        n10 = sum(rec_a[k]["correct"] == 1 and rec_b[k]["correct"] == 0 for k in tk)
        n01 = sum(rec_a[k]["correct"] == 0 and rec_b[k]["correct"] == 1 for k in tk)
        p = mcnemar_exact_p(n10, n01)
        print(f"{t:24s} | {len(tk):6d} | {va - vb:+6.2f}p | {va:7.2f}% | {vb:7.2f}% | {n10:5d}/{n01:<5d} | {p:9.2e}")

    micro_a = 100.0 * sum(rec_a[k]["correct"] for k in common) / len(common)
    micro_b = 100.0 * sum(rec_b[k]["correct"] for k in common) / len(common)
    macro_a = sum(task_means_a) / max(1, len(task_means_a))
    macro_b = sum(task_means_b) / max(1, len(task_means_b))
    print("-" * 88)
    print(f"{'Macro (seen tasks)':24s} | {len(common):6d} | {macro_a - macro_b:+6.2f}p | {macro_a:7.2f}% | {macro_b:7.2f}% | {n10_all:5d}/{n01_all:<5d} | {p_all:9.2e}")
    print(f"{'Micro (all seen QAs)':24s} | {len(common):6d} | {micro_a - micro_b:+6.2f}p | {micro_a:7.2f}% | {micro_b:7.2f}%")

    print("\n-- By Source (completed so far) --")
    for s in sources_seen:
        sk = [k for k in common if rec_a[k]["source"] == s]
        sa = 100.0 * sum(rec_a[k]["correct"] for k in sk) / len(sk)
        sb = 100.0 * sum(rec_b[k]["correct"] for k in sk) / len(sk)
        n_im = len({k[0] for k in sk})
        print(f"  {s:12s} ({n_im:4d} img, {len(sk):5d} QAs): {sa - sb:+6.2f} pp  ({sa:6.2f}% vs {sb:6.2f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("runs/mmad-full-qwen3vl8b-1shot-v1/answers.sqlite"))
    parser.add_argument("--flowreg", type=Path, default=Path("runs/flowreg-v1/mmad/flow-L4-K24-best-S4/answers.sqlite"))
    parser.add_argument("--sft", type=Path, default=Path("runs/multidomain-sft-cap1000-seed17-v1/answers.sqlite"))
    parser.add_argument("--mmad-json", type=Path, default=Path("data/mmad/official-20261022/mmad.json"))
    parser.add_argument("--boot", type=int, default=3000)
    parser.add_argument("--partial", "--allow-partial", dest="partial", action="store_true",
                        help="Inspect an in-progress or subset evaluation DB safely (auto-enabled if incomplete)")
    parser.add_argument("--strict-protocol", action="store_true", default=False,
                        help="Fail with non-zero exit code if normal reference paths or max_pixels differ between compared DBs")
    args = parser.parse_args()
    explicit_cli = {a.split("=")[0] for a in sys.argv[1:] if a.startswith("--")}

    cfg_flow = load_db_settings(args.flowreg)
    if "--baseline" not in explicit_cli:
        flow_tmpl = cfg_flow.get("template")
        flow_mp = int(cfg_flow.get("max_pixels") or 0)
        if flow_tmpl in ("random", "similar") and flow_mp == 1003520:
            matched_cand = Path(f"runs/flowreg-v3/mmad/baseline-qwen3vl8b-1mp-{flow_tmpl}/answers.sqlite")
            if matched_cand.is_file():
                args.baseline = matched_cand

    cfg_base = load_db_settings(args.baseline)
    rec_base = load_answers(args.baseline)
    rec_flow = load_answers(args.flowreg)
    mmad_data = json.loads(args.mmad_json.read_text(encoding="utf-8")) if args.mmad_json.is_file() else None

    is_partial = args.partial or (len(rec_flow) < len(rec_base))
    if is_partial:
        common = rec_flow.keys() & rec_base.keys()
        sub_base = {k: rec_base[k] for k in common}
        sub_flow = {k: rec_flow[k] for k in common}
        parity_p = audit_protocol_parity(
            "FlowReg", sub_flow, "Baseline", sub_base, cfg_a=cfg_flow, cfg_b=cfg_base, strict=args.strict_protocol
        )
        print(parity_p["message"])
        print_partial_block("FlowReg", sub_flow, "Baseline", sub_base, total_expected=len(rec_base))
        if args.sft and args.sft.is_file():
            cfg_sft = load_db_settings(args.sft)
            rec_sft = load_answers(args.sft)
            c_sft = rec_flow.keys() & rec_sft.keys()
            if c_sft:
                par_s = audit_protocol_parity(
                    "FlowReg", {k: rec_flow[k] for k in c_sft},
                    "SFT", {k: rec_sft[k] for k in c_sft},
                    cfg_a=cfg_flow, cfg_b=cfg_sft, strict=args.strict_protocol,
                )
                print(par_s["message"])
                print_partial_block("FlowReg", {k: rec_flow[k] for k in c_sft}, "SFT", {k: rec_sft[k] for k in c_sft}, total_expected=len(rec_sft))
        print_ad_balance(sub_flow, sub_base)
        print_task_forensics(sub_flow, sub_base, mmad_data, "Defect Classification", top_k=8, show_examples=4)
        print_task_forensics(sub_flow, sub_base, mmad_data, "Object Analysis", top_k=6, show_examples=4)
        return

    print_paired_block(
        "FlowReg", rec_flow, "Baseline", rec_base,
        n_boot=args.boot, cfg_a=cfg_flow, cfg_b=cfg_base, strict_protocol=args.strict_protocol,
    )
    if args.sft and args.sft.is_file():
        cfg_sft = load_db_settings(args.sft)
        rec_sft = load_answers(args.sft)
        print_paired_block(
            "FlowReg", rec_flow, "SFT", rec_sft,
            n_boot=args.boot, cfg_a=cfg_flow, cfg_b=cfg_sft, strict_protocol=args.strict_protocol,
        )

    print_ad_balance(rec_flow, rec_base)
    print_letter_bias(rec_flow, rec_base)
    print_task_forensics(rec_flow, rec_base, mmad_data, "Defect Classification", top_k=12, show_examples=8)
    print_task_forensics(rec_flow, rec_base, mmad_data, "Object Analysis", top_k=8, show_examples=6)
    print_task_forensics(rec_flow, rec_base, mmad_data, "Defect Description", top_k=8, show_examples=6)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        import os, sys
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        sys.exit(0)
