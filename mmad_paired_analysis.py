"""Paired significance of MMAD score differences between the evaluated models (read-only).

Reads every completed answers.sqlite, checks that all models answered the same questions,
reproduces each scores.csv, then reports exact McNemar tests and image-level bootstrap
intervals for the benchmark scores. Prints to stdout and writes nothing.
"""
import argparse
import math
import os
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ["Anomaly Detection", "Defect Analysis", "Defect Classification", "Defect Description",
         "Defect Localization", "Object Analysis", "Object Classification"]
ABBR = ["AD", "DA", "DC", "DD", "DL", "OA", "OC"]
# MMAD labels object questions by sub-type; its scorer pools both into Object Analysis.
POOLED = {"Object Structure": "Object Analysis", "Object Details": "Object Analysis"}
SOURCES = ["GoodsAD", "MVTec-AD", "MVTec-LOCO", "VisA"]
G1 = "runs/multidomain-grpo-cap1000-steps128-seed17-v1/mmad/"
G2 = "runs/morphology-grpo-cap1000-steps128-seed17-v1/mmad/"
G3 = "runs/cycle-comparison-cap1000-steps128-seed17-v1/mmad/"
MODELS = [
    ("baseline", "runs/mmad-full-qwen3vl8b-1shot-v1"),
    ("sft", "runs/multidomain-sft-cap1000-seed17-v1/mmad/sft"),
    ("grpo", G1 + "grpo"),
    ("response-level-box-grpo", G1 + "response-level-box-grpo"),
    ("evidence-aware-grpo", G1 + "evidence-aware-grpo"),
    ("morphology-correctness-grpo", G2 + "morphology-correctness-grpo"),
    ("morphology-cycle-grpo", G2 + "morphology-cycle-grpo"),
    ("morphology-annotation-grpo", G3 + "morphology-annotation-grpo"),
    ("cyclegrpo-box", G3 + "cyclegrpo-box"),
]
GRPO7 = ["grpo", "response-level-box-grpo", "evidence-aware-grpo", "morphology-correctness-grpo",
         "morphology-cycle-grpo", "morphology-annotation-grpo", "cyclegrpo-box"]
PAIRS = ([("sft", "baseline")] + [(g, "sft") for g in GRPO7] + [
    ("morphology-cycle-grpo", "morphology-annotation-grpo"),
    ("morphology-cycle-grpo", "morphology-correctness-grpo"),
    ("morphology-annotation-grpo", "morphology-correctness-grpo"),
    ("cyclegrpo-box", "morphology-cycle-grpo"),
    ("evidence-aware-grpo", "response-level-box-grpo"),
    ("evidence-aware-grpo", "grpo"),
    ("response-level-box-grpo", "grpo"),
])
# Where cycle_comparison.sh keeps each description-oriented method of a run.
LATER = {"morphology-correctness-grpo": "morphology-grpo-", "morphology-annotation-grpo": "cycle-comparison-",
         "morphology-cycle-grpo": "morphology-grpo-", "cyclegrpo-box": "cycle-comparison-"}
CONTRASTS = [pair for pair in PAIRS if pair[0] in LATER and pair[1] in LATER]
# Candidate scoring rules, most likely first; the one that reproduces the saved scores.csv is used.
AD_RULES = {
    "b": ("balanced/path", "AD averages normal and defective accuracy, normal = image path contains 'good'"),
    "a": ("balanced/defect-q", "AD averages normal and defective accuracy, defective = image has a Defect* question"),
    "c": ("plain", "AD plain accuracy"),
}
INVALID_RULES = {"wrong": "an invalid prediction counts as wrong",
                 "dropped": "invalid predictions are left out of the score"}
EXPECTED_ROWS = 39670
B = 10000
CHUNK = 1000
SEED = 20271207
TOL = 0.011
K = 8  # columns 0..6 = tasks (AD defective or all AD), 7 = AD on normal images
T0 = time.time()


def out(text=""):
    print(str(text).encode("ascii", "backslashreplace").decode("ascii"))


def stop(message):
    out("!!! STOP: " + message)
    sys.exit(1)


def show(value, width=12):
    if value is None:
        return "NULL"
    text = ascii(value)
    return text if len(text) <= width else text[:width - 3] + "..'"


def fmt_p(p):
    if p == 0:
        return "<1e-300"
    return "%.4f" % p if p >= 1e-4 else "%.1e" % p


def mcnemar(b, c):
    """Exact two-sided McNemar: 2 * P(X <= min(b, c)), X ~ Binomial(b + c, 1/2), capped at 1."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    base = math.lgamma(n + 1)
    logs = [base - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(k + 1)]
    top = max(logs)
    log_tail = top + math.log(sum(math.exp(x - top) for x in logs)) - n * math.log(2.0)
    return min(1.0, math.exp(log_tail + math.log(2.0)))


def source_of(prefix):
    key = "".join(ch for ch in prefix.lower() if ch.isalnum())
    if key.startswith("ds"):
        key = key[2:]
    return {"mvtec": "MVTec-AD", "mvtecad": "MVTec-AD", "mvtecloco": "MVTec-LOCO",
            "visa": "VisA", "goodsad": "GoodsAD"}.get(key)


def load(rel):
    db = Path(rel) / "answers.sqlite"
    if not db.is_file():
        return None
    con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        return con.execute("SELECT image, idx, task, gold, pred FROM answers ORDER BY image, idx").fetchall()
    finally:
        con.close()


def read_csv_table(rel):
    path = Path(rel) / "scores.csv"
    try:
        df = pd.read_csv(path, index_col=0)
        df.index = [str(i).strip() for i in df.index]
        df.columns = [str(c).strip() for c in df.columns]
        return df.loc[SOURCES + ["Average"], TASKS + ["Average"]].astype(float).to_numpy()
    except Exception as error:
        return "unreadable %s: %s" % (path, error)


def later_runs(suffixes):
    """Methods of later runs, each paired with SFT, its first run, the original model and its controls."""
    models, pairs = [], []
    for suffix in dict.fromkeys(suffixes):
        name = {arm: "%s@%s" % (arm, suffix) for arm in LATER}   # the whole suffix keeps two runs apart
        models += [(name[arm], "runs/%s%s/mmad/%s" % (LATER[arm], suffix, arm)) for arm in LATER]
        for arm in LATER:
            pairs += [(name[arm], "sft"), (name[arm], arm), (name[arm], "baseline")]
        pairs += [(name[first], name[second]) for first, second in CONTRASTS]
    return models, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Same rule as the shell entry points: $AD_YK_PROJECT_ROOT, otherwise two levels above this file.
    default_root = os.environ.get("AD_YK_PROJECT_ROOT") or Path(__file__).resolve().parent / ".." / ".."
    parser.add_argument("--root", type=Path, default=Path(default_root),
                        help="Project root containing runs/ (default: two levels above this file)")
    parser.add_argument("--replicates", type=int, default=B, help="Bootstrap replicates")
    parser.add_argument("--also", action="append", default=[], metavar="RUN",
                        help="Also compare the methods of a later run, named by its folder suffix "
                             "such as cap1000-steps1344-seed17-lr1e-5-v1 (repeatable)")
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("Use at least one bootstrap replicate")
    replicates = args.replicates
    os.chdir(args.root)
    out("== MMAD paired analysis (read-only) ==")
    out("root: %s | python %s | numpy %s | pandas %s" % (os.getcwd(), sys.version.split()[0], np.__version__, pd.__version__))
    later, later_pairs = later_runs(args.also)
    models = MODELS + later
    pairs = PAIRS + later_pairs

    # ---------- 1. load and integrity ----------
    names, rows, loaded = [], [], []
    for name, rel in models:
        try:
            r = load(rel)
        except sqlite3.Error as error:   # an evaluation that is being written right now
            if (name, rel) not in later:
                raise
            out("unreadable for now, left out: %s (%s)" % (name, error))
            continue
        if r is None:
            if (name, rel) in later:
                out("not evaluated yet: %s" % name)
            else:
                out("WARNING: missing %s/answers.sqlite -> model %s skipped" % (rel, name))
            continue
        if (name, rel) in later and rows and len(r) != len(rows[0]):
            out("evaluation in progress, left out: %s (%d of %d answers)" % (name, len(r), len(rows[0])))
            continue
        if (name, rel) in later and not (Path(rel) / "evaluation_receipt.json").is_file():
            out("evaluation not recorded as complete yet, left out: %s" % name)
            continue
        names.append(name)
        rows.append(r)
        loaded.append(rel)
    if not names or names[0] != "baseline":
        stop("baseline answers.sqlite is missing")
    M = len(names)
    MI = {n: i for i, n in enumerate(names)}
    base = rows[0]
    keys0 = [(r[0], r[1]) for r in base]
    stored0 = [r[2] for r in base]
    gold0 = [r[3] for r in base]
    counts = sorted(set(len(r) for r in rows))
    if len(counts) == 1:
        out("rows: all %d models have %d rows" % (M, counts[0]))
    else:
        for i in range(0, M, 3):
            out("rows: " + " | ".join("%s=%d" % (n, len(r)) for n, r in zip(names[i:i + 3], rows[i:i + 3])))
    bad = False
    for n, r in zip(names[1:], rows[1:]):
        keys = [(x[0], x[1]) for x in r]
        if keys != keys0:
            a, b = set(keys0), set(keys)
            out("INTEGRITY: %s keys differ: only in baseline=%d, only in %s=%d" % (n, len(a - b), n, len(b - a)))
            bad = True
            continue
        dt = sum(1 for x, t in zip(r, stored0) if x[2] != t)
        dg = sum(1 for x, g in zip(r, gold0) if x[3] != g)
        if dt or dg:
            out("INTEGRITY: %s has %d task and %d gold mismatches vs baseline" % (n, dt, dg))
            bad = True
    if bad:
        stop("models do not share identical (image, idx, task, gold); nothing else computed")
    stored = Counter(stored0)
    task0 = [POOLED.get(t, t) for t in stored0]
    unknown = sorted((ascii(t), c) for t, c in stored.items() if POOLED.get(t, t) not in TASKS)
    if unknown:
        stop("unknown task labels (label: questions): " + ", ".join("%s: %d" % u for u in unknown))
    Q = len(keys0)
    images = [k[0] for k in keys0]
    uimg, img_of_q = np.unique(np.array(images, dtype=object), return_inverse=True)
    img_of_q = np.asarray(img_of_q).reshape(-1)
    NI = len(uimg)
    out("integrity: OK, %d models share %d keys over %d images with identical task and gold%s"
        % (M, Q, NI, "" if Q == EXPECTED_ROWS else " (NOTE: expected %d rows)" % EXPECTED_ROWS))
    task_id = np.array([TASKS.index(t) for t in task0])
    per_task = []
    for t, name in enumerate(TASKS):
        text = "%s %d" % (ABBR[t], int((task_id == t).sum()))
        merged = ["%s %d" % (label, stored[label]) for label in sorted(POOLED) if POOLED[label] == name and stored[label]]
        if merged:
            text += " (" + " + ".join((["%s %d" % (name, stored[name])] if stored[name] else []) + merged) + ")"
        per_task.append(text)
    out("questions per task: " + " | ".join(per_task))

    prefixes = Counter(str(i).split("/")[0] for i in uimg)
    mapping = {p: source_of(p) for p in prefixes}
    out("prefixes: " + " | ".join("%s->%s (%d img)" % (p, mapping[p], c) for p, c in sorted(prefixes.items())))
    if any(v is None for v in mapping.values()) or sorted(set(mapping.values())) != sorted(SOURCES):
        stop("image prefixes do not map onto the four sources %s" % SOURCES)
    img_src = np.array([SOURCES.index(mapping[str(i).split("/")[0]]) for i in uimg])
    q_src = img_src[img_of_q]
    is_defect_q = np.array([t.startswith("Defect") for t in task0])
    defective_a = np.bincount(img_of_q, weights=is_defect_q, minlength=NI) > 0
    normal_a = ~defective_a
    normal_b = np.array(["good" in str(i) for i in uimg])   # the benchmark scorer's test
    local = np.zeros(NI, dtype=np.int64)
    n_src = []
    for s in range(4):
        w = np.where(img_src == s)[0]
        local[w] = np.arange(len(w))
        n_src.append(len(w))
    line = []
    for s in range(4):
        w = img_src == s
        line.append("%s %d img (normal by path=%d, by questions=%d, agree %d)"
                    % (SOURCES[s], w.sum(), (normal_b & w).sum(), (normal_a & w).sum(), ((normal_a == normal_b) & w).sum()))
    out("images: " + " | ".join(line[:2]))
    out("images: " + " | ".join(line[2:]))
    disagree = np.where(normal_a != normal_b)[0]
    if len(disagree):
        out("images where the two normal rules disagree (first 5 of %d): %s"
            % (len(disagree), " ".join(str(uimg[i]) for i in disagree[:5])))

    preds = [np.array([x[4] for x in r], dtype=object) for r in rows]
    gold = np.array(gold0, dtype=object)
    answered = np.array([[p is not None and str(p).strip() != "" for p in pr] for pr in preds], dtype=float)
    invalid_n = [int(Q - a.sum()) for a in answered]
    some = ["%s %d" % (n, c) for n, c in zip(names, invalid_n) if c]
    out("invalid predictions (NULL or empty): " + (", ".join(some) if some else "none")
        + ("; none in the other %d models" % (M - len(some)) if some and len(some) < M else ""))
    for m, n in enumerate(names):
        if invalid_n[m]:
            where = Counter("%s %s%s" % (SOURCES[q_src[q]], ABBR[task_id[q]],
                                         "" if task_id[q] else ("(normal)" if normal_b[img_of_q[q]] else "(defective)"))
                            for q in np.where(answered[m] == 0)[0])
            out("  %s: %s" % (n, ", ".join("%s x%d" % kv for kv in sorted(where.items()))))
    values = Counter(gold0)
    out("gold values: " + " ".join("%s:%d" % (show(k), v) for k, v in values.most_common(8))
        + (" +%d other values" % (len(values) - 8) if len(values) > 8 else ""))
    corr = {"exact": np.array([[p is not None and p == g for p, g in zip(pr, gold0)] for pr in preds], dtype=float)}
    relaxed = np.array([[p is not None and str(p).strip().upper() == str(g).strip().upper()
                         for p, g in zip(pr, gold0)] for pr in preds], dtype=float)
    if not np.array_equal(relaxed, corr["exact"]):
        corr["strip-upper"] = relaxed
    ones = np.ones_like(answered)

    # ---------- per-image count matrices and scoring ----------
    def build(cfg):
        ck, rule, invalid = cfg
        cm = corr[ck]
        nm = answered if invalid == "dropped" else ones
        col = task_id.copy()
        if rule in ("a", "b"):
            nimg = normal_a if rule == "a" else normal_b
            col[(task_id == 0) & nimg[img_of_q]] = 7
        Xs = []
        for s in range(4):
            sel = q_src == s
            I = n_src[s]
            key = local[img_of_q[sel]] * K + col[sel]
            parts = [np.bincount(key, weights=nm[m, sel], minlength=I * K).reshape(I, K) for m in range(M)]
            parts += [np.bincount(key, weights=cm[m, sel], minlength=I * K).reshape(I, K) for m in range(M)]
            Xs.append(np.concatenate(parts, axis=1).astype(np.float64))   # [images, M*K counted | M*K correct]
        return Xs

    def score(Ts, balanced):
        per = []
        for T in Ts:
            Nt = T[:, :M * K].reshape(T.shape[0], M, K)
            Ct = T[:, M * K:].reshape(T.shape[0], M, K)
            with np.errstate(invalid="ignore", divide="ignore"):
                acc = Ct / Nt
            sc = acc[:, :, :7].copy()
            if balanced:
                a, d = acc[:, :, 0], acc[:, :, 7]
                sc[:, :, 0] = np.where(np.isnan(a), d, np.where(np.isnan(d), a, (a + d) / 2))
            per.append(sc * 100.0)
        P = np.stack(per, 1)                              # [b, 4, M, 7]
        srcavg = P.mean(-1)                               # [b, 4, M]
        metr = np.concatenate([P.mean(1), srcavg.mean(1)[..., None]], -1)  # [b, M, 8]
        return P, srcavg, metr

    def point_tables(cfg):
        Xs = build(cfg)
        P, srcavg, metr = score([X.sum(0, keepdims=True) for X in Xs], cfg[1] in ("a", "b"))
        tab = np.zeros((M, 5, 8))
        tab[:, :4, :7] = P[0].transpose(1, 0, 2)
        tab[:, :4, 7] = srcavg[0].T
        tab[:, 4, :] = metr[0]
        return tab

    # ---------- 2. score reproduction ----------
    labels = TASKS + ["MMAD Average"]
    rown = SOURCES + ["Average"]
    csvs = [read_csv_table(rel) for rel in loaded]
    for n, c in zip(names, csvs):
        if isinstance(c, str):
            out("WARNING: %s scores.csv %s" % (n, c))
    checked = [m for m in range(M) if not isinstance(csvs[m], str)]
    invalid_rules = ["wrong", "dropped"] if any(invalid_n) else ["wrong"]
    configs = [(ck, rule, inv) for ck in corr for inv in invalid_rules for rule in AD_RULES]
    tables, errors = {}, {}
    for cfg in configs:
        tables[cfg] = point_tables(cfg)
        errors[cfg] = max([float(np.nanmax(np.abs(tables[cfg][m] - csvs[m]))) for m in checked], default=float("inf"))
    chosen = min(configs, key=lambda cfg: errors[cfg])   # the first of equally good rules wins
    out("rule search, max |ours - scores.csv| over %d models x 40 cells:" % len(checked))
    for ck in corr:
        for inv in invalid_rules:
            out("  %s match, invalid %s: " % (ck, inv)
                + " | ".join("%s %.4f" % (AD_RULES[rule][0], errors[ck, rule, inv]) for rule in AD_RULES))
    out("chosen: correct = %s match; %s; %s" % (chosen[0], AD_RULES[chosen[1]][1], INVALID_RULES[chosen[2]]))
    tab = tables[chosen]
    if not checked:
        out("!!! NO scores.csv COULD BE READ: THE RULE ABOVE IS THE BENCHMARK'S AND WAS NOT CHECKED AGAINST SAVED SCORES")
    elif errors[chosen] > TOL:
        out("!" * 100)
        out("!!! NO RULE REPRODUCES EVERY scores.csv WITHIN %.3f; THE CLOSEST RULE IS USED. Largest gaps:" % TOL)
        gaps = sorted(((abs(tab[m][r, c] - csvs[m][r, c]), m, r, c) for m in checked for r in range(5) for c in range(8)
                       if not np.isnan(tab[m][r, c] - csvs[m][r, c])), reverse=True)[:8]
        for gap, m, r, c in gaps:
            out("!!!   %s | %s | %s: ours %.4f, scores.csv %.4f" % (names[m], rown[r], labels[c], tab[m][r, c], csvs[m][r, c]))
        out("!" * 100)
    rep = []
    for m, n in enumerate(names):
        c = csvs[m]
        if isinstance(c, str):
            rep.append("%s: csv unreadable" % n)
        else:
            rep.append("%s %.4f (%.2f/%.3f)" % (n, np.nanmax(np.abs(tab[m] - c)), c[4, 7], tab[m, 4, 7]))
    out("reproduction per model with the chosen rule: max |ours - scores.csv| over 40 cells (MMAD Average csv/ours):")
    for i in range(0, M, 3):
        out("  " + " | ".join(rep[i:i + 3]))

    # ---------- 3c. bootstrap ----------
    t1 = time.time()
    Xs = build(chosen)
    balanced = chosen[1] in ("a", "b")
    point = score([X.sum(0, keepdims=True) for X in Xs], balanced)[2][0]   # [M, 8]
    rng = np.random.default_rng(SEED)
    boot = np.empty((replicates, M, 8))
    boot_source = np.empty((replicates, 4, M, 8))   # within each source: the seven tasks and their mean
    for start in range(0, replicates, CHUNK):
        b = min(CHUNK, replicates - start)
        Ts = []
        for X in Xs:
            I = X.shape[0]
            draw = rng.integers(0, I, size=(b, I))
            draw += (np.arange(b, dtype=np.int64) * I)[:, None]
            W = np.bincount(draw.ravel(), minlength=b * I).reshape(b, I).astype(np.float64)
            Ts.append(W @ X)
        by_source, source_mean, overall = score(Ts, balanced)
        boot[start:start + b] = overall
        boot_source[start:start + b] = np.concatenate([by_source, source_mean[..., None]], -1)
    nan_reps = int(np.isnan(boot).any(axis=(1, 2)).sum())
    out("bootstrap: %d replicates, images resampled within source, seed %d, %.1fs%s"
        % (replicates, SEED, time.time() - t1, "" if not nan_reps else ", %d replicates had an empty cell (ignored)" % nan_reps))

    # ---------- 3. pairs ----------
    out("")
    out("Per pair 'first - second': diff in pp [95% bootstrap percentile CI]; scores first/second; only1/only2 = questions only")
    out("the first/second model got right (an invalid prediction is not right); p = exact two-sided McNemar on those questions.")
    for pi, (f, s) in enumerate(pairs):
        if f not in MI or s not in MI:
            out("-- [%d] %s - %s: skipped (model missing)" % (pi + 1, f, s))
            continue
        i, j = MI[f], MI[s]
        cf, cs = corr[chosen[0]][i] > 0, corr[chosen[0]][j] > 0
        b1, b2 = int((cf & ~cs).sum()), int((~cf & cs).sum())
        differs = 100.0 * float(np.mean(preds[i] != preds[j]))
        out("-- [%d] %s - %s | all %d q: only1=%d only2=%d net=%+d p=%s | pred differs on %.2f%%"
            % (pi + 1, f, s, Q, b1, b2, b1 - b2, fmt_p(mcnemar(b1, b2)), differs))
        d = boot[:, i, :] - boot[:, j, :]
        lo = np.nanpercentile(d, 2.5, axis=0)
        hi = np.nanpercentile(d, 97.5, axis=0)
        for t in range(8):
            txt = "   %-21s %+7.3f [%+7.3f,%+7.3f]  %6.2f/%6.2f" % (labels[t], point[i, t] - point[j, t], lo[t], hi[t], point[i, t], point[j, t])
            if t < 7:
                w = task_id == t
                t1c, t2c = int((cf & ~cs & w).sum()), int((~cf & cs & w).sum())
                txt += "  only1=%5d only2=%5d p=%s" % (t1c, t2c, fmt_p(mcnemar(t1c, t2c)))
            out(txt)
        changed = preds[i] != preds[j]
        out("   pred differs by task (%): "
            + " | ".join("%s %.2f" % (ABBR[t], 100.0 * changed[task_id == t].mean()) for t in range(7)))
        if s == "sft" and f != "baseline":
            # Did training after SFT return answers to what the original model said?
            # An invalid prediction never counts as repeating the original model.
            back = changed & (answered[i] > 0) & (preds[i] == preds[MI["baseline"]])
            cells = []
            for t in range(7):
                n = int(changed[task_id == t].sum())
                cells.append("%s %s" % (ABBR[t], "%.1f" % (100.0 * back[task_id == t].sum() / n) if n else "n/a"))
            total = int(changed.sum())
            out("   of the %d differing answers, %d (%s) repeat the baseline's answer; by task (%% of the differing): %s"
                % (total, int(back.sum()), "%.1f%%" % (100.0 * back.sum() / total) if total else "n/a", " | ".join(cells)))

    # ---------- 4. baseline vs sft ----------
    if "sft" in MI:
        ib, isf = MI["baseline"], MI["sft"]
        later_loaded = [n for n, _ in later if n in MI]
        for title, g in (("baseline", tab[ib]), ("sft", tab[isf]), ("sft - baseline", tab[isf] - tab[ib])):
            out("")
            out("== per-source scores: %s ==" % title)
            out("%-11s" % "" + "".join("%8s" % a for a in ABBR + ["Avg"]))
            for r in range(5):
                fm = "%+8.2f" if "-" in title else "%8.2f"
                out("%-11s" % rown[r] + "".join(fm % v for v in g[r]))
        # Images are resampled within a source, so each source has its own interval.
        for f, s in [("sft", "baseline")] + [(n, "sft") for n in later_loaded]:
            d = boot_source[:, :, MI[f], :] - boot_source[:, :, MI[s], :]
            lo, hi = np.nanpercentile(d, 2.5, axis=0), np.nanpercentile(d, 97.5, axis=0)
            out("")
            out("== per-source differences in pp with 95%% bootstrap intervals: %s - %s ==" % (f, s))
            out("%-17s" % "" + "".join("%8s" % a for a in ABBR + ["Avg"]))
            for r in range(4):
                for label, values in (("diff", tab[MI[f], r] - tab[MI[s], r]), ("low", lo[r]), ("high", hi[r])):
                    out("%-11s %-5s" % (rown[r], label) + "".join("%+8.2f" % v for v in values))
        for t in ("Defect Classification", "Defect Description"):
            w = task_id == TASKS.index(t)
            out("")
            out("== %s: letter distributions (n=%d) ==" % (t, int(w.sum())))
            for lab, arr in [("gold", gold[w]), ("baseline pred", preds[ib][w]), ("sft pred", preds[isf][w])] + [
                    (n + " pred", preds[MI[n]][w]) for n in later_loaded]:
                cnt = Counter(arr.tolist()).most_common()
                txt = " ".join("%s:%d" % (show(k), v) for k, v in cnt[:14])
                if len(cnt) > 14:
                    txt += " +%d other values (%d q)" % (len(cnt) - 14, sum(v for k, v in cnt[14:]))
                out("  %-14s %s" % (lab, txt))
            ok_b = corr[chosen[0]][ib][w] > 0
            ok_s = corr[chosen[0]][isf][w] > 0
            gl = gold[w]
            letters = sorted(set(gl.tolist()), key=lambda x: (x is None, str(x)))
            accs = []
            for k in letters:
                kk = gl == k
                accs.append("%s %.1f/%.1f" % (show(k), 100 * ok_b[kk].mean(), 100 * ok_s[kk].mean()))
            out("  %-14s %s" % ("acc by gold b/s", " | ".join(accs)))
            for n in later_loaded:
                ok = corr[chosen[0]][MI[n]][w] > 0
                out("  acc by gold, %s: %s" % (n, " | ".join("%s %.1f" % (show(k), 100 * ok[gl == k].mean()) for k in letters)))
    out("")
    out("done in %.1fs" % (time.time() - T0))


if __name__ == "__main__":
    main()
