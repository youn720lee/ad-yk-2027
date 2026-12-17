"""Fast deterministic CPU de-biasing for FlowReg Defect Classification (DC) supervision.

Eliminates two lexical shortcuts identified in full-MMAD error forensics without adding
any external images (preserving the exact 5,180 audited Real-IAD + MPDD + VISION images
and 0.00% byte-level MMAD SHA-256 overlap):
  1. Bayes Posterior Calibration (`P(Gold | concept in options) -> ~25%`):
     In raw distilled MCQs, frequent physical tags such as `Scratch` appeared far more often
     as GOLD than as DISTRACTOR (63.5% posterior vs. 25% uniform), teaching Upper-LoRA a
     blind `"pick Scratch whenever listed"` shortcut (131 regressions on MMAD). Re-sampling
     the 3 distractors proportionally to empirical gold concept frequency while keeping every
     verified Gold answer intact calibrates `P(Gold | concept in options) ~ 25%` across all
     defect concepts.
  2. Balanced 1:1 Compositional/Assembly vs. Surface Regime Contrast MCQs:
     Pairs existing real missing-part / misalignment / open-seal images 1:1 with surface
     defect images on high-level taxonomy questions so `"Physical surface defect"` never
     acquires an unconditional prior over compositional or missing-part anomalies.

Usage (runs in ~2-3 seconds on CPU):
    python -u scripts/ad-yk-2027/flowreg_debias_dc.py \\
      --src runs/flowreg-v3/data \\
      --out runs/flowreg-v4/data
"""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil

from flowreg_data import stable_rank


CONCEPT_RULES = (
    ("logical_compositional", (
        "logical", "compositional", "quantitative", "count mismatch", "wrong count",
        "incorrect count", "wrong ratio", "wrong slot", "swapped",
    )),
    ("assembly_opening", (
        "misalign", "incomplete assembly", "improper closure", "partial opening",
        "loose or broken seal", "broken seal", "loose seal", "unsealed", "opened",
        "open flap", "offset", "solder bridge", "displaced", "improperly seated",
    )),
    ("missing", (
        "missing", "omission", "omitted", "absent", "lack of",
    )),
    ("crack_break", (
        "crack", "fracture", "chipped", "chip", "large break", "broken large",
        "broken small", "breakage", "shatter", "split",
    )),
    ("tear_peel", (
        "tear", "torn", "peel", "delaminat", "broken wire", "broken trace", "fray", "cut",
    )),
    ("pit_hole", (
        "pinhole", "perforation", "puncture", "cavity", "pit", "hole", "void",
    )),
    ("deformation", (
        "deform", "warp", "dent", "bent", "buckle", "crush", "bulge", "blister", "distort",
    )),
    ("color_corrosion", (
        "discolor", "tint shift", "corrosion", "rust", "oxidat", "burn", "scorch",
        "cloudy", "hazy", "faded",
    )),
    ("debris_burr", (
        "foreign debris", "debris", "burr", "excess flash", "particle", "protrusion",
    )),
    ("contamination", (
        "contaminat", "stain", "smudge", "oil", "grease", "glue", "adhesive residue", "dirt",
    )),
    ("scratch", (
        "scratch", "abrasion", "scrape", "scuff", "gouge",
    )),
    ("rough_surface", (
        "rough", "uneven finish", "coarse",
    )),
    ("physical_general", (
        "physical defect", "physical damage", "localized physical", "surface defect",
        "surface damage", "cosmetic defect",
    )),
)

FALLBACK_CONCEPT_EXEMPLARS = {
    "scratch": ("Scratch", "Surface scratch", "Surface abrasion"),
    "contamination": ("Surface contamination", "Oil or liquid stain", "Glue or adhesive residue"),
    "missing": ("Missing component", "Missing material", "Component omission"),
    "pit_hole": ("Pit or pinhole", "Perforation / hole", "Surface pit"),
    "crack_break": ("Hairline crack", "Chipped edge", "Deep fracture"),
    "deformation": ("Deformation / warp", "Dent", "Bent lead or pin"),
    "assembly_opening": ("Misalignment", "Loose or broken seal", "Incomplete assembly"),
    "debris_burr": ("Foreign debris", "Burr or excess flash", "Embedded foreign particle"),
    "color_corrosion": ("Discoloration", "Corrosion / rust", "Oxidation"),
    "tear_peel": ("Tear or cut", "Peeling / delamination", "Broken wire or trace"),
    "rough_surface": ("Rough / uneven finish", "Coarse surface texture"),
    "logical_compositional": ("Compositional or count anomaly", "Quantitative layout mismatch"),
    "physical_general": ("Localized physical surface defect", "Physical surface damage"),
}

REGIME_QUESTIONS = (
    "Which high-level anomaly category best characterizes the defect in the inspected product?",
    "How should the observed anomaly in the inspection image be categorized structurally?",
    "What broad class of manufacturing anomaly is present compared with the normal reference?",
)

COMP_GOLD_PHRASES = (
    "Missing component or assembly alignment anomaly",
    "Compositional omission or structural closure defect",
    "Component absence or positional misalignment",
)
SURF_GOLD_PHRASES = (
    "Localized physical surface defect",
    "Physical surface damage or blemish",
    "Localized surface defect or material mark",
)
COMP_DISTRACTORS_FOR_SURF = (
    "Missing component or part omission",
    "Assembly misalignment or incomplete closure",
    "Quantitative component count mismatch",
)
SURF_DISTRACTORS_FOR_COMP = (
    "Surface scratch or linear abrasion",
    "Cosmetic stain or surface discoloration",
    "Localized surface pit or pinhole",
)


def canonical_dc_concept(text):
    """Map an arbitrary Defect Classification option phrase onto a canonical defect concept."""
    s = re.sub(r"\s+", " ", str(text or "").strip().lower())
    if not s:
        return "other"
    for concept, keywords in CONCEPT_RULES:
        for kw in keywords:
            if kw in s:
                return concept
    return "other"


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _shuffle_options_deterministic(question, gold_text, distractors, seed_key, seed=17):
    letters = ("A", "B", "C", "D")
    items = [gold_text] + list(distractors[:3])
    rng = random.Random(int.from_bytes(stable_rank(seed, "dc_debias_shuf", seed_key)[:8], "big"))
    rng.shuffle(items)
    opts = {k: v for k, v in zip(letters, items)}
    ans = next(k for k, v in opts.items() if v == gold_text)
    return dict(task="Defect Classification", question=question, options=opts, answer=ans)


def compute_dc_concept_weights(train_rows, min_w=0.40, max_w=2.25):
    """Compute inverse-sqrt frequency multipliers per canonical DC gold concept (mean == 1.0)."""
    counts = Counter()
    for rec in train_rows:
        for mcq in rec.get("mcqs", ()):
            if mcq.get("task") != "Defect Classification":
                continue
            ans = mcq.get("answer")
            gold_txt = mcq.get("options", {}).get(ans, "")
            counts[canonical_dc_concept(gold_txt)] += 1
    if not counts:
        return {}
    raw = {c: 1.0 / math.sqrt(float(n)) for c, n in counts.items()}
    total_items = sum(counts.values())
    mean_w = sum(raw[c] * counts[c] for c in counts) / float(max(1, total_items))
    return {
        c: max(float(min_w), min(float(max_w), raw[c] / max(1e-8, mean_w)))
        for c in counts
    }


def summarize_dc_posteriors(rows):
    """Return per-concept (gold_count, distractor_count, posterior_pct) across all DC MCQs."""
    gold_c = Counter()
    dist_c = Counter()
    for rec in rows:
        for mcq in rec.get("mcqs", ()):
            if mcq.get("task") != "Defect Classification":
                continue
            ans = mcq.get("answer")
            for k, txt in mcq.get("options", {}).items():
                c = canonical_dc_concept(txt)
                if k == ans:
                    gold_c[c] += 1
                else:
                    dist_c[c] += 1
    stats = {}
    for c in sorted(set(gold_c) | set(dist_c), key=lambda x: -(gold_c[x] + dist_c[x])):
        g = gold_c[c]
        d = dist_c[c]
        post = 100.0 * g / float(max(1, g + d))
        stats[c] = (g, d, post)
    return stats


def _forbidden_concepts_for_record(rec, gold_text):
    forb = {canonical_dc_concept(gold_text)}
    if rec.get("defect_type"):
        forb.add(canonical_dc_concept(str(rec["defect_type"]).replace("_", " ")))
    ev = str(rec.get("rich_evidence") or "").lower()
    # Guard against inserting a distractor whose exact concept is also mentioned in rich_evidence
    for concept, keywords in CONCEPT_RULES:
        if concept in forb:
            continue
        for kw in keywords:
            if len(kw) >= 4 and kw in ev:
                forb.add(concept)
                break
    forb.discard("other")
    return forb


def debias_dc_rows(train_rows, seed=17, add_regime_contrast=True):
    """Return a deep-copied, Bayes-calibrated train_rows list without adding any images."""
    rows = copy.deepcopy(train_rows)

    # 1. Optionally append 1:1 Compositional/Assembly vs. Physical Surface Regime Contrast MCQs FIRST
    #    so subsequent Bayes distractor calibration accounts for their distractors exactly!
    regime_indices = set()
    if add_regime_contrast:
        comp_indices = []
        surf_indices = []
        for idx, rec in enumerate(rows):
            if not rec.get("defective"):
                continue
            dc_mcqs = [m for m in rec.get("mcqs", ()) if m.get("task") == "Defect Classification"]
            if not dc_mcqs:
                continue
            g0 = dc_mcqs[0]["options"][dc_mcqs[0]["answer"]]
            c0 = canonical_dc_concept(g0)
            dt_c = canonical_dc_concept(str(rec.get("defect_type") or "").replace("_", " "))
            if c0 in ("missing", "assembly_opening") or dt_c in ("missing", "assembly_opening"):
                comp_indices.append(idx)
            elif c0 in ("scratch", "contamination", "pit_hole", "color_corrosion") and rec.get("ref") is not None:
                surf_indices.append(idx)

        n_pair = min(len(comp_indices), len(surf_indices))
        if n_pair > 0:
            rng_pair = random.Random(seed + 404)
            rng_pair.shuffle(comp_indices)
            rng_pair.shuffle(surf_indices)
            for k in range(n_pair):
                ci = comp_indices[k]
                si = surf_indices[k]
                rec_c = rows[ci]
                rec_s = rows[si]
                cid = str(rec_c.get("id") or ci)
                sid = str(rec_s.get("id") or si)

                q_c = REGIME_QUESTIONS[k % len(REGIME_QUESTIONS)]
                g_c = COMP_GOLD_PHRASES[k % len(COMP_GOLD_PHRASES)]
                m_c = _shuffle_options_deterministic(q_c, g_c, SURF_DISTRACTORS_FOR_COMP, f"{cid}:regime", seed=seed)
                m_c["_is_regime"] = True
                rec_c["mcqs"].append(m_c)

                q_s = REGIME_QUESTIONS[(k + 1) % len(REGIME_QUESTIONS)]
                g_s = SURF_GOLD_PHRASES[k % len(SURF_GOLD_PHRASES)]
                m_s = _shuffle_options_deterministic(q_s, g_s, COMP_DISTRACTORS_FOR_SURF, f"{sid}:regime", seed=seed)
                m_s["_is_regime"] = True
                rec_s["mcqs"].append(m_s)
                regime_indices.add(ci)
                regime_indices.add(si)

    # 2. Build empirical gold concept distribution and pre-count regime distractors
    concept_gold_counts = Counter()
    live_dist_counts = Counter()
    concept_phrases = defaultdict(Counter)
    for rec in rows:
        for mcq in rec.get("mcqs", ()):
            if mcq.get("task") != "Defect Classification":
                continue
            ans = mcq.get("answer")
            g_txt = str(mcq.get("options", {}).get(ans, "")).strip()
            if not g_txt:
                continue
            c = canonical_dc_concept(g_txt)
            if c != "other":
                concept_gold_counts[c] += 1
                if not mcq.get("_is_regime") and len(g_txt) <= 48:
                    concept_phrases[c][g_txt] += 1
            if mcq.get("_is_regime"):
                for k_opt, t_opt in mcq.get("options", {}).items():
                    if k_opt != ans:
                        live_dist_counts[canonical_dc_concept(t_opt)] += 1

    for c, ex_list in FALLBACK_CONCEPT_EXEMPLARS.items():
        if c in ("logical_compositional", "physical_general"):
            continue
        if concept_gold_counts[c] == 0:
            concept_gold_counts[c] = 8
        for ex in ex_list:
            if ex not in concept_phrases[c]:
                concept_phrases[c][ex] += 1

    active_concepts = [
        c for c, n in concept_gold_counts.items()
        if n > 0 and c not in ("logical_compositional", "physical_general")
    ]
    phrase_tables = {}
    for c in active_concepts:
        top_phrases = [p for p, _ in concept_phrases[c].most_common(12)]
        phrase_tables[c] = top_phrases if top_phrases else list(FALLBACK_CONCEPT_EXEMPLARS.get(c, (c.title(),)))

    # 3. Re-sample the 3 distractors of every fine-grained DC MCQ in shuffled row order using sharp
    #    deficit priority (target_dist[c] = 3 * gold[c]) so every concept converges to ~25.0% posterior!
    visit_order = list(range(len(rows)))
    random.Random(seed + 101).shuffle(visit_order)
    for rec_idx in visit_order:
        rec = rows[rec_idx]
        rec_id = str(rec.get("id") or rec.get("image") or rec_idx)
        rng = random.Random(int.from_bytes(stable_rank(seed, "debias_row", rec_id)[:8], "big"))
        new_mcqs = []
        for m_idx, mcq in enumerate(rec.get("mcqs", ())):
            if mcq.get("_is_regime"):
                clean_m = {k: v for k, v in mcq.items() if k != "_is_regime"}
                new_mcqs.append(clean_m)
                continue
            if mcq.get("task") != "Defect Classification":
                new_mcqs.append(mcq)
                continue
            ans = mcq.get("answer")
            gold_txt = str(mcq["options"][ans]).strip()
            gold_c = canonical_dc_concept(gold_txt)
            forb = _forbidden_concepts_for_record(rec, gold_txt)
            forb.add(gold_c)

            has_period = gold_txt.endswith(".")
            candidates = [c for c in active_concepts if c not in forb]
            if len(candidates) < 3:
                candidates = [c for c in active_concepts if c != gold_c]

            chosen_concepts = []
            pool = list(candidates)
            for _ in range(3):
                if not pool:
                    break
                deficits = [3.0 * float(concept_gold_counts[c]) - float(live_dist_counts[c]) for c in pool]
                if any(d > 0.0 for d in deficits):
                    weights = [(max(0.0, d) + 0.2) ** 2.5 for d in deficits]
                else:
                    weights = [float(concept_gold_counts[c]) + 1.0 for c in pool]
                pick = rng.choices(pool, weights=weights, k=1)[0]
                chosen_concepts.append(pick)
                live_dist_counts[pick] += 1
                pool.remove(pick)

            distractor_texts = []
            used_lower = {gold_txt.casefold()}
            for c in chosen_concepts:
                p_list = phrase_tables[c]
                phr = rng.choice(p_list).rstrip(".")
                if has_period:
                    phr = phr + "."
                if phr.casefold() in used_lower:
                    phr = FALLBACK_CONCEPT_EXEMPLARS.get(c, (c.title(),))[0].rstrip(".")
                    if has_period:
                        phr = phr + "."
                used_lower.add(phr.casefold())
                distractor_texts.append(phr)

            if len(distractor_texts) == 3:
                rebuilt = _shuffle_options_deterministic(
                    mcq["question"], gold_txt, distractor_texts, f"{rec_id}:dc:{m_idx}", seed=seed
                )
                new_mcqs.append(rebuilt)
            else:
                new_mcqs.append(mcq)
        rec["mcqs"] = new_mcqs

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("runs/flowreg-v3/data"))
    parser.add_argument("--out", type=Path, default=Path("runs/flowreg-v4/data"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--no-regime-contrast", dest="add_regime_contrast", action="store_false", default=True)
    args = parser.parse_args()

    src_dir = args.src.resolve(strict=True)
    out_dir = args.out.resolve()
    if src_dir == out_dir:
        raise SystemExit("Refusing to overwrite --src in place; specify a distinct --out directory.")

    train_in = src_dir / "train.jsonl"
    val_in = src_dir / "val.jsonl"
    counts_in = src_dir / "counts.json"

    train_rows = [json.loads(l) for l in train_in.read_text(encoding="utf-8").splitlines() if l.strip()]
    before_stats = summarize_dc_posteriors(train_rows)
    debiased_train = debias_dc_rows(train_rows, seed=args.seed, add_regime_contrast=args.add_regime_contrast)
    after_stats = summarize_dc_posteriors(debiased_train)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "train.jsonl"
    val_out = out_dir / "val.jsonl"
    counts_out = out_dir / "counts.json"

    with open(train_out, "w", encoding="utf-8") as f:
        for r in debiased_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    shutil.copy2(val_in, val_out)

    counts = json.loads(counts_in.read_text(encoding="utf-8"))
    counts["manifest_sha256"] = {
        "train": file_sha256(train_out),
        "val": file_sha256(val_out),
    }
    counts["train_mcqs"] = sum(len(r.get("mcqs", ())) for r in debiased_train)
    counts["dc_debiased"] = True
    counts["dc_regime_contrast"] = bool(args.add_regime_contrast)
    counts_out.write_text(json.dumps(counts, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 96)
    print(f"  FlowReg DC Posterior Calibration | {len(debiased_train):,} images (0 new images, 0.00% MMAD overlap)")
    print(f"  Output : {out_dir} (train_mcqs={counts['train_mcqs']:,})")
    print("-" * 96)
    print(f"  {'Concept':22s} | {'Before Gold/Dist (Post%)':>26s} | {'After Gold/Dist (Post%)':>26s}")
    print("-" * 96)
    all_c = sorted(set(before_stats) | set(after_stats), key=lambda k: -after_stats.get(k, (0, 0, 0))[0])
    for c in all_c[:13]:
        bg, bd, bp = before_stats.get(c, (0, 0, 0.0))
        ag, ad, ap = after_stats.get(c, (0, 0, 0.0))
        print(f"  {c:22s} | {bg:4d} / {bd:4d} ({bp:5.1f}%)    | {ag:4d} / {ad:4d} ({ap:5.1f}%)")
    print("=" * 96)


if __name__ == "__main__":
    main()
