"""CPU unit tests for flowreg_eval_fast.py (left-padded batch equivalence, regex, scoring)."""
from types import SimpleNamespace
import sqlite3
import tempfile
from pathlib import Path
import unittest

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import flowreg_eval_fast as fef
from flowreg_model import FlowRegModule, FlowRegWrapper


class _MaskAwareMockLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states, attention_mask=None):
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        if seq_len == 1:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=hidden_states.device))
            if attention_mask is not None:
                key_ok = attention_mask.bool()[:, None, :]  # [B, 1, L]
                full_mask = causal.unsqueeze(0) & key_ok    # [B, L, L]
                # Ensure padded query rows have at least self-attention to avoid NaN softmax
                diag = torch.eye(seq_len, dtype=torch.bool, device=hidden_states.device).unsqueeze(0)
                full_mask = full_mask | diag
            else:
                full_mask = causal.unsqueeze(0)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=full_mask)
        return hidden_states + 0.1 * self.o_proj(attn)


class _MaskAwareMockQwen3VL(nn.Module):
    def __init__(self, vocab_size=64, hidden_size=32, num_layers=6):
        super().__init__()
        self.config = SimpleNamespace(
            image_token_id=10,
            vision_start_token_id=11,
            vision_end_token_id=12,
            text_config=SimpleNamespace(hidden_size=hidden_size),
        )
        self.generation_config = SimpleNamespace(eos_token_id=2)
        embed = nn.Embedding(vocab_size, hidden_size)
        layers = nn.ModuleList([_MaskAwareMockLayer(hidden_size) for _ in range(num_layers)])
        self.model = SimpleNamespace(language_model=SimpleNamespace(embed_tokens=embed, layers=layers))
        self.embed_tokens = embed
        self.decoder_layers = layers
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, input_ids, attention_mask=None, **kwargs):
        hidden = self.embed_tokens(input_ids)
        for layer in self.decoder_layers:
            hidden = layer(hidden, attention_mask=attention_mask)
        return SimpleNamespace(logits=self.lm_head(hidden))

    def generate(self, input_ids, attention_mask=None, max_new_tokens=2, **kwargs):
        out = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = [input_ids, next_tok]
        for _ in range(max_new_tokens - 1):
            step_out = self.forward(input_ids=next_tok)
            next_tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
        return torch.cat(generated, dim=1)


class FlowRegEvalFastTests(unittest.TestCase):
    def test_parse_prediction_matches_official_regex(self):
        opts = {"A": "Yes", "B": "No", "C": "Maybe"}
        self.assertEqual(fef.parse_prediction("A", opts)[0], "A")
        self.assertEqual(fef.parse_prediction("Answer: B.", opts)[0], "B")
        self.assertEqual(fef.parse_prediction("(C) because", opts)[0], "C")
        self.assertEqual(fef.parse_prediction("D", opts)[0], "")
        self.assertEqual(fef.parse_prediction("The answer is A", opts)[0], "")

    def test_batched_left_padded_flowreg_v2_matches_single_item_exactly(self):
        """Crucial fairness check: FlowReg v2 (gated + q_cond + 4 slots) batched == single-item."""
        torch.manual_seed(42)
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        mod = FlowRegModule(
            hidden_size=32, num_registers=8, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, ode_steps=4,
            condition_on_question=True, use_gate=True, num_slots=4, placeholder_token_id=9,
        ).eval()
        # Non-zero weights so velocity_net & gate_net actually transport registers!
        with torch.no_grad():
            mod.register_embeds.normal_(0.0, 0.2)
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.05)
            mod.velocity_net.gate_net[2].weight.normal_(0.0, 0.1)
        wrapper = FlowRegWrapper(base, mod).eval()

        # 3 variable-length prompts (ref + query + distinct question tails)
        seqs = [
            torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 10, 12, 20, 21]]),
            torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 10, 12, 22, 23, 24, 25]]),
            torch.tensor([[1, 11, 10, 12, 5, 11, 10, 10, 12, 30, 31, 32]]),
        ]
        items = [
            {
                "inputs": {
                    "input_ids": s,
                    "attention_mask": torch.ones_like(s),
                    "mm_token_type_ids": (s == 10).long(),
                }
            }
            for s in seqs
        ]

        # Single-item reference forward logits & generated tokens
        single_logits = []
        single_gens = []
        with torch.inference_mode():
            for it in items:
                out_s, _, _ = wrapper.forward_with_registers(it["inputs"])
                single_logits.append(out_s.logits[0, -1, :])
                g_s = wrapper.generate(**it["inputs"], max_new_tokens=2)
                single_gens.append(g_s[0, it["inputs"]["input_ids"].shape[1]:])

        # Left-padded batched forward logits & generated tokens
        batch = fef.collate_left_padded(items, pad_token_id=0)
        self.assertEqual(batch["input_ids"].shape, (3, 15))
        with torch.inference_mode():
            out_b, _, _ = wrapper.forward_with_registers(batch)
            g_b = wrapper.generate(**batch, max_new_tokens=2)
            gen_b = g_b[:, batch["input_ids"].shape[1]:]

        for i in range(3):
            self.assertTrue(
                torch.allclose(out_b.logits[i, -1, :], single_logits[i], atol=1e-5),
                f"Batched vs single logits mismatch on row {i}: max diff={(out_b.logits[i, -1, :] - single_logits[i]).abs().max().item()}",
            )
            self.assertEqual(gen_b[i].tolist(), single_gens[i].tolist())

    def test_stratified_selection_and_scores_and_verify_db(self):
        data = {}
        rows = []
        for s in ("GoodsAD", "DS-MVTec", "MVTec-LOCO", "VisA"):
            for kind in ("good", "defect"):
                for i in range(4):
                    img = f"{s}/cat/test/{kind}/{i:03d}.png"
                    data[img] = {"conversation": [{"type": "Anomaly Detection", "Answer": "A"}]}
                    rows.append((img, 0, "ref.png", "Anomaly Detection", "A", "A" if kind == "good" else "B", "A"))
                    rows.append((img, 1, "ref.png", "Object Structure", "A", "A", "A"))
        picked = fef.select_stratified_mmad_images(data, per_source=4)
        self.assertEqual(len(picked), 16)

        df = pd.DataFrame(rows, columns=["image", "idx", "ref", "task", "gold", "pred", "raw"])
        table, _ = fef.compute_scores_table(df)
        self.assertAlmostEqual(table.at["Average", "Anomaly Detection"], 50.0)
        self.assertAlmostEqual(table.at["Average", "Object Analysis"], 100.0)
        self.assertAlmostEqual(table.at["Average", "Average"], 75.0)

        with tempfile.TemporaryDirectory() as tmp:
            dbp = Path(tmp) / "official.sqlite"
            con = sqlite3.connect(dbp)
            con.execute("CREATE TABLE answers (image TEXT, idx INTEGER, ref TEXT, task TEXT, gold TEXT, pred TEXT, raw TEXT)")
            con.executemany("INSERT INTO answers VALUES (?,?,?,?,?,?,?)", rows)
            con.commit()
            con.close()
            fef.verify_against_official_db(rows, dbp)

    def test_max_pixels_and_template_resolution_helpers(self):
        row = {
            "random_templates": ["GoodsAD/box/train/good/rnd_01.jpg"],
            "similar_templates": ["GoodsAD/box/train/good/sim_07.jpg"],
        }
        self.assertEqual(fef.resolve_reference_rel(row, template="random"), "GoodsAD/box/train/good/rnd_01.jpg")
        self.assertEqual(fef.resolve_reference_rel(row, template="similar"), "GoodsAD/box/train/good/sim_07.jpg")
        self.assertEqual(
            fef.resolve_reference_rel({"random_templates": ["r.png"]}, template="similar"),
            "r.png",
        )

        class _DummyImgProc:
            def __init__(self):
                self.size = {"shortest_edge": 65536, "longest_edge": 16777216}
                self.max_pixels = 16777216

        class _DummyProc:
            def __init__(self):
                self.image_processor = _DummyImgProc()

        p = _DummyProc()
        fef.apply_max_pixels_to_processor(p, 0)
        self.assertEqual(p.image_processor.size["longest_edge"], 16777216)
        fef.apply_max_pixels_to_processor(p, 1003520)
        self.assertEqual(p.image_processor.size["longest_edge"], 1003520)
        self.assertEqual(p.image_processor.max_pixels, 1003520)

    def test_speculative_multitoken_verification_guard_and_direct_as_draft_routing(self):
        """Verify multi-token speculative verification steps skip prefill hooks and Direct-as-Draft routes cleanly."""
        class _SpeculativeMockQwen(_MaskAwareMockQwen3VL):
            def generate(self, input_ids, attention_mask=None, max_new_tokens=4, **kwargs):
                # Step 1: full prompt prefill
                out0 = self.forward(input_ids=input_ids, attention_mask=attention_mask)
                tok1 = out0.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                # Step 2: simulate a 5-token speculative verification pass (seq_len=5 > 1 after prefill!)
                draft_chunk = tok1.repeat(1, 5)
                out_verify = self.forward(input_ids=draft_chunk)
                accepted = out_verify.logits[:, :max_new_tokens, :].argmax(dim=-1)
                return torch.cat([input_ids, accepted], dim=1)

        torch.manual_seed(7)
        base = _SpeculativeMockQwen(vocab_size=64, hidden_size=32, num_layers=6).eval()
        mod = FlowRegModule(
            hidden_size=32, num_registers=6, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, ode_steps=4,
            use_l0_comparison=True, robust_snr_l0=True, max_transport_ratio=1.15,
            placeholder_token_id=9,
        ).eval()
        wrapper = FlowRegWrapper(base, mod).eval()

        seq = torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 12, 20, 21]])
        inp = {"input_ids": seq, "attention_mask": torch.ones_like(seq)}
        gen = wrapper.generate(**inp, max_new_tokens=4, prompt_lookup_num_tokens=4)
        self.assertEqual(gen.shape, (1, seq.shape[1] + 4))

        # Test Direct-as-Draft confidence margin routing
        letter_ids = {"A": 31, "B": 32, "C": 33, "D": 34}
        confident_logits = torch.zeros(64)
        confident_logits[32] = 8.0  # 'B' has ~0.999 probability -> margin >> 0.55
        pred_hi, margin_hi = fef.compute_direct_draft_decision(
            confident_logits, {"A": "No", "B": "Yes"}, letter_ids
        )
        self.assertEqual(pred_hi, "B")
        self.assertGreater(margin_hi, 0.90)

        ambiguous_logits = torch.zeros(64)
        ambiguous_logits[31] = 1.05
        ambiguous_logits[32] = 1.00  # margin ~0.025 < 0.55 -> routes to <think>
        pred_lo, margin_lo = fef.compute_direct_draft_decision(
            ambiguous_logits, {"A": "Scratch", "B": "Dent", "C": "Stain", "D": "Crack"}, letter_ids
        )
        self.assertEqual(pred_lo, "A")
        self.assertLess(margin_lo, 0.15)

        class _RoutingMockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))

            @property
            def device(self):
                return self.dummy.device

            def forward(self, input_ids, **kwargs):
                bsz, slen = input_ids.shape
                logits = torch.zeros((bsz, slen, 64))
                for b in range(bsz):
                    if int(input_ids[b, -1].item()) == 21:
                        logits[b, -1, 32] = 9.0  # High confidence 'B'
                    else:
                        logits[b, -1, 31] = 1.02  # Low margin -> routes to <think>
                        logits[b, -1, 33] = 1.00
                return SimpleNamespace(logits=logits)

            def generate(self, input_ids, max_new_tokens=16, **kwargs):
                gen_toks = torch.tensor([[40, 41, 2]] * input_ids.shape[0], dtype=input_ids.dtype)
                return torch.cat([input_ids, gen_toks], dim=1)

        class _DummyTok:
            eos_token_id = 2
            def batch_decode(self, gen_ids, skip_special_tokens=True):
                return ["<think> wire count mismatch on left terminal </think>\nAnswer: C" for _ in range(gen_ids.shape[0])]

        dummy_proc = SimpleNamespace(tokenizer=_DummyTok(), batch_decode=_DummyTok().batch_decode)
        items = [
            {
                "image": "MVTec-AD/a.png", "idx": 0, "ref": "r.png", "task": "Anomaly Detection",
                "gold": "B", "options": {"A": "No", "B": "Yes"},
                "inputs": {"input_ids": torch.tensor([[1, 21]]), "attention_mask": torch.ones((1, 2), dtype=torch.long)},
                "think_inputs": {"input_ids": torch.tensor([[1, 21, 50]]), "attention_mask": torch.ones((1, 3), dtype=torch.long)},
            },
            {
                "image": "MVTec-LOCO/b.png", "idx": 1, "ref": "r.png", "task": "Defect Classification",
                "gold": "C", "options": {"A": "Scratch", "B": "Dent", "C": "Missing wire", "D": "Stain"},
                "inputs": {"input_ids": torch.tensor([[1, 22]]), "attention_mask": torch.ones((1, 2), dtype=torch.long)},
                "think_inputs": {"input_ids": torch.tensor([[1, 22, 50]]), "attention_mask": torch.ones((1, 3), dtype=torch.long)},
            },
        ]
        stats = {"total": 0, "draft_accepted": 0, "routed_think": 0, "gen_tokens": 0}
        rows = fef.evaluate_direct_as_draft_batch(
            _RoutingMockModel(), dummy_proc, items, pad_token_id=0, letter_ids=letter_ids,
            adaptive_think_margin=0.55, max_new_tokens=32, routing_stats=stats,
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][5], "B")
        self.assertIn("DirectDraft", rows[0][6])
        self.assertEqual(rows[1][5], "C")
        self.assertEqual(stats["draft_accepted"], 1)
        self.assertEqual(stats["routed_think"], 1)
        self.assertEqual(stats["gen_tokens"], 4)  # 1 draft token + 3 generated <think> tokens

    def test_null_calibrated_and_spatial_consistent_post_verification(self):
        # 1. Spatial commitment parser & latent-spatial consistency vetoes
        self.assertEqual(fef.parse_spatial_commitment("<think>Box: [100, 120, 300, 360] (top left).</think>\nAnswer: B"), "box")
        self.assertEqual(fef.parse_spatial_commitment("<think>Box: none. Cue: matches reference.</think>\nAnswer: A"), "none")
        self.assertEqual(fef.parse_spatial_commitment("<think>Box: global. Cue: intact object.</think>\nAnswer: C"), "global")
        self.assertEqual(fef.parse_spatial_commitment("<think>truncated mid-sentence without close"), "unclosed")

        # False-negative `Box: none` veto when continuous FlowReg transport ratio is strong (0.35 > 1.12 * 0.22)
        p_fn, tag_fn = fef.verify_latent_spatial_consistency(
            draft_pred="B",
            draft_top1_prob=0.58,
            think_pred="A",
            raw_think_text="<think>Box: none. Cue: looks fine. Verdict: (A) No.</think>\nAnswer: A",
            transport_ratio=0.35,
            median_transport_ratio=0.22,
        )
        self.assertEqual(p_fn, "B")
        self.assertEqual(tag_fn, "veto_fn_none")

        # False-positive `Box: [...]` hallucination veto when continuous FlowReg transport is quiet (0.12 < 0.88 * 0.22)
        p_fp, tag_fp = fef.verify_latent_spatial_consistency(
            draft_pred="A",
            draft_top1_prob=0.58,
            think_pred="B",
            raw_think_text="<think>Box: [200, 200, 400, 400] (center). Cue: minor glare. Verdict: (B) Yes.</think>\nAnswer: B",
            transport_ratio=0.12,
            median_transport_ratio=0.22,
        )
        self.assertEqual(p_fp, "A")
        self.assertEqual(tag_fp, "veto_fp_box")

        # Consistent grounded `Box: [...]` accepted when FlowReg transport is active (0.32 vs median 0.22)
        p_ok, tag_ok = fef.verify_latent_spatial_consistency(
            draft_pred="A",
            draft_top1_prob=0.53,
            think_pred="C",
            raw_think_text="<think>Box: [140, 220, 380, 490] (middle left). Cue: discoloration. Verdict: (C) Discoloration.</think>\nAnswer: C",
            transport_ratio=0.32,
            median_transport_ratio=0.22,
        )
        self.assertEqual(p_ok, "C")
        self.assertEqual(tag_ok, "accept_think")

        # 2. Counterfactual Null-Register Calibration (amplifies R_1 - R_0 visual evidence only on high-energy items)
        # Option A = language-prior favorite (high in R_0), Option B = visual-transport supported (rises in R_1)
        trans_l = torch.tensor([[2.00, 1.96, 0.0, 0.0], [2.00, 1.96, 0.0, 0.0]], dtype=torch.float32)
        null_l = torch.tensor([[2.40, 1.20, 0.0, 0.0], [2.40, 1.20, 0.0, 0.0]], dtype=torch.float32)
        ratios = torch.tensor([0.36, 0.06], dtype=torch.float32)  # item 0 = high anomaly energy, item 1 = quiet normal
        cal = fef.calibrate_null_contrastive_logits(trans_l, null_l, ratios, median_ratio=0.20, alpha=0.30)
        # Item 0 (high visual transport): Option B overtakes language-prior Option A!
        self.assertEqual(int(cal[0, :4].argmax().item()), 1)
        # Item 1 (quiet normal floor): gate ~ 0 -> Option A remains top-1 without noise amplification!
        self.assertEqual(int(cal[1, :4].argmax().item()), 0)

        # 3. End-to-end FlowRegWrapper batch with null_consistent_verify + null_anchor_alpha
        torch.manual_seed(303)
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=5).eval()
        mod = FlowRegModule(
            hidden_size=32, num_registers=6, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, ode_steps=2, placeholder_token_id=9,
        ).eval()
        with torch.no_grad():
            mod.register_embeds.normal_(0.0, 0.25)
            mod.velocity_net.out_proj.weight.normal_(0.0, 0.08)
        wrapper = FlowRegWrapper(base, mod).eval()
        letter_ids = {"A": 31, "B": 32, "C": 33, "D": 34}
        s_in = torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 12, 20, 21]])
        s_th = torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 12, 20, 21, 25]])

        class _BoxVerifyTok:
            eos_token_id = 2
            def batch_decode(self, gen_ids, skip_special_tokens=True):
                return ["<think>Box: [100, 100, 300, 300] (top left). Cue: crack. Verdict: (B) Crack.</think>\nAnswer: B" for _ in range(gen_ids.shape[0])]

        proc_v = SimpleNamespace(tokenizer=_BoxVerifyTok(), batch_decode=_BoxVerifyTok().batch_decode)
        items_v = [
            {
                "image": "MVTec-AD/x.png", "idx": 0, "ref": "r.png", "task": "Defect Classification",
                "gold": "B", "options": {"A": "Stain", "B": "Crack"},
                "inputs": {"input_ids": s_in.clone(), "attention_mask": torch.ones_like(s_in)},
                "think_inputs": {"input_ids": s_th.clone(), "attention_mask": torch.ones_like(s_th)},
            }
        ]
        st_v = {"total": 0, "draft_accepted": 0, "routed_think": 0, "gen_tokens": 0}
        rows_v = fef.evaluate_direct_as_draft_batch(
            wrapper, proc_v, items_v, pad_token_id=0, letter_ids=letter_ids,
            adaptive_think_margin=0.99, max_new_tokens=6, routing_stats=st_v,
            null_consistent_verify=True, null_anchor_alpha=0.25,
        )
        self.assertEqual(len(rows_v), 1)
        self.assertIn(rows_v[0][5], ("A", "B"))


if __name__ == "__main__":
    unittest.main()
