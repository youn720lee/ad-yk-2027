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


if __name__ == "__main__":
    unittest.main()
