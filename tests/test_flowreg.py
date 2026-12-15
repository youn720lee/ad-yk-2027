"""CPU unit tests for Track A FlowReg (data, model, oracle sweep, trainer, evaluator)."""
from types import SimpleNamespace
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowreg_data import (
    LOGICAL_ANOMALY_KINDS,
    assign_references,
    build_mcqs,
    extract_defect_facts,
    is_photometric_defect,
    select_stratified,
    synthesize_one_logical_image,
)
from flowreg_model import (
    FlowRegModule,
    FlowRegWrapper,
    RegisterDispersionBank,
    RegisterVelocityNet,
    compute_effective_rank,
    compute_slot_orthogonality_loss,
    concise_summary,
    extract_teacher_targets_multi_layer,
    get_text_hidden_size,
    insert_register_tokens,
    locate_visual_spans,
    make_factorized_teacher_tokens,
    make_fixed_length_tokens,
    strip_register_tokens,
)
from flowreg_oracle_check import select_eval_subset, summarize_scores
from flowreg_train import format_duration, format_step_line, format_val_block, lr_multiplier


class _MockDecoderLayer(nn.Module):
    def __init__(self, hidden_size, layer_idx, call_log):
        super().__init__()
        self.layer_idx = layer_idx
        self.call_log = call_log
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states):
        self.call_log.append((self.layer_idx, hidden_states.shape[1]))
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=hidden_states.shape[1] > 1)
        return hidden_states + 0.1 * self.o_proj(attn)


class _MockQwen3VL(nn.Module):
    """Minimal mock reproducing Qwen3VLForConditionalGeneration's exact module tree."""

    def __init__(self, vocab_size=64, hidden_size=32, num_layers=6):
        super().__init__()
        self.call_log = []
        self.config = SimpleNamespace(
            image_token_id=10,
            vision_start_token_id=11,
            vision_end_token_id=12,
            text_config=SimpleNamespace(hidden_size=hidden_size),
        )
        self.generation_config = SimpleNamespace(eos_token_id=2)
        embed = nn.Embedding(vocab_size, hidden_size)
        layers = nn.ModuleList([_MockDecoderLayer(hidden_size, i, self.call_log) for i in range(num_layers)])
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(embed_tokens=embed, layers=layers),
        )
        # Register submodules properly on nn.Module so parameters() sees them
        self.embed_tokens = embed
        self.decoder_layers = layers
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=0, **kwargs):
        hidden = self.embed_tokens(input_ids)
        for layer in self.decoder_layers:
            hidden = layer(hidden)
        logits = self.lm_head(hidden)
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, max_new_tokens=2, **kwargs):
        # Simulate prefill (full length) followed by autoregressive decode steps (length 1)
        out = self.forward(input_ids=input_ids, **kwargs)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = [input_ids, next_tok]
        for _ in range(max_new_tokens - 1):
            step_out = self.forward(input_ids=next_tok)
            next_tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
        return torch.cat(generated, dim=1)


class FlowRegDataTests(unittest.TestCase):
    def test_extract_defect_facts_dark_scratch_and_normal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Light gray background with a dark horizontal elongated scratch in top-left
            img = np.full((128, 128, 3), 200, dtype=np.uint8)
            mask = np.zeros((128, 128), dtype=bool)
            mask[16:22, 10:54] = True
            img[mask] = [30, 30, 30]
            p = root / "scratch.png"
            Image.fromarray(img).save(p)

            facts = extract_defect_facts(p, mask, "scratch")
            self.assertTrue(facts["defective"])
            self.assertEqual(facts["location"], "top left")
            self.assertEqual(facts["shape"], "elongated")
            self.assertEqual(facts["orientation"], "horizontal")
            self.assertEqual(facts["tone"], "dark")
            self.assertIn("darker", facts["contrast"])
            self.assertEqual(facts["defect_type"], "scratch")
            self.assertIn("scratch", concise_summary(facts))

            normal_facts = extract_defect_facts(p, None, None)
            self.assertFalse(normal_facts["defective"])
            self.assertIsNone(normal_facts["zoom_crop"])
            self.assertIn("Normal:", concise_summary(normal_facts))

    def test_build_mcqs_and_reference_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create distinct normal and defect images
            files = []
            for i in range(4):
                arr = np.full((64, 64, 3), 120 + i * 20, dtype=np.uint8)
                fp = root / f"img_{i}.png"
                Image.fromarray(arr).save(fp)
                files.append(fp)

            normals = [
                dict(id=f"realiad:n{i}", source="realiad", category="pcb", view="C1", group=f"g_n{i}", image=files[i])
                for i in range(2)
            ]
            queries = [
                dict(id="realiad:q0", source="realiad", category="pcb", view="C1", group="g_n0", image=files[0]),
                dict(id="realiad:q1", source="realiad", category="pcb", view="C1", group="g_d1", image=files[2]),
                dict(id="vision:v0", source="vision", category="Cable", view=None, group="g_v0", image=files[3]),
            ]
            assign_references(queries, normals, seed=17)
            # 100% of Real-IAD queries keep a different-group normal ref; VISION stays None
            self.assertEqual(queries[0]["ref"], str(files[1]))
            self.assertIn(queries[1]["ref"], {str(files[0]), str(files[1])})
            self.assertIsNone(queries[2]["ref"])

            rec = dict(
                id="realiad:q1",
                defective=True,
                defect_type="scratch",
                location="top left",
                size_label="small",
                shape="elongated",
                orientation="horizontal",
                contrast="darker than the surrounding surface",
                tone="dark",
            )
            mcqs = build_mcqs(rec, {"scratch", "pit", "abrasion", "damage"}, {"scratch", "pit"}, seed=17)
            tasks = [m["task"] for m in mcqs]
            self.assertEqual(
                tasks,
                ["Anomaly Detection", "Defect Localization", "Defect Classification", "Defect Description"],
            )
            for m in mcqs:
                self.assertIn(m["answer"], m["options"])
                self.assertEqual(len(set(m["options"].values())), len(m["options"]))

    def test_select_stratified_balances_labels_and_categories(self):
        rows = [
            dict(id=f"r{i}", label=(i % 2 == 0), category=f"c{i % 3}", defect_type=f"t{i % 2}")
            for i in range(60)
        ]
        chosen = select_stratified(rows, 12, seed=17)
        self.assertEqual(len(chosen), 12)
        self.assertEqual(sum(1 for r in chosen if r["label"]), 6)


class FlowRegModelTests(unittest.TestCase):
    def test_insert_and_strip_register_tokens_two_images_and_one_image(self):
        # Two images: ref [11, 10, 10, 12], text [5], query [11, 10, 10, 10, 12], question [7, 8]
        ids = torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 10, 12, 7, 8]], dtype=torch.long)
        mask = torch.ones_like(ids)
        mm = torch.tensor([[0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0]], dtype=torch.long)
        inputs = dict(input_ids=ids, attention_mask=mask, mm_token_type_ids=mm, position_ids=torch.arange(13))

        new_inputs, meta = insert_register_tokens(inputs, [20, 20, 20, 20], 11, 12, 10)
        self.assertNotIn("position_ids", new_inputs)
        self.assertEqual(new_inputs["input_ids"].shape, (1, 17))
        self.assertEqual(meta["reg_slices"], [(11, 15)])
        # Roles: ref tokens = 1, query tokens = 2, registers and text = 0
        roles = meta["visual_roles"][0].tolist()
        self.assertEqual(roles[2:4], [1, 1])
        self.assertEqual(roles[7:10], [2, 2, 2])
        self.assertEqual(roles[11:15], [0, 0, 0, 0])
        self.assertEqual(new_inputs["mm_token_type_ids"][0, 11:15].tolist(), [0, 0, 0, 0])

        # Strip registers from simulated generation (orig 13 + 4 reg + 2 gen = 19 -> 15)
        gen_seq = torch.cat([new_inputs["input_ids"], torch.tensor([[31, 32]])], dim=1)
        stripped = strip_register_tokens(gen_seq, meta["reg_slices"])
        self.assertEqual(stripped.shape, (1, 15))
        self.assertEqual(stripped[0, :13].tolist(), ids[0].tolist())
        self.assertEqual(stripped[0, 13:].tolist(), [31, 32])

        # Single image case (e.g. VISION without normal ref): visual tokens get role=2 (query)
        single = torch.tensor([[1, 11, 10, 10, 12, 7]], dtype=torch.long)
        ins, s_roles = locate_visual_spans(single[0], 11, 12, 10)
        self.assertEqual(ins, 5)
        self.assertEqual(s_roles, [0, 0, 2, 2, 0, 0])

    def test_velocity_net_exact_zero_init_and_solvers(self):
        net = RegisterVelocityNet(hidden_size=32, num_registers=4, flow_dim=16, num_blocks=2, num_heads=4)
        x0 = torch.randn(2, 4, 32)
        h_vis = torch.randn(2, 6, 32)
        roles = torch.tensor([[1, 1, 2, 2, 2, 2], [2, 2, 2, 0, 0, 0]])
        vmask = torch.tensor([[True] * 6, [True, True, True, False, False, False]])
        t = torch.tensor([0.25, 0.75])

        v0 = net(x0, t, h_vis, vis_roles=roles, vis_mask=vmask)
        self.assertEqual(float(v0.abs().max().item()), 0.0)

        for solver in ("euler", "heun"):
            x1 = net.integrate(x0, h_vis, vis_roles=roles, vis_mask=vmask, steps=4, solver=solver)
            self.assertTrue(torch.allclose(x1, x0, atol=1e-6))

    def test_oracle_multi_layer_early_exit_and_injection(self):
        torch.manual_seed(0)
        base = _MockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        self.assertEqual(get_text_hidden_size(base), 32)
        for p in base.parameters():
            p.requires_grad_(False)

        teacher_in = dict(input_ids=torch.tensor([[1, 11, 10, 10, 12, 40, 41, 42, 43]]))
        base.call_log.clear()
        multi = extract_teacher_targets_multi_layer(base, teacher_in, [1, 3], num_registers=4)
        self.assertEqual(set(multi.keys()), {1, 3})
        self.assertEqual(multi[3].shape, (1, 4, 32))
        # Early exit right after layer 3: layers 4 and 5 must NOT run
        ran_layers = [idx for idx, _ in base.call_log]
        self.assertEqual(ran_layers, [0, 1, 2, 3])

        mod = FlowRegModule(hidden_size=32, num_registers=4, layer_idx=3, mode="oracle", placeholder_token_id=9)
        wrapper = FlowRegWrapper(base, mod)
        student_in = dict(input_ids=torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 12, 7, 8]]))
        out_neutral, _, _ = wrapper.forward_with_registers(student_in, mode="static", skip_velocity=True, use_trainable_embeds=False)
        out_oracle, ctx_o, _ = wrapper.forward_with_registers(student_in, oracle_target=multi[3], mode="oracle")
        self.assertGreater(ctx_o["transport_norm"], 0.0)
        self.assertFalse(torch.allclose(out_neutral.logits[:, -1, :], out_oracle.logits[:, -1, :]))

    def test_flow_mse_static_training_and_frozen_backbone_and_generate(self):
        torch.manual_seed(7)
        base = _MockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        self.assertEqual(get_text_hidden_size(base), 32)
        for p in base.parameters():
            p.requires_grad_(False)

        student_in = dict(input_ids=torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 12, 7, 8]]))
        teacher_target = torch.randn(1, 4, 32)
        gold = torch.tensor([15], dtype=torch.long)

        for mode, fsource in (("static", "bridge"), ("mse", "bridge"), ("flow", "bridge"), ("flow", "noise")):
            mod = FlowRegModule(
                hidden_size=32, num_registers=4, layer_idx=2, mode=mode,
                flow_dim=16, num_blocks=2, num_heads=4, ode_steps=2,
                flow_source=fsource, placeholder_token_id=9,
            )
            wrapper = FlowRegWrapper(base, mod)
            # Run 2 optimizer steps to verify gradients propagate into ALL submodules
            # (step 1 moves zero-init out_proj; step 2 activates cross-attn, vis_in, time_mlp, blocks)
            opt = torch.optim.AdamW(mod.parameters(), lr=1e-2)
            for _ in range(2):
                opt.zero_grad()
                out, ctx, _ = wrapper.forward_with_registers(
                    student_in,
                    teacher_target=teacher_target if mode != "static" else None,
                    logits_to_keep=1,
                )
                qa_loss = F.cross_entropy(out.logits[:, -1, :].float(), gold)
                loss = qa_loss + (ctx["align_loss"] if "align_loss" in ctx else 0.0)
                loss.backward()
                opt.step()

            # Backbone stays 100% frozen
            for p in base.parameters():
                self.assertIsNone(p.grad)
            # FlowReg receives finite non-zero gradients across output, visual cross-attn, and registers
            self.assertIsNotNone(mod.register_embeds.grad)
            self.assertTrue(torch.isfinite(mod.register_embeds.grad).all())
            self.assertGreater(float(mod.velocity_net.out_proj.weight.grad.abs().sum().item()), 0.0)
            self.assertGreater(float(mod.velocity_net.blocks[0].cross_kv.weight.grad.abs().sum().item()), 0.0)
            self.assertGreater(float(mod.velocity_net.vis_in[1].weight.grad.abs().sum().item()), 0.0)

            # Drop-in generate() returns orig_len + max_new_tokens (register tokens stripped)
            base.call_log.clear()
            gen = wrapper.generate(**student_in, max_new_tokens=2)
            self.assertEqual(gen.shape, (1, 14))
            self.assertEqual(gen[0, :12].tolist(), student_in["input_ids"][0].tolist())
            # Prefill had length 16 (12 + 4 reg), decode step had length 1
            lengths_at_layer2 = [slen for idx, slen in base.call_log if idx == 2]
            self.assertEqual(lengths_at_layer2, [16, 1])

    def test_checkpoint_roundtrip_and_helpers(self):
        mod = FlowRegModule(hidden_size=32, num_registers=6, layer_idx=3, mode="flow", flow_dim=16, num_blocks=2, num_heads=4)
        with torch.no_grad():
            mod.register_embeds.uniform_(-1, 1)
            mod.velocity_net.out_proj.weight.uniform_(-0.1, 0.1)
        with tempfile.TemporaryDirectory() as tmp:
            mod.save_pretrained(Path(tmp) / "ckpt")
            loaded = FlowRegModule.from_pretrained(Path(tmp) / "ckpt")
            self.assertEqual(mod.config, loaded.config)
            for k, v in mod.state_dict().items():
                self.assertTrue(torch.equal(v, loaded.state_dict()[k]))

        scores = summarize_scores([
            ("Anomaly Detection", False, True),
            ("Anomaly Detection", False, False),
            ("Anomaly Detection", True, True),
            ("Defect Localization", True, True),
            ("Defect Classification", True, False),
            ("Defect Description", True, True),
        ])
        # AD balanced: (50 + 100)/2 = 75.0; DL=100, DC=0, DD=100 -> Macro = 68.75
        self.assertAlmostEqual(scores["Anomaly Detection"], 75.0)
        self.assertAlmostEqual(scores["Macro Avg"], 68.75)
        self.assertAlmostEqual(lr_multiplier(0, 100, 10), 0.1)
        self.assertAlmostEqual(lr_multiplier(9, 100, 10), 1.0)
        self.assertAlmostEqual(lr_multiplier(100, 100, 10), 0.1)
        self.assertEqual(format_duration(3725), "1h 02m")
        self.assertEqual(format_duration(125), "2m 05s")
        line = format_step_line(
            10, 100, 0, 2,
            dict(
                loss=1.2, qa_loss=0.9, align_loss=0.3, kl_loss=0.05, anti_loss=0.04,
                transport_norm=0.4, erank=12.3, slot_cos=0.11, gate_def=0.82, gate_obj=0.09,
                grad_norm=0.5, lr=1e-4, seconds=3.5,
            ),
            {"Anomaly Detection": 80.0, "Defect Localization": 70.0},
            35.0, 315.0, "flow",
        )
        self.assertIn("Step   10/100", line)
        self.assertIn("ETA 5m 15s", line)
        self.assertIn("fm=0.300", line)
        self.assertIn("erank=12.3", line)
        vblock = format_val_block(
            200, 1470,
            dict(
                scores, AD_normal=50.0, AD_defective=100.0, AD_logical=75.0, DC_logical=80.0,
                transport_norm_normal=0.2, transport_norm_defective=0.4,
                gate_def=0.85, gate_obj=0.07, obj_kl=0.0021, erank=14.5, slot_cos=0.08,
            ),
            scores, 68.75, True, 42.0,
        )
        self.assertIn("NEW BEST", vblock)
        self.assertIn("2.00x", vblock)
        self.assertIn("Gate(def=0.85, obj=0.07)", vblock)

    def test_v2_photometric_debiasing_and_synthetic_logical_anomalies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Geometric scratch on brownish background must NOT trigger photometric discoloration language
            img = np.full((128, 128, 3), [170, 130, 80], dtype=np.uint8)
            mask = np.zeros((128, 128), dtype=bool)
            mask[20:26, 15:65] = True
            img[mask] = [110, 75, 40]
            p = root / "scratch.png"
            Image.fromarray(img).save(p)

            facts_sc = extract_defect_facts(p, mask, "scratch", anomaly_regime="physical")
            self.assertFalse(facts_sc["photometric_salient"])
            self.assertNotIn("brownish", facts_sc["slot_facts"]["photometry"])
            self.assertNotIn("discolored", facts_sc["slot_facts"]["photometry"])
            self.assertIn("structural", facts_sc["slot_facts"]["photometry"])

            # Genuine rust MUST keep photometric salience
            self.assertTrue(is_photometric_defect("major rust", 30.0))
            facts_rust = extract_defect_facts(p, mask, "major rust", anomaly_regime="physical")
            self.assertTrue(facts_rust["photometric_salient"])

            # Synthetic logical anomalies across all 4 kinds
            base_arr = np.full((160, 160, 3), 230, dtype=np.uint8)
            base_arr[40:120, 40:120] = [60, 110, 180]
            base_arr[55:75, 55:75] = [210, 180, 60]
            src_norm = root / "norm.png"
            Image.fromarray(base_arr).save(src_norm)
            for idx, kind in enumerate(LOGICAL_ANOMALY_KINDS):
                dst = root / f"synth_{idx}.jpg"
                m = synthesize_one_logical_image(src_norm, dst, kind, seed=17 + idx)
                self.assertTrue(dst.is_file())
                self.assertTrue(m.any())
                lf = extract_defect_facts(dst, m, kind, anomaly_regime="logical")
                self.assertEqual(lf["anomaly_regime"], "logical")
                self.assertIn("logical", lf["slot_facts"]["status"])
                mcqs = build_mcqs(dict(id=f"synth:{idx}", **lf), set(LOGICAL_ANOMALY_KINDS), set(LOGICAL_ANOMALY_KINDS), seed=17)
                self.assertEqual(len(mcqs), 4)

    def test_v2_gated_factorized_velocity_and_anti_collapse_metrics(self):
        torch.manual_seed(11)
        net = RegisterVelocityNet(
            hidden_size=32, num_registers=8, flow_dim=16, num_blocks=2, num_heads=4,
            condition_on_question=True, use_gate=True, num_slots=4,
        )
        x0 = torch.randn(2, 8, 32)
        h_vis = torch.randn(2, 6, 32)
        roles = torch.tensor([[1, 1, 2, 2, 2, 2], [2, 2, 2, 0, 0, 0]])
        vmask = torch.tensor([[True] * 6, [True, True, True, False, False, False]])
        q_sum = torch.randn(2, 32)
        t = torch.tensor([0.3, 0.7])

        # Exact zero-init at step 0 even with gate=0.5 & 4 slots
        v0 = net(x0, t, h_vis, vis_roles=roles, vis_mask=vmask, q_summary=q_sum)
        self.assertEqual(float(v0.abs().max().item()), 0.0)
        x1, gate = net.integrate(x0, h_vis, vis_roles=roles, vis_mask=vmask, q_summary=q_sum, steps=4, return_gate=True)
        self.assertTrue(torch.allclose(x1, x0, atol=1e-6))
        self.assertTrue(torch.allclose(gate, torch.full((2, 8, 1), 0.5), atol=1e-6))

        # Anti-collapse slot orthogonality & effective rank diagnostics
        # Rank-1 collapsed registers -> ortho ~ 1.0, erank ~ 1.0
        collapsed = torch.randn(1, 1, 32).repeat(1, 8, 1)
        ortho_col, cos_col = compute_slot_orthogonality_loss(collapsed, num_slots=4)
        self.assertGreater(float(ortho_col.item()), 0.99)
        self.assertGreater(cos_col, 0.99)
        self.assertLess(compute_effective_rank(collapsed), 1.05)

        # Orthogonal 4-slot registers -> ortho ~ 0.0, erank >= 4.0
        eye = torch.eye(8, 32).unsqueeze(0)
        ortho_ok, cos_ok = compute_slot_orthogonality_loss(eye, num_slots=4)
        self.assertLess(float(ortho_ok.item()), 1e-6)
        self.assertLess(cos_ok, 1e-5)
        self.assertGreater(compute_effective_rank(eye), 7.9)

        # Class-aware dispersion bank: repels different classes, ignores same class
        bank = RegisterDispersionBank(max_size=16, margin=0.25)
        u_a = torch.zeros(1, 4, 32)
        u_a[:, :, 0] = 1.0
        u_a.requires_grad_(True)
        l0 = bank.loss_and_update(u_a, "phys:scratch")
        self.assertEqual(float(l0.item()), 0.0)
        # Same class -> zero repulsion
        l_same = bank.loss_and_update(u_a, "phys:scratch")
        self.assertEqual(float(l_same.item()), 0.0)
        # Different class collapsed onto same direction -> strong positive repulsion with grad!
        u_b = torch.zeros(1, 4, 32)
        u_b[:, :, 0] = 1.0
        u_b.requires_grad_(True)
        l_diff = bank.loss_and_update(u_b, "phys:discoloration")
        self.assertGreater(float(l_diff.item()), 0.5)
        l_diff.backward()
        self.assertIsNotNone(u_b.grad)

    def test_v2_self_kl_preservation_and_v1_checkpoint_compat(self):
        torch.manual_seed(13)
        base = _MockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        for p in base.parameters():
            p.requires_grad_(False)

        mod_v2 = FlowRegModule(
            hidden_size=32, num_registers=8, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, ode_steps=2,
            condition_on_question=True, use_gate=True, num_slots=4, placeholder_token_id=9,
        )
        wrapper = FlowRegWrapper(base, mod_v2)
        obj_in = dict(input_ids=torch.tensor([[1, 11, 10, 10, 12, 5, 11, 10, 10, 12, 7, 8]]))
        opt = torch.optim.AdamW(mod_v2.parameters(), lr=1e-2)

        # Gate closure + KL preservation + ortho + teacher flow update cleanly with frozen backbone
        for _ in range(2):
            opt.zero_grad()
            with torch.no_grad():
                b_logits = base(**obj_in, logits_to_keep=1).logits[0, -1].float()
            out, ctx, _ = wrapper.forward_with_registers(obj_in, teacher_target=torch.randn(1, 8, 32), logits_to_keep=1)
            kl = F.kl_div(
                F.log_softmax(out.logits[0, -1].float().unsqueeze(0), dim=-1),
                F.softmax(b_logits.unsqueeze(0), dim=-1),
                reduction="batchmean",
            )
            ortho, _ = compute_slot_orthogonality_loss(ctx["delta_tensor"], num_slots=4)
            gate_pen = ctx["gate_tensor"].pow(2).mean()
            loss = ctx["align_loss"] + 0.5 * kl + 0.2 * ortho + 0.2 * gate_pen
            loss.backward()
            opt.step()

        for p in base.parameters():
            self.assertIsNone(p.grad)
        self.assertGreater(float(mod_v2.velocity_net.gate_net[2].weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(mod_v2.velocity_net.slot_emb.weight.grad.abs().sum().item()), 0.0)

        # Verify v1-style config (no use_gate / num_slots keys) loads cleanly with strict=True
        mod_v1 = FlowRegModule(
            hidden_size=32, num_registers=4, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, placeholder_token_id=9,
        )
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "v1_ckpt"
            mod_v1.save_pretrained(d)
            cfg_path = d / "flowreg_config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg.pop("use_gate", None)
            cfg.pop("num_slots", None)
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            reloaded = FlowRegModule.from_pretrained(d)
            self.assertFalse(reloaded.config["use_gate"])
            self.assertEqual(reloaded.config["num_slots"], 1)

        # Verify select_eval_subset stratifies normal / physical / logical regimes
        rows = (
            [dict(source="realiad", defective=False, anomaly_regime="normal", id=f"n{i}") for i in range(10)]
            + [dict(source="realiad", defective=True, anomaly_regime="physical", id=f"p{i}") for i in range(10)]
            + [dict(source="realiad", defective=True, anomaly_regime="logical", id=f"l{i}") for i in range(10)]
        )
        sub = select_eval_subset(rows, 9)
        regimes = [r["anomaly_regime"] for r in sub]
        self.assertEqual(regimes.count("normal"), 3)
        self.assertEqual(regimes.count("physical"), 3)
        self.assertEqual(regimes.count("logical"), 3)

    def test_flowreg_shell_uses_lf_line_endings(self):
        sh_path = Path(__file__).resolve().parents[1] / "flowreg.sh"
        raw = sh_path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "flowreg.sh must use LF line endings for Ubuntu Bash")


if __name__ == "__main__":
    unittest.main()
