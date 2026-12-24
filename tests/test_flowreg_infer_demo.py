"""CPU unit tests for flowreg_infer_demo.py (1-image vs 2-image, multi-slot sharing, box projection, visual card)."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image
import torch
import torch.nn as nn

import flowreg_infer_demo as fid
from flowreg_model import FlowRegModule


class _AdapterAwareMockBackbone(nn.Module):
    """Lightweight mock Qwen3-VL supporting PEFT-style `set_adapter` and `disable_adapter()`."""

    def __init__(self, vocab_size=64, hidden_size=24, num_layers=5):
        super().__init__()
        self.config = SimpleNamespace(
            image_token_id=10,
            vision_start_token_id=11,
            vision_end_token_id=12,
            text_config=SimpleNamespace(hidden_size=hidden_size),
        )
        self.generation_config = SimpleNamespace(eos_token_id=2)
        embed = nn.Embedding(vocab_size, hidden_size)
        layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size, bias=False) for _ in range(num_layers)])
        with torch.no_grad():
            for lyr in layers:
                lyr.weight.copy_(torch.eye(hidden_size))
        self.model = SimpleNamespace(language_model=SimpleNamespace(embed_tokens=embed, layers=layers))
        self.embed_tokens = embed
        self.decoder_layers = layers
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.active_adapter = None
        self._disabled = False
        self.adapter_bias = {
            "flowreg": torch.linspace(-0.2, 0.2, vocab_size),
            "cascaded": torch.linspace(0.3, -0.3, vocab_size),
        }

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_adapter(self, name):
        self.active_adapter = str(name)

    @contextmanager
    def disable_adapter(self):
        prev = self._disabled
        self._disabled = True
        try:
            yield
        finally:
            self._disabled = prev

    def forward(self, input_ids, attention_mask=None, **kwargs):
        h = self.embed_tokens(input_ids)
        for lyr in self.decoder_layers:
            h = lyr(h)
        logits = self.lm_head(h)
        if not self._disabled and self.active_adapter in self.adapter_bias:
            logits = logits + self.adapter_bias[self.active_adapter].to(logits.device, logits.dtype)
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, attention_mask=None, max_new_tokens=6, **kwargs):
        out = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        top_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        # Emit `<think>Box: [200, 300, 600, 700] defect</think>\nAnswer: B` tokens `[30, 31, 32, 21, 2]`
        fixed = torch.tensor([[30, 31, 32, 21, 2]], device=input_ids.device, dtype=input_ids.dtype)
        step_len = min(int(max_new_tokens), int(fixed.shape[1]) + 1)
        seq = torch.cat([top_tok, fixed], dim=1)[:, :step_len]
        return torch.cat([input_ids, seq], dim=1)


class _MockDemoTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def convert_tokens_to_ids(self, tok):
        return 12 if tok == "<|vision_end|>" else 5

    def encode(self, text, add_special_tokens=False):
        s = str(text)
        if s in ("A", "B", "C", "D", "E"):
            return [20 + "ABCDE".index(s)]
        if s in (" A", " B", " C", " D", " E"):
            return [25 + "ABCDE".index(s.strip())]
        return [15 + (ord(ch) % 10) for ch in s[:12]] or [15]

    def decode(self, ids, skip_special_tokens=True):
        toks = [int(x) for x in ids]
        if len(toks) == 1 and 20 <= toks[0] <= 24:
            return "ABCDE"[toks[0] - 20]
        if 30 in toks and 21 in toks:
            return "<think>Box: [200, 300, 600, 700]; localized crack on center surface.</think>\nAnswer: B"
        return "Defective capsule with a localized center crack."


class _MockDemoProcessor:
    def __init__(self):
        self.tokenizer = _MockDemoTokenizer()

    def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True):
        n_img = sum(1 for item in chat[0]["content"] if item["type"] == "image")
        q_txt = chat[0]["content"][-1]["text"]
        vis_block = "".join("<|vision_start|><img_pad><|vision_end|>" for _ in range(n_img))
        return f"{vis_block}\n{q_txt}"

    def __call__(self, text, images, return_tensors="pt"):
        n_img = len(images)
        s = text[0]
        suf = s.split("<|vision_end|>")[-1]
        vis_tokens = []
        grids = []
        for _ in range(n_img):
            vis_tokens.extend([11] + [10] * 9 + [12])
            grids.append([1, 6, 6])
        suf_ids = self.tokenizer.encode(suf, add_special_tokens=False)
        full_ids = torch.tensor([vis_tokens + suf_ids], dtype=torch.long)
        return {
            "input_ids": full_ids,
            "attention_mask": torch.ones_like(full_ids),
            "pixel_values": torch.randn(9 * n_img, 16),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        }


class FlowRegInferDemoTests(unittest.TestCase):
    def test_cli_options_box_projection_and_checkpoint_fallback(self):
        opts = fid.parse_cli_options(["A:No.", "B:Yes."])
        self.assertEqual(opts, {"A": "No.", "B": "Yes."})
        opts_bare = fid.parse_cli_options(["Scratch", "Crack", "Dent"])
        self.assertEqual(opts_bare, {"A": "Scratch", "B": "Crack", "C": "Dent"})
        opts_json = fid.parse_cli_options(['{"A":"Intact","B":"Broken"}'])
        self.assertEqual(opts_json, {"A": "Intact", "B": "Broken"})

        bx = fid.extract_boxes_from_text(
            "<think>Box: [250, 100, 750, 600]; linear scratch.</think>\nAnswer: B",
            image_size=(800, 400),
        )
        self.assertEqual(bx["commitment"], "box")
        self.assertEqual(bx["boxes_norm_1000"], [[250, 100, 750, 600]])
        self.assertEqual(bx["boxes_px"], [[200, 40, 600, 240]])

        bx_none = fid.extract_boxes_from_text("<think>Box: none; intact surface.</think>\nAnswer: A", image_size=(800, 400))
        self.assertEqual(bx_none["commitment"], "none")
        self.assertEqual(bx_none["boxes_px"], [])

        p_def_ko = fid.build_grounded_diagnosis_prompt(
            is_defective=True,
            ad_direct={"probs": {"A": 0.15, "B": 0.85}},
            ad_thinking={"rationale": "horizontal linear scratch", "boxes_px": [[138, 648, 777, 673]]},
            dl_direct={"pred_text": "In the center region."},
            has_ref=True,
            lang="ko",
        )
        self.assertIn("확정 판정: 불량", p_def_ko)
        self.assertIn("[[138, 648, 777, 673]]", p_def_ko)
        self.assertIn("horizontal linear scratch", p_def_ko)

        p_norm_ko = fid.build_grounded_diagnosis_prompt(
            is_defective=False,
            ad_direct={"probs": {"A": 0.94, "B": 0.06}},
            ad_thinking={"rationale": "Box: none. surface intact.", "boxes_px": []},
            dl_direct=None,
            has_ref=False,
            lang="ko",
        )
        self.assertIn("확정 판정: 정상", p_norm_ko)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            miss_dir, miss_note = fid.resolve_flowreg_checkpoint(root / "not_started_yet" / "best_direct")
            self.assertIsNone(miss_dir)
            self.assertEqual(miss_note, "missing")

            inprog_run = root / "cascaded_run"
            st2 = inprog_run / "stage_2_end"
            st2.mkdir(parents=True)
            (st2 / "flowreg_weights.pt").write_bytes(b"ok")
            found_dir, found_note = fid.resolve_flowreg_checkpoint(inprog_run / "best_direct")
            self.assertEqual(found_dir, st2.resolve())
            self.assertEqual(found_note, "fallback:stage_2_end")

            best_d = inprog_run / "best_direct"
            best_d.mkdir()
            (best_d / "flowreg_weights.pt").write_bytes(b"ok")
            ex_dir, ex_note = fid.resolve_flowreg_checkpoint(inprog_run / "best_direct")
            self.assertEqual(ex_dir, best_d.resolve())
            self.assertEqual(ex_note, "exact")

    def test_with_and_without_reference_and_multislot_isolation(self):
        torch.manual_seed(2027)
        base = _AdapterAwareMockBackbone(vocab_size=64, hidden_size=24, num_layers=5).eval()
        proc = _MockDemoProcessor()

        mod_flow = FlowRegModule(
            hidden_size=24, num_registers=4, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, ode_steps=2,
            use_l0_comparison=True, bidirectional_l0=True, robust_snr_l0=True, mass_l0=True, pos2d=True,
            max_transport_ratio=1.15, placeholder_token_id=9,
        ).eval()
        mod_casc = FlowRegModule(
            hidden_size=24, num_registers=4, layer_idx=2, mode="flow",
            flow_dim=16, num_blocks=2, num_heads=4, ode_steps=2,
            use_l0_comparison=True, bidirectional_l0=True, robust_snr_l0=True, mass_l0=True, pos2d=True,
            max_transport_ratio=1.15, placeholder_token_id=9,
        ).eval()
        with torch.no_grad():
            mod_flow.velocity_net.out_proj.weight.fill_(0.03)
            mod_flow.velocity_net.l0_compare.out_proj.weight.normal_(0.0, 0.05)
            mod_casc.velocity_net.out_proj.weight.fill_(-0.06)
            mod_casc.velocity_net.l0_compare.out_proj.weight.normal_(0.0, 0.08)

        slots = [
            fid.ModelSlot("baseline", "Qwen3-VL-8B (Baseline)", None, None),
            fid.ModelSlot("flowreg", "FlowReg (Stage 1, 81.97%)", mod_flow, "flowreg"),
            fid.ModelSlot("cascaded", "Cascaded-FlowGRPO (Stage 2)", mod_casc, "cascaded"),
        ]
        engine = fid.FlowRegDemoEngine(base_model=base, processor=proc, slots=slots, device=torch.device("cpu"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q_img = root / "query_part.png"
            r_img = root / "normal_ref.png"
            Image.new("RGB", (320, 240), (120, 90, 90)).save(q_img)
            Image.new("RGB", (320, 240), (110, 110, 110)).save(r_img)

            # Case A: WITH normal reference image (2-Image Reference-Guided Mode)
            rep_with_ref = engine.inspect_image(q_img, ref_path=r_img, lang="ko")
            self.assertTrue(rep_with_ref["has_reference"])
            self.assertEqual(set(rep_with_ref["models"].keys()), {"baseline", "flowreg", "cascaded"})
            self.assertIsNone(rep_with_ref["models"]["baseline"]["ad_direct"]["transport_norm"])
            self.assertGreater(rep_with_ref["models"]["flowreg"]["ad_direct"]["transport_norm"], 0.0)
            self.assertIsNotNone(rep_with_ref["models"]["flowreg"]["ad_direct"]["l0_peak_ratio"])
            self.assertNotEqual(
                rep_with_ref["models"]["flowreg"]["ad_direct"]["probs"],
                rep_with_ref["models"]["cascaded"]["ad_direct"]["probs"],
            )
            txt_with = fid.format_demo_report(rep_with_ref)
            self.assertIn("FlowReg (Stage 1, 81.97%)", txt_with)
            self.assertIn("Cascaded-FlowGRPO (Stage 2)", txt_with)
            vis_a = fid.render_demo_card_image(rep_with_ref, root / "card_with_ref.png")
            self.assertTrue(vis_a.is_file())

            # Case B: WITHOUT normal reference image (1-Image Standalone Mode)
            rep_no_ref = engine.inspect_image(q_img, ref_path=None, lang="ko")
            self.assertFalse(rep_no_ref["has_reference"])
            self.assertIsNone(rep_no_ref["ref_path"])
            self.assertGreater(rep_no_ref["models"]["flowreg"]["ad_direct"]["transport_norm"], 0.0)
            self.assertEqual(rep_no_ref["models"]["cascaded"]["ad_thinking"]["boxes_px"], [[64, 72, 192, 168]])
            txt_no = fid.format_demo_report(rep_no_ref)
            self.assertIn("Single-Image Standalone Mode", txt_no)
            vis_b = fid.render_demo_card_image(rep_no_ref, root / "card_no_ref.png")
            self.assertTrue(vis_b.is_file())

            # Case C: Custom MCQ & Custom Open-Ended Question (both without ref and with ref)
            rep_mcq = engine.inspect_image(
                q_img, ref_path=r_img,
                question="What defect is present?",
                options={"A": "Scratch", "B": "Crack", "C": "Dent"},
            )
            self.assertEqual(rep_mcq["mode"], "custom_mcq")
            self.assertIn("Crack", fid.format_demo_report(rep_mcq))

            rep_open = engine.inspect_image(
                q_img, ref_path=None,
                question="이 이미지에 불량이 있는지 설명해 주세요.",
            )
            self.assertEqual(rep_open["mode"], "custom_open")
            self.assertGreater(rep_open["models"]["cascaded"]["transport_norm"], 0.0)

            # Case D: Labeled reference swapping (100% / 50% / 35%) and Multi-Reference (2+ refs)
            r_35 = root / "liquid_35.png"
            r_100 = root / "liquid_100.png"
            Image.new("RGB", (320, 240), (30, 30, 30)).save(r_35)
            Image.new("RGB", (320, 240), (200, 210, 220)).save(r_100)

            p_single, l_single = fid.parse_reference_specs([f"100% filled={r_100}"])
            self.assertEqual(len(p_single), 1)
            self.assertEqual(l_single, ["100% filled"])
            rep_lbl1 = engine.inspect_image(
                q_img, ref_path=p_single, ref_labels=l_single,
                question="How much liquid is filled in the sight-glass?",
            )
            self.assertEqual(rep_lbl1["ref_labels"], ["100% filled"])
            self.assertIn("[100% filled]", fid.format_demo_report(rep_lbl1))

            p_multi, l_multi = fid.parse_reference_specs([f"35% filled={r_35}", f"100% filled={r_100}"])
            self.assertEqual(len(p_multi), 2)
            self.assertEqual(l_multi, ["35% filled", "100% filled"])
            rep_multi = engine.inspect_image(
                q_img, ref_path=p_multi, ref_labels=l_multi,
                question="Estimate the liquid fill percentage.",
                options={"A": "35%", "B": "50%", "C": "100%"},
            )
            self.assertEqual(len(rep_multi["ref_paths"]), 2)
            self.assertGreater(rep_multi["models"]["flowreg"]["direct"]["transport_norm"], 0.0)
            vis_m = fid.render_demo_card_image(rep_multi, root / "card_multi_ref.png")
            self.assertTrue(vis_m.is_file())


if __name__ == "__main__":
    unittest.main()
