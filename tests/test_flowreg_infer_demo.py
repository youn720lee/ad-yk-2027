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

    def __init__(self, vocab_size=96, hidden_size=24, num_layers=5):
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
        # Emit `<think>Box: [200, 300, 600, 700] defect</think>\nAnswer: B` tokens `[59, 60, 61, 21, 2]`
        fixed = torch.tensor([[59, 60, 61, 21, 2]], device=input_ids.device, dtype=input_ids.dtype)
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
        alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if len(s) == 1 and s in alpha:
            return [20 + alpha.index(s)]
        if len(s) == 2 and s[0] == " " and s[1] in alpha:
            return [50 + alpha.index(s.strip())]
        return [15 + (ord(ch) % 5) for ch in s[:12]] or [15]

    def decode(self, ids, skip_special_tokens=True):
        toks = [int(x) for x in ids]
        alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if len(toks) == 1 and 20 <= toks[0] < 20 + len(alpha):
            return alpha[toks[0] - 20]
        if 59 in toks and 21 in toks:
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

    def test_telemetry_all_options_display_and_interactive_sticky_terminal(self):
        import io
        from contextlib import redirect_stdout

        # 1. Terminal-friendly option & unquoted Korean reference parsers
        self.assertEqual(
            fid.parse_flexible_options_text("A:약 35% 채움, B:약 50% 채움, C:약 100% 가득 참"),
            {"A": "약 35% 채움", "B": "약 50% 채움", "C": "약 100% 가득 참"},
        )
        self.assertEqual(
            fid.parse_flexible_options_text("약 35% 채움 | 약 50% 채움 | 약 100% 가득 참"),
            {"A": "약 35% 채움", "B": "약 50% 채움", "C": "약 100% 가득 참"},
        )
        self.assertEqual(
            fid.parse_flexible_options_text("A: 35% level B: 50% level C: 100% full"),
            {"A": "35% level", "B": "50% level", "C": "100% full"},
        )
        self.assertEqual(
            fid._split_terminal_ref_tokens("100% 가득 참=/tmp/img_100.jpg"),
            ["100% 가득 참=/tmp/img_100.jpg"],
        )
        self.assertEqual(
            fid._split_terminal_ref_tokens("35% 채움=/tmp/35.jpg, 100% 가득 참=/tmp/100.jpg"),
            ["35% 채움=/tmp/35.jpg", "100% 가득 참=/tmp/100.jpg"],
        )

        # 2. Build engine WITHOUT baseline initially, then verify dynamic zero-reload include_baseline toggling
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
        slots = [
            fid.ModelSlot("flowreg", "FlowReg (Stage 1, 81.97%)", mod_flow, "flowreg"),
            fid.ModelSlot("cascaded", "Cascaded-FlowGRPO (Stage 2)", mod_casc, "cascaded"),
        ]
        engine = fid.FlowRegDemoEngine(base_model=base, processor=proc, slots=slots, device=torch.device("cpu"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_35 = root / "liquid_35.png"
            img_50 = root / "liquid_50.png"
            img_100 = root / "liquid_100.png"
            Image.new("RGB", (320, 240), (35, 35, 35)).save(img_35)
            Image.new("RGB", (320, 240), (110, 110, 110)).save(img_50)
            Image.new("RGB", (320, 240), (220, 220, 220)).save(img_100)

            # Verify telemetry & all-options display (selected + unselected)
            opts_3 = {"A": "약 35% 채움", "B": "약 50% 채움", "C": "약 100% 가득 참"}
            rep_on = engine.inspect_image(
                img_50,
                ref_path=[img_100],
                ref_labels=["100% 가득 참"],
                question="현재 액체의 충전율은 얼마입니까?",
                options=opts_3,
                include_baseline=True,
            )
            self.assertEqual(list(rep_on["models"].keys()), ["baseline", "flowreg", "cascaded"])
            t_base = rep_on["models"]["baseline"]["telemetry"]
            t_flow = rep_on["models"]["flowreg"]["telemetry"]
            self.assertEqual(t_base["params_added"], 0)
            self.assertGreater(t_flow["params_added"], 0)
            self.assertEqual(t_base["flow_gflops"], 0.0)
            self.assertGreater(t_flow["flow_gflops"], 0.0)
            self.assertGreater(t_flow["gflops"], t_base["gflops"])
            self.assertGreater(t_flow["fps"], 0.0)
            self.assertGreater(t_flow["latency_ms"], 0.0)

            txt_on = fid.format_demo_report(rep_on)
            self.assertIn("[Metrics] VRAM:", txt_on)
            self.assertIn("GFLOPs", txt_on)
            self.assertIn("Params:", txt_on)
            self.assertIn("FPS", txt_on)
            self.assertIn("Candidate Pool", txt_on)
            self.assertIn("All Candidate Options", txt_on)
            self.assertIn("[A] 약 35% 채움", txt_on)
            self.assertIn("[B] 약 50% 채움", txt_on)
            self.assertIn("[C] 약 100% 가득 참", txt_on)
            # Verify unbiased uniform 20%-grid (0,20,40,60,80,100) + 11-bin 10%-grid (A..K) continuous Soft-Bin Expectation
            unbiased_20 = fid.parse_flexible_options_text("0% (empty), 20% filled, 40% filled, 60% filled, 80% filled, 100% full")
            est_35 = fid.compute_numeric_option_expectation(
                unbiased_20, {"A": 0.0, "B": 0.25, "C": 0.75, "D": 0.0, "E": 0.0, "F": 0.0}
            )
            self.assertIsNotNone(est_35)
            self.assertAlmostEqual(est_35["expected_pct"], 35.0, places=2)
            self.assertAlmostEqual(est_35["top2_interp_pct"], 35.0, places=2)

            grid_10 = fid.parse_flexible_options_text("0%, 10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%")
            self.assertEqual(len(grid_10), 11)
            self.assertEqual(grid_10["K"], "100%")

            # Verify 5%-increment 21-option (A..U: 0%, 5%, 10%, ..., 100%) zero-shot & 1-shot support
            grid_5 = fid.build_fill_step_options(5)
            self.assertEqual(len(grid_5), 21)
            self.assertEqual(grid_5["A"], "0% (empty)")
            self.assertEqual(grid_5["H"], "35% filled")
            self.assertEqual(grid_5["K"], "50% filled")
            self.assertEqual(grid_5["U"], "100% (completely full)")
            self.assertEqual(fid.parse_flexible_options_text("5%"), grid_5)
            rep_5pct_zs = engine.inspect_image(
                img_35, ref_path=None, question=fid.DEFAULT_FILL_QUESTION, options=grid_5, include_baseline=True
            )
            self.assertEqual(len(rep_5pct_zs["options"]), 21)
            self.assertIsNotNone(rep_5pct_zs["models"]["cascaded"]["continuous_estimate"])
            rep_5pct_1s = engine.inspect_image(
                img_35, ref_path=[img_100], ref_labels=["100% full"],
                question=fid.DEFAULT_FILL_QUESTION, options=grid_5, include_baseline=True,
            )
            self.assertEqual(rep_5pct_1s["gt_pct"], 35.0)
            self.assertIsNotNone(rep_5pct_1s["models"]["cascaded"]["gt_metrics"])
            concise_txt = fid.format_demo_report(rep_5pct_1s, concise=True)
            self.assertIn("Error (|PRED-GT|)", concise_txt)
            self.assertIn("35%", concise_txt)
            vis_5pct = fid.render_demo_card_image(rep_5pct_1s, root / "card_5pct_21bins.png")
            self.assertTrue(vis_5pct.is_file())
            with Image.open(vis_5pct) as card_im:
                self.assertEqual(card_im.getpixel((2, 2)), (255, 255, 255))

            self.assertEqual(fid.resolve_ground_truth_pct(None, "./data/gtr_demo/035_circle.jpg", is_pct_task=True), 35.0)
            self.assertEqual(fid.resolve_ground_truth_pct(None, "./data/gtr_demo/050_circle.jpg", is_pct_task=True), 50.0)
            self.assertEqual(fid.resolve_ground_truth_pct(None, "./data/gtr_demo/100_circle.jpg", is_pct_task=True), 100.0)
            self.assertEqual(fid.resolve_ground_truth_pct("42.5%", "./data/gtr_demo/035_circle.jpg", is_pct_task=True), 42.5)

            # Verify --ref-note English domain explanation + YYMMDD_0xx exact run folder naming
            note_en = "In this circular flowmeter, the brighter region indicates filled liquid, while the dark region is empty space."
            rep_note = engine.inspect_image(
                img_35, ref_path=[img_100], ref_labels=["100% completely full"],
                question=fid.DEFAULT_FILL_QUESTION, options=grid_10, include_baseline=True,
                ref_note=note_en,
            )
            self.assertEqual(rep_note["ref_note"], note_en)
            self.assertIn("Domain rule:", rep_note["question"])
            run_d = fid.resolve_dated_run_dir(root, run_tag="261230_002")
            self.assertEqual(run_d.name, "261230_002")
            exact_p = fid.build_timestamped_vis_path(run_d / "oneshot_10pct_ref100_q035.png")
            self.assertEqual(exact_p.name, "oneshot_10pct_ref100_q035.png")

            # Verify 3-window Zero-Shot + 100%-Ref (including Ref=100%, Query=100%) dual summary tables
            w1_100 = root / "100_circle.jpg"
            w2_035 = root / "035_circle.jpg"
            w3_050 = root / "050_circle.jpg"
            Image.new("RGB", (320, 320), (80, 95, 78)).save(w1_100)
            Image.new("RGB", (320, 320), (35, 42, 45)).save(w2_035)
            Image.new("RGB", (320, 320), (110, 118, 110)).save(w3_050)
            bench_dir = fid.resolve_dated_run_dir(root, run_tag="auto", min_index=2)
            bres_5 = fid.run_fill_benchmark(
                engine=engine,
                window_specs=[f"100={w1_100}", f"35={w2_035}", f"52={w3_050}"],
                step_pct=5,
                out_dir=bench_dir,
                include_baseline=True,
            )
            self.assertEqual(len(bres_5["interp_rows"]), 6)
            self.assertEqual(len(bres_5["discrete_rows"]), 6)
            self.assertEqual(bres_5["window_gts"], [100.0, 35.0, 52.0])
            self.assertEqual(bres_5["interp_rows"][0]["condition"], "참조 없음")
            self.assertEqual(bres_5["interp_rows"][3]["condition"], "100% 참조")
            dual_txt = fid.format_benchmark_dual_tables(bres_5)
            self.assertIn("1) 보간 수치 기준", dual_txt)
            self.assertIn("2) 보기 수치 기준", dual_txt)
            self.assertIn("창 1 (100%)", dual_txt)
            self.assertIn("창 2 (35%)", dual_txt)
            self.assertIn("창 3 (52%)", dual_txt)
            self.assertNotIn("png", bres_5["saved_files"])
            self.assertFalse((bench_dir / "summary_table_5pct.png").exists())
            self.assertTrue(Path(bres_5["saved_files"]["tsv"]).is_file())
            self.assertTrue((bench_dir / "oneshot_ref100_5pct_w1_gt100.png").is_file())
            self.assertTrue((bench_dir / "oneshot_ref100_5pct_w3_gt052.png").is_file())
            self.assertIn("Sent Query / VLM Input Prompt", fid.format_demo_report(rep_5pct_1s, concise=True))

            self.assertIn("Continuous Estimate :", txt_on)
            self.assertIn("FINAL RESULT SUMMARY", txt_on)
            self.assertIn("Qwen (Baseline)", txt_on)
            self.assertIn("Stage 1 (FlowReg)", txt_on)
            self.assertIn("Stage 2 (Cascaded-FlowGRPO)", txt_on)
            self.assertIn("SELECTED", txt_on)

            # 3. End-to-end scripted SSH terminal interactive session
            save_dir = root / "auto_vis"
            args = fid.build_arg_parser().parse_args([
                "--interactive",
                "--save-dir", str(save_dir),
            ])
            scripted_inputs = iter([
                # Initial wizard: mode=1 (question), include-baseline=y, custom question
                "1",
                "y",
                "참조 대비 액체 충전율을 추정해 주세요.",
                # Turn 1: query=img_50, unquoted Korean labeled ref=img_100
                str(img_50),
                f"100% 가득 참={img_100}",
                # Turn 2: Enter keeps sticky img_50, swap ref to 35%
                "",
                f"35% 채움={img_35}",
                # Toggle baseline OFF ('b'), then switch mode ('m') -> 2 (question-options), Enter keeps question, set 3 options
                "b",
                "m",
                "2",
                "",
                "A:약 35% 채움, B:약 50% 채움, C:약 100% 가득 참",
                # Turn 3: Enter keeps sticky img_50 AND Enter keeps sticky 35% ref!
                "",
                "",
                # Inspect options ('o') and press Enter to keep unchanged, then add '+ 약 75% 채움' & '+ 약 90% 채움, 약 95% 채움', delete '- E', then exit
                "o",
                "",
                "+ 약 75% 채움",
                "o + 약 90% 채움, 약 95% 채움",
                "o - E",
                "exit",
            ])
            buf = io.StringIO()
            with redirect_stdout(buf):
                final_state = fid.run_interactive_loop(
                    engine, args, input_fn=lambda _prompt="": next(scripted_inputs)
                )
            term_out = buf.getvalue()
            self.assertEqual(final_state.mode, "question-options")
            self.assertFalse(final_state.include_baseline)
            self.assertEqual(final_state.question, "참조 대비 액체 충전율을 추정해 주세요.")
            self.assertEqual(
                final_state.options,
                {
                    "A": "약 35% 채움",
                    "B": "약 50% 채움",
                    "C": "약 100% 가득 참",
                    "D": "약 75% 채움",
                    "E": "약 95% 채움",
                },
            )
            self.assertIn("약 35% 채움", term_out)
            self.assertIn("약 50% 채움", term_out)
            self.assertIn("약 100% 가득 참", term_out)
            self.assertIn("SELECTED", term_out)
            self.assertIn("[Metrics] VRAM:", term_out)

            saved_pngs = sorted(save_dir.glob("demo_*.png"))
            self.assertEqual(len(saved_pngs), 3)
            for p_img in saved_pngs:
                self.assertGreater(p_img.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
