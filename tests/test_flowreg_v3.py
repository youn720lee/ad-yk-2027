"""CPU unit tests for FlowReg v3 (Learnable L0 CrossAttn, Adaptive K=24 Teacher, Dual-Mode Thinking)."""
from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowreg_eval_fast import collate_left_padded, parse_thinking_prediction
from flowreg_model import (
    CrossImageComparisonBlock,
    FlowRegModule,
    FlowRegWrapper,
    resample_sequence_states,
)
from flowreg_oracle_check import TASKS, summarize_scores
from flowreg_train import (
    _iter_preprocessed_records,
    backward_micro_batch,
    build_thinking_rationale,
    compute_decoupled_thinking_loss,
    evaluate_validation,
    format_step_line,
    format_val_block,
    prepare_training_job,
    split_qa_subbatches,
    verify_train_prefix_bit_exact,
)
from flowreg_v3_distill import (
    build_distillation_prompt,
    build_exact_ad_dl_mcqs,
    select_real_cohort,
    shuffle_mcq_options,
)
from tests.test_flowreg_eval_fast import _MaskAwareMockQwen3VL


class FlowRegV3Tests(unittest.TestCase):
    def test_learnable_l0_cross_comparison_zero_init_and_vision_masking(self):
        torch.manual_seed(3)
        bsz, n_ref, n_qry, dim = 2, 12, 12, 32
        h_ref = torch.randn(bsz, n_ref, dim)
        h_qry = torch.randn(bsz, n_qry, dim)
        h_vis = torch.cat([h_ref, h_qry], dim=1)

        # Sample 0: paired (roles 1 and 2); Sample 1: VISION single-image (only role 2, no ref!)
        roles = torch.zeros((bsz, n_ref + n_qry), dtype=torch.long)
        roles[0, :n_ref] = 1
        roles[0, n_ref:] = 2
        roles[1, n_ref:] = 2
        mask = roles > 0

        block = CrossImageComparisonBlock(hidden_size=dim, out_dim=24, cmp_dim=16, num_heads=4)
        # Step-0 exact zero-init check
        out0 = block(h_vis, vis_roles=roles, vis_mask=mask)
        self.assertEqual(float(out0.abs().max().item()), 0.0)

        # Activate out_proj and verify paired sample is nonzero on query while VISION sample stays exact 0
        with torch.no_grad():
            block.out_proj.weight.normal_(0.0, 0.1)
        out1 = block(h_vis, vis_roles=roles, vis_mask=mask)
        self.assertEqual(float(out1[0, :n_ref].abs().max().item()), 0.0)
        self.assertGreater(float(out1[0, n_ref:].abs().max().item()), 0.0)
        # VISION sample without ref must output exact 0 (never corrupting paired weights!)
        self.assertEqual(float(out1[1].abs().max().item()), 0.0)

        # Save/load roundtrip check
        mod = FlowRegModule(
            hidden_size=dim, num_registers=24, layer_idx=2, mode="flow",
            flow_dim=32, num_blocks=2, num_heads=4, ode_steps=2,
            use_l0_comparison=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            mod.save_pretrained(Path(tmp))
            loaded = FlowRegModule.from_pretrained(Path(tmp))
            self.assertTrue(loaded.config["use_l0_comparison"])

    def test_v3_l0_comparison_wrapper_batched_matches_single_item_and_grads(self):
        torch.manual_seed(29)
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        mod = FlowRegModule(
            hidden_size=32, num_registers=8, layer_idx=2, mode="flow",
            flow_dim=32, num_blocks=2, num_heads=4, ode_steps=2,
            use_l0_comparison=True, placeholder_token_id=5,
        ).eval()
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.05)

        def _inject_distinct_visual_patches(_m, _a, out):
            out = out.clone()
            out[:, -10:, :] = out[:, -10:, :] + 0.75
            return out

        h_hook = base.embed_tokens.register_forward_hook(_inject_distinct_visual_patches)
        try:
            wrapper = FlowRegWrapper(base, mod).eval()
            seq1 = torch.tensor([[1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 12, 20, 21, 22]])
            seq2 = torch.tensor([[1, 11, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 10, 12, 30, 31, 32, 33, 34, 35]])
            items = [
                {"inputs": {"input_ids": seq1, "attention_mask": torch.ones_like(seq1)}},
                {"inputs": {"input_ids": seq2, "attention_mask": torch.ones_like(seq2)}},
            ]
            batch = collate_left_padded(items, pad_token_id=0)

            with torch.inference_mode():
                out_b, ctx_b, _ = wrapper.forward_with_registers(batch, use_cache=False, logits_to_keep=1)
                self.assertIn("h_vis_l0", ctx_b)
                for idx, it in enumerate(items):
                    out_s, _, _ = wrapper.forward_with_registers(it["inputs"], use_cache=False, logits_to_keep=1)
                    diff = (out_b.logits[idx, -1] - out_s.logits[0, -1]).abs().max().item()
                    self.assertLess(diff, 1e-4)

            wrapper.train()
            out_t, ctx_t, _ = wrapper.forward_with_registers(
                items[0]["inputs"], teacher_target=torch.randn(1, 8, 32), use_cache=False, logits_to_keep=1
            )
            loss = out_t.logits.pow(2).mean() + ctx_t["align_loss"]
            loss.backward()
            self.assertIsNotNone(mod.velocity_net.l0_compare.q_proj.weight.grad)
            self.assertGreater(mod.velocity_net.l0_compare.q_proj.weight.grad.abs().sum().item(), 0.0)
            self.assertGreater(mod.velocity_net.l0_compare.out_proj.weight.grad.abs().sum().item(), 0.0)
        finally:
            h_hook.remove()

    def test_adaptive_full_evidence_resampling_and_decoupled_thinking_loss(self):
        # 1. Long 96-token evidence -> K=24 registers preserves BOTH start (appearance) & end (DA impact)
        ramp = torch.linspace(0.0, 1.0, steps=96).view(1, 96, 1).expand(1, 96, 16)
        res_long = resample_sequence_states(ramp, 24)
        self.assertEqual(tuple(res_long.shape), (1, 24, 16))
        self.assertLess(float(res_long[0, 0, 0].item()), 0.05)
        self.assertGreater(float(res_long[0, -1, 0].item()), 0.95)

        # Short 18-token normal evidence -> K=24 registers with ZERO dummy pad pollution
        short = torch.linspace(2.0, 4.0, steps=18).view(1, 18, 1).expand(1, 18, 16)
        res_short = resample_sequence_states(short, 24)
        self.assertEqual(tuple(res_short.shape), (1, 24, 16))
        self.assertTrue((res_short >= 2.0 - 1e-5).all() and (res_short <= 4.0 + 1e-5).all())

        # Teacher target extraction with _evidence_span_len != num_registers
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        mod = FlowRegModule(hidden_size=32, num_registers=8, layer_idx=2, mode="flow", flow_dim=32, num_blocks=1, num_heads=4)
        wrapper = FlowRegWrapper(base, mod).eval()
        t_inp = {
            "input_ids": torch.randint(1, 40, (1, 30)),
            "attention_mask": torch.ones((1, 30), dtype=torch.long),
            "_evidence_span_len": 20,
        }
        x1 = wrapper.extract_teacher_target(t_inp)
        self.assertEqual(tuple(x1.shape), (1, 8, 32))

        # 2. Decoupled Thinking Loss exact token alignment check
        # target_1d = [t0=5, t1=6, t_ans=7, t_eos=2] -> T=4, ans_idx=2, tail_logits length = 5
        vocab = 16
        target_1d = torch.tensor([5, 6, 7, 2], dtype=torch.long)
        tail_logits = torch.zeros((5, vocab), requires_grad=True)
        with torch.no_grad():
            # Put high logit at exact causal predictor positions 0..3; put trap at index 4 (after EOS)
            tail_logits[0, 5] = 20.0
            tail_logits[1, 6] = 20.0
            tail_logits[2, 7] = 25.0  # predicts ans_idx=2 (token 7)
            tail_logits[3, 2] = 20.0  # predicts eos (token 2)
            tail_logits[4, 1] = 99.0  # unused post-EOS logit
        ans_l, ev_l, ans_vec = compute_decoupled_thinking_loss(tail_logits, target_1d, ans_idx=2, lambda_ev=0.35)
        self.assertLess(float(ans_l.item()), 1e-5)
        self.assertLess(float(ev_l.item()), 1e-5)
        self.assertEqual(int(ans_vec.argmax().item()), 7)

        # 3. Thinking parser ignores option letters mentioned inside <think>...</think>
        opts = {"A": "Scratch", "B": "Dent", "C": "Hole", "D": "Stain"}
        tricky = "<think>It is not A. Scratch or B. Dent; the perforation goes all the way through.</think>\nAnswer: C"
        self.assertEqual(parse_thinking_prediction(tricky, opts)[0], "C")

        rec_def = {"defective": True, "category": "plastic_nut", "rich_evidence": "Linear scratch on top edge."}
        self.assertIn("intact overall attributes", build_thinking_rationale(rec_def, "Object Analysis"))
        self.assertEqual(build_thinking_rationale(rec_def, "Defect Classification"), "Linear scratch on top edge.")

    def test_7task_summary_and_logging_and_distiller_helpers(self):
        records = [
            ("Anomaly Detection", False, True),
            ("Anomaly Detection", True, True),
            ("Defect Localization", True, True),
            ("Defect Classification", True, False),
            ("Defect Description", True, True),
            ("Defect Analysis", True, True),
            ("Object Analysis", False, True),
            ("Object Classification", False, True),
        ]
        sc = summarize_scores(records)
        self.assertEqual(len(TASKS), 7)
        self.assertAlmostEqual(sc["Macro Avg"], 600.0 / 7.0, places=3)

        val_txt = format_val_block(150, 800, sc, sc, sc["Macro Avg"], True, 12.3, label="THINKING VAL")
        self.assertIn("THINKING VAL", val_txt)
        self.assertIn("Macro7", val_txt)
        step_txt = format_step_line(
            5, 800, 0, 2,
            dict(loss=0.8, qa_loss=0.5, align_loss=0.2, kl_loss=0.05, anti_loss=0.0,
                 erank=12.0, transport_norm=0.4, grad_norm=1.2, lr=1e-4, seconds=3.1),
            {t: 80.0 for t in TASKS}, 15.0, 200.0, "flow",
        )
        self.assertIn("DA: 80%", step_txt)
        self.assertIn("erank=12.0", step_txt)

        counts = Counter()
        for i in range(80):
            mcq = {"question": "What is the defect?", "options": {"A": "Crack", "B": "Dent", "C": "Stain", "D": "Pit"}, "answer": "A"}
            shuf = shuffle_mcq_options(mcq, f"item_{i}")
            self.assertEqual(shuf["options"][shuf["answer"]], "Crack")
            counts[shuf["answer"]] += 1
        for k in ("A", "B", "C", "D"):
            self.assertGreaterEqual(counts[k], 10)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "im.png"
            Image.new("RGB", (32, 32), (100, 100, 100)).save(p)
            rows = [
                dict(
                    id=f"r_{ci}_{j}", source="realiad", category=f"cat_{ci}",
                    defective=(j % 2 == 0), defect_type="scratch" if j % 2 == 0 else None,
                    location="center" if j % 2 == 0 else None,
                    image=str(p), ref=str(p), synthetic=False, anomaly_regime="physical" if j % 2 == 0 else "normal",
                )
                for ci in range(5) for j in range(4)
            ]
            picked = select_real_cohort(rows, {"realiad": 10}, seed=17)
            self.assertEqual(len(picked), 10)
            self.assertEqual(len({r["category"] for r in picked}), 5)
            self.assertEqual([m["task"] for m in build_exact_ad_dl_mcqs(rows[0], seed=17)], ["Anomaly Detection", "Defect Localization"])
            self.assertIn("da_mcq", build_distillation_prompt(rows[0], seed=17))

    def test_b300_batched_mixed_direct_thinking_matches_single_qa_grads_and_caches_teacher(self):
        import random
        from types import SimpleNamespace

        torch.manual_seed(41)
        base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
        for p in base.parameters():
            p.requires_grad_(False)
        # Unfreeze upper decoder layer 5 to mimic Upper-Decoder LoRA co-adaptation
        for p in base.model.language_model.layers[5].parameters():
            p.requires_grad_(True)

        mod = FlowRegModule(
            hidden_size=32, num_registers=6, layer_idx=2, mode="flow",
            flow_dim=32, num_blocks=2, num_heads=4, ode_steps=2,
            noise_sigma=0.0, use_l0_comparison=True, placeholder_token_id=5,
        )
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.04)

        wrapper = FlowRegWrapper(base, mod)
        trainable = [p for p in list(mod.parameters()) + list(base.parameters()) if p.requires_grad]
        letter_ids = {"A": 21, "B": 22, "C": 23, "D": 24}
        space_letter_ids = {"A": 31, "B": 32, "C": 33, "D": 34}

        def _make_qa(seq_list, task, ans, is_def, is_think=False, target_list=None, ans_idx=-1):
            t_ids = torch.tensor([seq_list], dtype=torch.long)
            return {
                "mcq_idx": 0,
                "record": {"id": "r_def" if is_def else "r_norm", "defective": is_def, "defect_type": "scratch"},
                "mcq": {"task": task, "options": {"A": "o1", "B": "o2", "C": "o3", "D": "o4"}, "answer": ans},
                "task": task,
                "is_obj_task": task in ("Object Analysis", "Object Classification"),
                "is_defective": is_def,
                "is_logical": False,
                "is_think": is_think,
                "gold_id": letter_ids[ans] if not is_think else -1,
                "target_1d": torch.tensor(target_list, dtype=torch.long) if target_list is not None else None,
                "ans_idx": ans_idx,
                "inputs": {"input_ids": t_ids, "attention_mask": torch.ones_like(t_ids)},
            }

        # Record 0 (paired defective): Direct AD + Thinking DC + Thinking OA
        rec0_qas = [
            _make_qa([1, 11, 10, 10, 12, 3, 11, 10, 10, 10, 12, 40, 41], "Anomaly Detection", "B", True, False),
            _make_qa(
                [1, 11, 10, 10, 12, 3, 11, 10, 10, 10, 12, 42, 43, 50, 51, 33, 2],
                "Defect Classification", "C", True, True, target_list=[50, 51, 33, 2], ans_idx=2,
            ),
            _make_qa(
                [1, 11, 10, 10, 12, 3, 11, 10, 10, 10, 12, 44, 52, 53, 54, 31, 2],
                "Object Analysis", "A", True, True, target_list=[52, 53, 54, 31, 2], ans_idx=3,
            ),
        ]
        # Record 1 (single-image VISION normal): Direct AD + Direct OC
        rec1_qas = [
            _make_qa([1, 11, 10, 10, 10, 12, 45, 46], "Anomaly Detection", "A", False, False),
            _make_qa([1, 11, 10, 10, 10, 12, 47, 48, 49], "Object Classification", "D", False, False),
        ]

        t_inp0 = {"input_ids": torch.tensor([[1, 11, 10, 12, 20, 21, 22, 23, 24, 25]]),
                  "attention_mask": torch.ones((1, 10), dtype=torch.long), "_evidence_span_len": 6}
        t_inp1 = {"input_ids": torch.tensor([[1, 11, 10, 12, 26, 27, 28, 29]]),
                  "attention_mask": torch.ones((1, 8), dtype=torch.long), "_evidence_span_len": 4}

        prepared = [
            {"record": {"id": "r_def", "image": "a.png", "defective": True}, "qa_items": rec0_qas,
             "need_teacher": True, "teacher_inputs": t_inp0, "preserve_prompt": None},
            {"record": {"id": "r_norm", "image": "b.png", "defective": False}, "qa_items": rec1_qas,
             "need_teacher": True, "teacher_inputs": t_inp1, "preserve_prompt": None},
        ]

        def _make_args(max_tok):
            return SimpleNamespace(
                mode="flow", grad_accum=2, max_micro_tokens=max_tok,
                stratified_fm=True, lambda_ev=0.35, lambda_kl=0.35, lambda_align=1.0,
                lambda_gate=0.0, lambda_ortho=0.0, lambda_disp=0.0, lambda_null=0.0,
                null_normal_flow=False,
            )

        # Pass A: All 5 mixed QAs in ONE left-padded GPU batch (plus populate teacher_cache)
        for p in trainable:
            p.grad = None
        cache = {}
        st_batched = backward_micro_batch(
            wrapper=wrapper, processor=None, prepared_records=prepared,
            trainable_params=trainable, letter_ids=letter_ids, space_letter_ids=space_letter_ids,
            pad_token_id=0, args=_make_args(36864), dispersion_bank=None,
            rng=random.Random(123), device=torch.device("cpu"),
            ad_norm_weight=1.35, teacher_cache=cache,
        )
        self.assertEqual(len(cache), 2)
        grads_batched = [p.grad.detach().clone() for p in trainable]

        # Pass B: Force max_micro_tokens=1 -> 5 individual single-QA forward/backward passes + 100% cache hit
        for p in trainable:
            p.grad = None
        prepared_no_t_inp = [dict(x, teacher_inputs=None) for x in prepared]  # proves 0 teacher forward calls!
        st_split = backward_micro_batch(
            wrapper=wrapper, processor=None, prepared_records=prepared_no_t_inp,
            trainable_params=trainable, letter_ids=letter_ids, space_letter_ids=space_letter_ids,
            pad_token_id=0, args=_make_args(1), dispersion_bank=None,
            rng=random.Random(123), device=torch.device("cpu"),
            ad_norm_weight=1.35, teacher_cache=cache,
        )
        grads_split = [p.grad.detach().clone() for p in trainable]

        self.assertAlmostEqual(st_batched["qa_loss_sum"], st_split["qa_loss_sum"], places=4)
        self.assertAlmostEqual(st_batched["align_loss_sum"], st_split["align_loss_sum"], places=4)
        self.assertAlmostEqual(st_batched["kl_loss_sum"], st_split["kl_loss_sum"], places=4)
        for gb, gs in zip(grads_batched, grads_split):
            self.assertLess(float((gb - gs).abs().max().item()), 1e-4)

        # Pass C: Simulate OutOfMemoryError when batch > 2 and verify sys.exc_info() is cleared & grads match!
        for p in trainable:
            p.grad = None
        orig_fwd = wrapper.forward_with_registers

        def _oom_above_2(inputs, *a, **kw):
            # Verify retry is NOT running inside an active `except` handler pinning traceback memory!
            self.assertIsNone(sys.exc_info()[2])
            if inputs["input_ids"].shape[0] > 2:
                raise torch.cuda.OutOfMemoryError("simulated OOM above B=2")
            return orig_fwd(inputs, *a, **kw)

        wrapper.forward_with_registers = _oom_above_2
        try:
            adaptive = {"token_cap": 36864}
            st_oom = backward_micro_batch(
                wrapper=wrapper, processor=None, prepared_records=prepared_no_t_inp,
                trainable_params=trainable, letter_ids=letter_ids, space_letter_ids=space_letter_ids,
                pad_token_id=0, args=_make_args(36864), dispersion_bank=None,
                rng=random.Random(123), device=torch.device("cpu"),
                ad_norm_weight=1.35, teacher_cache=cache, adaptive_state=adaptive,
            )
        finally:
            wrapper.forward_with_registers = orig_fwd
        self.assertLess(adaptive["token_cap"], 36864)
        self.assertAlmostEqual(st_oom["qa_loss_sum"], st_batched["qa_loss_sum"], places=4)
        for go, gb in zip([p.grad.detach().clone() for p in trainable], grads_batched):
            self.assertLess(float((go - gb).abs().max().item()), 1e-4)

        # Multi-threaded prefetch preserves exact deterministic sequence order
        streamed = list(_iter_preprocessed_records(
            list(range(25)), master_processor={"dummy": 1}, workers=3, prefetch=5,
            worker_fn=lambda _p, x: x * 10,
        ))
        self.assertEqual(streamed, [x * 10 for x in range(25)])
        self.assertEqual(len(split_qa_subbatches(rec0_qas + rec1_qas, max_tokens=40)), 3)

    def test_end_to_end_multithreaded_prepare_training_job_and_batched_validation(self):
        import random
        from types import SimpleNamespace

        class _MockTokenizer:
            pad_token_id = 0
            eos_token_id = 2

            def convert_tokens_to_ids(self, tok):
                return {"<|vision_start|>": 11, "<|vision_end|>": 12, "<|image_pad|>": 10}.get(tok, 5)

            def encode(self, text, add_special_tokens=False):
                out = []
                i = 0
                while i < len(text):
                    if text.startswith("<|vision_start|>", i):
                        out.append(11)
                        i += len("<|vision_start|>")
                    elif text.startswith("<|image_pad|>", i):
                        out.extend([10, 10, 10])
                        i += len("<|image_pad|>")
                    elif text.startswith("<|vision_end|>", i):
                        out.append(12)
                        i += len("<|vision_end|>")
                    else:
                        ch = text[i]
                        if ch in ("A", "B", "C", "D") and i > 0 and text[i - 1] == " ":
                            out.append({"A": 31, "B": 32, "C": 33, "D": 34}[ch])
                        elif ch in ("A", "B", "C", "D") and len(text) == 1:
                            out.append({"A": 21, "B": 22, "C": 23, "D": 24}[ch])
                        else:
                            out.append(15 + (ord(ch) % 35))
                        i += 1
                return out or [5]

        class _MockProcessor:
            def __init__(self):
                self.tokenizer = _MockTokenizer()

            def apply_chat_template(self, chat, tokenize=False, add_generation_prompt=True, return_dict=False, return_tensors=None):
                parts = []
                n_imgs = 0
                for msg in chat:
                    for item in msg["content"]:
                        if item["type"] == "image":
                            parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                            n_imgs += 1
                        else:
                            parts.append(item["text"])
                prompt = "\n".join(parts) + ("\nASSISTANT:" if add_generation_prompt else "")
                if not tokenize:
                    return prompt
                return self(text=[prompt], images=[None] * max(1, n_imgs), return_tensors=return_tensors)

            def __call__(self, text, images=None, return_tensors="pt"):
                ids = torch.tensor([self.tokenizer.encode(text[0])], dtype=torch.long)
                n_im = len(images) if images else 1
                return {
                    "input_ids": ids,
                    "attention_mask": torch.ones_like(ids),
                    "pixel_values": torch.zeros((n_im * 4, 8), dtype=torch.float32),
                    "image_grid_thw": torch.tensor([[1, 2, 2]] * n_im, dtype=torch.long),
                }

        proc = _MockProcessor()
        letter_ids = {"A": 21, "B": 22, "C": 23, "D": 24}
        space_letter_ids = {"A": 31, "B": 32, "C": 33, "D": 34}

        with tempfile.TemporaryDirectory() as tmp:
            q_p = Path(tmp) / "q.png"
            r_p = Path(tmp) / "r.png"
            Image.new("RGB", (48, 48), (120, 80, 60)).save(q_p)
            Image.new("RGB", (48, 48), (120, 120, 120)).save(r_p)

            rec_paired = {
                "id": "pair_0",
                "image": str(q_p),
                "ref": str(r_p),
                "defective": True,
                "category": "bracket",
                "defect_type": "scratch",
                "zoom_crop": [4, 4, 36, 36],
                "rich_evidence": "Linear white scratch on glossy black bracket.",
                "mcqs": [
                    {"task": "Anomaly Detection", "question": "Defect?", "options": {"A": "No", "B": "Yes"}, "answer": "B"},
                    {"task": "Defect Classification", "question": "Type?", "options": {"A": "Scratch", "B": "Dent", "C": "Pit", "D": "Stain"}, "answer": "A"},
                    {"task": "Object Analysis", "question": "Color?", "options": {"A": "Red", "B": "Black", "C": "Blue", "D": "Gold"}, "answer": "B"},
                ],
            }
            rec_vision = {
                "id": "vis_1",
                "image": str(q_p),
                "ref": None,
                "defective": False,
                "category": "pcb",
                "rich_evidence": "Intact green PCB surface.",
                "mcqs": [
                    {"task": "Anomaly Detection", "question": "Defect?", "options": {"A": "No", "B": "Yes"}, "answer": "A"},
                    {"task": "Object Classification", "question": "Obj?", "options": {"A": "PCB", "B": "Nut", "C": "Can", "D": "Box"}, "answer": "A"},
                ],
            }
            self.assertTrue(verify_train_prefix_bit_exact(proc, [rec_paired, rec_vision], letter_ids))

            epoch_jobs = [
                (rec_paired, [False, True, True], True, True, None, 0),
                (rec_vision, [False, False], True, True, None, 1),
            ]
            prepared = list(_iter_preprocessed_records(
                epoch_jobs, proc, workers=2, prefetch=4,
                worker_fn=lambda p, job: prepare_training_job(
                    p, job, num_registers=6, placeholder_id=5,
                    teacher_mode="visual_semantic", num_slots=1,
                    letter_ids=letter_ids, allow_prefix_cache=True,
                ),
            ))
            self.assertEqual([x["cursor"] for x in prepared], [0, 1])

            base = _MaskAwareMockQwen3VL(vocab_size=64, hidden_size=32, num_layers=6).eval()
            for p in base.parameters():
                p.requires_grad_(False)
            mod = FlowRegModule(
                hidden_size=32, num_registers=6, layer_idx=2, mode="flow",
                flow_dim=32, num_blocks=1, num_heads=4, ode_steps=2,
                use_l0_comparison=True, placeholder_token_id=5,
            )
            wrapper = FlowRegWrapper(base, mod)
            trainable = [p for p in mod.parameters() if p.requires_grad]
            args = SimpleNamespace(
                mode="flow", grad_accum=2, max_micro_tokens=36864,
                stratified_fm=True, lambda_ev=0.35, lambda_kl=0.35, lambda_align=1.0,
                lambda_gate=0.0, lambda_ortho=0.0, lambda_disp=0.0, lambda_null=0.0,
                null_normal_flow=False,
            )
            cache = {}
            st = backward_micro_batch(
                wrapper=wrapper, processor=proc, prepared_records=prepared,
                trainable_params=trainable, letter_ids=letter_ids, space_letter_ids=space_letter_ids,
                pad_token_id=0, args=args, dispersion_bank=None,
                rng=random.Random(7), device=torch.device("cpu"),
                ad_norm_weight=1.0, teacher_cache=cache,
            )
            self.assertEqual(st["n_images"], 2)
            self.assertEqual(len(cache), 2)

            val_sc = evaluate_validation(
                wrapper, proc, [rec_paired, rec_vision], letter_ids,
                device=torch.device("cpu"), workers=2, val_batch_images=2,
            )
            self.assertIn("Macro Avg", val_sc)
            self.assertGreaterEqual(val_sc["obj_kl"], 0.0)


if __name__ == "__main__":
    unittest.main()
