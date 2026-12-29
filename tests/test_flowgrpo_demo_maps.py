"""CPU checks using the evaluator's tiny test backbone. No MMAD data or GPU."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

import flowgrpo_demo_maps as maps
import flowreg_eval_fast as ev
from tests.test_flowreg_eval_fast import _MaskAwareMockQwen3VL


class MapTests(unittest.TestCase):
    def test_patch_map_overrides_l0_and_retains_fallback_status(self):
        ctx = dict(vis_saliency=torch.tensor([[0., 0., 1., 2., 0.]]),
                   vis_roles_compact=torch.tensor([[1, 2, 2, 2, 2]]),
                   vis_mask_compact=torch.tensor([[1, 1, 1, 1, 0]]), span_grids=[{"qry": (1, 3)}])
        spatial = dict(patch_map=torch.tensor([[9., .75, .25, 0., 9.]]))
        for flag in (False, True):
            pred = dict(spatial, patch_fallback=torch.tensor([flag]))
            self.assertEqual(maps._query_map(dict(ctx, spatial_pred=pred)),
                             dict(kind="patch_contribution", fallback=flag, h=1, w=3,
                                  values=[255, 85, 0], peak_index=0))
        with self.assertRaisesRegex(ValueError, "fallback"):
            maps._query_map(dict(ctx, spatial_pred=spatial))
        with patch.object(maps, "_load", return_value=(Mock(), None, 0)), \
                patch.object(maps, "_replay", return_value=ctx):
            replay = maps.make_replayer("patch-contribution", {"query": {}}, ".")
            item = dict(image="query", idx=0)
            self.assertFalse(replay(item))
            self.assertNotIn("map", item)

    def test_independent_map_and_focus_box_only_for_defect_tasks(self):
        item = dict(image="VisA/pcb1/test/bad/000.JPG", idx=0)
        spatial = dict(focus_gate=torch.tensor([0.5]), box_xyxy=torch.tensor([[0., 0.25, 0.75, 1.]]))
        ctx = dict(spatial_pred=spatial, vis_saliency=torch.tensor([[5., 0., 1.]]),
                   vis_roles_compact=torch.tensor([[1, 2, 2]]), vis_mask_compact=torch.ones(1, 3),
                   span_grids=[{"qry": (1, 2)}])
        for code in ("AD", "DL", "DC", "DD", "DA", "OC", "OA"):
            row = dict(item, t=code)
            maps._attach(row, ctx)
            self.assertEqual(row["map"]["values"], [0, 255])
            self.assertEqual("bbox" in row, code not in ("OC", "OA"))
        normal = dict(item, t="AD", image="VisA/pcb1/test/good/000.JPG")
        maps._attach(normal, ctx)
        self.assertNotIn("bbox", normal)
        for missing in ("vis_saliency", "spatial_pred"):
            row = dict(item, t="DL")
            maps._attach(row, {**ctx, missing: None})
            if missing == "vis_saliency":
                self.assertNotIn("map", row)
                self.assertEqual(row["bbox"], dict(xyxy=[0., 0.25, 0.75, 1.], kind="spatial_aperture", gate=0.5))
            else:
                self.assertIn("map", row)
                self.assertNotIn("bbox", row)

    def test_rejects_low_gate_nonfinite_or_invalid_geometry(self):
        valid = torch.tensor([[0., 0., 1., 1.]])
        for gate in (0.4999, float("nan"), float("inf"), 1.1):
            with self.assertRaises(ValueError):
                maps._focus_box(dict(spatial_pred=dict(focus_gate=torch.tensor([gate]), box_xyxy=valid)))
        for box in ([0, 0, 0, 1], [0, 1, 1, 0], [-0.1, 0, 1, 1], [0, 0, 1, 2],
                    [0, 0, 1, float("nan")], [0, 0, float("inf"), 1], [0, 1]):
            with self.assertRaises(ValueError):
                maps._focus_box(dict(spatial_pred=dict(focus_gate=torch.tensor([0.7]), box_xyxy=torch.tensor([box]))))

    def test_query_orientation_and_padding(self):
        ctx = dict(vis_saliency=torch.tensor([[200., 999., 0., 1., 2., 3., 4., 5., 600.]]),
                   vis_roles_compact=torch.tensor([[1, 1, 2, 2, 2, 2, 2, 2, 2]]),
                   vis_mask_compact=torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0]]),
                   span_grids=[{"qry": (2, 3)}])
        self.assertEqual(maps._query_map(ctx),
                         dict(h=2, w=3, values=[0, 51, 102, 153, 204, 255], peak_index=5,
                              kind="flowreg_query_saliency"))
        for change in (dict(span_grids=[{"qry": (3, 3)}]), dict(vis_saliency=None),
                       dict(vis_saliency=torch.ones(1, 9)), dict(vis_saliency=torch.full((1, 9), torch.nan))):
            with self.assertRaises(ValueError):
                maps._query_map({**ctx, **change})

    def test_peak_precedes_quantization_and_breaks_exact_ties_by_first_index(self):
        ctx = dict(vis_saliency=torch.tensor([[99., 0., 0.9999, 1., 1.]]),
                   vis_roles_compact=torch.tensor([[1, 2, 2, 2, 2]]),
                   vis_mask_compact=torch.ones(1, 5), span_grids=[{"qry": (2, 2)}])
        grid = maps._query_map(ctx)
        self.assertEqual(grid["values"], [0, 255, 255, 255])
        self.assertEqual(grid["peak_index"], 2)
        self.assertEqual(grid["values"][grid["peak_index"]], 255)

    def test_replayer_loads_once_and_prepares_only_the_original_question(self):
        key = "VisA/pcb1/test/bad/001.JPG"
        question = dict(Question="target", Options={"A": "a", "B": "b"}, Answer="A", type="Defect Analysis")
        entry = dict(conversation=[dict(question, Question="other"), question], random_templates=["ref"])
        item = dict(image=key, idx=1, ref="ref", t="DA", task=question["type"], q="target",
                    en=question["Options"], pred="A", gold="A")
        processor = Mock()
        processor.tokenizer.convert_tokens_to_ids.return_value = 99
        processor.apply_chat_template.side_effect = lambda messages, **k: str(messages[0]["content"])
        processor.side_effect = lambda text, **k: dict(
            input_ids=torch.tensor([list(text[0].encode())]), pixel_values=torch.ones(1, 3),
            image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 4]]))
        model = Mock()
        letters = iter(["A", "B"])

        def generate(wrapper, proc, items, pad, **kwargs):
            self.assertIsNone(wrapper.snapshot)
            qa, = items
            self.assertEqual(qa["idx"], 1)
            for k, v in full["inputs"].items():
                self.assertTrue(torch.equal(v, qa["inputs"][k]))
            wrapper.snapshot = dict(vis_saliency=torch.tensor([[5., 0., 1.]]),
                                    vis_roles_compact=torch.tensor([[1, 2, 2]]), vis_mask_compact=torch.ones(1, 3),
                                    span_grids=[{"qry": (1, 2)}], spatial_pred=dict(
                                        focus_gate=torch.tensor([0.8]), box_xyxy=torch.tensor([[0., 0., 1., 1.]])))
            letter = next(letters)
            return [(key, 1, "ref", question["type"], "A", letter, letter)]

        with patch.object(ev.Image, "open"), patch.object(maps, "_load", return_value=(model, processor, 0)) as load, \
                patch.object(ev, "generate_batch_with_oom_fallback", side_effect=generate):
            full = ev.preprocess_image_questions(processor, Path("."), key, entry, allow_prefix_cache=False)[1]
            processor.reset_mock()
            replay = maps.make_replayer(".", {key: entry}, ".")
            self.assertTrue(replay(item))
            self.assertIsNone(model.snapshot)
            self.assertIn("map", item)
            self.assertIn("bbox", item)
            self.assertFalse(replay(item))
            self.assertNotIn("map", item)
            self.assertNotIn("bbox", item)
            self.assertIsNone(model.snapshot)
            self.assertEqual(len(entry["conversation"]), 2)
            self.assertEqual(processor.call_count, 2)
            load.assert_called_once()

    def test_strict_replay_propagates_load_and_memory_errors(self):
        with patch.object(maps, "_load", side_effect=ValueError("checkpoint mismatch")):
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                maps.make_replayer(".", {}, ".")
        model = Mock()
        with patch.object(maps, "_load", return_value=(model, None, 0)), \
                patch.object(maps, "_replay", return_value={}), \
                patch.object(maps, "_query_map", side_effect=torch.cuda.OutOfMemoryError("oom")):
            replay = maps.make_replayer(".", {"query": {}}, ".")
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                replay(dict(image="query", idx=0))
            self.assertIsNone(model.snapshot)

    def test_capture_preserves_generation_and_reads_real_flowreg_grid(self):
        self._check_capture(patch_mode=False)

    def test_capture_reads_actual_patch_map_from_prefill(self):
        self._check_capture(patch_mode=True)

    def _check_capture(self, patch_mode):
        class Replay(maps._Capture, ev.FlowRegWrapper):
            pass

        torch.manual_seed(42)
        base = _MaskAwareMockQwen3VL().eval()
        mod = ev.FlowRegModule(hidden_size=32, num_registers=24 if patch_mode else 8, layer_idx=2, mode="flow",
                               flow_dim=32, num_blocks=2, num_heads=4, ode_steps=2,
                               use_l0_comparison=True, platonic_subspaces=True, placeholder_token_id=5,
                               patch_contribution=patch_mode).eval()
        # The tiny backbone embeds all image placeholders identically. Vary
        # the input embeddings by position so L0 comparison has distinct patches.
        def distinct(_module, _args, out):
            return out + torch.arange(out.shape[1], dtype=out.dtype)[None, :, None] / 10

        self.addCleanup(base.embed_tokens.register_forward_hook(distinct).remove)
        ids = torch.tensor([[1, 11, 10, 10, 10, 10, 12, 3, 11, 10, 10, 10, 10, 10, 10, 12, 20]])
        inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=2,
                      image_grid_thw=torch.tensor([[1, 4, 4], [1, 4, 6]]))
        original = ev.FlowRegWrapper(base, mod).eval().generate(**inputs)
        replay = Replay(base, mod).eval()
        self.assertTrue(torch.equal(original, replay.generate(**inputs)))
        grid = maps._query_map(replay.snapshot)
        self.assertEqual((grid["h"], grid["w"], len(grid["values"])), (2, 3, 6))
        if patch_mode:
            pred = replay.snapshot["spatial_pred"]
            self.assertEqual(grid["kind"], "patch_contribution")
            self.assertEqual(grid["fallback"], pred["patch_fallback"].item())
            query = replay.snapshot["vis_roles_compact"] == 2
            self.assertEqual(grid["peak_index"], pred["patch_map"][query].argmax().item())
        self.assertEqual(replay.snapshot["spatial_pred"]["box_xyxy"].shape, (1, 4))
        self.assertIsNone(replay._active_ctx)

    def test_rejects_changed_weights_before_loading_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ckpt = folder / "C/best_direct"
            ckpt.mkdir(parents=True)
            (ckpt / "flowreg_weights.pt").write_bytes(b"changed")
            with patch("build_flowgrpo_demo.check_run", return_value=(folder, {"flowreg_weights_sha256": "0"*64})):
                with self.assertRaisesRegex(ValueError, "on-disk"):
                    maps._checkpoint(folder, folder)

    def test_mismatch_and_oom_do_not_change_recorded_answer(self):
        key = "VisA/pcb1/test/bad/000.JPG"
        item = dict(image=key, ref="ref", idx=0, task="task", t="AD", q="question", en={"A":"a", "B":"b"},
                    gold="A", pred="A", raw="A")
        ann = {key: {"conversation": [{"Question": "question"}]}}
        qa = dict(ref="ref", options=item["en"])
        changed = (key, 0, "ref", "task", "A", "B", "B")
        with patch.object(maps, "_load", return_value=(_MaskAwareMockQwen3VL(), None, 0)), \
                patch.object(ev, "preprocess_image_questions", return_value=[qa]), \
                patch.object(ev, "generate_batch_with_oom_fallback",
                             side_effect=[[changed], torch.cuda.OutOfMemoryError("test")]), \
                patch.object(maps, "_attach") as extract:
            rows = [dict(item, bbox={}, map={}), dict(item)]
            maps.add_maps(rows, Path("."), ann, Path("."))
            self.assertEqual(rows, [item, item])
            extract.assert_not_called()


if __name__ == "__main__":
    unittest.main()
