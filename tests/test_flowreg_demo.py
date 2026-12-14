"""CPU unit tests for flowreg_demo.py (candidate stratification, selection, asset export, HTML)."""
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

import flowreg_demo as fd


class FlowRegDemoTests(unittest.TestCase):
    def test_load_val_and_mmad_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "sample.png"
            ref = root / "normal.png"
            Image.new("RGB", (64, 64), (120, 120, 120)).save(img)
            Image.new("RGB", (64, 64), (130, 130, 130)).save(ref)

            val_jsonl = root / "val.jsonl"
            rows = []
            for i in range(6):
                rows.append({
                    "id": f"mpdd:cat{i}/img.png",
                    "source": "mpdd",
                    "category": f"cat{i}",
                    "defective": i % 2 == 0,
                    "image": str(img),
                    "ref": str(ref),
                    "bbox_px": [10, 10, 30, 30] if i % 2 == 0 else None,
                    "mcqs": [
                        {
                            "task": "Anomaly Detection",
                            "question": "Is there a defect?",
                            "options": {"A": "Yes.", "B": "No."},
                            "answer": "A" if i % 2 == 0 else "B",
                        }
                    ],
                })
            val_jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            cands = fd.load_val_candidates(val_jsonl, ("Anomaly Detection",), scan_per_task=5, seed=17)
            self.assertEqual(len(cands["Anomaly Detection"]), 5)

            mmad_dir = root / "mmad"
            (mmad_dir / "DS-MVTec" / "bottle" / "test" / "broken").mkdir(parents=True)
            (mmad_dir / "DS-MVTec" / "bottle" / "train" / "good").mkdir(parents=True)
            Image.new("RGB", (32, 32), (80, 80, 80)).save(mmad_dir / "DS-MVTec" / "bottle" / "test" / "broken" / "001.png")
            Image.new("RGB", (32, 32), (90, 90, 90)).save(mmad_dir / "DS-MVTec" / "bottle" / "train" / "good" / "000.png")
            mmad_json = root / "mmad.json"
            mmad_json.write_text(json.dumps({
                "DS-MVTec/bottle/test/broken/001.png": {
                    "random_templates": ["DS-MVTec/bottle/train/good/000.png"],
                    "conversation": [
                        {
                            "type": "Object Structure",
                            "Question": "What structure?",
                            "Options": {"A": "Glass bottle", "B": "Cable"},
                            "Answer": "A",
                        }
                    ],
                }
            }), encoding="utf-8")
            mcands = fd.load_mmad_candidates(mmad_json, mmad_dir, ("Object Analysis",), scan_per_task=4, seed=17)
            self.assertEqual(len(mcands["Object Analysis"]), 1)
            self.assertEqual(mcands["Object Analysis"][0]["source"], "MVTec-AD")

    def test_select_diverse_cases_ad_balance_and_priority(self):
        scored = []
        # 2 normals (both_correct), 3 defects (2 flowreg_fixed, 1 both_wrong)
        for i in range(5):
            defective = i >= 2
            outcome = "both_correct" if not defective else ("flowreg_fixed" if i < 4 else "both_wrong")
            scored.append({
                "id": f"id-{i}",
                "source": "mpdd",
                "category": f"cat-{i}",
                "defective": defective,
                "outcome": outcome,
                "baseline": {"correct": outcome == "both_correct", "confidence": 0.45},
                "flowreg": {"correct": outcome != "both_wrong", "confidence": 0.90},
            })
        picked = fd.select_diverse_cases(scored, per_task=4, task_name="Anomaly Detection")
        self.assertEqual(len(picked), 4)
        self.assertTrue(any(not x["defective"] for x in picked))
        self.assertGreaterEqual(sum(x["defective"] for x in picked), 2)
        self.assertEqual(len({x["category"] for x in picked}), 4)

    def test_save_assets_and_render_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "q.png"
            ref = root / "r.png"
            Image.new("RGB", (200, 200), (140, 140, 140)).save(img)
            Image.new("RGB", (200, 200), (150, 150, 150)).save(ref)
            case = {
                "dataset_split": "heldout_val",
                "id": "mpdd:test",
                "source": "mpdd",
                "category": "metal_plate",
                "defective": True,
                "image": str(img),
                "ref": str(ref),
                "task": "Defect Localization",
                "question": "Where is the defect?",
                "options": {"A": "In the center area.", "B": "In the top left area."},
                "gold": "A",
                "bbox_px": [60, 60, 140, 140],
                "zoom_crop": [40, 40, 160, 160],
                "outcome": "flowreg_fixed",
                "baseline": {"pred": "B", "correct": False, "confidence": 0.55, "open_response": "Top left."},
                "flowreg": {"pred": "A", "correct": True, "confidence": 0.92, "transport_norm": 0.412, "open_response": "Center rust patch."},
            }
            assets = fd.save_case_assets(case, root / "assets", "dl_01_metal_plate")
            self.assertIn("ref_img", assets)
            self.assertIn("bbox_img", assets)
            self.assertIn("zoom_img", assets)
            case["assets"] = assets
            report = {
                "meta": {
                    "checkpoint": "/tmp/best",
                    "checkpoint_name": "flow-L4-K24/best",
                    "layer_idx": 4,
                    "num_registers": 24,
                    "ode_steps": 4,
                    "solver": "euler",
                    "generated_at": "2026-12-14 16:00:00",
                },
                "tasks": {
                    "Defect Localization": {
                        "scan_stats": {"scanned": 10, "base_acc": 50.0, "flow_acc": 80.0, "fixed": 3, "regressed": 0},
                        "cases": [case],
                    }
                },
            }
            out_html = root / "demo_gallery.html"
            fd.render_standalone_html(report, out_html)
            html_txt = out_html.read_text(encoding="utf-8")
            self.assertIn("Defect Localization", html_txt)
            self.assertIn("FlowReg Fixed", html_txt)
            self.assertIn("Center rust patch.", html_txt)


if __name__ == "__main__":
    unittest.main()
