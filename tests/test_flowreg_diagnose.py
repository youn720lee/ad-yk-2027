"""CPU unit tests for flowreg_diagnose_mmad.py."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import flowreg_diagnose_mmad as diag


def _make_db(path, rows):
    con = sqlite3.connect(str(path))
    con.execute(
        "CREATE TABLE answers (image TEXT, idx INTEGER, ref TEXT, task TEXT, gold TEXT, pred TEXT, raw TEXT)"
    )
    con.executemany("INSERT INTO answers VALUES (?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


class FlowRegDiagnoseTests(unittest.TestCase):
    def test_matrix_bootstrap_and_forensics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks_raw = [
                "Anomaly Detection", "Defect Analysis", "Defect Classification",
                "Defect Description", "Defect Localization", "Object Structure", "Object Classification",
            ]
            sources = ["GoodsAD", "DS-MVTec", "MVTec-LOCO", "VisA"]
            base_rows, flow_rows = [], []
            mmad_data = {}
            for s in sources:
                for kind in ("good", "defect"):
                    img = f"{s}/cat1/test/{kind}/001.png"
                    conv = []
                    for idx, t in enumerate(tasks_raw):
                        gold = "A"
                        b_pred = "A" if (t == "Defect Classification" or kind == "good") else "B"
                        f_pred = "B" if t == "Defect Classification" else "A"
                        base_rows.append((img, idx, "ref.png", t, gold, b_pred, b_pred))
                        flow_rows.append((img, idx, "ref.png", t, gold, f_pred, f_pred))
                        conv.append({
                            "type": t,
                            "Question": f"Question about {t}?",
                            "Options": {"A": "Logical mismatch", "B": "Surface scratch"},
                            "Answer": gold,
                        })
                    mmad_data[img] = {"conversation": conv}

            b_db = root / "base.sqlite"
            f_db = root / "flow.sqlite"
            _make_db(b_db, base_rows)
            _make_db(f_db, flow_rows)

            rb = diag.load_answers(b_db)
            rf = diag.load_answers(f_db)
            mb = diag.compute_mmad_matrix(rb)
            mf = diag.compute_mmad_matrix(rf)
            self.assertAlmostEqual(mb["Average"]["Defect Classification"], 100.0)
            self.assertAlmostEqual(mf["Average"]["Defect Classification"], 0.0)
            self.assertGreater(mf["Average"]["Average"], mb["Average"]["Average"])

            t_ci, s_ci = diag.bootstrap_paired_ci(rf, rb, n_boot=200, seed=7)
            self.assertIn("Average", t_ci)
            self.assertEqual(set(s_ci.keys()), set(diag.SOURCES))
            p = diag.mcnemar_exact_p(10, 0)
            self.assertLess(p, 0.01)

            # Verify partial live check works on an incomplete subset (1 source only)
            sub_f = {k: v for k, v in rf.items() if v["source"] == "MVTec-AD"}
            sub_b = {k: rb[k] for k in sub_f}
            diag.print_partial_block("FlowReg", sub_f, "Baseline", sub_b, total_expected=len(rb))
            diag.print_ad_balance(sub_f, sub_b)


if __name__ == "__main__":
    unittest.main()
