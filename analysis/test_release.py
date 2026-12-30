"""Cross-check manuscript tables, aggregate workbook statistics and display masks."""
import csv
import json
import unittest
from io import StringIO

import numpy as np

from compare_burden import table, compare
from fig9_workbook import MASK, RESULT, transitions, validate_history
from paired_statistics import rates, measurement_counts
from verify_burden_files import verify


def report():
    return json.loads(RESULT.read_text(encoding="utf-8"))


class ReleaseTest(unittest.TestCase):
    def test_burden_workbook_files(self):
        result = verify()
        self.assertEqual(result["rows"], 120)
        self.assertEqual(result["fold_sizes"], {str(k): 24 for k in range(1, 6)})
        self.assertFalse(result["reference_check"])

    def test_fig9_masks(self):
        with MASK.open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        self.assertEqual(set(records[0]), {"display_row", "selected_72"})
        self.assertEqual([str(i) for i in range(1, 121)], [r["display_row"] for r in records])
        n = measurement_counts(records, "selected_72", 1, 72)
        r = report()
        self.assertEqual(n.sum(), r["selected"])
        self.assertEqual(72*len(n), r["candidate"])
        self.assertEqual(round(100*(1-n.mean()/72), 2), r["reduction_pct"])
        self.assertEqual(f"{n.mean():.2f} ± {n.std(ddof=1):.2f}", table("VII")[1]["snapshots"])
        self.assertEqual(round(r["captured"] * 100 / r["ecg_positive"], 1), r["captured_pct"])

    def test_snapshot_tables(self):
        for r in table("II"):
            counts = {k: int(r[k.lower()]) for k in ("TP","FN","FP","TN")}
            self.assertEqual(str(counts["TP"]+counts["FN"]) + "/" + str(counts["FP"]+counts["TN"]),
                             table("III")[0]["segments_af_nsr"])
            for k,v in rates(counts).items():
                self.assertEqual(f"{v:.2f}", r[k.lower()])
        for r in table("III"):
            # Only check whether integer counts consistent with the rounded rates exist.
            a, b = map(int, r["segments_af_nsr"].split("/"))
            tp, tn = round(a*float(r["sen_pct"])/100), round(b*float(r["spe_pct"])/100)
            for k,v in rates(dict(TP=tp, FN=a-tp, FP=b-tn, TN=tn)).items():
                self.assertEqual(f"{v:.2f}", r[k.lower()])
        iv = table("IV")
        with (MASK.parents[1] / "snapshot" / "table_iv_wristband.csv").open(encoding="utf-8-sig") as f:
            wrist = next(csv.DictReader(f))
        wf = {k.upper(): v for k, v in report()["fcn"].items()}
        for source, row in ((wf, iv[1]), (wrist, iv[3])):
            for k,v in rates({k:int(source[k]) for k in ("TP","FN","FP","TN")}).items():
                if k.lower() in row:
                    self.assertEqual(f"{v:.2f}", row[k.lower()])
        for key in ("acc_pct", "sen_pct", "spe_pct"):
            self.assertEqual(table("III")[0][key], table("II")[-1][key])
            self.assertEqual(iv[0][key], table("III")[0][key])

    def test_burden_tables(self):
        v, vi, vii, viii = (table(k) for k in ("V", "VI", "VII", "VIII"))
        self.assertEqual(sum(int(r["n"]) for r in vi[:-1]), int(vi[-1]["n"]))
        for col in ("conventional_mae_ci95", "weighted_mae_ci95"):
            value = sum(float(r[col].split()[0])*int(r["n"]) for r in vi[:-1])/int(vi[-1]["n"])
            self.assertAlmostEqual(value, float(vi[-1][col]), delta=1e-4)
        self.assertEqual(v[-1]["mae_ci95"].split()[0], vi[-1]["weighted_mae_ci95"])
        for col in ("mae_ci95", "rmse_ci95", "pcc"):
            self.assertEqual(v[-1][col], vii[0][col])
        for col in ("mae_ci95", "rmse_ci95", "pcc", "snapshots", "egr"):
            self.assertEqual(vii[1][col], viii[0][col])

    def test_differences_reported_without_replacing_predictions(self):
        data = "id,fold,reference,full,personalized,selected\n" + "".join(
            f"t{i},{i%5+1},{i/120},{i/120},{(i+1)/120},12\n" for i in range(120))
        comparisons = compare(StringIO(data))
        self.assertIn(("full", "MAE", "0.0000", "0.0348", False), comparisons)
        self.assertIn(("personalized", "total_measurements", "1440", "2982", False), comparisons)

    def test_reversal_ends_transition_coverage(self):
        ref = np.array([[0,0,0,1,0,1,1]])
        m = np.array([[1,0,0,0,0,1,1]])
        stat = transitions(ref, m, 1)
        self.assertEqual(stat["events"], 1)
        self.assertEqual(stat["by_hour_0_to_3"], [0,0,0,0])
        self.assertEqual((stat["before_pct"], stat["after_pct"]), (33.3,66.7))

    def test_skipped_predictions_do_not_change_history(self):
        validate_history(np.array([[0,1,0]]), np.array([[1,0,0]]), np.array([[.4,.2,.2]]),
                         np.array([[0,1,2]]), np.array([.4]), .02)
        with self.assertRaises(ValueError):
            validate_history(np.array([[0,1,0]]), np.array([[1,0,0]]), np.array([[.4,.2,.5]]),
                             np.array([[0,1,2]]), np.array([.4]), .02)


if __name__ == "__main__":
    unittest.main()
