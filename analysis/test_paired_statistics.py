"""Small algebraic checks. No clinical files, identifiers or saved study estimates."""
import json
from io import StringIO
from itertools import product
import unittest

import numpy as np

from paired_statistics import (agreement, classification, comparisons, efficiency,
                               error_summary, evaluate, holm, parser, strata, stream)


class FixedSigns:
    def integers(self, low, high, size):
        if (low, high, size) != (0, 2, (4, 2)):
            raise AssertionError("Expected one sign per cluster")
        return np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


class Checks(unittest.TestCase):
    def analyze(self, text, task, *args):
        opts = parser().parse_args([task, "-", *args])
        with StringIO(text, newline="") as source:
            opts.csv = source
            return json.loads(json.dumps(evaluate(opts), allow_nan=False))

    def test_holm(self):
        np.testing.assert_allclose(holm([.03, .01, .025, .8]), [.075, .04, .075, .8])
        np.testing.assert_allclose(holm([.9, .9]), [1, 1])

    def test_cluster_swap_and_ties(self):
        # Three correct segments in the first cluster and one in the second.
        y = np.array([1, 0, 1, 0])
        cluster = np.array([0, 0, 0, 1])
        result, score = classification(y, y, cluster)
        self.assertEqual(result["ACC_pct"], 100)
        np.testing.assert_allclose(score, [75, 25])
        values = {"A": score, "B": np.zeros(2), "C": score}
        tests = comparisons(values, "A", ["B", "C"], FixedSigns(), draws=4)
        self.assertEqual(tests["B"]["extreme"], 2)
        self.assertEqual(tests["B"]["raw_p"], 3 / 5)
        self.assertEqual(tests["C"]["raw_p"], 1)

    def test_fold_macro(self):
        y = np.array([1, 0, 1, 0])
        cluster = np.array([0, 0, 0, 1])
        p = np.array([1, 0, 1, 1])
        macro, score = classification(y, p, cluster, cluster)
        self.assertEqual(macro["ACC_pct"], 50)
        self.assertIsNone(macro["SEN_pct"])
        np.testing.assert_allclose(score, [50, 0])
        self.assertEqual(classification(y, p, cluster)[0]["ACC_pct"], 75)

    def test_accuracy_permutation_ties(self):
        # The three differences in correct counts are +1, -1, +1. Every
        # assignment must be counted, including exact ties at one correct segment.
        class AllSigns:
            def integers(self, low, high, size):
                return np.array(list(product([0, 1], repeat=size[1])))

        # The optional second fold has one more participant with a zero difference.
        for macro in (False, True):
            y = np.ones(19 + int(macro), dtype=int)
            cluster = np.array([0] * 17 + [1, 2] + ([3] if macro else []))
            folds = (cluster == 3) if macro else None
            a, b = y.copy(), y.copy()
            a[[0, 18]], b[17] = 0, 0
            scores = {k: classification(y, p, cluster, folds, integer_pooled=True)[1]
                      for k, p in (("a", a), ("b", b))}
            draws = 16 if macro else 8
            test = comparisons(scores, "a", ["b"], AllSigns(), draws=draws,
                               scale=1 if macro else 100 / 19)["b"]
            self.assertEqual(test["extreme"], draws)
            self.assertAlmostEqual(test["difference"], (50 if macro else 100) / 19)

    def test_paired_bootstrap(self):
        # Every resample must preserve the scale factor across both output columns.
        x = np.array([.1, .3, .4])
        errors = {"a": (x, x**2), "b": (2*x, 4*x**2)}
        r = error_summary(errors, stream(202, 0))
        self.assertEqual(r, error_summary(errors, stream(202, 0)))
        for key in ("MAE_CI", "RMSE_CI"):
            np.testing.assert_allclose(r["b"][key], 2*np.array(r["a"][key]))

    def test_limits_calibration_and_variance(self):
        pred = np.array([0., .1, .2])
        y = 2*pred + .1
        r = agreement(y, pred)
        self.assertAlmostEqual(r["bias"], -.2)
        np.testing.assert_allclose(r["limits_of_agreement"], [-.396, -.004])
        self.assertAlmostEqual(r["calibration_reference_on_prediction"]["slope"], 2.)
        self.assertAlmostEqual(r["calibration_reference_on_prediction"]["intercept"], .1)
        self.assertAlmostEqual(r["scatter_prediction_on_reference"]["slope"], .5)
        self.assertAlmostEqual(r["PCC"], 1.)
        self.assertAlmostEqual(r["CCC"], 4/11)
        self.assertIsNone(agreement(y, np.full(3, .1))["PCC"])

    def test_burden_cutoffs_and_efficiency(self):
        groups = strata(np.array([0., .05, .20, .21]))
        self.assertEqual([int(v.sum()) for v in groups.values()], [1, 2, 1])
        before = np.array([.1, .2])
        after = np.array([.15, .225])
        count = np.array([2, 2])
        self.assertAlmostEqual(efficiency(before, after, count, 4)["EGR"], 2.)
        self.assertIsNone(efficiency(before, before, count, 4)["EGR"])
        self.assertIsNone(efficiency(before*0, after, count, 4)["EGR"])

    @staticmethod
    def random_input(repetitions=100, count="2"):
        # Odd and even runs have opposite correlations. Shuffle column order.
        numbers = list(range(repetitions, 0, -1))
        header = "id,label,full,personalized,fixed" + "".join(
            f",random__rep{i},k__rep{i}" for i in numbers)
        rows = [header]
        for label, odd, even in [("x,0,.125,.2,2", 0, 1),
                                 ("y,.5,.625,.7,2", .5, .5),
                                 ("z,1,.875,.8,2", 1, .5)]:
            rows.append(label + "".join(f",{odd if i % 2 else even},{count}" for i in numbers))
        return "\n".join(rows) + "\n"

    def test_random_errors_and_separate_baseline(self):
        text = self.random_input()

        def report(count):
            return self.analyze(text, "burden", "personalized", "random", "--hours", "4",
                                "--egr", "personalized:full:fixed",
                                "--egr", "random:full:" + count, "--matched-budget", "6")

        data = report("k")
        self.assertEqual(data, report("fixed"))
        self.assertEqual(data["family_size"], 1)
        self.assertEqual(set(data["comparisons"]), {"random"})
        self.assertAlmostEqual(data["comparisons"]["random"]["difference"], .05)
        self.assertEqual(data["assignments"], 50000)
        self.assertEqual(data["bootstrap_resamples"], 10000)
        self.assertEqual(data["results"]["personalized"]["repetitions"], 1)
        self.assertIn("limits_of_agreement", data["results"]["personalized"])
        r = data["results"]["random"]
        self.assertEqual(r["repetitions"], 100)
        self.assertAlmostEqual(r["MAE"], .25)
        self.assertAlmostEqual(r["RMSE"], np.sqrt(.625 / 3))
        self.assertAlmostEqual(r["PCC"], (1 - np.sqrt(3) / 2) / 2)
        self.assertAlmostEqual(r["CCC"], 1 / 6)
        self.assertNotIn("bias", r)
        self.assertNotIn("calibration_reference_on_prediction", r)
        e = r["efficiency"]
        self.assertEqual(e["selected_total"], 6)
        self.assertEqual(e["count_sd"], 0)
        self.assertEqual(e["EGR"], .5)

    def test_random_protocol_and_single_run_policy(self):
        with self.assertRaisesRegex(ValueError, "one prediction"):
            self.analyze("id,label,personalized__rep1,personalized__rep2\n"
                         "a,.1,.2,.2\nb,.3,.5,.4\n", "burden", "personalized")
        with self.assertRaisesRegex(ValueError, "100 random"):
            self.analyze(self.random_input(99), "burden", "random")
        text = self.random_input().replace(",1,2,", ",1,3,", 1)
        with self.assertRaisesRegex(ValueError, "fixed per-participant"):
            self.analyze(text, "burden", "random", "--egr", "random:full:k")
        with self.assertRaisesRegex(ValueError, "Noninteger"):
            self.analyze(self.random_input(count="1.5"), "burden", "random",
                         "--egr", "random:full:k")
        with self.assertRaisesRegex(ValueError, "differs from the matched budget"):
            self.analyze(self.random_input(), "burden", "random", "--egr", "random:full:k",
                         "--matched-budget", "7")
        with self.assertRaisesRegex(ValueError, "mapping per model"):
            self.analyze(self.random_input(), "burden", "random", "--matched-budget", "6")

    def test_hatch_and_burden_strata_use_matched_baselines(self):
        text = ("id,label,hatch,f,p,selected\n"
                "a,0,0,.1,.15,2\nb,.05,2,.15,.2,2\nc,.20,3,.4,.45,2\n"
                "d,.25,4,.45,.50,2\ne,.50,5,.8,.85,2\nf,.49,6,.79,.84,2\n")
        data = self.analyze(text, "burden", "p", "--hours", "4", "--by-burden",
                            "--by-hatch", "--egr", "p:f:selected")
        self.assertEqual([g["participants"] for g in data["strata"].values()], [1, 2, 3])
        self.assertIsNone(data["strata"]["low"]["results"]["p"]["efficiency"]["count_sd"])
        self.assertIsNone(data["strata"]["low"]["results"]["p"]["MAE_CI"])
        for label, expected in zip(("0-2", "3-4", "5-6"), [1, 2, 3]):
            group = data["hatch_strata"][label]
            self.assertEqual(group["participants"], 2)
            self.assertAlmostEqual(group["results"]["p"]["efficiency"]["EGR"], expected)
        with self.assertRaisesRegex(ValueError, "HATCH score 7"):
            self.analyze(text.replace("49,6,", "49,7,"), "burden", "p", "--by-hatch")

    def test_mask_and_hourly_counts(self):
        a, b = "1" + "0" * 71, "10" * 36
        text = f"id,label,f,p,selected_72,n\na,.1,.2,.3,{a},1\nb,.3,.4,.5,{b},36\n"

        def run(data, field):
            return self.analyze(data, "burden", "p", "--egr", "p:f:" + field)

        data = run(text, "selected_72")
        self.assertEqual(data, run(text, "n"))
        self.assertEqual(data["results"]["p"]["efficiency"]["selected_total"], 37)
        for mask in ["0" * 72, "1" * 71, "1" * 71 + "2"]:
            with self.assertRaisesRegex(ValueError, "72 binary digits"):
                run(text.replace(a, mask), "selected_72")
        for count in ["0", "1.5", "73"]:
            with self.assertRaises(ValueError):
                run(text.replace(",36\n", "," + count + "\n"), "n")

    def test_reject_misaligned_columns(self):
        egr = ("a", "--egr", "a:f:k")
        for columns, args in [
            ("a__rep1,a__rep2", ("a", "--label", "a__rep1")),
            ("a__rep1,a__rep2", ("a", "a__rep2")),
            ("a__rep1,a__rep2", ("a", "--egr", "a:f:a__rep1")),
            ("a__rep1,a__rep3", ("a",)),
            ("a__rep1,a__rep2,k__rep1,k__rep3", egr),
            ("a__rep1,a__rep2,k__rep1,k__rep2,k__rep3", egr),
            ("a__rep1,a__rep2,k__rep1,k__rep2,k", egr),
            ("a,k__rep1,k__rep2", egr),
            ("a", ("a", "--archive-dir", "archive", "--hours", "144")),
            ("personalized__rep1", ("full", "--archive-dir", "archive")),
        ]:
            values = ",0" * len(columns.split(","))
            text = f"id,label,f,{columns}\nx,0,1{values}\ny,1,0{values}\n"
            with self.subTest(columns=columns, args=args), self.assertRaises(ValueError):
                self.analyze(text, "burden", *args)

    def test_reject_invalid_input(self):
        for csv, task in [
            ("id,label,a\nx,NaN,0\ny,0,1\n", "burden"),
            ("id,label,a\nx,.5,.3\nx,.5,.4\ny,0,0\n", "burden"),
            ("id,label,a,segment,fold\nx,0,1,1,1\nx,1,1,2,2\ny,0,0,1,2\n", "snapshot"),
            ("id,label,a,segment\nx,1,0,1\nx,1,1,1\ny,0,1,1\n", "snapshot"),
            ("id,label,a,segment\nx,0,.2,1\ny,1,0,1\n", "snapshot"),
        ]:
            with self.subTest(task=task), self.assertRaises(ValueError):
                self.analyze(csv, task, "a")


if __name__ == "__main__":
    unittest.main()
