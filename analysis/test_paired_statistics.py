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

    def test_repeated_errors_and_separate_baseline(self):
        text = ("id,label,a,b__rep1,b__rep2,f,k\n"
                "x,.5,.55,.4,.6,.45,2\ny,.5,.55,.6,.4,.45,2\n")
        r = self.analyze(text, "burden", "a", "b", "--hours", "4",
                         "--by-burden", "--egr", "b:f:k")
        self.assertEqual(r["family_size"], 1)
        self.assertEqual(set(r["comparisons"]), {"b"})
        self.assertEqual(r["assignments"], 50000)
        self.assertEqual(r["bootstrap_resamples"], 10000)
        self.assertAlmostEqual(r["results"]["b"]["MAE"], .1)
        self.assertAlmostEqual(r["results"]["b"]["RMSE"], .1)
        self.assertAlmostEqual(r["results"]["b"]["efficiency"]["EGR"], .5)
        self.assertIsNone(r["results"]["b"]["PCC"])

    def test_repeated_agreement_and_variable_counts(self):
        # Repetition columns can be out of order. The two correlations have
        # opposite signs, whereas the per-person mean prediction rises with y.
        text = ("id,reference,full,personalized__rep2,selected__rep1,"
                "personalized__rep1,selected__rep2,mean_count\n"
                "x,0,.125,1,1,0,2,1.5\ny,.5,.625,.5,2,.5,4,3\nz,1,.875,.5,3,1,3,3\n")

        def analyze_counts(name):
            data = self.analyze(text, "burden", "full", "personalized",
                                "--label", "reference", "--hours", "4",
                                "--egr", "personalized:full:" + name)
            self.assertAlmostEqual(data["comparisons"]["personalized"]["difference"], .125)
            return data["results"]["personalized"]

        r = analyze_counts("selected")
        self.assertEqual(r, analyze_counts("mean_count"))
        self.assertAlmostEqual(r["MAE"], .25)
        self.assertAlmostEqual(r["RMSE"], np.sqrt(.625 / 3))
        self.assertAlmostEqual(r["PCC"], (1 - np.sqrt(3) / 2) / 2)
        self.assertAlmostEqual(r["CCC"], 1 / 6)
        self.assertAlmostEqual(r["bias"], 1 / 12)
        np.testing.assert_allclose(r["limits_of_agreement"],
                                   1 / 12 + np.array([-1, 1]) * 1.96 * np.sqrt(7 / 48))
        self.assertAlmostEqual(r["calibration_reference_on_prediction"]["slope"], 3)
        self.assertAlmostEqual(r["calibration_reference_on_prediction"]["intercept"], -1.25)
        e = r["efficiency"]
        self.assertEqual(e["selected_total"], 7.5)
        self.assertEqual(e["count_mean"], 2.5)
        self.assertAlmostEqual(e["count_sd"], np.sqrt(.75))
        self.assertEqual(e["EGR"], .375)

    def test_individual_run_counts_must_be_integers(self):
        for columns in ("a,k", "a__rep1,a__rep2,k__rep1,k__rep2"):
            values = ",0" * len(columns.split(",")) + ",1.5"
            text = f"id,label,f,{columns}\nx,0{values}\ny,1{values}\n"
            with self.subTest(columns=columns), self.assertRaisesRegex(ValueError, "Noninteger"):
                self.analyze(text, "burden", "a", "--egr", "a:f:k")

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
            ("a", ("a", "--release", "--hours", "144")),
            ("personalized__rep1", ("full", "--release")),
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
