"""Public release contract, without external clinical inputs."""
import csv
from pathlib import Path
import unittest

from paired_statistics import attach_release

ROOT = Path(__file__).resolve().parents[1]


def public_rows(path, fields):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != fields:
            raise AssertionError("Unexpected columns in release")
        return list(reader)


class ReleaseTest(unittest.TestCase):
    def test_burden_schema_and_joins(self):
        full = public_rows("full_sampling/full_oof.csv", ["id", "fold", "full_prediction"])
        sampled = public_rows("personalized_sampling/workbook_personalized.csv",
                              ["id", "fold", "reported_prediction", "selected_72"])
        self.assertEqual(len(full), 120)
        self.assertEqual(len(sampled), 120)
        self.assertTrue(all(r["selected_72"].startswith("1") for r in sampled))
        rows = [{"id": r["id"], "fold": r["fold"]} for r in reversed(full)]
        attach_release(rows)
        self.assertEqual(sum(int(r["selected"]) for r in rows), 2982)
        self.assertTrue(all(0 <= float(r["personalized"]) <= 1 for r in rows))
        rows[0]["fold"] = "0"
        with self.assertRaises(ValueError):
            attach_release(rows)
        with self.assertRaises(ValueError):
            attach_release(rows[1:])

    def test_perform_folds_are_separate(self):
        perform = public_rows("snapshot/mimic_perform_af/folds.csv", ["id", "fold"])
        ids = {r["id"] for r in perform}
        self.assertEqual(len(ids), len(perform))
        self.assertEqual(len(ids), 35)
        self.assertTrue(all(x.startswith("MP") for x in ids))
        self.assertEqual([sum(r["fold"] == k for r in perform) for k in "12345"], [7] * 5)
        released = public_rows("full_sampling/full_oof.csv", ["id", "fold", "full_prediction"])
        self.assertTrue(ids.isdisjoint(r["id"] for r in released))


if __name__ == "__main__":
    unittest.main()
