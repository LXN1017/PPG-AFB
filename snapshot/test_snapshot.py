"""Run with python -m unittest discover -s snapshot -v."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import snapshot as fcn
    from .prv_features import FEATURES, extract
else:
    import snapshot as fcn
    from prv_features import FEATURES, extract


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        torch.set_num_threads(1)

    @staticmethod
    def build_test_inputs():
        rows = [{"id": f"id{i}", "segment": str(h)} for i in range(10) for h in [1, 2]]
        x = torch.arange(len(rows) * len(FEATURES), dtype=torch.float32).reshape(len(rows), -1)
        x[0, FEATURES.index("SampEn")] = float("nan")
        labels = torch.tensor([i % 2 for i in range(len(x))], dtype=torch.float32)
        return rows, x, labels

    def test_source_split(self):
        ids = [f"p{i}" for i in range(149)]
        roles = fcn.source_split(ids)
        self.assertEqual(roles, fcn.source_split(list(reversed(ids)) + ids))
        self.assertEqual(list(roles.values()).count("validation"), 30)
        file = self.path / "split.csv"
        file.write_text("id,partition\na,train\na,validation\n")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            fcn.source_split(["a"], file)

    def test_cross_source_only(self):
        rows, x, labels = self.build_test_inputs()
        roles = fcn.source_split([r["id"] for r in rows])
        tr = torch.tensor([roles[r["id"]] == "train" for r in rows])
        x[~tr] += 3000
        fcn.train_cross(rows, x, labels, self.path, roles)
        self.assertEqual(len(list(self.path.glob("*.pt"))), 1)
        ck = fcn.load_checkpoint(self.path / "source.pt", None)
        for key, expected in zip(["median", "mean", "scale"], fcn.fold_transform(x[tr])):
            torch.testing.assert_close(ck[key], expected)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            fcn.predict_cross(rows, x, self.path)
        target = [{"id": "other", "segment": "1", "label": "0"}]
        prob = fcn.predict_cross(target, x[:1], self.path)
        target[0]["label"] = "1"
        np.testing.assert_array_equal(prob, fcn.predict_cross(target, x[:1], self.path))
        with self.assertRaisesRegex(ValueError, "fold"):
            fcn.load_checkpoint(self.path / "source.pt", 1)

    def test_oof_replay_uses_five_held_out_folds(self):
        rows, x, labels = self.build_test_inputs()
        assignments = {f"id{i}": str(1 + i % 5) for i in range(10)}
        folds = torch.tensor([int(assignments[r["id"]]) for r in rows])
        prob = fcn.train(x, labels, folds, self.path, assignments)
        np.testing.assert_array_equal(prob, fcn.replay(x, folds, assignments, self.path))
        ck = fcn.load_checkpoint(self.path / "fold_1.pt", 1)
        torch.testing.assert_close(ck["mean"], fcn.fold_transform(x[folds > 2])[1])
        self.assertEqual(ck["seed"], 42)
        with self.assertRaisesRegex(ValueError, "single"):
            fcn.load_checkpoint(self.path / "fold_1.pt", None)

    def test_hourly_order_and_threshold(self):
        rows = [{"id": "target", "segment": str(h)} for h in range(72, 0, -1)]
        probs = [.499] * 71 + [.5]
        self.assertEqual(fcn.hourly_sequences(rows, probs)["target"], "1" + "0"*71)
        with self.assertRaisesRegex(ValueError, "72"):
            fcn.hourly_sequences(rows[:-1], probs[:-1])
        with self.assertRaisesRegex(ValueError, "one measurement"):
            fcn.hourly_sequences(rows + rows[:1], probs + probs[:1])

    def test_prv_preserves_gaps_and_vlf_is_optional(self):
        indices = [1, 2, 3, 5, 6, 7]
        ppis = [700, 750, 800, 500, 540, 610]
        times = [1, 1.75, 2.55, 4, 4.54, 5.15]
        basic = extract(times, ppis, indices)
        extra = extract(times, ppis, indices, with_vlf=True)
        self.assertEqual(len(basic), 11)
        self.assertEqual(len(extra), 12)
        np.testing.assert_allclose(basic, extra[:-1], equal_nan=True)
        self.assertAlmostEqual(basic[FEATURES.index("pNN50")], 1/4)
        self.assertAlmostEqual(basic[0], np.sqrt((50**2 + 50**2 + 40**2 + 70**2)/4))
        self.assertTrue(np.isnan(basic[FEATURES.index("SampEn")]))

    def test_feature_removal_keeps_checkpoint_order(self):
        rows, x, labels = self.build_test_inputs()
        reduced = FEATURES[:-1]
        tr = torch.arange(len(rows)) < 16
        path = self.path / "reduced.pt"
        fcn.fit(x[:, :-1], labels, tr, ~tr, path, 42, reduced, fold=1)
        ck = fcn.load_checkpoint(path, 1, reduced)
        self.assertEqual(ck["state"]["0.weight"].shape, (64, 10))
        with self.assertRaisesRegex(ValueError, "feature order"):
            fcn.load_checkpoint(path, 1, FEATURES[1:])


if __name__ == "__main__":
    unittest.main()
