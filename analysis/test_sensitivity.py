"""Unit checks for label perturbations and held-out sampling-policy replay."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

if __package__:
    from . import sensitivity as study
else:
    import sensitivity as study
from personalized_sampling.train_burden import make_model, make_policy, cfg


class TestSensitivity(unittest.TestCase):
    def test_edges_deduplicate_and_never_cross_participants(self):
        x = np.array([[0, 1, 0, 0], [1, 1, 1, 1]])
        self.assertEqual(study.eligible_positions(x, True).tolist(), [0, 1, 2])
        self.assertEqual(study.eligible_positions(x, False).tolist(), list(range(8)))
        with self.assertRaises(ValueError):
            study.draws(x, np.arange(3), (2, 0), np.random.default_rng(0), 1)

    def test_matched_counts_and_eligible_only(self):
        ecg = np.tile([0, 1, 1, 1, 1, 0], (120, 12))
        for near in [False, True]:
            candidates = study.eligible_positions(ecg, near)
            changed = study.draws(ecg, candidates, (86, 80), np.random.default_rng(1), 3)
            for labels in changed.numpy():
                self.assertEqual(((ecg == 1) & (labels == 0)).sum(), 86)
                self.assertEqual(((ecg == 0) & (labels == 1)).sum(), 80)
                self.assertTrue(np.isin(np.flatnonzero(labels != ecg), candidates).all())

    def test_masks_recomputed_and_errors_pooled_across_unequal_folds(self):
        class Policy:
            def hard(self, seq, clinical):
                mask = torch.ones_like(seq)
                mask[:, 1:] = seq[:, :-1]
                return (mask,)

        def model(seq, mask):
            return mask[:, 1].double()

        x = torch.zeros((3, 72), dtype=torch.long)
        data = SimpleNamespace(x=x, c=torch.zeros(3, 5), y=torch.zeros(3))
        inputs = x.repeat(2, 1, 1)
        inputs[1, 0, 0] = 1
        folds = [(torch.tensor(ids), model, Policy()) for ids in ([1], [0, 2])]
        np.testing.assert_allclose(study.repetition_mae(data, folds, inputs), [0, 1/3])

    def test_rates_use_all_candidate_hours(self):
        class Policy:
            def hard(self, seq, clinical):
                return (torch.ones_like(seq),)

        x = torch.tensor([[0]*36 + [1]*36]*120)
        data = SimpleNamespace(x=x, c=torch.zeros(120, 5), y=torch.full((120,), .5))
        folds = [(torch.arange(120), lambda seq, mask: seq.double().mean(1), Policy())]
        opts = argparse.Namespace(seed=1, rates=[0, 1], repetitions=3, matched_repetitions=4, batch_size=2)
        report = study.evaluate(data, folds, opts)
        near = report["transition_adjacent"]
        self.assertEqual(near["eligible_positions"], 240)
        self.assertEqual(near["curve"][0]["mean_mae"], 0)
        self.assertEqual(near["curve"][1]["flips"], 86)
        self.assertAlmostEqual(near["curve"][1]["error_pct"], 100*86/8640)
        self.assertEqual(near["fcn_matched"]["flips"], 166)
        self.assertEqual(near["fcn_matched"]["repetitions"], 4)
        self.assertEqual(near["curve"][0]["percentiles_2_5_97_5"], [0., 0.])
        opts.batch_size = 1
        self.assertEqual(report, study.evaluate(data, folds, opts))
        opts.rates = [10]
        with self.assertRaises(ValueError):
            study.evaluate(data, folds, opts)

    def test_checkpoint_compatibility_and_rejection(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "cohort.json"
            path.write_text(json.dumps(dict(ids=list(range(5)), fold=[1, 2, 3, 4, 5],
                                             x=[[0]*72]*5, clinical_features=[[0]*5]*5,
                                             y=[0.1]*5)))
            data = study.Cohort(path)
            with self.assertRaises(FileNotFoundError):
                study.load_folds(data, root)
            state = dict(strategy="personalized", split_hash=data.split_hash,
                         model=make_model("personalized").state_dict(),
                         policy=make_policy("personalized").state_dict(), alpha=1.,
                         **{k: cfg[k] for k in ["gamma", "threshold", "sampling_cost"]})
            for k in range(1, 6):
                folder = root / f"fold_{k}"
                folder.mkdir()
                torch.save(dict(**state, test_fold=k), folder / "personalized.pt")
            folds = study.load_folds(data, root)
            self.assertTrue(all(not m.training and not p.training for _, m, p in folds))
            self.assertTrue(np.isfinite(study.repetition_mae(data, folds, data.x.unsqueeze(0))).all())
            data.split_hash = "different"
            with self.assertRaisesRegex(ValueError, "mismatch"):
                study.load_folds(data, root)


if __name__ == "__main__":
    unittest.main()
