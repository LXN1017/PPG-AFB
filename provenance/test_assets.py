import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from personalized_sampling.burden_architecture import cfg
from personalized_sampling.export_weights import load_pair
from personalized_sampling.train_burden import Cohort
from provenance import FEATURES, SOURCE, feature_metadata
from snapshot import snapshot as fcn


class ProvenanceTests(unittest.TestCase):
    def test_source_and_seed_are_required(self):
        for record in ({"feature_source": "unknown"}, {"feature_source": SOURCE},
                       {"feature_source": SOURCE, "profile_seed": True}):
            with self.assertRaises(ValueError):
                feature_metadata(record)
        self.assertEqual(feature_metadata({}), {"feature_source": "provided", "profile_seed": None})

    def test_fcn(self):
        root = Path(__file__).resolve().parent / "fcn_test"
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["signal_source"], "software-defined signals")
        table = root / "folds.csv"
        self.assertEqual(table.read_text(encoding="utf-8").splitlines()[0], "id,fold")
        assignments = fcn.read_assignments(table, unique=True)
        self.assertEqual(len(assignments), 149)
        for key in assignments:
            self.assertRegex(key, r"^[0-9A-F]{14}$")
        digest = fcn.fold_digest(assignments)
        self.assertEqual(manifest["folds_sha256"], digest)
        hashes = manifest["checkpoints_sha256"]
        self.assertEqual(set(hashes), {f"fold_{k}.pt" for k in range(1, 6)})
        for k in range(1, 6):
            path = root / f"fold_{k}.pt"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), hashes[path.name])
            ck = fcn.load_checkpoint(path, k)
            self.assertEqual(ck["folds_sha256"], digest)
            self.assertEqual(ck["seed"], 41 + k)
            model = fcn.network()
            model.load_state_dict(ck["state"])
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_saved_features_follow_id_order(self):
        self.assertEqual(tuple(cfg["clinical_features"]), FEATURES)
        # Equal totals can correspond to different saved indicators.
        data = dict(ids=["b", "a", "e", "d", "c"], x=[[0]*72]*5, y=[0.1]*5,
                    fold=[2, 1, 5, 4, 3], hatch=[1, 1, 2, 2, 1],
                    clinical_features=[[0,1,0,0,0], [1,0,0,0,0], [0,0,0,0,1],
                                       [0,0,0,1,0], [0,0,1,0,0]],
                    clinical_feature_names=list(FEATURES), feature_source=SOURCE, profile_seed=42)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "saved.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            cohort = Cohort(path)
            self.assertEqual(cohort.c.tolist(), torch.eye(5).tolist())
            self.assertEqual(cohort.folds.tolist(), [1, 2, 3, 4, 5])
            self.assertEqual(cohort.feature_metadata, feature_metadata(data))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), data)

    def test_missing_or_misaligned_features(self):
        data = dict(ids=["a","b","c","d","e"], x=[[0]*72]*5, y=[0.1]*5,
                    fold=[1,2,3,4,5], hatch=[0,1,2,3,4])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires five"):
                Cohort(path)
            profiles = dict(data, clinical_features=[[0,0,0,0,0], [1,0,0,0,0],
                                                     [0,0,0,1,0], [0,1,0,0,1],
                                                     [0,0,0,1,1]])
            path.write_text(json.dumps(profiles), encoding="utf-8")
            cohort = Cohort(path)
            self.assertEqual(cohort.c.shape, (5, 5))
            self.assertEqual(cohort.hatch.tolist(), data["hatch"])
            for invalid in (dict(profiles, hatch=[0]*5),
                            dict(profiles, clinical_features=[[0,0,0,0,2]]*5),
                            dict(profiles, clinical_features=profiles["clinical_features"][:-1]),
                            dict(profiles, clinical_feature_names=list(reversed(FEATURES)))):
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    Cohort(path)

    def test_fig9_replay_weights(self):
        from personalized_sampling.fig9_replay import (
            DEFAULT_WEIGHTS, independent_stream, load_replay, replay,
        )
        model, meta = load_replay()
        self.assertEqual(meta["purpose"], "post_hoc_worksheet_replay_only")
        self.assertNotIn("model", meta)
        with self.assertRaisesRegex(ValueError, "model and policy"):
            load_pair(DEFAULT_WEIGHTS)
        with self.assertRaisesRegex(ValueError, "post-hoc replay"):
            load_replay(Path(__file__).resolve().parent / "archive/hatch_test/fold_1.pt")
        x = (torch.arange(144).reshape(2, 72) % 3 == 0).float()
        prior = torch.tensor([0.01, 0.75])
        mask, probabilities, _, _ = replay(model, x, prior)
        self.assertTrue(mask[:, 0].all())
        self.assertTrue(torch.equal(mask.bool(), probabilities >= 0.5))
        changed = replay(model, torch.where(mask.bool(), x, 1 - x), prior)
        self.assertTrue(torch.equal(probabilities, changed[1]))
        other = independent_stream(x.numpy(), prior.double().numpy(), model.bias.item(),
                                   torch.nn.functional.softplus(model.raw).tolist(),
                                   model.gamma, model.threshold)
        self.assertTrue(torch.equal(mask.bool(), torch.as_tensor(other)))

    def test_fig9_workbook_separate_from_predictions(self):
        from personalized_sampling.check_workbook import check
        with self.assertRaisesRegex(ValueError, "separate modes"):
            check(archive=Path("."), workbook=Path("workbook.xlsx"))

    def test_exported_five_feature_models(self):
        weights = Path(__file__).resolve().parent / "archive" / "hatch_test"
        x = torch.zeros(2, 72, dtype=torch.long)
        c = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 0, 1, 0]])
        with torch.inference_mode():
            for fold in range(1, 6):
                path = weights / f"fold_{fold}.pt"
                payload = torch.load(path, map_location="cpu", weights_only=True)
                self.assertEqual(payload["feature_source"], SOURCE)
                self.assertEqual(payload["clinical_feature_names"], list(FEATURES))
                self.assertEqual(payload["profile_seed"], 42)
                self.assertEqual(payload["test_fold"], fold)
                self.assertEqual(payload["seed"], 1041 + fold)
                model, policy = load_pair(path)
                self.assertEqual(policy.w_prior.shape, (5,))
                mask, _, activity, _ = policy.hard(x, c)
                torch.testing.assert_close(activity[:, 0],
                                           torch.sigmoid(policy.prior_bias + c.float() @ policy.w_prior))
                self.assertTrue((mask[:, 0] == 1).all())
                self.assertTrue(torch.isfinite(model(x, mask)).all())
