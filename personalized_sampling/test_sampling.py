"""Unit checks for the sampling equations, replay and fixed budgets."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

if __package__:
    from . import check_workbook
    from .export_weights import load_pair
    from .budgets import hourly_quotas, nonadaptive_mask, participant_budgets
    from .burden_architecture import Burden, Policy, cfg
    from .train_burden import loss_weights, load_full, make_model, restore
else:
    import check_workbook
    from export_weights import load_pair
    from budgets import hourly_quotas, nonadaptive_mask, participant_budgets
    from burden_architecture import Burden, Policy, cfg
    from train_burden import loss_weights, load_full, make_model, restore


def rng(seed=17):
    return torch.Generator().manual_seed(seed)


class SamplingTests(unittest.TestCase):
    def test_five_features_distinguish_equal_scores(self):
        x = torch.zeros(2, 72)
        policy = Policy()
        c = torch.tensor([[1., 0., 0., 0., 0.], [0., 1., 0., 0., 0.]])
        with torch.no_grad():
            policy.w_prior.copy_(torch.tensor([-1., 1., 0., 0., 0.]))
        activity = policy.hard(x, c)[2]
        torch.testing.assert_close(activity[:, 0], torch.sigmoid(torch.tensor([-1., 1.])))
        for bad in (torch.ones(2), torch.ones(2, 1), torch.full((2, 5), .5)):
            with self.assertRaisesRegex(ValueError, "five binary"):
                policy.hard(x, bad)

    def test_equations_7_and_8(self):
        policy = Policy(gamma=0.5)
        with torch.no_grad():
            policy.w_prior[0] = math.log(3)  # mu = 3/4
            policy.bias.fill_(-0.4)
            policy.raw.copy_(torch.tensor([1.2, 3.6]).expm1().log())
        x = torch.zeros(1, 72, dtype=torch.long)
        x[0, 0] = 1
        c = torch.tensor([[1, 0, 0, 0, 0]])

        def probability(activity, gap):
            return 1 / (1 + math.exp(-(-0.4 + 1.2 * activity + 3.6 * gap / 72)))

        p2 = probability((0.75 + 1) / 2, 1)
        mask, hard, _, _ = policy.hard(x, c, rng=rng())
        for p, r2 in [(policy(x, c), p2), (hard, mask[0, 1].item())]:
            h3 = 0.5 / (0.5 + r2)
            p3 = probability((0.75 + (1 + r2) * h3) / (2 + r2), 2 - r2)
            torch.testing.assert_close(p[0, :3], torch.tensor([1., p2, p3]))

    def test_fixed_threshold_and_causality(self):
        policy = Policy()
        x = (torch.arange(72) % 2).repeat(32, 1)
        c = torch.zeros(32, 5)

        def replay(values):
            return policy.hard(values, c, rng=rng())

        trace = replay(x)
        mask, p = trace[:2]
        self.assertTrue((mask[:, 0] == 1).all())
        self.assertEqual(p[:, 1].unique().numel(), 1)
        self.assertTrue(torch.equal(mask, (p >= .5).float()))
        self.assertGreater((mask == 0).sum(), 0)
        for other in (policy.hard(x, c, rng=rng(99)), replay(torch.where(mask.bool(), x, 1 - x))):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(trace, other)))
        changed = x.clone()
        changed[:, 12:] = 1 - changed[:, 12:]
        for a, b in zip(trace, replay(changed)):
            self.assertTrue(torch.equal(a[:, :13], b[:, :13]))

    def test_exact_threshold_and_mandatory_first_hour(self):
        policy = Policy()
        self.assertEqual((policy.gamma, policy.threshold, cfg["sampling_cost"]), (.02, .5, .1))
        x = torch.zeros(1, 72, dtype=torch.long)
        c = torch.zeros(1, 5)
        with torch.no_grad():
            policy.bias.fill_(-10.)
            mask, _, _, _ = policy.hard(x, c)
            self.assertEqual(mask[0, 0], 1)
            self.assertEqual(mask.sum(), 1)
            # Cancel the score exactly for h2=0.25, g2=1.
            wh, wg = torch.nn.functional.softplus(policy.raw)
            policy.bias.copy_(-(.25 * wh + wg / 72))
            mask, p, _, _ = policy.hard(x, c)
            self.assertEqual(p[0, 1], .5)
            self.assertEqual(mask[0, 1], 1.)

    def test_history_survives_very_long_unobserved_gap(self):
        policy = Policy(strategy="dynamic")
        with torch.no_grad():
            policy.bias.fill_(-10.)
        x = torch.zeros(1, 72, dtype=torch.long)
        x[0, 0] = 1
        mask, _, h, gap = policy.hard(x, torch.zeros(1, 5))
        self.assertEqual(mask.sum(), 1)
        self.assertEqual(h[0, -1], 1)
        self.assertEqual(gap[0, -1], 71)

    def test_soft_regression_gradients(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model, policy = Burden().eval(), Policy()
            x = (torch.arange(72) % 2)[None, :]
            model(x, policy(x, torch.ones(1, 5))).sum().backward()
            for name, parameter in policy.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_ablation_inputs_and_quota_ranking(self):
        x = torch.zeros(2, 72, dtype=torch.long)
        x[1, 0] = 1
        c = torch.zeros(2, 5)
        c[0, 0] = 1
        static, dynamic = (Policy(strategy=s) for s in ("static", "dynamic"))
        with torch.no_grad():
            static.w_prior[0] = 1.
        self.assertTrue(torch.equal(static(x, c), static(1 - x, c)))
        self.assertTrue(torch.equal(dynamic(x, c), dynamic(x, 1 - c)))
        quotas = torch.ones(72, dtype=torch.long)
        quotas[0], quotas[2] = 2, 0
        for policy, winner in [(static, 0), (dynamic, 1)]:
            mask = policy.hard(x, c, rng=rng(), quotas=quotas)[0]
            self.assertTrue(torch.equal(mask.sum(0), quotas))
            self.assertEqual(mask[winner, 1].item(), 1)


class ArchitectureTests(unittest.TestCase):
    def test_full_checkpoint_compatibility(self):
        weights = Path(__file__).resolve().parents[1] / "full_sampling" / "weights"
        for fold in range(1, 6):
            state = load_full(weights / f"fold_{fold}.pt")
            self.assertEqual(tuple(state["positions"].shape), (72, 128))
        with self.assertRaisesRegex(ValueError, "fixed sampling policy"):
            restore(dict(model=state, strategy="personalized", gamma=.9, alpha=1.))

    def test_reject_total_score_weights(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.pt"
            torch.save({"model": {}, "policy": {"w_prior": torch.ones(1)}}, path)
            with self.assertRaisesRegex(ValueError, "five independent"):
                load_pair(path)

    def test_architecture_ablations(self):
        base = make_model("full")
        self.assertEqual(len(base.blocks), 6)
        for strategy, heads, positions in [
            ("full", 8, True), ("full_mse", 8, True),
            ("full_single", 1, True), ("personalized_single", 1, True),
            ("full_nope", 8, False),
        ]:
            model = make_model(strategy)
            self.assertTrue(all(b.self_attn.num_heads == heads for b in model.blocks))
            self.assertEqual(model.positional_encoding, positions)
            self.assertEqual(sum(p.numel() for p in base.parameters()),
                             sum(p.numel() for p in model.parameters()))

    def test_burden_stratified_loss(self):
        groups = torch.tensor([0, 1, 1, 2, 2, 2])
        w = loss_weights(groups)
        for g in range(3):
            self.assertAlmostEqual(w[groups == g].sum().item(), 2.)
        self.assertTrue(torch.equal(loss_weights(groups, weighted=False), torch.ones(6)))

    @torch.no_grad()
    def test_unselected_states_are_ignored(self):
        model = Burden().eval()
        x = torch.zeros(1, 72, dtype=torch.long)
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[:, 0] = True
        torch.testing.assert_close(model(x, mask), model(x.masked_fill(~mask, -1), mask))


class WorkbookTests(unittest.TestCase):
    def test_display_masks_are_not_id_keyed(self):
        with self.assertRaisesRegex(ValueError, "no participant IDs"):
            check_workbook.check(inputs="inputs.csv")
        with self.assertRaisesRegex(ValueError, "requires --inputs"):
            check_workbook.check("predictions.csv", weights="weights")

    def test_display_order_and_binary_masks(self):
        valid = "1" + "0" * 71
        with TemporaryDirectory() as folder:
            path = Path(folder) / "display.csv"
            for row, reason in [("2," + valid, "in order"),
                                ("1," + valid[1:], "72-character"),
                                ("1," + "0" * 72, "include hour 1")]:
                with self.subTest(reason=reason):
                    table = ["display_row,selected_72", row]
                    table += [f"{i},{valid}" for i in range(2, 121)]
                    path.write_text("\n".join(table), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, reason):
                        check_workbook.check_display(path)


class BudgetTests(unittest.TestCase):
    def test_copy_actual_fold_hour_counts(self):
        sizes = [2, 1, 1, 1, 1]
        totals = torch.zeros(5, 72, dtype=torch.long)
        totals[:, 0] = torch.tensor(sizes)
        totals[0, 1:4] = torch.tensor([2, 1, 2])
        self.assertTrue(torch.equal(hourly_quotas(totals, sizes, 11), totals))
        with self.assertRaises(ValueError):
            hourly_quotas(totals, sizes, 12)
        for column, value in [(0, 1), (2, 1.1), (10, 3), (2, -1)]:
            invalid = totals.float()
            invalid[0, column] = value
            with self.assertRaises(ValueError):
                hourly_quotas(invalid, sizes)

    def test_even_budgets_and_nonadaptive_masks(self):
        counts = participant_budgets(7, 31, seed=3)
        self.assertTrue(torch.equal(counts, participant_budgets(7, 31, seed=3)))
        self.assertEqual(sorted(counts.tolist()), [4] * 4 + [5] * 3)
        counts = torch.cat((counts, torch.tensor([1, 72])))
        for strategy in ("uniform", "random"):
            mask = nonadaptive_mask(strategy, counts, rng())
            self.assertTrue(torch.equal(mask, nonadaptive_mask(strategy, counts, rng())))
            self.assertTrue((mask[:, 0] == 1).all())
            self.assertTrue(torch.equal(mask.sum(1), counts))
            if strategy == "uniform":
                for row in mask[:7]:
                    gaps = row.nonzero().flatten().diff()
                    self.assertEqual(row[-1].item(), 1)
                    self.assertLessEqual((gaps.max() - gaps.min()).item(), 1)
            else:
                self.assertFalse(torch.equal(mask, nonadaptive_mask(strategy, counts, rng(18))))


if __name__ == "__main__":
    unittest.main()
