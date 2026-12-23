"""Unit checks for the sampling equations, replay and fixed budgets."""
import math
import unittest

import torch

from budgets import hourly_quotas, nonadaptive_mask, participant_budgets
from burden_architecture import Burden, Policy


def rng(seed=17):
    return torch.Generator().manual_seed(seed)


class SamplingTests(unittest.TestCase):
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
        mask, hard, _, _ = policy.hard(x, c, generator=rng())
        for p, r2 in [(policy(x, c), p2), (hard, mask[0, 1].item())]:
            h3 = 0.5 / (0.5 + r2)
            p3 = probability((0.75 + (1 + r2) * h3) / (2 + r2), 2 - r2)
            torch.testing.assert_close(p[0, :3], torch.tensor([1., p2, p3]))

    def test_seeded_bernoulli_and_causality(self):
        policy = Policy(gamma=0.9)
        x = (torch.arange(72) % 2).repeat(32, 1)
        c = torch.zeros(32, 5)

        def replay(values):
            return policy.hard(values, c, generator=rng())

        trace = replay(x)
        mask, p = trace[:2]
        self.assertTrue((mask[:, 0] == 1).all())
        self.assertEqual(p[:, 1].unique().numel(), 1)
        self.assertEqual(mask[:, 1].unique().tolist(), [0., 1.])
        for other in (replay(x), replay(torch.where(mask.bool(), x, 1 - x))):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(trace, other)))
        changed = x.clone()
        changed[:, 12:] = 1 - changed[:, 12:]
        for a, b in zip(trace, replay(changed)):
            self.assertTrue(torch.equal(a[:, :13], b[:, :13]))

    def test_soft_regression_gradients(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model, policy = Burden().eval(), Policy(gamma=0.9)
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
        static, dynamic = (Policy(0.9, strategy=s) for s in ("static", "dynamic"))
        with torch.no_grad():
            static.w_prior[0] = 1.
        self.assertTrue(torch.equal(static(x, c), static(1 - x, c)))
        self.assertTrue(torch.equal(dynamic(x, c), dynamic(x, 1 - c)))
        quotas = torch.ones(72, dtype=torch.long)
        quotas[0], quotas[2] = 2, 0
        for policy, winner in [(static, 0), (dynamic, 1)]:
            mask = policy.hard(x, c, generator=rng(), quotas=quotas)[0]
            self.assertTrue(torch.equal(mask.sum(0), quotas))
            self.assertEqual(mask[winner, 1].item(), 1)


class BudgetTests(unittest.TestCase):
    def test_bounded_largest_remainders(self):
        sizes = [2, 1, 1, 1, 1]
        means = torch.zeros(5, 72)
        means[0, 1:4] = torch.tensor([2., 0.4, 0.5])
        quotas = hourly_quotas(means, sizes, 11)
        self.assertEqual(quotas[:, 0].tolist(), sizes)
        self.assertEqual(quotas[0, 1:4].tolist(), [2, 1, 2])
        for budget in (6, 13, 72 * 6):
            q = hourly_quotas(torch.zeros_like(means), sizes, budget)
            self.assertEqual(q.sum().item(), budget)
            self.assertTrue(((q >= 0) & (q <= torch.tensor(sizes)[:, None])).all())
        with self.assertRaises(ValueError):
            hourly_quotas(means, sizes, 5)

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
