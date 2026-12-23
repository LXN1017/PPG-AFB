"""CPU allocation helpers for matched measurement budgets over 72 hours."""

from fractions import Fraction
from operator import index

import torch


HOURS = 72


def _remaining(n: int, budget: int) -> int:
    if n < 0 or not n <= budget <= HOURS * n:
        raise ValueError("Budget must allow 1 to 72 measurements per participant")
    return budget - n


def hourly_quotas(means: torch.Tensor, sizes: list[int], budget: int) -> torch.LongTensor:
    """Apportion hours 2–72 across all folds, breaking ties by fold then hour.

    After saturating any cells at their fold size, redistribute proportionally
    among the rest. If all remaining means are zero, use fold sizes as weights.
    """
    if means.shape != (5, HOURS) or len(sizes) != 5:
        raise ValueError("Expected five fold sizes and a [5, 72] matrix of means")
    sizes = [index(size) for size in sizes]
    if any(size < 0 for size in sizes):
        raise ValueError("Fold sizes must be nonnegative")
    left = _remaining(sum(sizes), index(budget))
    if means.is_complex() or not torch.isfinite(means).all() or (means < 0).any():
        raise ValueError("Mean counts must be finite and nonnegative")

    capacity = [size for size in sizes for _ in range(HOURS - 1)]
    # Exact arithmetic keeps fractional ties stable through redistribution.
    weights = [Fraction(x) for x in means[:, 1:].detach().cpu().flatten().tolist()]
    allocated = [0] * len(capacity)
    active = [i for i, cap in enumerate(capacity) if cap]
    while left:
        total = sum(weights[i] for i in active)
        if not total:
            weights = [Fraction(cap) for cap in capacity]
            total = sum(weights[i] for i in active)
        target = {i: left * weights[i] / total for i in active}
        saturated = {i for i in active if target[i] >= capacity[i]}
        if saturated:
            for i in saturated:
                allocated[i] = capacity[i]
                left -= capacity[i]
            active = [i for i in active if i not in saturated]
            continue
        for i in active:
            allocated[i] = int(target[i])
            left -= allocated[i]
        active.sort(key=lambda i: target[i] - allocated[i], reverse=True)
        for i in active[:left]:
            allocated[i] += 1
        break
    first = torch.tensor(sizes, dtype=torch.long, device="cpu")[:, None]
    later = torch.tensor(allocated, dtype=torch.long, device="cpu").reshape(5, HOURS - 1)
    return torch.cat((first, later), dim=1)


def participant_budgets(n: int, budget: int, seed: int) -> torch.LongTensor:
    """Distribute counts evenly, assigning the extra measurements by seeded permutation."""
    n = index(n)
    left = _remaining(n, index(budget))
    base, extra = divmod(left, n) if n else (0, 0)
    counts = torch.full((n,), 1 + base, dtype=torch.long, device="cpu")
    if extra:
        rng = torch.Generator(device="cpu").manual_seed(index(seed))
        counts[torch.randperm(n, generator=rng, device="cpu")[:extra]] += 1
    return counts


def nonadaptive_mask(
    strategy: str, counts: torch.Tensor, generator: torch.Generator
) -> torch.FloatTensor:
    """Select hour 1, then space measurements over the window or draw without replacement."""
    if strategy not in ("uniform", "random"):
        raise ValueError("Strategy must be 'uniform' or 'random'")
    if counts.ndim != 1 or counts.is_complex() or counts.dtype == torch.bool:
        raise ValueError("Expected a vector of integer measurement counts")
    values = counts.detach().cpu()
    if not torch.equal(values, values.long()) or ((values < 1) | (values > HOURS)).any():
        raise ValueError("Measurement counts must be integers between 1 and 72")
    if strategy == "random" and (generator is None or generator.device.type != "cpu"):
        raise ValueError("Random sampling requires a CPU generator")
    mask = torch.zeros((len(values), HOURS), dtype=torch.float32, device="cpu")
    mask[:, 0] = 1
    for row, count in enumerate(values.long().tolist()):
        if count == 1:
            continue
        if strategy == "uniform":
            # Include both endpoints and round each ideal time to the nearest hour.
            hours = torch.linspace(0, HOURS - 1, count, dtype=torch.float64, device="cpu")
            mask[row, hours.round().long()] = 1
        else:
            order = torch.randperm(HOURS - 1, generator=generator, device="cpu")
            mask[row, 1 + order[:count - 1]] = 1
    return mask
