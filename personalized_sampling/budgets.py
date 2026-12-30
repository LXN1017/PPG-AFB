"""CPU allocation helpers for matched measurement budgets over 72 hours."""

from operator import index

import torch


HOURS = 72


def _remaining(n: int, budget: int) -> int:
    if n < 0 or not n <= budget <= HOURS * n:
        raise ValueError("Budget must allow 1 to 72 measurements per participant")
    return budget - n


def hourly_quotas(
    totals: torch.Tensor, sizes: list[int], budget: int | None = None
) -> torch.LongTensor:
    """Use the complete policy's realized test-fold and hour counts (IV-K)."""
    sizes = [index(size) for size in sizes]
    if totals.shape != (5, HOURS) or len(sizes) != 5 or any(size <= 0 for size in sizes):
        raise ValueError("Expected five positive fold sizes and a [5, 72] matrix of counts")
    values = totals.detach().cpu()
    if (values.is_complex() or values.dtype == torch.bool or not torch.isfinite(values).all()
            or not torch.equal(values, values.long())):
        raise ValueError("Fold-hour counts must be integers")
    capacity = torch.tensor(sizes, dtype=torch.long)[:, None]
    if ((values < 0).any() or (values > capacity).any()
            or not torch.equal(values[:, :1], capacity)):
        raise ValueError("Invalid fold sizes, counts or first-hour coverage")
    if budget is not None and int(values.sum()) != index(budget):
        raise ValueError(f"Complete policy selected {int(values.sum())} measurements, expected {budget}")
    return values.long().clone()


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
    strategy: str, counts: torch.Tensor, rng: torch.Generator
) -> torch.FloatTensor:
    """Select hour 1, then space measurements over the window or draw without replacement."""
    if strategy not in ("uniform", "random"):
        raise ValueError("Strategy must be 'uniform' or 'random'")
    if counts.ndim != 1 or counts.is_complex() or counts.dtype == torch.bool:
        raise ValueError("Expected a vector of integer measurement counts")
    values = counts.detach().cpu()
    if not torch.equal(values, values.long()) or ((values < 1) | (values > HOURS)).any():
        raise ValueError("Measurement counts must be integers between 1 and 72")
    if strategy == "random" and (rng is None or rng.device.type != "cpu"):
        raise ValueError("Random sampling requires a CPU RNG")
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
            order = torch.randperm(HOURS - 1, generator=rng, device="cpu")
            mask[row, 1 + order[:count - 1]] = 1
    return mask
