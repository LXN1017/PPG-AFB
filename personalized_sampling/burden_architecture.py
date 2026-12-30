"""AF burden estimator and hourly sampling policy (Sections III-C to III-E)."""

import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

cfg = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
HOURS = 72


class Burden(nn.Module):
    def __init__(self, *, heads=cfg["attention_heads"], positional_encoding=True):
        super().__init__()
        d = cfg["d_model"]
        self.states = nn.Embedding(2, d)
        self.missing = nn.Parameter(torch.zeros(d))
        pos = torch.arange(HOURS).float()[:, None]
        freq = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.) / d))
        pe = torch.zeros(HOURS, d)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("positions", pe)
        self.positional_encoding = positional_encoding
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d, heads, cfg["feedforward_dim"], cfg["dropout"],
                                       batch_first=True, activation="relu")
            for _ in range(cfg["encoder_layers"])
        ])
        self.reg = nn.Linear(d, 1)

    def forward(self, x, mask):
        """Mix rhythm and missing embeddings with soft or binary weights at all 72 positions."""
        e = self.states(x.masked_fill(mask == 0, 0))
        present = mask.to(dtype=e.dtype).unsqueeze(-1)
        z = present * e + (1 - present) * self.missing
        if self.positional_encoding:
            z = z + self.positions
        for block in self.blocks:
            z = block(z)
        return self.reg(z[:, -1]).squeeze(-1).sigmoid()


def sampling_history(x, baseline, prior, weights, gamma, hard, rng=None,
                     strategy="personalized", quotas=None, threshold=cfg["threshold"]):
    """Return masks, probabilities, activity estimates and gaps, each of shape (N, 72)."""
    # Eq. (7): even the first observation still contributes at hour 72.
    # Accumulate in double precision because 0.02**71 underflows in float32.
    numerator = torch.zeros_like(prior, dtype=torch.float64)
    denominator = torch.zeros_like(numerator)
    count = torch.zeros_like(prior)
    gap = torch.zeros_like(prior)
    masks, probabilities, activities, gaps = [], [], [], []
    for t in range(HOURS):
        denom = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
        history = (numerator / denom).to(prior)
        if strategy == "static":
            smoothed = prior
        elif strategy == "dynamic":
            smoothed = history
        else:
            smoothed = (prior + count * history) / (1. + count)
        score = baseline + weights[0] * smoothed + weights[1] * gap / HOURS
        # The second component of softmax([0, score]) in Eq. (8).
        p = torch.ones_like(prior) if t == 0 else torch.sigmoid(score)
        if not hard or t == 0:
            r = p
        elif quotas is None:
            r = (p >= threshold).to(p)
        else:
            # Sort the current fold only. Shuffle first to break score ties.
            order = torch.randperm(p.numel(), device=p.device, generator=rng)
            rank = torch.argsort(score[order], descending=True, stable=True)
            r = torch.zeros_like(p)
            r[order[rank[:int(quotas[t])]]] = 1.
        masks.append(r)
        probabilities.append(p)
        activities.append(smoothed)
        gaps.append(gap)
        # The current observation enters the history only after the decision.
        observed = torch.where(r > 0, x[:, t], torch.zeros_like(r)) if hard else x[:, t]
        numerator = gamma * (numerator + r * observed)
        denominator = gamma * (denominator + r)
        count = count + r
        gap = 1. + (1. - r) * gap
    return tuple(torch.stack(v, 1) for v in (masks, probabilities, activities, gaps))


class Policy(nn.Module):
    def __init__(self, gamma=cfg["gamma"], alpha=1., strategy="personalized"):
        super().__init__()
        self.gamma = float(gamma)
        self.threshold = cfg["threshold"]
        self.alpha = float(alpha)
        if not 0 < self.gamma < 1:
            raise ValueError("gamma must be between 0 and 1")
        if self.alpha != 1.:
            raise ValueError("Equation (7) uses a unit prior strength")
        if strategy not in ("personalized", "static", "dynamic"):
            raise ValueError("Unknown sampling strategy")
        self.strategy = strategy
        self.n_features = len(cfg["clinical_features"])
        init = cfg["policy_initial_values"]
        self.bias = nn.Parameter(torch.tensor(init["bias"]))
        if strategy != "dynamic":
            self.w_prior = nn.Parameter(torch.zeros(self.n_features))
            self.prior_bias = nn.Parameter(torch.zeros(()))
        vals = torch.tensor([init["w_history"], init["w_gap"]])
        self.raw = nn.Parameter(torch.log(torch.expm1(vals)))

    def _sample(self, x, clinical, hard, rng=None, quotas=None):
        if x.ndim != 2 or x.size(1) != HOURS:
            raise ValueError("Expected 72 candidate positions per participant")
        if self.strategy == "dynamic":
            prior = self.bias.new_zeros(x.size(0))
        else:
            if (clinical.shape != (x.size(0), self.n_features)
                    or not torch.all((clinical == 0) | (clinical == 1))):
                raise ValueError("Expected five binary clinical features per participant")
            c = clinical.to(dtype=self.w_prior.dtype)
            prior = torch.sigmoid(self.prior_bias + c @ self.w_prior)
        return sampling_history(x.float(), self.bias, prior, F.softplus(self.raw),
                                self.gamma, hard, rng, self.strategy, quotas, self.threshold)

    def forward(self, x, clinical):
        """Soft probabilities for joint optimization."""
        return self._sample(x, clinical, False)[1]

    @torch.no_grad()
    def hard(self, x, clinical, *, rng=None, quotas=None):
        """Threshold once. Only the matched ablations use an RNG to break score ties."""
        if quotas is not None:
            if self.strategy == "personalized":
                raise ValueError("Only static and dynamic ablations use fold-hour quotas")
            if (quotas.shape != (HOURS,) or quotas.dtype != torch.long or quotas[0] != len(x)
                    or torch.any((quotas < 0) | (quotas > len(x)))):
                raise ValueError("Invalid fold-hour measurement quotas")
            if rng is None:
                rng = torch.Generator(device=x.device).manual_seed(cfg["fold_seeds"][0])
        return self._sample(x, clinical, True, rng, quotas)
