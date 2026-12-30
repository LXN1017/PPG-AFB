"""Section IV-M sensitivity to ECG snapshot label flips with frozen fold models.

Run: python analysis/sensitivity.py --ecg-input ECG.json --models RUN --output summary.json
ECG.json has train_burden.Cohort fields ids, fold, clinical_features, x and y.
Here x must contain 72 ECG-derived rhythm labels per participant, not FCN
outputs. y is the unchanged Holter burden fraction. RUN contains each
fold_N/personalized.pt from train_burden.py. --rates uses percent units.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personalized_sampling.train_burden import Cohort, checkpoint, restore


def eligible_positions(ecg, near):
    """Return distinct candidate indices from the unperturbed ECG within each person."""
    if not near:
        return np.arange(ecg.size)
    changed = ecg[:, 1:] != ecg[:, :-1]
    mask = np.zeros_like(ecg, dtype=bool)
    mask[:, :-1] |= changed
    mask[:, 1:] |= changed
    return np.flatnonzero(mask)


def draws(ecg, eligible, flips, rng, repetitions):
    """A scalar selects unrestricted label flips, a pair specifies exact FN, FP counts."""
    labels = ecg.ravel()
    if isinstance(flips, tuple):
        pools = [(eligible[labels[eligible] == label], n)
                 for label, n in zip((1, 0), flips, strict=True)]
    else:
        pools = [(eligible, flips)]
    if any(n < 0 or n > len(pool) for pool, n in pools):
        raise ValueError("Requested flips exceed eligible ECG positions for this condition")
    result = np.repeat(ecg[None], repetitions, axis=0)
    for rep in result:
        for pool, n in pools:
            rep.ravel()[rng.choice(pool, size=n, replace=False)] ^= 1
    return torch.from_numpy(result)


@torch.inference_mode()
def repetition_mae(data, folds, x):
    """Recompute each fold's policy on every perturbed sequence before prediction."""
    errors = torch.zeros(len(x), dtype=torch.float64)
    for idx, model, policy in folds:
        sequence = x[:, idx].reshape(-1, 72)
        clinical = data.c[idx].repeat(len(x), 1)
        mask = policy.hard(sequence, clinical)[0]
        estimates = model(sequence, mask).view(len(x), len(idx))
        if not torch.isfinite(estimates).all():
            raise ValueError("Nonfinite burden estimates")
        errors += (estimates - data.y[idx]).abs().sum(dim=1)
    return (errors / len(data.x)).numpy()


def summarize(data, folds, eligible, flips, repetitions, seed, batch_size):
    ecg = data.x.numpy()
    rng = np.random.default_rng(seed)
    outcomes = []
    for start in range(0, repetitions, batch_size):
        count = min(batch_size, repetitions - start)
        batch = draws(ecg, eligible, flips, rng, count)
        outcomes.append(repetition_mae(data, folds, batch))
    values = np.concatenate(outcomes)
    n = sum(flips) if isinstance(flips, tuple) else flips
    return dict(flips=n, error_pct=100*n/ecg.size, repetitions=len(values),
                mean_mae=float(values.mean()), percentiles_2_5_97_5=np.percentile(values, [2.5, 97.5]).tolist())


def evaluate(data, folds, args):
    ecg = data.x.numpy()
    report = dict(participants=len(ecg), candidate_count=ecg.size, seed=args.seed)
    for near, name in enumerate(("all_hours", "transition_adjacent")):
        eligible = eligible_positions(ecg, near)
        max_pct = 100*len(eligible)/ecg.size
        if args.rates is None:
            rates = list(range(16))
            if near:
                rates = [r for r in rates if r < max_pct] + [min(max_pct, 15.)]
        else:
            rates = args.rates
        counts = sorted({round(rate*ecg.size/100) for rate in rates})
        if not counts or counts[0] < 0 or counts[-1] > len(eligible):
            raise ValueError(f"Rate outside {name} range (maximum {max_pct:.4f}%)")
        matched = summarize(data, folds, eligible, (86, 80), args.matched_repetitions,
                            [args.seed, near, 1], args.batch_size)
        curve = [summarize(data, folds, eligible, n, args.repetitions, [args.seed, near, 0, n],
                           args.batch_size) for n in counts]
        report[name] = dict(eligible_positions=len(eligible), maximum_pct=max_pct,
                            fcn_matched=dict(false_negatives=86, false_positives=80, **matched),
                            curve=curve)
    return report


def load_folds(data, directory):
    if not directory or not directory.is_dir():
        raise ValueError("Supply the directory of trained personalized checkpoints")
    args = argparse.Namespace(evaluate_only=directory)
    return [(data.split(k)[2], *restore(checkpoint(data, args, k, "personalized")))
            for k in range(1, 6)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ecg-input", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rates", nargs="+", type=float,
                        help="Percent grid for both conditions. Default: 0 to 15 in steps of 1, capped by eligibility")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the new perturbation draws")
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--matched-repetitions", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4, help="Repetitions per inference batch")
    args = parser.parse_args()
    if min(args.repetitions, args.matched_repetitions, args.batch_size) <= 0 or args.seed < 0:
        parser.error("Use positive repetition counts and batch size, and a nonnegative seed")
    if args.rates and not all(0 <= r <= 100 for r in args.rates):
        parser.error("Specify rates as percentages in [0,100]")
    torch.set_num_threads(2)
    try:
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        data = Cohort(args.ecg_input)
        if len(data.ids) != 120:
            raise ValueError("The FCN-matched protocol requires 120 participants with 72 ECG labels each")
        result = evaluate(data, load_folds(data, args.models), args)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, allow_nan=False, indent=2)
            stream.write("\n")
    except (OSError, KeyError, ValueError, RuntimeError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
