"""Reference checks from paired, held-out predictions. CSV schema in README."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def holm(values):
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        np.asarray(values)[order] * np.arange(len(values), 0, -1)))
    return adjusted.tolist()


def sign_flip(contributions, rng, draws=50000):
    # Each element is one participant's contribution to the paired difference.
    observed = abs(contributions.sum())
    hits = 0
    for start in range(0, draws, 256):
        n = min(256, draws - start)
        signs = rng.choice([-1, 1], size=(n, len(contributions)))
        hits += np.count_nonzero(abs((signs * contributions).sum(axis=1)) >= observed - 1e-14)
    return (1 + hits) / (1 + draws)


def ratio(a, b):
    return float(a / b) if b else None


def regression(y, pred, draws):
    error = pred - y
    absolute = np.abs(error)
    squared = error ** 2
    mae_ci = np.quantile(absolute[draws].mean(axis=1), [.025, .975])
    rmse_ci = np.quantile(np.sqrt(squared[draws].mean(axis=1)), [.025, .975])
    covariance = np.mean((pred - pred.mean()) * (y - y.mean()))
    slope = ratio(covariance, np.var(pred))
    bias = error.mean()
    spread = 1.96 * error.std(ddof=1)
    return dict(MAE=absolute.mean(), RMSE=np.sqrt(squared.mean()),
                MAE_CI=mae_ci.tolist(), RMSE_CI=rmse_ci.tolist(),
                WAPE_pct=ratio(100 * absolute.sum(), y.sum()),
                PCC=ratio(covariance, pred.std() * y.std()),
                CCC=ratio(2 * covariance, pred.var() + y.var() + bias**2),
                calibration_slope=slope,
                calibration_intercept=None if slope is None else y.mean() - slope * pred.mean(),
                bias=bias, limits_of_agreement=[bias - spread, bias + spread])


def classification(y, pred, folds, average="pooled"):
    metrics = []
    partitions = [slice(None)] if average == "pooled" else [folds == f for f in np.unique(folds)]
    for selected in partitions:
        a, b = y[selected], pred[selected]
        tp, tn = np.sum((a == 1) & (b == 1)), np.sum((a == 0) & (b == 0))
        metrics.append([ratio(tp, np.sum(a == 1)), ratio(tn, np.sum(a == 0)),
                        ratio(tp, np.sum(b == 1)), ratio(tn, np.sum(b == 0)), np.mean(a == b)])
    return {k: None if None in v else 100 * np.mean(v)
            for k, v in zip(("SEN_pct", "SPE_pct", "PPV_pct", "NPV_pct", "ACC_pct"), zip(*metrics))}


def evaluate(path, task, reference, comparators, seed, average="pooled"):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [r["id"] for r in rows]
    models = [reference, *comparators]
    if len(set(models)) != len(models) or any(m in {"id","fold","segment","label"} for m in models):
        raise ValueError("Use distinct prediction columns")
    if not all(ids) or len(set(ids)) < 2:
        raise ValueError("At least two identified participants are required")
    people, patient = np.unique(ids, return_inverse=True)
    arrays = {k: np.array([float(r[k]) for r in rows]) for k in ["label", *models]}
    if any(not np.all((v >= 0) & (v <= 1)) for v in arrays.values()):
        raise ValueError("Expected finite labels and predictions on [0,1]")
    y = arrays["label"]
    rng = np.random.default_rng(seed)
    summary, contributions = {}, {}
    if task == "burden":
        if len(rows) != len(people):
            raise ValueError("Burden input requires one held-out prediction per participant")
        draws = rng.integers(len(y), size=(10000, len(y)))
        for k in models:
            pred = arrays[k]
            summary[k] = regression(y, pred, draws)
            contributions[k] = abs(pred - y) / len(y)
    else:
        folds = np.array([r["fold"] for r in rows])
        segments = [(r["id"], r["segment"]) for r in rows]
        if (any(not seg for _, seg in segments) or len(set(segments)) != len(rows) or
                len(set(folds)) != 5 or any(not f for f in folds) or
                len(set(zip(ids,folds))) != len(people)):
            raise ValueError("Expected unique segments in five participant-independent folds")
        if any(not np.isin(v,[0,1]).all() for v in arrays.values()):
            raise ValueError("Classification requires binary decisions")
        _, fold_idx, fold_sizes = np.unique(folds, return_inverse=True, return_counts=True)
        for k in models:
            pred = arrays[k]
            summary[k] = classification(y, pred, folds, average)
            divisor = len(y) if average == "pooled" else len(fold_sizes) * fold_sizes[fold_idx]
            weights = (pred == y) / divisor
            contributions[k] = np.bincount(patient, weights=weights, minlength=len(people))
    raw = [sign_flip(contributions[k] - contributions[reference], rng) for k in comparators]
    comparisons = {k: {"raw_p": p, "Holm_p": h} for k, p, h in zip(comparators, raw, holm(raw))}
    report = dict(participants=len(people), rows=len(rows), seed=seed, reference=reference,
                  results=summary, comparisons=comparisons)
    if task == "snapshot":
        report["average"] = average
        for k in models:
            pred = arrays[k]
            report["results"][k]["pooled_counts"] = {name: int(np.sum((y == label) & (pred == decision)))
                for name, label, decision in [("TP",1,1), ("FN",1,0), ("FP",0,1), ("TN",0,0)]}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["snapshot", "burden"])
    parser.add_argument("csv", type=Path)
    parser.add_argument("reference")
    parser.add_argument("comparators", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--average", choices=["pooled", "fold-macro"], default="pooled",
                        help="Snapshot metrics and participant-paired accuracy contrast (Table II: pooled; III: fold-macro).")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.csv, args.task, args.reference, args.comparators, args.seed, args.average),
                     indent=2, allow_nan=False))

