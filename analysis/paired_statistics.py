"""Participant-paired analyses of external, held-out PPG-AFB predictions.

Run one family per command. Only aggregate results are printed.
See README.md for CSV schemas, estimands and numerical conventions.
"""

import argparse
import csv
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np


SEED = 20261109
BOOTSTRAPS = 10_000
ASSIGNMENTS = 50_000
RANDOM_REPETITIONS = 100
EPS = 1e-14


def stream(seed, index):
    """Keep the bootstrap, signs and optional subgroup streams independent."""
    return np.random.default_rng(np.random.PCG64([seed, index]))


def ratio(num, den):
    return float(num / den) if den else None


def holm(values):
    """Step-down adjusted p values, returned in the original comparison order."""
    p = np.asarray(values, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        p[order] * np.arange(p.size, 0, -1)))
    return adjusted.tolist()


def comparisons(scores, reference, alternatives, rng, draws=ASSIGNMENTS, *, scale=1.0):
    """Two-sided paired randomization. Each vector has one entry per person.

    For pooled ACC, use integer correct counts and scale only the reported difference.
    For macro ACC the vector entries are contributions to fold-averaged accuracy.
    For MAE they are each person's mean absolute error divided by cohort size.
    """
    if not alternatives:
        return {}
    delta = np.stack([scores[k] - scores[reference] for k in alternatives])
    observed = delta.sum(axis=1)
    # Macro weights and their sums can round mathematically equal statistics apart.
    threshold = np.abs(observed)
    if np.issubdtype(delta.dtype, np.floating):
        magnitude = [np.abs(scores[k]).sum() + np.abs(scores[reference]).sum()
                     for k in alternatives]
        threshold = threshold - np.maximum(EPS, 16 * np.finfo(float).eps * np.array(magnitude))
    extreme = np.zeros(len(alternatives), dtype=np.int64)
    block = max(1, min(256, 1_000_000 // delta.shape[1]))
    for start in range(0, draws, block):
        size = min(block, draws - start)
        signs = rng.integers(0, 2, size=(size, delta.shape[1])) * 2 - 1
        for i, difference in enumerate(delta):
            null = (signs * difference).sum(axis=1)
            extreme[i] += np.count_nonzero(np.abs(null) >= threshold[i])
    raw = (extreme + 1) / (draws + 1)
    adjusted = holm(raw)
    return {key: {"difference": float(observed[i] * scale), "extreme": int(extreme[i]),
                  "raw_p": float(raw[i]), "Holm_p": adjusted[i]}
            for i, key in enumerate(alternatives)}


def read_table(path, required):
    """Read a CSV path or an open text stream owned by the caller."""
    source = (nullcontext(path) if hasattr(path, "read")
              else Path(path).open(encoding="utf-8-sig", newline=""))
    with source as src:
        reader = csv.DictReader(src)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or any(not k.strip() for k in columns):
            raise ValueError("Duplicate or blank CSV header")
        absent = set(required) - set(columns)
        if absent:
            raise ValueError(f"Missing columns: {sorted(absent)}")
        rows = list(reader)
    if not rows or any(None in r or None in r.values() for r in rows):
        raise ValueError("Empty CSV or malformed row")
    for row in rows:
        for key in ("id", "fold", "segment"):
            if key in columns:
                row[key] = row[key].strip()
                if not row[key]:
                    raise ValueError(f"Empty {key}")
    rows.sort(key=lambda r: (r["id"], r.get("segment", "")))
    ids = [r["id"] for r in rows]
    people, cluster = np.unique(ids, return_inverse=True)
    if len(people) < 2:
        raise ValueError("At least two participants are required")
    if "fold" in columns and len({(r["id"], r["fold"]) for r in rows}) != len(people):
        raise ValueError("A participant appears in multiple test folds")
    return rows, cluster, len(people)


def numeric(rows, column, limit=1, integer=False):
    if column not in rows[0]:
        raise ValueError(f"Missing column: {column}")
    try:
        a = np.array([float(r[column]) for r in rows])
    except ValueError:
        raise ValueError(f"Invalid number in {column}") from None
    if not (np.isfinite(a) & (a >= 0) & (a <= limit)).all():
        raise ValueError(f"{column} must be finite and in [0, {limit}]")
    if integer and not (a == np.floor(a)).all():
        raise ValueError(f"Noninteger value in {column}")
    return a


def counts(y, pred):
    return {key: int(((y == a) & (pred == b)).sum()) for key, a, b in
            (("TP", 1, 1), ("FN", 1, 0), ("FP", 0, 1), ("TN", 0, 0))}


def rates(d):
    tp, fn, fp, tn = (d[k] for k in ("TP", "FN", "FP", "TN"))
    return {"SEN_pct": ratio(100 * tp, tp + fn), "SPE_pct": ratio(100 * tn, tn + fp),
            "PPV_pct": ratio(100 * tp, tp + fp), "NPV_pct": ratio(100 * tn, tn + fn),
            "ACC_pct": ratio(100 * (tp + tn), tp + tn + fp + fn)}


def classification(y, pred, cluster, folds=None, *, integer_pooled=False):
    pooled = counts(y, pred)
    summary = rates(pooled)
    weight = 1 if integer_pooled else 100 / len(y)
    if folds is not None:
        unique, index, sizes = np.unique(folds, return_inverse=True, return_counts=True)
        if len(unique) < 2:
            raise ValueError("Fold-macro averaging requires multiple folds")
        per_fold = [rates(counts(y[index == i], pred[index == i])) for i in range(len(unique))]
        for k in summary:
            values = [row[k] for row in per_fold]
            summary[k] = None if None in values else float(np.mean(values))
        # Each participant belongs to one fold, as checked in read_table.
        first = np.unique(cluster, return_index=True)[1]
        weight = 100 / (len(unique) * sizes[index[first]])
    summary["pooled_counts"] = pooled
    # Swapping every segment of one person negates exactly one paired contribution.
    correct = np.bincount(cluster[y == pred], minlength=cluster.max() + 1)
    return summary, correct * weight


def error_summary(errors, rng, draws=BOOTSTRAPS):
    """Each model maps to two vectors, absolute and squared errors per person."""
    n = len(next(iter(errors.values()))[0])
    result = {key: {"MAE": float(a.mean()), "RMSE": float(np.sqrt(s.mean()))}
              for key, (a, s) in errors.items()}
    if n < 2:
        for item in result.values():
            item.update(MAE_CI=None, RMSE_CI=None)
        return result
    estimates = {key: np.empty((draws, 2)) for key in errors}
    block = max(1, min(512, 1_000_000 // n))
    for start in range(0, draws, block):
        size = min(block, draws - start)
        idx = rng.integers(n, size=(size, n))
        for key, (absolute, squared) in errors.items():
            target = estimates[key][start:start + size]
            target[:, 0] = absolute[idx].mean(axis=1)
            target[:, 1] = np.sqrt(squared[idx].mean(axis=1))
    for key, values in estimates.items():
        lo_hi = np.quantile(values, [0.025, 0.975], axis=0, method="linear")
        result[key].update(MAE_CI=lo_hi[:, 0].tolist(), RMSE_CI=lo_hi[:, 1].tolist())
    return result


def line(x, y):
    if np.ptp(x) == 0:
        return {"slope": None, "intercept": None}
    xc = x - x.mean()
    slope = np.mean(xc * (y - y.mean())) / np.mean(xc ** 2)
    return {"slope": float(slope), "intercept": float(y.mean() - slope * x.mean())}


def correlations(y, pred):
    bias = float((pred - y).mean())
    vx = float(pred.var()) if np.ptp(pred) else 0.0
    vy = float(y.var()) if np.ptp(y) else 0.0
    cov = float(np.mean((pred - pred.mean()) * (y - y.mean()))) if vx and vy else 0.0
    return {"PCC": ratio(cov, np.sqrt(vx * vy)), "CCC": ratio(2 * cov, vx + vy + bias**2)}


def agreement(y, pred):
    """Fig. 5 uses single predictions. Random-sampling correlations use individual runs."""
    if pred.ndim == 2 and pred.shape[1] > 1:
        runs = [correlations(y, p) for p in pred.T]
        means = {}
        for key in ("PCC", "CCC"):
            values = [run[key] for run in runs]
            means[key] = None if None in values else float(np.mean(values))
        return means
    pred = pred.reshape(-1)
    error = pred - y
    bias = float(error.mean())
    spread = 1.96 * float(error.std(ddof=1))
    return {**correlations(y, pred), "bias": bias, "limits_of_agreement": [bias - spread, bias + spread],
            "calibration_reference_on_prediction": line(pred, y),
            "scatter_prediction_on_reference": line(y, pred)}


def strata(y):
    return {"low": y < 0.05, "intermediate": (y >= 0.05) & (y <= 0.20), "high": y > 0.20}


def hatch_strata(scores):
    """Section V-A reports the three score ranges observed in the clinical cohort."""
    if (scores > 6).any():
        raise ValueError("HATCH score 7 lies outside the reported groups (0-2, 3-4, 5-6)")
    return {"0-2": scores <= 2, "3-4": (scores >= 3) & (scores <= 4), "5-6": scores >= 5}


def efficiency(full_error, sampled_error, selected, hours):
    """Use unrounded paired errors and the number of selected hourly occasions."""
    if (not np.isfinite(selected).all() or np.any(selected != np.floor(selected))
            or (selected < 1).any() or (selected > hours).any()):
        raise ValueError("Expected integer measurement counts from 1 through the full count")
    delta = sampled_error - full_error
    total = int(selected.sum())
    reduction = 1 - total / (hours * len(selected))
    relative = ratio(delta.mean(), full_error.mean())
    egr = None if relative is None or abs(delta.mean()) < EPS else reduction / relative
    increased = delta > EPS
    decreased = delta < -EPS
    valid = increased & (full_error > 0)
    per_person = (1 - selected[valid] / hours) * full_error[valid] / delta[valid]
    favorable = int((decreased & (selected < hours)).sum()) + int((per_person > 1).sum())
    return {
        "selected_total": total,
        "full_total": int(hours * len(selected)),
        "count_mean": float(selected.mean()),
        "count_sd": float(selected.std(ddof=1)) if len(selected) > 1 else None,
        "count_min_q1_median_q3_max": np.quantile(selected, [0, .25, .5, .75, 1]).tolist(),
        "reduction": reduction, "MAE_change": float(delta.mean()),
        "relative_MAE_change": relative, "EGR": egr,
        "error_increased": int(increased.sum()), "error_decreased": int(decreased.sum()),
        "error_unchanged": int((~(increased | decreased)).sum()),
        "increased_with_defined_EGR": int(valid.sum()),
        "median_EGR_if_increased": float(np.median(per_person)) if valid.any() else None,
        "EGR_gt_1_if_increased": int((per_person > 1).sum()),
        "favorable_count": favorable, "favorable_pct": 100 * favorable / len(selected),
    }


def series_columns(rows, name):
    """Resolve one column or a complete, numerically ordered __rep1 ... __repN series."""
    prefix = name + "__rep"
    reps = [k for k in rows[0] if k.startswith(prefix) and k[len(prefix):].isdigit()]
    if not reps:
        return [name]
    ordered = [f"{prefix}{i}" for i in range(1, len(reps) + 1)]
    if name in rows[0] or len(reps) < 2 or set(reps) != set(ordered):
        raise ValueError(f"Specify either {name} or consecutive {prefix}1 through {prefix}N")
    return ordered


def predictions(rows, model):
    """Only the random comparator in Section IV-L has repeated predictions."""
    columns = series_columns(rows, model)
    if model == "random":
        if len(columns) != RANDOM_REPETITIONS:
            raise ValueError(f"Expected {RANDOM_REPETITIONS} random sampling repetitions")
    elif len(columns) != 1:
        raise ValueError(f"Expected one prediction per person for {model}")
    return np.column_stack([numeric(rows, column) for column in columns])


def measurement_counts(rows, name, repetitions, hours):
    """Count selected hours once. Random repetitions vary timing at fixed counts."""
    columns = series_columns(rows, name)
    if len(columns) not in (1, repetitions):
        raise ValueError(f"Measurement repetitions for {name} do not match predictions")
    if name.endswith("_72"):
        if hours != 72 or repetitions != 1 or name not in rows[0]:
            raise ValueError("Use a single 72-hour mask only for single-run methods")
        masks = [r[name] for r in rows]
        if any(len(m) != hours or not m.startswith("1") or set(m) - {"0", "1"} for m in masks):
            raise ValueError(f"Expected 72 binary digits starting with 1 in {name}")
        return np.array([m.count("1") for m in masks])
    counts = numeric(rows, columns[0], limit=hours, integer=True)
    if (counts < 1).any():
        raise ValueError("The first hour is always selected")
    for column in columns[1:]:
        if not np.array_equal(counts, numeric(rows, column, limit=hours, integer=True)):
            raise ValueError(f"Expected fixed per-participant counts across repetitions of {name}")
    return counts.astype(int)


def burden_analysis(rows, y, models, args, protected):
    mapping = {}
    for spec in args.egr:
        parts = spec.split(":")
        if len(parts) != 3:
            raise ValueError("Use --egr SAMPLED:FULL:COUNT_COLUMN")
        sampled, full, column = parts
        if (sampled not in models or full in protected or full == sampled or sampled in mapping
                or not full or full == "random" or column in protected or column in models
                or column == full):
            raise ValueError(f"Invalid or duplicate EGR mapping for {sampled}")
        mapping[sampled] = full, column
    all_models = list(dict.fromkeys(models + [v[0] for v in mapping.values()]))
    used = set(protected)
    count_columns = list(dict.fromkeys(column for _, column in mapping.values()))
    for name in all_models + count_columns:
        fields = {name, *series_columns(rows, name)}
        if used & fields:
            raise ValueError(f"Overlapping label, metadata, prediction or count columns for {name}")
        used.update(fields)
    matrices = {k: predictions(rows, k) for k in all_models}
    selected = {k: measurement_counts(rows, column, matrices[k].shape[1], args.hours)
                for k, (_, column) in mapping.items()}
    if args.matched_budget is not None:
        if set(models) != set(mapping):
            raise ValueError("Supply an --egr mapping per model to check the matched budget")
        for key, count in selected.items():
            if count.sum() != args.matched_budget:
                raise ValueError(f"Measurement total for {key} differs from the matched budget")
    errors = {}
    for k, pred in matrices.items():
        d = pred - y[:, None]
        errors[k] = np.abs(d).mean(axis=1), (d ** 2).mean(axis=1)

    def summarize(mask, stream_index):
        if not mask.any():
            return {}
        subset = {k: (a[mask], s[mask]) for k, (a, s) in errors.items()}
        results = error_summary(subset, stream(args.seed, stream_index))
        for sampled, (full, _) in mapping.items():
            results[sampled]["efficiency"] = {
                "baseline": full,
                **efficiency(subset[full][0], subset[sampled][0], selected[sampled][mask],
                             args.hours)}
        return results

    summary = summarize(np.ones(len(y), dtype=bool), 0)
    for k, pred in matrices.items():
        summary[k]["repetitions"] = pred.shape[1]
        summary[k].update(agreement(y, pred))
    result = {"results": summary, "bootstrap_resamples": BOOTSTRAPS}
    groups = []
    if args.by_burden:
        groups.append(("strata", strata(y), 2))
    if args.by_hatch:
        scores = numeric(rows, "hatch", limit=7, integer=True)
        groups.append(("hatch_strata", hatch_strata(scores), 5))
    for section, masks, start in groups:
        result[section] = {
            name: {"participants": int(mask.sum()), "results": summarize(mask, i)}
            for i, (name, mask) in enumerate(masks.items(), start=start)}
    return result, {k: a / len(y) for k, (a, _) in errors.items()}


def attach_release(rows, archive):
    """Join private estimates to external targets in memory."""
    import sys
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from release_io import aligned, binary72, predictions as read_predictions
    full, _, _ = read_predictions(archive / "full_sampling/full_oof.csv", "full_prediction")
    sampled = aligned(archive / "personalized_sampling/workbook_personalized.csv", full,
                      "fold", "reported_prediction", "selected_72")
    if len(rows) != len(full) or {r["id"] for r in rows} != set(full):
        raise ValueError("Expected one external reference for each archived participant")
    adaptive = {r["id"]: r for r in sampled}
    for r in rows:
        k = r["id"]
        if "fold" in r and r["fold"] != full[k]["fold"]:
            raise ValueError("Mismatched external test fold")
        mask = binary72(adaptive[k]["selected_72"])
        if not mask.startswith("1"):
            raise ValueError("Archived mask omits the first hour")
        r.update(fold=full[k]["fold"], full=full[k]["full_prediction"],
                 personalized=adaptive[k]["reported_prediction"], selected=str(mask.count("1")))


def evaluate(args):
    reference, alternatives = args.reference, args.comparators
    models = [reference, *alternatives]
    reserved = {"segment", "id", "fold", "hatch"}
    protected = reserved | {args.label}
    if (args.label in reserved or len(set(models)) != len(models) or set(models) & protected
            or any(not name for name in models)):
        raise ValueError("Use distinct model columns, metadata and label")
    if args.hours <= 0 or args.seed < 0:
        raise ValueError("Hours must be positive and the seed nonnegative")
    snapshot = args.task == "snapshot"
    if snapshot and (args.egr or args.by_burden or args.by_hatch or args.matched_budget is not None):
        raise ValueError("EGR and burden strata require the burden task")
    if not snapshot and args.average != "pooled":
        raise ValueError("Fold-macro applies to snapshot data only")
    required = {"id", args.label}
    if args.by_hatch:
        required.add("hatch")
    if snapshot:
        required.update(["segment", *models])
    if args.average == "fold-macro":
        required.add("fold")
    rows, cluster, n = read_table(args.csv, required)
    if args.release:
        if args.hours != 72:
            raise ValueError("Archived masks require --hours 72")
        if snapshot or set(rows[0]) - {"id", "fold", "hatch", args.label}:
            raise ValueError("Use --archive-dir with only ID, reference, optional fold and HATCH")
        if args.label in {"full", "personalized", "selected"}:
            raise ValueError("Reference label overlaps a released column")
        attach_release(rows, args.release)
    y = numeric(rows, args.label, integer=snapshot)
    report = {"task": args.task, "participants": n, "rows": len(rows),
              "source": "archived_prediction_pair" if args.release else "supplied_csv",
              "seed": args.seed, "numpy": np.__version__, "rng": "PCG64",
              "family": args.family, "reference": reference, "family_size": len(alternatives),
              "assignments": ASSIGNMENTS if alternatives else 0,
              "contrast": "comparator minus reference",
              "endpoint": "ACC (percentage points)" if snapshot else "MAE (fraction)"}
    if "fold" in rows[0]:
        report["folds"] = len({row["fold"] for row in rows})
    if snapshot:
        if len({(r["id"], r["segment"]) for r in rows}) != len(rows):
            raise ValueError("Duplicate participant-segment pair")
        folds = None
        if args.average == "fold-macro":
            folds = np.array([row["fold"] for row in rows])
        report.update(average=args.average, results={})
        scores = {}
        for k in models:
            pred = numeric(rows, k, integer=True)
            report["results"][k], scores[k] = classification(
                y, pred, cluster, folds, integer_pooled=True)
    else:
        if n != len(rows):
            raise ValueError("Burden data require one row per participant")
        details, scores = burden_analysis(rows, y, models, args, protected)
        report.update(details)
    scale = 100 / len(y) if snapshot and args.average == "pooled" else 1.0
    report["comparisons"] = comparisons(
        scores, reference, alternatives, stream(args.seed, 1), scale=scale)
    return report


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=["snapshot", "burden"])
    cli.add_argument("csv", type=Path, help="CSV with paired out-of-fold predictions")
    cli.add_argument("reference", help="reference method column name")
    cli.add_argument("comparators", nargs="*", help="all comparators in this Holm family")
    cli.add_argument("--label", default="label", help="ground truth column, default label")
    cli.add_argument("--family", default="default", help="descriptive name for this family")
    cli.add_argument("--seed", type=int, default=SEED, help=f"resampling seed, default {SEED}")
    cli.add_argument("--average", choices=["pooled", "fold-macro"], default="pooled")
    cli.add_argument("--archive-dir", dest="release", type=Path,
                     help="Join the archived full and personalized outputs by ID in memory")
    cli.add_argument("--by-burden", action="store_true", help="stratum-specific error estimates")
    cli.add_argument("--by-hatch", action="store_true",
                     help="group errors and efficiency by the integer hatch column (0–2, 3–4, 5–6)")
    cli.add_argument("--egr", action="append", default=[], metavar="SAMPLED:FULL:COUNT_COLUMN",
                     help="pair a sampled method with its full baseline and counts. Repeat as needed.")
    cli.add_argument("--matched-budget", type=int, metavar="TOTAL",
                     help="verify that every listed method uses exactly TOTAL measurements")
    cli.add_argument("--hours", type=int, default=72, help="full observations per person")
    cli.add_argument("--output", type=Path, help="write a new JSON file instead of standard output")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        report = json.dumps(evaluate(args), indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(report + "\n")
        else:
            print(report)
    except (ValueError, OSError, csv.Error) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
