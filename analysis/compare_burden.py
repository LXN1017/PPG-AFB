"""Check burden point estimates against Tables V–VIII, without modifying predictions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from paired_statistics import (agreement, efficiency, measurement_counts, numeric, predictions,
                               read_table, strata)

REPORTED = Path(__file__).resolve().parent / "results" / "reported"


def table(number):
    with (REPORTED / f"table_{number}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(path):
    rows, _, people = read_table(path, ["id", "fold", "reference", "full", "personalized", "selected"])
    if len(rows) != people or people != 120 or {r["fold"] for r in rows} != set("12345"):
        raise ValueError("Expected 120 unique held-out participants across all five folds")
    y = numeric(rows, "reference")
    results, errors = [], {}
    models = {
        "full": ("V", 8), "full_nope": ("V", 6), "full_single": ("V", 7),
        "full_mse": ("VI", 3), "personalized": ("VII", 1),
        "personalized_single": ("VII", 2), "static": ("VII", 3), "dynamic": ("VII", 4),
        "static_matched": ("VII", 5), "dynamic_matched": ("VII", 6),
        "uniform": ("VIII", 1), "random": ("VIII", 2),
    }

    def check(model, metric, observed, target):
        value = target.split()[0]
        decimals = len(value.partition(".")[2])
        rendered = "undefined" if observed is None else f"{observed:.{decimals}f}"
        results.append((model, metric, rendered, value, rendered == value))

    for model, (number, index) in models.items():
        if model not in rows[0] and not any(c.startswith(model + "__rep") for c in rows[0]):
            continue
        target = table(number)[index]
        pred = predictions(rows, model)
        d = pred - y[:, None]
        errors[model] = np.abs(d).mean(axis=1)
        if model in ("full", "full_mse"):
            col = ("weighted" if model == "full" else "conventional") + "_mae_ci95"
            groups = table("VI")
            for (key, mask), row in zip(strata(y).items(), groups[:3]):
                check(model, key + "_n", mask.sum(), row["n"])
                check(model, key + "_MAE", errors[model][mask].mean() if mask.any() else None, row[col])
            check(model, "overall_MAE", errors[model].mean(), groups[-1][col])
        if model == "full_mse":
            continue
        check(model, "MAE", errors[model].mean(), target["mae_ci95"])
        check(model, "RMSE", np.sqrt((d*d).mean()), target["rmse_ci95"])
        corr = agreement(y, pred)
        for field in ("PCC", "CCC"):
            if field.lower() in target:
                check(model, field, corr[field], target[field.lower()])
        if not target.get("egr"):
            continue
        count_field = "selected" if model == "personalized" else model + "_count"
        counts = measurement_counts(rows, count_field, pred.shape[1], 72)
        baseline = "full_single" if model == "personalized_single" else "full"
        if baseline not in errors:
            raise ValueError(f"Missing {baseline} for {model}")
        eff = efficiency(errors[baseline], errors[model], counts, 72)
        mean, sd = target["snapshots"].split(" ± ")
        check(model, "mean_measurements", eff["count_mean"], mean)
        check(model, "sd_measurements", eff["count_sd"], sd)
        if model in ("personalized", "static_matched", "dynamic_matched", "uniform", "random"):
            check(model, "total_measurements", eff["selected_total"], "2982")
        check(model, "EGR", eff["EGR"], target["egr"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="repeated.csv from a single held-out evaluation")
    args = parser.parse_args()
    try:
        rows = compare(args.predictions)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print("model\tmetric\tcomputed\treported\tstatus")
    for model, metric, value, reference, ok in rows:
        print(model, metric, value, reference, "match" if ok else "different", sep="\t")
    raise SystemExit(0 if all(row[-1] for row in rows) else 1)
