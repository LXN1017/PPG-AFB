"""Validate the public burden files. Optionally check against private references."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from .paired_statistics import agreement, efficiency, numeric, strata
else:
    from paired_statistics import agreement, efficiency, numeric, strata


SOURCE = Path(__file__).resolve().parent / "results" / "burden"


def keyed(path, headers):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames not in headers:
            raise ValueError(f"Unexpected header in {path.name}")
        records = {}
        for row in reader:
            key = row["id"]
            if (None in row or None in row.values() or not re.fullmatch(r"B-[0-9a-f]{12}", key)
                    or key in records):
                raise ValueError(f"Invalid or duplicate record in {path.name}")
            records[key] = row
        return records


def verify(root=SOURCE, references=None):
    folds = keyed(root / "folds.csv", [["id", "fold"]])
    pred = keyed(root / "predictions.csv", [["id", "full", "personalized"]])
    if folds.keys() != pred.keys():
        raise ValueError("Prediction and fold keys differ")
    sizes = Counter(row["fold"] for row in folds.values())
    if sizes != {k: 24 for k in "12345"}:
        raise ValueError("Expected five folds of 24")
    ids = sorted(folds)
    values = {k: numeric([pred[i] for i in ids], k) for k in ("full", "personalized")}
    report = {"rows": len(ids), "fold_sizes": dict(sorted(sizes.items())),
              "reference_check": references is not None}
    if references is None:
        return report
    labels = keyed(references, [["id", "reference"], ["id", "reference", "selected"]])
    if labels.keys() != folds.keys():
        raise ValueError("Reference keys differ from the workbook release")
    records = [labels[i] for i in ids]
    y = numeric(records, "reference")
    errors = {}
    for name, est in values.items():
        err = errors[name] = np.abs(est-y)
        report[name] = {"MAE": float(err.mean()), "RMSE": float(np.sqrt(np.mean(err**2))),
                        "MAE_by_reference_burden": {k: float(err[subset].mean()) if subset.any() else None
                                                    for k, subset in strata(y).items()},
                        **agreement(y, est)}
    if "selected" in records[0]:
        counts = numeric(records, "selected", limit=72, integer=True)
        report["efficiency"] = efficiency(errors["full"], errors["personalized"], counts, 72)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--references", type=Path, help="Private id,reference CSV with optional selected column")
    args = ap.parse_args()
    try:
        print(json.dumps(verify(references=args.references), indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error) as exc:
        ap.error(str(exc))
