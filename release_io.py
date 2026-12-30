"""Read public predictions and optional, separately held evaluation inputs."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np


def load_csv(path, *required):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not {"id", *required} <= set(header):
            raise ValueError("Missing or duplicate CSV columns in " + Path(path).name)
        data = {}
        for r in reader:
            key = r["id"]
            if not key or key.strip() != key or key in data or None in r or None in r.values():
                raise ValueError("Expected one complete row per unique participant ID")
            data[key] = r
    if not data:
        raise ValueError("Empty CSV")
    return data


def aligned(path, public, *required):
    other = load_csv(path, *required)
    if other.keys() != public.keys():
        raise ValueError("Input IDs do not match prediction IDs")
    if any("fold" in other[k] and other[k]["fold"] != public[k]["fold"] for k in public):
        raise ValueError("Participant fold mismatch")
    return [other[k] for k in public]


def fraction(rows, name):
    values = np.array([float(r[name]) for r in rows])
    if not ((0 <= values) & (values <= 1)).all():
        raise ValueError(f"{name} must contain finite fractions in [0, 1]")
    return values


def predictions(path, column, *required):
    public = load_csv(path, "fold", column, *required)
    folds = np.array([int(r["fold"]) for r in public.values()])
    if Counter(folds) != {fold: 24 for fold in range(1, 6)}:
        raise ValueError("Expected 24 held-out participants per fold in the public release")
    return public, folds, fraction(public.values(), column)


def binary72(s):
    if len(s) != 72 or set(s) - {"0", "1"}:
        raise ValueError("Expected a 72-character binary string")
    return s


def snapshots(row):
    if "snapshot_72" in row:
        return binary72(row["snapshot_72"])
    hourly = [row.get(f"h{i:02}") for i in range(1, 73)]
    if any(x not in ("0", "1") for x in hourly):
        raise ValueError("Expected snapshot_72 or 72 binary h01 to h72 fields")
    return "".join(hourly)


def metrics(path, public, values):
    y = fraction(aligned(path, public, "reference"), "reference")
    e = values - y
    pcc = np.corrcoef(values, y)[0, 1] if np.ptp(y) and np.ptp(values) else np.nan
    denominator = values.var() + y.var() + (values.mean() - y.mean())**2
    cov = np.mean((values - values.mean()) * (y - y.mean()))
    ccc = 2 * cov / denominator if denominator else np.nan
    print(f"MAE {abs(e).mean():.8f}, RMSE {np.sqrt((e**2).mean()):.8f}, "
          f"PCC {pcc:.6f}, CCC {ccc:.6f}")
