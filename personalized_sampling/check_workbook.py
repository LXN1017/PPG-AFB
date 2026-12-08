"""Check the saved workbook point estimates without running a fitted policy."""
import argparse
import csv
from pathlib import Path
import numpy as np


def main(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected one row per record")
    for row in rows:
        for key in ("snapshot_72","selected_72"):
            s = row[key]
            if len(s) != 72 or set(s)-{"0","1"}:
                raise ValueError(f"Invalid hourly sequence in {key}")
        if row["selected_72"].count("1") != int(row["count"]):
            raise ValueError("Stored count and mask disagree")
    counts = np.array([int(r["count"]) for r in rows])
    y = np.array([float(r["reference"]) for r in rows])
    p = np.array([float(r["reported_prediction"]) for r in rows])
    e = p-y
    print(f"{len(rows)} records, {counts.sum()} selected, mean {counts.mean():.2f}, SD {counts.std(ddof=1):.2f}")
    print(f"Stored predictions: MAE {abs(e).mean():.8f}, RMSE {np.sqrt((e**2).mean()):.8f}, "
          f"WAPE {100*abs(e).sum()/y.sum():.5f}%, PCC {np.corrcoef(p,y)[0,1]:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    main(parser.parse_args().csv)
