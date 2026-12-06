"""Recalculate Table IV from its confusion counts and check the Table II FCN row."""
import csv
from itertools import product
from pathlib import Path


DATA = Path(__file__).resolve().parent.parent / "data"
TEST_LABELS = {"MIMIC-IV": (162, 412), "Clinical Wristband": (1251, 7389)}
COUNTS = ("TP", "FN", "FP", "TN")
METRICS = ("ACC (%)", "SEN (%)", "SPE (%)")


def read_table(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    snapshot_rows = read_table("table_2_snapshot_methods.csv")
    references = [row for row in snapshot_rows if row["Method"] == "FCN (Ours)"]
    if len(references) != 1:
        raise ValueError("Expected exactly one FCN reference row in Table II")

    seen = set()
    print("Train -> test | segments | predicted AF / non-AF | ACC / SEN / SPE (%)")
    for row in read_table("table_4_external_classification.csv"):
        train, test = key = (row["Training dataset"], row["Testing dataset"])
        if train not in TEST_LABELS or test not in TEST_LABELS or key in seen:
            raise ValueError(f"Unexpected or duplicate cohort combination: {key}")
        seen.add(key)
        tp, fn, fp, tn = counts = tuple(int(row[col]) for col in COUNTS)
        af, nsr = tp + fn, fp + tn
        if min(counts) < 0 or (af, nsr) != TEST_LABELS[test]:
            raise ValueError(f"{key}: confusion counts disagree with test cohort")
        if (af, nsr) != (int(row["AF"]), int(row["NSR"])):
            raise ValueError(f"{key}: AF/NSR columns disagree with confusion counts")
        rates = (100 * (tp + tn) / (af + nsr), 100 * tp / af, 100 * tn / nsr)
        display = tuple(f"{value:.2f}" for value in rates)
        if display != tuple(row[col] for col in METRICS):
            raise ValueError(f"{key}: expected ACC, SEN, SPE of {display}")
        if train == test == "MIMIC-IV":
            for col in COUNTS + METRICS:
                if row[col] != references[0][col]:
                    raise ValueError(f"Table II FCN and Table IV disagree on {col}")
        print(f"{train} -> {test} | {af + nsr} | {tp + fp} / {fn + tn} | "
              + " / ".join(display))
    if seen != set(product(TEST_LABELS, repeat=2)):
        raise ValueError("Table IV is missing a train/test combination")


if __name__ == "__main__":
    main()
