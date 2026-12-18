"""Check stored masks and predictions. No fitted policy is used."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from release_io import aligned, binary72, fraction, metrics, predictions, snapshots


def audit_second_hour(public, inputs):
    # Hour 1 is always selected. At hour 2 the gap is constant and
    # normalized history is the first observation for any positive decay.
    decisions = defaultdict(list)
    for row, src in zip(public.values(), aligned(inputs, public, "hatch")):
        h = float(src["hatch"])
        if not h.is_integer() or not 0 <= h <= 7:
            raise ValueError("Invalid HATCH score")
        key = (row["fold"], h, snapshots(src)[0])
        decisions[key].append(row["selected_72"][1])
    inconsistent = [x for x in decisions.values() if len(set(x)) > 1]
    minimum = sum(min(x.count("0"), x.count("1")) for x in inconsistent)
    print(f"Hour 2 within-fold groups {len(decisions)}, conflicts {len(inconsistent)}, "
          f"participants in conflicting groups {sum(map(len, inconsistent))}, "
          f"minimum inconsistent decisions {minimum}")
    return minimum


def check(path, full, inputs=None, references=None):
    public, _, saved = predictions(path, "reported_prediction", "selected_72")
    full_rows = aligned(full, public, "fold", "full_prediction")
    fraction(full_rows, "full_prediction")
    masks = [binary72(r["selected_72"]) for r in public.values()]
    if any(s[0] != "1" for s in masks):
        raise ValueError("Each participant must have an initial measurement")
    counts = np.array([s.count("1") for s in masks])
    print(f"{len(public)} records with matching IDs and folds, {counts.sum()} selected, "
          f"mean {counts.mean():.2f}, SD {counts.std(ddof=1):.2f}")
    if references is not None:
        print("Saved personalized predictions")
        metrics(references, public, saved)
    if inputs is not None and audit_second_hour(public, inputs):
        raise SystemExit("Deterministic policy consistency check failed at hour 2.")
    if inputs is None:
        print("Policy consistency not checked. Supply --inputs for the hour 2 audit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=ROOT / "workbook_personalized.csv")
    parser.add_argument("--full", type=Path, default=ROOT.parent / "full_sampling" / "full_oof.csv")
    parser.add_argument("--references", type=Path, help="External CSV with id and reference")
    parser.add_argument("--inputs", type=Path, help="External CSV with id, hatch and snapshot_72 or h01 to h72")
    args = parser.parse_args()
    check(args.csv, args.full, args.inputs, args.references)
