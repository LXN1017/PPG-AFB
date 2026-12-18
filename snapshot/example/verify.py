"""Regenerate the software example and verify fold assignments and FCN replay."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
import torch

from generate import generate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from snapshot_features import convert, FEATURES
from snapshot import train, predict
from export_folds import export


def run(folder, retrain):
    generate(folder)
    convert(folder/"intervals.csv", folder/"features.csv")
    export(folder/"features.csv", folder/"folds.csv", expected=120)
    if (folder/"folds.csv").read_text() != (HERE/"folds.csv").read_text():
        raise ValueError("Example fold assignment mismatch")
    with (folder/"features.csv").open(newline="", encoding="utf8") as stream:
        data = list(csv.DictReader(stream))
    if len(data) != 600 or len({(r["id"], r["segment"]) for r in data}) != 600:
        raise ValueError("Example must have 600 distinct segments")
    x = torch.tensor([[float(r[k]) if r[k] else np.nan for k in FEATURES] for r in data],
                     dtype=torch.float32)
    y = torch.tensor([float(r["label"]) for r in data], dtype=torch.float32)
    folds = torch.tensor([int(r["fold"]) for r in data])
    probs = np.full(len(data), np.nan)
    for fold in range(1, 6):
        subset = folds == fold
        probs[subset.numpy()] = predict(x[subset], HERE/"weights"/f"fold_{fold}.pt", fold)
    if not np.all((probs >= 0) & (probs <= 1)):
        raise ValueError("Invalid predictions")
    print("Synthetic example verified. Replayed 600 segments with five FCNs.")
    if retrain:
        estimated = train(x, y, folds, folder)
        difference = np.max(np.abs(probs - estimated))
        print(f"Maximum retraining difference in predicted probabilities {difference:.8g}")
        np.testing.assert_allclose(probs, estimated, atol=2e-6, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="Check training on the same software stack")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory() as temporary:
        run(Path(temporary), args.retrain)
