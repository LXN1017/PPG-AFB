"""Replay the archived full-sampling encoder on sample rows in its five held-out folds."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


class FullEncoder(nn.Module):
    """Parameter names match the released five state dictionaries."""
    def __init__(self):
        super().__init__()
        self.state = nn.Embedding(2, 128)
        self.missing = nn.Parameter(torch.zeros(128))
        self.register_buffer("position", torch.zeros(72, 128))
        layer = nn.TransformerEncoderLayer(128, 8, 512, dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, 6, enable_nested_tensor=False)
        self.head = nn.Linear(128, 1)

    def forward(self, states):
        encoded = self.transformer(self.state(states) + self.position)
        return self.head(encoded[:, -1]).squeeze(-1).sigmoid()


@torch.inference_mode()
def replay(path, weights):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected one row per record")
    folds = np.array([int(r["fold"]) for r in rows])
    if set(folds) != set(range(1, 6)):
        raise ValueError("Expected held-out folds 1 through 5")
    x = np.array([[int(r[f"h{i:02}"]) for i in range(1, 73)] for r in rows])
    if not np.isin(x, [0, 1]).all():
        raise ValueError("Expected 72 binary hourly snapshots per row")
    predictions = np.empty(len(rows))
    model = FullEncoder().eval()
    for fold in range(1, 6):
        model.load_state_dict(torch.load(weights / f"fold_{fold}.pt", map_location="cpu", weights_only=True))
        predictions[folds == fold] = model(torch.tensor(x[folds == fold], dtype=torch.long)).numpy()
    saved = np.array([float(r["full_prediction"]) for r in rows])
    np.testing.assert_allclose(predictions, saved, atol=2e-6, rtol=0)
    y = np.array([float(r["reference"]) for r in rows])
    error = predictions - y
    print(f"Records {len(y)}, maximum replay difference {abs(predictions-saved).max():.3g}")
    print(f"MAE {np.abs(error).mean():.8f}, RMSE {np.sqrt((error**2).mean()):.8f}, "
          f"WAPE {100*np.abs(error).sum()/y.sum():.5f}%, PCC {np.corrcoef(predictions,y)[0,1]:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/full_sampling")
    args = parser.parse_args()
    torch.set_num_threads(2)
    replay(args.csv, args.weights)
