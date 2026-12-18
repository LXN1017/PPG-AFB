"""Check full-sampling weights and optionally replay with separately held inputs."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from release_io import aligned, metrics, predictions, snapshots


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
def replay(path, weights, inputs=None, references=None):
    public, folds, saved = predictions(path, "full_prediction")
    model = FullEncoder().eval()
    if inputs is not None:
        x = torch.tensor([[int(c) for c in snapshots(r)] for r in aligned(inputs, public)],
                         dtype=torch.long)
        replayed = np.empty(len(public))
    for fold in range(1, 6):
        state = torch.load(weights / f"fold_{fold}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        if not all(torch.isfinite(v).all() for v in state.values()):
            raise ValueError("Non-finite checkpoint")
        if inputs is not None:
            take = folds == fold
            replayed[take] = model(x[torch.from_numpy(take)]).numpy()
    print(f"{len(public)} held-out rows and five compatible full-sampling checkpoints")
    if inputs is not None:
        delta = abs(replayed - saved)
        print(f"Maximum absolute difference from saved predictions {delta.max():.3g}")
        if not np.all(delta <= 2e-6):
            raise ValueError("Replay disagrees with the saved predictions")
    else:
        print("Replay skipped. Supply --inputs to check predictions.")
    if references is not None:
        print("Replayed predictions" if inputs is not None else "Saved predictions")
        metrics(references, public, replayed if inputs is not None else saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=ROOT / "full_oof.csv")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--inputs", type=Path, help="External CSV with id and snapshot_72 or h01 to h72")
    parser.add_argument("--references", type=Path, help="External CSV with id and reference")
    args = parser.parse_args()
    torch.set_num_threads(2)
    replay(args.csv, args.weights, args.inputs, args.references)
