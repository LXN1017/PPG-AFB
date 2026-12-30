"""Check parameters or evaluate external 72-hour inputs with a selected full model."""
import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from personalized_sampling.train_burden import load_full, make_model
from release_io import load_csv, metrics, snapshots


@torch.inference_mode()
def replay(weights, inputs=None, references=None, fold=None):
    if references and not inputs:
        raise ValueError("Supply --inputs for evaluation")
    if inputs and fold is None:
        raise ValueError("Choose --fold to use one checkpoint for external inputs")
    for k in ([fold] if fold is not None else range(1, 6)):
        state = load_full(weights / f"fold_{k}.pt")
        model = make_model("full").eval()
        model.load_state_dict(state)
        print(f"Full model {k} loaded.")
    if inputs:
        data = load_csv(inputs)
        x = torch.tensor([list(map(int, snapshots(r))) for r in data.values()], dtype=torch.long)
        pred = model(x, torch.ones_like(x)).numpy()
        if references:
            metrics(references, data, pred)
        else:
            print(f"Evaluated {len(pred)} sequences, mean burden {pred.mean():.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--inputs", type=Path, help="CSV with id and snapshot_72 or h01 to h72")
    parser.add_argument("--references", type=Path, help="CSV with id and reference fraction")
    args = parser.parse_args()
    torch.set_num_threads(2)
    replay(args.weights, args.inputs, args.references, args.fold)
