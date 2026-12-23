"""Validate saved masks and predictions, optionally replaying one Bernoulli draw."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from release_io import aligned, binary72, fraction, metrics, predictions, snapshots


def read_inputs(public, inputs):
    fields = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["clinical_features"]
    records = {}
    for src in aligned(inputs, public, "fold", *fields):
        clinical = [src[name] for name in fields]
        if any(value not in ("0", "1") for value in clinical):
            raise ValueError("Expected five binary clinical features")
        records[src["id"]] = (list(map(int, snapshots(src))), list(map(int, clinical)))
    print("Validated input IDs, folds, clinical indicators and hourly snapshots.")
    return records


def replay(public, records, weights, seed):
    import torch
    from personalized_sampling.burden_architecture import Policy, cfg

    ids = sorted(public)
    folds = [int(public[key]["fold"]) for key in ids]
    assignments = json.dumps([ids, folds, cfg["clinical_features"]])
    split_hash = hashlib.sha256(assignments.encode()).hexdigest()
    # The training evaluator advances one generator through the five test folds.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    participants = decisions = 0
    for fold in range(1, 6):
        path = Path(weights) / f"fold_{fold}" / "personalized.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state.get("test_fold") != fold or state.get("strategy") != "personalized"
                or state.get("split_hash", split_hash) != split_hash):
            raise ValueError(f"Checkpoint split or strategy mismatch in {path}")
        policy = Policy(state["gamma"], state["alpha"], state["strategy"]).eval()
        policy.load_state_dict(state["policy"], strict=True)
        if any(not torch.isfinite(v).all() for v in policy.state_dict().values()):
            raise ValueError(f"Nonfinite policy parameters in {path}")
        keys = [key for key, f in zip(ids, folds) if f == fold]
        x = torch.tensor([records[k][0] for k in keys], dtype=torch.long)
        c = torch.tensor([records[k][1] for k in keys], dtype=torch.float32)
        saved = torch.tensor([list(map(int, public[k]["selected_72"])) for k in keys])
        different = policy.hard(x, c, generator=generator)[0] != saved
        participants += int(different.any(dim=1).sum())
        decisions += int(different.sum())
    if decisions:
        raise SystemExit(f"Bernoulli replay with seed {seed} and supplied weights differs "
                         f"from saved masks for {participants} participants ({decisions} decisions).")
    print(f"Bernoulli replay with seed {seed} matches all {len(public)} saved masks.")


def check(path, full, inputs=None, references=None, weights=None, seed=2042):
    if weights is not None and inputs is None:
        raise ValueError("--weights requires --inputs")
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
    if inputs is not None:
        records = read_inputs(public, inputs)
        if weights is not None:
            replay(public, records, weights, seed)
    if weights is None:
        print("Masks not replayed. Supply --inputs and --weights for seeded replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=ROOT / "workbook_personalized.csv")
    parser.add_argument("--full", type=Path, default=ROOT.parent / "full_sampling" / "full_oof.csv")
    parser.add_argument("--references", type=Path, help="External CSV with id and reference")
    parser.add_argument("--inputs", type=Path, help="CSV with id, fold, five clinical indicators and snapshot_72 or h01 to h72")
    parser.add_argument("--weights", type=Path, help="Training output directory with fold_N/personalized.pt")
    parser.add_argument("--seed", type=int, default=2042, help="Seed for one cross-fold replay (default: 2042)")
    args = parser.parse_args()
    if args.weights is not None and args.inputs is None:
        parser.error("--weights requires --inputs")
    check(args.csv, args.full, args.inputs, args.references, args.weights, args.seed)
