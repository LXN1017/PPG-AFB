"""Train the 11-feature snapshot FCN on supplied participant-level folds, or infer with five folds."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from prv_features import FEATURES


def network():
    return nn.Sequential(nn.Linear(11, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))


def transform(x, median, mean, scale):
    return (torch.where(torch.isfinite(x), x, median) - mean) / scale


def fold_transform(x):
    median = torch.nanquantile(x, .5, dim=0)
    if not torch.isfinite(median).all():
        raise ValueError("At least one feature is undefined throughout the training fold")
    filled = torch.where(torch.isfinite(x), x, median)
    scale, mean = torch.std_mean(filled, dim=0, unbiased=False)
    return median, mean, torch.where(scale > 1e-8, scale, torch.ones_like(scale))


def train(x, labels, folds, out):
    preds = np.zeros(len(labels))
    for fold in range(1, 6):
        torch.manual_seed(41 + fold)
        test, val = folds == fold, folds == fold % 5 + 1
        tr = ~(test | val)
        median, mean, scale = fold_transform(x[tr])
        z = transform(x, median, mean, scale)
        model = network()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.0001)
        best, wait = math.inf, 0
        path = out / f"fold_{fold}.pt"
        for epoch in range(200):
            factor = (epoch+1)/10 if epoch<10 else .5*(1+math.cos(math.pi*(epoch-10)/189))
            optimizer.param_groups[0]["lr"] = .0002*factor
            model.train()
            indices = torch.where(tr)[0]
            for batch in indices[torch.randperm(len(indices))].split(32):
                optimizer.zero_grad()
                F.binary_cross_entropy_with_logits(model(z[batch]).flatten(), labels[batch]).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                loss = float(F.binary_cross_entropy_with_logits(model(z[val]).flatten(), labels[val]))
            if loss < best:
                best, wait = loss, 0
                torch.save(dict(state=model.state_dict(), median=median, mean=mean, scale=scale,
                                features=list(FEATURES), fold=fold, epoch=epoch+1), path)
            else:
                wait += 1
                if wait == 20:
                    break
        preds[test.numpy()] = predict(x[test], path, fold)
    return preds


@torch.inference_mode()
def predict(x, path, fold=None):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if fold is not None and ck.get("fold") != fold:
        raise ValueError("Unexpected test fold in checkpoint")
    if ck["features"] != list(FEATURES):
        raise ValueError("Unexpected feature order in checkpoint")
    if any(ck[k].shape != (len(FEATURES),) or not torch.isfinite(ck[k]).all()
           for k in ("median", "mean", "scale")) or not (ck["scale"] > 0).all():
        raise ValueError("Invalid feature transformation in checkpoint")
    if not all(torch.isfinite(t).all() for t in ck["state"].values()):
        raise ValueError("Non-finite model state")
    model = network().eval()
    model.load_state_dict(ck["state"])
    z = transform(x, ck["median"], ck["mean"], ck["scale"])
    return model(z).flatten().sigmoid().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "ensemble", "replay-oof"])
    parser.add_argument("features", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.features.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({(r["id"],r["segment"]) for r in rows}) != len(rows):
        raise ValueError("Expected one row per unique segment")
    x = torch.tensor([[float(r[k]) if r[k] else np.nan for k in FEATURES] for r in rows], dtype=torch.float32)
    if torch.isinf(x).any():
        raise ValueError("Use an empty field for an undefined feature")
    torch.set_num_threads(1)
    if args.mode != "ensemble":
        folds = torch.tensor([int(r["fold"]) for r in rows])
        if set(folds.tolist()) != set(range(1, 6)) or len({(r["id"],r["fold"]) for r in rows}) != len({r["id"] for r in rows}):
            raise ValueError("Expected five participant-independent folds")
        if args.mode == "train":
            labels = torch.tensor([float(r["label"]) for r in rows])
            if not ((labels == 0) | (labels == 1)).all():
                raise ValueError("Expected binary labels")
            args.models.mkdir(exist_ok=True, parents=True)
            if any(args.models.glob("fold_*.pt")):
                raise ValueError("Use an empty checkpoint directory")
            probs = train(x, labels, folds, args.models)
        else:
            probs = np.zeros(len(rows))
            for fold in range(1,6):
                mask = folds == fold
                probs[mask.numpy()] = predict(x[mask], args.models / f"fold_{fold}.pt", fold)
    else:
        probs = np.mean([predict(x, args.models/f"fold_{f}.pt", f) for f in range(1,6)], axis=0)
    keys = [k for k in ("id","segment","fold","label") if k in rows[0]]
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys + ["probability","fcn"])
        writer.writeheader()
        for row, p in zip(rows, probs):
            writer.writerow({**{k:row[k] for k in keys}, "probability":float(p), "fcn":int(p>=.5)})


if __name__ == "__main__":
    main()
