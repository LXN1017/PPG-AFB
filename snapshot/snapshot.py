"""Train the 11-feature snapshot FCN on supplied participant-level folds, or infer with five folds."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from export_folds import assignments_from_rows, read_assignments, write_assignments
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


def fold_digest(assignments):
    # Bind the complete participant map without embedding identifiers in weights.
    payload = json.dumps(sorted(assignments.items()), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def train(x, labels, folds, out, assignments):
    write_assignments(assignments, out / "folds.csv")
    digest = fold_digest(assignments)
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
                                features=list(FEATURES), fold=fold, epoch=epoch+1,
                                folds_sha256=digest), path)
            else:
                wait += 1
                if wait == 20:
                    break
        preds[test.numpy()] = predict(x[test], load_checkpoint(path, fold))
    return preds


def load_checkpoint(path, fold):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if type(ck.get("fold")) is not int or ck["fold"] != fold:
        raise ValueError(f"Checkpoint fold does not match expected fold {fold}")
    if ck.get("features") != list(FEATURES):
        raise ValueError("Unexpected feature order in checkpoint")
    for key in ("median", "mean", "scale"):
        value = ck.get(key)
        if (not torch.is_tensor(value) or value.shape != (len(FEATURES),)
                or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid checkpoint {key}")
    if not (ck["scale"] > 0).all():
        raise ValueError("Expected positive feature scales")
    return ck


def replay(x, folds, assignments, models):
    table = models / "folds.csv"
    if not table.is_file():
        # In the published layout, folds.csv sits beside the weights directory.
        table = models.parent / "folds.csv"
    if not table.is_file():
        raise ValueError("OOF replay requires a reference folds.csv in or beside the models directory")
    reference = read_assignments(table, unique=True)
    # Quality screening can leave some reference participants without a segment.
    if any(reference.get(pid) != fold for pid, fold in assignments.items()):
        raise ValueError("Replay participant or fold does not match the reference fold table")
    checkpoints = {f: load_checkpoint(models / f"fold_{f}.pt", f) for f in range(1, 6)}
    # Legacy checkpoints use the external fold table alone. Never mix both formats.
    if any("folds_sha256" in ck for ck in checkpoints.values()):
        digest = fold_digest(reference)
        if any(ck.get("folds_sha256") != digest for ck in checkpoints.values()):
            raise ValueError("Checkpoint and reference fold table do not match")
    probs = np.zeros(len(x))
    for fold, ck in checkpoints.items():
        mask = folds == fold
        if mask.any():
            probs[mask.numpy()] = predict(x[mask], ck)
    return probs


@torch.inference_mode()
def predict(x, ck):
    model = network().eval()
    model.load_state_dict(ck["state"])
    z = transform(x, ck["median"], ck["mean"], ck["scale"])
    logits = model(z).flatten()
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite snapshot classifier output")
    return logits.sigmoid().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "ensemble", "replay-oof"])
    parser.add_argument("features", type=Path)
    parser.add_argument("models", type=Path, help="Training writes private folds.csv and five checkpoints here")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with args.features.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        required = {"id", "segment", *FEATURES}
        if args.mode != "ensemble":
            required.add("fold")
        if args.mode == "train":
            required.add("label")
        if len(set(header)) != len(header) or not required.issubset(header):
            raise ValueError("Expected distinct columns and all required snapshot fields")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("Unexpected number of fields in a feature row")
    if any(not r[k] or r[k] != r[k].strip() for r in rows for k in ("id", "segment")):
        raise ValueError("Expected nonempty participant and segment identifiers")
    if not rows or len({(r["id"], r["segment"]) for r in rows}) != len(rows):
        raise ValueError("Expected one row per unique segment")
    x = torch.tensor([[float(r[k]) if r[k] else np.nan for k in FEATURES] for r in rows], dtype=torch.float32)
    if torch.isinf(x).any():
        raise ValueError("Use an empty field for an undefined feature")
    torch.set_num_threads(1)
    if args.mode != "ensemble":
        assignments = assignments_from_rows(rows, require_all=args.mode == "train")
        folds = torch.tensor([int(r["fold"]) for r in rows])
        if args.mode == "train":
            labels = torch.tensor([float(r["label"]) for r in rows])
            if not ((labels == 0) | (labels == 1)).all():
                raise ValueError("Expected binary labels")
            args.models.mkdir(exist_ok=True, parents=True)
            if any(args.models.glob("fold_*.pt")) or (args.models / "folds.csv").exists():
                raise ValueError("Use an empty checkpoint directory")
            probs = train(x, labels, folds, args.models, assignments)
        else:
            probs = replay(x, folds, assignments, args.models)
    else:
        probs = np.mean([predict(x, load_checkpoint(args.models / f"fold_{f}.pt", f))
                         for f in range(1, 6)], axis=0)
    keys = [k for k in ("id","segment","fold","label") if k in rows[0]]
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys + ["probability","fcn"])
        writer.writeheader()
        for row, p in zip(rows, probs):
            writer.writerow({**{k:row[k] for k in keys}, "probability":float(p), "fcn":int(p>=.5)})


if __name__ == "__main__":
    main()
