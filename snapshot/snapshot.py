"""Within-dataset FCN cross-validation and single-model cross-dataset inference."""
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
if __package__:
    from .export_folds import assignments_from_rows, read_assignments, write_assignments
    from .prv_features import FEATURES
else:
    from export_folds import assignments_from_rows, read_assignments, write_assignments
    from prv_features import FEATURES


def network(n_features=len(FEATURES)):
    return nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))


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


def fit(x, labels, tr, val, path, seed, features, **metadata):
    """Fit preprocessing on the training set and select the epoch by validation BCE."""
    if not tr.any() or not val.any() or (tr & val).any():
        raise ValueError("Training and validation must be nonempty and disjoint")
    torch.manual_seed(seed)
    median, mean, scale = fold_transform(x[tr])
    z = transform(x, median, mean, scale)
    model = network(len(features))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.0001)
    best, wait = math.inf, 0
    indices = torch.where(tr)[0]
    for epoch in range(200):
        factor = (epoch+1)/10 if epoch<10 else .5*(1+math.cos(math.pi*(epoch-10)/189))
        optimizer.param_groups[0]["lr"] = .0002*factor
        model.train()
        for batch in indices[torch.randperm(len(indices))].split(32):
            optimizer.zero_grad()
            F.binary_cross_entropy_with_logits(model(z[batch]).flatten(), labels[batch]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = float(F.binary_cross_entropy_with_logits(model(z[val]).flatten(), labels[val]))
        if not math.isfinite(loss):
            raise ValueError("Non-finite validation loss")
        if loss < best:
            best, wait = loss, 0
            torch.save(dict(state=model.state_dict(), median=median, mean=mean, scale=scale,
                            features=list(features), epoch=epoch+1, seed=seed, **metadata), path)
        else:
            wait += 1
            if wait == 20:
                break


def train(x, labels, folds, out, assignments, features=FEATURES):
    write_assignments(assignments, out / "folds.csv")
    digest = fold_digest(assignments)
    preds = np.zeros(len(labels))
    for fold in range(1, 6):
        test, val = folds == fold, folds == fold % 5 + 1
        tr = ~(test | val)
        path = out / f"fold_{fold}.pt"
        fit(x, labels, tr, val, path, 41+fold, features, fold=fold, folds_sha256=digest)
        preds[test.numpy()] = predict(x[test], load_checkpoint(path, fold, features))
    return preds


def load_checkpoint(path, fold, features=FEATURES):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if fold is None:
        if ck.get("protocol") != "cross-dataset" or "fold" in ck:
            raise ValueError("Expected a single source-trained model")
    elif type(ck.get("fold")) is not int or ck["fold"] != fold:
        raise ValueError(f"Checkpoint fold does not match expected fold {fold}")
    if ck.get("features") != list(features):
        raise ValueError("Unexpected feature order in checkpoint")
    for key in ("median", "mean", "scale"):
        value = ck.get(key)
        if (not torch.is_tensor(value) or value.shape != (len(features),)
                or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid checkpoint {key}")
    if not (ck["scale"] > 0).all():
        raise ValueError("Expected positive feature scales")
    return ck


def replay(x, folds, assignments, models, features=FEATURES):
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
    checkpoints = {f: load_checkpoint(models / f"fold_{f}.pt", f, features) for f in range(1, 6)}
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
    model = network(len(ck["features"])).eval()
    model.load_state_dict(ck["state"])
    z = transform(x, ck["median"], ck["mean"], ck["scale"])
    logits = model(z).flatten()
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite snapshot classifier output")
    return logits.sigmoid().numpy()


def source_split(ids, table=None, seed=42):
    """Return one role per participant, optionally from a supplied source partition."""
    ids = sorted(set(ids))
    if table is None:
        if len(ids) < 5:
            raise ValueError("At least five participants are needed for the 4:1 source split")
        order = np.random.default_rng(seed).permutation(len(ids))
        validation = {ids[i] for i in order[:round(len(ids)/5)]}
        return {pid: "validation" if pid in validation else "train" for pid in ids}
    split = {}
    with table.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "partition"]:
            raise ValueError("Expected source partition columns id,partition")
        for row in reader:
            pid = row["id"]
            if (None in row or not pid or pid.strip() != pid or pid in split
                    or row["partition"] not in {"train", "validation"}):
                raise ValueError("Expected exactly one train or validation assignment per ID")
            split[pid] = row["partition"]
    # A partition made before SQI screening can include participants without retained segments.
    if not set(ids).issubset(split) or abs(list(split.values()).count("validation") - len(split)/5) >= 1:
        raise ValueError("Expected a participant-level 4:1 source split covering every source ID")
    return split


def train_cross(rows, x, labels, out, split, seed=42):
    path = out / "source_split.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "partition"])
        writer.writerows(sorted(split.items()))
    val = torch.tensor([split[r["id"]] == "validation" for r in rows])
    fit(x, labels, ~val, val, out / "source.pt", seed, FEATURES, protocol="cross-dataset",
        split_sha256=fold_digest(split))


def predict_cross(rows, x, models):
    split = source_split([], models / "source_split.csv")
    if any(r["id"] in split for r in rows):
        raise ValueError("Source and target must use disjoint participant IDs")
    ck = load_checkpoint(models / "source.pt", None)
    if ck.get("split_sha256") != fold_digest(split):
        raise ValueError("Source partition and checkpoint do not match")
    return predict(x, ck)


def read_features(path, features=FEATURES, *, training=False, require_folds=False):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        required = {"id", "segment", *features}
        if require_folds:
            required.add("fold")
        if training:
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
    x = torch.tensor([[float(r[k]) if r[k] else np.nan for k in features] for r in rows], dtype=torch.float32)
    if torch.isinf(x).any():
        raise ValueError("Use an empty field for an undefined feature")
    labels = None
    if training:
        labels = torch.tensor([float(r["label"]) for r in rows])
        if not ((labels == 0) | (labels == 1)).all():
            raise ValueError("Expected binary labels")
    return rows, x, labels


def hourly_sequences(rows, probs):
    """Map one-based monitoring hours to complete FCN snapshot sequences."""
    hours = {}
    for row, p in zip(rows, probs, strict=True):
        hour = int(row["segment"])
        by_hour = hours.setdefault(row["id"], {})
        if not 1 <= hour <= 72 or hour in by_hour:
            raise ValueError("Expected one measurement per hour, numbered 1 through 72")
        by_hour[hour] = str(int(p >= .5))
    if any(len(h) != 72 for h in hours.values()):
        raise ValueError("Each participant must have 72 hourly recordings")
    return {pid: "".join(h[i] for i in range(1, 73)) for pid, h in hours.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "replay-oof", "train-cross", "predict-cross"])
    parser.add_argument("features", type=Path)
    parser.add_argument("models", type=Path, help="Private directory for checkpoints and participant assignments")
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", type=Path, help="Target features for train-cross")
    parser.add_argument("--partition", type=Path, help="Existing source ID assignments for train-cross")
    parser.add_argument("--seed", type=int, default=42, help="Cross-dataset seed for training and automatic partitioning")
    parser.add_argument("--hourly", type=Path, help="Write id,snapshot_72 for complete target wristband series")
    ablation = parser.add_mutually_exclusive_group()
    ablation.add_argument("--drop-feature", choices=FEATURES)
    ablation.add_argument("--with-vlf", action="store_true", help="Train or replay the 12-feature comparison")
    args = parser.parse_args()
    training = args.mode in ("train", "train-cross")
    cross = args.mode.endswith("-cross")
    if (args.mode == "train-cross") != bool(args.target):
        parser.error("--target is required exclusively with train-cross")
    if args.mode != "train-cross" and (args.partition or args.seed != 42):
        parser.error("--partition and --seed apply to train-cross only")
    if cross and (args.drop_feature or args.with_vlf):
        parser.error("Feature ablations use the within-dataset folds")
    if args.hourly and (not cross or args.hourly.resolve() == args.output.resolve()):
        parser.error("--hourly requires cross-dataset inference and a separate output file")
    for path in (args.output, args.hourly):
        if path and path.exists():
            raise FileExistsError(path)
    features = tuple(k for k in FEATURES if k != args.drop_feature)
    if args.with_vlf:
        features += ("VLF",)
    torch.set_num_threads(1)
    rows, x, labels = read_features(args.features, features, training=training, require_folds=not cross)
    if training:
        args.models.mkdir(exist_ok=True, parents=True)
        if any(args.models.iterdir()):
            raise ValueError("Use an empty checkpoint directory")
    if cross:
        if training:
            split = source_split([r["id"] for r in rows], args.partition, args.seed)
            target, target_x, _ = read_features(args.target)
            if any(r["id"] in split for r in target):
                raise ValueError("Source and target must use disjoint participant IDs")
            train_cross(rows, x, labels, args.models, split, args.seed)
            rows, x = target, target_x
        probs = predict_cross(rows, x, args.models)
    else:
        assignments = assignments_from_rows(rows, require_all=training)
        folds = torch.tensor([int(r["fold"]) for r in rows])
        if training:
            probs = train(x, labels, folds, args.models, assignments, features)
        else:
            probs = replay(x, folds, assignments, args.models, features)
    if args.hourly:
        sequences = hourly_sequences(rows, probs)
        with args.hourly.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "snapshot_72"])
            writer.writerows(sorted(sequences.items()))
    keys = [k for k in ("id", "segment", "fold", "label") if k in rows[0]]
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys + ["probability", "fcn"])
        writer.writeheader()
        for row, p in zip(rows, probs, strict=True):
            writer.writerow({**{k:row[k] for k in keys}, "probability":float(p), "fcn":int(p>=.5)})


if __name__ == "__main__":
    main()
