"""Train or replay held-out AF burden estimators on CPU."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__:
    from .budgets import hourly_quotas, nonadaptive_mask, participant_budgets
    from .burden_architecture import Burden, Policy, cfg
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from budgets import hourly_quotas, nonadaptive_mask, participant_budgets
    from burden_architecture import Burden, Policy, cfg

from provenance import FEATURES, POINTS, SOURCE, feature_metadata


ADAPTIVE = {"personalized", "personalized_single", "static", "dynamic"}
NONADAPTIVE = {"uniform", "random"}
FULL = {"full", "full_mse", "full_nope", "full_single"}


def make_model(strategy):
    if strategy not in ADAPTIVE | NONADAPTIVE | FULL:
        raise ValueError(f"Unknown strategy {strategy}")
    heads = 1 if strategy in ("full_single", "personalized_single") else cfg["attention_heads"]
    return Burden(heads=heads, positional_encoding=strategy != "full_nope")


def make_policy(strategy):
    return Policy(strategy="personalized" if strategy == "personalized_single" else strategy)


def validate_prior(state):
    if state.get("hatch_total"):
        raise ValueError("A total-score checkpoint cannot be used with the five-feature policy")
    if state.get("clinical_feature_names", list(FEATURES)) != list(FEATURES):
        raise ValueError("Unexpected clinical feature order")
    if state.get("strategy") != "dynamic":
        prior = state["policy"].get("w_prior")
        if not torch.is_tensor(prior) or prior.shape != (len(FEATURES),):
            raise ValueError("Expected five independent clinical prior coefficients")


def loss_weights(strata, weighted=True):
    """Compute Eq. (5) once per split from the training participants alone."""
    if not weighted:
        return torch.ones_like(strata, dtype=torch.float32)
    sizes = torch.bincount(strata, minlength=3)
    if not sizes.all():
        raise ValueError("Every training split must contain all three burden strata")
    return len(strata) / (3. * sizes[strata])


def split_digest(ids, folds):
    assignments = json.dumps([ids, folds, cfg["clinical_features"]])
    return hashlib.sha256(assignments.encode()).hexdigest()


class Cohort:
    def __init__(self, path, *, full_only=False):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        ids = [str(key) for key in data["ids"]]
        n = len(ids)
        if (len(set(ids)) != n or any(not key or key != key.strip() for key in ids)
                or any(not isinstance(k, (str, int)) for k in data["ids"])):
            raise ValueError("Expected unique participant IDs")
        # A fixed order makes seeded replay independent of input row order.
        order = sorted(range(n), key=ids.__getitem__)
        self.ids = [ids[i] for i in order]

        def array(key, *shape):
            values = torch.as_tensor(data[key], dtype=torch.float64)
            if values.shape != (n, *shape) or not torch.isfinite(values).all():
                raise ValueError(f"Invalid shape or nonfinite values in {key}")
            return values[order]

        x = array("x", 72)
        if not torch.all((x == 0) | (x == 1)):
            raise ValueError("Expected binary snapshots")
        self.x = x.long()
        self.feature_source = data.get("feature_source", "provided")
        if not full_only:
            if "clinical_features" not in data:
                raise ValueError("Personalized sampling requires five binary clinical features per ID")
            if (tuple(cfg["clinical_features"]) != FEATURES or
                    data.get("clinical_feature_names", list(FEATURES)) != list(FEATURES)):
                raise ValueError("Unexpected clinical feature order")
            self.feature_metadata = feature_metadata(data)
            c = array("clinical_features", len(FEATURES))
            if not torch.all((c == 0) | (c == 1)):
                raise ValueError("Expected five binary clinical indicators")
            self.c = c.float()
            # Only the five columns enter the prior. The total supports stratified reporting.
            self.hatch = c.long() @ torch.tensor(POINTS)
            if "hatch" in data and not torch.equal(self.hatch, array("hatch")):
                raise ValueError("HATCH totals disagree with the five clinical features")
        self.y = array("y")
        if torch.any((self.y < 0) | (self.y > 1)):
            raise ValueError("Expected reference burden fractions")
        self.groups = (self.y >= .05).long() + (self.y > .20).long()
        folds = array("fold")
        if set(folds.tolist()) != set(range(1, 6)):
            raise ValueError("Expected all five participant folds, numbered 1 to 5")
        self.folds = folds.long()
        self.split_hash = split_digest(self.ids, self.folds.tolist())

    def split(self, fold):
        test = self.folds == fold
        val = self.folds == fold % 5 + 1
        return tuple(torch.where(v)[0] for v in (~(test | val), val, test))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng(seed):
    return torch.Generator().manual_seed(seed)


def learning_rate(epoch):
    warmup = cfg["warmup_epochs"]
    if epoch < warmup:
        return (epoch + 1) / warmup
    phase = (epoch - warmup) / max(1, cfg["epochs"] - warmup - 1)
    return .5 * (1 + math.cos(math.pi * phase))


def fit(data, fold, strategy, seed, *, initial=None, counts=None, epochs=None):
    seed_all(seed)
    train, val, _ = data.split(fold)
    if ((strategy in ADAPTIVE) != (initial is not None)
            or (strategy in NONADAPTIVE) != (counts is not None)):
        raise ValueError("Incorrect initialization or measurement budget for this strategy")
    model = make_model(strategy)
    policy = None
    cost = 0.
    if initial is not None:
        model.load_state_dict(initial)
        with torch.no_grad():
            model.missing.copy_(model.states.weight.mean(0))
        policy = make_policy(strategy)
        cost = cfg["sampling_cost"]
    params = list(model.parameters())
    if policy is not None:
        params.extend(policy.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, learning_rate)
    weights = loss_weights(data.groups[train], weighted=strategy != "full_mse")
    train_rng = rng(seed)

    def mask(idx, training):
        if policy is not None:
            if training:
                return policy(data.x[idx], data.c[idx])
            return policy.hard(data.x[idx], data.c[idx])[0]
        if counts is not None:
            return nonadaptive_mask(strategy, counts[idx], train_rng if training else rng(seed))
        return torch.ones_like(data.x[idx], dtype=torch.float32)

    best, wait, state = math.inf, 0, None
    for epoch in range(epochs or cfg["epochs"]):
        model.train()
        if policy is not None:
            policy.train()
        for batch in torch.randperm(len(train)).split(cfg["batch_size"]):
            idx = train[batch]
            p = mask(idx, True)
            error = model(data.x[idx], p) - data.y[idx].float()
            loss = (weights[batch] * error.square()).mean() + cost * p.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg["clip_norm"], error_if_nonfinite=True)
            opt.step()
        scheduler.step()
        model.eval()
        if policy is not None:
            policy.eval()
        with torch.no_grad():
            selected = mask(val, False)
            mse = float((model(data.x[val], selected) - data.y[val]).square().mean())
            rate = float(selected.mean())
            score = mse + cost * rate
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation objective")
        if score < best - 1e-10:
            best, wait = score, 0
            state = dict(model=copy.deepcopy(model.state_dict()), seed=seed,
                         epoch=epoch + 1, score=score, val_mse=mse, val_rate=rate)
            if policy is not None:
                state.update(policy=copy.deepcopy(policy.state_dict()), gamma=policy.gamma,
                             clinical_feature_names=list(FEATURES),
                             **data.feature_metadata,
                             alpha=policy.alpha, sampling_cost=cost, threshold=policy.threshold)
            if counts is not None:
                state["budget"] = int(counts.sum())
        else:
            wait += 1
            if wait >= cfg["early_stop_patience"]:
                break
    return state


def load_full(path):
    """Read a parameters-only export for full-sampling inference."""
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if not all(torch.isfinite(t).all() for t in weights.values()):
        raise ValueError("Invalid full-sampling weights")
    Burden().load_state_dict(weights, strict=True)
    return weights


def checkpoint(data, args, fold, strategy, *, initial=None, counts=None):
    identity = dict(split_hash=data.split_hash, test_fold=fold, strategy=strategy)
    if strategy in ADAPTIVE and data.feature_source == SOURCE:
        identity.update(data.feature_metadata)
    filename = Path(f"fold_{fold}") / f"{strategy}.pt"
    seed = cfg["fold_seeds"][fold - 1]
    if args.evaluate_only:
        state = torch.load(args.evaluate_only / filename, map_location="cpu", weights_only=True)
        if strategy in ADAPTIVE and state.get("feature_source", "provided") != data.feature_source:
            raise ValueError("Checkpoint clinical feature source mismatch")
        if any(state.get(k) != v for k, v in identity.items()):
            raise ValueError(f"Checkpoint split or strategy mismatch in {filename}")
        if counts is not None and state.get("budget") != int(counts.sum()):
            raise ValueError(f"Checkpoint budget mismatch in {filename}")
        return state

    if strategy == "full" and args.full_weights:
        path = args.full_weights / filename
        state = torch.load(path, map_location="cpu", weights_only=True)
        if any(state.get(k) != v for k, v in identity.items()) or state.get("seed") != seed:
            raise ValueError("Training folds or configuration differ from full-sampling run")
        restore(state)
    else:
        if strategy in ADAPTIVE:
            seed += 1000
        state = fit(data, fold, strategy, seed, initial=initial, counts=counts)
    state.update(identity)
    with (args.output / filename).open("xb") as file:
        torch.save(state, file)
    return state


def restore(state):
    model = make_model(state["strategy"]).eval()
    model.load_state_dict(state["model"], strict=True)
    policy = None
    if state["strategy"] in ADAPTIVE:
        if state.get("alpha") != 1. or any(state.get(k) != cfg[k] for k in
                                           ("gamma", "threshold", "sampling_cost")):
            raise ValueError("Checkpoint does not match the fixed sampling policy")
        validate_prior(state)
        policy = make_policy(state["strategy"]).eval()
        policy.load_state_dict(state["policy"], strict=True)
    for module in (model, policy):
        if module is not None and any(not torch.isfinite(v).all() for v in module.state_dict().values()):
            raise ValueError("Nonfinite checkpoint tensors")
    return model, policy


def random_streams():
    """Only the random non-adaptive baseline has repeated test predictions."""
    return [rng(cfg["random_seed_start"] + r) for r in range(cfg["random_repetitions"])]


@torch.no_grad()
def evaluate(data, rows, idx, state, *, counts=None, quotas=None, streams=None):
    model, policy = restore(state)
    x = data.x[idx]
    c = data.c[idx] if policy is not None else None
    strategy = state["strategy"]
    name = strategy
    if quotas is not None:
        if strategy not in ("static", "dynamic"):
            raise ValueError("Fold-hour quotas apply to the matched ablations only")
        name += "_matched"
    if strategy == "random":
        if streams is None or len(streams) != cfg["random_repetitions"]:
            raise ValueError("Supply an RNG for each random baseline repetition")
    else:
        if streams is not None:
            raise ValueError("Only the random baseline uses repeated inference")
        streams = [rng(cfg["fold_seeds"][state["test_fold"] - 1]) if quotas is not None else None]
    for r, stream in enumerate(streams, 1):
        if policy is not None:
            mask = policy.hard(x, c, rng=stream, quotas=quotas)[0]
        elif strategy in NONADAPTIVE:
            mask = nonadaptive_mask(strategy, counts[idx], stream)
        else:
            mask = torch.ones_like(x, dtype=torch.float32)
        predictions = model(x, mask)
        suffix = f"__rep{r}" if strategy == "random" else ""
        count_name = "selected" if name == "personalized" else name + "_count"
        for j, i in enumerate(idx.tolist()):
            rows[i][name + suffix] = float(predictions[j])
            if strategy not in FULL:
                rows[i][count_name + suffix] = int(mask[j].sum())
            if name == "personalized":
                rows[i]["selected_72"] = "".join(map(str, mask[j].long().tolist()))
    if strategy == "personalized":
        return mask.long().sum(0)


def run(args):
    data = Cohort(args.input, full_only=args.full_only)
    if args.budget is not None and not len(data.ids) <= args.budget <= 72 * len(data.ids):
        raise ValueError("Budget must allow 1 to 72 measurements per participant")
    if args.benchmark:
        start = time.monotonic()
        full = fit(data, 1, "full", 42, epochs=3)
        fit(data, 1, "personalized", 1042, initial=full["model"], epochs=3)
        print("Benchmark seconds", time.monotonic() - start)
        return

    if args.output is None:
        raise ValueError("Specify an empty output directory via --output or AF_RERUN_OUTPUT")
    out = args.output.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Select an output directory outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}")
    if args.full_only:
        values = [dict(id=key, fold=int(data.folds[i]), reference=float(data.y[i]))
                  for i, key in enumerate(data.ids)]
        for fold in range(1, 6):
            if not args.evaluate_only:
                (out / f"fold_{fold}").mkdir()
            _, _, idx = data.split(fold)
            state = checkpoint(data, args, fold, "full")
            evaluate(data, values, idx, state)
            print("Full sampling, held-out fold", fold, "selected epoch", state["epoch"], flush=True)
        with (out / "full_oof.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "fold", "reference", "full"])
            writer.writeheader()
            writer.writerows(values)
        return
    rows = [dict(id=key, fold=int(data.folds[i]), reference=float(data.y[i]),
                 hatch=int(data.hatch[i])) for i, key in enumerate(data.ids)]
    totals = []
    ablations = {}
    for fold in range(1, 6):
        if not args.evaluate_only:
            (out / f"fold_{fold}").mkdir()
        _, _, idx = data.split(fold)
        full = checkpoint(data, args, fold, "full")
        evaluate(data, rows, idx, full)
        personal = checkpoint(data, args, fold, "personalized", initial=full["model"])
        totals.append(evaluate(data, rows, idx, personal))
        if args.model_comparisons:
            for strategy in ("full_mse", "full_nope", "full_single"):
                baseline = checkpoint(data, args, fold, strategy)
                evaluate(data, rows, idx, baseline)
                if strategy == "full_single":
                    single = checkpoint(data, args, fold, "personalized_single",
                                        initial=baseline["model"])
                    evaluate(data, rows, idx, single)
        if args.comparisons:
            for strategy in ("static", "dynamic"):
                state = checkpoint(data, args, fold, strategy, initial=full["model"])
                evaluate(data, rows, idx, state)
                ablations[fold, strategy] = state
        print("Held-out fold", fold, flush=True)

    sizes = [len(data.split(k)[2]) for k in range(1, 6)]
    quotas = hourly_quotas(torch.stack(totals), sizes, args.budget)
    budget = int(quotas.sum())
    print("Complete policy measurements:", budget)
    if args.comparisons:
        counts = participant_budgets(len(rows), budget, cfg["fold_seeds"][0])
        streams = random_streams()
        for fold in range(1, 6):
            _, _, idx = data.split(fold)
            for name in ("static", "dynamic"):
                evaluate(data, rows, idx, ablations.pop((fold, name)), quotas=quotas[fold - 1])
            for name in ("uniform", "random"):
                state = checkpoint(data, args, fold, name, counts=counts)
                evaluate(data, rows, idx, state, counts=counts,
                         streams=streams if name == "random" else None)
    with (out / "personalized_oof.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "fold", "selected_72", "reported_prediction"])
        for row in rows:
            writer.writerow([row["id"], row["fold"], row.pop("selected_72"), row["personalized"]])
    with (out / "repeated.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=os.environ.get("AF_INPUT_JSON"))
    parser.add_argument("--output", type=Path, default=os.environ.get("AF_RERUN_OUTPUT"))
    parser.add_argument("--full-only", action="store_true",
                        help="Train or replay full sampling using ids, fold, x and y only")
    parser.add_argument("--comparisons", action="store_true", help="Include IV-K and IV-L")
    parser.add_argument("--model-comparisons", action="store_true",
                        help="Include conventional MSE, no positional encoding and single-head runs")
    parser.add_argument("--budget", type=int,
                        help="Check the complete policy total before matching (paper: 2982)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true")
    mode.add_argument("--evaluate-only", type=Path, help="Replay a saved training directory")
    mode.add_argument("--full-weights", type=Path, help="Initialize from a private --full-only training directory with the same split")
    args = parser.parse_args()
    if not args.input:
        parser.error("Specify --input or AF_INPUT_JSON")
    if args.full_only and (args.comparisons or args.model_comparisons or args.benchmark
                           or args.full_weights or args.budget is not None):
        parser.error("--full-only accepts --input, --output and optionally --evaluate-only")
    torch.set_num_threads(2)
    run(args)
