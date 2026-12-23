"""Train or replay held-out AF burden estimators on CPU."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from budgets import hourly_quotas, nonadaptive_mask, participant_budgets
from burden_architecture import Burden, Policy, cfg


class Cohort:
    def __init__(self, path):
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

        x, c = array("x", 72), array("clinical_features", len(cfg["clinical_features"]))
        if not all(torch.all((a == 0) | (a == 1)) for a in (x, c)):
            raise ValueError("Expected binary snapshots and clinical indicators")
        self.x, self.c = x.long(), c.float()
        self.y = array("y")
        if torch.any((self.y < 0) | (self.y > 1)):
            raise ValueError("Expected reference burden fractions")
        self.groups = (self.y >= .05).long() + (self.y > .20).long()
        folds = array("fold")
        if set(folds.tolist()) != set(range(1, 6)):
            raise ValueError("Expected all five participant folds, numbered 1 to 5")
        self.folds = folds.long()
        assignments = json.dumps([self.ids, self.folds.tolist(), cfg["clinical_features"]])
        self.split_hash = hashlib.sha256(assignments.encode()).hexdigest()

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


def fit(data, fold, strategy, seed, *, initial=None, gamma=None, cost=0., counts=None,
        epochs=None):
    seed_all(seed)
    train, val, _ = data.split(fold)
    model = Burden()
    policy = None
    if initial is not None:
        model.load_state_dict(initial)
        with torch.no_grad():
            model.missing.copy_(model.states.weight.mean(0))
        policy = Policy(gamma, strategy=strategy)
    params = list(model.parameters())
    if policy is not None:
        params.extend(policy.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, learning_rate)
    strata = data.groups[train]
    sizes = torch.bincount(strata, minlength=3)
    if not sizes.all():
        raise ValueError("Every training split must contain all three burden strata")
    weights = len(train) / (3. * sizes[strata])
    train_rng = rng(seed)

    def mask(idx, training):
        if policy is not None:
            if training:
                return policy(data.x[idx], data.c[idx])
            return policy.hard(data.x[idx], data.c[idx], generator=rng(seed))[0]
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
            score = mse + (cfg["selection_cost_weight"] * rate if policy is not None else 0)
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation objective")
        if score < best - 1e-10:
            best, wait = score, 0
            state = dict(model=copy.deepcopy(model.state_dict()), seed=seed,
                         epoch=epoch + 1, score=score, val_mse=mse, val_rate=rate)
            if policy is not None:
                state.update(policy=copy.deepcopy(policy.state_dict()), gamma=gamma,
                             alpha=policy.alpha, sampling_cost=cost)
            if counts is not None:
                state["budget"] = int(counts.sum())
        else:
            wait += 1
            if wait >= cfg["early_stop_patience"]:
                break
    return state


def validate_full_folds(data, directory):
    with (directory.parent / "full_oof.csv").open(encoding="utf-8-sig", newline="") as stream:
        released = sorted((row["id"], int(row["fold"])) for row in csv.DictReader(stream))
    if released != list(zip(data.ids, data.folds.tolist())):
        raise ValueError("Supplied IDs and folds do not match the full-sampling release")


def load_full(path):
    """Load the released FullEncoder tensors into the equivalent Burden layers."""
    weights = torch.load(path, map_location="cpu", weights_only=True)
    keys = {"state.weight": "states.weight", "position": "positions"}
    state = {keys.get(k, k.replace("transformer.layers.", "blocks.").replace("head.", "reg.")): v
             for k, v in weights.items()}
    if len(state) != len(weights) or not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Invalid full-sampling weights")
    Burden().load_state_dict(state, strict=True)
    return state


def checkpoint(data, args, fold, strategy, *, initial=None, counts=None):
    identity = dict(split_hash=data.split_hash, test_fold=fold, strategy=strategy)
    filename = Path(f"fold_{fold}") / f"{strategy}.pt"
    seed = cfg["fold_seeds"][fold - 1]
    if args.evaluate_only:
        state = torch.load(args.evaluate_only / filename, map_location="cpu", weights_only=True)
        if any(state.get(k) != v for k, v in identity.items()):
            raise ValueError(f"Checkpoint split or strategy mismatch in {filename}")
        if counts is not None and state.get("budget") != int(counts.sum()):
            raise ValueError(f"Checkpoint budget mismatch in {filename}")
        return state

    if strategy == "full" and args.full_weights:
        path = args.full_weights / f"fold_{fold}.pt"
        state = dict(model=load_full(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    elif initial is None:
        state = fit(data, fold, strategy, seed, counts=counts)
    else:
        state, trials = None, []
        for gamma in cfg["gamma_candidates"]:
            for cost in cfg["lambda_candidates"]:
                candidate = fit(data, fold, strategy, seed + 1000, initial=initial,
                                gamma=gamma, cost=cost)
                trials.append({k: v for k, v in candidate.items() if k not in ("model", "policy")})
                key = (candidate["score"], cost, gamma)
                if state is None or key < (state["score"], state["sampling_cost"], state["gamma"]):
                    state = candidate
        state["trials"] = trials
    state.update(identity)
    with (args.output / filename).open("xb") as file:
        torch.save(state, file)
    return state


def restore(state):
    model = Burden().eval()
    model.load_state_dict(state["model"], strict=True)
    policy = None
    if state["strategy"] in ("personalized", "static", "dynamic"):
        policy = Policy(state["gamma"], state["alpha"], state["strategy"]).eval()
        policy.load_state_dict(state["policy"], strict=True)
    for module in (model, policy):
        if module is not None and any(not torch.isfinite(v).all() for v in module.state_dict().values()):
            raise ValueError("Nonfinite checkpoint tensors")
    return model, policy


def streams():
    return [rng(cfg["inference_seed_start"] + r) for r in range(cfg["inference_repetitions"])]


@torch.no_grad()
def evaluate(data, rows, idx, state, generators, *, counts=None, quotas=None):
    model, policy = restore(state)
    x, c = data.x[idx], data.c[idx]
    name = state["strategy"]
    if quotas is not None:
        name += "_matched"
    hour_totals = torch.zeros(72, dtype=torch.float64)
    for r, generator in enumerate(generators, 1):
        if policy is not None:
            mask = policy.hard(x, c, generator=generator, quotas=quotas)[0]
        elif counts is not None:
            mask = nonadaptive_mask(name, counts[idx], generator)
        else:
            mask = torch.ones_like(x, dtype=torch.float32)
        hour_totals += mask.sum(0)
        predictions = model(x, mask)
        suffix = f"__rep{r}" if len(generators) > 1 else ""
        count_name = "selected" if name == "personalized" else name + "_count"
        for i, pred, total in zip(idx.tolist(), predictions.tolist(), mask.sum(1).tolist()):
            rows[i][name + suffix] = pred
            if name != "full":
                rows[i][count_name + suffix] = int(total)
    return hour_totals / len(generators)


def run(args):
    data = Cohort(args.input)
    if args.full_weights:
        validate_full_folds(data, args.full_weights)
    if args.comparisons and not len(data.ids) <= args.budget <= 72 * len(data.ids):
        raise ValueError("Comparison budget must allow 1 to 72 measurements per participant")
    if args.benchmark:
        start = time.monotonic()
        full = fit(data, 1, "full", 42, epochs=3)
        fit(data, 1, "personalized", 1042, initial=full["model"], gamma=.9, cost=.01, epochs=3)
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
    rows = [dict(id=key, fold=int(data.folds[i]), reference=float(data.y[i]))
            for i, key in enumerate(data.ids)]
    means = []
    ablations = {}
    strategies = ["personalized", "static", "dynamic"] if args.comparisons else ["personalized"]
    generators = {s: streams() for s in strategies}
    for fold in range(1, 6):
        if not args.evaluate_only:
            (out / f"fold_{fold}").mkdir()
        _, _, idx = data.split(fold)
        full = checkpoint(data, args, fold, "full")
        evaluate(data, rows, idx, full, [None])
        for strategy in strategies:
            state = checkpoint(data, args, fold, strategy, initial=full["model"])
            hourly = evaluate(data, rows, idx, state, generators[strategy])
            if strategy == "personalized":
                means.append(hourly)
            else:
                ablations[fold, strategy] = state
        print("Held-out fold", fold, flush=True)

    if args.comparisons:
        sizes = [len(data.split(k)[2]) for k in range(1, 6)]
        quotas = hourly_quotas(torch.stack(means), sizes, args.budget)
        counts = participant_budgets(len(rows), args.budget, cfg["fold_seeds"][0])
        random_streams = streams()
        for fold in range(1, 6):
            _, _, idx = data.split(fold)
            for name in ("static", "dynamic"):
                evaluate(data, rows, idx, ablations.pop((fold, name)), [rng(cfg["fold_seeds"][fold - 1])],
                         quotas=quotas[fold - 1])
            for name in ("uniform", "random"):
                state = checkpoint(data, args, fold, name, counts=counts)
                evaluate(data, rows, idx, state, random_streams if name == "random" else [None],
                         counts=counts)
    with (out / "repeated.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=os.environ.get("AF_INPUT_JSON"))
    parser.add_argument("--output", type=Path, default=os.environ.get("AF_RERUN_OUTPUT"))
    parser.add_argument("--alpha", type=float, choices=[1.], default=1.)
    parser.add_argument("--comparisons", action="store_true", help="Include IV-K and IV-L")
    parser.add_argument("--budget", type=int, default=2982, help="Fixed cohort budget for IV-K/L")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true")
    mode.add_argument("--evaluate-only", type=Path, help="Replay a saved training directory")
    mode.add_argument("--full-weights", type=Path, help="Initialize from full_sampling/weights")
    args = parser.parse_args()
    if not args.input:
        parser.error("Specify --input or AF_INPUT_JSON")
    torch.set_num_threads(2)
    run(args)
