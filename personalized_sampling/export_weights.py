"""Export tensors and the five-feature input specification without individual records."""
import argparse
from pathlib import Path

import torch

if __package__:
    from .train_burden import make_model, make_policy, restore, cfg, validate_prior
else:
    from train_burden import make_model, make_policy, restore, cfg, validate_prior

from provenance import FEATURES, feature_metadata


def load_pair(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if not {"model", "policy"}.issubset(weights):
        raise ValueError("Expected model and policy tensors")
    validate_prior(weights)
    feature_metadata(weights)
    for key in ("threshold", "gamma"):
        if key in weights and weights[key] != cfg[key]:
            raise ValueError("Incompatible sampling configuration")
    model, policy = make_model("personalized").eval(), make_policy("personalized").eval()
    model.load_state_dict(weights["model"], strict=True)
    policy.load_state_dict(weights["policy"], strict=True)
    for module in (model, policy):
        if any(not torch.isfinite(v).all() for v in module.state_dict().values()):
            raise ValueError("Nonfinite weights")
    return model, policy


def export(source, target, strategy):
    if strategy not in ("full", "personalized"):
        raise ValueError("Expected full or personalized sampling")
    target.mkdir(exist_ok=True, parents=True)
    if any(target.iterdir()):
        raise ValueError("Choose an empty output directory")
    tensors = []
    for fold in range(1, 6):
        src = source / f"fold_{fold}" / f"{strategy}.pt"
        state = torch.load(src, map_location="cpu", weights_only=True)
        expected_seed = cfg["fold_seeds"][fold - 1] + (1000 if strategy == "personalized" else 0)
        if state["strategy"] != strategy or state["test_fold"] != fold or state["seed"] != expected_seed:
            raise ValueError("Checkpoint strategy, seed or fold mismatch")
        metadata = feature_metadata(state)
        identity = state["split_hash"], metadata
        if fold == 1:
            expected = identity
        elif identity != expected:
            raise ValueError("Incompatible split or feature source across folds")
        model, policy = restore(state)
        def params(module):
            return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
        payload = params(model) if policy is None else {"model": params(model), "policy": params(policy)}
        if policy is not None:
            payload.update(clinical_feature_names=list(FEATURES), **metadata,
                           test_fold=fold, seed=expected_seed,
                           threshold=policy.threshold, gamma=policy.gamma)
        tensors.append(payload)
    for k, payload in enumerate(tensors, 1):
        with (target / f"fold_{k}.pt").open("xb") as f:
            torch.save(payload, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("strategy", choices=["full", "personalized"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    export(args.source, args.target, args.strategy)
