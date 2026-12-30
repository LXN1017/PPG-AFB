"""Verify five-feature inference with two fixed test cases without patient files."""
import argparse
import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personalized_sampling.export_weights import load_pair


@torch.inference_mode()
def example(fold):
    path = Path(__file__).resolve().parent / "hatch_test" / f"fold_{fold}.pt"
    model, policy = load_pair(path)
    if policy.w_prior.shape != (5,):
        raise ValueError("Expected five clinical prior coefficients")

    # Both profiles score 2 on HATCH and share the same 72 candidate rhythm states.
    clinical = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 0, 1, 0]])
    x = torch.zeros((2, 72), dtype=torch.long)
    x[:, 12:24] = 1
    masks, _, activity, _ = policy.hard(x, clinical)
    burden = model(x, masks)
    if (masks.shape != x.shape or not (masks[:, 0] == 1).all()
            or not ((masks == 0) | (masks == 1)).all()):
        raise ValueError("Invalid sampling mask")
    if (burden.shape != (len(x),) or not torch.isfinite(activity).all()
            or not ((burden >= 0) & (burden <= 1)).all()):
        raise ValueError("Invalid model output")
    # At hour 1 the smoothed activity equals the clinical prior.
    cases = [
        dict(clinical_features=c.tolist(), prior=float(mu), selected=int(m.sum()),
             selected_72="".join(map(str, m.long().tolist())), burden_fraction=float(y))
        for c, mu, m, y in zip(clinical, activity[:, 0], masks, burden)
    ]
    return dict(example="Fixed test inputs without patient records", fold=fold, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    torch.set_num_threads(2)
    fold = parser.parse_args().fold
    example(fold)
    print(f"Fold {fold}: five-feature policy and burden estimator verified on fixed test cases.")
