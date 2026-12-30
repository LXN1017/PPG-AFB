"""Draw five-indicator test profiles conditional on HATCH scores."""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provenance import FEATURES, POINTS, SOURCE


def draw_profiles(data, seed=42):
    """Draw one compatible profile per score, with no access to labels or outcomes."""
    if "clinical_features" in data:
        raise ValueError("Input already contains clinical features")
    ids = [str(i) for i in data["ids"]]
    scores = data["hatch"]
    if not ids or len(ids) != len(set(ids)) or any(not i.strip() for i in ids) or len(scores) != len(ids):
        raise ValueError("Expected one HATCH score per unique ID")
    choices = {s: [] for s in range(8)}
    for bits in itertools.product((0, 1), repeat=len(POINTS)):
        score = sum(a * b for a, b in zip(bits, POINTS))
        choices[score].append(bits)
    rng = np.random.default_rng(np.random.PCG64(seed))
    profiles = [None] * len(ids)
    # Sorting makes the draw stable if the same input rows are reordered.
    for i in sorted(range(len(ids)), key=ids.__getitem__):
        s = scores[i]
        if (type(s) not in (int, float) or not math.isfinite(s) or s not in choices):
            raise ValueError("Expected integer HATCH scores from 0 through 7")
        group = choices[s]
        profiles[i] = list(group[int(rng.integers(len(group)))])
    return dict(data, clinical_features=profiles, clinical_feature_names=list(FEATURES),
                feature_source=SOURCE, profile_seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Private cohort JSON with ids and hatch")
    parser.add_argument("output", type=Path, help="New private JSON outside the repository")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Keep the private test file outside the repository")
    data = draw_profiles(json.loads(args.input.read_text(encoding="utf-8-sig")), args.seed)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)
    print(f"Drew {len(data['ids'])} five-factor profiles with seed {args.seed}.")


if __name__ == "__main__":
    main()
