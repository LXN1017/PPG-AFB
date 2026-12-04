"""Matched-count schedules: pool random-repeat errors within each participant."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from paired_statistics import holm, sign_flip


def evaluate(source, seed):
    entries = defaultdict(dict)
    labels = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            person, strategy = row["id"], row["strategy"]
            rep, count = int(row["repeat"]), int(row["count"])
            label, pred = float(row["label"]), float(row["prediction"])
            if (not person or strategy not in {"full","personalized","uniform","random"}
                    or not (0 <= label <= 1 and 0 <= pred <= 1 and 1 <= count <= 72)
                    or labels.setdefault(person, label) != label):
                raise ValueError("Invalid or inconsistent observation")
            if rep in entries[person,strategy]:
                raise ValueError("Duplicate participant, strategy and repeat")
            entries[person,strategy][rep] = (pred - label, count)
    if len(labels) < 2:
        raise ValueError("At least two participants required")
    people = sorted(labels)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(people), size=(10000,len(people)))
    results, errors = {}, {}
    for strategy in ("full","personalized","uniform","random"):
        absolute, squared, counts = [], [], []
        reps = range(1,101) if strategy == "random" else [1]
        for person in people:
            records = entries[person,strategy]
            if set(records) != set(reps):
                raise ValueError(f"Incomplete repetitions for {strategy}")
            e, n = np.array([records[r] for r in reps]).T
            if np.ptp(n) != 0 or (strategy == "full" and n[0] != 72):
                raise ValueError("Inconsistent count")
            absolute.append(np.abs(e).mean())
            squared.append((e**2).mean())
            counts.append(n[0])
        a, s = np.array(absolute), np.array(squared)
        errors[strategy] = a
        mae, mean_count = a.mean(), np.mean(counts)
        baseline = results.get("full", {}).get("MAE",mae)
        results[strategy] = dict(MAE=mae, RMSE=np.sqrt(s.mean()),
            MAE_CI=np.quantile(a[draws].mean(axis=1),[.025,.975]).tolist(),
            RMSE_CI=np.quantile(np.sqrt(s[draws].mean(axis=1)),[.025,.975]).tolist(),
            WAPE_pct=100*a.sum()/sum(labels.values()) if sum(labels.values()) else None,
            count_mean=mean_count, count_sd=np.std(counts,ddof=1),
            EGR=(1-mean_count/72)/(mae/baseline-1) if mae>baseline>0 else None)
    names = ["uniform","random"]
    for name in names:
        if not np.isclose(results[name]["count_mean"],results["personalized"]["count_mean"], rtol=0, atol=1e-10):
            raise ValueError("Schedules have unequal total counts")
    raw = [sign_flip((errors[k]-errors["personalized"])/len(people),rng) for k in names]
    for k,p,h in zip(names,raw,holm(raw)):
        results[k].update(raw_p=p,Holm_p=h)
    return results


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    print(json.dumps(evaluate(args.csv,args.seed),indent=2,allow_nan=False))

