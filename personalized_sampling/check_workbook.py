"""Check public masks, replay Fig. 9 with the source workbook, or validate ID-based predictions."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from release_io import aligned, binary72, fraction, load_csv, metrics, predictions, snapshots


def summarize(masks):
    masks = [binary72(value) for value in masks]
    if not masks or any(mask[0] != "1" for mask in masks):
        raise ValueError("Each mask must include hour 1")
    counts = np.array([mask.count("1") for mask in masks])
    print(f"{len(masks)} masks, {counts.sum()} selected, "
          f"mean {counts.mean():.2f}, SD {counts.std(ddof=1):.2f}")


def check_display(path):
    """Fig. 9(a) is ordered for display. These row numbers are not participant IDs."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["display_row", "selected_72"]:
            raise ValueError("Expected display_row,selected_72")
        rows = list(reader)
    if len(rows) != 120 or any(len(row) != 2 or row[0] != str(i)
                               for i, row in enumerate(rows, 1)):
        raise ValueError("Expected display rows 1 through 120 in order")
    summarize(row[1] for row in rows)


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


def replay(public, records, weights):
    import torch
    from personalized_sampling.train_burden import cfg, restore, split_digest

    ids = sorted(public)
    folds = [int(public[key]["fold"]) for key in ids]
    split_hash = split_digest(ids, folds)
    with torch.inference_mode():
        for fold in range(1, 6):
            path = Path(weights) / f"fold_{fold}" / "personalized.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (state.get("test_fold") != fold or state.get("strategy") != "personalized"
                    or state.get("split_hash") != split_hash
                    or state.get("seed") != cfg["fold_seeds"][fold - 1] + 1000):
                raise ValueError(f"Checkpoint split, strategy or training seed mismatch in {path}")
            model, policy = restore(state)
            keys = [key for key, f in zip(ids, folds) if f == fold]
            x = torch.tensor([records[k][0] for k in keys], dtype=torch.long)
            c = torch.tensor([records[k][1] for k in keys], dtype=torch.float32)
            expected = torch.tensor([list(map(int, public[k]["selected_72"])) for k in keys])
            selected = policy.hard(x, c)[0]
            mismatch = selected != expected
            if mismatch.any():
                raise ValueError(f"Fold {fold}: {int(mismatch.sum())} mismatched decisions")
            saved = fraction((public[k] for k in keys), "reported_prediction")
            delta = np.abs(model(x, selected).numpy() - saved)
            if not np.all(delta <= 2e-6):
                raise ValueError(f"Fold {fold}: predicted burdens differ (max error {delta.max():.3g})")
    print(f"Fixed-threshold replay matches all {len(ids)} masks and predictions.")


def check(path=None, full=None, *, archive=None, inputs=None, references=None, weights=None,
          workbook=None):
    if workbook is not None:
        if any(v is not None for v in (path, full, archive, inputs, references, weights)):
            raise ValueError("Workbook replay and ID-based prediction checks are separate modes")
        from personalized_sampling.fig9_replay import verify
        print(json.dumps(verify(workbook), indent=2, allow_nan=False))
        return
    if archive and path is not None:
        raise ValueError("Choose either --archive or --csv")
    if not archive and path is None:
        if any(arg is not None for arg in (full, inputs, references, weights)):
            raise ValueError("Display rows have no participant IDs. Choose --csv or --archive.")
        from personalized_sampling.fig9_replay import load_replay
        load_replay()
        check_display(ROOT / "fig9a_masks.csv")
        print("Fig. 9 replay file loaded. Supply --workbook to replay the hourly decisions.")
        return
    if weights is not None and inputs is None:
        raise ValueError("--weights requires --inputs")
    if archive:
        public, _, saved = predictions(archive / "personalized_sampling/workbook_personalized.csv",
                                       "reported_prediction", "selected_72")
        if full is None:
            full = archive / "full_sampling" / "full_oof.csv"
    else:
        public = load_csv(path, "fold", "reported_prediction", "selected_72")
        if {r["fold"] for r in public.values()} != set("12345"):
            raise ValueError("Expected all five participant folds, numbered 1 to 5")
        if any("display_row" in row for row in public.values()):
            raise ValueError("Supply ID-based predictions separately from display rows")
        saved = fraction(public.values(), "reported_prediction")
    if full is not None:
        # Current full_oof.csv uses full. Earlier archives use full_prediction.
        with Path(full).open(encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), [])
        columns = {"full", "full_prediction"}.intersection(header)
        if len(columns) != 1:
            raise ValueError("Expected one full-sampling prediction column")
        column = columns.pop()
        full_rows = aligned(full, public, "fold", column)
        fraction(full_rows, column)
        print("Full and personalized records have matching IDs and folds.")
    summarize(r["selected_72"] for r in public.values())
    if inputs is not None:
        records = read_inputs(public, inputs)
        if weights is not None:
            replay(public, records, weights)
    if references is not None:
        print("Saved personalized predictions")
        metrics(references, public, saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--workbook", type=Path, help="Check the Fig. 9 schedule using the local workbook and bundled replay file")
    mode.add_argument("--archive", type=Path, help="Check archived ID-based predictions and folds")
    mode.add_argument("--csv", type=Path, help="ID-based personalized_oof.csv from train_burden.py")
    parser.add_argument("--full", type=Path, help="Compare IDs and folds to a matching full_oof.csv")
    parser.add_argument("--references", type=Path, help="External CSV with id and reference")
    parser.add_argument("--inputs", type=Path, help="CSV with id, fold, five indicators and snapshot_72 or h01 to h72")
    parser.add_argument("--weights", type=Path, help="Training output directory with fold_N/personalized.pt")
    args = parser.parse_args()
    if args.weights is not None or args.workbook is not None:
        import torch
        torch.set_num_threads(2)
    try:
        check(args.csv, args.full, archive=args.archive, inputs=args.inputs,
              references=args.references, weights=args.weights, workbook=args.workbook)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
