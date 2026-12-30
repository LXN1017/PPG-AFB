"""Convert valid beat intervals (one row per PPI) to one PRV row per segment."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
if __package__:
    from .prv_features import extract, FEATURES
else:
    from prv_features import extract, FEATURES


def convert(source, destination, *, with_vlf=False):
    grouped = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        required = {"id", "segment", "interval_index", "time_s", "ppi_ms"}
        if len(set(header)) != len(header) or not required.issubset(header):
            raise ValueError("Expected distinct columns and all PPI fields")
        meta = [k for k in ("fold", "label") if k in reader.fieldnames]
        for row in reader:
            if None in row or None in row.values() or not row["id"].strip() or not row["segment"].strip():
                raise ValueError("Invalid PPI row")
            grouped[row["id"], row["segment"]].append(row)
    if not grouped:
        raise ValueError("No valid PPI records")
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id","segment", *meta, *FEATURES] + (["VLF"] if with_vlf else []))
        for key, rows in grouped.items():
            rows.sort(key=lambda r:int(r["interval_index"]))
            metadata = {tuple(r[k] for k in meta) for r in rows}
            if len(metadata) != 1:
                raise ValueError(f"Inconsistent segment metadata for {key}")
            features = extract([float(r["time_s"]) for r in rows], [float(r["ppi_ms"]) for r in rows],
                               [int(r["interval_index"]) for r in rows], with_vlf=with_vlf)
            writer.writerow([*key, *metadata.pop(), *features])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--with-vlf", action="store_true", help="Include the initial 12th descriptor for ablation")
    args = parser.parse_args()
    convert(args.source, args.destination, with_vlf=args.with_vlf)
