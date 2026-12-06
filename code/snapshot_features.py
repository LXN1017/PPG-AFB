"""Convert valid beat intervals (one row per PPI) to one PRV row per segment."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from prv_features import extract, FEATURES


def convert(source, destination):
    grouped = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        meta = [k for k in ("fold", "label") if k in reader.fieldnames]
        for row in reader:
            grouped[row["id"], row["segment"]].append(row)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id","segment", *meta, *FEATURES])
        for key, rows in grouped.items():
            rows.sort(key=lambda r:int(r["interval_index"]))
            metadata = {tuple(r[k] for k in meta) for r in rows}
            if len(metadata) != 1:
                raise ValueError(f"Inconsistent segment metadata for {key}")
            features = extract([float(r["time_s"]) for r in rows], [float(r["ppi_ms"]) for r in rows],
                               [int(r["interval_index"]) for r in rows])
            writer.writerow([*key, *metadata.pop(), *features])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)
