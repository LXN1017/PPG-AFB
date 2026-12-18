"""Extract existing participant test folds from an already pseudonymized CSV."""
import argparse
import csv
from collections import Counter
from pathlib import Path


def export(source, destination, expected=None):
    assignments = {}
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not {"id", "fold"} <= set(header):
            raise ValueError("Expected distinct columns including id and fold")
        for row in reader:
            participant = row["id"]
            fold = row["fold"]
            if not participant or participant != participant.strip() or fold not in {"1", "2", "3", "4", "5"}:
                raise ValueError("Expected nonempty pseudonyms and integer folds 1 to 5")
            if assignments.setdefault(participant, fold) != fold:
                raise ValueError("A participant occurs in multiple test folds")
    counts = Counter(assignments.values())
    if len(counts) != 5 or (expected is not None and len(assignments) != expected):
        raise ValueError("Unexpected number of test folds or participants")
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "fold"])
        writer.writerows(sorted(assignments.items()))
    print(f"{len(assignments)} participants, counts by fold {sorted(counts.items())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--expected", type=int, help="Expected number of distinct participants")
    args = parser.parse_args()
    export(args.source, args.destination, args.expected)
