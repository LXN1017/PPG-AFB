"""Extract existing participant test folds from an already pseudonymized CSV."""
import argparse
import csv
from collections import Counter
from pathlib import Path


def assignments_from_rows(rows, *, unique=False, require_all=True):
    assignments = {}
    for row in rows:
        participant = row["id"]
        fold = row["fold"]
        if not participant or participant != participant.strip() or fold not in {"1", "2", "3", "4", "5"}:
            raise ValueError("Expected nonempty pseudonyms and integer folds 1 to 5")
        if unique and participant in assignments:
            raise ValueError("Duplicate participant in reference fold table")
        if assignments.setdefault(participant, fold) != fold:
            raise ValueError("A participant occurs in multiple test folds")
    if not assignments or (require_all and len(set(assignments.values())) != 5):
        raise ValueError("Expected five participant-independent folds")
    return assignments


def read_assignments(source, *, unique=False):
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not {"id", "fold"} <= set(header):
            raise ValueError("Expected distinct columns including id and fold")
        return assignments_from_rows(reader, unique=unique)


def write_assignments(assignments, destination):
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "fold"])
        writer.writerows(sorted(assignments.items()))


def export(source, destination, expected=None):
    assignments = read_assignments(source)
    if expected is not None and len(assignments) != expected:
        raise ValueError("Unexpected number of participants")
    write_assignments(assignments, destination)
    counts = Counter(assignments.values())
    print(f"{len(assignments)} participants, counts by fold {sorted(counts.items())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--expected", type=int, help="Expected number of distinct participants")
    args = parser.parse_args()
    export(args.source, args.destination, args.expected)
