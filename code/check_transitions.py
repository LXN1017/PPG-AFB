"""Recalculate the six Discussion V-B percentages from the released event counts."""
import csv
from pathlib import Path

path = Path(__file__).resolve().parents[1] / "data" / "rhythm_transitions.csv"
with path.open(encoding="utf-8", newline="") as stream:
    records = list(csv.DictReader(stream))
for direction in ("non-AF to AF", "AF to non-AF"):
    subset = [row for row in records if row["transition"] == direction]
    rows = {int(row["relative_hour"]): row for row in subset}
    if len(subset) != 7 or set(rows) != set(range(-3, 4)):
        raise ValueError(f"Incomplete event window for {direction}")
    n = int(rows[0]["events"])
    if n <= 0 or any(int(row["events"]) != n for row in subset):
        raise ValueError(f"Inconsistent event denominators for {direction}")
    before = sum(int(rows[t]["sampled_at_hour"]) for t in (-3,-2,-1)) / (3*n)
    after = sum(int(rows[t]["sampled_at_hour"]) for t in (1,2,3)) / (3*n)
    observed = int(rows[3]["new_state_sampled_by_hour_before_reversal"]) / n
    print(f"{direction}: sampled before {before:.1%}, after {after:.1%}; "
          f"new state observed by +3 h {observed:.1%} ({n} transitions)")

