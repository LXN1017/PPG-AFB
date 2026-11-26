"""Aggregate hourly rhythm transitions without exporting participant-level rows."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def summarize(source, destination):
    series = defaultdict(dict)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key, hour = row["id"], int(row["hour"])
            state, selected = int(row["af"]), int(row["selected"])
            if hour in series[key] or state not in (0, 1) or selected not in (0, 1):
                raise ValueError("Duplicate hour or invalid binary field")
            series[key][hour] = state, selected
    counts = defaultdict(lambda: [0, 0, 0])
    for hours in series.values():
        if set(hours) != set(range(1, 73)):
            raise ValueError("Expected hours 1 through 72 for each participant")
        for hour in range(5, 70):
            state = hours[hour][0]
            if state == hours[hour - 1][0]:
                continue
            delay = 4
            for lag in range(4):
                rhythm, selected = hours[hour + lag]
                if rhythm != state:
                    break
                if selected:
                    delay = lag
                    break
            direction = "non-AF to AF" if state else "AF to non-AF"
            for lag in range(-3, 4):
                stats = counts[direction, lag]
                stats[0] += 1
                stats[1] += hours[hour + lag][1]
                stats[2] += delay <= lag
    with destination.open("w", newline="", encoding="utf-8") as stream:
        output = csv.writer(stream)
        output.writerow(["transition", "relative_hour", "events", "sampled_at_hour",
                         "new_state_sampled_by_hour_before_reversal"])
        for (direction, lag), (n, sampled, observed) in sorted(counts.items()):
            output.writerow([direction, lag, n, sampled, observed if lag >= 0 else ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    summarize(args.source, args.destination)
