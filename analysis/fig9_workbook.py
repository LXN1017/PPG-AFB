"""Export display-ordered Fig. 9 masks. Validate hourly records before writing."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MASK = ROOT / "personalized_sampling" / "fig9a_masks.csv"
RESULT = ROOT / "analysis" / "results" / "fig9_workbook.json"
N, T = 120, 72


def binary(name, a):
    if not np.isin(a, [0, 1]).all():
        raise ValueError(f"{name}: expected binary values")
    return a.astype(np.int64)


def transitions(ecg, selected, delta):
    """t is the first hour in the new state. Exclude t from both three-hour means."""
    i, t = np.where(np.diff(ecg, axis=1) == delta)
    t = t + 1
    complete = (t >= 3) & (t + 3 < ecg.shape[1])
    i, t = i[complete], t[complete]
    if not len(i):
        raise ValueError("No transitions with complete windows")
    offsets = np.arange(-3, 4)
    sampled = selected[i[:, None], t[:, None] + offsets]
    states = ecg[i[:, None], t[:, None] + offsets]
    still_new = np.logical_and.accumulate(states[:, 3:] == states[:, 3:4], axis=1)
    captured = np.logical_or.accumulate(still_new & (sampled[:, 3:] == 1), axis=1)
    return dict(events=len(i), before_pct=round(100 * sampled[:, :3].mean(), 1),
                after_pct=round(100 * sampled[:, 4:].mean(), 1),
                by_hour_0_to_3=captured.sum(0).tolist(),
                covered_3h_pct=round(100 * captured[:, 3].mean(), 1))


def validate_history(fcn, selected, history, gaps, prior, gamma):
    # Eq. (7), with the common factor gamma removed from the normalized ratio.
    num, den, n, gap = np.zeros((4, len(fcn)), dtype=np.float64)
    for t in range(fcn.shape[1]):
        h = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        smoothed = (prior + n * h) / (1 + n)
        if not np.allclose(smoothed, history[:, t], rtol=0, atol=1e-9):
            raise ValueError(f"Prior-smoothed history mismatch at hour {t+1}")
        if not np.array_equal(gap, gaps[:, t]):
            raise ValueError(f"Observation gap mismatch at hour {t+1}")
        observed = selected[:, t]
        num = gamma * num + observed * fcn[:, t]
        den = gamma * den + observed
        n += observed
        gap = 1 + (1 - observed) * gap


def read_workbook(path):
    from openpyxl import load_workbook

    wb = load_workbook(path, data_only=True, read_only=True)
    try:
        # Read display keys explicitly; do not assume physical row order or a fold ordering.
        matrices = []
        keys = None
        for sheet in ("采样矩阵", "ECG参考", "FCN预测"):
            rows = list(wb[sheet].iter_rows(min_row=7, max_col=5+T, values_only=True))
            if rows[0][1] != "显示行" or rows[0][5:] != tuple(range(1, T+1)):
                raise ValueError(f"Unexpected display/hour columns in {sheet}")
            data = sorted((r for r in rows[1:] if r[1] not in (None, '小时合计')), key=lambda r: r[1])
            if [r[1] for r in data] != list(range(1, N+1)):
                raise ValueError(f"Unexpected display rows in {sheet}")
            current = [r[1:4] for r in data]
            if keys is not None and keys != current:
                raise ValueError(f"Case or HATCH label mismatch in {sheet}")
            keys = current
            matrices.append(binary(sheet, np.asarray([r[5:] for r in data])))
        selected, ecg, fcn = matrices
        groups = np.asarray([r[3] for r in data])
        cases = {str(r[2]): r[1]-1 for r in data if r[2]}
        rows = wb["逐小时明细"].iter_rows(values_only=True)
        if tuple(next(rows)) != ("显示行", "小时", "ECG_AF", "FCN_AF", "已测", "FN", "FP",
                                 "采样概率", "logit", "平滑历史", "间隔_小时", "HATCH", "临床先验"):
            raise ValueError("Unexpected hourly columns")
        a = np.asarray(list(rows), dtype=float)
    finally:
        wb.close()
    if a.shape != (N*T, 13) or not np.isfinite(a).all():
        raise ValueError("Incomplete hourly records")
    a = a[np.lexsort((a[:, 1], a[:, 0]))].reshape(N, T, 13)
    row, hour, ref, pred, m, fn, fp, prob, score, hist, gap, hatch, prior = a.transpose(2, 0, 1)
    if not ((row == np.arange(1, N+1)[:, None]).all() and (hour == np.arange(1, T+1)).all()):
        raise ValueError("Expected one record per display row and hour")
    for x, y in ((ref, ecg), (pred, fcn), (m, selected), (fn, ecg*(1-fcn)), (fp, (1-ecg)*fcn)):
        if not np.array_equal(x, y):
            raise ValueError("Hourly records disagree with matrices or classification flags")
    if not ((hatch == groups[:, None]).all() and (prior == prior[:, :1]).all()
            and (prior >= 0).all() and (prior <= 1).all()):
        raise ValueError("Invalid baseline values")
    cfg = json.loads((MASK.parent / "config.json").read_text(encoding="utf-8"))
    validate_history(fcn, selected, hist, gap, prior[:, 0], cfg["gamma"])
    if not (prob[:, 0] == 1).all() or not np.array_equal(prob >= cfg["threshold"], selected):
        raise ValueError("Threshold decisions or forced first measurements disagree")
    if not np.allclose(prob[:, 1:], np.exp(-np.logaddexp(0, -score[:, 1:])), atol=1e-9, rtol=0):
        raise ValueError("Logits and probabilities disagree")
    if set(cases) != set("ABCDE") or sum(bool(r[2]) for r in data) != len(cases):
        raise ValueError("Expected case labels A through E")
    return selected, ecg, fcn, groups, cases


def summarize(path):
    m, y, p, groups, cases = read_workbook(path)
    counts = m.sum(axis=1)
    captured = (m * y).sum(axis=1)
    missed = np.flatnonzero((y.sum(axis=1) > 0) & (captured == 0))
    if set(missed) != {cases["D"], cases["E"]}:
        raise ValueError("Cases D and E do not match the complete set of missed cases")
    changed = y[:, 1:] != y[:, :-1]
    eligible = np.zeros_like(y, dtype=bool)
    eligible[:, 1:] |= changed
    eligible[:, :-1] |= changed
    tp, fn, fp, tn = [int(((y == a) & (p == b)).sum()) for a, b in ((1,1),(1,0),(0,1),(0,0))]
    report = dict(
        source="Fig9a_histogram_aligned.xlsx", source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        indexing="Figure display rows; no participant IDs or fold assignments",
        participants=N, hours=T, candidate=N*T, selected=int(m.sum()),
        selected_pct=round(100*m.mean(), 1), reduction_pct=round(100*(1-m.mean()), 2),
        measurements_mean=round(counts.mean(), 2), measurements_sd=round(counts.std(ddof=1), 2),
        ecg_positive=int(y.sum()), captured=int(captured.sum()),
        captured_pct=round(100*captured.sum()/y.sum(), 1), missed_cases=len(missed),
        missed_cases_pct=round(100*len(missed)/N, 2),
        transition_adjacent_positions=int(eligible.sum()), adjacent_pct=round(100*eligible.mean(), 2),
        fcn=dict(tp=tp, fn=fn, fp=fp, tn=tn, acc_pct=round(100*(tp+tn)/y.size, 2),
                 sen_pct=round(100*tp/(tp+fn), 2), spe_pct=round(100*tn/(tn+fp), 2)),
        nsr_to_af=transitions(y, m, 1), af_to_nsr=transitions(y, m, -1),
        hatch={})
    for lo, hi in [(0,2), (3,4), (5,6)]:
        q = counts[(groups >= lo) & (groups <= hi)]
        report["hatch"][f"{lo}-{hi}"] = dict(n=len(q), mean=round(q.mean(), 2), sd=round(q.std(ddof=1), 2))
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["display_row", "selected_72"])
    for i, bits in enumerate(m, start=1):
        writer.writerow([i, "".join(map(str, bits))])
    return stream.getvalue(), json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--write", action="store_true", help="Export the validated masks and workbook summary")
    args = ap.parse_args()
    text, stats = summarize(args.workbook)
    for path, data in [(MASK, text), (RESULT, stats)]:
        if args.write:
            path.parent.mkdir(exist_ok=True)
            path.write_text(data, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != data:
            raise SystemExit(f"Workbook differs from {path.name}")
    print(stats)


if __name__ == "__main__":
    main()
