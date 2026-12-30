"""Synchronize manuscript reference tables without treating them as predictions."""
import argparse
import csv
import io
from pathlib import Path
import re

OUTPUT = Path(__file__).resolve().parent / "results" / "reported"
# Keyed by the LaTeX label, never by page or source line number.
SCHEMAS = {
    "performance_metrics": ("II", 7, "method tp fn fp tn sen_pct spe_pct ppv_pct npv_pct acc_pct latency_ms holm_p"),
    "ablaiton_sqi": ("III", 5, "method segments_af_nsr sen_pct spe_pct ppv_pct npv_pct acc_pct"),
    "cross_dataset": ("IV", 4, "training testing acc_pct sen_pct spe_pct"),
    "model_comparison_classical": ("V", 9, "method mae_ci95 rmse_ci95 pcc ccc params_m holm_p"),
    "loss_weighting": ("VI", 4, "group n conventional_mae_ci95 weighted_mae_ci95"),
    "current_sampling": ("VII", 7, "setting configuration snapshots mae_ci95 rmse_ci95 pcc egr"),
    "matched_schedules": ("VIII", 3, "strategy snapshots mae_ci95 rmse_ci95 pcc egr holm_p"),
}


def clean(cell):
    text = re.sub(r"~?\\cite\{[^}]*\}", "", cell)
    text = re.sub(r"\\(?:textbf|bfseries|quad)\b", "", text)
    text = text.replace(r"\%", "%").replace(r"\pm", " ± ")
    text = text.translate(str.maketrans("", "", "{}$")).strip()
    if text in ("--", "---"):
        return ""
    if "\\" in text:
        raise ValueError("Unsupported LaTeX field: " + text)
    return text.replace("--", "–")


def extract(tex):
    for label, (number, expected, names) in SCHEMAS.items():
        key = r"\label{tab:" + label + "}"
        if tex.count(key) != 1:
            raise ValueError("Missing or ambiguous label: " + key)
        tabular = tex.split(key)[1].split(r"\end{tabular")[0]
        headers, rows = names.split(), []
        setting = None
        for line in tabular.splitlines():
            if label == "current_sampling" and r"\multicolumn" in line:
                setting = "matched" if "fixed budget" in line else "natural"
            if "&" not in line or line.lstrip().startswith(("%", r"\multicolumn")):
                continue
            line = line.split(r"\\")[0]
            if r"\multirow" in line or r"\multicolumn" in line or line.strip().startswith("&"):
                continue
            fields = [clean(c) for c in line.split("&")]
            if fields[0] in ("Method", "Configuration", "Training Dataset", "Sampling Strategy", "Burden group"):
                continue
            if label == "current_sampling":
                if setting is None:
                    raise ValueError("Missing Table VII sampling condition")
                fields.insert(0, setting)
            if label == "performance_metrics":
                fields[-2] = fields[-2].replace(",", "")
            if len(fields) != len(headers):
                raise ValueError(f"Unexpected row in Table {number}: {fields}")
            rows.append(fields)
        if len(rows) != expected:
            raise ValueError(f"Expected {expected} rows in Table {number}, got {len(rows)}")
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)
        yield "table_" + number + ".csv", out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tex", type=Path)
    parser.add_argument("--write", action="store_true", help="Update reported tables only")
    args = parser.parse_args()
    results = list(extract(args.tex.read_text(encoding="utf-8-sig")))
    for name, content in results:
        path = OUTPUT / name
        if args.write:
            OUTPUT.mkdir(exist_ok=True, parents=True)
            path.write_text(content, encoding="utf-8")
        elif path.read_text(encoding="utf-8") != content:
            raise SystemExit(f"Manuscript differs from {name}")
        print(name, len(content.splitlines())-1, "reported rows")


if __name__ == "__main__":
    main()
