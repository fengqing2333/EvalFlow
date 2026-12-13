"""Recompute paired sampling risk from the published counts using Python 3.11."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evalflow.sampling import sampling_risk

SOURCE = ROOT / "examples/sampling_counts.json"
TASKS = {"arc_easy": 2366, "hellaswag": 1000, "openbookqa": 500}
PYTHIA = ("step10000", "step50000", "step143000")
STEPS = {"Pythia-410M": PYTHIA, "Pythia-2.8B": PYTHIA,
         "SmolLM2-1.7B": ("step-125000", "step-2500000", "step-5125000")}


def load_counts(path):
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list) or len(rows) != 27:
        raise ValueError("Expected 27 comparisons")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "model", "task", "before", "after", "population", "regressions", "improvements"
        }:
            raise ValueError("Invalid comparison fields")
        key = (row["model"], row["task"], row["before"], row["after"])
        model, task, a, b = key
        steps = STEPS[model]
        if key in seen or steps.index(a) >= steps.index(b) or row["population"] != TASKS[task]:
            raise ValueError("Invalid or duplicate comparison")
        seen.add(key)
        sampling_risk(row["population"], row["regressions"], row["improvements"], 1)
    return rows


def analyze(rows, complete, sizes):
    for row in rows:
        if not complete and not (row["model"] == "Pythia-410M" and
                                 row["task"] == "arc_easy" and row["after"] == "step143000"):
            continue
        N = row["population"]
        defaults = [50, 100, 200, 500, N] if complete else [200]
        for n in dict.fromkeys(sizes or defaults):
            risk = sampling_risk(N, row["regressions"], row["improvements"], n)
            yield dict(row, sample_size=n, **asdict(risk))


def markdown(rows):
    print("| Model | Task | Steps | n/N | Delta (pp) | Up | Down | Tie | Reverse | MAE (pp) |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")

    def percentage(p):
        if p is None:
            return "N/A"
        return "<0.01%" if 0 < p < 0.00005 else f"{p:.2%}"

    for row in rows:
        probs = " | ".join(percentage(row[k]) for k in (
            "p_increase", "p_decrease", "p_tie", "p_reverse"))
        print(f"| {row['model']} | {row['task']} | {row['before']} -> {row['after']} "
              f"| {row['sample_size']}/{row['population']} | {100*row['full_delta']:+.2f} "
              f"| {probs} | {100*row['mean_abs_error']:.2f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="all comparisons and sample sizes")
    parser.add_argument("--sizes", type=int, nargs="+", help="sample sizes for every selected task")
    parser.add_argument("--format", choices=["markdown", "csv", "json"], default="markdown")
    args = parser.parse_args()
    try:
        rows = list(analyze(load_counts(SOURCE), args.all, args.sizes))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(f"Invalid counts or sample sizes: {exc}")
    if args.format == "json":
        print(json.dumps(rows, indent=2))
    elif args.format == "csv":
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    else:
        markdown(rows)


if __name__ == "__main__":
    main()
