"""Grounding accuracy table from the benchmark result files.

Usage:
  python make_table.py RESULTS_DIR [--out grounding_table.csv]

RESULTS_DIR holds results_standard.json, results_messy.json, results_advanced_messy.json
(main.py logs) and comprehensive_results.json (run_comprehensive_comparison.py).
LLM rows: mean adjusted accuracy over the logged runs, and latency as the mean over the
three regimes of the per-regime mean processing time. Parser rows: raw and adjusted
accuracy over all inputs of each regime.
"""
import argparse
import csv
import json
from pathlib import Path

REGIMES = [("standard", "Standard"), ("messy", "Messy"), ("advanced_messy", "Advanced Messy")]
MODELS = ["gemma2", "gemma3:27b", "gpt-oss", "qwen3:32b", "qwen3"]
PARSERS = ["Enhanced Rule-Based", "FLAIR NER"]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    rows = []
    runs = {key: json.load(open(a.results_dir / f"results_{key}.json")) for key, _ in REGIMES}
    present = {x["model_name"] for key, _ in REGIMES for x in runs[key]}
    for model in [m for m in MODELS if m in present]:
        row = {"type": "LLM", "method": model}
        latency = []
        for key, name in REGIMES:
            r = [x for x in runs[key] if x["model_name"] == model]
            if not r:
                continue
            row[f"{name} adjusted"] = round(mean(x["comparison_result"]["adjusted_accuracy"] for x in r), 1)
            row[f"{name} n"] = len(r)
            latency.append(mean(x["processing_time"] for x in r))
        row["latency_s"] = round(mean(latency), 2)
        rows.append(row)

    parsers = json.load(open(a.results_dir / "comprehensive_results.json"))["parser_results"]
    for parser in PARSERS:
        row = {"type": "Parser", "method": parser}
        for _, name in REGIMES:
            s = parsers[name][parser]["summary"]
            row[f"{name} raw"] = round(s["avg_raw_accuracy"], 1)
            row[f"{name} adjusted"] = round(s["avg_adjusted_accuracy"], 1)
            row[f"{name} n"] = s["total_tests"]
        rows.append(row)

    cols = ["type", "method"] + [f"{n} {k}" for _, n in REGIMES for k in ("raw", "adjusted", "n")] + ["latency_s"]
    for row in rows:
        print("  ".join(f"{c}={row[c]}" for c in cols if c in row))
    if a.out:
        with open(a.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols)
            wr.writeheader()
            wr.writerows(rows)
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
