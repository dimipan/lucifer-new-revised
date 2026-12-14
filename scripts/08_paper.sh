#!/usr/bin/env bash
# Stage 8. Paper numbers, figures and grounding table.
# Reads RESULTS (default: results/, the released outputs; set RESULTS=outputs after stages 2-7).
# Output: $OUT/paper/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="${RESULTS:-$ROOT/results}"
OUT="${OUT:-$ROOT/outputs}/paper"
mkdir -p "$OUT"
cd "$ROOT"
python paper/check_numbers.py "$RESULTS/rl" "$RESULTS/planner" "$RESULTS/sensitivity/sensitivity.csv" \
  "$RESULTS/signal_sweep" ${TEX:+--tex "$TEX"} | tee "$OUT/numbers.txt"
python paper/make_discovery_figure.py "$RESULTS/rl" "$RESULTS/planner" "$OUT/fig_discovery.pdf"
python paper/make_sensitivity_figure.py "$RESULTS/sensitivity/sensitivity.csv" "$OUT/fig_sensitivity.pdf"
python paper/make_learning_figure.py "$RESULTS/signal_sweep/sweep_episodes.csv" "$OUT/fig_learning.pdf"
python grounding_benchmark/make_table.py "$RESULTS/grounding_benchmark" --out "$OUT/grounding_table.csv"
