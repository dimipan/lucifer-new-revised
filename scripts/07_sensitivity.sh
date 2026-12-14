#!/usr/bin/env bash
# Stage 7. Sensitivity sweeps: simulated Discovery accuracy, query budget, route-prior weight (no LLM).
# Output: $OUT/sensitivity/sensitivity.csv
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$ROOT/outputs}/sensitivity"
mkdir -p "$OUT"
cd "$ROOT/src"
python run_sensitivity.py --runs "${RUNS:-40}" --workers "${WORKERS:-4}" --out "$OUT/sensitivity.csv"
