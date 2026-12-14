#!/usr/bin/env bash
# Stage 4. RL client, grounding signals and coupled client C1 (no LLM, cached grounding objects).
# Output: $OUT/signal_sweep/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$ROOT/outputs}/signal_sweep"
cd "$ROOT/src"
python run_signal_sweep.py --runs "${RUNS:-40}" --out "$OUT" \
  --variants Baseline +G-constraint +G-prior +G-pot +G-full C1-coupled
