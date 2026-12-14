#!/usr/bin/env bash
# Stage 6. Planner client with the Discovery service. Gemma2 conditions need Ollama.
# Output: $OUT/planner/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$ROOT/outputs}/planner"
MODEL="${MODEL:-gemma2:latest}"
cd "$ROOT/src"
python run_planner_discovery.py --condition R --out-root "$OUT"
python run_planner_discovery.py --condition B --advisor rule --out-root "$OUT"
python run_planner_discovery.py --condition A --model "$MODEL" --out-root "$OUT"
python run_planner_discovery.py --condition B --model "$MODEL" --out-root "$OUT"
python run_planner_discovery.py --condition B --model "$MODEL" --memory no-cross-episode --runs 10 --out-root "$OUT"
