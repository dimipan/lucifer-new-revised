#!/usr/bin/env bash
# Stage 5. RL client with the Discovery service. Gemma2 conditions need Ollama.
# Output: $OUT/rl/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$ROOT/outputs}/rl"
MODEL="${MODEL:-gemma2:latest}"
cd "$ROOT/src"
python run_discovery.py R --out-root "$OUT"
python run_discovery.py B --model reference --advisor rule --out-root "$OUT"
python run_discovery.py A --model "$MODEL" --out-root "$OUT"
python run_discovery.py B --model "$MODEL" --out-root "$OUT"
