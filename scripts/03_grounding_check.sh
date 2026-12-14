#!/usr/bin/env bash
# Stage 3. Nine-report check of the system-study grounding objects against grounding_cache.json.
# Output: $OUT/grounding_check/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$ROOT/outputs}/grounding_check"
MODEL="${MODEL:-qwen3:8b}"
mkdir -p "$OUT"
cd "$ROOT/src"
python check_grounding.py "$MODEL" grounding_cache.json "$OUT/result_${MODEL//:/_}.json"
