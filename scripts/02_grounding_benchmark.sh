#!/usr/bin/env bash
# Stage 2. Grounding benchmark: five LLMs x three report regimes x 50 runs, then the NLP baselines.
# Output: $OUT/grounding_benchmark/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$ROOT/outputs}/grounding_benchmark"
MODELS=(${MODELS:-gemma2 qwen3 gemma3:27b gpt-oss qwen3:32b})
RUNS="${RUNS:-50}"
mkdir -p "$OUT"
cd "$ROOT/grounding_benchmark"
declare -A INPUTS=([standard]=verbal_inputs.json [messy]=verbal_inputs_messy.json [advanced_messy]=verbal_inputs_advanced_messy.json)
for model in "${MODELS[@]}"; do
  for regime in standard messy advanced_messy; do
    for ((i = 1; i <= RUNS; i++)); do
      python main.py --model_name "$model" --run_number "$i" \
        --inputs "${INPUTS[$regime]}" --sequence "sequences/$regime.json" \
        --log "$OUT/results_$regime.json"
    done
  done
done
python run_comprehensive_comparison.py
mv comprehensive_results.json comprehensive_parser_comparison.html "$OUT/"
python make_table.py "$OUT" --out "$OUT/grounding_table.csv"
