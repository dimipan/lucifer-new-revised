#!/usr/bin/env bash
# Stage 1. Unit tests (no LLM).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
python -m unittest test_telemetry_contract test_experiment_isolation test_real_grounding -v
