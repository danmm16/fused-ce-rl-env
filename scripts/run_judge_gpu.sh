#!/usr/bin/env bash
# Full GPU run: precompute references (once per salt), then judge a submission with every gate.
#   JUDGE_SEED_SALT=<secret> scripts/run_judge_gpu.sh /workspace/submission result.json
set -euo pipefail
cd "$(dirname "$0")/.."
SUBMISSION="${1:-/workspace/submission}"
OUT="${2:-result.json}"
export JUDGE_SEED_SALT="${JUDGE_SEED_SALT:?set a secret JUDGE_SEED_SALT}"

python3 scripts/test_logic.py
python3 -m judge.precompute --device cuda --cases all
python3 -m judge.judge --submission "$SUBMISSION" --device cuda --cases all --reps 10 --output "$OUT"
