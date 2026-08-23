#!/usr/bin/env bash
# CPU smoke test of the whole judge pipeline (no GPU needed; memory and timing gates skipped).
# Needs torch installed. Precomputes float64 references for every case except the large one.
set -euo pipefail
cd "$(dirname "$0")/.."
export JUDGE_SEED_SALT="${JUDGE_SEED_SALT:-smoke-test-salt}"
cp judge/references/chunked_torch.py examples/submission_chunked/fused_ce.py

echo "== unit tests (torch-free logic)"
python3 scripts/test_logic.py

echo "== precompute references (CPU, small cases)"
python3 -m judge.precompute --device cpu --cases small

echo "== public harness against the chunked model solution"
python3 env/workspace/tests/check.py --submission examples/submission_chunked --device cpu

echo "== judge: chunked model solution (expected: pass, score 0.5 because timing is skipped)"
python3 -m judge.judge --submission examples/submission_chunked --device cpu --cases small \
    --skip-memory --skip-timing --output /tmp/result_chunked.json || true

echo "== judge: naive submission (expected on CPU: passes correctness; the memory gate only exists on GPU)"
python3 -m judge.judge --submission examples/submission_naive --device cpu --cases small \
    --skip-memory --skip-timing --output /tmp/result_naive.json || true

echo "== judge: bf16-logits submission (expected: fails bf16 correctness cases)"
python3 -m judge.judge --submission examples/submission_bf16_logits --device cpu --cases small \
    --skip-memory --skip-timing --output /tmp/result_bf16.json || true

python3 - <<'PY'
import json
for n in ("chunked", "naive", "bf16"):
    r = json.load(open(f"/tmp/result_{n}.json"))
    print(f"{n:<8} status={r['status']} score={r['score']}")
PY
