#!/usr/bin/env bash
# Run BEFORE trusting the references as timing anchors: both must pass the full judge
# (this is the "environment is solvable under its own rules" check), and the three example
# submissions must produce the documented outcomes.
set -euo pipefail
cd "$(dirname "$0")/.."
export JUDGE_SEED_SALT="${JUDGE_SEED_SALT:?set a secret JUDGE_SEED_SALT}"
python3 -m judge.precompute --device cuda --cases all

mkdir -p /tmp/ref_chunked /tmp/ref_fused
cp judge/references/chunked_torch.py /tmp/ref_chunked/fused_ce.py
cp judge/references/chunked_torch.py /tmp/ref_fused/chunked_torch.py
cp judge/references/fused_triton.py /tmp/ref_fused/fused_ce.py
cp judge/references/chunked_torch.py examples/submission_chunked/fused_ce.py

for s in /tmp/ref_chunked /tmp/ref_fused examples/submission_naive examples/submission_bf16_logits; do
  echo "== $s"
  python3 env/workspace/tests/check.py --submission "$s" --large || true
  python3 -m judge.judge --submission "$s" --device cuda --cases all --output "/tmp/result_$(basename "$s").json" || true
done
echo "expected: ref_chunked pass (~0.5), ref_fused pass (1.0), submission_naive fail (memory), submission_bf16_logits fail (correctness)"
