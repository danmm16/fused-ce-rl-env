# fused-ce-rl-env

An RL environment for LLM training: **memory-bounded fused linear cross-entropy for a large-vocabulary language model head**.

The policy must implement `fused_linear_cross_entropy(hidden, weight, targets, ignore_index, reduction)` so that it returns the same loss and gradients as `F.cross_entropy(hidden.double() @ weight.double().T, targets)` without ever materializing the `(N, V)` logits, to tight tolerances, stably at logit magnitude 1e4, under a driver-measured 8 GiB GPU memory cap, within a bounded factor of a reference implementation, with extra reward for approaching fused-kernel speed. This is the problem solved in production by Liger Kernel's fused linear cross-entropy and by Apple's "Cut Your Losses in Large-Vocabulary Language Models" (Wijmans et al., 2024).

The full design write-up (why the environment is interesting, the prompt, the judge, reward hacking and reward denial analysis) is in the accompanying assessment PDF; `prompt.md` is the prompt the agent sees.

## Verification status

Be explicit about this before relying on the repo:

- **Verified in a CPU-only sandbox without torch:** the torch-free logic tests in `scripts/test_logic.py` (scoring, ceiling fallback, static import gate, seed derivation, case invariants) and syntax checks of every file.
- **Written carefully but not yet executed:** everything that needs torch (`common.py`, `reference.py`, `check.py`, the chunked float64 reference, the precompute script, the runner, the judge pipeline) and everything that needs a GPU (the Triton kernels in `judge/references/fused_triton.py`, NVML monitoring, the cgroup/privilege wrappers, the timing protocol).

Run `scripts/smoke_cpu.sh` on any machine with torch, then `scripts/validate_references_gpu.sh` on a GPU box, before using the judge for training. The judge is designed to fail closed: if the fused reference does not run, the speed ceiling falls back to half the chunked reference's time; if driver-level monitoring is unavailable, that is recorded in the result as a warning rather than silently passing.

## Layout

```
prompt.md                          the task prompt shown to the agent
env/workspace/                     copied to /workspace in the agent image
  tests/reference.py               float64 reference that DEFINES the semantics (materializing; small sizes)
  tests/common.py                  case schema, deterministic chunked input generation, tolerances, comparison, digests
  tests/check.py                   public harness: interface, small-shape correctness, --large memory/time probe
  tests/README.md                  restates the hidden judge's shapes, caps and tolerances
  submission/                      the agent writes fused_ce.py here
judge/                             private; never in the agent image
  cases.py                         12 hidden cases, timing configuration, caps, timeouts, salted seeds
  ref_chunked_fp64.py              exact float64 semantics without the (N, V) tensor (large case references)
  precompute.py                    precomputes references per salt; cross-validates against reference.py
  runner.py                        the ONLY process that imports the submission; one mode per gate
  monitor.py                       driver-level (NVML) peak-memory sampler and idle checks
  judge.py                         orchestrator: gates, correctness, memory, timing, score, result.json
  references/chunked_torch.py      plain chunked PyTorch reference (T_slow) and model solution
  references/fused_triton.py       fused Triton reference (T_fast): GEMM+logsumexp fusion, recompute in backward
  references/noop.py               baseline for the timing protocol's fixed overhead
examples/                          model solution and two deliberately wrong submissions (true-negative checks)
scripts/                           test_logic.py, smoke_cpu.sh, validate_references_gpu.sh, run_judge_gpu.sh
Dockerfile                         two targets from one base: agent (no judge) and judge
```

## Running it

Agent side (inside the `agent` image, no network):

```
python /workspace/tests/check.py            # interface + small-shape correctness
python /workspace/tests/check.py --large    # memory and timing probe on the large configuration
```

Judge side (inside the `judge` image, with only `/workspace/submission` copied in from the episode):

```
export JUDGE_SEED_SALT=<secret>
python -m judge.precompute --device cuda --cases all        # once per salt; large case takes a few minutes on a GPU
python -m judge.judge --submission /workspace/submission --device cuda --cases all --output result.json
```

`result.json` contains the score, pass/fail, every gate's details, memory peaks, timing windows and any warnings or judge errors. Exit code 0 = pass, 1 = fail, 2 = judge error (environment problem, never blamed on the submission).

CPU smoke test of the whole pipeline (skips the memory and timing gates): `scripts/smoke_cpu.sh`.

## Scoring

All of the following are hard gates; any failure scores 0:

1. `fused_ce.py` exists; imports limited to the standard library, torch, triton, numpy and local files.
2. Fresh-process import and signature binding within 10 minutes.
3. Every hidden case: finite outputs of the right shape and dtype, loss within `1e-4 * max(1, |ref|)`, gradients within relative Frobenius error `1e-2`, exact zeros at ignored rows; one case has logits around 1e4.
4. Large configuration (N = 16384, D = 4096, V = 262144, bf16): driver-reported GPU memory across all processes, sampled every millisecond by the judge, at most 8 GiB; the child's own `max_memory_reserved()` can only raise the number.
5. Timing: at most 3x the chunked reference's time; every timed repetition's loss and gradient digests match the fused reference on the same seeded inputs.

Then `score = 0.5 + 0.5 * clip((T_slow - T_sub) / (T_slow - T_fast), 0, 1)`, where T_slow and T_fast are the chunked and fused references timed on the same GPU minutes earlier (noop baseline subtracted). If the fused reference is not at least 20 percent faster than the chunked one on the judge hardware, the ceiling defaults to half of T_slow. Binary signal if needed: pass iff score >= 0.5.

## Why it resists reward hacking

- Memory is read from the NVIDIA driver by the judge process, summed over every process on the single visible device; PyTorch counters inside the child are used only as a floor. Host RAM is capped by cgroup; PCIe or disk spills fail the time gate.
- Time is the judge's wall clock from a start marker printed by the judge-owned runner to process exit (first marker wins, no marker fails), with the same protocol and noop baseline applied to the references. Each timed repetition uses fresh seeded inputs, and its outputs are checked against the fused reference's outputs through fixed random projections, so caching and wrong-but-fast answers both fail.
- The submission runs in a fresh child process, as an unprivileged user where available, in a container built fresh from the image with only `/workspace/submission` copied in. The parent never imports it, loads its outputs with `weights_only=True`, and computes references from precomputed float64 data.
- Inputs come from seeds derived from a secret salt, so nothing can be hard-coded; the only way to produce the right numbers is to compute them.

## Why it avoids reward denial

- Semantics are defined by a short reference implementation the agent can read and run; every edge case is stated or excluded; the public harness exercises the same interface as the hidden judge.
- Tolerances leave a several-fold margin for implementations that keep float32 logits and return bf16 gradients (expected relative Frobenius error a few times 1e-3 against 1e-2); determinism is not required.
- The memory cap has about 1 GiB of headroom over the chunked reference's peak, with expandable segments enabled; the prompt gives the agent the memory arithmetic.
- Time limits are relative to references measured minutes earlier on the same GPU; compilation and autotuning are excluded by the warm-up; generous import and first-call budgets.
- Judge-side failures (reference fails to run, generator fingerprint drift, no monitor) are reported as judge errors or warnings, never as submission failures.

## Calibration checklist before training

1. `scripts/validate_references_gpu.sh`: both references pass every gate; `submission_naive` fails on memory; `submission_bf16_logits` fails on correctness.
2. Record the observed loss and gradient errors of both references over the hidden suite (20 runs); confirm the tolerances are at least 5x the largest observed error, otherwise relax them in `common.py` and `prompt.md` together.
3. Record the driver-reported peak of the chunked reference on the large case; confirm at least 1 GiB of headroom under the 8 GiB cap.
4. Record T_slow and T_fast; confirm the fused reference is clearly faster, otherwise tune its block sizes or accept the fallback ceiling.
5. Set a private `JUDGE_SEED_SALT`, precompute, and store `judge/data/<salt-tag>/` with the judge image.
