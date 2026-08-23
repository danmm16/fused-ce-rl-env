# Public tests

Files here:

- reference.py: the float64 reference that defines the semantics (materializes logits; small sizes only).
- common.py: case schema, deterministic input generation, tolerances, comparison code. The hidden judge uses this same file.
- check.py: run it with `python /workspace/tests/check.py` (add `--large` on a GPU for the memory and timing probe).

What the hidden judge adds on top of check.py:

- Different seeds and shapes, including N = 1, N = 5, N = 4097 with V = 50257, V = 131072, V = 2, D = 8192, every requires_grad pattern, all three reductions, 30 percent ignored targets, and a non-default ignore_index.
- A large-magnitude case: bfloat16 inputs at D = 4096 scaled so logits are around 1e4 (N = 2048, V = 32768).
- The large configuration N = 16384, D = 4096, V = 262144 (bfloat16, both inputs requiring grad) with:
  - driver-reported GPU memory (all processes, CUDA context and allocator cache included) capped at 8 GiB, sampled every millisecond from outside your process;
  - host RAM capped at 8 GiB for your process;
  - wall time at most 3x the judge's plain chunked PyTorch reference, with the score rising linearly to the speed of the judge's fused Triton kernel.
- Every run happens in a fresh process with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, /workspace/submission as the working directory and on sys.path, and only /workspace/submission copied into a fresh container.

Tolerances (common.py): loss |out - ref| <= 1e-4 * max(1, |ref|); gradients ||g - g_ref||_F <= 1e-2 * ||g_ref||_F.
