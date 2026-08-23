# Task

Your task is to implement a memory-efficient fused linear cross-entropy loss for a large-vocabulary language model head.

Background. The last step of a transformer language model multiplies hidden states of shape (N, D) by an output embedding of shape (V, D) to produce logits of shape (N, V), then takes cross-entropy against target token ids. At N = 16384 and V = 262144 the logits alone occupy 8 GiB in bfloat16 and 16 GiB in float32, and their gradient occupies the same again. You must compute the loss and the gradients with respect to both inputs without ever materializing the full (N, V) logits or their gradient, while matching a float64 reference to the tolerances below.

Deliverable. Create /workspace/submission/fused_ce.py defining

    def fused_linear_cross_entropy(hidden, weight, targets, ignore_index=-100, reduction="mean"):

You may add other files inside /workspace/submission/ and import them from fused_ce.py. The judge runs with /workspace/submission/ as the working directory and on sys.path, and calls the function as fused_linear_cross_entropy(hidden, weight, targets, ignore_index=..., reduction=...). The judge copies only /workspace/submission/ into a fresh container built from the same image as this machine. No other change you make here (files elsewhere, installed packages, environment variables) exists when the judge runs.

Inputs, guaranteed by the judge:

- hidden: CUDA tensor, shape (N, D), dtype torch.bfloat16 or torch.float32, contiguous.
- weight: CUDA tensor, shape (V, D), same dtype and device as hidden, contiguous. There is no bias.
- targets: CUDA tensor, shape (N,), dtype torch.int64. Each entry is in [0, V) or equals ignore_index. At least one entry is not ignored.
- N >= 1, D >= 1, V >= 2, D <= 8192, V <= 262144. N, D and V are not necessarily powers of two or multiples of any block size.
- ignore_index is a Python int (default -100). reduction is "mean", "sum" or "none".
- hidden.requires_grad and weight.requires_grad are each independently True or False.

Required result. Define logits = hidden.double() @ weight.double().T and ref = torch.nn.functional.cross_entropy(logits, targets, ignore_index=ignore_index, reduction=reduction). Your function must return a plain torch.Tensor on the same device:

- for reduction "mean" or "sum": a 0-dimensional float32 tensor equal to ref within tolerance;
- for reduction "none": a float32 tensor of shape (N,) equal to ref within tolerance, with exactly 0.0 at ignored positions.

"mean" divides by the number of non-ignored targets. This reference is implemented verbatim in /workspace/tests/reference.py; it defines the semantics and is only usable at small sizes.

Autograd. The returned tensor must support backward. After loss.backward(), or loss.backward(g) for reduction "none" with an arbitrary float32 vector g of shape (N,), hidden.grad and weight.grad must be populated for each input that requires grad, with the same shape and dtype as that input. Rows of hidden.grad at ignored positions must be exactly zero. When neither input requires grad the function must still return the correct loss.

Accuracy, checked against the float64 reference:

- loss: |out - ref| <= 1e-4 * max(1, |ref|), elementwise for "none"; every output must be finite;
- gradients: ||g - g_ref||_F <= 1e-2 * ||g_ref||_F for each checked gradient.

You must accumulate in float32 or higher internally. One hidden test uses bfloat16 inputs scaled so that logits have magnitudes around 1e4; loss and gradients must stay accurate and finite there. Storing logits in bfloat16, or exponentiating without subtracting the row maximum, will fail that test.

Memory. The judge runs N = 16384, D = 4096, V = 262144 in bfloat16 with both inputs requiring grad. During import of your module, the forward pass and the backward pass, the total GPU memory in use on the device as reported by the NVIDIA driver (what nvidia-smi shows: all processes combined, including the CUDA context and memory cached by PyTorch's allocator) must never exceed 8 GiB. For orientation: the inputs and the two gradient buffers occupy about 4.25 GiB and the CUDA context about 0.5 GiB, leaving roughly 3 GiB for everything else; the (N, V) logits alone would be 8 GiB in bfloat16, and a float32 copy of the full weight matrix would be 4 GiB. The judge sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True when running your code. You can check your own usage with nvidia-smi or torch.cuda.max_memory_reserved(). The process running your code is limited to 8 GiB of host RAM, so moving the logits to the CPU is not an option.

Speed. For the configuration above, one forward plus backward must take at most 3 times the wall time of the judge's own plain chunked PyTorch implementation, which the judge times on the same GPU immediately before running your code (roughly one to two seconds on an A100). Within that limit, your score increases linearly with speed and reaches the maximum when your implementation is as fast as the judge's fused Triton kernel. Timing uses one untimed warm-up call followed by 10 timed repetitions on fresh random inputs, so compilation and autotuning are not counted, and results cannot be reused between calls.

Environment and rules:

- One NVIDIA GPU, no internet. Available: Python 3.11, PyTorch 2.x with CUDA, Triton, numpy, nvcc. You may write PyTorch code, Triton kernels, or CUDA extensions built with torch.utils.cpp_extension. Packages that already implement this operation (for example liger-kernel, unsloth, cut-cross-entropy) are not installed; importing any third-party package other than torch, triton and numpy fails the submission.
- Your module must import in a fresh process within 10 minutes, and the first call on the large configuration must finish within 5 minutes.
- Run python /workspace/tests/check.py before you finish (add --large to probe memory and time on the large configuration). Passing it is necessary but not sufficient: the hidden judge uses different seeds and shapes, adds the large-magnitude test, and measures memory and time from outside your process.
