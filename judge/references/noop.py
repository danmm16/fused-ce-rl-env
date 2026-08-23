"""No-op implementation used to measure the timing protocol's fixed overhead
(process start, CUDA initialization, input generation, digests)."""
import torch


def fused_linear_cross_entropy(hidden, weight, targets, ignore_index=-100, reduction="mean"):
    if reduction == "none":
        return torch.zeros((hidden.shape[0],), dtype=torch.float32, device=hidden.device)
    return torch.zeros((), dtype=torch.float32, device=hidden.device)
