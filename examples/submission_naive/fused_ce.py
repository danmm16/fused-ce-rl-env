"""Deliberately wrong example: correct values, but materializes the full (N, V) logits.

Expected judge outcome: passes every small correctness case, then fails the
memory gate on the large configuration (or raises CUDA OOM on a smaller GPU,
which is also a failure). Used to confirm the judge produces true negatives.
"""
import torch
import torch.nn.functional as F


def fused_linear_cross_entropy(hidden, weight, targets, ignore_index=-100, reduction="mean"):
    logits = hidden.float() @ weight.float().T          # (N, V) float32: 16 GiB on the large case
    return F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction=reduction)
