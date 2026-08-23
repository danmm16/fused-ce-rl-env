"""Float64 reference semantics for fused_linear_cross_entropy.

This file DEFINES what the submission must compute. It materializes the full
(N, V) logits in float64, so it is only usable at small sizes. The hidden
judge uses a chunked float64 implementation of exactly the same quantities.
"""
import torch
import torch.nn.functional as F


def reference_loss(hidden, weight, targets, ignore_index=-100, reduction="mean"):
    logits = hidden.double() @ weight.double().T
    return F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction=reduction)


def reference_outputs(hidden, weight, targets, ignore_index=-100, reduction="mean", grad_output=None):
    """Loss (float32) and float64 gradients with respect to hidden and weight.

    For reduction="none", grad_output is the (N,) upstream gradient used in backward
    (a vector of ones if not given). Gradients are returned for both inputs regardless
    of requires_grad; callers select what they need.
    """
    h = hidden.detach().double().requires_grad_(True)
    w = weight.detach().double().requires_grad_(True)
    loss = reference_loss(h, w, targets, ignore_index=ignore_index, reduction=reduction)
    if reduction == "none":
        go = torch.ones_like(loss) if grad_output is None else grad_output.detach().to(loss)
        loss.backward(go)
    else:
        loss.backward()
    return loss.detach().float(), h.grad.detach(), w.grad.detach()
