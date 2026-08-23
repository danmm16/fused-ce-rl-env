"""Plain chunked PyTorch implementation of fused_linear_cross_entropy.

Judge reference T_slow, and a model solution: it satisfies every constraint
in prompt.md (float32 logits, recomputation in backward, no (N, V) tensor,
no float32 copy of the full weight). It chunks over the vocabulary so that
grad_weight rows are produced once per chunk and never accumulated across
chunks; grad_hidden is accumulated in a float32 (N, D) buffer.

Self-contained: copy this file to /workspace/submission/fused_ce.py to use it
as a submission.
"""
from __future__ import annotations

import contextlib

import torch

DEFAULT_CHUNK = 8192
_OUT_DTYPE_OK = None


def _mm_out_dtype_supported() -> bool:
    """Does this torch build support torch.mm(bf16, bf16, out_dtype=float32) on CUDA?"""
    global _OUT_DTYPE_OK
    if _OUT_DTYPE_OK is None:
        _OUT_DTYPE_OK = False
        try:
            if torch.cuda.is_available():
                a = torch.ones((16, 16), dtype=torch.bfloat16, device="cuda")
                r = torch.mm(a, a, out_dtype=torch.float32)
                _OUT_DTYPE_OK = bool(r.dtype == torch.float32)
        except Exception:
            _OUT_DTYPE_OK = False
    return _OUT_DTYPE_OK


@contextlib.contextmanager
def _matmul_precision(input_dtype: torch.dtype):
    """bf16-valued operands are exact under TF32 (7-bit vs 10-bit mantissa), so TF32 is safe
    and about twice as fast for them; genuine float32 inputs need full precision."""
    if not torch.cuda.is_available():
        yield
        return
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high" if input_dtype == torch.bfloat16 else "highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev)


def _logits_fp32(hidden: torch.Tensor, hidden32: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
    """(N, c) float32 logits for a weight chunk wc of shape (c, D); never bf16."""
    if hidden.dtype == torch.bfloat16 and hidden.is_cuda and _mm_out_dtype_supported():
        return torch.mm(hidden, wc.T, out_dtype=torch.float32)
    return hidden32 @ wc.float().T


class _ChunkedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, ignore_index, reduction, chunk):
        N, D = hidden.shape
        V = weight.shape[0]
        dev = hidden.device
        valid = targets != ignore_index
        tgt = torch.where(valid, targets, torch.zeros_like(targets))
        hidden32 = hidden.float()
        m = torch.full((N,), float("-inf"), dtype=torch.float32, device=dev)
        l = torch.zeros((N,), dtype=torch.float32, device=dev)
        tlog = torch.zeros((N,), dtype=torch.float32, device=dev)
        with _matmul_precision(hidden.dtype):
            for v0 in range(0, V, chunk):
                v1 = min(V, v0 + chunk)
                lg = _logits_fp32(hidden, hidden32, weight[v0:v1])
                in_chunk = valid & (tgt >= v0) & (tgt < v1)
                idx = (tgt - v0).clamp_(0, v1 - v0 - 1)
                tlog = torch.where(in_chunk, lg.gather(1, idx[:, None]).squeeze(1), tlog)
                m_new = torch.maximum(m, lg.amax(dim=1))
                lg.sub_(m_new[:, None]).exp_()
                l = l * torch.exp(m - m_new) + lg.sum(dim=1)
                m = m_new
                del lg
        lse = m + torch.log(l)
        per_row = torch.where(valid, lse - tlog, torch.zeros_like(lse))
        nvalid = valid.sum()
        if reduction == "mean":
            loss = per_row.sum() / nvalid
        elif reduction == "sum":
            loss = per_row.sum()
        else:
            loss = per_row
        ctx.save_for_backward(hidden, weight, tgt, valid, lse, nvalid)
        ctx.reduction = reduction
        ctx.chunk = chunk
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, tgt, valid, lse, nvalid = ctx.saved_tensors
        reduction, chunk = ctx.reduction, ctx.chunk
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        N, D = hidden.shape
        V = weight.shape[0]
        dev = hidden.device
        go = grad_out.float()
        if reduction == "mean":
            row_scale = valid.float() * (go / nvalid)
        else:  # "sum" (go is 0-dim) or "none" (go has shape (N,))
            row_scale = valid.float() * go
        hidden32 = hidden.float()
        gh32 = torch.zeros((N, D), dtype=torch.float32, device=dev) if need_h else None
        gw = torch.empty_like(weight) if need_w else None
        with _matmul_precision(hidden.dtype):
            for v0 in range(0, V, chunk):
                v1 = min(V, v0 + chunk)
                wc = weight[v0:v1]
                p = _logits_fp32(hidden, hidden32, wc)
                p.sub_(lse[:, None]).exp_()
                in_chunk = valid & (tgt >= v0) & (tgt < v1)
                rows = in_chunk.nonzero(as_tuple=False).flatten()
                if rows.numel() > 0:
                    p[rows, tgt[rows] - v0] -= 1.0
                p.mul_(row_scale[:, None])
                if need_h:
                    gh32.addmm_(p, wc.float())
                if need_w:
                    gw[v0:v1] = (p.T @ hidden32).to(weight.dtype)
                del p
        gh = gh32.to(hidden.dtype) if need_h else None
        return gh, gw, None, None, None, None


def _validate(hidden, weight, targets, reduction):
    if hidden.dim() != 2 or weight.dim() != 2 or targets.dim() != 1:
        raise ValueError("hidden must be (N, D), weight (V, D), targets (N,)")
    if hidden.shape[1] != weight.shape[1] or hidden.shape[0] != targets.shape[0]:
        raise ValueError("shape mismatch between hidden, weight and targets")
    if hidden.dtype != weight.dtype or hidden.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("hidden and weight must share dtype bfloat16 or float32")
    if targets.dtype != torch.int64:
        raise ValueError("targets must be int64")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"unknown reduction {reduction!r}")


def fused_linear_cross_entropy(hidden, weight, targets, ignore_index=-100, reduction="mean",
                               chunk_size=DEFAULT_CHUNK):
    _validate(hidden, weight, targets, reduction)
    chunk = max(1, min(int(chunk_size), weight.shape[0]))
    return _ChunkedLinearCE.apply(hidden, weight, targets, int(ignore_index), reduction, chunk)
