"""Fused Triton implementation of fused_linear_cross_entropy (judge reference T_fast).

Forward: a tiled Triton GEMM computes float32 logit tiles on bf16 tensor cores
and reduces each tile, in registers, to a (max, sum-exp) partial plus the
target logit. Logits never reach memory. The partials are merged into the
logsumexp in PyTorch.

Backward: per vocabulary chunk (8192 rows of the weight), a Triton kernel
recomputes the logit tiles and writes S = (softmax - onehot) * row_scale in
the input dtype; grad_hidden += S @ W_chunk and grad_weight[chunk] = S^T @ H
run in cuBLAS with float32 accumulation. grad_hidden is accumulated across
chunks in a float32 buffer.

Genuine float32 inputs (small cases only) use the chunked PyTorch reference,
which runs full-precision GEMMs; the Triton path is for bfloat16 on CUDA.

NOTE: this kernel was written without access to a GPU. Run
tests/check.py against it before trusting it as the timing ceiling; the judge
falls back to a ceiling of half the chunked reference's time if this
implementation fails (see judge/cases.py).
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

try:
    from . import chunked_torch as _fallback
except ImportError:  # used as a standalone copy next to chunked_torch.py
    import chunked_torch as _fallback  # type: ignore

BLOCK_N = 64
BLOCK_V = 128
BLOCK_D = 64
GROUP_N = 8
NUM_WARPS = 4
NUM_STAGES = 3
CHUNK = 8192


if _HAS_TRITON:

    @triton.jit
    def _tile_logits(h_ptr, w_ptr, offs_n, offs_v, n_mask, v_mask, D,
                     stride_hn, stride_hd, stride_wv, stride_wd,
                     BLOCK_N: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_D: tl.constexpr):
        """float32 (BLOCK_N, BLOCK_V) tile of hidden @ weight.T, accumulated over D."""
        acc = tl.zeros((BLOCK_N, BLOCK_V), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + tl.arange(0, BLOCK_D)
            d_mask = offs_d < D
            h = tl.load(h_ptr + offs_n[:, None] * stride_hn + offs_d[None, :] * stride_hd,
                        mask=n_mask[:, None] & d_mask[None, :], other=0.0)
            w = tl.load(w_ptr + offs_d[:, None] * stride_wd + offs_v[None, :] * stride_wv,
                        mask=d_mask[:, None] & v_mask[None, :], other=0.0)
            acc += tl.dot(h, w)
        return acc

    @triton.jit
    def _fwd_partials_kernel(h_ptr, w_ptr, tgt_ptr, pm_ptr, pl_ptr, tlog_ptr,
                             N, V, D, stride_hn, stride_hd, stride_wv, stride_wd, stride_pn,
                             BLOCK_N: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_D: tl.constexpr,
                             GROUP_N: tl.constexpr):
        pid = tl.program_id(0)
        num_n = tl.cdiv(N, BLOCK_N)
        num_v = tl.cdiv(V, BLOCK_V)
        # grouped tile ordering (as in the Triton matmul tutorial) for L2 reuse
        group_size = GROUP_N * num_v
        group_id = pid // group_size
        first_n = group_id * GROUP_N
        group_n = tl.minimum(num_n - first_n, GROUP_N)
        pid_n = first_n + (pid % group_size) % group_n
        pid_v = (pid % group_size) // group_n
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_v = (pid_v * BLOCK_V + tl.arange(0, BLOCK_V)).to(tl.int64)
        n_mask = offs_n < N
        v_mask = offs_v < V
        acc = _tile_logits(h_ptr, w_ptr, offs_n, offs_v, n_mask, v_mask, D,
                           stride_hn, stride_hd, stride_wv, stride_wd, BLOCK_N, BLOCK_V, BLOCK_D)
        acc = tl.where(v_mask[None, :], acc, float("-inf"))
        tmax = tl.max(acc, axis=1)
        tsum = tl.sum(tl.exp(acc - tmax[:, None]), axis=1)
        tl.store(pm_ptr + offs_n * stride_pn + pid_v, tmax, mask=n_mask)
        tl.store(pl_ptr + offs_n * stride_pn + pid_v, tsum, mask=n_mask)
        tgt = tl.load(tgt_ptr + offs_n, mask=n_mask, other=0)
        is_tgt = offs_v[None, :] == tgt[:, None]
        tval = tl.sum(tl.where(is_tgt, acc, 0.0), axis=1)
        in_block = (tgt >= pid_v * BLOCK_V) & (tgt < pid_v * BLOCK_V + BLOCK_V)
        tl.store(tlog_ptr + offs_n, tval, mask=n_mask & in_block)

    @triton.jit
    def _bwd_s_kernel(h_ptr, w_ptr, tgt_ptr, lse_ptr, rs_ptr, s_ptr,
                      N, V1, D, v_base, stride_hn, stride_hd, stride_wv, stride_wd, stride_sn,
                      BLOCK_N: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_D: tl.constexpr,
                      GROUP_N: tl.constexpr):
        pid = tl.program_id(0)
        num_n = tl.cdiv(N, BLOCK_N)
        num_v = tl.cdiv(V1 - v_base, BLOCK_V)
        # grouped tile ordering (as in the Triton matmul tutorial) for L2 reuse
        group_size = GROUP_N * num_v
        group_id = pid // group_size
        first_n = group_id * GROUP_N
        group_n = tl.minimum(num_n - first_n, GROUP_N)
        pid_n = first_n + (pid % group_size) % group_n
        pid_v = (pid % group_size) // group_n
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_v = (v_base + pid_v * BLOCK_V + tl.arange(0, BLOCK_V)).to(tl.int64)
        n_mask = offs_n < N
        v_mask = offs_v < V1
        acc = _tile_logits(h_ptr, w_ptr, offs_n, offs_v, n_mask, v_mask, D,
                           stride_hn, stride_hd, stride_wv, stride_wd, BLOCK_N, BLOCK_V, BLOCK_D)
        lse = tl.load(lse_ptr + offs_n, mask=n_mask, other=0.0)
        rs = tl.load(rs_ptr + offs_n, mask=n_mask, other=0.0)
        tgt = tl.load(tgt_ptr + offs_n, mask=n_mask, other=-1)
        p = tl.exp(acc - lse[:, None])
        is_tgt = offs_v[None, :] == tgt[:, None]
        s = tl.where(is_tgt, p - 1.0, p) * rs[:, None]
        tl.store(s_ptr + offs_n[:, None] * stride_sn + (offs_v - v_base)[None, :],
                 s.to(s_ptr.dtype.element_ty), mask=n_mask[:, None] & v_mask[None, :])


def _forward_lse(hidden, weight, tgt):
    N, D = hidden.shape
    V = weight.shape[0]
    dev = hidden.device
    num_v = triton.cdiv(V, BLOCK_V)
    pm = torch.empty((N, num_v), dtype=torch.float32, device=dev)
    pl = torch.empty((N, num_v), dtype=torch.float32, device=dev)
    tlog = torch.zeros((N,), dtype=torch.float32, device=dev)
    grid = (triton.cdiv(N, BLOCK_N) * num_v,)
    _fwd_partials_kernel[grid](
        hidden, weight, tgt, pm, pl, tlog, N, V, D,
        hidden.stride(0), hidden.stride(1), weight.stride(0), weight.stride(1), pm.stride(0),
        BLOCK_N=BLOCK_N, BLOCK_V=BLOCK_V, BLOCK_D=BLOCK_D, GROUP_N=GROUP_N,
        num_warps=NUM_WARPS, num_stages=NUM_STAGES)
    M = pm.amax(dim=1)
    L = (pl * torch.exp(pm - M[:, None])).sum(dim=1)
    return M + torch.log(L), tlog


def _backward(hidden, weight, tgt, lse, row_scale, need_h, need_w):
    N, D = hidden.shape
    V = weight.shape[0]
    dev, dt = hidden.device, hidden.dtype
    gh32 = torch.zeros((N, D), dtype=torch.float32, device=dev) if need_h else None
    gw = torch.empty_like(weight) if need_w else None
    for v0 in range(0, V, CHUNK):
        v1 = min(V, v0 + CHUNK)
        c = v1 - v0
        S = torch.empty((N, c), dtype=dt, device=dev)
        grid = (triton.cdiv(N, BLOCK_N) * triton.cdiv(c, BLOCK_V),)
        _bwd_s_kernel[grid](
            hidden, weight, tgt, lse, row_scale, S, N, v1, D, v0,
            hidden.stride(0), hidden.stride(1), weight.stride(0), weight.stride(1), S.stride(0),
            BLOCK_N=BLOCK_N, BLOCK_V=BLOCK_V, BLOCK_D=BLOCK_D, GROUP_N=GROUP_N,
            num_warps=NUM_WARPS, num_stages=NUM_STAGES)
        wc = weight[v0:v1]
        if need_h:
            gh32.add_(torch.mm(S, wc))
        if need_w:
            torch.mm(S.T, hidden, out=gw[v0:v1])
        del S
    return (gh32.to(dt) if need_h else None), gw


class _FusedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, ignore_index, reduction):
        valid = targets != ignore_index
        tgt = torch.where(valid, targets, torch.zeros_like(targets))
        lse, tlog = _forward_lse(hidden, weight, tgt)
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
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, tgt, valid, lse, nvalid = ctx.saved_tensors
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        go = grad_out.float()
        if ctx.reduction == "mean":
            row_scale = valid.float() * (go / nvalid)
        else:
            row_scale = valid.float() * go
        row_scale = row_scale.contiguous()
        gh, gw = _backward(hidden, weight, tgt, lse, row_scale, need_h, need_w)
        return gh, gw, None, None, None


def fused_linear_cross_entropy(hidden, weight, targets, ignore_index=-100, reduction="mean"):
    _fallback._validate(hidden, weight, targets, reduction)
    if not (_HAS_TRITON and hidden.is_cuda and hidden.dtype == torch.bfloat16):
        return _fallback.fused_linear_cross_entropy(hidden, weight, targets,
                                                    ignore_index=ignore_index, reduction=reduction)
    return _FusedLinearCE.apply(hidden.contiguous(), weight.contiguous(), targets.contiguous(),
                                int(ignore_index), reduction)
