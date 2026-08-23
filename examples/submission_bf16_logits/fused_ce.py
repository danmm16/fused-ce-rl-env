"""Deliberately wrong example: chunked and memory-efficient, but logits are rounded to
bfloat16 before the softmax (the cuBLAS bf16 output dtype), a shortcut some production
kernels take.

Expected judge outcome: fails the loss tolerance on bfloat16 cases. At logit magnitude
1e4 a bfloat16 logit has a spacing of 64, so the large-magnitude case fails by a wide
margin; at ordinary magnitudes the rounding error of roughly 0.1 to 0.5 on each logit
already exceeds the 1e-4 relative tolerance on the loss. float32 cases pass.
"""
import torch


class _Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, ignore_index, reduction, chunk):
        N, D = hidden.shape
        V = weight.shape[0]
        dev = hidden.device
        valid = targets != ignore_index
        tgt = torch.where(valid, targets, torch.zeros_like(targets))
        m = torch.full((N,), float("-inf"), dtype=torch.float32, device=dev)
        l = torch.zeros((N,), dtype=torch.float32, device=dev)
        tlog = torch.zeros((N,), dtype=torch.float32, device=dev)
        for v0 in range(0, V, chunk):
            v1 = min(V, v0 + chunk)
            lg = (hidden @ weight[v0:v1].T).float()          # rounded to the input dtype first
            in_chunk = valid & (tgt >= v0) & (tgt < v1)
            idx = (tgt - v0).clamp_(0, v1 - v0 - 1)
            tlog = torch.where(in_chunk, lg.gather(1, idx[:, None]).squeeze(1), tlog)
            m_new = torch.maximum(m, lg.amax(dim=1))
            l = l * torch.exp(m - m_new) + torch.exp(lg - m_new[:, None]).sum(dim=1)
            m = m_new
        lse = m + torch.log(l)
        per_row = torch.where(valid, lse - tlog, torch.zeros_like(lse))
        nvalid = valid.sum()
        loss = per_row.sum() / nvalid if reduction == "mean" else (per_row.sum() if reduction == "sum" else per_row)
        ctx.save_for_backward(hidden, weight, tgt, valid, lse, nvalid)
        ctx.reduction, ctx.chunk = reduction, chunk
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, tgt, valid, lse, nvalid = ctx.saved_tensors
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        N, D = hidden.shape
        V = weight.shape[0]
        go = grad_out.float()
        row_scale = valid.float() * (go / nvalid if ctx.reduction == "mean" else go)
        gh32 = torch.zeros((N, D), dtype=torch.float32, device=hidden.device) if need_h else None
        gw = torch.empty_like(weight) if need_w else None
        for v0 in range(0, V, ctx.chunk):
            v1 = min(V, v0 + ctx.chunk)
            wc = weight[v0:v1]
            p = torch.exp((hidden @ wc.T).float() - lse[:, None])
            in_chunk = valid & (tgt >= v0) & (tgt < v1)
            rows = in_chunk.nonzero(as_tuple=False).flatten()
            if rows.numel() > 0:
                p[rows, tgt[rows] - v0] -= 1.0
            p.mul_(row_scale[:, None])
            if need_h:
                gh32.add_(torch.mm(p.to(hidden.dtype), wc))
            if need_w:
                torch.mm(p.to(hidden.dtype).T, hidden, out=gw[v0:v1])
        return (gh32.to(hidden.dtype) if need_h else None), gw, None, None, None, None


def fused_linear_cross_entropy(hidden, weight, targets, ignore_index=-100, reduction="mean"):
    chunk = max(1, min(8192, weight.shape[0]))
    return _Fn.apply(hidden, weight, targets, int(ignore_index), reduction, chunk)
