"""Chunked float64 reference.

Computes exactly the quantities defined by env/workspace/tests/reference.py
without materializing the full (N, V) logits, so it can produce the reference
outputs for the large configuration. Two passes over vocabulary chunks: the
first accumulates the online logsumexp and gathers the target logits, the
second forms (softmax - onehot) * row_scale and the two gradient products.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def fp64_outputs(hidden, weight, targets, ignore_index=-100, reduction="mean", grad_output=None,
                 need_hidden=True, need_weight=True, chunk=4096):
    h = hidden.detach().double()
    N, D = h.shape
    V = weight.shape[0]
    dev = h.device
    tg = targets.detach()
    valid = tg != ignore_index
    tgt = torch.where(valid, tg, torch.zeros_like(tg))

    m = torch.full((N,), float("-inf"), dtype=torch.float64, device=dev)
    l = torch.zeros((N,), dtype=torch.float64, device=dev)
    tlog = torch.zeros((N,), dtype=torch.float64, device=dev)
    for v0 in range(0, V, chunk):
        v1 = min(V, v0 + chunk)
        wc = weight[v0:v1].detach().double()
        lg = h @ wc.T
        m_new = torch.maximum(m, lg.amax(dim=1))
        l = l * torch.exp(m - m_new) + torch.exp(lg - m_new[:, None]).sum(dim=1)
        m = m_new
        in_chunk = valid & (tgt >= v0) & (tgt < v1)
        idx = (tgt - v0).clamp(0, v1 - v0 - 1)
        tlog = torch.where(in_chunk, lg.gather(1, idx[:, None]).squeeze(1), tlog)
        del lg, wc
    lse = m + torch.log(l)
    per_row = torch.where(valid, lse - tlog, torch.zeros_like(lse))
    nvalid = valid.sum().double()

    if reduction == "mean":
        loss = per_row.sum() / nvalid
        row_scale = valid.double() / nvalid
    elif reduction == "sum":
        loss = per_row.sum()
        row_scale = valid.double()
    elif reduction == "none":
        loss = per_row
        go = torch.ones((N,), dtype=torch.float64, device=dev) if grad_output is None else grad_output.detach().double()
        row_scale = valid.double() * go
    else:
        raise ValueError(f"unknown reduction {reduction!r}")

    gh = torch.zeros((N, D), dtype=torch.float64, device=dev) if need_hidden else None
    gw = torch.zeros((V, D), dtype=torch.float64, device=dev) if need_weight else None
    if need_hidden or need_weight:
        for v0 in range(0, V, chunk):
            v1 = min(V, v0 + chunk)
            wc = weight[v0:v1].detach().double()
            p = torch.exp(h @ wc.T - lse[:, None])
            in_chunk = valid & (tgt >= v0) & (tgt < v1)
            rows = in_chunk.nonzero(as_tuple=False).flatten()
            if rows.numel() > 0:
                p[rows, tgt[rows] - v0] -= 1.0
            p.mul_(row_scale[:, None])
            if need_hidden:
                gh.addmm_(p, wc)
            if need_weight:
                gw[v0:v1] = p.T @ h
            del p, wc
    return loss.float(), gh, gw
