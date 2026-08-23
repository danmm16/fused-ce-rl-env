#!/usr/bin/env python3
"""Precompute float64 reference outputs for the hidden cases.

    JUDGE_SEED_SALT=<secret> python -m judge.precompute --device cuda --cases all

Writes judge/data/<salt-tag>/<case>.pt with: loss (float32), grad_hidden and
grad_weight (float32, or None when the case does not require them),
ignored_rows, the input fingerprint and the case definition. Small cases are
cross-validated against the materializing reference in reference.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import DATA_DIR, salt_is_default
from .cases import HIDDEN_CASES, case_seed, salt_tag, select_cases

import torch  # noqa: E402

from common import Case, fingerprint, ignored_rows, make_inputs  # noqa: E402
from reference import reference_outputs  # noqa: E402

from .ref_chunked_fp64 import fp64_outputs  # noqa: E402

CROSS_CHECK_MAX_ELEMENTS = 64 * 1024 * 1024   # N*V limit for the materializing cross-check


def compute_reference(case: Case, seed: int, device: str, cross_check: bool = True) -> dict:
    inp = make_inputs(case, seed, device)
    fp = fingerprint(inp)
    loss, gh, gw = fp64_outputs(inp["hidden"], inp["weight"], inp["targets"],
                                ignore_index=case.ignore_index, reduction=case.reduction,
                                grad_output=inp["grad_output"],
                                need_hidden=case.req_hidden, need_weight=case.req_weight)
    if cross_check and case.N * case.V <= CROSS_CHECK_MAX_ELEMENTS:
        ref_loss, ref_gh, ref_gw = reference_outputs(inp["hidden"], inp["weight"], inp["targets"],
                                                     ignore_index=case.ignore_index,
                                                     reduction=case.reduction,
                                                     grad_output=inp["grad_output"])
        _assert_close("loss", loss.double(), ref_loss.double())
        if case.req_hidden:
            _assert_close("grad_hidden", gh, ref_gh)
        if case.req_weight:
            _assert_close("grad_weight", gw, ref_gw)
    return {
        "case": case.to_dict(),
        "loss": loss.detach().float().cpu(),
        "grad_hidden": gh.float().cpu() if gh is not None else None,
        "grad_weight": gw.float().cpu() if gw is not None else None,
        "ignored_rows": ignored_rows(inp["targets"], case.ignore_index),
        "fingerprint": fp,
    }


def _assert_close(name: str, a: torch.Tensor, b: torch.Tensor, rtol: float = 1e-9) -> None:
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    denom = max(b.norm().item(), 1e-300)
    rel = (a - b).norm().item() / denom
    if not rel <= rtol:
        raise RuntimeError(f"chunked fp64 reference disagrees with materializing reference on {name}: rel={rel:.3e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cases", default="all", help="all | small | comma-separated names")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--no-cross-check", action="store_true")
    args = ap.parse_args()

    if salt_is_default():
        print("WARNING: JUDGE_SEED_SALT is not set; using the public demo salt. Set a secret salt for real use.")
    out_dir = os.path.join(args.data_dir, salt_tag())
    os.makedirs(out_dir, exist_ok=True)
    manifest = {}
    for case in select_cases(args.cases):
        seed = case_seed(case)
        t0 = time.perf_counter()
        ref = compute_reference(case, seed, args.device, cross_check=not args.no_cross_check)
        path = os.path.join(out_dir, f"{case.name}.pt")
        torch.save(ref, path)
        manifest[case.name] = {"fingerprint": ref["fingerprint"], "seconds": round(time.perf_counter() - t0, 2)}
        print(f"{case.name:<30} {time.perf_counter() - t0:7.1f} s  -> {path}")
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
