#!/usr/bin/env python3
"""Child process used by the judge. This is the ONLY process that imports the submission.

Modes:
  import   import the implementation and bind the required call signature
  case     generate one case's inputs (before importing the implementation), run
           forward + backward, save loss and gradients as plain tensors
  timing   warm-up call, then timed repetitions on fresh GPU-generated inputs;
           prints a start marker the parent timestamps, saves gradient digests

The parent never trusts numbers reported from here for anything that could
improve a score: memory is read from the driver by the parent, time is the
parent's wall clock, correctness is checked by the parent.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sys
import time
import traceback

MARK_START = "JUDGE_TIMING_START"
IMPL_MODULES = {"chunked": "chunked_torch", "fused": "fused_triton", "noop": "noop"}


def _emit(line: str) -> None:
    os.write(1, (line + "\n").encode("utf-8"))


def load_impl(args):
    if args.impl == "submission":
        sys.path.insert(0, args.submission_dir)
        os.chdir(args.submission_dir)
        mod = importlib.import_module("fused_ce")
    else:
        sys.path.insert(0, os.path.dirname(args.judge_dir))
        mod = importlib.import_module(f"judge.references.{IMPL_MODULES[args.impl]}")
    fn = getattr(mod, "fused_linear_cross_entropy", None)
    if fn is None or not callable(fn):
        raise RuntimeError("fused_linear_cross_entropy is missing or not callable")
    return fn


def check_signature(fn, torch) -> None:
    t = torch.zeros(1, 1)
    inspect.signature(fn).bind(t, t, t, ignore_index=-100, reduction="mean")


def _sync(torch, device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def run_case(args, torch, common, report: dict) -> None:
    with open(args.case_json) as f:
        spec = json.load(f)
    case = common.Case.from_dict(spec["case"])
    inp = common.make_inputs(case, int(spec["seed"]), args.device)   # before the import, on purpose
    report["fingerprint"] = common.fingerprint(inp)
    fn = load_impl(args)
    report["imported"] = True

    hidden = inp["hidden"].requires_grad_(case.req_hidden)
    weight = inp["weight"].requires_grad_(case.req_weight)
    targets, grad_output = inp["targets"], inp["grad_output"]
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loss = fn(hidden, weight, targets, ignore_index=case.ignore_index, reduction=case.reduction)
    if not isinstance(loss, torch.Tensor):
        raise TypeError(f"fused_linear_cross_entropy returned {type(loss).__name__}, not a torch.Tensor")
    if case.req_hidden or case.req_weight:
        if case.reduction == "none":
            loss.backward(grad_output)
        else:
            loss.backward()
    _sync(torch, args.device)
    report["elapsed_s"] = time.perf_counter() - t0

    def plain(t):
        return None if t is None else t.detach().cpu().clone()

    out = {"loss": plain(loss),
           "grad_hidden": plain(hidden.grad) if case.req_hidden else None,
           "grad_weight": plain(weight.grad) if case.req_weight else None}
    torch.save(out, args.out)
    if args.device.startswith("cuda"):
        report["max_reserved"] = int(torch.cuda.max_memory_reserved())


def run_timing(args, torch, common, report: dict) -> None:
    with open(args.timing_json) as f:
        spec = json.load(f)
    case = common.Case.from_dict(spec["case"])
    seed_base, reps = int(spec["seed_base"]), int(spec["reps"])
    device = args.device
    fn = load_impl(args)
    report["imported"] = True
    R32 = common.digest_projection(case.D, device, torch.float32)

    def one(inp):
        hidden = inp["hidden"].requires_grad_(True)
        weight = inp["weight"].requires_grad_(True)
        loss = fn(hidden, weight, inp["targets"], ignore_index=case.ignore_index, reduction=case.reduction)
        if isinstance(loss, torch.Tensor) and loss.requires_grad:
            loss.backward()
            gh, gw = hidden.grad, weight.grad
        else:  # no-op baseline: allocate zero gradients so the digest cost is part of the baseline
            gh, gw = torch.zeros_like(hidden), torch.zeros_like(weight)
        return loss, gh, gw

    inp = common.make_inputs(case, seed_base + reps, device, generate_on_device=True)
    one(inp)                                    # untimed warm-up: compilation, autotuning
    _sync(torch, device)
    del inp
    _emit(MARK_START)                           # the parent timestamps the first occurrence of this line

    child_times, digests = [], []
    for r in range(reps):
        inp = common.make_inputs(case, seed_base + r, device, generate_on_device=True)
        _sync(torch, device)
        t0 = time.perf_counter()
        loss, gh, gw = one(inp)
        _sync(torch, device)
        child_times.append(time.perf_counter() - t0)
        digests.append({"loss": loss.detach().float().cpu().clone(),
                        "grad_hidden": common.gradient_digest(gh, R32).cpu(),
                        "grad_weight": common.gradient_digest(gw, R32).cpu()})
        del inp, loss, gh, gw
    torch.save(digests, os.path.join(args.out_dir, f"digests_{args.impl}.pt"))
    report["child_times"] = child_times
    if device.startswith("cuda"):
        report["max_reserved"] = int(torch.cuda.max_memory_reserved())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["import", "case", "timing"], required=True)
    ap.add_argument("--impl", choices=["submission", "chunked", "fused", "noop"], required=True)
    ap.add_argument("--submission-dir", default="/workspace/submission")
    ap.add_argument("--tests-dir", required=True)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--case-json")
    ap.add_argument("--out")
    ap.add_argument("--timing-json")
    ap.add_argument("--out-dir")
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.tests_dir)
    report = {"impl": args.impl, "mode": args.mode, "ok": False, "imported": False}
    try:
        import torch
        import common
        if args.mode == "import":
            fn = load_impl(args)
            report["imported"] = True
            check_signature(fn, torch)
        elif args.mode == "case":
            run_case(args, torch, common, report)
        else:
            run_timing(args, torch, common, report)
        report["ok"] = True
    except BaseException:  # noqa: BLE001  (SystemExit from a submission counts as a failure too)
        report["error"] = traceback.format_exc()
    finally:
        try:
            with open(args.report, "w") as f:
                json.dump(report, f)
        except Exception:
            pass
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
