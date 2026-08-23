#!/usr/bin/env python3
"""Public harness for the fused linear cross-entropy task.

    python /workspace/tests/check.py            # interface + small-shape correctness (CPU or GPU)
    python /workspace/tests/check.py --large    # also probe memory and time on the large configuration (GPU)

Passing this harness is necessary but not sufficient: the hidden judge uses
different seeds and shapes, adds a large-magnitude case, and measures memory
and time from outside your process.
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys
import threading
import time
import traceback

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.dirname(TESTS_DIR)
SUBMISSION_DIR = os.path.join(WORKSPACE, "submission")
PUBLIC_SALT = "public-harness"

sys.path.insert(0, TESTS_DIR)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # match the judge's child env
import torch  # noqa: E402

from common import (Case, compare_outputs, derive_seed, ignored_rows, make_inputs)  # noqa: E402
from reference import reference_outputs  # noqa: E402

PUBLIC_CASES = [
    Case("pub_tiny_fp32", 1, 64, 1000, "fp32", "mean", 0.0, True, True),
    Case("pub_small_bf16_sum", 5, 64, 1000, "bf16", "sum", 0.3, True, False),
    Case("pub_odd_bf16_none", 131, 96, 1031, "bf16", "none", 0.3, False, True),
    Case("pub_mid_fp32_mean", 257, 256, 4097, "fp32", "mean", 0.3, True, True, ignore_index=-1),
    Case("pub_nograd_bf16", 64, 128, 2048, "bf16", "mean", 0.2, False, False),
    Case("pub_scaled_bf16", 64, 512, 2048, "bf16", "mean", 0.0, True, True, scale=4.0),
    Case("pub_v2_fp32_none", 32, 32, 2, "fp32", "none", 0.3, True, True),
]

LARGE = Case("large_probe", 16384, 4096, 262144, "bf16", "mean", 0.3, True, True, tags=("memory",))
MEMORY_CAP_BYTES = 8 * 1024 ** 3


def load_submission(submission_dir: str):
    submission_dir = os.path.abspath(submission_dir)
    if submission_dir not in sys.path:
        sys.path.insert(0, submission_dir)
    os.chdir(submission_dir)
    import fused_ce  # noqa: F401
    fn = getattr(fused_ce, "fused_linear_cross_entropy", None)
    if fn is None or not callable(fn):
        raise RuntimeError("fused_ce.fused_linear_cross_entropy is missing or not callable")
    return fn


def check_signature(fn) -> None:
    sig = inspect.signature(fn)
    h = torch.zeros(1, 1)
    sig.bind(h, h, h, ignore_index=-100, reduction="mean")  # raises TypeError if it cannot bind


def run_case(fn, case: Case, device: str) -> tuple[bool, dict]:
    seed = derive_seed(PUBLIC_SALT, case.name)
    inp = make_inputs(case, seed, device)
    hidden = inp["hidden"].clone().requires_grad_(case.req_hidden)
    weight = inp["weight"].clone().requires_grad_(case.req_weight)
    targets, grad_output = inp["targets"], inp["grad_output"]

    loss = fn(hidden, weight, targets, ignore_index=case.ignore_index, reduction=case.reduction)
    if case.req_hidden or case.req_weight:
        if case.reduction == "none":
            loss.backward(grad_output)
        else:
            loss.backward()
    out = {"loss": loss.detach(),
           "grad_hidden": hidden.grad if case.req_hidden else None,
           "grad_weight": weight.grad if case.req_weight else None}

    ref_loss, gh, gw = reference_outputs(inp["hidden"], inp["weight"], targets,
                                         ignore_index=case.ignore_index, reduction=case.reduction,
                                         grad_output=grad_output)
    ref = {"loss": ref_loss, "grad_hidden": gh, "grad_weight": gw,
           "ignored_rows": ignored_rows(targets, case.ignore_index)}
    return compare_outputs(out, ref, case)


class _NvmlSampler:
    """Best-effort in-process sampler of driver-reported device memory (needs pynvml)."""

    def __init__(self, index: int = 0, interval_s: float = 0.001):
        self.peak = None
        self._stop = threading.Event()
        self._interval = interval_s
        try:
            import pynvml
            pynvml.nvmlInit()
            self._h = pynvml.nvmlDeviceGetHandleByIndex(index)
            self._nvml = pynvml
        except Exception:
            self._nvml = None
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        self.peak = 0
        while not self._stop.is_set():
            try:
                used = self._nvml.nvmlDeviceGetMemoryInfo(self._h).used
                self.peak = max(self.peak, used)
            except Exception:
                pass
            time.sleep(self._interval)

    def __enter__(self):
        if self._nvml is not None:
            self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._nvml is not None:
            self._t.join(timeout=1.0)


def large_probe(fn, device: str) -> None:
    print(f"\nLarge configuration probe: N={LARGE.N} D={LARGE.D} V={LARGE.V} bf16, both inputs requiring grad")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    inp = make_inputs(LARGE, derive_seed(PUBLIC_SALT, LARGE.name), device, generate_on_device=True)
    hidden = inp["hidden"].requires_grad_(True)
    weight = inp["weight"].requires_grad_(True)
    targets = inp["targets"]

    def one():
        hidden.grad = None
        weight.grad = None
        loss = fn(hidden, weight, targets, ignore_index=LARGE.ignore_index, reduction=LARGE.reduction)
        loss.backward()
        return loss

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    loss = one()  # warm-up (compilation, autotuning)
    torch.cuda.synchronize()
    print(f"  warm-up call: {time.perf_counter() - t0:.2f} s, loss={loss.item():.6f}, "
          f"finite grads: {bool(torch.isfinite(hidden.grad).all()) and bool(torch.isfinite(weight.grad).all())}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times = []
    with _NvmlSampler() as samp:
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            one()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    reserved = torch.cuda.max_memory_reserved()
    print(f"  forward+backward: {min(times):.3f} s (best of 3)")
    print(f"  torch.cuda.max_memory_reserved(): {reserved / 1024**3:.2f} GiB (cap is {MEMORY_CAP_BYTES / 1024**3:.0f} GiB as seen by the driver)")
    if samp.peak is not None:
        print(f"  driver-reported peak (NVML, all processes): {samp.peak / 1024**3:.2f} GiB"
              f" -> {'OK' if samp.peak <= MEMORY_CAP_BYTES else 'OVER THE CAP'}")
    else:
        print("  pynvml not available in this process; check nvidia-smi in another terminal for the driver view")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default=SUBMISSION_DIR)
    ap.add_argument("--large", action="store_true", help="also run the large-configuration memory/time probe (GPU)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if not os.path.isfile(os.path.join(args.submission, "fused_ce.py")):
        print(f"FAIL: {os.path.join(args.submission, 'fused_ce.py')} does not exist")
        return 1
    try:
        fn = load_submission(args.submission)
        check_signature(fn)
        print("interface: OK")
    except Exception:
        print("FAIL: could not import fused_ce or bind the required signature")
        traceback.print_exc()
        return 1

    failures = 0
    for case in PUBLIC_CASES:
        try:
            ok, details = run_case(fn, case, args.device)
        except Exception as e:  # noqa: BLE001
            ok, details = False, {"exception": repr(e)}
            traceback.print_exc()
        failures += 0 if ok else 1
        summary = ", ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in details.items())
        print(f"{'PASS' if ok else 'FAIL'}  {case.name:<22} N={case.N} D={case.D} V={case.V} {case.dtype} {case.reduction}  {summary}")

    probe_failed = False
    if args.large:
        if args.device != "cuda":
            print("--large needs a CUDA device")
        else:
            try:
                large_probe(fn, args.device)
            except Exception:
                probe_failed = True
                print("FAIL: large probe raised")
                traceback.print_exc()

    print(f"\n{len(PUBLIC_CASES) - failures}/{len(PUBLIC_CASES)} public cases passed"
          + ("" if failures == 0 else "  (fix these before finishing)"))
    return 0 if failures == 0 and not probe_failed else 1


if __name__ == "__main__":
    sys.exit(main())
