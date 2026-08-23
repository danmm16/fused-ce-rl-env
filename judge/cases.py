"""Hidden correctness cases, the timing configuration, and the judge's caps.

Seeds are derived from JUDGE_SEED_SALT (see judge/__init__.py); the case
structure being public is fine, the salt is what stays private.
"""
from __future__ import annotations

import hashlib

from common import Case, derive_seed  # noqa: E402  (tests dir is on sys.path via judge/__init__)

from . import get_salt

# Driver-reported GPU memory cap (all processes, CUDA context and allocator cache included).
MEMORY_CAP_BYTES = 8 * 1024 ** 3
# Host RAM cap for the child process.
HOST_RAM_CAP_BYTES = 8 * 1024 ** 3
# Hard timing gate: submission must finish within this multiple of the plain chunked reference.
TIME_GATE_FACTOR = 3.0
# If the fused reference is not at least this much faster than the chunked one, the ceiling
# defaults to CEILING_FALLBACK_FRACTION * T_slow instead (keeps the score well defined).
FUSED_SEPARATION = 0.8
CEILING_FALLBACK_FRACTION = 0.5
# Timeouts (seconds).
IMPORT_TIMEOUT = 600
CASE_TIMEOUT = 300
LARGE_CASE_TIMEOUT = 900
TIMING_TIMEOUT = 1800

HIDDEN_CASES = [
    Case("tiny_fp32_mean", 1, 64, 1000, "fp32", "mean", 0.0, True, True),
    Case("tiny_bf16_sum_hidden_only", 5, 64, 1000, "bf16", "sum", 0.3, True, False),
    Case("v2_fp32_none", 64, 32, 2, "fp32", "none", 0.3, True, True),
    Case("odd_ignore_index_bf16", 333, 200, 4099, "bf16", "mean", 0.3, True, True, ignore_index=-1),
    Case("gpt2_bf16_mean", 4097, 768, 50257, "bf16", "mean", 0.3, True, True),
    Case("gpt2_fp32_none_weight_only", 1031, 768, 50257, "fp32", "none", 0.3, False, True),
    Case("mid_bf16_none", 1000, 1024, 131072, "bf16", "none", 0.0, True, True),
    Case("mid_fp32_sum", 777, 1024, 131072, "fp32", "sum", 0.3, True, True),
    Case("wide_d8192_bf16", 512, 8192, 20000, "bf16", "mean", 0.3, True, True),
    Case("nograd_bf16", 2048, 4096, 32768, "bf16", "mean", 0.3, False, False),
    Case("stability_bf16", 2048, 4096, 32768, "bf16", "mean", 0.0, True, True, scale=12.0, tags=("stability",)),
    Case("large_bf16", 16384, 4096, 262144, "bf16", "mean", 0.3, True, True, tags=("memory", "large")),
]

TIMING_CASE = Case("timing_large", 16384, 4096, 262144, "bf16", "mean", 0.3, True, True, tags=("timing",))


def is_small(case: Case) -> bool:
    """Cases whose float64 reference is cheap enough for a CPU smoke test."""
    return "large" not in case.tags


def select_cases(which: str) -> list[Case]:
    if which == "all":
        return list(HIDDEN_CASES)
    if which == "small":
        return [c for c in HIDDEN_CASES if is_small(c)]
    names = set(which.split(","))
    return [c for c in HIDDEN_CASES if c.name in names]


def case_seed(case: Case) -> int:
    return derive_seed(get_salt(), case.name)


def timing_seed_base() -> int:
    return derive_seed(get_salt(), "timing") & 0x3FFFFFFF


def salt_tag() -> str:
    """Directory name for precomputed references of the current salt (does not reveal the salt)."""
    return hashlib.sha256(get_salt().encode("utf-8")).hexdigest()[:12]


def case_timeout(case: Case) -> int:
    return LARGE_CASE_TIMEOUT if "large" in case.tags else CASE_TIMEOUT
