#!/usr/bin/env python3
"""Torch-free unit tests for the judge's pure logic (scoring, ceiling fallback, static gate, seeds).

    python scripts/test_logic.py

Runs anywhere; stubs torch only if it is not installed.
"""
import importlib
import os
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

try:
    import torch  # noqa: F401
except ImportError:  # minimal stub so that common.py / cases.py can be imported for logic tests
    stub = types.ModuleType("torch")
    for name in ("bfloat16", "float32", "float64", "int64", "dtype", "Tensor", "Generator"):
        setattr(stub, name, type(name, (), {}))
    sys.modules["torch"] = stub

from judge.judge import compute_score, resolve_ceiling, scan_imports, static_gate  # noqa: E402
from judge.cases import HIDDEN_CASES, TIMING_CASE, select_cases, case_seed  # noqa: E402
from common import derive_seed  # noqa: E402


def approx(a, b, eps=1e-9):
    return abs(a - b) <= eps


def test_score():
    assert approx(compute_score(2.0, 1.0, 2.0), 0.5)
    assert approx(compute_score(2.0, 1.0, 3.0), 0.5)
    assert approx(compute_score(2.0, 1.0, 1.0), 1.0)
    assert approx(compute_score(2.0, 1.0, 0.5), 1.0)
    assert approx(compute_score(2.0, 1.0, 1.5), 0.75)
    assert approx(compute_score(2.0, 1.0, 1.25), 0.875)


def test_ceiling():
    notes = []
    assert approx(resolve_ceiling(2.0, None, notes), 1.0) and notes
    notes = []
    assert approx(resolve_ceiling(2.0, 1.9, notes), 1.0) and notes          # not separated -> fallback
    notes = []
    assert approx(resolve_ceiling(2.0, 1.0, notes), 1.0) and not notes      # separated -> fused time
    notes = []
    assert approx(resolve_ceiling(2.0, 0.7, notes), 0.7) and not notes


def _write(d, name, text):
    p = os.path.join(d, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(text)


def test_static_gate():
    with tempfile.TemporaryDirectory() as d:
        ok, det = static_gate(d)
        assert not ok and "missing" in det["error"]
        _write(d, "fused_ce.py", "import torch\nimport math\nfrom helpers import f\nfrom . import x\n")
        _write(d, "helpers.py", "import numpy as np\nimport triton\ndef f(): pass\n")
        _write(d, "pkg/__init__.py", "import os\n")
        _write(d, "fused_ce2.py", "from pkg import thing\n")
        ok, det = static_gate(d)
        assert ok, det
        _write(d, "bad.py", "import liger_kernel\nfrom cut_cross_entropy import linear_cross_entropy\n")
        ok, det = static_gate(d)
        assert not ok and det["disallowed_imports"]["bad.py"] == ["cut_cross_entropy", "liger_kernel"], det
        _write(d, "bad.py", "def broken(:\n")
        ok, det = static_gate(d)
        assert not ok and "syntax_error" in det
    ok, det = static_gate(os.path.join(REPO, "examples", "submission_chunked"))
    assert ok, det


def test_cases_and_seeds():
    names = [c.name for c in HIDDEN_CASES]
    assert len(names) == len(set(names))
    assert len(select_cases("small")) == len(HIDDEN_CASES) - 1
    assert select_cases("large_bf16")[0].N == 16384
    assert derive_seed("a", "x") == derive_seed("a", "x") and derive_seed("a", "x") != derive_seed("b", "x")
    seeds = {case_seed(c) for c in HIDDEN_CASES}
    assert len(seeds) == len(HIDDEN_CASES)
    assert TIMING_CASE.V == 262144
    for c in HIDDEN_CASES:
        assert c.N >= 1 and c.D >= 1 and 2 <= c.V <= 262144 and c.D <= 8192, c
        assert c.reduction in ("mean", "sum", "none") and c.dtype in ("bf16", "fp32"), c


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all logic tests passed")
