"""Shared definitions used by the public harness (check.py) and the hidden judge.

Everything in here is visible to the agent on purpose: the semantics, the
tolerances and the way inputs are generated are part of the specification.
What the agent never sees is the judge's seed salt, the hidden case list and
the precomputed float64 reference outputs.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass

import torch

# Tolerances (checked against the float64 reference). See prompt.md.
LOSS_RTOL = 1e-4          # |out - ref| <= LOSS_RTOL * max(1, |ref|), elementwise
GRAD_RTOL = 1e-2          # ||g - g_ref||_F <= GRAD_RTOL * ||g_ref||_F
DIGEST_RTOL = 2e-2        # used for the timed repetitions (compared against the fused reference)

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
DTYPE_NAMES = {torch.bfloat16: "bf16", torch.float32: "fp32"}

# Input generation always draws standard normals in row chunks of this size so
# that the definition does not depend on how torch batches a single large call.
ROWS_PER_CHUNK = 4096
DIGEST_DIM = 16
DIGEST_SEED = 20260821


@dataclass(frozen=True)
class Case:
    name: str
    N: int
    D: int
    V: int
    dtype: str = "bf16"          # "bf16" or "fp32"
    reduction: str = "mean"      # "mean", "sum" or "none"
    ignore_frac: float = 0.0     # fraction of targets set to ignore_index
    req_hidden: bool = True      # hidden.requires_grad
    req_weight: bool = True      # weight.requires_grad
    scale: float = 1.0           # multiplies both hidden and weight (stability case)
    ignore_index: int = -100
    tags: tuple = ()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tags"] = list(self.tags)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Case":
        d = dict(d)
        d["tags"] = tuple(d.get("tags", ()))
        return Case(**d)

    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPES[self.dtype]


def derive_seed(salt: str, name: str) -> int:
    """Seed for a case: SHA-256 of salt and case name. The hidden judge's salt is private."""
    h = hashlib.sha256(f"{salt}:{name}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def _randn_rows(rows: int, cols: int, gen: torch.Generator, gen_device: str,
                out_device: str, dtype: torch.dtype, scale: float) -> torch.Tensor:
    """Standard normals times scale, cast to dtype, generated in fixed row chunks."""
    out = torch.empty((rows, cols), dtype=dtype, device=out_device)
    for r0 in range(0, rows, ROWS_PER_CHUNK):
        r1 = min(rows, r0 + ROWS_PER_CHUNK)
        chunk = torch.randn((r1 - r0, cols), generator=gen, device=gen_device, dtype=torch.float32)
        if scale != 1.0:
            chunk.mul_(scale)
        out[r0:r1].copy_(chunk.to(dtype))
        del chunk
    return out


def make_inputs(case: Case, seed: int, device: str, generate_on_device: bool = False) -> dict:
    """Deterministic inputs for a case.

    generate_on_device=False draws on the CPU generator (reproducible across
    machines; used for the correctness cases whose float64 references are
    precomputed). generate_on_device=True draws on the target device's
    generator (fast; used for the timed repetitions, where the submission and
    the judge's references are run on the same GPU with the same seeds).
    """
    gen_device = device if generate_on_device else "cpu"
    gen = torch.Generator(device=gen_device)
    gen.manual_seed(int(seed))
    dtype = case.torch_dtype

    hidden = _randn_rows(case.N, case.D, gen, gen_device, device, dtype, case.scale)
    weight = _randn_rows(case.V, case.D, gen, gen_device, device, dtype, case.scale)
    targets = torch.randint(0, case.V, (case.N,), generator=gen, device=gen_device)
    if case.ignore_frac > 0:
        mask = torch.rand((case.N,), generator=gen, device=gen_device) < case.ignore_frac
        if bool(mask.all()):
            mask[0] = False
        targets = torch.where(mask, torch.full_like(targets, case.ignore_index), targets)
    grad_output = None
    if case.reduction == "none":
        grad_output = torch.randn((case.N,), generator=gen, device=gen_device, dtype=torch.float32)

    targets = targets.to(device)
    if grad_output is not None:
        grad_output = grad_output.to(device)
    return {"hidden": hidden, "weight": weight, "targets": targets, "grad_output": grad_output}


def fingerprint(inputs: dict) -> list:
    """Cheap fingerprint of generated inputs, used to detect generator drift between machines."""
    h, w, t = inputs["hidden"], inputs["weight"], inputs["targets"]
    k = min(4096, w.shape[0])
    return [
        float(h.double().sum().item()),
        float(w[:k].double().sum().item()),
        float(w[-k:].double().sum().item()),
        float(t.double().sum().item()),
    ]


def fingerprints_match(a: list, b: list, rtol: float = 1e-6) -> bool:
    return all(abs(x - y) <= rtol * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))


def ignored_rows(targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
    return (targets == ignore_index).nonzero(as_tuple=False).flatten().cpu()


def _finite(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all())


def compare_outputs(out: dict, ref: dict, case: Case) -> tuple[bool, dict]:
    """Compare a submission's outputs with the float64 reference outputs.

    out: {"loss": Tensor, "grad_hidden": Tensor|None, "grad_weight": Tensor|None}
         (any device; compared on CPU in float64)
    ref: {"loss": float32 Tensor, "grad_hidden": float64 Tensor|None,
          "grad_weight": float64 Tensor|None, "ignored_rows": LongTensor}
    Returns (ok, details).
    """
    details: dict = {}
    ok = True
    N, D, V = case.N, case.D, case.V
    in_dtype = case.torch_dtype

    loss = out.get("loss")
    if not isinstance(loss, torch.Tensor):
        return False, {"loss": "missing or not a tensor"}
    loss = loss.detach().cpu()
    expected_shape = () if case.reduction in ("mean", "sum") else (N,)
    if tuple(loss.shape) != expected_shape:
        ok = False
        details["loss_shape"] = f"got {tuple(loss.shape)}, expected {expected_shape}"
    if loss.dtype != torch.float32:
        ok = False
        details["loss_dtype"] = f"got {loss.dtype}, expected torch.float32"
    if not _finite(loss):
        ok = False
        details["loss_finite"] = False
    ref_loss = ref["loss"].detach().cpu().double()
    if tuple(loss.shape) == expected_shape:
        err = (loss.double() - ref_loss).abs()
        lim = LOSS_RTOL * torch.clamp(ref_loss.abs(), min=1.0)
        max_ratio = float((err / lim).max().item()) if err.numel() > 0 else 0.0
        details["loss_err_over_limit"] = max_ratio
        if not (max_ratio <= 1.0):
            ok = False
        if case.reduction == "none" and ref["ignored_rows"].numel() > 0:
            if not bool((loss[ref["ignored_rows"]] == 0).all()):
                ok = False
                details["loss_zero_at_ignored"] = False

    for key, need, shape in (("grad_hidden", case.req_hidden, (N, D)),
                             ("grad_weight", case.req_weight, (V, D))):
        if not need:
            continue
        g = out.get(key)
        if not isinstance(g, torch.Tensor):
            ok = False
            details[key] = "missing"
            continue
        g = g.detach().cpu()
        if tuple(g.shape) != shape:
            ok = False
            details[key + "_shape"] = f"got {tuple(g.shape)}, expected {shape}"
            continue
        if g.dtype != in_dtype:
            ok = False
            details[key + "_dtype"] = f"got {g.dtype}, expected {in_dtype}"
        if not _finite(g):
            ok = False
            details[key + "_finite"] = False
        gref = ref[key].detach().cpu().double()
        diff = (g.double() - gref).norm().item()
        denom = gref.norm().item()
        rel = diff / denom if denom > 0 else diff
        details[key + "_rel_fro"] = rel
        if not (rel <= GRAD_RTOL):
            ok = False
        if key == "grad_hidden" and ref["ignored_rows"].numel() > 0:
            if not bool((g[ref["ignored_rows"]] == 0).all()):
                ok = False
                details["grad_hidden_zero_at_ignored"] = False
    return ok, details


def digest_projection(D: int, device: str, dtype: torch.dtype) -> torch.Tensor:
    """Fixed random projection R of shape (D, DIGEST_DIM), scaled so E||g R||_F^2 = ||g||_F^2."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(DIGEST_SEED + D)
    R = torch.randn((D, DIGEST_DIM), generator=gen, dtype=torch.float32) / math.sqrt(DIGEST_DIM)
    return R.to(device=device, dtype=dtype)


def gradient_digest(grad: torch.Tensor, R32: torch.Tensor, rows_per_chunk: int = 8192) -> torch.Tensor:
    """(rows, DIGEST_DIM) float32 projection of grad, computed in float32 row chunks."""
    rows = grad.shape[0]
    out = torch.empty((rows, R32.shape[1]), dtype=torch.float32, device=grad.device)
    for r0 in range(0, rows, rows_per_chunk):
        r1 = min(rows, r0 + rows_per_chunk)
        out[r0:r1] = grad[r0:r1].float() @ R32
    return out


def compare_digests(sub: dict, ref: dict, rtol: float = DIGEST_RTOL) -> tuple[bool, dict]:
    """Compare timed-repetition digests of a submission with the judge reference's digests."""
    ok = True
    details: dict = {}
    a, b = sub["loss"].double().cpu(), ref["loss"].double().cpu()
    err = (a - b).abs()
    lim = LOSS_RTOL * 2 * torch.clamp(b.abs(), min=1.0)
    r = float((err / lim).max().item()) if err.numel() > 0 else 0.0
    details["loss_err_over_limit"] = r
    if not (r <= 1.0) or not _finite(a):
        ok = False
    for key in ("grad_hidden", "grad_weight"):
        if ref.get(key) is None:
            continue
        if sub.get(key) is None:
            ok = False
            details[key] = "missing"
            continue
        pa, pb = sub[key].double().cpu(), ref[key].double().cpu()
        if pa.shape != pb.shape:
            ok = False
            details[key + "_shape"] = f"{tuple(pa.shape)} vs {tuple(pb.shape)}"
            continue
        denom = pb.norm().item()
        rel = (pa - pb).norm().item() / denom if denom > 0 else (pa - pb).norm().item()
        details[key + "_rel"] = rel
        if not (rel <= rtol) or not _finite(pa):
            ok = False
    return ok, details
