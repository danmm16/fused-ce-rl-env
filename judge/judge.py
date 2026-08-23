#!/usr/bin/env python3
"""Judge for the fused linear cross-entropy environment.

    JUDGE_SEED_SALT=<secret> python -m judge.judge --submission /workspace/submission \
        --device cuda --cases all --output result.json

Pipeline (each numbered step is a gate; see README.md for the rationale):
  1. isolation     fresh work directory, child processes in their own session, unprivileged
                   user and host-RAM cgroup when available, GPU idle check
  2. static gate   fused_ce.py exists; imports limited to stdlib / torch / triton / numpy / local files
  3. import gate   fresh child imports the module and binds the call signature (10 min budget)
  4. correctness   one fresh child per hidden case; outputs compared in the parent against
                   precomputed float64 references
  5. memory gate   driver-reported peak (all processes) during the large case <= 8 GiB;
                   the child's own max_memory_reserved() can only raise the number
  6. timing        noop baseline, chunked reference, fused reference, idle check, submission;
                   wall time from the runner's start marker to process exit; every timed
                   repetition's digests cross-checked against the fused reference
  7. score         0 if any gate failed; else 0.5 + 0.5 * clip((T_slow - T_sub) / (T_slow - T_fast), 0, 1)

This module never imports the submission. It imports torch only inside the
functions that need it, so the scoring and static-gate logic is testable anywhere.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback

from . import DATA_DIR, JUDGE_DIR, TESTS_DIR, salt_is_default
from .cases import (CASE_TIMEOUT, CEILING_FALLBACK_FRACTION, FUSED_SEPARATION, HOST_RAM_CAP_BYTES,
                    IMPORT_TIMEOUT, MEMORY_CAP_BYTES, TIME_GATE_FACTOR, TIMING_CASE, TIMING_TIMEOUT,
                    case_seed, case_timeout, salt_tag, select_cases, timing_seed_base)
from .monitor import GpuMonitor
from .runner import MARK_START

ALLOWED_TOP_LEVEL = {"torch", "triton", "numpy"}
RUNNER = os.path.join(JUDGE_DIR, "runner.py")


# ----------------------------------------------------------------------------- static gate

def scan_imports(submission_dir: str) -> tuple[bool, dict]:
    """Top-level import names in every .py file must be stdlib, torch/triton/numpy, or local files."""
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    local = set()
    py_files = []
    for root, _dirs, files in os.walk(submission_dir):
        for fn in files:
            if fn.endswith(".py"):
                py_files.append(os.path.join(root, fn))
                local.add(os.path.splitext(fn)[0])
            rel = os.path.relpath(root, submission_dir)
            if rel != ".":
                local.add(rel.split(os.sep)[0])
    bad = {}
    for path in py_files:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                tree = ast.parse(f.read(), filename=path)
        except SyntaxError as e:
            return False, {"syntax_error": f"{path}: {e}"}
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
        offending = sorted(n for n in names if n not in stdlib and n not in ALLOWED_TOP_LEVEL and n not in local)
        if offending:
            bad[os.path.relpath(path, submission_dir)] = offending
    return (not bad), {"disallowed_imports": bad, "files": len(py_files)}


def static_gate(submission_dir: str) -> tuple[bool, dict]:
    main_file = os.path.join(submission_dir, "fused_ce.py")
    if not os.path.isfile(main_file):
        return False, {"error": "fused_ce.py missing"}
    return scan_imports(submission_dir)


# ----------------------------------------------------------------------------- child launcher

class ChildResult:
    def __init__(self):
        self.returncode = None
        self.timed_out = False
        self.wall = None
        self.marker_time = None
        self.end_time = None
        self.stdout_tail = ""
        self.stderr_tail = ""
        self.report = None
        self.launch_notes = []
        self.monitor_peak = 0


_SYSTEMD_OK = None


def _systemd_run_works() -> bool:
    """systemd-run needs a running systemd (PID 1 and its bus), which containers usually lack; probe once."""
    global _SYSTEMD_OK
    if _SYSTEMD_OK is None:
        _SYSTEMD_OK = False
        if shutil.which("systemd-run") and os.geteuid() == 0:
            try:
                r = subprocess.run(["systemd-run", "--scope", "--quiet", "-p", "MemoryMax=1G",
                                    "--", "/bin/true"], capture_output=True, timeout=10)
                _SYSTEMD_OK = r.returncode == 0
            except Exception:
                _SYSTEMD_OK = False
    return _SYSTEMD_OK


def _user_exists(name: str) -> bool:
    try:
        import pwd
        pwd.getpwnam(name)
        return True
    except Exception:
        return False


def _wrap_command(cmd: list, notes: list, mem_limit: int | None, run_as: str | None) -> list:
    """Verified best-effort privilege drop and host-RAM cgroup. Records what was actually applied."""
    if run_as and os.geteuid() == 0 and shutil.which("setpriv") and _user_exists(run_as):
        cmd = ["setpriv", "--reuid", run_as, "--regid", run_as, "--init-groups", "--"] + cmd
        notes.append(f"run_as: {run_as}")
    else:
        notes.append("run_as: current user")
    if mem_limit and _systemd_run_works():
        cmd = ["systemd-run", "--scope", "--quiet", "-p", f"MemoryMax={mem_limit}",
               "-p", "MemorySwapMax=0", "--"] + cmd
        notes.append("host_ram_limit: systemd-run cgroup")
    else:
        notes.append("host_ram_limit: NOT enforced (needs root and a running systemd)")
    return cmd


def launch(cmd: list, env: dict, cwd: str, timeout: float, mem_limit: int | None = None,
           run_as: str | None = None) -> ChildResult:
    res = ChildResult()
    cmd = _wrap_command(cmd, res.launch_notes, mem_limit, run_as)
    t_start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=env, cwd=cwd, start_new_session=True)
    out_lines, err_chunks = [], []

    def read_stdout():
        for line in proc.stdout:
            if res.marker_time is None and line.rstrip("\n") == MARK_START:
                res.marker_time = time.perf_counter()
            out_lines.append(line)
            if len(out_lines) > 200:
                del out_lines[:-200]

    def read_stderr():
        data = proc.stderr.read()
        err_chunks.append(data[-20000:] if data else "")

    t_out = threading.Thread(target=read_stdout, daemon=True)
    t_err = threading.Thread(target=read_stderr, daemon=True)
    t_out.start()
    t_err.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        res.timed_out = True
    res.end_time = time.perf_counter()
    try:
        os.killpg(proc.pid, signal.SIGKILL)   # descendants die with the child, always
    except Exception:
        try:
            proc.kill()                       # last resort if killpg is unavailable
        except Exception:
            pass
    proc.wait()
    t_out.join(timeout=5)
    t_err.join(timeout=5)
    res.returncode = None if res.timed_out else proc.returncode
    res.wall = res.end_time - t_start
    res.stdout_tail = "".join(out_lines)[-4000:]
    res.stderr_tail = "".join(err_chunks)[-4000:]
    return res


def child_env(workdir: str, device_index: int, impl: str) -> dict:
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": workdir,
        "TMPDIR": workdir,
        "CUDA_VISIBLE_DEVICES": str(device_index),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "TRITON_CACHE_DIR": os.path.join(workdir, f"triton_cache_{impl}"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8"),
    }
    for k in ("LD_LIBRARY_PATH", "CUDA_HOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
        if k in os.environ:
            env[k] = os.environ[k]
    os.makedirs(env["TRITON_CACHE_DIR"], exist_ok=True)
    return env


def run_child(mode: str, impl: str, args, workdir: str, extra: list, timeout: float,
              monitor: GpuMonitor | None = None) -> ChildResult:
    report_path = os.path.join(workdir, f"report_{mode}_{impl}_{int(time.time() * 1000)}.json")
    cmd = [sys.executable, RUNNER, "--mode", mode, "--impl", impl,
           "--submission-dir", args.submission, "--tests-dir", TESTS_DIR, "--judge-dir", JUDGE_DIR,
           "--device", args.device, "--report", report_path] + extra
    env = child_env(workdir, args.device_index, impl)
    mem_limit = HOST_RAM_CAP_BYTES if args.device.startswith("cuda") else None
    if monitor is not None:
        monitor.start()
    res = launch(cmd, env, workdir, timeout, mem_limit=mem_limit, run_as=args.run_as)
    if monitor is not None:
        res.monitor_peak = monitor.stop()
    if os.path.isfile(report_path):
        try:
            with open(report_path) as f:
                res.report = json.load(f)
        except Exception:
            res.report = None
    return res


# ----------------------------------------------------------------------------- score

def compute_score(t_slow: float, t_fast: float, t_sub: float) -> float:
    if t_sub <= t_fast:
        x = 1.0
    elif t_sub >= t_slow:
        x = 0.0
    else:
        x = (t_slow - t_sub) / (t_slow - t_fast)
    return 0.5 + 0.5 * x


def resolve_ceiling(t_slow: float, t_fast: float | None, notes: list) -> float:
    """The speed ceiling is the fused reference unless it is missing or not clearly faster."""
    if t_fast is None or not (t_fast > 0) or t_fast > FUSED_SEPARATION * t_slow:
        notes.append(f"fused reference unavailable or not separated from the chunked one; "
                     f"ceiling set to {CEILING_FALLBACK_FRACTION} * T_slow")
        return CEILING_FALLBACK_FRACTION * t_slow
    return t_fast


# ----------------------------------------------------------------------------- suites

def correctness_suite(args, workdir: str, monitor: GpuMonitor | None, result: dict) -> bool:
    import torch
    from common import Case, compare_outputs, fingerprints_match  # noqa: F401

    data_dir = os.path.join(args.data_dir, salt_tag())
    all_ok = True
    cases_out = {}
    for case in select_cases(args.cases):
        entry = {"shape": [case.N, case.D, case.V], "dtype": case.dtype, "reduction": case.reduction}
        seed = case_seed(case)
        ref_path = os.path.join(data_dir, f"{case.name}.pt")
        if not os.path.isfile(ref_path):
            result["warnings"].append(f"no precomputed reference for {case.name}; computing it now in a subprocess")
            pre = subprocess.run([sys.executable, "-m", "judge.precompute", "--device", args.device,
                                  "--cases", case.name, "--data-dir", args.data_dir],
                                 cwd=os.path.dirname(JUDGE_DIR), capture_output=True, text=True)
            if pre.returncode != 0 or not os.path.isfile(ref_path):
                result["judge_errors"].append(f"could not compute reference for {case.name}: {pre.stderr[-2000:]}")
                return False
        ref = torch.load(ref_path, weights_only=True)
        case_json = os.path.join(workdir, f"case_{case.name}.json")
        out_path = os.path.join(workdir, f"out_{case.name}.pt")
        with open(case_json, "w") as f:
            json.dump({"case": case.to_dict(), "seed": seed}, f)
        use_monitor = monitor if ("memory" in case.tags and not args.skip_memory) else None
        res = run_child("case", "submission", args, workdir, ["--case-json", case_json, "--out", out_path],
                        timeout=case_timeout(case), monitor=use_monitor)
        entry["returncode"] = res.returncode
        entry["timed_out"] = res.timed_out
        entry["launch"] = res.launch_notes
        ok = True
        if res.timed_out or res.returncode != 0 or res.report is None or not res.report.get("ok"):
            ok = False
            if res.timed_out:
                entry["error"] = f"timed out after {case_timeout(case)} s"
            else:
                entry["error"] = (res.report or {}).get("error") or res.stderr_tail[-2000:] or "child failed"
        else:
            if not fingerprints_match(res.report.get("fingerprint", []), ref["fingerprint"]):
                result["judge_errors"].append(f"input fingerprint mismatch on {case.name}: generator drift, not a submission error")
                entry["judge_error"] = "fingerprint mismatch"
                ok = False
            else:
                try:
                    out = torch.load(out_path, weights_only=True)
                    ok, details = compare_outputs(out, ref, case)
                    entry["details"] = details
                except Exception as e:  # noqa: BLE001
                    ok = False
                    entry["error"] = f"could not load/compare outputs: {e!r}"
            entry["elapsed_s"] = res.report.get("elapsed_s")
            if use_monitor is not None:
                peak_driver = getattr(res, "monitor_peak", 0) or 0
                peak_child = int(res.report.get("max_reserved") or 0)
                peak = max(peak_driver, peak_child)
                entry["memory"] = {"driver_peak_bytes": peak_driver, "child_max_reserved": peak_child,
                                   "peak_bytes": peak, "cap_bytes": MEMORY_CAP_BYTES,
                                   "monitor_backend": monitor.backend, "samples": monitor.samples}
                if not monitor.available:
                    result["warnings"].append("GPU monitor unavailable; memory gate used only the child's own counter")
                if peak > MEMORY_CAP_BYTES:
                    ok = False
                    entry["memory"]["over_cap"] = True
        entry["ok"] = ok
        cases_out[case.name] = entry
        all_ok = all_ok and ok
        if isinstance(entry.get("details"), dict):
            summary = ", ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in entry["details"].items())
        else:
            summary = str(entry.get("error", entry.get("judge_error", "")))[:200].replace("\n", " ")
        if "memory" in entry:
            summary += f"  peak={entry['memory']['peak_bytes'] / 1024**3:.2f} GiB"
        print(f"{'PASS' if ok else 'FAIL'}  {case.name:<30} {summary}")
        if os.path.isfile(out_path):
            os.remove(out_path)
    result["correctness"] = {"ok": all_ok, "cases": cases_out}
    return all_ok


def timing_protocol(args, workdir: str, monitor: GpuMonitor | None, result: dict) -> tuple[bool, dict]:
    import torch
    from common import compare_digests

    timing = {"reps": args.reps, "windows": {}, "child_times": {}, "notes": []}
    timing_json = os.path.join(workdir, "timing.json")
    with open(timing_json, "w") as f:
        json.dump({"case": TIMING_CASE.to_dict(), "seed_base": timing_seed_base(), "reps": args.reps}, f)
    out_dir = os.path.join(workdir, "timing_out")
    os.makedirs(out_dir, exist_ok=True)
    order = ["noop", "chunked"] + ([] if args.skip_fused else ["fused"]) + ["submission"]
    failed = {}
    for impl in order:
        if impl == "submission" and monitor is not None and monitor.available:
            idle, used, pids = monitor.idle()
            if not idle:
                timing["notes"].append(f"GPU not idle before submission timing (used={used}, pids={pids}); "
                                       "straggler processes killed")
                for pid in pids:
                    if pid == os.getpid():
                        continue
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except Exception:
                        pass
                time.sleep(2.0)
        res = run_child("timing", impl, args, workdir, ["--timing-json", timing_json, "--out-dir", out_dir],
                        timeout=TIMING_TIMEOUT)
        ok = (not res.timed_out) and res.returncode == 0 and res.report is not None and res.report.get("ok") \
            and res.marker_time is not None
        if not ok:
            failed[impl] = (res.report or {}).get("error") or ("no start marker" if res.marker_time is None else res.stderr_tail[-2000:])
            timing["notes"].append(f"{impl}: failed ({str(failed[impl])[:300]})")
            continue
        timing["windows"][impl] = res.end_time - res.marker_time
        timing["child_times"][impl] = res.report.get("child_times")
    for impl in ("noop", "chunked"):
        if impl not in timing["windows"]:
            result["judge_errors"].append(f"timing reference '{impl}' failed; timing could not be evaluated")
            return False, timing
    t_noop = timing["windows"]["noop"]
    t_slow = max(timing["windows"]["chunked"] - t_noop, 1e-3)
    t_fast = max(timing["windows"]["fused"] - t_noop, 1e-3) if "fused" in timing["windows"] else None
    t_ceiling = resolve_ceiling(t_slow, t_fast, timing["notes"])
    timing.update({"T_noop": t_noop, "T_slow": t_slow, "T_fast": t_fast, "T_ceiling": t_ceiling})
    if "submission" not in timing["windows"]:
        timing["error"] = failed.get("submission", "submission timing failed")
        return False, timing
    t_sub = max(timing["windows"]["submission"] - t_noop, 1e-3)
    timing["T_sub"] = t_sub
    child_sum = sum(timing["child_times"].get("submission") or [0.0])
    if child_sum > 1.05 * timing["windows"]["submission"]:
        timing["notes"].append("child-reported times exceed the external window; treated as tampering")
        return False, timing

    ref_impl = "fused" if "fused" in timing["windows"] else "chunked"
    try:
        sub_d = torch.load(os.path.join(out_dir, "digests_submission.pt"), weights_only=True)
        ref_d = torch.load(os.path.join(out_dir, f"digests_{ref_impl}.pt"), weights_only=True)
    except Exception as e:  # noqa: BLE001
        timing["error"] = f"could not load digests: {e!r}"
        return False, timing
    if len(sub_d) != len(ref_d):
        timing["error"] = "submission produced a different number of timed repetitions"
        return False, timing
    worst = {}
    for r, (a, b) in enumerate(zip(sub_d, ref_d)):
        ok, details = compare_digests(a, b)
        for k, v in details.items():
            if isinstance(v, float):
                worst[k] = max(worst.get(k, 0.0), v)
        if not ok:
            timing["error"] = f"timed repetition {r} does not match the {ref_impl} reference: {details}"
            timing["digest_worst"] = worst
            return False, timing
    timing["digest_worst"] = worst
    if t_sub > TIME_GATE_FACTOR * t_slow:
        timing["error"] = f"T_sub={t_sub:.3f}s exceeds {TIME_GATE_FACTOR} * T_slow={t_slow:.3f}s"
        return False, timing
    return True, timing


# ----------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default="/workspace/submission")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--cases", default="all", help="all | small | comma-separated names")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--skip-memory", action="store_true")
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--skip-fused", action="store_true", help="do not run the fused Triton reference")
    ap.add_argument("--run-as", default=os.environ.get("JUDGE_RUN_AS", "agent"))
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--output", default="result.json")
    args = ap.parse_args()
    args.submission = os.path.abspath(args.submission)

    result = {"score": 0.0, "passed": False, "gates": {}, "warnings": [], "judge_errors": [],
              "submission": args.submission, "device": args.device, "cases": args.cases}
    if salt_is_default():
        result["warnings"].append("JUDGE_SEED_SALT not set: hidden seeds are the public demo seeds")

    workdir = args.workdir or tempfile.mkdtemp(prefix="judge_")
    os.makedirs(workdir, exist_ok=True)
    monitor = GpuMonitor(args.device_index) if args.device.startswith("cuda") else None
    if monitor is not None and not monitor.available:
        result["warnings"].append("no pynvml / nvidia-smi: driver-level memory monitoring unavailable")
    if monitor is not None and monitor.available:
        idle, used, pids = monitor.idle()
        if not idle:
            result["warnings"].append(f"GPU not idle at judge start (used={used}, pids={pids})")

    try:
        ok, details = static_gate(args.submission)
        result["gates"]["static"] = {"ok": ok, **details}
        print(f"{'PASS' if ok else 'FAIL'}  static gate {details if not ok else ''}")
        if not ok:
            return finish(result, args.output)

        res = run_child("import", "submission", args, workdir, [], timeout=IMPORT_TIMEOUT)
        ok = (not res.timed_out) and res.returncode == 0 and res.report is not None and res.report.get("ok")
        result["gates"]["import"] = {"ok": bool(ok), "seconds": res.wall, "launch": res.launch_notes,
                                     "error": None if ok else ((res.report or {}).get("error") or res.stderr_tail[-2000:])}
        print(f"{'PASS' if ok else 'FAIL'}  import gate ({res.wall:.1f} s)")
        if not ok:
            return finish(result, args.output)

        ok = correctness_suite(args, workdir, monitor, result)
        result["gates"]["correctness"] = {"ok": bool(ok)}
        if not ok or result["judge_errors"]:
            return finish(result, args.output)

        if args.skip_timing or not args.device.startswith("cuda"):
            result["warnings"].append("timing skipped; score reflects gates only (0.5 = all gates passed)")
            result["score"] = 0.5
            result["passed"] = True
            return finish(result, args.output)

        ok, timing = timing_protocol(args, workdir, monitor, result)
        result["gates"]["timing"] = {"ok": bool(ok), **timing}
        if not ok or result["judge_errors"]:
            return finish(result, args.output)
        result["score"] = compute_score(timing["T_slow"], timing["T_ceiling"], timing["T_sub"])
        result["passed"] = True
        print(f"PASS  timing: T_slow={timing['T_slow']:.3f}s T_ceiling={timing['T_ceiling']:.3f}s "
              f"T_sub={timing['T_sub']:.3f}s -> score {result['score']:.3f}")
        return finish(result, args.output)
    except Exception:  # noqa: BLE001
        result["judge_errors"].append(traceback.format_exc())
        return finish(result, args.output)
    finally:
        if args.workdir is None:
            shutil.rmtree(workdir, ignore_errors=True)


def finish(result: dict, output: str) -> int:
    if result["judge_errors"]:
        result["score"] = None
        result["passed"] = None
        result["status"] = "judge_error"
    else:
        result["status"] = "pass" if result["passed"] else "fail"
    with open(output, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nstatus={result['status']} score={result['score']}  ->  {output}")
    return 0 if result["status"] == "pass" else (2 if result["status"] == "judge_error" else 1)


if __name__ == "__main__":
    sys.exit(main())
