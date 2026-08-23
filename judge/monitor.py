"""Driver-level GPU memory monitoring for the judge.

Peak memory is sampled from the NVIDIA driver (pynvml) in the judge's own
process, across every process on the device, so nothing the submission does
inside its process can lower the number. Falls back to polling nvidia-smi at
a coarser interval when pynvml is missing; reports 'unavailable' otherwise.
"""
from __future__ import annotations

import subprocess
import threading
import time


class GpuMonitor:
    def __init__(self, device_index: int = 0, interval_s: float = 0.001):
        self.device_index = device_index
        self.interval_s = interval_s
        self.peak = 0
        self.samples = 0
        self.backend = "unavailable"
        self._stop = threading.Event()
        self._thread = None
        self._nvml = None
        self._handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self._nvml = pynvml
            self.backend = "nvml"
        except Exception:
            if self._smi_used() is not None:
                self.backend = "nvidia-smi"
                self.interval_s = max(self.interval_s, 0.05)

    @property
    def available(self) -> bool:
        return self.backend != "unavailable"

    def _smi_used(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                 "-i", str(self.device_index)],
                capture_output=True, text=True, timeout=5)
            if out.returncode != 0:
                return None
            return int(out.stdout.strip().splitlines()[0]) * 1024 * 1024
        except Exception:
            return None

    def used_bytes(self):
        if self.backend == "nvml":
            try:
                return int(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used)
            except Exception:
                return None
        if self.backend == "nvidia-smi":
            return self._smi_used()
        return None

    def compute_pids(self) -> list:
        """PIDs of compute processes on the device (NVML only)."""
        if self.backend != "nvml":
            return []
        try:
            procs = self._nvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
            return [int(p.pid) for p in procs]
        except Exception:
            return []

    def _run(self):
        while not self._stop.is_set():
            used = self.used_bytes()
            if used is not None:
                self.samples += 1
                if used > self.peak:
                    self.peak = used
            time.sleep(self.interval_s)

    def start(self):
        self.peak = 0
        self.samples = 0
        self._stop.clear()
        if self.available:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> int:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return self.peak

    def idle(self, threshold_bytes: int = 100 * 1024 * 1024) -> tuple:
        """(is_idle, used_bytes, compute_pids)."""
        used = self.used_bytes()
        pids = self.compute_pids()
        if used is None:
            return True, None, pids
        return (used <= threshold_bytes and not pids), used, pids
