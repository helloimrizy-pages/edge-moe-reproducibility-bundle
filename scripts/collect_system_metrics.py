"""Sample-based RSS / CPU monitoring for an inference subprocess.

Used by run_benchmark.py. Spawns a background thread that polls the target
PID (and its children) at a fixed interval and records peak RSS, average
CPU%, and peak CPU%.

Usage (from run_benchmark.py):

    monitor = ProcessMonitor(pid=proc.pid, interval_s=0.2)
    monitor.start()
    proc.wait()
    metrics = monitor.stop()
    print(metrics.peak_rss_mb)
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import psutil


@dataclass
class ProcessMetrics:
    peak_rss_mb: float = 0.0
    peak_cpu_percent: float = 0.0
    samples: int = 0
    cpu_samples: list[float] = field(default_factory=list)
    duration_s: float = 0.0

    @property
    def avg_cpu_percent(self) -> float:
        if not self.cpu_samples:
            return 0.0
        return sum(self.cpu_samples) / len(self.cpu_samples)

    def to_dict(self) -> dict:
        return {
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            "peak_cpu_percent": round(self.peak_cpu_percent, 2),
            "avg_cpu_percent": round(self.avg_cpu_percent, 2),
            "samples": self.samples,
            "monitor_duration_s": round(self.duration_s, 3),
        }


class ProcessMonitor:
    """Polling memory/CPU monitor for a target PID and its children."""

    def __init__(self, pid: int, interval_s: float = 0.2):
        self.pid = pid
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._metrics = ProcessMetrics()
        self._t0: float | None = None

    def start(self) -> None:
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            proc = psutil.Process(self.pid)
        except psutil.NoSuchProcess:
            return
        # Prime cpu_percent — first call returns 0.0.
        try:
            proc.cpu_percent(interval=None)
        except psutil.Error:
            pass

        while not self._stop.is_set():
            try:
                if not proc.is_running():
                    break

                # Sum RSS across the inference process tree. llama-cli is a
                # single process in the normal case, but we walk children too
                # so accounting stays correct when something wraps it (bash -c,
                # nice, taskset, a shell pipeline, etc.).
                children = proc.children(recursive=True)
                procs = [proc, *children]

                total_rss_bytes = 0
                cpu_total = 0.0
                for p in procs:
                    try:
                        total_rss_bytes += p.memory_info().rss
                        cpu_total += p.cpu_percent(interval=None)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue

                rss_mb = total_rss_bytes / (1024 * 1024)
                if rss_mb > self._metrics.peak_rss_mb:
                    self._metrics.peak_rss_mb = rss_mb
                if cpu_total > self._metrics.peak_cpu_percent:
                    self._metrics.peak_cpu_percent = cpu_total
                self._metrics.cpu_samples.append(cpu_total)
                self._metrics.samples += 1
            except psutil.NoSuchProcess:
                break
            except Exception:  # noqa: BLE001 — never let the monitor kill the run
                pass

            self._stop.wait(self.interval_s)

    def stop(self) -> ProcessMetrics:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._t0 is not None:
            self._metrics.duration_s = time.monotonic() - self._t0
        return self._metrics
