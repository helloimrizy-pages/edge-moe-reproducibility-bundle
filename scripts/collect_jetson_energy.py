"""tegrastats helpers: spawn the daemon during inference and parse its log.

The Jetson runner wants two things:

1. Start tegrastats just before launching `llama-cli`, stop it just after.
   Save its stdout to a per-run CSV-ish log so we can re-process later.

2. After the run finishes, slice the log to the precise inference window and
   compute power, energy, and peak SoC temperature for that slice.

tegrastats output varies a little between JetPack versions. We parse it
defensively, looking for known token shapes:

    14:22:31 RAM 4123/7860MB ... CPU [...@ ... GR3D_FREQ 99% ...
    VDD_IN 4321mW/4280mW ...   VDD_CPU_GPU_CV 1234mW/1100mW ...
    VDD_SOC 800mW/720mW   ...
    cpu@52C ... soc0@49C ... soc1@50C ... soc2@48C ...

Some columns are JetPack-version-specific. The parser uses a regex per token
so missing tokens become None rather than aborting the whole sample.

Energy is integrated as a left-Riemann sum:
    joules = sum_i power_w[i] * dt[i]
where dt is the interval between consecutive samples. With the recommended
--interval 100, dt ~ 0.1s and the integration error is bounded.
"""

from __future__ import annotations

import csv
import re
import signal
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, time as _time
from pathlib import Path


# --------------------------------------------------------------------------
# Spawn / kill
# --------------------------------------------------------------------------

class TegrastatsRecorder:
    """Run `tegrastats --interval N --logfile X` for the lifetime of a block."""

    def __init__(
        self,
        log_path: Path,
        interval_ms: int = 100,
        binary: str = "tegrastats",
    ):
        self.log_path = Path(log_path)
        self.interval_ms = int(interval_ms)
        self.binary = binary
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # tegrastats with --logfile writes its samples there. We still capture
        # stderr in case it complains about being run as a non-root user.
        self._proc = subprocess.Popen(
            [
                self.binary,
                "--interval",
                str(self.interval_ms),
                "--logfile",
                str(self.log_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            # Be polite first; tegrastats handles SIGINT cleanly.
            self._proc.send_signal(signal.SIGINT)
            self._proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        finally:
            self._proc = None


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

# tegrastats line-start timestamp shapes seen in the wild:
#   14:22:31                            — older JetPack
#   14:22:31.123                        — newer JetPack with subsecond
#   MM-DD-YYYY HH:MM:SS                 — JetPack 6.2 (R36.5+) — verified on
#                                         Orin Nano with --interval 100
#   MM-DD-YYYY HH:MM:SS.mmm             — defensive: subsecond + date
# When the date is present we use it directly; otherwise we fall back to
# the caller-supplied ref_date (file mtime by default).
_RE_TIME = re.compile(
    r"^(?:(\d{2})-(\d{2})-(\d{4})\s+)?"
    r"(\d{2}):(\d{2}):(\d{2})(?:\.(\d{3}))?\s"
)

# Power rails. JetPack 5/6 prints them as "VDD_IN 4321mW/4280mW".
# The first number is "current", the second is "average".
_RE_POWER = re.compile(r"\b(VDD_[A-Z0-9_]+)\s+(\d+)mW/(\d+)mW")

# Temperature: e.g. "cpu@52C" or "soc0@49.5C".
_RE_TEMP = re.compile(r"\b([a-zA-Z0-9_]+)@(-?\d+(?:\.\d+)?)C")


@dataclass
class TegraSample:
    timestamp: datetime
    powers_mw: dict[str, int] = field(default_factory=dict)  # rail -> current_mW
    powers_mw_avg: dict[str, int] = field(default_factory=dict)  # rail -> average_mW
    temps_c: dict[str, float] = field(default_factory=dict)  # sensor -> degC

    def total_power_w(self) -> float | None:
        """Total system power in watts.

        Preference order:
          1. VDD_IN (whole-board, when available — most reviewer-defensible)
          2. fall back to summing the major rails
        """
        if "VDD_IN" in self.powers_mw:
            return self.powers_mw["VDD_IN"] / 1000.0
        # Sum is tricky because rails can be hierarchical. We take the sum of
        # leaf rails when VDD_IN is missing.
        leaf_candidates = [
            "VDD_CPU_GPU_CV",
            "VDD_SOC",
            "VDD_DDR",
        ]
        chosen = [self.powers_mw[r] for r in leaf_candidates if r in self.powers_mw]
        if chosen:
            return sum(chosen) / 1000.0
        return None

    def peak_temp_c(self) -> float | None:
        if not self.temps_c:
            return None
        return max(self.temps_c.values())


def _parse_line(line: str, ref_date: datetime) -> TegraSample | None:
    m = _RE_TIME.match(line)
    if not m:
        return None
    month, day, year, hh, mm, ss, ms = m.groups()
    micros = int(ms) * 1000 if ms else 0
    if year is not None:
        # Date is present in the line (JetPack 6.2+ style) — use it directly,
        # which avoids any midnight-rollover ambiguity in `ref_date`.
        ts = datetime(
            int(year), int(month), int(day),
            int(hh), int(mm), int(ss), micros,
        )
    else:
        t_only = _time(int(hh), int(mm), int(ss), micros)
        ts = datetime.combine(ref_date.date(), t_only)
    sample = TegraSample(timestamp=ts)

    for rail, cur_mw, avg_mw in _RE_POWER.findall(line):
        sample.powers_mw[rail] = int(cur_mw)
        sample.powers_mw_avg[rail] = int(avg_mw)

    for sensor, temp in _RE_TEMP.findall(line):
        try:
            sample.temps_c[sensor] = float(temp)
        except ValueError:
            continue

    return sample


def parse_log(log_path: Path, ref_date: datetime | None = None) -> list[TegraSample]:
    """Parse a tegrastats log into a list of samples.

    Tegrastats does not print a date — only HH:MM:SS — so the caller passes
    a reference date. Default: file mtime, which approximates "the day it ran".
    """
    log_path = Path(log_path)
    if ref_date is None:
        ref_date = datetime.fromtimestamp(log_path.stat().st_mtime)

    samples: list[TegraSample] = []
    last_ts: datetime | None = None
    with log_path.open() as f:
        for line in f:
            s = _parse_line(line, ref_date)
            if s is None:
                continue
            # Handle midnight rollover (rare but possible for long runs).
            if last_ts is not None and s.timestamp < last_ts:
                s.timestamp = s.timestamp.replace(day=ref_date.day + 1)
            samples.append(s)
            last_ts = s.timestamp
    return samples


# --------------------------------------------------------------------------
# Aggregation over a time window
# --------------------------------------------------------------------------

@dataclass
class EnergySummary:
    avg_power_w: float | None
    peak_power_w: float | None
    energy_j: float | None
    peak_temp_c: float | None
    sample_count: int
    window_s: float

    def to_dict(self) -> dict:
        return {
            "avg_power_w": _round(self.avg_power_w, 3),
            "peak_power_w": _round(self.peak_power_w, 3),
            "energy_j": _round(self.energy_j, 3),
            "peak_temp_c": _round(self.peak_temp_c, 2),
            "tegrastats_samples": self.sample_count,
            "tegrastats_window_s": round(self.window_s, 3),
        }


def _round(x: float | None, n: int) -> float | None:
    return None if x is None else round(x, n)


def summarize_window(
    samples: list[TegraSample],
    t_start: datetime,
    t_end: datetime,
) -> EnergySummary:
    """Aggregate power/temperature across [t_start, t_end].

    `t_start` and `t_end` are wall-clock datetimes from the inference
    subprocess. We slice the tegrastats samples to that window. Energy is a
    left-Riemann sum over the slice.
    """
    if t_end < t_start:
        raise ValueError("t_end must be >= t_start")

    sliced = [s for s in samples if t_start <= s.timestamp <= t_end]
    window_s = (t_end - t_start).total_seconds()

    if not sliced:
        return EnergySummary(
            avg_power_w=None,
            peak_power_w=None,
            energy_j=None,
            peak_temp_c=None,
            sample_count=0,
            window_s=window_s,
        )

    powers_w: list[tuple[datetime, float]] = []
    peak_temp_c = 0.0
    have_temp = False
    for s in sliced:
        p = s.total_power_w()
        if p is not None:
            powers_w.append((s.timestamp, p))
        t = s.peak_temp_c()
        if t is not None:
            peak_temp_c = max(peak_temp_c, t)
            have_temp = True

    avg_power_w = (
        sum(p for _, p in powers_w) / len(powers_w) if powers_w else None
    )
    peak_power_w = max((p for _, p in powers_w), default=None)

    # Left-Riemann integration. dt[i] = t[i+1] - t[i] for i < N-1. The last
    # sample carries forward to t_end.
    energy_j: float | None
    if powers_w:
        energy_j = 0.0
        for i, (t_i, p_i) in enumerate(powers_w):
            t_next = powers_w[i + 1][0] if i + 1 < len(powers_w) else t_end
            dt = (t_next - t_i).total_seconds()
            if dt < 0:
                dt = 0.0
            energy_j += p_i * dt
    else:
        energy_j = None

    return EnergySummary(
        avg_power_w=avg_power_w,
        peak_power_w=peak_power_w,
        energy_j=energy_j,
        peak_temp_c=peak_temp_c if have_temp else None,
        sample_count=len(sliced),
        window_s=window_s,
    )


# --------------------------------------------------------------------------
# CLI: parse a log + window args, print a JSON summary
# --------------------------------------------------------------------------

def _cli() -> int:
    import argparse
    import json

    p = argparse.ArgumentParser(description="Parse a tegrastats log")
    p.add_argument("log", type=Path)
    p.add_argument(
        "--start",
        help="ISO-8601 start time. Default: first sample.",
    )
    p.add_argument("--end", help="ISO-8601 end time. Default: last sample.")
    p.add_argument(
        "--csv",
        type=Path,
        help="Also write the per-sample series here (timestamp,power_w,peak_temp_c).",
    )
    args = p.parse_args()

    samples = parse_log(args.log)
    if not samples:
        print("ERROR: no samples parsed from log", file=__import__("sys").stderr)
        return 1

    t_start = (
        datetime.fromisoformat(args.start) if args.start else samples[0].timestamp
    )
    t_end = datetime.fromisoformat(args.end) if args.end else samples[-1].timestamp

    summary = summarize_window(samples, t_start, t_end)
    print(json.dumps(summary.to_dict(), indent=2))

    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp_iso", "power_w", "peak_temp_c"])
            for s in samples:
                w.writerow(
                    [
                        s.timestamp.isoformat(),
                        s.total_power_w(),
                        s.peak_temp_c(),
                    ]
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
