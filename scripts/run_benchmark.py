#!/usr/bin/env python3
"""Run the empirical benchmark across (model, prompt, repetition) on a device.

Design:

* For each model, iterate (prompt x repetition) inside a single Python pass.
  We do NOT keep the same llama.cpp process alive across prompts — the
  `llama-cli` binary doesn't expose a clean batched mode that would let us
  do that — but we DO ensure we never download or re-stat the model file
  between prompts. The model file stays page-cached, and on warm runs the
  invocation cost drops from "5-30s" (cold load from disk) to "model-load
  from page cache", which is what we want.

* Wall-clock is measured by Python around the subprocess.run call, so it
  includes load time. We report `wall_time_s` AND llama.cpp's parsed
  `prompt_eval` / `generation_eval` separately so the reader can decompose.

* On Jetson, `tegrastats` is started just before each subprocess and
  stopped just after, with high-resolution timestamps recorded so the
  energy calculation can be sliced to the inference window only.

* Every run writes one JSONL line to the output file. A run that fails
  still gets a JSONL line (with exit_code != 0 and an `error` field) so we
  never lose evidence of failures.

Usage:

    python scripts/run_benchmark.py \
        --models-config configs/models.yaml \
        --prompts-config configs/prompts.yaml \
        --device-config configs/devices.yaml \
        --experiments-config configs/experiments.yaml \
        --device m2 \
        --experiment experiment_1_efficiency \
        --output data/raw/run_TIMESTAMP.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

# Local imports: scripts/ is on PYTHONPATH because we run from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_jetson_energy import TegrastatsRecorder, parse_log, summarize_window
from collect_system_metrics import ProcessMonitor
from parse_llamacpp_output import parse_llamacpp_text


# --------------------------------------------------------------------------
# Config loading
# --------------------------------------------------------------------------

def load_yaml(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Edge MoE benchmark runner")
    p.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    p.add_argument("--prompts-config", type=Path, default=Path("configs/prompts.yaml"))
    p.add_argument("--device-config", type=Path, default=Path("configs/devices.yaml"))
    p.add_argument(
        "--experiments-config",
        type=Path,
        default=Path("configs/experiments.yaml"),
    )
    p.add_argument(
        "--device",
        required=True,
        help="Which device profile to use (must exist in devices.yaml)",
    )
    p.add_argument(
        "--experiment",
        default="experiment_1_efficiency",
        help="Experiment name from experiments.yaml, or 'smoke'.",
    )
    p.add_argument(
        "--repetitions",
        type=int,
        default=None,
        help="Override repetitions from experiments.yaml.",
    )
    p.add_argument(
        "--threads-override",
        type=int,
        default=None,
        help=(
            "Override device_cfg.threads (used by the CPU-thread-sensitivity "
            "sub-experiment). The override is recorded in the per-run JSONL."
        ),
    )
    p.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Where downloaded GGUFs live.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSONL output path. Default: data/raw/run_<UTCSTAMP>_<device>.jsonl",
    )
    p.add_argument(
        "--only-models",
        nargs="+",
        help="Restrict to a subset of model ids.",
    )
    p.add_argument(
        "--only-prompts",
        nargs="+",
        help="Restrict to a subset of prompt ids.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the command and skip the subprocess call.",
    )
    return p.parse_args()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def find_model_path(models_dir: Path, model_id: str, filename: str) -> Path | None:
    """Locate a downloaded GGUF for a model. The downloader stores files
    under models_dir/<model_id>/<filename>.
    """
    p = models_dir / model_id / filename
    if p.exists():
        return p
    # Fallback: search shallowly in case someone placed the file directly
    # under models/.
    for cand in models_dir.glob(f"**/{filename}"):
        return cand
    return None


def build_llamacpp_cmd(
    binary: str,
    model_path: Path,
    prompt_text: str,
    inference_settings: dict,
    threads: int,
    gpu_layers: int,
    extra_args: list[str],
) -> list[str]:
    cmd: list[str] = [
        binary,
        "-m",
        str(model_path),
        "-p",
        prompt_text,
        "-n",
        str(int(inference_settings.get("max_new_tokens", 256))),
        "-t",
        str(int(threads)),
        "-ngl",
        str(int(gpu_layers)),
        "--temp",
        str(float(inference_settings.get("temperature", 0.0))),
        "--top-p",
        str(float(inference_settings.get("top_p", 1.0))),
        "--seed",
        str(int(inference_settings.get("seed", 42))),
        # Cleaner stream behaviour when running under subprocess.
        "--simple-io",
    ]
    cmd.extend(extra_args or [])
    return cmd


def git_rev() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------
# Single run
# --------------------------------------------------------------------------

def run_one(
    *,
    model_cfg: dict,
    prompt_cfg: dict,
    repetition: int,
    device_id: str,
    device_cfg: dict,
    inference_settings: dict,
    model_path: Path,
    raw_dir: Path,
    dry_run: bool,
) -> dict:
    """Run a single (model, prompt, repetition) and return a JSONL record."""
    model_id = model_cfg["id"]
    prompt_id = prompt_cfg["id"]
    timestamp_for_paths = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{device_id}__{model_id}__{prompt_id}__r{repetition}__{timestamp_for_paths}"

    stdout_path = raw_dir / "stdout" / f"{base}.txt"
    stderr_path = raw_dir / "stderr" / f"{base}.txt"
    tegrastats_path = raw_dir / "tegrastats" / f"{base}.csv"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    tegrastats_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = build_llamacpp_cmd(
        binary=device_cfg["llamacpp_binary"],
        model_path=model_path,
        prompt_text=prompt_cfg["text"],
        inference_settings=inference_settings,
        threads=device_cfg["threads"],
        gpu_layers=model_cfg.get("gpu_layers", device_cfg.get("gpu_layers", 99)),
        extra_args=device_cfg.get("extra_args", []) or [],
    )

    record: dict = {
        "timestamp": utc_iso(),
        "device": device_id,
        "device_class": device_cfg.get("device_class"),
        "device_label": device_cfg.get("label"),
        "git_rev": git_rev(),
        "model_id": model_id,
        "model_display_name": model_cfg.get("display_name"),
        "model_type": model_cfg.get("type"),
        "model_path": str(model_path),
        "model_file_size_bytes": (
            model_path.stat().st_size if model_path.exists() else None
        ),
        "active_params_b": model_cfg.get("active_params_b"),
        "total_params_b": model_cfg.get("total_params_b"),
        "quantization": model_cfg.get("quantization"),
        "prompt_id": prompt_id,
        "prompt_category": prompt_cfg.get("category"),
        "prompt_length_label": prompt_cfg.get("length"),
        "prompt_word_count": len(prompt_cfg["text"].split()),
        "max_new_tokens": int(inference_settings.get("max_new_tokens", 256)),
        "threads": device_cfg["threads"],
        "gpu_layers": model_cfg.get("gpu_layers", device_cfg.get("gpu_layers", 99)),
        "repeat_index": repetition,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "tegrastats_log_path": (
            str(tegrastats_path) if device_cfg.get("energy_measurement") else None
        ),
        "command": cmd,
    }

    if dry_run:
        record["wall_time_s"] = None
        record["exit_code"] = None
        record["error"] = "dry_run"
        record["dry_run"] = True
        return record

    # Optional tegrastats recording (Jetson only).
    tegra: TegrastatsRecorder | None = None
    if device_cfg.get("energy_measurement"):
        tegra_cfg = device_cfg.get("tegrastats", {}) or {}
        tegra = TegrastatsRecorder(
            log_path=tegrastats_path,
            interval_ms=int(tegra_cfg.get("interval_ms", 100)),
            binary=tegra_cfg.get("binary", "tegrastats"),
        )

    # Wall-clock window. We record both monotonic (for wall_time_s) and
    # wall datetimes (for tegrastats slicing).
    t_wall_start = datetime.now()
    t_mono_start = time.monotonic()
    monitor: ProcessMonitor | None = None
    proc: subprocess.Popen | None = None
    error: str | None = None
    exit_code: int | None = None
    try:
        if tegra is not None:
            tegra.start()
            # Let tegrastats produce at least one sample before we kick off
            # inference. Otherwise the first sample may land outside the
            # window and energy integration starts late.
            time.sleep(0.3)

        # Re-record start times now that tegrastats has settled, so the
        # energy window aligns with the inference call.
        t_wall_start = datetime.now()
        t_mono_start = time.monotonic()

        run_env = os.environ.copy()
        if device_cfg.get("router_overhead"):
            run_env["LLAMA_ROUTER_OVERHEAD"] = "1"
        with stdout_path.open("w") as out_f, stderr_path.open("w") as err_f:
            proc = subprocess.Popen(
                cmd,
                stdout=out_f,
                stderr=err_f,
                env=run_env,
            )
            monitor = ProcessMonitor(pid=proc.pid, interval_s=0.2)
            monitor.start()
            exit_code = proc.wait()
    except Exception as e:  # noqa: BLE001
        error = repr(e)
        exit_code = -1
    finally:
        t_mono_end = time.monotonic()
        t_wall_end = datetime.now()
        if monitor is not None:
            mem_metrics = monitor.stop()
        else:
            mem_metrics = None
        if tegra is not None:
            tegra.stop()

    record["wall_time_s"] = round(t_mono_end - t_mono_start, 4)
    record["t_wall_start_iso"] = t_wall_start.isoformat()
    record["t_wall_end_iso"] = t_wall_end.isoformat()
    record["exit_code"] = exit_code
    record["error"] = error

    if mem_metrics is not None:
        record.update(mem_metrics.to_dict())
    else:
        record.update(
            {
                "peak_rss_mb": None,
                "peak_cpu_percent": None,
                "avg_cpu_percent": None,
                "samples": 0,
                "monitor_duration_s": 0.0,
            }
        )

    # Parse llama.cpp's perf footer from stderr (recent builds) or stdout
    # (older builds). We just concatenate both and let the parser find the
    # right tokens.
    try:
        combined = (
            stdout_path.read_text(errors="replace")
            + "\n"
            + stderr_path.read_text(errors="replace")
        )
        perf = parse_llamacpp_text(combined)
        record.update(perf.to_dict())
    except Exception as e:  # noqa: BLE001
        record["llamacpp_parse_error"] = repr(e)

    # Energy summary if applicable.
    if tegra is not None and tegrastats_path.exists():
        try:
            samples = parse_log(tegrastats_path, ref_date=t_wall_start)
            energy = summarize_window(samples, t_wall_start, t_wall_end)
            record.update(energy.to_dict())
        except Exception as e:  # noqa: BLE001
            record["tegrastats_parse_error"] = repr(e)

    return record


# --------------------------------------------------------------------------
# Top-level driver
# --------------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    models_yaml = load_yaml(args.models_config)
    prompts_yaml = load_yaml(args.prompts_config)
    devices_yaml = load_yaml(args.device_config)
    exps_yaml = load_yaml(args.experiments_config)

    if args.device not in devices_yaml.get("devices", {}):
        print(f"ERROR: unknown device '{args.device}'", file=sys.stderr)
        return 2
    device_cfg = devices_yaml["devices"][args.device]

    if args.threads_override is not None:
        device_cfg = {**device_cfg, "threads": int(args.threads_override)}
        print(
            f"[run_benchmark] threads override: -t {args.threads_override}",
            file=sys.stderr,
        )

    if device_cfg.get("development_only"):
        print(
            f"REFUSING: '{args.device}' is development-only and cannot be a "
            f"measurement target.",
            file=sys.stderr,
        )
        return 3

    binary = device_cfg.get("llamacpp_binary")
    if not args.dry_run and (not binary or not Path(binary).exists()):
        print(
            f"ERROR: llama-cli not found at '{binary}'. "
            f"Did you run scripts/setup_llamacpp_*.sh?",
            file=sys.stderr,
        )
        return 4

    inference_settings = prompts_yaml.get("inference_settings", {})
    inference_settings.setdefault(
        "max_new_tokens", exps_yaml.get("max_new_tokens", 256)
    )

    # Resolve which experiment we're running.
    exp_name = args.experiment
    if exp_name == "smoke":
        smoke = exps_yaml.get("smoke", {})
        prompt_ids = smoke.get("prompts", [])
        repetitions = args.repetitions or smoke.get("repetitions", 1)
    else:
        match = next(
            (e for e in exps_yaml.get("experiments", []) if e["name"] == exp_name),
            None,
        )
        if match is None:
            print(f"ERROR: experiment '{exp_name}' not in experiments.yaml")
            return 5
        prompt_ids = list(match.get("prompts", []))
        repetitions = (
            args.repetitions
            or match.get("repetitions")
            or exps_yaml.get("repetitions", 3)
        )

    if args.only_prompts:
        keep = set(args.only_prompts)
        prompt_ids = [pid for pid in prompt_ids if pid in keep]

    # Index prompts by id for direct lookup.
    prompts_by_id = {p["id"]: p for p in prompts_yaml.get("prompts", [])}
    missing_prompts = [pid for pid in prompt_ids if pid not in prompts_by_id]
    if missing_prompts:
        print(f"ERROR: prompts not found: {missing_prompts}", file=sys.stderr)
        return 6

    models = list(models_yaml.get("models", []))
    if args.only_models:
        keep = set(args.only_models)
        models = [m for m in models if m["id"] in keep]
    if not models:
        print("ERROR: no models selected", file=sys.stderr)
        return 7

    # Resolve model paths up front; missing files become hard errors
    # (unless --dry-run, in which case we synthesize a placeholder path).
    resolved: list[tuple[dict, Path]] = []
    for m in models:
        # We just take the first source's filename — the downloader puts
        # whichever source succeeded under models/<id>/<filename>, but it
        # tries the first source first, so this is the expected location.
        primary_src = m["sources"][0]
        path = find_model_path(args.models_dir, m["id"], primary_src["filename"])
        if path is None:
            # Try every source's filename.
            for src in m["sources"]:
                path = find_model_path(args.models_dir, m["id"], src["filename"])
                if path is not None:
                    break
        if path is None:
            if args.dry_run:
                path = args.models_dir / m["id"] / m["sources"][0]["filename"]
            else:
                print(
                    f"ERROR: GGUF for {m['id']} not under {args.models_dir}/. "
                    f"Run scripts/download_models.py.",
                    file=sys.stderr,
                )
                return 8
        resolved.append((m, path))

    # Output path.
    output_path = args.output
    if output_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_path = Path("data/raw") / f"run_{stamp}_{args.device}_{exp_name}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    raw_dir = Path("data/raw")

    # Pre-flight: print the plan.
    total = len(resolved) * len(prompt_ids) * repetitions
    print(
        f"[run_benchmark] device={args.device} experiment={exp_name} "
        f"models={len(resolved)} prompts={len(prompt_ids)} reps={repetitions} "
        f"total_runs={total}"
    )
    print(f"[run_benchmark] output -> {output_path}")

    # Drive the loop. Model loop is the OUTER loop so the file stays in
    # the OS page cache while sweeping prompts and reps.
    cooldown_s = device_cfg.get("cooldown_between_reps_s", 0)
    n_done = 0
    with output_path.open("a") as out_f:
        for model_cfg, model_path in resolved:
            print(f"[run_benchmark] model: {model_cfg['id']} ({model_path})")
            for pid in prompt_ids:
                prompt_cfg = prompts_by_id[pid]
                for rep in range(1, repetitions + 1):
                    n_done += 1
                    print(
                        f"[run_benchmark] ({n_done}/{total}) "
                        f"{model_cfg['id']} | {pid} | rep {rep}"
                    )
                    record = run_one(
                        model_cfg=model_cfg,
                        prompt_cfg=prompt_cfg,
                        repetition=rep,
                        device_id=args.device,
                        device_cfg=device_cfg,
                        inference_settings=inference_settings,
                        model_path=model_path,
                        raw_dir=raw_dir,
                        dry_run=args.dry_run,
                    )
                    out_f.write(json.dumps(record) + "\n")
                    out_f.flush()
                    if cooldown_s > 0 and not args.dry_run:
                        time.sleep(cooldown_s)

    print(f"[run_benchmark] done. wrote {n_done} runs to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
