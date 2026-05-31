#!/usr/bin/env python3
"""Aggregate JSONL benchmark output into the tables and figures the paper needs.

Inputs:  one or more JSONL files under --raw-dir (concatenated).
Outputs: --output-dir/
           benchmark_results.csv            (full long-form table)
           summary_tables/
             model_overall_summary.csv
             sequence_length_summary.csv
             cross_device_comparison.csv
             jetson_energy_summary.csv
             stability_by_run.csv
           figures/
             tokens_per_second_by_model_and_device.png
             peak_memory_by_model_and_device.png
             sequence_length_latency.png
             efficiency_tradeoff_memory_vs_speed.png
             jetson_energy_per_token.png
             jetson_power_timeline_per_model.png

We use matplotlib only and avoid hand-picked colours unless absolutely
necessary, so the figures look clean even on someone else's matplotlib
config. Numbers that cannot be derived (e.g. M2 energy, joules per token
without tegrastats) are reported as N/A — never fabricated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate benchmark JSONL into CSV/PNGs")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument(
        "--jsonl",
        type=Path,
        nargs="*",
        help="Specific JSONL files to ingest. Default: every *.jsonl under --raw-dir.",
    )
    return p.parse_args()


# --------------------------------------------------------------------------
# Load
# --------------------------------------------------------------------------

def load_jsonl(paths: list[Path]) -> pd.DataFrame:
    rows: list[dict] = []
    for p in paths:
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Tag every row with its source filename so downstream
                # filters (Phase A thread sweep, Phase B Spark exclusion)
                # can select records without needing per-record schema fields.
                rec["_source_jsonl"] = p.name
                rows.append(rec)
    if not rows:
        raise SystemExit(
            "No JSONL records found. Did you run scripts/run_benchmark.py yet?"
        )
    df = pd.DataFrame(rows)
    return df


# --------------------------------------------------------------------------
# Derived columns
# --------------------------------------------------------------------------

def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the derived per-row columns used by the summary tables."""
    df = df.copy()

    if "model_file_size_bytes" in df.columns:
        df["file_size_gb"] = df["model_file_size_bytes"] / (1024**3)
    else:
        df["file_size_gb"] = np.nan

    if "peak_rss_mb" in df.columns:
        df["peak_ram_gb"] = df["peak_rss_mb"] / 1024.0
    else:
        df["peak_ram_gb"] = np.nan

    # External tokens/sec — useful when llama.cpp's own number is missing
    # for a particular run.
    if {"llamacpp_generated_tokens", "wall_time_s"}.issubset(df.columns):
        df["tokens_per_second_external"] = (
            df["llamacpp_generated_tokens"] / df["wall_time_s"]
        )
    else:
        df["tokens_per_second_external"] = np.nan

    # joules_per_token (Jetson only).
    if {"energy_j", "llamacpp_generated_tokens"}.issubset(df.columns):
        df["joules_per_token"] = df["energy_j"] / df["llamacpp_generated_tokens"]
    else:
        df["joules_per_token"] = np.nan

    return df


def filter_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop runs that errored or didn't produce timing output.

    Also drops Spark development data (`spark_dev_*` JSONL files): the
    Spark host was used only for early debugging and its numbers must not
    reach paper figures or tables.
    """
    df = df.copy()
    if "_source_jsonl" in df.columns:
        df = df[~df["_source_jsonl"].astype(str).str.startswith("spark_dev_")]
    if "exit_code" in df.columns:
        df = df[df["exit_code"] == 0]
    if "llamacpp_generation_tok_s" in df.columns:
        df = df.dropna(subset=["llamacpp_generation_tok_s"])
    return df


def _is_thread_sweep(df: pd.DataFrame) -> pd.Series:
    """True for rows that came from a thread-sweep JSONL file."""
    if "_source_jsonl" not in df.columns:
        return pd.Series([False] * len(df), index=df.index)
    return df["_source_jsonl"].astype(str).str.contains("thread_sweep", na=False)


def _is_patched(df: pd.DataFrame) -> pd.Series:
    """True for rows from the patched (router-overhead) binary.

    Patched rows have artificially slow throughput due to per-node sync;
    they must not contaminate the headline tokens/sec means.
    """
    if "device" not in df.columns:
        return pd.Series([False] * len(df), index=df.index)
    return df["device"].astype(str).str.endswith("_patched", na=False)


# --------------------------------------------------------------------------
# Summary tables
# --------------------------------------------------------------------------

def model_overall_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (device, model). Mean / median / stdev / CV across runs."""
    if df.empty:
        return pd.DataFrame()
    group = df.groupby(["device", "model_id", "model_display_name", "model_type"])
    out = group.agg(
        n_runs=("wall_time_s", "size"),
        avg_gen_tok_s=("llamacpp_generation_tok_s", "mean"),
        median_gen_tok_s=("llamacpp_generation_tok_s", "median"),
        stdev_gen_tok_s=("llamacpp_generation_tok_s", "std"),
        avg_prefill_tok_s=("llamacpp_prompt_tok_s", "mean"),
        avg_wall_time_s=("wall_time_s", "mean"),
        peak_ram_gb=("peak_ram_gb", "max"),
        file_size_gb=("file_size_gb", "first"),
        active_params_b=("active_params_b", "first"),
        total_params_b=("total_params_b", "first"),
        quantization=("quantization", "first"),
    ).reset_index()
    out["cv_gen_tok_s"] = out["stdev_gen_tok_s"] / out["avg_gen_tok_s"]
    return out.sort_values(["device", "model_type", "model_id"]).round(4)


def sequence_length_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "prompt_length_label" not in df.columns:
        return pd.DataFrame()
    group = df.groupby(["device", "model_id", "prompt_length_label"])
    out = group.agg(
        n=("wall_time_s", "size"),
        avg_wall_time_s=("wall_time_s", "mean"),
        avg_prefill_tok_s=("llamacpp_prompt_tok_s", "mean"),
        avg_gen_tok_s=("llamacpp_generation_tok_s", "mean"),
        peak_ram_gb=("peak_ram_gb", "max"),
    ).reset_index()
    return out.sort_values(["device", "model_id", "prompt_length_label"]).round(4)


def cross_device_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """For each model, juxtapose M2 and Jetson means side by side."""
    if df.empty:
        return pd.DataFrame()
    pivot = df.pivot_table(
        index=["model_id", "model_display_name", "model_type"],
        columns="device",
        values=["llamacpp_generation_tok_s", "peak_ram_gb", "wall_time_s"],
        aggfunc="mean",
    )
    pivot.columns = [f"{a}__{b}" for a, b in pivot.columns]
    pivot = pivot.reset_index()
    return pivot.round(4)


def jetson_energy_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "joules_per_token" not in df.columns:
        return pd.DataFrame()
    j = df[df["device"] == "jetson"]
    if j.empty:
        return pd.DataFrame()
    group = j.groupby(["model_id", "model_display_name", "model_type"])
    out = group.agg(
        n=("joules_per_token", "size"),
        avg_joules_per_token=("joules_per_token", "mean"),
        median_joules_per_token=("joules_per_token", "median"),
        stdev_joules_per_token=("joules_per_token", "std"),
        avg_power_w=("avg_power_w", "mean"),
        peak_power_w=("peak_power_w", "max"),
        peak_temp_c=("peak_temp_c", "max"),
    ).reset_index()
    return out.sort_values(["model_type", "model_id"]).round(4)


def cpu_thread_sweep_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, threads) on M2 thread-sweep JSONL files.

    The headline experiments do not vary `threads`, so we restrict to the
    files that explicitly carry `thread_sweep` in their filename. This keeps
    the headline rollup uncontaminated.
    """
    if df.empty:
        return pd.DataFrame()
    sub = df[_is_thread_sweep(df)]
    if sub.empty:
        return pd.DataFrame()
    group = sub.groupby(["device", "model_id", "model_display_name", "model_type", "threads"])
    out = group.agg(
        n=("wall_time_s", "size"),
        avg_gen_tok_s=("llamacpp_generation_tok_s", "mean"),
        median_gen_tok_s=("llamacpp_generation_tok_s", "median"),
        stdev_gen_tok_s=("llamacpp_generation_tok_s", "std"),
        peak_ram_gb=("peak_ram_gb", "max"),
    ).reset_index()
    out["cv_gen_tok_s"] = out["stdev_gen_tok_s"] / out["avg_gen_tok_s"]
    return out.sort_values(["device", "model_type", "model_id", "threads"]).round(4)


def router_overhead_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate router-overhead measurements per device.

    Filters to records that carry the patched-binary's `routing_ms` field
    (legacy unpatched runs leave it null). The reported routing_share is
    `routing_ms / (routing_ms + expert_ffn_ms)` — a within-MoE ratio that
    is robust to the per-node-sync slowdown introduced by the patch (sync
    inflation cancels in numerator and denominator).

    Stratification is by prompt length, because cb_eval fires during both
    prefill and decode and the routing/FFN balance shifts strongly between
    the two: decode (1 token/pass) emphasises routing; prefill (N tokens
    per pass) emphasises expert FFN whose cost scales with N.
    """
    if df.empty or "routing_ms" not in df.columns:
        return pd.DataFrame()
    sub = df.dropna(subset=["routing_ms", "expert_ffn_ms"]).copy()
    if sub.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    for (device, model_id, display), gdf in sub.groupby(
        ["device", "model_id", "model_display_name"]
    ):
        for label_filter, gg in [
            ("all", gdf),
            ("decode-dominated (prompt <= 200 tok)",
             gdf[gdf["llamacpp_prompt_tokens"] <= 200]),
            ("prefill-heavy (prompt > 500 tok)",
             gdf[gdf["llamacpp_prompt_tokens"] > 500]),
        ]:
            if gg.empty:
                continue
            rows.append(
                {
                    "device": device,
                    "model_id": model_id,
                    "model_display_name": display,
                    "stratum": label_filter,
                    "n": len(gg),
                    "avg_routing_ms": round(gg["routing_ms"].mean(), 4),
                    "avg_expert_ffn_ms": round(gg["expert_ffn_ms"].mean(), 4),
                    "avg_moe_total_ms": round(gg["moe_total_ms"].mean(), 4),
                    "avg_routing_share": round(gg["routing_share"].mean(), 6),
                    "median_routing_share": round(gg["routing_share"].median(), 6),
                    "stdev_routing_share": round(gg["routing_share"].std(), 6),
                    "avg_gen_tok_s_patched": round(
                        gg["llamacpp_generation_tok_s"].mean(), 4
                    ),
                }
            )
    out = pd.DataFrame(rows)
    return out.sort_values(["device", "model_id", "stratum"])


def thread_optimum_per_model(df: pd.DataFrame) -> pd.DataFrame:
    """For each model, find the thread count that maximises avg gen_tok_s.

    Also computes divergence from the dense-baseline median optimum:
    if MoE's optimum sits at least two thread units away from the dense
    median, the gap is large enough to discuss as a cross-cutting finding
    rather than a footnote.
    """
    if df.empty:
        return pd.DataFrame()
    sub = df[_is_thread_sweep(df)]
    if sub.empty:
        return pd.DataFrame()

    by_t = (
        sub.groupby(
            ["device", "model_id", "model_display_name", "model_type", "threads"]
        )["llamacpp_generation_tok_s"]
        .mean()
        .reset_index()
    )
    rows: list[dict] = []
    for (device, model_id, display, mtype), g in by_t.groupby(
        ["device", "model_id", "model_display_name", "model_type"]
    ):
        idx = g["llamacpp_generation_tok_s"].idxmax()
        rows.append(
            {
                "device": device,
                "model_id": model_id,
                "model_display_name": display,
                "model_type": mtype,
                "optimal_threads": int(g.loc[idx, "threads"]),
                "optimal_gen_tok_s": round(
                    float(g.loc[idx, "llamacpp_generation_tok_s"]), 4
                ),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out

    # Compute divergence vs. the dense-baseline median optimum, per device.
    out["divergence_from_dense_median"] = 0
    for device, g in out.groupby("device"):
        dense_opts = g[g["model_type"] == "dense"]["optimal_threads"]
        if dense_opts.empty:
            continue
        dense_median = float(dense_opts.median())
        out.loc[g.index, "divergence_from_dense_median"] = (
            out.loc[g.index, "optimal_threads"] - dense_median
        )
    out["divergence_from_dense_median"] = out["divergence_from_dense_median"].round(2)
    return out.sort_values(["device", "model_type", "model_id"])


def stability_by_run(df: pd.DataFrame) -> pd.DataFrame:
    """Per-run output to inspect stability by eye in addition to the summary."""
    cols = [
        "device",
        "model_id",
        "prompt_id",
        "repeat_index",
        "wall_time_s",
        "llamacpp_prompt_tok_s",
        "llamacpp_generation_tok_s",
        "peak_ram_gb",
        "joules_per_token",
        "peak_temp_c",
        "exit_code",
    ]
    cols = [c for c in cols if c in df.columns]
    return df[cols].sort_values(["device", "model_id", "prompt_id", "repeat_index"])


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[analyze_results] figure -> {path}")


def fig_tokens_per_second(df: pd.DataFrame, out_dir: Path) -> None:
    if df.empty:
        return
    pivot = (
        df.groupby(["model_display_name", "device"])["llamacpp_generation_tok_s"]
        .mean()
        .unstack("device")
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Generation throughput (tokens/sec)")
    ax.set_xlabel("Model")
    ax.set_title("Generation throughput by model and device (mean across prompts/reps)")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, out_dir / "tokens_per_second_by_model_and_device.png")


def fig_peak_memory(df: pd.DataFrame, out_dir: Path) -> None:
    if df.empty:
        return
    pivot = (
        df.groupby(["model_display_name", "device"])["peak_ram_gb"]
        .max()
        .unstack("device")
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Peak RSS (GB)")
    ax.set_xlabel("Model")
    ax.set_title("Peak RAM usage by model and device")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, out_dir / "peak_memory_by_model_and_device.png")


def fig_sequence_length(df: pd.DataFrame, out_dir: Path) -> None:
    if df.empty or "prompt_length_label" not in df.columns:
        return
    order = ["short", "medium", "long"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, device in zip(axes, ["m2", "jetson"]):
        d = df[df["device"] == device]
        if d.empty:
            ax.set_title(f"{device}: no data")
            continue
        for model_id, group in d.groupby("model_display_name"):
            means = (
                group.groupby("prompt_length_label")["llamacpp_generation_tok_s"]
                .mean()
                .reindex(order)
            )
            ax.plot(order, means.values, marker="o", label=model_id)
        ax.set_title(device)
        ax.set_xlabel("Prompt length")
        ax.set_ylabel("Generation tokens/sec")
        ax.legend(fontsize="small")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Generation throughput vs prompt length")
    _save(fig, out_dir / "sequence_length_latency.png")


def fig_efficiency_tradeoff(df: pd.DataFrame, out_dir: Path) -> None:
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    grouped = df.groupby(["device", "model_id", "model_display_name", "model_type"])
    summary = grouped.agg(
        speed=("llamacpp_generation_tok_s", "mean"),
        memory=("peak_ram_gb", "max"),
    ).reset_index()
    for (device, model_type), sub in summary.groupby(["device", "model_type"]):
        marker = "o" if model_type == "moe" else "s"
        ax.scatter(
            sub["memory"],
            sub["speed"],
            label=f"{device} / {model_type}",
            marker=marker,
            s=80,
        )
        for _, row in sub.iterrows():
            ax.annotate(
                row["model_display_name"],
                (row["memory"], row["speed"]),
                fontsize=7,
                xytext=(4, 4),
                textcoords="offset points",
            )
    ax.set_xlabel("Peak RAM (GB)")
    ax.set_ylabel("Generation tokens/sec")
    ax.set_title("Memory vs throughput")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize="small")
    _save(fig, out_dir / "efficiency_tradeoff_memory_vs_speed.png")


def fig_router_overhead(df: pd.DataFrame, out_dir: Path) -> None:
    """Stacked bar per device, showing routing-% vs expert-FFN-% within MoE."""
    if df.empty or "routing_ms" not in df.columns:
        return
    sub = df.dropna(subset=["routing_ms", "expert_ffn_ms"])
    if sub.empty:
        return
    by_device = sub.groupby("device").agg(
        routing_ms=("routing_ms", "mean"),
        expert_ffn_ms=("expert_ffn_ms", "mean"),
    ).reset_index()
    moe_total = by_device["routing_ms"] + by_device["expert_ffn_ms"]
    routing_pct = 100.0 * by_device["routing_ms"] / moe_total
    ffn_pct = 100.0 * by_device["expert_ffn_ms"] / moe_total

    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.arange(len(by_device))
    ax.bar(x, routing_pct, label="Routing/gating", width=0.55)
    ax.bar(x, ffn_pct, bottom=routing_pct, label="Expert FFN", width=0.55)
    for i, (r, f) in enumerate(zip(routing_pct, ffn_pct)):
        ax.text(i, r / 2, f"{r:.1f}%", ha="center", va="center", fontsize=9, color="white")
        ax.text(i, r + f / 2, f"{f:.1f}%", ha="center", va="center", fontsize=9, color="white")
    ax.set_xticks(x)
    ax.set_xticklabels(by_device["device"])
    ax.set_ylabel("% of MoE-block decode time (mean across prompts/reps)")
    ax.set_title("OLMoE routing vs expert-FFN within MoE blocks")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize="small")
    _save(fig, out_dir / "router_overhead_breakdown.png")


def fig_cpu_thread_sweep(df: pd.DataFrame, out_dir: Path) -> None:
    """One line per model: x = threads, y = mean gen tokens/sec."""
    if df.empty:
        return
    sub = df[_is_thread_sweep(df)]
    if sub.empty:
        return
    by_t = (
        sub.groupby(["model_display_name", "model_type", "threads"])[
            "llamacpp_generation_tok_s"
        ]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (model, mtype), g in by_t.groupby(["model_display_name", "model_type"]):
        g = g.sort_values("threads")
        marker = "o" if mtype == "moe" else "s"
        ax.plot(
            g["threads"],
            g["llamacpp_generation_tok_s"],
            marker=marker,
            label=f"{model} ({mtype})",
            linewidth=1.6,
        )
    ax.set_xlabel("CPU threads (-t)")
    ax.set_ylabel("Generation tokens/sec (mean across prompts/reps)")
    ax.set_title("M2 CPU-thread sensitivity")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize="small")
    _save(fig, out_dir / "cpu_thread_sweep.png")


def fig_jetson_energy_per_token(df: pd.DataFrame, out_dir: Path) -> None:
    j = df[df["device"] == "jetson"] if "device" in df.columns else df
    if j.empty or "joules_per_token" not in j.columns:
        return
    if j["joules_per_token"].dropna().empty:
        return
    means = (
        j.groupby("model_display_name")["joules_per_token"]
        .mean()
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    means.plot(kind="bar", ax=ax)
    ax.set_ylabel("Joules per generated token")
    ax.set_title("Jetson Orin Nano: joules per generated token (lower is better)")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, out_dir / "jetson_energy_per_token.png")


def fig_jetson_power_timeline(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot the raw power timeline per model from one representative run.

    We pick the first jetson run for each model and reload its tegrastats log.
    Useful as a qualitative figure showing how power evolves through prefill
    and generation; quantitative numbers come from the energy table.
    """
    j = df[df["device"] == "jetson"] if "device" in df.columns else df
    if j.empty or "tegrastats_log_path" not in j.columns:
        return

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from collect_jetson_energy import parse_log  # noqa: WPS433

    fig, ax = plt.subplots(figsize=(9, 4.5))
    plotted = 0
    for model_id, sub in j.groupby("model_id"):
        log_path = sub["tegrastats_log_path"].dropna().iloc[0] if not sub["tegrastats_log_path"].dropna().empty else None
        if not log_path:
            continue
        log_path = Path(log_path)
        if not log_path.exists():
            continue
        try:
            samples = parse_log(log_path)
        except Exception:  # noqa: BLE001
            continue
        if not samples:
            continue
        t0 = samples[0].timestamp
        x = [(s.timestamp - t0).total_seconds() for s in samples]
        y = [s.total_power_w() for s in samples]
        ax.plot(x, y, label=sub["model_display_name"].iloc[0], linewidth=1)
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        return
    ax.set_xlabel("Seconds since inference start")
    ax.set_ylabel("Total power (W)")
    ax.set_title("Jetson Orin Nano: power timeline (one representative run per model)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize="small")
    _save(fig, out_dir / "jetson_power_timeline_per_model.png")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    if args.jsonl:
        paths = list(args.jsonl)
    else:
        paths = sorted(Path(args.raw_dir).glob("*.jsonl"))
    if not paths:
        raise SystemExit(f"No JSONL files under {args.raw_dir}")

    print(f"[analyze_results] loading {len(paths)} JSONL file(s)...")
    df = load_jsonl(paths)
    print(f"[analyze_results] {len(df)} total runs loaded")

    df = add_derived(df)
    df_clean = filter_clean(df)
    print(f"[analyze_results] {len(df_clean)} runs passed cleaning filter")

    # Headline rollup excludes thread-sweep rows (which deliberately vary
    # `-t` and would pollute the -t=6 means in the headline tables) and
    # patched-binary rows (whose per-node sync slows throughput ~10-15×).
    df_headline = df_clean[
        ~_is_thread_sweep(df_clean) & ~_is_patched(df_clean)
    ]
    print(
        f"[analyze_results] {len(df_headline)} headline runs "
        "(thread-sweep + patched excluded)"
    )

    out_dir = Path(args.output_dir)
    summary_dir = out_dir / "summary_tables"
    figure_dir = out_dir / "figures"
    summary_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Full long-form CSV (everything, including failed runs and thread sweep).
    # Drop the synthetic _source_jsonl helper column so downstream consumers
    # see only data the runner produced.
    df_csv = df.drop(columns=["_source_jsonl"], errors="ignore")
    df_csv.to_csv(out_dir / "benchmark_results.csv", index=False)
    print(f"[analyze_results] wrote {out_dir / 'benchmark_results.csv'}")

    # Headline summary tables (no thread-sweep contamination).
    model_overall_summary(df_headline).to_csv(
        summary_dir / "model_overall_summary.csv", index=False
    )
    sequence_length_summary(df_headline).to_csv(
        summary_dir / "sequence_length_summary.csv", index=False
    )
    cross_device_comparison(df_headline).to_csv(
        summary_dir / "cross_device_comparison.csv", index=False
    )
    jetson_energy_summary(df_headline).to_csv(
        summary_dir / "jetson_energy_summary.csv", index=False
    )
    stability_by_run(df_headline).to_csv(
        summary_dir / "stability_by_run.csv", index=False
    )
    # Thread-sweep tables only consume the thread-sweep rows.
    cpu_thread_sweep_summary(df_clean).to_csv(
        summary_dir / "cpu_thread_sweep_summary.csv", index=False
    )
    thread_optimum_per_model(df_clean).to_csv(
        summary_dir / "thread_optimum_summary.csv", index=False
    )
    # Router-overhead consumes only patched-binary rows (which carry routing_ms).
    router_overhead_summary(df_clean).to_csv(
        summary_dir / "router_overhead_breakdown.csv", index=False
    )
    print(f"[analyze_results] summary tables -> {summary_dir}")

    # Figures.
    fig_tokens_per_second(df_headline, figure_dir)
    fig_peak_memory(df_headline, figure_dir)
    fig_sequence_length(df_headline, figure_dir)
    fig_efficiency_tradeoff(df_headline, figure_dir)
    fig_cpu_thread_sweep(df_clean, figure_dir)
    fig_router_overhead(df_clean, figure_dir)
    fig_jetson_energy_per_token(df_headline, figure_dir)
    fig_jetson_power_timeline(df_headline, figure_dir)

    print("[analyze_results] done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
