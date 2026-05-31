#!/usr/bin/env python3
r"""Generate figures for the paper.

Reads pre-aggregated CSVs under `results/summary_tables/` and writes
vector PDFs under `results/figures_pub/`.

Usage:
    python scripts/make_paper_figures.py \
        --summary-dir results/summary_tables \
        --output-dir  results/figures_pub
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

OKABE_ITO = {
    "blue":    "#0072B2",
    "orange":  "#E69F00",
    "green":   "#009E73",
    "verm":    "#D55E00",
    "sky":     "#56B4E9",
    "purple":  "#CC79A7",
    "yellow":  "#F0E442",
    "gray":    "#999999",
}

MODEL_COLOR = {
    "Llama-3.2-1B-Instruct":     OKABE_ITO["blue"],
    "Qwen2.5-1.5B-Instruct":     OKABE_ITO["green"],
    "Gemma-2-2B-Instruct":       OKABE_ITO["purple"],
    "OLMoE-1B-7B-0924-Instruct": OKABE_ITO["verm"],
}
MODEL_ORDER = [
    "Llama-3.2-1B-Instruct",
    "Qwen2.5-1.5B-Instruct",
    "Gemma-2-2B-Instruct",
    "OLMoE-1B-7B-0924-Instruct",
]
MODEL_SHORT = {
    "Llama-3.2-1B-Instruct":     "Llama-3.2-1B",
    "Qwen2.5-1.5B-Instruct":     "Qwen2.5-1.5B",
    "Gemma-2-2B-Instruct":       "Gemma-2-2B",
    "OLMoE-1B-7B-0924-Instruct": "OLMoE-1B-7B",
}


def set_publication_style() -> None:
    plt.rcParams.update({
        "font.family":       "serif",
        "font.serif":        ["Times", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset":  "stix",
        "font.size":         9,
        "axes.labelsize":    9,
        "axes.titlesize":    10,
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "legend.fontsize":   8,
        "legend.frameon":    False,
        "legend.handlelength": 1.5,
        "legend.borderaxespad": 0.4,
        "figure.titlesize":  10,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.linewidth":    0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size":  3,
        "ytick.major.size":  3,
        "grid.linewidth":    0.4,
        "grid.color":        "#cccccc",
        "lines.linewidth":   1.4,
        "lines.markersize":  4.5,
        "pdf.fonttype":      42,
        "ps.fonttype":       42,
        "savefig.bbox":      "tight",
        "savefig.pad_inches": 0.02,
    })


def _label_bars(ax, bars, values, fmt="{:.1f}", offset=1.0, fontsize=7.5):
    for bar, v in zip(bars, values):
        x = bar.get_x() + bar.get_width() / 2
        h = bar.get_height()
        ax.text(x, h + offset, fmt.format(v),
                ha="center", va="bottom", fontsize=fontsize, color="#333333")


def fig_throughput(summary: pd.DataFrame, out_dir: Path) -> None:
    """Side-by-side bar chart: M2 (left) and Jetson (right), grouped by model."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)
    devices = [("m2", "Apple M2 Pro (16 GB)"),
               ("jetson", "Jetson Orin Nano 8 GB @ 15 W")]
    for ax, (dev_key, dev_label) in zip(axes, devices):
        d = (summary[summary["device"] == dev_key]
             .set_index("model_display_name")
             .reindex(MODEL_ORDER))
        means  = d["avg_gen_tok_s"].values
        stdevs = d["stdev_gen_tok_s"].values
        x = np.arange(len(MODEL_ORDER))
        colors = [MODEL_COLOR[m] for m in MODEL_ORDER]
        bars = ax.bar(
            x, means, yerr=stdevs, capsize=2.5,
            color=colors, edgecolor="white", linewidth=0.6, width=0.7,
            error_kw=dict(elinewidth=0.7, ecolor="#444444"),
        )
        bars[MODEL_ORDER.index("OLMoE-1B-7B-0924-Instruct")].set_hatch("///")
        _label_bars(ax, bars, means, fmt="{:.1f}",
                    offset=max(means) * 0.02, fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER],
                           rotation=20, ha="right")
        ax.set_title(dev_label, pad=4)
        ax.set_ylim(0, max(means) * 1.18)
        ax.grid(axis="y", linestyle=":", alpha=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Generation throughput (tok/s), higher better")

    # Single legend below, distinguishing MoE from dense
    legend_handles = [
        Patch(facecolor=OKABE_ITO["gray"], edgecolor="white", label="Dense baseline"),
        Patch(facecolor=OKABE_ITO["verm"], edgecolor="white",
              hatch="///", label="MoE (OLMoE)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               bbox_to_anchor=(0.5, -0.04), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = out_dir / "throughput.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[pub] {out}")


def fig_peak_memory(summary: pd.DataFrame, out_dir: Path) -> None:
    """Grouped horizontal bars; 8 GB Jetson ceiling line."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)
    devices = [("m2", "Apple M2 Pro (16 GB)"),
               ("jetson", "Jetson Orin Nano 8 GB @ 15 W")]
    for ax, (dev_key, dev_label) in zip(axes, devices):
        d = (summary[summary["device"] == dev_key]
             .set_index("model_display_name")
             .reindex(MODEL_ORDER))
        peak = d["peak_ram_gb"].values
        x = np.arange(len(MODEL_ORDER))
        colors = [MODEL_COLOR[m] for m in MODEL_ORDER]
        bars = ax.bar(
            x, peak, color=colors, edgecolor="white", linewidth=0.6, width=0.7,
        )
        bars[MODEL_ORDER.index("OLMoE-1B-7B-0924-Instruct")].set_hatch("///")
        _label_bars(ax, bars, peak, fmt="{:.2f}",
                    offset=max(peak) * 0.02, fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER],
                           rotation=20, ha="right")
        ax.set_title(dev_label, pad=4)
        ax.grid(axis="y", linestyle=":", alpha=0.8)
        ax.set_axisbelow(True)
        if dev_key == "jetson":
            ax.axhline(8.0, color=OKABE_ITO["verm"], linestyle="--",
                       linewidth=0.8, alpha=0.7)
            ax.text(-0.4, 8.0 + 0.12, "8 GB device ceiling",
                    fontsize=7, color=OKABE_ITO["verm"], ha="left")
            ax.set_ylim(0, 9.5)
        else:
            ax.set_ylim(0, max(peak) * 1.18)
    axes[0].set_ylabel("Peak resident memory (GB), lower better")
    fig.tight_layout()
    out = out_dir / "peak_memory.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[pub] {out}")


def fig_energy(jetson_energy: pd.DataFrame, out_dir: Path) -> None:
    """Sorted horizontal bars with stdev error bars; lower is better."""
    d = (jetson_energy.set_index("model_display_name")
         .reindex(MODEL_ORDER)
         .sort_values("avg_joules_per_token"))
    means  = d["avg_joules_per_token"].values
    stdevs = d["stdev_joules_per_token"].values
    avg_w  = d["avg_power_w"].values
    models = d.index.tolist()

    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    y = np.arange(len(models))
    colors = [MODEL_COLOR[m] for m in models]
    bars = ax.barh(
        y, means, xerr=stdevs, capsize=2.5,
        color=colors, edgecolor="white", linewidth=0.6, height=0.65,
        error_kw=dict(elinewidth=0.7, ecolor="#444444"),
    )
    olmoe_idx = models.index("OLMoE-1B-7B-0924-Instruct")
    bars[olmoe_idx].set_hatch("///")

    for i, (m, w) in enumerate(zip(means, avg_w)):
        ax.text(m + stdevs[i] + 0.02, i,
                f"{m:.2f} J/tok  ({w:.1f} W avg)",
                va="center", fontsize=7.5, color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels([MODEL_SHORT[m] for m in models])
    ax.set_xlabel("Energy per generated token (J/tok), lower better")
    ax.set_xlim(0, max(means + stdevs) * 1.55)
    ax.grid(axis="x", linestyle=":", alpha=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out = out_dir / "energy_per_token.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[pub] {out}")


def fig_router_overhead(router: pd.DataFrame, out_dir: Path) -> None:
    """Stacked horizontal bars per (backend, stratum). Routing-share annotated."""
    rows = []
    for dev_label, dev_key in [("M2 (Metal)", "m2_patched"),
                               ("Jetson 15 W\n(CUDA)", "jetson_patched")]:
        for strat_label, strat_key in [
            ("Decode-dominated\n(prompt ≤ 200 tok)",
             "decode-dominated (prompt <= 200 tok)"),
            ("Prefill-heavy\n(prompt > 500 tok)",
             "prefill-heavy (prompt > 500 tok)"),
        ]:
            sub = router[(router["device"] == dev_key) &
                         (router["stratum"] == strat_key)]
            if sub.empty:
                continue
            # Use the per-run mean share so the figure matches the paper text.
            # (ratio-of-means and mean-of-ratios disagree by ~0.5 pp.)
            r_pct = 100.0 * float(sub["avg_routing_share"].iloc[0])
            rows.append({
                "label": f"{dev_label}\n{strat_label}",
                "routing_pct": r_pct,
                "ffn_pct":     100.0 - r_pct,
                "dev_label":   dev_label,
            })
    rows = list(reversed(rows))  # so M2 sits on top of Jetson visually
    labels      = [r["label"] for r in rows]
    routing_pct = np.array([r["routing_pct"] for r in rows])
    ffn_pct     = np.array([r["ffn_pct"]     for r in rows])

    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    y = np.arange(len(rows))
    bar_r = ax.barh(y, routing_pct,
                    color=OKABE_ITO["verm"], edgecolor="white", linewidth=0.5,
                    label="Routing / gating", height=0.62)
    bar_f = ax.barh(y, ffn_pct, left=routing_pct,
                    color=OKABE_ITO["blue"], edgecolor="white", linewidth=0.5,
                    label="Expert FFN", height=0.62)
    for i, (r, f) in enumerate(zip(routing_pct, ffn_pct)):
        if r > 4:
            ax.text(r / 2, i, f"{r:.1f}%",
                    ha="center", va="center", fontsize=7.5, color="white")
        else:
            ax.text(r + 1.0, i, f"{r:.1f}%",
                    ha="left", va="center", fontsize=7.5, color="#333333")
        ax.text(r + f / 2, i, f"{f:.1f}%",
                ha="center", va="center", fontsize=7.5, color="white")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of MoE-block decode time (%)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, -0.32),
              ncol=2, frameon=False)
    ax.grid(axis="x", linestyle=":", alpha=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out = out_dir / "router_overhead.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[pub] {out}")


def fig_sequence_length(seq: pd.DataFrame, out_dir: Path) -> None:
    """Two-panel line plot: throughput vs prompt length on each device."""
    order = ["short", "medium", "long"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=False)
    devices = [("m2", "Apple M2 Pro"),
               ("jetson", "Jetson Orin Nano @ 15 W")]
    # Map dataset model_id back to display name
    id_to_display = {
        "llama-3.2-1b-instruct-q4km":         "Llama-3.2-1B-Instruct",
        "qwen2.5-1.5b-instruct-q4km":         "Qwen2.5-1.5B-Instruct",
        "gemma-2-2b-it-q4km":                 "Gemma-2-2B-Instruct",
        "olmoe-1b-7b-0924-instruct-q4km":     "OLMoE-1B-7B-0924-Instruct",
    }
    for ax, (dev_key, dev_label) in zip(axes, devices):
        d = seq[seq["device"] == dev_key]
        for model_id, group in d.groupby("model_id"):
            disp = id_to_display.get(model_id, model_id)
            means = (group.set_index("prompt_length_label")["avg_gen_tok_s"]
                     .reindex(order).values)
            marker = "o" if "olmoe" in model_id else "s"
            ax.plot(order, means,
                    marker=marker, color=MODEL_COLOR[disp],
                    label=MODEL_SHORT[disp],
                    linewidth=1.3 if "olmoe" in model_id else 1.0,
                    markersize=5 if "olmoe" in model_id else 3.5)
        ax.set_title(dev_label, pad=4)
        ax.set_xlabel("Prompt length")
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Generation throughput (tok/s), higher better")
    axes[1].legend(loc="upper right", fontsize=7.5, ncol=1,
                   handlelength=1.4, borderaxespad=0.3)
    fig.tight_layout()
    out = out_dir / "sequence_length.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[pub] {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary-dir", type=Path,
                   default=Path("results/summary_tables"))
    p.add_argument("--output-dir",  type=Path,
                   default=Path("results/figures_pub"))
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_publication_style()

    overall = pd.read_csv(args.summary_dir / "model_overall_summary.csv")
    energy  = pd.read_csv(args.summary_dir / "jetson_energy_summary.csv")
    router  = pd.read_csv(args.summary_dir / "router_overhead_breakdown.csv")
    seqlen  = pd.read_csv(args.summary_dir / "sequence_length_summary.csv")

    fig_throughput(overall, args.output_dir)
    fig_peak_memory(overall, args.output_dir)
    fig_energy(energy, args.output_dir)
    fig_router_overhead(router, args.output_dir)
    fig_sequence_length(seqlen, args.output_dir)


if __name__ == "__main__":
    main()
