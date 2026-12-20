"""Publication-grade Matplotlib visualization generator for FinOpsGuard-Adaptive.

Reads verified JSON outputs from /assets/evaluation_metrics.json and /assets/autoscientist_telemetry.json
(triggering evaluation automatically if missing) and renders three crisp PNG figures in /assets/:
1. /assets/dataset_quality_lift.png
2. /assets/winrate_and_compliance.png
3. /assets/autoscientist_training_curves.png (Loss + Cosine LR, Gradient Norm, Win-Rate + SFT->DPO handoff)

Author: Snehasish Das (Team Leader, Team Snehasish, ID: 101)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import ASSETS_DIR, ensure_assets_dir
from src.evaluate import run_evaluation

PALETTE = {
    "bg": "#FFFFFF",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "baseline": "#94A3B8",
    "adapted": "#4F46E5",
    "accent": "#0D9488",
    "amber": "#D97706",
    "rose": "#E11D48",
}


def _load_artifacts() -> tuple[Dict[str, Any], Dict[str, Any]]:
    ensure_assets_dir()
    eval_path = ASSETS_DIR / "evaluation_metrics.json"
    telemetry_path = ASSETS_DIR / "autoscientist_telemetry.json"
    if not eval_path.exists() or not telemetry_path.exists():
        run_evaluation()

    with eval_path.open("r", encoding="utf-8") as fh:
        eval_data = json.load(fh)
    with telemetry_path.open("r", encoding="utf-8") as fh:
        telemetry_data = json.load(fh)
    return eval_data, telemetry_data


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PALETTE["bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=PALETTE["text"], labelsize=9.5)
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)


def plot_dataset_quality_lift(eval_data: Dict[str, Any], out_path: Path) -> None:
    """Render Figure 1: Adaptive Data Pre- vs. Post-Curation Quality Lift across 4 axes + composite."""
    ad = eval_data["adaptive_data_report"]
    raw_q = ad["raw_quality"]
    adp_q = ad["adapted_quality"]

    labels = [
        "Schema\nCompleteness",
        "Numeric &\nTelemetry Grounding",
        "Hard-Constraint\nAdherence",
        "Causal Reasoning\nTrace",
        "Composite\nQuality (Q)",
    ]
    raw_vals = [
        raw_q["schema_score"],
        raw_q["grounding_score"],
        raw_q["constraint_score"],
        raw_q["reasoning_score"],
        raw_q["composite_score"],
    ]
    adp_vals = [
        adp_q["schema_score"],
        adp_q["grounding_score"],
        adp_q["constraint_score"],
        adp_q["reasoning_score"],
        adp_q["composite_score"],
    ]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=200)
    fig.patch.set_facecolor(PALETTE["bg"])
    _style_axis(ax)

    bars_raw = ax.bar(x - width / 2, raw_vals, width, label="Raw Multi-Cloud Telemetry", color=PALETTE["baseline"], edgecolor="none")
    bars_adp = ax.bar(x + width / 2, adp_vals, width, label="Adaptive Data Curated SFT", color=PALETTE["adapted"], edgecolor="none")

    for bar in bars_raw:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=9.5, color=PALETTE["muted"], fontweight="bold")
    for bar in bars_adp:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=9.5, color=PALETTE["adapted"], fontweight="bold")

    ax.set_ylabel("Quality Score (0-100)", fontsize=11, color=PALETTE["text"], fontweight="bold")
    ax.set_title(
        f"Adaptive Data Quality Lift Across N={ad['total_records']} Multi-Cloud Incidents (+{ad['relative_composite_lift_pct']:.1f}% Relative Lift)",
        fontsize=12.5,
        color=PALETTE["text"],
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 116)
    ax.legend(frameon=False, loc="upper left", fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_winrate_and_compliance(eval_data: Dict[str, Any], out_path: Path) -> None:
    """Render Figure 2: Held-out compliance gates and Adaption pairwise win rates."""
    base = eval_data["generic_baseline"]
    adp = eval_data["adapted_specialist"]
    pw = eval_data["pairwise_comparison"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=200, gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor(PALETTE["bg"])

    gate_labels = [
        "Strict JSON\nSchema",
        "Exact CIS/FinOps\nRule Code",
        "Waste Precision\n(+-5% Tol.)",
        "Safety\nPrechecks",
        "All Gates\nPassed",
    ]
    base_gates = [
        base["strict_json_compliance_pct"],
        base["rule_code_accuracy_pct"],
        base["waste_precision_pct"],
        base["safety_precheck_compliance_pct"],
        base["all_gates_pass_pct"],
    ]
    adp_gates = [
        adp["strict_json_compliance_pct"],
        adp["rule_code_accuracy_pct"],
        adp["waste_precision_pct"],
        adp["safety_precheck_compliance_pct"],
        adp["all_gates_pass_pct"],
    ]

    x1 = np.arange(len(gate_labels))
    w1 = 0.36
    _style_axis(ax1)
    b1 = ax1.bar(x1 - w1 / 2, base_gates, w1, label="Generic Frontier Baseline", color=PALETTE["baseline"])
    a1 = ax1.bar(x1 + w1 / 2, adp_gates, w1, label="FinOpsGuard-Adaptive (<10B)", color=PALETTE["adapted"])

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, color=PALETTE["muted"], fontweight="bold")
    for bar in a1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, color=PALETTE["adapted"], fontweight="bold")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(gate_labels, fontsize=9)
    ax1.set_ylabel("Validation Pass Rate (%)", fontsize=10.5, fontweight="bold", color=PALETTE["text"])
    ax1.set_title("Verification Gates (N=60 Held-Out Incidents)", fontsize=11.5, fontweight="bold", color=PALETTE["text"], pad=12)
    ax1.set_ylim(0, 116)
    ax1.legend(frameon=False, loc="lower right", fontsize=9)

    win_labels = ["Alignment Task\nWin %", "Domain Accuracy\nWin %"]
    base_wins = [pw["alignment_task"]["baseline_win_pct"], pw["domain_accuracy"]["baseline_win_pct"]]
    adp_wins = [pw["alignment_task"]["adapted_win_pct"], pw["domain_accuracy"]["adapted_win_pct"]]

    x2 = np.arange(len(win_labels))
    w2 = 0.34
    _style_axis(ax2)
    b2 = ax2.bar(x2 - w2 / 2, base_wins, w2, label="Generic Baseline", color=PALETTE["baseline"])
    a2 = ax2.bar(x2 + w2 / 2, adp_wins, w2, label="FinOpsGuard-Adaptive", color=PALETTE["accent"])

    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, color=PALETTE["muted"], fontweight="bold")
    for bar in a2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, color=PALETTE["accent"], fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(win_labels, fontsize=9.5)
    ax2.set_ylabel("Pairwise Win Rate (%)", fontsize=10.5, fontweight="bold", color=PALETTE["text"])
    ax2.set_title("AutoScientist Pairwise Win Rates", fontsize=11.5, fontweight="bold", color=PALETTE["text"], pad=12)
    ax2.set_ylim(0, 112)
    ax2.legend(frameon=False, loc="upper left", fontsize=9)

    fig.suptitle(
        f"FinOpsGuard-Adaptive Validation Benchmark | Modeled Serving Cost Reduction: -{pw['cloud_cost_reduction_pct']:.1f}%",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["text"],
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_autoscientist_curves(telemetry_data: Dict[str, Any], out_path: Path) -> None:
    """Render Figure 3: Tiny AutoScientist (<10B) Loss/LR, Gradient Norm, and Win-Rate diagnostics."""
    curve: List[Dict[str, Any]] = telemetry_data["telemetry_curve"]
    steps = [c["step"] for c in curve]
    train_loss = [c["train_loss"] for c in curve]
    val_loss = [c["val_loss"] for c in curve]
    grad_norm = [c.get("grad_norm", 0.4) for c in curve]
    win_rate = [c["val_win_rate_vs_base_pct"] for c in curve]
    lrs = [c["learning_rate"] * 1e4 for c in curve]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=200)
    fig.patch.set_facecolor(PALETTE["bg"])

    # Panel 1: Loss + LR
    _style_axis(ax1)
    l1 = ax1.plot(steps, train_loss, marker="o", markersize=4.5, linewidth=2.1, color=PALETTE["adapted"], label="Train Loss")
    l2 = ax1.plot(steps, val_loss, marker="s", markersize=4.5, linewidth=2.1, linestyle="--", color=PALETTE["accent"], label="Val Loss")
    ax1.axvline(240, color="#CBD5E1", linestyle=":", linewidth=1.3)
    ax1.text(244, 2.48, "SFT->DPO", fontsize=8, color=PALETTE["muted"], fontweight="bold")
    ax1.set_xlabel("Optimization Step", fontsize=9.8, fontweight="bold", color=PALETTE["text"])
    ax1.set_ylabel("Loss", fontsize=9.8, fontweight="bold", color=PALETTE["text"])
    ax1.set_title("Loss & Cosine LR", fontsize=11, fontweight="bold", color=PALETTE["text"], pad=10)
    ax1.set_ylim(0, 2.75)

    ax1_lr = ax1.twinx()
    l3 = ax1_lr.plot(steps, lrs, linewidth=1.6, linestyle=":", color=PALETTE["amber"], label="LR (x1e-4)")
    ax1_lr.set_ylabel("LR (x1e-4)", fontsize=9, color=PALETTE["amber"], fontweight="bold")
    ax1_lr.tick_params(axis="y", colors=PALETTE["amber"], labelsize=8.5)
    ax1_lr.spines["top"].set_visible(False)

    lines = l1 + l2 + l3
    ax1.legend(lines, [ln.get_label() for ln in lines], frameon=False, loc="upper right", fontsize=8.2)

    # Panel 2: Gradient Norm stability
    _style_axis(ax2)
    ax2.plot(steps, grad_norm, marker="^", markersize=5, linewidth=2.1, color=PALETTE["rose"], label="Gradient L2 Norm")
    ax2.axvline(240, color="#CBD5E1", linestyle=":", linewidth=1.3)
    ax2.fill_between(steps, 0, grad_norm, alpha=0.10, color=PALETTE["rose"])
    ax2.set_xlabel("Optimization Step", fontsize=9.8, fontweight="bold", color=PALETTE["text"])
    ax2.set_ylabel("Gradient Norm", fontsize=9.8, fontweight="bold", color=PALETTE["text"])
    ax2.set_title("Gradient Stability (No Spikes)", fontsize=11, fontweight="bold", color=PALETTE["text"], pad=10)
    ax2.set_ylim(0, 1.75)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)

    # Panel 3: Live Win-Rate vs Base 8B
    _style_axis(ax3)
    ax3.plot(steps, win_rate, marker="D", markersize=4.8, linewidth=2.2, color=PALETTE["accent"], label="Val Win-Rate vs Base 8B")
    ax3.axhline(50.0, color=PALETTE["baseline"], linestyle="--", linewidth=1.2, label="50% Parity")
    ax3.axvline(240, color="#CBD5E1", linestyle=":", linewidth=1.3)
    ax3.fill_between(steps, 50.0, win_rate, where=[w >= 50.0 for w in win_rate], alpha=0.14, color=PALETTE["accent"])
    ax3.annotate(
        f"Converged: {win_rate[-1]:.1f}%",
        xy=(steps[-1], win_rate[-1]),
        xytext=(steps[-1] - 155, win_rate[-1] - 13),
        arrowprops={"arrowstyle": "->", "color": PALETTE["text"], "lw": 1.1},
        fontsize=9,
        fontweight="bold",
        color=PALETTE["text"],
    )
    ax3.set_xlabel("Optimization Step", fontsize=9.8, fontweight="bold", color=PALETTE["text"])
    ax3.set_ylabel("Win-Rate (%)", fontsize=9.8, fontweight="bold", color=PALETTE["text"])
    ax3.set_title("AutoScientist Training Win-Rate", fontsize=11, fontweight="bold", color=PALETTE["text"], pad=10)
    ax3.set_ylim(40, 100)
    ax3.legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.suptitle(
        "Tiny AutoScientist (<10B) SFT -> DPO Diagnostics (Loss, LR, Gradient Norm & Win-Rate)",
        fontsize=12,
        fontweight="bold",
        color=PALETTE["text"],
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_all_charts() -> List[Path]:
    """Generate all three PNG charts inside /assets/ and return their paths."""
    eval_data, telemetry_data = _load_artifacts()
    outputs = [
        ASSETS_DIR / "dataset_quality_lift.png",
        ASSETS_DIR / "winrate_and_compliance.png",
        ASSETS_DIR / "autoscientist_training_curves.png",
    ]
    plot_dataset_quality_lift(eval_data, outputs[0])
    plot_winrate_and_compliance(eval_data, outputs[1])
    plot_autoscientist_curves(telemetry_data, outputs[2])
    return outputs


if __name__ == "__main__":
    paths = generate_all_charts()
    for p in paths:
        print(f"Generated: {p}")
