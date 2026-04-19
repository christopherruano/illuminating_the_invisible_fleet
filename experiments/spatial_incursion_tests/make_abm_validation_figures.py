#!/usr/bin/env python3
"""Generate ABM validation figures for Section 7 of the thesis.

Main text:
  1. Behavioral calibration heatmap (already exists: make_calibration_figure.py)
  2. Policy validation: direction accuracy by scenario category + ablation

Appendix:
  3. Per-scenario detail: predicted vs ground truth with confidence
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[2] / "figures" / "abm_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path(__file__).resolve().parent / "oos_results"


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2: Policy Validation Summary (main text)
# ═══════════════════════════════════════════════════════════════════════════

def make_validation_summary_figure():
    """Bar chart: direction accuracy by scenario category + ablation comparison.

    Shows: Homo Silicus vs Mechanical-Only vs Naive Heuristic
    across Base, Hard, Blind OOS, External, and Overall.
    """
    # Load full results
    hs_path = DATA_DIR / "policy_validation_v2_homo_silicus.parquet"
    ab_path = DATA_DIR / "ablation_mechanical_only.parquet"

    if not hs_path.exists():
        print(f"  SKIP: {hs_path} not found")
        return
    if not ab_path.exists():
        print(f"  SKIP: {ab_path} not found")
        return

    hs = pd.read_parquet(hs_path)
    ab = pd.read_parquet(ab_path)

    # Categorize homo silicus results
    blind_mask = hs.get("blind", pd.Series(False, index=hs.index)).fillna(False).astype(bool)
    ext_mask = hs.get("external", pd.Series(False, index=hs.index)).fillna(False).astype(bool)
    hard_mask = hs.get("hard", pd.Series(False, index=hs.index)).fillna(False).astype(bool)

    base_hs = hs[~blind_mask & ~ext_mask & ~hard_mask]
    hard_hs = hs[hard_mask & ~blind_mask & ~ext_mask]
    blind_hs = hs[blind_mask & ~ext_mask]
    ext_hs = hs[ext_mask]

    # Ablation is only on base 20 scenarios
    ab_hard = ab[ab["hard"] == True]
    ab_easy = ab[ab["hard"] == False]

    # Build data for grouped bar chart
    categories = ["Base\n(n=12)", "Hard\n(n=8)", "Blind OOS\n(n=12)",
                   "External\n(n=12)", "Overall\n(n=44)"]

    # Homo silicus accuracies
    hs_accs = [
        base_hs["tool_direction_correct"].mean() * 100,
        hard_hs["tool_direction_correct"].mean() * 100,
        blind_hs["tool_direction_correct"].mean() * 100,
        ext_hs["tool_direction_correct"].mean() * 100,
        hs["tool_direction_correct"].mean() * 100,
    ]

    # Naive accuracies
    naive_accs = [
        base_hs["naive_direction_correct"].mean() * 100,
        hard_hs["naive_direction_correct"].mean() * 100,
        blind_hs["naive_direction_correct"].mean() * 100,
        ext_hs["naive_direction_correct"].mean() * 100,
        hs["naive_direction_correct"].mean() * 100,
    ]

    # Mechanical-only (only available for base 20)
    mech_accs = [
        ab_easy["direction_correct"].mean() * 100,
        ab_hard["direction_correct"].mean() * 100,
        np.nan,  # not run on blind
        np.nan,  # not run on external
        ab["direction_correct"].mean() * 100,
    ]

    # Counts for labels
    hs_counts = [
        f"{int(base_hs['tool_direction_correct'].sum())}/{len(base_hs)}",
        f"{int(hard_hs['tool_direction_correct'].sum())}/{len(hard_hs)}",
        f"{int(blind_hs['tool_direction_correct'].sum())}/{len(blind_hs)}",
        f"{int(ext_hs['tool_direction_correct'].sum())}/{len(ext_hs)}",
        f"{int(hs['tool_direction_correct'].sum())}/{len(hs)}",
    ]

    # ── Plot ──
    fig, ax = plt.subplots(figsize=(24, 14))

    x = np.arange(len(categories))
    width = 0.25

    # Colors
    c_hs = "#2E7D32"      # dark green
    c_mech = "#1565C0"    # blue
    c_naive = "#E65100"   # orange-red

    bars_hs = ax.bar(x - width, hs_accs, width, label="Homo Silicus ABM",
                      color=c_hs, edgecolor="white", linewidth=1.0, zorder=3)
    bars_mech = ax.bar(x, [v if not np.isnan(v) else 0 for v in mech_accs], width,
                        label="Mechanical Only (ablation)",
                        color=c_mech, edgecolor="white", linewidth=1.0, zorder=3,
                        alpha=0.85)
    bars_naive = ax.bar(x + width, naive_accs, width, label="Naive Heuristic",
                         color=c_naive, edgecolor="white", linewidth=1.0, zorder=3,
                         alpha=0.85)

    # Hide mechanical bars where no data
    for i, v in enumerate(mech_accs):
        if np.isnan(v):
            bars_mech[i].set_alpha(0)

    # Count labels on homo silicus bars
    for i, (bar, count) in enumerate(zip(bars_hs, hs_counts)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                count, ha="center", va="bottom", fontsize=30, fontweight="bold",
                color=c_hs)

    # 50% chance line
    ax.axhline(50, color="gray", linestyle="--", linewidth=1.5, alpha=0.5, zorder=1)
    ax.text(len(categories) - 0.5, 51, "chance", ha="right", va="bottom",
            fontsize=28, color="gray", fontstyle="italic")

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=30)
    ax.set_ylabel("Direction Accuracy (%)", fontsize=34)
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.5, len(categories) - 0.5)
    ax.tick_params(axis='y', labelsize=24)

    # Grid
    ax.yaxis.grid(True, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    ax.legend(loc="upper right", fontsize=30, frameon=True, edgecolor="lightgray")

    ax.set_title("Policy Direction Prediction: Homo Silicus ABM vs Baselines",
                  fontsize=34, fontweight="bold", pad=10)

    # Subtitle
    ax.text(0.5, -0.15,
            "44 fisheries policy scenarios  |  20 base + 8 hard + 12 blind OOS + 12 external (published literature)",
            ha="center", va="top", transform=ax.transAxes,
            fontsize=28, color="gray", fontstyle="italic")

    plt.tight_layout()
    outpath = OUT_DIR / "policy_validation_summary.png"
    plt.savefig(outpath, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {outpath}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3: Per-Scenario Detail (appendix)
# ═══════════════════════════════════════════════════════════════════════════

def make_scenario_detail_figure():
    """Horizontal bar chart: predicted % vs ground truth for all 44 scenarios.

    Color-coded by correct/incorrect, grouped by category.
    """
    hs_path = DATA_DIR / "policy_validation_v2_homo_silicus.parquet"
    if not hs_path.exists():
        print(f"  SKIP: {hs_path} not found")
        return

    hs = pd.read_parquet(hs_path)

    # Categorize
    blind_mask = hs.get("blind", pd.Series(False, index=hs.index)).fillna(False).astype(bool)
    ext_mask = hs.get("external", pd.Series(False, index=hs.index)).fillna(False).astype(bool)
    hard_mask = hs.get("hard", pd.Series(False, index=hs.index)).fillna(False).astype(bool)

    hs["category"] = "Base"
    hs.loc[hard_mask, "category"] = "Hard"
    hs.loc[blind_mask, "category"] = "Blind OOS"
    hs.loc[ext_mask, "category"] = "External"

    # Order: Base, Hard, Blind, External (within each, by ground truth magnitude)
    cat_order = {"Base": 0, "Hard": 1, "Blind OOS": 2, "External": 3}
    hs["cat_rank"] = hs["category"].map(cat_order)
    hs = hs.sort_values(["cat_rank", "ground_truth_magnitude"], ascending=[True, False])
    hs = hs.reset_index(drop=True)

    n = len(hs)
    fig, ax = plt.subplots(figsize=(18, max(14, n * 0.5)))

    y_pos = np.arange(n)

    # Ground truth markers
    gt_map = {"decrease": -1, "null": 0, "increase": 1}
    gt_directions = hs["ground_truth_direction"].map(gt_map).values

    # Predicted percentages
    preds = hs["tool_predicted_pct"].values
    correct = hs["tool_direction_correct"].values

    # Colors
    colors = ["#2E7D32" if c else "#C62828" for c in correct]

    bars = ax.barh(y_pos, preds, color=colors, edgecolor="white", linewidth=1.0,
                    height=0.8, zorder=3)

    # Ground truth direction markers
    for i, (gt_dir, gt_mag) in enumerate(zip(hs["ground_truth_direction"],
                                              hs["ground_truth_magnitude"])):
        if gt_dir == "null":
            marker_x = 0
            marker = "s"
        elif gt_dir == "decrease":
            marker_x = min(-2, gt_mag) if gt_mag else -10
            marker = "v"
        else:
            marker_x = max(2, gt_mag) if gt_mag else 10
            marker = "^"
        ax.plot(marker_x, i, marker=marker, color="black", markersize=12,
                markeredgecolor="white", markeredgewidth=1.0, zorder=5)

    # Zero line
    ax.axvline(0, color="black", linewidth=1.5, zorder=2)

    # Category separators
    prev_cat = None
    for i, cat in enumerate(hs["category"]):
        if cat != prev_cat and prev_cat is not None:
            ax.axhline(i - 0.5, color="gray", linewidth=0.5, linestyle="--", alpha=0.5)
            ax.text(-42, i - 0.5, cat, ha="left", va="bottom", fontsize=28,
                    fontweight="bold", color="gray", fontstyle="italic")
        prev_cat = cat
    # First category label
    ax.text(-42, -0.5, hs["category"].iloc[0], ha="left", va="bottom", fontsize=28,
            fontweight="bold", color="gray", fontstyle="italic")

    # Scenario labels
    labels = []
    for _, r in hs.iterrows():
        sid = r["scenario_id"].replace("_", " ").replace("ext ", "")
        gt = r["ground_truth_direction"]
        labels.append(f"{sid} ({gt})")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=28)
    ax.set_xlabel("Predicted IUU Change (%)", fontsize=30)
    ax.set_xlim(-45, 25)

    ax.invert_yaxis()

    # Grid
    ax.xaxis.grid(True, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#2E7D32", label="Correct direction"),
        mpatches.Patch(facecolor="#C62828", label="Incorrect direction"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="black",
                    markersize=12, label="Ground truth direction"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=28,
              frameon=True, edgecolor="lightgray")

    ax.set_title("Homo Silicus ABM: Per-Scenario Policy Predictions (n=44)",
                  fontsize=34, fontweight="bold", pad=8)

    plt.tight_layout()
    outpath = OUT_DIR / "policy_validation_detail.png"
    plt.savefig(outpath, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {outpath}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 4: Ablation Contribution (appendix)
# ═══════════════════════════════════════════════════════════════════════════

def make_ablation_figure():
    """Paired dot plot: mechanical-only vs homo silicus for each of 20 base scenarios.

    Shows which scenarios the LLM agents flip from wrong to right.
    """
    hs_path = DATA_DIR / "policy_validation_v2_homo_silicus.parquet"
    ab_path = DATA_DIR / "ablation_mechanical_only.parquet"

    if not hs_path.exists() or not ab_path.exists():
        print(f"  SKIP: missing data files")
        return

    hs = pd.read_parquet(hs_path)
    ab = pd.read_parquet(ab_path)

    # Only base 20 scenarios (in ablation)
    ab_ids = set(ab["scenario_id"])
    hs_base = hs[hs["scenario_id"].isin(ab_ids)].copy()

    # Merge
    merged = hs_base[["scenario_id", "ground_truth_direction", "tool_predicted_pct",
                        "tool_direction_correct"]].merge(
        ab[["scenario_id", "predicted_pct", "direction_correct"]],
        on="scenario_id", suffixes=("_hs", "_ab"))

    # Sort by ground truth direction, then scenario
    dir_order = {"decrease": 0, "null": 1, "increase": 2}
    merged["dir_rank"] = merged["ground_truth_direction"].map(dir_order)
    merged = merged.sort_values(["dir_rank", "scenario_id"]).reset_index(drop=True)

    n = len(merged)
    fig, ax = plt.subplots(figsize=(18, max(12, n * 0.55)))

    y_pos = np.arange(n)

    for i, (_, r) in enumerate(merged.iterrows()):
        mech_pct = r["predicted_pct"]
        hs_pct = r["tool_predicted_pct"]
        mech_ok = r["direction_correct"]
        hs_ok = r["tool_direction_correct"]

        # Line connecting the two predictions
        ax.plot([mech_pct, hs_pct], [i, i], color="gray", linewidth=2, alpha=0.4, zorder=1)

        # Mechanical-only dot
        mech_color = "#1565C0" if mech_ok else "#C62828"
        ax.scatter(mech_pct, i, color=mech_color, marker="o", s=100, zorder=3,
                    edgecolors="white", linewidth=1.0)

        # Homo silicus dot
        hs_color = "#2E7D32" if hs_ok else "#C62828"
        ax.scatter(hs_pct, i, color=hs_color, marker="D", s=110, zorder=4,
                    edgecolors="white", linewidth=1.0)

        # Highlight flipped scenarios (mechanical wrong → homo silicus right)
        if hs_ok and not mech_ok:
            ax.annotate("", xy=(hs_pct, i), xytext=(mech_pct, i),
                         arrowprops=dict(arrowstyle="->", color="#2E7D32",
                                          lw=2.5, connectionstyle="arc3,rad=0.1"),
                         zorder=2)

    # Labels
    labels = []
    for _, r in merged.iterrows():
        sid = r["scenario_id"].replace("_", " ")
        gt = r["ground_truth_direction"]
        labels.append(f"{sid} ({gt})")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=28)
    ax.set_xlabel("Predicted IUU Change (%)", fontsize=30)

    ax.axvline(0, color="black", linewidth=1.5)
    ax.invert_yaxis()
    ax.xaxis.grid(True, alpha=0.3, zorder=0)
    ax.set_axisbelow(True)

    # Category separators
    prev_dir = None
    for i, (_, r) in enumerate(merged.iterrows()):
        if r["ground_truth_direction"] != prev_dir and prev_dir is not None:
            ax.axhline(i - 0.5, color="gray", linewidth=1.0, linestyle="--", alpha=0.5)
        prev_dir = r["ground_truth_direction"]

    # Legend
    legend_elements = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1565C0",
                    markersize=14, label="Mechanical only"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#2E7D32",
                    markersize=14, label="Homo Silicus (with LLM agents)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#C62828",
                    markersize=14, label="Incorrect (either method)"),
        plt.Line2D([0], [0], color="#2E7D32", linewidth=2.5,
                    label="LLM agents flip wrong → right"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=28,
              frameon=True, edgecolor="lightgray")

    # Counts
    n_mech = merged["direction_correct"].sum()
    n_hs = merged["tool_direction_correct"].sum()
    n_flipped = ((merged["tool_direction_correct"]) & (~merged["direction_correct"])).sum()

    ax.set_title(f"Ablation: LLM Behavioral Types Add {n_flipped} Correct Predictions "
                  f"({n_mech}/20 → {n_hs}/20)",
                  fontsize=34, fontweight="bold", pad=8)

    plt.tight_layout()
    outpath = OUT_DIR / "ablation_comparison.png"
    plt.savefig(outpath, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {outpath}")
    plt.close()


if __name__ == "__main__":
    print("Generating ABM validation figures...")
    print()
    make_validation_summary_figure()
    make_scenario_detail_figure()
    make_ablation_figure()
    print("\nDone.")
