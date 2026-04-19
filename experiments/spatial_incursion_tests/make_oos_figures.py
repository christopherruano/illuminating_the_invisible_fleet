#!/usr/bin/env python3
"""Generate figures for OOS ABM analysis (v3).

Produces:
  1. Enforcement response surface (welfare monotonicity)
  2. LOOCV scatter (observed vs predicted displacement beta)
  3. Greedy vs LLM comparison
  4. Per-country enforcement ROI summary
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OOS_DIR = ROOT / "experiments" / "spatial_incursion_tests" / "oos_results"
FIG_DIR = OOS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fig1_enforcement_surface():
    """Enforcement rate vs welfare metrics (monotonicity demo)."""
    df = pd.read_parquet(OOS_DIR / "enforcement_surface_v3.parquet")

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    for eid, g in df.groupby("eez_name"):
        g = g.sort_values("enforcement_rate")
        e = g["enforcement_rate"].values * 100
        short = eid.split(" Exclusive")[0].split(": ")[-1][:20]

        axes[0].plot(e, g["illegal_catch_per_month"], "o-", label=short, markersize=4)
        axes[1].plot(e, g["legal_catch_per_month"], "o-", label=short, markersize=4)
        axes[2].plot(e, g["mean_biomass"], "o-", label=short, markersize=4)

    axes[0].set_xlabel("Enforcement Rate (%)")
    axes[0].set_ylabel("Illegal Catch / Month")
    axes[0].set_title("(a) Illegal Catch")
    axes[0].legend(fontsize=24, loc="upper right")

    axes[1].set_xlabel("Enforcement Rate (%)")
    axes[1].set_ylabel("Legal Catch / Month")
    axes[1].set_title("(b) Legal Catch")

    axes[2].set_xlabel("Enforcement Rate (%)")
    axes[2].set_ylabel("Mean Biomass")
    axes[2].set_title("(c) Biomass")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_enforcement_surface.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved fig1_enforcement_surface.png")


def fig2_loocv_scatter():
    """Observed vs predicted displacement beta (LOOCV)."""
    cv = pd.read_parquet(OOS_DIR / "loocv_v3.parquet")

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    obs = cv["beta_obs"].values
    lims = [min(obs) - 0.03, max(obs) + 0.03]

    for ax, col, label, color in [
        (axes[0], "ridge_pred", "Ridge Regression", "steelblue"),
        (axes[1], "abm_pred", "ABM v3", "firebrick"),
    ]:
        pred = cv[col].values
        ax.scatter(obs, pred, c=color, s=40, alpha=0.7, edgecolor="white", linewidth=0.5)
        ax.plot(lims, lims, "k--", alpha=0.3, linewidth=1)
        ax.set_xlabel("Observed β (empirical)")
        ax.set_ylabel(f"Predicted β ({label})")
        ax.set_title(label)

        from scipy import stats
        rho, p = stats.spearmanr(obs, pred)
        ax.text(0.05, 0.95, f"ρ = {rho:+.3f}\np = {p:.3f}",
                transform=ax.transAxes, fontsize=28, va="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

        ax.set_xlim(lims)
        ax.axhline(0, color="gray", alpha=0.2)
        ax.axvline(0, color="gray", alpha=0.2)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_loocv_scatter.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved fig2_loocv_scatter.png")


def fig3_llm_comparison():
    """Greedy vs LLM-advised illegal fleet across enforcement levels."""
    try:
        df = pd.read_parquet(OOS_DIR / "llm_comparison_v3.parquet")
    except FileNotFoundError:
        print("  Skipping fig3: llm_comparison_v3.parquet not found")
        return

    eez_names = df["eez_name"].unique()
    n_eez = len(eez_names)
    fig, axes = plt.subplots(1, n_eez, figsize=(4 * n_eez, 4), sharey=False)
    if n_eez == 1:
        axes = [axes]

    for ax, eid in zip(axes, eez_names):
        g = df[df["eez_name"] == eid].sort_values("enforcement_rate")
        e = g["enforcement_rate"].values * 100
        short = eid.split(" Exclusive")[0].split(": ")[-1][:25]

        ax.plot(e, g["greedy_illegal_catch"], "s-", color="firebrick",
                label="Greedy", markersize=6)
        ax.plot(e, g["llm_illegal_catch"], "o--", color="darkorange",
                label="LLM-advised", markersize=6)
        ax.set_xlabel("Enforcement (%)")
        ax.set_ylabel("Illegal Catch / Month")
        ax.set_title(short, fontsize=28)
        ax.legend(fontsize=25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_llm_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved fig3_llm_comparison.png")


def fig4_enforcement_roi():
    """Per-country enforcement ROI: IUU ratio vs welfare gains."""
    df = pd.read_parquet(OOS_DIR / "all_scenarios_v3.parquet")

    # Get status quo and high enforcement for each EEZ
    sq = df[df["scenario"] == "Status quo"].set_index("eez_id")
    hi = df[df["scenario"] == "High enforcement (60%)"].set_index("eez_id")

    merged = sq[["eez_name", "legal_catch_per_month", "illegal_catch_per_month",
                 "mean_biomass"]].rename(columns={
        "legal_catch_per_month": "sq_legal",
        "illegal_catch_per_month": "sq_illegal",
        "mean_biomass": "sq_biomass",
    }).join(hi[["legal_catch_per_month", "illegal_catch_per_month",
                "mean_biomass"]].rename(columns={
        "legal_catch_per_month": "hi_legal",
        "illegal_catch_per_month": "hi_illegal",
        "mean_biomass": "hi_biomass",
    }))

    merged["iuu_ratio"] = merged["sq_illegal"] / merged["sq_legal"].clip(lower=1)
    merged["pct_illegal_reduction"] = (
        (merged["sq_illegal"] - merged["hi_illegal"]) / merged["sq_illegal"].clip(lower=1) * 100)
    merged["pct_legal_gain"] = (
        (merged["hi_legal"] - merged["sq_legal"]) / merged["sq_legal"].clip(lower=1) * 100)
    merged["pct_biomass_gain"] = (
        (merged["hi_biomass"] - merged["sq_biomass"]) / merged["sq_biomass"].clip(lower=1) * 100)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    axes[0].scatter(merged["iuu_ratio"], merged["pct_illegal_reduction"],
                    c="firebrick", s=50, alpha=0.7, edgecolor="white")
    axes[0].set_xlabel("IUU/Legal Catch Ratio")
    axes[0].set_ylabel("% Illegal Catch Reduction")
    axes[0].set_title("(a) Illegal Catch Reduction vs IUU Pressure")
    axes[0].axhline(50, color="gray", alpha=0.3, linestyle="--")

    axes[1].scatter(merged["iuu_ratio"], merged["pct_legal_gain"],
                    c="steelblue", s=50, alpha=0.7, edgecolor="white")
    axes[1].set_xlabel("IUU/Legal Catch Ratio")
    axes[1].set_ylabel("% Legal Catch Gain")
    axes[1].set_title("(b) Legal Catch Gain vs IUU Pressure")
    axes[1].axhline(0, color="gray", alpha=0.3)

    axes[2].scatter(merged["iuu_ratio"], merged["pct_biomass_gain"],
                    c="forestgreen", s=50, alpha=0.7, edgecolor="white")
    axes[2].set_xlabel("IUU/Legal Catch Ratio")
    axes[2].set_ylabel("% Biomass Gain")
    axes[2].set_title("(c) Biomass Recovery vs IUU Pressure")
    axes[2].axhline(0, color="gray", alpha=0.3)

    for ax in axes:
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_enforcement_roi.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved fig4_enforcement_roi.png")


def fig5_policy_comparison():
    """Side-by-side: enforcement vs MPA vs combined for all 28 EEZs."""
    df = pd.read_parquet(OOS_DIR / "all_scenarios_v3.parquet")

    # Get welfare metrics for key scenarios
    scenarios_of_interest = [
        "Status quo", "Medium enforcement (30%)", "MPA 20%",
        "Combined: 30% enforce + MPA 10%"
    ]
    sub = df[df["scenario"].isin(scenarios_of_interest)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(17, 7))

    # Illegal catch by scenario (sorted by status quo illegal catch)
    sq = sub[sub["scenario"] == "Status quo"].sort_values(
        "illegal_catch_per_month", ascending=True)
    eez_order = sq["eez_id"].values

    colors = {"Status quo": "gray", "Medium enforcement (30%)": "firebrick",
              "MPA 20%": "forestgreen", "Combined: 30% enforce + MPA 10%": "steelblue"}

    for label, color in colors.items():
        s = sub[sub["scenario"] == label]
        s = s.set_index("eez_id").reindex(eez_order)
        short_names = [n.split(" Exclusive")[0].split(": ")[-1][:15]
                       for n in s["eez_name"]]
        y = range(len(s))
        axes[0].barh(y, s["illegal_catch_per_month"], height=0.2,
                     label=label, color=color, alpha=0.7,
                     left=0)

    axes[0].set_yticks(range(len(eez_order)))
    axes[0].set_yticklabels(
        [sub[sub["eez_id"] == eid]["eez_name"].iloc[0].split(" Exclusive")[0].split(": ")[-1][:15]
         for eid in eez_order], fontsize=24)
    axes[0].set_xlabel("Illegal Catch / Month")
    axes[0].set_title("Illegal Catch by Policy Scenario")
    axes[0].legend(fontsize=24, loc="lower right")

    # Legal catch change from status quo
    for label, color in list(colors.items())[1:]:
        s = sub[sub["scenario"] == label].set_index("eez_id")
        s_sq = sub[sub["scenario"] == "Status quo"].set_index("eez_id")
        delta = ((s["legal_catch_per_month"] - s_sq["legal_catch_per_month"]) /
                 s_sq["legal_catch_per_month"].clip(lower=1) * 100)
        delta = delta.reindex(eez_order)
        y = range(len(delta))
        axes[1].barh(y, delta, height=0.25, label=label, color=color, alpha=0.7)

    axes[1].set_yticks(range(len(eez_order)))
    axes[1].set_yticklabels(
        [sub[sub["eez_id"] == eid]["eez_name"].iloc[0].split(" Exclusive")[0].split(": ")[-1][:15]
         for eid in eez_order], fontsize=24)
    axes[1].set_xlabel("% Change in Legal Catch")
    axes[1].set_title("Legal Catch Change vs Status Quo")
    axes[1].axvline(0, color="gray", alpha=0.3)
    axes[1].legend(fontsize=24)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_policy_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved fig5_policy_comparison.png")


if __name__ == "__main__":
    print("Generating OOS ABM figures...")
    fig1_enforcement_surface()
    fig2_loocv_scatter()
    fig3_llm_comparison()
    fig4_enforcement_roi()
    fig5_policy_comparison()
    print("\nAll figures saved to", FIG_DIR)
