#!/usr/bin/env python3
"""
make_section4_figures.py
========================
Generate publication-quality figures for Section 4:
Welfare and Productivity Effects of Dark Fishing Displacement.

Figures:
  s4_fig1_targeting.png        - Dark fishing targets productive waters
  s4_fig2_ring_profile.png     - CHL + SST ring profile around surge cells
  s4_fig3_margins_decline.png  - All 7 AIS margins decline
  s4_fig4_interaction.png      - CHL x Displacement interaction (lag dynamics)
  s4_fig5_revealed_pref.png    - Revealed preference: high-CHL recovers faster
  s4_fig6_temporal_dynamics.png- 3-phase displacement-spread-recovery
  s4_fig7_crossborder.png      - Where displaced fishing goes (cross-border)

Usage:
    python3 make_section4_figures.py
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
FIGURES = PROJECT_ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Color Palette (consistent with Section 2)
CRIMSON = "#c0392b"
BLUE_DARK = "#2c3e50"
BLUE_STEEL = "#2980b9"
ORANGE = "#e67e22"
GREEN = "#27ae60"
GREEN_DARK = "#1e8449"
GRAY = "#7f8c8d"
GRAY_LIGHT = "#bdc3c7"
PURPLE = "#8e44ad"
YELLOW = "#f39c12"


def stars(p):
    """Return significance stars."""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""


# ====================================================================
# FIGURE 1: Dark fishing targets productive waters
# ====================================================================

def fig1_targeting():
    """
    Bar chart comparing CHL and SST in surge vs non-surge cells.
    409% higher CHL in surge cells (t=382, p~0).
    """
    targeting = pd.read_parquet(PROJECT_ROOT / "destination_quality_targeting.parquet")
    t = targeting.iloc[0]

    surge_chl = np.exp(t["surge_log_chl"])
    nosurge_chl = np.exp(t["nosurge_log_chl"])
    diff_pct = t["diff_pct"]

    fig, axes = plt.subplots(1, 2, figsize=(18, 8),
                             gridspec_kw={"width_ratios": [1, 1.4]})

    # Panel A: CHL Bar comparison
    ax = axes[0]
    bar_x = [0, 1]
    bar_vals = [surge_chl, nosurge_chl]
    bar_colors = [CRIMSON, BLUE_STEEL]

    bars = ax.bar(bar_x, bar_vals, color=bar_colors, width=0.55,
                  edgecolor="white", linewidth=1.5, alpha=0.9)

    for i, (bx, bv) in enumerate(zip(bar_x, bar_vals)):
        ax.text(bx, bv + 0.02, f"{bv:.3f}\nmg/m$^3$",
                ha="center", va="bottom", fontsize=31, fontweight="bold",
                color=bar_colors[i])

    max_y = max(bar_vals) * 1.25
    ax.annotate("", xy=(0, max_y * 0.88), xytext=(1, max_y * 0.88),
                arrowprops=dict(arrowstyle="<->", color=BLUE_DARK, lw=1.5))
    ax.text(0.5, max_y * 0.92,
            f"+{diff_pct:.0f}%***\n($t$ = {t['t_stat']:.0f})",
            ha="center", va="bottom", fontsize=31, fontweight="bold",
            color=BLUE_DARK)

    ax.set_xticks(bar_x)
    ax.set_xticklabels(["Dark fishing\nsurge cells", "All other\ncells"], fontsize=31)
    ax.set_ylabel("Mean chlorophyll-a (mg/m$^3$)", fontsize=31)
    ax.set_ylim(0, max_y * 1.15)
    ax.set_title("A. Chlorophyll-a concentration", fontsize=34, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.15, color="gray")

    # Panel B: SST comparison
    ax2 = axes[1]
    surge_sst = t["surge_sst"]
    nosurge_sst = t["nosurge_sst"]
    sst_diff = surge_sst - nosurge_sst

    bars2 = ax2.bar([0, 1], [surge_sst, nosurge_sst],
                    color=[CRIMSON, BLUE_STEEL], width=0.55,
                    edgecolor="white", linewidth=1.5, alpha=0.9)

    for i, (bx, bv) in enumerate(zip([0, 1], [surge_sst, nosurge_sst])):
        ax2.text(bx, bv + 0.03, f"{bv:.2f}$^\\circ$C",
                ha="center", va="bottom", fontsize=31, fontweight="bold",
                color=[CRIMSON, BLUE_STEEL][i])

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Dark fishing\nsurge cells", "All other\ncells"], fontsize=31)
    ax2.set_ylabel("Mean sea surface temperature ($^\\circ$C)", fontsize=31)
    ax2.set_ylim(25.0, 26.8)
    ax2.set_title("B. Sea surface temperature", fontsize=34, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", alpha=0.15, color="gray")

    ax2.annotate("", xy=(0, 26.55), xytext=(1, 26.55),
                arrowprops=dict(arrowstyle="<->", color=BLUE_DARK, lw=1.5))
    ax2.text(0.5, 26.60,
            f"+{sst_diff:.2f}$^\\circ$C***\n($t$ = {t['sst_t']:.1f})",
            ha="center", va="bottom", fontsize=31, fontweight="bold",
            color=BLUE_DARK)

    fig.text(0.5, -0.01,
             f"$n$ = {int(t['n_surge']):,} surge cell-months vs "
             f"{int(t['n_nosurge']):,} non-surge cell-months across "
             f"33 EEZs, 108 months. Welch's $t$-test.",
             ha="center", fontsize=28, color=GRAY)

    fig.suptitle("Dark Fishing Surges Target the Most Productive Waters",
                 fontsize=38, fontweight="bold", y=1.02)

    fig.tight_layout()
    fig.savefig(FIGURES / "s4_fig1_targeting.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Saved s4_fig1_targeting.png")


# ====================================================================
# FIGURE 2: Ring productivity profile
# ====================================================================

def fig2_ring_profile():
    """
    CHL and SST profiles across rings 0-5 around surge cells.
    Shows the fishing ground structure: productive core, gradual decline.
    """
    ring_prod = pd.read_parquet(PROJECT_ROOT / "destination_quality_ring_prod.parquet")

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # CHL profile
    ax = axes[0]
    rings = ring_prod["ring"].values
    chl_vals = ring_prod["mean_chl"].values
    chl_se = ring_prod["se_chl"].values

    colors_chl = [CRIMSON if r == 0 else BLUE_STEEL for r in rings]
    bars = ax.bar(rings, chl_vals, yerr=1.96 * chl_se,
                  color=colors_chl, width=0.65, capsize=4,
                  edgecolor="white", linewidth=1.0, alpha=0.85,
                  error_kw={"lw": 1.2, "capthick": 1.2})

    chl_0 = chl_vals[0]
    for i, (r, c) in enumerate(zip(rings, chl_vals)):
        if r > 0:
            pct = 100 * (c - chl_0) / chl_0
            ax.text(r, c + 1.96 * chl_se[i] + 0.008,
                    f"{pct:+.1f}%", ha="center", fontsize=28, color=GRAY)

    ax.set_xlabel("Ring distance from surge cell (0.1$^\\circ$ per ring)", fontsize=31)
    ax.set_ylabel("Mean chlorophyll-a (mg/m$^3$)", fontsize=31)
    ax.set_title("A. Chlorophyll-a profile", fontsize=34, fontweight="bold")
    ax.set_xticks(rings)
    xlabels = ["Ring 0\n(surge)" if r == 0 else f"Ring {r}" for r in rings]
    ax.set_xticklabels(xlabels, fontsize=28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.15, color="gray")

    for i, r in enumerate(rings):
        n = ring_prod.iloc[i]["n_chl"]
        ax.text(r, 0.02, f"$n$={n:,.0f}", ha="center", fontsize=26,
                color="white", fontweight="bold")

    # SST profile
    ax2 = axes[1]
    sst_vals = ring_prod["mean_sst"].values
    sst_se = ring_prod["se_sst"].values

    colors_sst = [CRIMSON if r == 0 else ORANGE for r in rings]
    bars2 = ax2.bar(rings, sst_vals, yerr=1.96 * sst_se,
                    color=colors_sst, width=0.65, capsize=4,
                    edgecolor="white", linewidth=1.0, alpha=0.85,
                    error_kw={"lw": 1.2, "capthick": 1.2})

    sst_0 = sst_vals[0]
    for i, (r, s) in enumerate(zip(rings, sst_vals)):
        if r > 0:
            diff = s - sst_0
            ax2.text(r, s + 1.96 * sst_se[i] + 0.02,
                    f"{diff:+.2f}$^\\circ$", ha="center", fontsize=28, color=GRAY)

    ax2.set_xlabel("Ring distance from surge cell (0.1$^\\circ$ per ring)", fontsize=31)
    ax2.set_ylabel("Mean SST ($^\\circ$C)", fontsize=31)
    ax2.set_title("B. Sea surface temperature profile", fontsize=34, fontweight="bold")
    ax2.set_xticks(rings)
    xlabels2 = ["Ring 0\n(surge)" if r == 0 else f"Ring {r}" for r in rings]
    ax2.set_xticklabels(xlabels2, fontsize=28)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", alpha=0.15, color="gray")

    for i, r in enumerate(rings):
        n_sst = ring_prod.iloc[i]["n_sst"]
        ax2.text(r, sst_vals.min() - 0.03, f"$n$={n_sst:,.0f}", ha="center",
                fontsize=26, color=GRAY)

    fig.suptitle("Productivity Structure Around Dark Fishing Surge Cells",
                 fontsize=38, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES / "s4_fig2_ring_profile.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Saved s4_fig2_ring_profile.png")


# ====================================================================
# FIGURE 3: All 7 margins decline
# ====================================================================

def fig3_margins_decline():
    """
    Horizontal coefficient plot showing all 7 AIS margins declining.
    Data from DISPLACEMENT_WRITEUP.md Table 4.7 (EEZ-level, SAR surge lag 2).
    """
    margins = pd.DataFrame([
        {"outcome": "Total fishing hours",       "beta": -0.119, "se": 0.014, "p": 1e-17},
        {"outcome": "Number of vessels",          "beta": -0.110, "se": 0.014, "p": 2.4e-15},
        {"outcome": "Spatial spread (cells)",     "beta": -0.082, "se": 0.014, "p": 1.4e-8},
        {"outcome": "Active fishing days",        "beta": -0.065, "se": 0.020, "p": 1.1e-3},
        {"outcome": "Hours per vessel",           "beta": -0.080, "se": 0.016, "p": 3.1e-7},
        {"outcome": "Hours per cell",             "beta": -0.080, "se": 0.015, "p": 1.5e-7},
        {"outcome": "Vessels per cell",           "beta": -0.050, "se": 0.017, "p": 2.4e-3},
    ])

    extensive = ["Total fishing hours", "Number of vessels",
                 "Spatial spread (cells)", "Active fishing days"]

    fig, ax = plt.subplots(figsize=(14, 9))

    y_pos = np.arange(len(margins))[::-1]

    for i, (_, row) in enumerate(margins.iterrows()):
        yi = y_pos[i]
        is_extensive = row["outcome"] in extensive
        color = CRIMSON if is_extensive else PURPLE

        ax.barh(yi, row["beta"], height=0.6,
                color=color, alpha=0.8,
                edgecolor="white", linewidth=0.8)

        ax.errorbar(row["beta"], yi,
                    xerr=1.96 * row["se"],
                    fmt="none", ecolor=BLUE_DARK, capsize=4,
                    capthick=1.2, elinewidth=1.2)

        sig = stars(row["p"])
        offset = -0.005 if row["beta"] < -0.08 else 0.005
        ha = "right" if row["beta"] < -0.08 else "left"
        txt_color = "white" if row["beta"] < -0.08 else BLUE_DARK
        ax.text(row["beta"] + offset, yi,
                f"{abs(row['beta']):.3f}{sig}",
                ha=ha, va="center", fontsize=28, fontweight="bold",
                color=txt_color)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(margins["outcome"], fontsize=31)
    ax.axvline(0, color="black", lw=1.2)
    ax.set_xlabel("$\\beta$: Effect of SAR surge (lag 2) on $\\Delta$AIS outcome (z-scored)\n"
                  "EEZ-month panel regression with EEZ fixed effects",
                  fontsize=31)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.15, color="gray")
    ax.set_xlim(-0.16, 0.02)

    ext_patch = mpatches.Patch(color=CRIMSON, alpha=0.8, label="Extensive margins")
    int_patch = mpatches.Patch(color=PURPLE, alpha=0.8, label="Intensive margins")
    ax.legend(handles=[ext_patch, int_patch], loc="lower left",
              fontsize=28, framealpha=0.9)

    ax.text(0.98, 0.02, "***$p$ < .001  **$p$ < .01  *$p$ < .05",
            transform=ax.transAxes, fontsize=28, ha="right", color=GRAY)

    fig.suptitle("All Seven Margins of Legal Fishing Decline Simultaneously",
                 fontsize=34, fontweight="bold", y=0.98)
    fig.tight_layout()
    fig.savefig(FIGURES / "s4_fig3_margins_decline.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Saved s4_fig3_margins_decline.png")


# ====================================================================
# FIGURE 4: CHL x Displacement interaction
# ====================================================================

def fig4_interaction():
    """
    How does ocean productivity (CHL) mediate the displacement response?
    3-panel: Lag 1, Lag 2, Lag 3 showing beta(CHL -> DAIS) by ring.
    """
    interaction = pd.read_parquet(PROJECT_ROOT / "destination_quality_interaction.parquet")

    fig, axes = plt.subplots(1, 3, figsize=(22, 7), sharey=True)

    ring_colors = {0: CRIMSON, 1: YELLOW, 2: BLUE_STEEL, 3: GREEN}

    for j, lag in enumerate([1, 2, 3]):
        ax = axes[j]
        sub = interaction[interaction["lag"] == lag].copy()

        if len(sub) == 0:
            ax.set_visible(False)
            continue

        rings = sub["ring"].values
        betas = sub["beta_chl"].values
        ses = sub["se_chl"].values
        pvals = sub["p_value_chl"].values

        bar_colors = [ring_colors.get(r, GRAY) for r in rings]

        bars = ax.bar(rings, betas, yerr=1.96 * ses,
                      color=bar_colors, width=0.65, capsize=5,
                      edgecolor="white", linewidth=0.8, alpha=0.85,
                      error_kw={"lw": 1.2, "capthick": 1.2})

        ax.axhline(0, color="black", lw=1)

        for k, (r, b, se, p) in enumerate(zip(rings, betas, ses, pvals)):
            s = stars(p)
            if s:
                offset_y = 1.96 * se + 0.001
                y_pos = b + offset_y if b > 0 else b - offset_y - 0.001
                ax.text(r, y_pos, s, ha="center", va="bottom" if b > 0 else "top",
                        fontsize=34, fontweight="bold", color=BLUE_DARK)

        ax.set_xlabel("Ring distance", fontsize=31)
        ax.set_xticks(rings)
        ax.set_xticklabels([f"Ring {r}" for r in rings], fontsize=28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.15)

        if lag == 1:
            ax.set_title("Lag 1: Initial displacement\n"
                         "$\\beta > 0$: fishermen leave low-CHL faster",
                         fontsize=31, fontweight="bold", color=BLUE_DARK)
        elif lag == 2:
            ax.set_title("Lag 2: Displacement spreads\n"
                         "$\\beta < 0$: even high-CHL core declines",
                         fontsize=31, fontweight="bold", color=BLUE_DARK)
        else:
            ax.set_title("Lag 3: Partial recovery\n"
                         "$\\beta > 0$: fishermen return to high-CHL",
                         fontsize=31, fontweight="bold", color=BLUE_DARK)

    axes[0].set_ylabel("$\\beta$: CHL $\\rightarrow$ $\\Delta$AIS in ring cell", fontsize=31)

    fig.suptitle("Ocean Productivity Mediates the Displacement Response",
                 fontsize=34, fontweight="bold", y=1.03)

    fig.text(0.5, 0.97,
             "Regression: $\\Delta$AIS$_{\\mathrm{ring}}(t + \\mathrm{lag})$ = "
             "$\\alpha$ + $\\beta \\cdot \\ln$(CHL$_{\\mathrm{ring}}$) + $\\varepsilon$",
             ha="center", fontsize=31, color=GRAY, style="italic")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURES / "s4_fig4_interaction.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Saved s4_fig4_interaction.png")


# ====================================================================
# FIGURE 5: Revealed preference
# ====================================================================

def fig5_revealed_preference():
    """
    High-CHL ring-1 cells recover faster than low-CHL ones.
    Grouped bar chart by CHL tercile across lags.
    """
    rp = pd.read_parquet(PROJECT_ROOT / "destination_quality_revealed_pref.parquet")
    from scipy import stats as sps

    fig, ax = plt.subplots(figsize=(16, 9))

    tercile_colors = {
        "low": BLUE_DARK,
        "mid": GRAY,
        "high": GREEN,
    }
    tercile_labels = {
        "low": "Low CHL (bottom tercile)",
        "mid": "Mid CHL",
        "high": "High CHL (top tercile)",
    }

    lags = sorted(rp["lag"].unique())
    n_lags = len(lags)
    bar_width = 0.22
    x_base = np.arange(n_lags)

    for i, tercile in enumerate(["low", "mid", "high"]):
        sub = rp[rp["tercile"] == tercile].sort_values("lag")
        x = x_base + (i - 1) * bar_width

        bars = ax.bar(x, sub["mean_dais"], width=bar_width,
                      yerr=1.96 * sub["se_dais"],
                      color=tercile_colors[tercile], alpha=0.85,
                      capsize=3, label=tercile_labels[tercile],
                      edgecolor="white", linewidth=0.8,
                      error_kw={"lw": 1.0, "capthick": 1.0})

    ax.axhline(0, color="black", lw=1.2)

    # Annotate High - Low differences with significance
    for lag_idx, lag in enumerate(lags):
        low_row = rp[(rp["lag"] == lag) & (rp["tercile"] == "low")].iloc[0]
        high_row = rp[(rp["lag"] == lag) & (rp["tercile"] == "high")].iloc[0]
        diff = high_row["mean_dais"] - low_row["mean_dais"]

        se_diff = np.sqrt(low_row["se_dais"]**2 + high_row["se_dais"]**2)
        t_val = diff / se_diff
        p_val = 2 * (1 - sps.t.cdf(abs(t_val), low_row["n"] + high_row["n"] - 2))

        s = stars(p_val)
        if s:
            y_top = max(high_row["mean_dais"] + 1.96 * high_row["se_dais"],
                       low_row["mean_dais"] + 1.96 * low_row["se_dais"]) + 0.006
            ax.text(lag_idx, y_top,
                    f"$\\Delta$ = {diff:+.3f}{s}",
                    ha="center", fontsize=28, fontweight="bold",
                    color=GREEN_DARK if diff > 0 else CRIMSON)

    ax.set_xticks(x_base)
    ax.set_xticklabels([f"Lag {l}\n(months after surge)" for l in lags], fontsize=31)
    ax.set_ylabel("Mean $\\Delta$AIS in ring-1 cells (z-scored)", fontsize=31)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.15, color="gray")
    ax.legend(fontsize=28, loc="lower right", framealpha=0.9)

    fig.suptitle("Revealed Preference: Fishermen Return to Productive Waters First",
                 fontsize=34, fontweight="bold", y=1.0)
    fig.text(0.5, 0.95,
             "Ring-1 (adjacent) cells around dark fishing surges, split by chlorophyll tercile",
             ha="center", fontsize=31, color=GRAY, style="italic")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIGURES / "s4_fig5_revealed_pref.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Saved s4_fig5_revealed_pref.png")


# ====================================================================
# FIGURE 6: Temporal dynamics (3-phase pattern)
# ====================================================================

def fig6_temporal_dynamics():
    """
    The full temporal dynamics story: displacement -> spread -> partial recovery.
    Top row: ring regression (spatial spread). Bottom row: CHL interaction.
    """
    ring_reg = pd.read_parquet(PROJECT_ROOT / "spatial_displacement_ring_regression.parquet")
    interaction = pd.read_parquet(PROJECT_ROOT / "destination_quality_interaction.parquet")

    fig = plt.figure(figsize=(22, 14))
    gs = gridspec.GridSpec(2, 3, hspace=0.45, wspace=0.35)

    # Top row: Ring regression coefficients at lags 1, 2, 3
    for j, lag in enumerate([1, 2, 3]):
        ax = fig.add_subplot(gs[0, j])
        sub = ring_reg[ring_reg["lag"] == lag]

        variables = ["own_surge", "ring1_surge", "ring2_surge"]
        labels = ["Own cell\n(surge)", "Ring 1\n(adjacent)", "Ring 2"]
        colors_list = [CRIMSON, YELLOW, BLUE_STEEL]

        betas = []
        ses = []
        pvals = []
        for var in variables:
            row = sub[sub["variable"] == var]
            if len(row) > 0:
                betas.append(row.iloc[0]["beta"])
                ses.append(row.iloc[0]["se"])
                pvals.append(row.iloc[0]["p_value"])
            else:
                betas.append(0)
                ses.append(0)
                pvals.append(1)

        x = np.arange(len(variables))
        bars = ax.bar(x, betas, yerr=[1.96 * s for s in ses],
                      color=colors_list, width=0.55, capsize=4,
                      edgecolor="white", linewidth=0.8, alpha=0.85,
                      error_kw={"lw": 1.0, "capthick": 1.0})

        ax.axhline(0, color="black", lw=1)

        for k, (b, se, p) in enumerate(zip(betas, ses, pvals)):
            s = stars(p)
            if s:
                y_pos = b - 1.96 * se - 0.005 if b < 0 else b + 1.96 * se + 0.005
                va = "top" if b < 0 else "bottom"
                ax.text(k, y_pos, s, ha="center", va=va,
                        fontsize=31, fontweight="bold", color=BLUE_DARK)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.15)

        if lag == 1:
            ax.set_title("Lag 1: Displacement begins",
                         fontsize=31, fontweight="bold")
            ax.set_ylabel("$\\beta$ on $\\Delta$AIS (z-scored)", fontsize=31)
        elif lag == 2:
            ax.set_title("Lag 2: Peak displacement",
                         fontsize=31, fontweight="bold")
        else:
            ax.set_title("Lag 3: Effect fading",
                         fontsize=31, fontweight="bold")

    # Bottom row: CHL interaction at each lag
    for j, lag in enumerate([1, 2, 3]):
        ax = fig.add_subplot(gs[1, j])
        sub = interaction[interaction["lag"] == lag]

        if len(sub) == 0:
            continue

        rings = sub["ring"].values
        betas = sub["beta_chl"].values
        ses = sub["se_chl"].values
        pvals = sub["p_value_chl"].values

        ring_colors = {0: CRIMSON, 1: YELLOW, 2: BLUE_STEEL, 3: GREEN}
        bar_colors = [ring_colors.get(r, GRAY) for r in rings]

        ax.bar(rings, betas, yerr=1.96 * ses,
               color=bar_colors, width=0.55, capsize=4,
               edgecolor="white", linewidth=0.8, alpha=0.85,
               error_kw={"lw": 1.0, "capthick": 1.0})

        ax.axhline(0, color="black", lw=1)

        for k, (r, b, se, p) in enumerate(zip(rings, betas, ses, pvals)):
            s = stars(p)
            if s:
                y_pos = b + 1.96 * se + 0.001 if b > 0 else b - 1.96 * se - 0.001
                va = "bottom" if b > 0 else "top"
                ax.text(r, y_pos, s, ha="center", va=va,
                        fontsize=31, fontweight="bold", color=BLUE_DARK)

        ax.set_xticks(rings)
        ax.set_xticklabels([f"Ring {r}" for r in rings], fontsize=28)
        ax.set_xlabel("Ring distance from surge", fontsize=28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.15)

        if lag == 1:
            ax.set_ylabel("$\\beta$: CHL $\\rightarrow$ $\\Delta$AIS", fontsize=31)
            ax.set_title("CHL mediates initial exit",
                         fontsize=31, fontweight="bold", color=GRAY)
        elif lag == 2:
            ax.set_title("High-CHL core declines",
                         fontsize=31, fontweight="bold", color=GRAY)
        else:
            ax.set_title("Recovery favors productive waters",
                         fontsize=31, fontweight="bold", color=GRAY)

    fig.suptitle("Temporal Dynamics of Displacement: Three Phases",
                 fontsize=38, fontweight="bold", y=1.01)
    fig.text(0.5, 0.97,
             "Top: Spatial spread of displacement across rings.  "
             "Bottom: Ocean productivity mediates the response at each phase.",
             ha="center", fontsize=31, color=GRAY, style="italic")

    fig.savefig(FIGURES / "s4_fig6_temporal_dynamics.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Saved s4_fig6_temporal_dynamics.png")


# ====================================================================
# FIGURE 7: Cross-border displacement
# ====================================================================

def fig7_crossborder():
    """
    Where do displaced fishermen go? Cross-border lag coefficients
    and conservation test results.
    """
    crossborder = pd.read_parquet(PROJECT_ROOT / "crossborder_lag_results.parquet")
    conservation = pd.read_parquet(PROJECT_ROOT / "crossborder_conservation.parquet")
    from scipy import stats as sps

    fig, axes = plt.subplots(1, 2, figsize=(20, 8),
                             gridspec_kw={"width_ratios": [1.2, 1]})

    # Panel A: Cross-border lag profile
    ax = axes[0]
    lags = crossborder["lag"].values
    betas = crossborder["beta"].values
    ses = crossborder["se"].values
    pvals = crossborder["p_value"].values

    bar_colors = [GREEN if b > 0 else CRIMSON for b in betas]

    ax.bar(lags, betas, yerr=1.96 * ses,
           color=bar_colors, width=0.55, capsize=4,
           edgecolor="white", linewidth=0.8, alpha=0.8,
           error_kw={"lw": 1.2, "capthick": 1.2})
    ax.axhline(0, color="black", lw=1.2)

    for lag, b, se, p in zip(lags, betas, ses, pvals):
        s = stars(p)
        if p < 0.1:
            y_pos = b + 1.96 * se + 0.003 if b > 0 else b - 1.96 * se - 0.003
            va = "bottom" if b > 0 else "top"
            ax.text(lag, y_pos, f"$p$={p:.3f}",
                    ha="center", va=va, fontsize=28, color=BLUE_DARK)

    ax.set_xlabel("Lag (months after source EEZ surge)", fontsize=31)
    ax.set_ylabel("$\\beta$ on neighbor $\\Delta$AIS (z-scored)", fontsize=31)
    ax.set_title("A. Cross-border reallocation\n"
                 "Source DFI surge $\\rightarrow$ Neighbor AIS response",
                 fontsize=31, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.15)

    # Panel B: Conservation test
    ax2 = axes[1]
    pct_changes = conservation["pct_change"]

    t_stat, p_val = sps.ttest_1samp(pct_changes.dropna(), 0)

    ax2.hist(pct_changes, bins=15, color=BLUE_STEEL, alpha=0.7,
             edgecolor="white", linewidth=0.8)
    ax2.axvline(0, color=CRIMSON, ls="--", lw=2, label="Zero change")
    ax2.axvline(pct_changes.mean(), color=ORANGE, lw=2.5,
                label=f"Mean = {pct_changes.mean():+.1f}%")

    ax2.set_xlabel("% change in total AIS\n(source + all neighbors during surges)",
                   fontsize=31)
    ax2.set_ylabel("Number of EEZs", fontsize=31)
    ax2.set_title("B. Conservation test\n"
                  "Is fishing relocated or deterred?",
                  fontsize=31, fontweight="bold")
    ax2.legend(fontsize=28, loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    if pct_changes.mean() > 0 and p_val < 0.05:
        interp = ("Total fishing INCREASES during\n"
                   "surges: shared productive conditions\n"
                   "drive both dark and legal fishing")
    elif pct_changes.mean() < 0 and p_val < 0.05:
        interp = ("Total fishing DECLINES during\n"
                   "surges: some fishing genuinely\n"
                   "deterred, not just relocated")
    else:
        interp = ("No significant change in total\n"
                   "fishing: consistent with pure\n"
                   "relocation, not deterrence")

    ax2.text(0.97, 0.55, f"$t$ = {t_stat:.2f}, $p$ = {p_val:.4f}\n\n{interp}",
             transform=ax2.transAxes, fontsize=28, ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                       edgecolor=GRAY, alpha=0.9),
             fontfamily="sans-serif")

    fig.suptitle("Where Do Displaced Fishermen Go?",
                 fontsize=38, fontweight="bold", y=1.02)
    fig.text(0.5, 0.97,
             "102 source-neighbor EEZ pairs from 36 displacement EEZs, "
             "pair fixed effects, AR(1) control",
             ha="center", fontsize=28, color=GRAY, style="italic")

    fig.tight_layout()
    fig.savefig(FIGURES / "s4_fig7_crossborder.png", dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Saved s4_fig7_crossborder.png")


# ====================================================================
# MAIN
# ====================================================================

def main():
    log.info("=" * 60)
    log.info("SECTION 4 FIGURES: Welfare and Productivity Effects")
    log.info("=" * 60)

    fig1_targeting()
    fig2_ring_profile()
    fig3_margins_decline()
    fig4_interaction()
    fig5_revealed_preference()
    fig6_temporal_dynamics()
    fig7_crossborder()

    log.info("=" * 60)
    log.info("All Section 4 figures saved to figures/s4_*.png")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
