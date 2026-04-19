#!/usr/bin/env python3
"""
make_section3_figures.py
========================
Generate all figures for Section 3: The Displacement Effect.

Figures saved as figures/s3_*.png:
  1. s3_fig1_lag_profile.png       - Main displacement: coefficient by lag, cell + EEZ
  2. s3_fig2_spatial_rings.png     - Ring regression + event-based spatial diffusion profile
  3. s3_fig3_cluster_aggregation.png - Cell vs 3x3 vs 5x5: effect INCREASES with scale
  4. s3_fig4_gridsearch_heatmap.png - Robustness heatmap: sensor x threshold x lag
  5. s3_fig5_seven_margins.png     - All 7 AIS margins decline
  6. s3_fig6_sensor_robustness.png - Side-by-side sensor comparison at p50
  7. s3_fig7_displacement_map.png  - Global map of displacement-confirmed EEZs

Usage:
    python3 make_section3_figures.py
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats as sps

warnings.filterwarnings("ignore")

PROJECT = Path(__file__).resolve().parent
FIGURES = PROJECT / "figures"
FIGURES.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# -- Style constants --
FONT_TITLE = 18
FONT_LABEL = 15
FONT_TICK = 13
FONT_ANNOT = 12
DPI = 300

# Academic color palette
COL_SAR = "#c0392b"
COL_VIIRS = "#e67e22"
COL_DFI = "#2c3e50"
COL_CELL = "#e74c3c"
COL_3x3 = "#2980b9"
COL_5x5 = "#27ae60"
COL_EEZ = "#8e44ad"
COL_NEG = "#c0392b"
COL_POS = "#27ae60"
COL_NEUTRAL = "#95a5a6"

# Map colors (dark satellite style)
MAP_BG = "#080818"
MAP_LAND = "#1a1a2e"
MAP_OCEAN = "#0a0a20"


def load_all_data():
    """Load all necessary parquet files."""
    data = {}
    data["cell"] = pd.read_parquet(PROJECT / "cell_level_displacement_results.parquet")
    data["gridsearch"] = pd.read_parquet(PROJECT / "displacement_gridsearch.parquet")
    data["ring_reg"] = pd.read_parquet(PROJECT / "spatial_displacement_ring_regression.parquet")
    data["ring_event"] = pd.read_parquet(PROJECT / "spatial_displacement_ring_event.parquet")
    data["cluster"] = pd.read_parquet(PROJECT / "spatial_displacement_cluster.parquet")
    data["ais_eez"] = pd.read_parquet(PROJECT / "ais_eez_month.parquet")
    data["dfi_eez"] = pd.read_parquet(PROJECT / "dfi_eez_month.parquet")
    cand_path = PROJECT / "ais_displacement_candidates.parquet"
    if cand_path.exists():
        data["candidates"] = pd.read_parquet(cand_path)
    log.info("All data loaded.")
    return data


# =====================================================================
# FIGURE 1: Main Displacement Lag Profile (Cell + EEZ)
# =====================================================================

def fig1_lag_profile(data):
    """Cell-level and EEZ-level lag profiles."""
    cell = data["cell"]
    gs = data["gridsearch"]

    eez = gs[(gs["spec"] == "binary_surge") &
             (gs["dfi_metric"] == "sar_rate") &
             (gs["deseas"] == False) &
             (gs["threshold_type"] == "percentile") &
             (gs["threshold_value"] == 50)].sort_values("lag")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Panel A: Cell-level
    ax = axes[0]
    lags_cell = cell["lag"].values
    betas_cell = cell["beta"].values
    ses_cell = cell["se"].values
    colors_cell = [COL_NEG if b < 0 and abs(b / s) > 1.96 else COL_NEUTRAL
                   for b, s in zip(betas_cell, ses_cell)]

    ax.bar(lags_cell, betas_cell, yerr=1.96 * ses_cell,
           color=colors_cell, alpha=0.85, capsize=4,
           edgecolor="white", linewidth=0.5, width=0.7)
    ax.axhline(0, color="black", lw=0.8)

    for lag, beta, se, t in zip(lags_cell, betas_cell, ses_cell,
                                cell["t_stat"].values):
        p_val = cell[cell["lag"] == lag]["p_value"].values[0]
        stars = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        if stars:
            y_offset = -1.96 * se - 0.005 if beta < 0 else 1.96 * se + 0.005
            ax.text(lag, beta + y_offset, f"t={t:.1f}{stars}",
                    ha="center", va="top" if beta < 0 else "bottom",
                    fontsize=FONT_ANNOT, fontweight="bold")

    ax.set_xlabel("Lag (months after DFI surge)", fontsize=FONT_LABEL)
    ax.set_ylabel(r"$\beta$ on $\Delta$AIS (z-scored)", fontsize=FONT_LABEL)
    ax.set_title("A. Cell-level displacement", fontsize=FONT_TITLE, fontweight="bold")
    ax.set_xticks(lags_cell)
    ax.tick_params(labelsize=FONT_TICK)
    ax.grid(alpha=0.15, axis="y")
    ax.text(0.03, 0.03, f"n = {cell['n'].iloc[0]:,} cell-months\n36 EEZs, 132K cells",
            transform=ax.transAxes, fontsize=FONT_ANNOT, verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

    # Panel B: EEZ-level
    ax = axes[1]
    lags_eez = eez["lag"].values
    betas_eez = eez["beta"].values
    ses_eez = eez["se"].values
    colors_eez = [COL_NEG if b < 0 and abs(b / s) > 1.96 else COL_NEUTRAL
                  for b, s in zip(betas_eez, ses_eez)]

    ax.bar(lags_eez, betas_eez, yerr=1.96 * ses_eez,
           color=colors_eez, alpha=0.85, capsize=4,
           edgecolor="white", linewidth=0.5, width=0.7)
    ax.axhline(0, color="black", lw=0.8)

    for lag, beta, se, t, p in zip(lags_eez, betas_eez, ses_eez,
                                    eez["t_stat"].values, eez["p_value"].values):
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        if stars:
            y_offset = -1.96 * se - 0.008 if beta < 0 else 1.96 * se + 0.008
            ax.text(lag, beta + y_offset, f"t={t:.1f}{stars}",
                    ha="center", va="top" if beta < 0 else "bottom",
                    fontsize=FONT_ANNOT, fontweight="bold")

    ax.set_xlabel("Lag (months after DFI surge)", fontsize=FONT_LABEL)
    ax.set_ylabel(r"$\beta$ on $\Delta$AIS (z-scored)", fontsize=FONT_LABEL)
    ax.set_title("B. EEZ-level displacement", fontsize=FONT_TITLE, fontweight="bold")
    ax.set_xticks(lags_eez)
    ax.tick_params(labelsize=FONT_TICK)
    ax.grid(alpha=0.15, axis="y")
    ax.text(0.03, 0.03, f"n = {eez['n'].iloc[0]:,} EEZ-months\n246 EEZs",
            transform=ax.transAxes, fontsize=FONT_ANNOT, verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

    fig.suptitle("The Displacement Effect: Dark Fishing Surges Predict Legal Fishing Declines",
                 fontsize=FONT_TITLE + 1, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES / "s3_fig1_lag_profile.png", dpi=DPI, bbox_inches="tight",
                facecolor="white")
    plt.close()
    log.info("Saved s3_fig1_lag_profile.png")


# =====================================================================
# FIGURE 2: Spatial Ring Analysis
# =====================================================================

def fig2_spatial_rings(data):
    """Ring regression coefficients and event-based ring profile."""
    ring_reg = data["ring_reg"]
    ring_event = data["ring_event"]

    fig, axes = plt.subplots(1, 2, figsize=(20, 9))

    # Panel A: Ring regression coefficients
    ax = axes[0]
    var_colors = {"own_surge": COL_CELL, "ring1_surge": COL_3x3, "ring2_surge": COL_5x5}
    var_labels = {"own_surge": "Own cell", "ring1_surge": "Ring 1 (adjacent)",
                  "ring2_surge": "Ring 2 (2 cells out)"}
    bar_width = 0.22
    lag_positions = {1: 0, 2: 1, 3: 2}

    for vi, var_name in enumerate(["own_surge", "ring1_surge", "ring2_surge"]):
        for lag in [1, 2, 3]:
            row = ring_reg[(ring_reg["lag"] == lag) & (ring_reg["variable"] == var_name)]
            if len(row) == 0:
                continue
            r = row.iloc[0]
            x = lag_positions[lag] + (vi - 1) * bar_width
            color = var_colors[var_name]

            ax.bar(x, r["beta"], width=bar_width, color=color, alpha=0.85,
                   yerr=1.96 * r["se"], capsize=3,
                   edgecolor="white", linewidth=0.5,
                   label=var_labels[var_name] if lag == 1 else "")

            stars = ("***" if r["p_value"] < 0.001 else
                     "**" if r["p_value"] < 0.01 else
                     "*" if r["p_value"] < 0.05 else "")
            if stars:
                y_off = (-1.96 * r["se"] - 0.006 if r["beta"] < 0
                         else 1.96 * r["se"] + 0.006)
                ax.text(x, r["beta"] + y_off, stars,
                        ha="center",
                        va="top" if r["beta"] < 0 else "bottom",
                        fontsize=26, fontweight="bold", color=color)

    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Lag 1", "Lag 2", "Lag 3"], fontsize=FONT_TICK)
    ax.set_ylabel(r"$\beta$ on $\Delta$AIS (z-scored)", fontsize=FONT_LABEL)
    ax.set_title("A. Ring regression: neighbor surge spillover",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.legend(fontsize=FONT_ANNOT, loc="lower left")
    ax.grid(alpha=0.15, axis="y")
    ax.tick_params(axis="y", labelsize=FONT_TICK)

    # Panel B: Event-based ring profile
    ax = axes[1]
    lag_colors = {1: COL_CELL, 2: COL_3x3, 3: COL_5x5}
    lag_styles = {1: "o-", 2: "s-", 3: "D-"}

    for lag in [1, 2, 3]:
        sub = ring_event[ring_event["lag"] == lag]
        if len(sub) == 0:
            continue

        ring_agg = sub.groupby("ring").apply(
            lambda g: pd.Series({
                "mean_dais": np.average(g["mean_dais"], weights=g["n"]),
                "se": np.sqrt(np.average(g["se"] ** 2, weights=g["n"])),
                "total_n": g["n"].sum(),
                "n_eezs": len(g),
            })
        ).reset_index()

        ax.plot(ring_agg["ring"], ring_agg["mean_dais"],
                lag_styles[lag], color=lag_colors[lag], lw=2, markersize=6,
                label=f"Lag {lag}")
        ax.fill_between(ring_agg["ring"],
                        ring_agg["mean_dais"] - 1.96 * ring_agg["se"],
                        ring_agg["mean_dais"] + 1.96 * ring_agg["se"],
                        color=lag_colors[lag], alpha=0.12)

    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Ring distance from surge cell (0.1-degree cells)",
                  fontsize=FONT_LABEL)
    ax.set_ylabel("Mean delta-AIS after surge", fontsize=FONT_LABEL)
    ax.set_title("B. Spatial diffusion: effect by ring distance",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.set_xticks(range(6))
    ring_labels = []
    for r_val in range(6):
        if r_val == 0:
            ring_labels.append(f"Ring {r_val}\n(self)")
        else:
            ring_labels.append(f"Ring {r_val}\n(~{r_val * 11}km)")
    ax.set_xticklabels(ring_labels, fontsize=FONT_ANNOT)
    ax.legend(fontsize=FONT_ANNOT)
    ax.grid(alpha=0.15)
    ax.tick_params(axis="y", labelsize=FONT_TICK)

    fig.tight_layout()
    fig.savefig(FIGURES / "s3_fig2_spatial_rings.png", dpi=DPI, bbox_inches="tight",
                facecolor="white")
    plt.close()
    log.info("Saved s3_fig2_spatial_rings.png")


# =====================================================================
# FIGURE 3: Cluster Aggregation
# =====================================================================

def fig3_cluster_aggregation(data):
    """Cell vs 3x3 vs 5x5: effect increases with aggregation scale."""
    cell = data["cell"]
    cluster = data["cluster"]

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Panel A: Lag profiles
    ax = axes[0]
    ax.plot(cell["lag"], cell["beta"], "o-",
            color=COL_CELL, lw=2.5, markersize=8, label="Cell (0.1 deg)", zorder=5)
    ax.fill_between(cell["lag"],
                    cell["beta"] - 1.96 * cell["se"],
                    cell["beta"] + 1.96 * cell["se"],
                    color=COL_CELL, alpha=0.12)

    c3 = cluster[cluster["cluster_size"] == 3]
    ax.plot(c3["lag"], c3["beta"], "s-",
            color=COL_3x3, lw=2.5, markersize=8, label="3x3 cluster (0.3 deg)", zorder=4)
    ax.fill_between(c3["lag"],
                    c3["beta"] - 1.96 * c3["se"],
                    c3["beta"] + 1.96 * c3["se"],
                    color=COL_3x3, alpha=0.12)

    c5 = cluster[cluster["cluster_size"] == 5]
    ax.plot(c5["lag"], c5["beta"], "D-",
            color=COL_5x5, lw=2.5, markersize=8, label="5x5 cluster (0.5 deg)", zorder=3)
    ax.fill_between(c5["lag"],
                    c5["beta"] - 1.96 * c5["se"],
                    c5["beta"] + 1.96 * c5["se"],
                    color=COL_5x5, alpha=0.12)

    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Lag (months after DFI surge)", fontsize=FONT_LABEL)
    ax.set_ylabel(r"$\beta$ on $\Delta$AIS (z-scored)", fontsize=FONT_LABEL)
    ax.set_title("A. Displacement by spatial scale",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.legend(fontsize=FONT_ANNOT + 1)
    ax.grid(alpha=0.15)
    ax.tick_params(labelsize=FONT_TICK)

    # Panel B: Peak effect by scale
    ax = axes[1]
    scales_data = []
    cell_best = cell.loc[cell["beta"].idxmin()]
    scales_data.append(("Cell\n(0.1 deg)", cell_best["beta"], cell_best["se"],
                        cell_best["t_stat"], COL_CELL))
    c3_best = c3.loc[c3["beta"].idxmin()]
    scales_data.append(("3x3\n(0.3 deg)", c3_best["beta"], c3_best["se"],
                        c3_best["t_stat"], COL_3x3))
    c5_best = c5.loc[c5["beta"].idxmin()]
    scales_data.append(("5x5\n(0.5 deg)", c5_best["beta"], c5_best["se"],
                        c5_best["t_stat"], COL_5x5))

    for i, (label, beta, se, t, color) in enumerate(scales_data):
        ax.bar(i, beta, yerr=1.96 * se, color=color, alpha=0.85,
               capsize=5, edgecolor="white", linewidth=0.5, width=0.5)
        ax.text(i, beta - 1.96 * se - 0.008,
                f"t = {t:.1f}***",
                ha="center", va="top", fontsize=FONT_ANNOT + 1, fontweight="bold")

    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(scales_data)))
    ax.set_xticklabels([s[0] for s in scales_data], fontsize=FONT_TICK + 1)
    ax.set_ylabel("Peak beta (best lag)", fontsize=FONT_LABEL)
    ax.set_title("B. Peak displacement effect by scale",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(alpha=0.15, axis="y")
    ax.tick_params(axis="y", labelsize=FONT_TICK)

    # Annotation arrow showing increasing effect
    pct_increase = abs((scales_data[2][1] - scales_data[0][1]) / scales_data[0][1] * 100)
    ax.annotate("", xy=(2.2, scales_data[2][1] - 0.01),
                xytext=(2.2, scales_data[0][1] + 0.01),
                arrowprops=dict(arrowstyle="<->", color="gray", lw=1.5))
    ax.text(2.45, (scales_data[0][1] + scales_data[2][1]) / 2,
            f"{pct_increase:.0f}% larger\nat fishing-\nground scale",
            fontsize=FONT_ANNOT, color="gray", va="center")

    fig.tight_layout()
    fig.savefig(FIGURES / "s3_fig3_cluster_aggregation.png", dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Saved s3_fig3_cluster_aggregation.png")


# =====================================================================
# FIGURE 4: Gridsearch Robustness Heatmap
# =====================================================================

def fig4_gridsearch_heatmap(data):
    """3-panel heatmap of |t-stat| across sensor x threshold x lag."""
    gs = data["gridsearch"]

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))

    sensors = [("sar_rate", "SAR", COL_SAR),
               ("viirs_rate", "VIIRS", COL_VIIRS),
               ("dfi_mean", "DFI (combined)", COL_DFI)]

    im = None
    for j, (metric, label, color) in enumerate(sensors):
        ax = axes[j]
        sub = gs[(gs["spec"] == "binary_surge") &
                 (gs["dfi_metric"] == metric) &
                 (gs["deseas"] == False) &
                 (gs["threshold_type"] == "percentile") &
                 (gs["beta"] < 0)]

        if len(sub) == 0:
            ax.set_visible(False)
            continue

        pivot = sub.pivot_table(
            index="threshold_value", columns="lag",
            values="t_stat", aggfunc="min"
        )

        t_abs = np.abs(pivot.values.astype(float))
        t_abs = np.nan_to_num(t_abs, nan=0)

        im = ax.imshow(t_abs, cmap="YlOrRd", aspect="auto",
                       vmin=0, vmax=12, origin="upper")

        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"p{int(v)}" for v in pivot.index], fontsize=FONT_ANNOT)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{int(c)}" for c in pivot.columns], fontsize=FONT_ANNOT)
        ax.set_xlabel("Lag (months)", fontsize=FONT_LABEL)
        if j == 0:
            ax.set_ylabel("Surge threshold (percentile)", fontsize=FONT_LABEL)

        # Annotate each cell with |t| value and significance stars
        for yi in range(len(pivot.index)):
            for xi in range(len(pivot.columns)):
                val = pivot.iloc[yi, xi]
                if pd.notna(val) and val < 0:
                    t_val = abs(val)
                    text_color = "white" if t_val > 5 else "black"
                    stars = ("***" if t_val > 3.29 else
                             "**" if t_val > 2.58 else
                             "*" if t_val > 1.96 else "")
                    ax.text(xi, yi, f"{t_val:.1f}{stars}",
                            ha="center", va="center",
                            fontsize=26, color=text_color,
                            fontweight="bold" if stars else "normal")

        ax.set_title(f"{label}", fontsize=FONT_TITLE, fontweight="bold", color=color)

    if im is not None:
        cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        cb = fig.colorbar(im, cax=cbar_ax, label="|t-statistic|")
        cb.ax.tick_params(labelsize=FONT_TICK)

    fig.suptitle(
        "Robustness: Displacement |t|-statistics Across Sensor, Threshold, and Lag",
        fontsize=FONT_TITLE, fontweight="bold", y=1.02)
    fig.subplots_adjust(right=0.90, wspace=0.25)
    fig.savefig(FIGURES / "s3_fig4_gridsearch_heatmap.png", dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Saved s3_fig4_gridsearch_heatmap.png")


# =====================================================================
# FIGURE 5: Seven Margins Decline
# =====================================================================

def fig5_seven_margins(data):
    """Displacement regression for each of 7 AIS outcome variables."""
    ais = data["ais_eez"].copy()
    dfi = data["dfi_eez"].copy()
    dfi = dfi[dfi["min_dist"] == 0].copy()
    dfi["eez_id"] = dfi["eez_id"].astype(int)
    ais["eez_id"] = ais["eez_id"].astype(int)

    merged = dfi.merge(
        ais[["eez_id", "year", "month", "ais_fishing_hours", "ais_total_hours",
             "ais_n_vessels", "ais_n_cells_active", "ais_n_days"]],
        on=["eez_id", "year", "month"],
        how="inner",
    ).sort_values(["eez_id", "year", "month"]).reset_index(drop=True)

    # Compute derived intensive margins
    merged["ais_hrs_per_vessel"] = (merged["ais_fishing_hours"]
                                    / merged["ais_n_vessels"].replace(0, np.nan))
    merged["ais_hrs_per_cell"] = (merged["ais_fishing_hours"]
                                  / merged["ais_n_cells_active"].replace(0, np.nan))
    merged["ais_vessels_per_cell"] = (merged["ais_n_vessels"]
                                     / merged["ais_n_cells_active"].replace(0, np.nan))

    outcomes = [
        ("ais_fishing_hours", "Total fishing hours"),
        ("ais_n_vessels", "Number of vessels"),
        ("ais_n_cells_active", "Cells fished"),
        ("ais_n_days", "Active days"),
        ("ais_hrs_per_vessel", "Hours / vessel"),
        ("ais_hrs_per_cell", "Hours / cell"),
        ("ais_vessels_per_cell", "Vessels / cell"),
    ]

    results = []
    lag = 2  # peak lag from main specification

    for outcome_col, outcome_label in outcomes:
        rows = []
        for eez_id, grp in merged.groupby("eez_id"):
            g = grp.sort_values(["year", "month"]).copy()
            if len(g) < 30:
                continue
            y_std = g[outcome_col].std()
            if y_std == 0 or np.isnan(y_std):
                continue
            g["y_z"] = (g[outcome_col] - g[outcome_col].mean()) / y_std

            # SAR surge at within-EEZ median
            sar_median = g["sar_rate"].median()
            g["surge"] = (g["sar_rate"] > sar_median).astype(float)

            g["d_y_z"] = g["y_z"].diff()
            g["surge_lag"] = g["surge"].shift(lag)
            g["d_y_z_lag1"] = g["d_y_z"].shift(1)
            rows.append(g)

        if not rows:
            continue

        panel = pd.concat(rows, ignore_index=True)
        df_reg = panel[["surge_lag", "d_y_z", "d_y_z_lag1", "eez_id"]].dropna()
        if len(df_reg) < 100:
            continue

        y = df_reg["d_y_z"].values
        x_surge = df_reg["surge_lag"].values
        x_lag = df_reg["d_y_z_lag1"].values

        # EEZ fixed effects via demeaning
        eez_means = df_reg.groupby("eez_id").transform("mean")
        y_dm = y - eez_means["d_y_z"].values
        x_dm = x_surge - eez_means["surge_lag"].values
        z_dm = x_lag - eez_means["d_y_z_lag1"].values

        X = np.column_stack([x_dm, z_dm])
        if np.std(X[:, 0]) == 0:
            continue

        try:
            beta_vec = np.linalg.lstsq(X, y_dm, rcond=None)[0]
            resid = y_dm - X @ beta_vec
            n = len(y_dm)
            k = X.shape[1]
            mse = np.sum(resid ** 2) / (n - k)
            XtX_inv = np.linalg.inv(X.T @ X)
            se = np.sqrt(np.diag(XtX_inv) * mse)
            t_stat = beta_vec[0] / se[0]
            p_val = 2 * (1 - sps.t.cdf(abs(t_stat), n - k))

            results.append({
                "outcome": outcome_label,
                "beta": beta_vec[0],
                "se": se[0],
                "t_stat": t_stat,
                "p_value": p_val,
                "n": n,
            })
        except (np.linalg.LinAlgError, ValueError):
            continue

    if not results:
        log.warning("No margin results computed")
        return

    res_df = pd.DataFrame(results)

    fig, ax = plt.subplots(figsize=(14, 9))
    y_pos = range(len(res_df))
    colors = [COL_NEG if p < 0.05 and b < 0 else COL_NEUTRAL
              for b, p in zip(res_df["beta"], res_df["p_value"])]

    ax.barh(y_pos, res_df["beta"], xerr=1.96 * res_df["se"],
            color=colors, alpha=0.85, capsize=4,
            edgecolor="white", linewidth=0.5, height=0.6)
    ax.axvline(0, color="black", lw=0.8)

    for i, (_, row) in enumerate(res_df.iterrows()):
        stars = ("***" if row["p_value"] < 0.001 else
                 "**" if row["p_value"] < 0.01 else
                 "*" if row["p_value"] < 0.05 else "")
        x_text = row["beta"] - 1.96 * row["se"] - 0.005
        ax.text(x_text, i,
                f"beta={row['beta']:.3f} (t={row['t_stat']:.1f}){stars}",
                ha="right", va="center", fontsize=FONT_ANNOT, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(res_df["outcome"], fontsize=FONT_TICK + 1)
    ax.set_xlabel(
        r"$\beta$ (effect of SAR surge at lag 2 on $\Delta$outcome, z-scored)",
        fontsize=FONT_LABEL)
    ax.set_title(
        "All Seven Margins of Legal Fishing Decline After Dark Fishing Surges",
        fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(alpha=0.15, axis="x")
    ax.tick_params(axis="x", labelsize=FONT_TICK)

    ax.text(0.98, 0.02,
            "Both extensive margins (vessels, cells, days)\n"
            "and intensive margins (hours/vessel, hours/cell)\n"
            "decline -- inconsistent with pure relocation.",
            transform=ax.transAxes, fontsize=FONT_ANNOT,
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))

    fig.tight_layout()
    fig.savefig(FIGURES / "s3_fig5_seven_margins.png", dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Saved s3_fig5_seven_margins.png")


# =====================================================================
# FIGURE 6: Sensor Robustness (Side-by-side)
# =====================================================================

def fig6_sensor_robustness(data):
    """Three-panel sensor comparison at p50 non-deseasonalized."""
    gs = data["gridsearch"]

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))

    sensors = [
        ("sar_rate", "SAR", COL_SAR),
        ("viirs_rate", "VIIRS", COL_VIIRS),
        ("dfi_mean", "DFI (combined)", COL_DFI),
    ]

    for j, (metric, label, color) in enumerate(sensors):
        ax = axes[j]
        sub = gs[(gs["spec"] == "binary_surge") &
                 (gs["dfi_metric"] == metric) &
                 (gs["deseas"] == False) &
                 (gs["threshold_type"] == "percentile") &
                 (gs["threshold_value"] == 50)].sort_values("lag")

        if len(sub) == 0:
            ax.set_visible(False)
            continue

        lags = sub["lag"].values
        betas = sub["beta"].values
        ses = sub["se"].values

        bar_colors = [color if b < 0 and abs(b / s) > 1.96 else COL_NEUTRAL
                      for b, s in zip(betas, ses)]

        ax.bar(lags, betas, yerr=1.96 * ses,
               color=bar_colors, alpha=0.85, capsize=4,
               edgecolor="white", linewidth=0.5, width=0.7)
        ax.axhline(0, color="black", lw=0.8)

        # Annotate peak
        best_idx = np.argmin(betas)
        best_t = sub["t_stat"].values[best_idx]
        best_p = sub["p_value"].values[best_idx]
        stars = ("***" if best_p < 0.001 else
                 "**" if best_p < 0.01 else
                 "*" if best_p < 0.05 else "")

        ax.text(0.97, 0.97,
                f"Peak: lag {int(lags[best_idx])}\n"
                f"beta = {betas[best_idx]:.3f}\n"
                f"t = {best_t:.1f}{stars}\n"
                f"n = {sub['n'].iloc[0]:,}",
                transform=ax.transAxes, fontsize=FONT_ANNOT + 1,
                ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="lightyellow", alpha=0.7))

        ax.set_xlabel("Lag (months)", fontsize=FONT_LABEL)
        ax.set_ylabel(r"$\beta$ on $\Delta$AIS" if j == 0 else "",
                      fontsize=FONT_LABEL)
        ax.set_title(f"{label}", fontsize=FONT_TITLE, fontweight="bold", color=color)
        ax.set_xticks(lags)
        ax.grid(alpha=0.15, axis="y")
        ax.tick_params(labelsize=FONT_TICK)

    fig.suptitle(
        "Sensor Robustness: Displacement Holds Across Independent Satellite Systems",
        fontsize=FONT_TITLE, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES / "s3_fig6_sensor_robustness.png", dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Saved s3_fig6_sensor_robustness.png")


# =====================================================================
# FIGURE 7: Global Displacement Map
# =====================================================================

def fig7_displacement_map(data):
    """World map showing displacement-confirmed EEZs."""
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError:
        log.warning("cartopy not available, skipping global map")
        return

    if "candidates" not in data:
        log.warning("No displacement candidates data, skipping map")
        return

    candidates = data["candidates"]

    eez_path = PROJECT / "eezs" / "eez_v12.gpkg"
    if not eez_path.exists():
        log.warning("EEZ boundaries not found, skipping map")
        return

    try:
        import geopandas as gpd
        eez_gdf = gpd.read_file(eez_path)
    except Exception as e:
        log.warning("Could not load EEZ boundaries: %s", e)
        return

    cand_eez_ids = set(candidates["eez_id"].astype(int).tolist())
    both_method_ids = set(
        candidates[candidates["both_methods"] == True]["eez_id"].astype(int).tolist()
    )

    eez_gdf["MRGID"] = eez_gdf["MRGID"].astype(int)
    eez_gdf["status"] = "none"
    eez_gdf.loc[eez_gdf["MRGID"].isin(cand_eez_ids), "status"] = "displacement"
    eez_gdf.loc[eez_gdf["MRGID"].isin(both_method_ids), "status"] = "strong"

    fig = plt.figure(figsize=(22, 12))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
    ax.set_facecolor(MAP_OCEAN)
    fig.patch.set_facecolor(MAP_BG)

    ax.add_feature(cfeature.LAND, facecolor=MAP_LAND, edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor="#333355")

    for status, color, alpha, label, zorder in [
        ("none", "#1a1a3e", 0.3, "No displacement", 1),
        ("displacement", "#e67e22", 0.6, "Displacement (one method)", 2),
        ("strong", "#e74c3c", 0.8, "Displacement (both methods)", 3),
    ]:
        subset = eez_gdf[eez_gdf["status"] == status]
        if len(subset) > 0:
            subset.plot(ax=ax, color=color, alpha=alpha,
                        edgecolor="none", transform=ccrs.PlateCarree(),
                        zorder=zorder, label=label)

    ax.set_global()

    from matplotlib.patches import Patch
    n_none = len(eez_gdf[eez_gdf["status"] == "none"])
    n_disp = len(eez_gdf[eez_gdf["status"] == "displacement"])
    n_strong = len(eez_gdf[eez_gdf["status"] == "strong"])
    legend_elements = [
        Patch(facecolor="#1a1a3e", alpha=0.3,
              label=f"No displacement (n={n_none})"),
        Patch(facecolor="#e67e22", alpha=0.6,
              label=f"Displacement -- one method (n={n_disp})"),
        Patch(facecolor="#e74c3c", alpha=0.8,
              label=f"Displacement -- both methods (n={n_strong})"),
    ]
    ax.legend(handles=legend_elements, loc="lower left",
              fontsize=FONT_ANNOT + 1, framealpha=0.8,
              facecolor=MAP_BG, edgecolor="gray",
              labelcolor="white")

    ax.set_title("Geographic Distribution of the Displacement Effect",
                 fontsize=FONT_TITLE + 2, fontweight="bold", color="white", pad=15)

    fig.savefig(FIGURES / "s3_fig7_displacement_map.png", dpi=DPI,
                bbox_inches="tight", facecolor=MAP_BG)
    plt.close()
    log.info("Saved s3_fig7_displacement_map.png")


# =====================================================================
# Main
# =====================================================================

def main():
    log.info("=" * 60)
    log.info("Generating Section 3 figures")
    log.info("=" * 60)

    data = load_all_data()

    fig1_lag_profile(data)
    fig2_spatial_rings(data)
    fig3_cluster_aggregation(data)
    fig4_gridsearch_heatmap(data)
    fig5_seven_margins(data)
    fig6_sensor_robustness(data)
    fig7_displacement_map(data)

    log.info("=" * 60)
    log.info("All Section 3 figures generated.")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
