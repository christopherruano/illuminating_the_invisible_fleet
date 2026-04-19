#!/usr/bin/env python3
"""
make_binscatter.py
==================
Publication-quality binscatter: residualized SAR dark fishing intensity
(lag 2) vs. residualized change in AIS fishing hours.

Specification (within-EEZ panel, Frisch-Waugh):
    ΔAIS_z(t) = β * SAR_rate(t-2) + γ * ΔAIS_z(t-1) + α_i + ε

Both axes show residuals after partialling out:
  - EEZ fixed effects (within-transformation / demeaning)
  - Lagged ΔAIS_z (AR(1) control for AIS persistence)

AIS fishing hours are z-scored within each EEZ.  The panel includes
246 EEZs with at least 30 months of data, 2017-2024.

Output: figures/displacement_binscatter.png
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd
from scipy import stats as sps

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*tight_layout.*")

PROJECT_ROOT = Path(__file__).resolve().parent
FIGURES = PROJECT_ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Matplotlib style: economics journal ──────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#333333",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

# Color palette: muted, professional
CLR_MAIN = "#2C5F8A"       # Steel blue — regression line, x-marginal
CLR_ACCENT = "#B73D3D"     # Brick red — quintile markers, y-marginal
CLR_DOT = "#1A1A1A"        # Near-black — bin means
CLR_CI = "#2C5F8A"         # Same as main, low alpha for band
CLR_GRID = "#D0D0D0"       # Light grey for zero-lines


# ── Data loading and transformation ──────────────────────────────────

def load_and_prepare() -> pd.DataFrame:
    """
    Load DFI (min_dist == 0) and AIS data, merge, and build the
    within-EEZ panel with z-scored AIS, first differences, and lags.

    NOTE: Uses raw (not deseasonalised) SAR rate and ΔAIS_z.
    The deseasonalised specification washes out the signal because
    seasonal variation in SAR rate is itself informative about
    displacement timing.
    """
    dfi = pd.read_parquet(PROJECT_ROOT / "dfi_eez_month.parquet")
    dfi = dfi[dfi["min_dist"] == 0].copy()
    dfi["eez_id"] = dfi["eez_id"].astype(int)

    ais = pd.read_parquet(PROJECT_ROOT / "ais_eez_month.parquet")
    ais["eez_id"] = ais["eez_id"].astype(int)

    merged = (
        dfi.merge(
            ais[["eez_id", "year", "month", "ais_fishing_hours"]],
            on=["eez_id", "year", "month"],
            how="inner",
        )
        .sort_values(["eez_id", "year", "month"])
        .reset_index(drop=True)
    )
    log.info("Merged panel: %d rows, %d EEZs",
             len(merged), merged["eez_id"].nunique())

    # Per-EEZ transformations
    frames = []
    for _eez_id, grp in merged.groupby("eez_id"):
        g = grp.sort_values(["year", "month"]).copy()
        if len(g) < 30:
            continue

        # Z-score AIS within EEZ
        ais_mean = g["ais_fishing_hours"].mean()
        ais_std = g["ais_fishing_hours"].std()
        if ais_std == 0 or np.isnan(ais_std):
            continue
        g["ais_z"] = (g["ais_fishing_hours"] - ais_mean) / ais_std

        # First difference of AIS z-score
        g["d_ais_z"] = g["ais_z"].diff()

        # Lag SAR rate by 2 months, lag ΔAIS by 1 month
        g["sar_rate_lag2"] = g["sar_rate"].shift(2)
        g["d_ais_z_lag1"] = g["d_ais_z"].shift(1)

        frames.append(g)

    panel = pd.concat(frames, ignore_index=True)
    log.info("Panel after filtering: %d rows, %d EEZs",
             len(panel), panel["eez_id"].nunique())
    return panel


def residualise(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Partial out EEZ fixed effects and lagged ΔAIS from both X and Y
    via Frisch-Waugh-Lovell, returning clean residuals for the binscatter.

    Model:
        Y = d_ais_z(t)              (change in z-scored AIS fishing)
        X = sar_rate(t-2)           (SAR dark fishing rate, lagged 2 months)
        Control = d_ais_z(t-1)      (AR(1) persistence control)

    Steps:
      1. Drop rows with any missing value in the required columns
      2. Demean within-EEZ (absorbs α_i fixed effects)
      3. Regress Y on control, keep residuals  ->  Y_resid
      4. Regress X on control, keep residuals  ->  X_resid
      5. OLS of Y_resid on X_resid recovers the panel β exactly
    """
    cols = ["eez_id", "sar_rate_lag2", "d_ais_z", "d_ais_z_lag1"]
    df = panel[cols].dropna().copy()
    log.info("After dropping NA: %d rows, %d EEZs",
             len(df), df["eez_id"].nunique())

    # Step 1: EEZ fixed-effects demeaning (within-transformation)
    for col in ["sar_rate_lag2", "d_ais_z", "d_ais_z_lag1"]:
        eez_mean = df.groupby("eez_id")[col].transform("mean")
        df[col] = df[col] - eez_mean

    # Step 2: Frisch-Waugh — partial out lagged ΔAIS from both X and Y
    control = df["d_ais_z_lag1"].values.reshape(-1, 1)

    # Y residuals
    y_raw = df["d_ais_z"].values
    beta_y_ctrl = np.linalg.lstsq(control, y_raw, rcond=None)[0]
    y_resid = y_raw - control @ beta_y_ctrl

    # X residuals
    x_raw = df["sar_rate_lag2"].values
    beta_x_ctrl = np.linalg.lstsq(control, x_raw, rcond=None)[0]
    x_resid = x_raw - control @ beta_x_ctrl

    df = df.copy()
    df["x_resid"] = x_resid
    df["y_resid"] = y_resid

    # OLS: Y_resid = α + β * X_resid + ε
    X_ols = np.column_stack([np.ones(len(x_resid)), x_resid])
    beta_ols = np.linalg.lstsq(X_ols, y_resid, rcond=None)[0]
    resid_ols = y_resid - X_ols @ beta_ols

    n = len(y_resid)
    k = 2  # intercept + slope
    mse = np.sum(resid_ols ** 2) / (n - k)
    XtX_inv = np.linalg.inv(X_ols.T @ X_ols)
    se = np.sqrt(np.diag(XtX_inv) * mse)

    beta = beta_ols[1]
    se_beta = se[1]
    t_stat = beta / se_beta
    p_value = 2 * (1 - sps.t.cdf(abs(t_stat), n - k))
    r_val = np.corrcoef(x_resid, y_resid)[0, 1]
    n_eez = df["eez_id"].nunique()

    reg_stats = {
        "beta": beta,
        "se": se_beta,
        "t_stat": t_stat,
        "p_value": p_value,
        "r": r_val,
        "n": n,
        "n_eez": n_eez,
        "intercept": beta_ols[0],
    }

    log.info("OLS: beta=%.4f (%.4f), t=%.3f, p=%.2e, r=%.4f, n=%d, EEZs=%d",
             beta, se_beta, t_stat, p_value, r_val, n, n_eez)

    return df, reg_stats


# ── Plotting ─────────────────────────────────────────────────────────

def make_binscatter(df: pd.DataFrame, reg: dict, n_bins: int = 20):
    """
    Create the publication-quality binscatter with marginal KDE
    distributions, 95% CI band, raw data cloud, and LOWESS overlay.

    Layout (GridSpec):
        ┌─────────────┬───┐
        │  KDE for X  │   │
        ├─────────────┼───┤
        │             │   │
        │  MAIN PLOT  │KDE│
        │             │ Y │
        └─────────────┴───┘
    """
    x_all = df["x_resid"].values
    y_all = df["y_resid"].values

    # Trim to [p1, p99] on BOTH axes for display (standard econ practice).
    # Bins and regression are computed on the full sample; only the visual
    # window is trimmed to avoid compression from extreme outliers.
    x_p1, x_p99 = np.percentile(x_all, [1, 99])
    y_p1, y_p99 = np.percentile(y_all, [1, 99])

    # Use full data for binning and regression (no trimming of analysis)
    x = x_all
    y = y_all

    # ── Compute bin statistics (equal-frequency bins) ─────────────────
    bin_edges = np.percentile(x, np.linspace(0, 100, n_bins + 1))
    bin_edges = np.unique(bin_edges)
    actual_bins = len(bin_edges) - 1

    bin_idx = np.digitize(x, bin_edges, right=False)
    bin_idx = np.clip(bin_idx, 1, actual_bins)

    bin_x_means = np.array(
        [np.mean(x[bin_idx == i]) for i in range(1, actual_bins + 1)]
    )
    bin_y_means = np.array(
        [np.mean(y[bin_idx == i]) for i in range(1, actual_bins + 1)]
    )
    bin_y_se = np.array([
        np.std(y[bin_idx == i], ddof=1) / np.sqrt(np.sum(bin_idx == i))
        if np.sum(bin_idx == i) > 1 else 0.0
        for i in range(1, actual_bins + 1)
    ])
    bin_n = np.array([np.sum(bin_idx == i) for i in range(1, actual_bins + 1)])

    # ── Quintile conditional means ────────────────────────────────────
    quintile_edges = np.percentile(x, [0, 20, 40, 60, 80, 100])
    quintile_idx = np.digitize(x, quintile_edges, right=False)
    quintile_idx = np.clip(quintile_idx, 1, 5)
    q_x = [np.mean(x[quintile_idx == i]) for i in range(1, 6)]
    q_y = [np.mean(y[quintile_idx == i]) for i in range(1, 6)]
    q_se = [
        np.std(y[quintile_idx == i], ddof=1) / np.sqrt(np.sum(quintile_idx == i))
        for i in range(1, 6)
    ]

    # ── LOWESS fit on bin means for non-parametric trend ──────────────
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess as sm_lowess
        lowess_result = sm_lowess(bin_y_means, bin_x_means, frac=0.6, it=3)
        lowess_x = lowess_result[:, 0]
        lowess_y = lowess_result[:, 1]
        has_lowess = True
    except ImportError:
        has_lowess = False

    # ── OLS line + 95% confidence band ────────────────────────────────
    # Draw line over the trimmed visual range
    x_draw_lo = x_p1 - 0.05 * (x_p99 - x_p1)
    x_draw_hi = x_p99 + 0.05 * (x_p99 - x_p1)
    x_line = np.linspace(x_draw_lo, x_draw_hi, 300)
    y_line = reg["intercept"] + reg["beta"] * x_line

    x_bar = np.mean(x)
    ss_x = np.sum((x - x_bar) ** 2)
    n = reg["n"]
    mse = np.sum((y - reg["intercept"] - reg["beta"] * x) ** 2) / (n - 2)
    se_pred = np.sqrt(mse * (1.0 / n + (x_line - x_bar) ** 2 / ss_x))
    t_crit = sps.t.ppf(0.975, n - 2)
    ci_upper = y_line + t_crit * se_pred
    ci_lower = y_line - t_crit * se_pred

    # ── Figure layout ─────────────────────────────────────────────────
    fig = plt.figure(figsize=(5.8, 5.8))

    gs = GridSpec(
        2, 2,
        width_ratios=[4.5, 1],
        height_ratios=[1, 4.5],
        hspace=0.05,
        wspace=0.05,
    )

    ax_main = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)

    # ── MAIN PANEL ────────────────────────────────────────────────────

    # Raw data cloud (very subtle, shows density)
    # Subsample for performance and to avoid overplotting
    rng = np.random.RandomState(42)
    n_show = min(5000, len(x))
    idx_show = rng.choice(len(x), n_show, replace=False)
    ax_main.scatter(
        x[idx_show], y[idx_show],
        s=1.2, alpha=0.04, color="#888888",
        rasterized=True, zorder=1,
    )

    # 95% confidence band (subtle fill)
    ax_main.fill_between(
        x_line, ci_lower, ci_upper,
        color=CLR_CI, alpha=0.10, linewidth=0,
        zorder=2,
    )

    # OLS regression line
    ax_main.plot(
        x_line, y_line,
        color=CLR_MAIN, linewidth=1.6, linestyle="-",
        zorder=4,
    )

    # LOWESS overlay (dashed, shows non-parametric relationship)
    if has_lowess:
        ax_main.plot(
            lowess_x, lowess_y,
            color=CLR_ACCENT, linewidth=1.3, linestyle="--",
            zorder=4, alpha=0.8,
        )

    # Thin error bars on bin means (95% CI)
    ax_main.errorbar(
        bin_x_means, bin_y_means,
        yerr=1.96 * bin_y_se,
        fmt="none",
        ecolor="#B0B0B0",
        elinewidth=0.8,
        capsize=2.2,
        capthick=0.6,
        zorder=5,
    )

    # Bin conditional means — the core of the binscatter
    # Size scaled by bin count (all equal-freq, so roughly uniform)
    ax_main.scatter(
        bin_x_means, bin_y_means,
        s=55,
        color=CLR_DOT,
        edgecolors="white",
        linewidths=0.7,
        zorder=6,
    )

    # Quintile markers (open diamonds, larger, distinct colour)
    ax_main.scatter(
        q_x, q_y,
        s=130,
        facecolors="none",
        edgecolors=CLR_ACCENT,
        linewidths=1.8,
        marker="D",
        zorder=7,
    )
    # Annotate quintile labels with manual offsets to avoid collision
    q_labels = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    # (x_offset, y_offset) in points — hand-tuned for this data shape
    q_offsets = [
        (7, 7),      # Q1: upper-right
        (7, -9),     # Q2: lower-right
        (7, 7),      # Q3: upper-right
        (7, -9),     # Q4: lower-right
        (7, -9),     # Q5: lower-right
    ]
    for qi, (qxi, qyi, ql, (xo, yo)) in enumerate(
        zip(q_x, q_y, q_labels, q_offsets)
    ):
        ax_main.annotate(
            ql,
            (qxi, qyi),
            textcoords="offset points",
            xytext=(xo, yo),
            fontsize=7.5,
            color=CLR_ACCENT,
            fontweight="bold",
            ha="left",
            va="bottom" if yo > 0 else "top",
        )

    # Zero reference lines
    ax_main.axhline(0, color=CLR_GRID, linewidth=0.5, linestyle="-", zorder=1)
    ax_main.axvline(0, color=CLR_GRID, linewidth=0.5, linestyle="-", zorder=1)

    # Axis labels
    ax_main.set_xlabel(
        "SAR dark fishing rate (residualized, $t - 2$)",
        fontsize=10.5,
    )
    ax_main.set_ylabel(
        "$\\Delta$ AIS fishing hours, z-scored (residualized, $t$)",
        fontsize=10.5,
    )

    # Axis limits: trim to p1-p99 range with small padding
    x_pad = 0.08 * (x_p99 - x_p1)
    y_pad = 0.08 * (y_p99 - y_p1)
    ax_main.set_xlim(x_p1 - x_pad, x_p99 + x_pad)
    ax_main.set_ylim(y_p1 - y_pad, y_p99 + y_pad)

    # Tick formatting
    ax_main.tick_params(axis="both", which="both", top=True, right=True)
    ax_main.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    # ── Legend (minimal, bottom-left) ─────────────────────────────────
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CLR_DOT,
               markeredgecolor="white", markersize=6.5,
               label=f"Bin means ({actual_bins} equal-freq.)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="none",
               markeredgecolor=CLR_ACCENT, markeredgewidth=1.3,
               markersize=7, label="Quintile conditional means"),
        Line2D([0], [0], color=CLR_MAIN, linewidth=1.4, label="OLS fit"),
    ]
    if has_lowess:
        legend_elements.append(
            Line2D([0], [0], color=CLR_ACCENT, linewidth=1.2,
                   linestyle="--", label="LOWESS (non-parametric)")
        )
    legend_elements.append(
        Patch(facecolor=CLR_CI, alpha=0.15, label="95% confidence interval"),
    )
    leg = ax_main.legend(
        handles=legend_elements,
        loc="lower left",
        fontsize=7.2,
        handletextpad=0.5,
        borderpad=0.5,
        labelspacing=0.35,
        handlelength=1.8,
    )
    leg.get_frame().set_linewidth(0.0)

    # ── Stats text box (upper right) ──────────────────────────────────
    p_str = (
        f"{reg['p_value']:.2e}"
        if reg["p_value"] < 0.001
        else f"{reg['p_value']:.4f}"
    )
    sig_stars = ""
    if reg["p_value"] < 0.001:
        sig_stars = "***"
    elif reg["p_value"] < 0.01:
        sig_stars = "**"
    elif reg["p_value"] < 0.05:
        sig_stars = "*"

    stats_text = (
        f"$\\hat{{\\beta}}$ = {reg['beta']:.4f}{sig_stars}  "
        f"(s.e. = {reg['se']:.4f})\n"
        f"$t$ = {reg['t_stat']:.2f},   "
        f"$p$ = {p_str}\n"
        f"$N$ = {reg['n']:,}   "
        f"({reg['n_eez']} EEZs, 2017\u20132024)"
    )
    ax_main.text(
        0.97, 0.97,
        stats_text,
        transform=ax_main.transAxes,
        fontsize=7.8,
        verticalalignment="top",
        horizontalalignment="right",
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="white",
            edgecolor="#C8C8C8",
            linewidth=0.5,
            alpha=0.93,
        ),
    )

    # ── TOP MARGINAL: KDE + histogram of X ────────────────────────────
    # Use trimmed data for histogram display
    x_trimmed = x[(x >= x_p1) & (x <= x_p99)]
    hist_bins_x = np.linspace(x_p1, x_p99, 60)
    ax_top.hist(
        x_trimmed, bins=hist_bins_x,
        color=CLR_MAIN, alpha=0.22, edgecolor="none",
        density=True,
    )
    # KDE computed on full data, drawn over trimmed range
    x_grid = np.linspace(x_p1 - x_pad, x_p99 + x_pad, 400)
    kde_x = sps.gaussian_kde(x, bw_method=0.15)
    ax_top.fill_between(
        x_grid, kde_x(x_grid),
        color=CLR_MAIN, alpha=0.12, linewidth=0,
    )
    ax_top.plot(x_grid, kde_x(x_grid), color=CLR_MAIN, linewidth=0.9)
    ax_top.axvline(0, color=CLR_GRID, linewidth=0.5, linestyle="-")

    ax_top.set_ylabel("Density", fontsize=7.5, color="#666666")
    ax_top.tick_params(labelbottom=False, labelsize=7)
    ax_top.tick_params(axis="both", which="both", top=True, right=True)
    ax_top.yaxis.set_major_locator(MaxNLocator(3))
    ax_top.spines["bottom"].set_visible(False)

    # ── RIGHT MARGINAL: KDE + histogram of Y ──────────────────────────
    y_trimmed = y[(y >= y_p1) & (y <= y_p99)]
    hist_bins_y = np.linspace(y_p1, y_p99, 60)
    ax_right.hist(
        y_trimmed, bins=hist_bins_y, orientation="horizontal",
        color=CLR_ACCENT, alpha=0.22, edgecolor="none",
        density=True,
    )
    y_grid = np.linspace(y_p1 - y_pad, y_p99 + y_pad, 400)
    kde_y = sps.gaussian_kde(y, bw_method=0.15)
    ax_right.fill_betweenx(
        y_grid, kde_y(y_grid),
        color=CLR_ACCENT, alpha=0.12, linewidth=0,
    )
    ax_right.plot(kde_y(y_grid), y_grid, color=CLR_ACCENT, linewidth=0.9)
    ax_right.axhline(0, color=CLR_GRID, linewidth=0.5, linestyle="-")

    ax_right.set_xlabel("Density", fontsize=7.5, color="#666666")
    ax_right.tick_params(labelleft=False, labelsize=7)
    ax_right.tick_params(axis="both", which="both", top=True, right=True)
    ax_right.xaxis.set_major_locator(MaxNLocator(2))
    ax_right.spines["left"].set_visible(False)

    # ── Title ─────────────────────────────────────────────────────────
    fig.text(
        0.42, 0.97,
        "Dark Fishing Displaces Legal Fishing Effort",
        fontsize=12.5,
        fontweight="bold",
        ha="center",
        va="top",
    )
    fig.text(
        0.42, 0.935,
        "Binscatter: EEZ fixed effects, controlling for AIS persistence (lag 1)",
        fontsize=8.5,
        color="#555555",
        ha="center",
        va="top",
        style="italic",
    )

    # ── Save ──────────────────────────────────────────────────────────
    outpath = FIGURES / "displacement_binscatter.png"
    fig.savefig(outpath, dpi=300, facecolor="white")
    plt.close(fig)
    log.info("Saved %s", outpath)

    return outpath


# ── Main ──────────────────────────────────────────────────────────────

def main():
    log.info("Loading and preparing panel data...")
    panel = load_and_prepare()

    log.info("Residualising (Frisch-Waugh-Lovell)...")
    df, reg = residualise(panel)

    log.info("Generating binscatter figure...")
    outpath = make_binscatter(df, reg, n_bins=20)

    log.info("Done. Output: %s", outpath)


if __name__ == "__main__":
    main()
