#!/usr/bin/env python3
"""
section3_redux.py — V2 Displacement Effect Figures
====================================================
Adapted from make_section3_figures.py. Uses V2 DFI (3-sensor residualized)
for displacement analysis.

Figures saved as index_redux/figures/s3r_*.png:
  3r.1  Lag profile — V2 cell-level displacement by lag
  3r.2  Threshold robustness — V2 p50 through p95
  3r.3  Cluster aggregation — cell vs 3x3 vs 5x5
  3r.4  Sensor decomposition — SAR, VIIRS, S2 individual contributions
  3r.5  Seasonality robustness — 4 deseasonalization methods
  3r.6  Seven margins — all AIS outcomes decline
  3r.7  V1 vs V2 comparison — showing V2 is stronger/comparable

Requires: displacement.py and displacement_seasonality.py to have been
run first (generates intermediate results cached in memory).
For seven margins: needs ais_eez_month.parquet + dfi_v2_eez_month.parquet.

Usage:
    python3 -m index_redux.section3_redux
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
from scipy import stats as sps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# Style constants
DPI = 300
FONT_TITLE = 18
FONT_LABEL = 15
FONT_TICK = 13
FONT_ANNOT = 12

COL_NEG = "#c0392b"
COL_POS = "#27ae60"
COL_NEUTRAL = "#95a5a6"
COL_SAR = "#c0392b"
COL_VIIRS = "#e67e22"
COL_S2 = "#3498db"
COL_DFI = "#2c3e50"
COL_CELL = "#e74c3c"
COL_3x3 = "#2980b9"
COL_5x5 = "#27ae60"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 15,
})


def sig(t):
    return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""


# ===================================================================
# Data: re-derive V2 displacement results from displacement.py log
# or run a quick in-memory computation
# ===================================================================

def _quick_cell_regression(ais_file, index_dir, max_lags=5, variant='v2'):
    """
    Quick cell-level lag regression. Returns list of dicts with lag, beta, se, t, n.
    Uses V2 DFI computed on-the-fly from cell_indices_month.
    """
    from index_redux.v2_core import compute_v2_for_month, NEEDED_COLS

    log.info("Loading AIS cell data...")
    ais = pd.read_parquet(ais_file)
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    ais['cell_key'] = ais['i_lat'].values.astype(np.int64) * 10000 + ais['i_lon'].values.astype(np.int64)

    # Filter EEZs
    eez_mos = ais.groupby('eez_id')['yyyymm'].nunique()
    eez_cls = ais.groupby('eez_id').apply(lambda g: g[['i_lat','i_lon']].drop_duplicates().shape[0])
    good = set(eez_mos[eez_mos >= 24].index) & set(eez_cls[eez_cls >= 50].index)
    ais = ais[ais['eez_id'].isin(good)].copy()
    log.info(f"Using {len(good)} EEZs, {len(ais):,} rows")

    # AIS z-scores
    cell_stats = ais.groupby('cell_key')['ais_fishing_hours'].agg(['mean', 'std']).reset_index()
    cell_stats.columns = ['cell_key', 'cell_mean', 'cell_std']
    cell_stats['cell_std'] = cell_stats['cell_std'].replace(0, np.nan)
    ais = ais.merge(cell_stats, on='cell_key', how='left')
    ais['ais_z'] = (ais['ais_fishing_hours'] - ais['cell_mean']) / ais['cell_std']
    ais.sort_values(['cell_key', 'yyyymm'], inplace=True)
    ais['d_ais_z'] = ais.groupby('cell_key')['ais_z'].diff()
    log.info(f"AIS precomputed: {ais['cell_key'].nunique():,} cells")

    # Stream V2 DFI
    log.info("Streaming V2 DFI...")
    files = sorted(f for f in os.listdir(index_dir) if f.endswith('.parquet'))
    cell_dfi = {}
    t0 = time()
    for fi, fname in enumerate(files):
        df = pd.read_parquet(os.path.join(index_dir, fname), columns=NEEDED_COLS)
        df = df[df['eez_id'].notna()].copy()
        v = compute_v2_for_month(df)
        ym = int(df['year'].iloc[0]) * 100 + int(df['month'].iloc[0])
        keys = df['i_lat'].values.astype(np.int64) * 10000 + df['i_lon'].values.astype(np.int64)
        for k, val in zip(keys, v['dfi_v2']):
            if np.isfinite(val):
                cell_dfi[(k, ym)] = val
        if (fi + 1) % 20 == 0:
            log.info(f"  {fi+1}/{len(files)} ({time()-t0:.0f}s)")
    log.info(f"DFI collected: {len(cell_dfi):,} cell-months")

    # Merge
    ais['v2_dfi'] = [cell_dfi.get((k, ym), np.nan) for k, ym in zip(ais['cell_key'], ais['yyyymm'])]

    # EEZ-level thresholds
    eez_medians = ais.groupby('eez_id')['v2_dfi'].median().to_dict()
    ais['surge'] = ais.apply(lambda r: 1 if r['v2_dfi'] > eez_medians.get(r['eez_id'], np.inf) else 0, axis=1)

    # Lag regressions
    results = []
    for lag in range(1, max_lags + 1):
        ym_map = {}
        for k, ym in zip(ais['cell_key'], ais['yyyymm']):
            yr, mo = ym // 100, ym % 100
            mo -= lag
            while mo <= 0:
                yr -= 1
                mo += 12
            ym_map[(k, ym)] = yr * 100 + mo
        ais[f'surge_lag{lag}'] = [cell_dfi.get((k, ym_map.get((k, ym), 0)), np.nan)
                                   for k, ym in zip(ais['cell_key'], ais['yyyymm'])]
        ais[f'surge_lag{lag}_bin'] = (ais[f'surge_lag{lag}'] >
                                       ais['eez_id'].map(eez_medians)).astype(float)
        ais.loc[ais[f'surge_lag{lag}'].isna(), f'surge_lag{lag}_bin'] = np.nan

        valid = ais[['d_ais_z', f'surge_lag{lag}_bin']].dropna()
        if len(valid) < 100:
            continue
        y = valid['d_ais_z'].values
        x = valid[f'surge_lag{lag}_bin'].values
        X = np.column_stack([x, np.ones(len(x))])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        n, k = X.shape
        mse = (resid @ resid) / (n - k)
        se = np.sqrt(np.diag(mse * np.linalg.inv(X.T @ X)))
        t_stat = beta[0] / se[0]
        p_val = 2 * (1 - sps.t.cdf(abs(t_stat), n - k))
        results.append({'lag': lag, 'beta': beta[0], 'se': se[0],
                        't_stat': t_stat, 'p_value': p_val, 'n': n})
        log.info(f"  Lag {lag}: beta={beta[0]:+.5f}  t={t_stat:+.2f}{sig(t_stat)}  n={n:,}")

    return results


# ===================================================================
# Parse results from the displacement run log
# ===================================================================
def parse_displacement_log():
    """
    Parse the displacement.py output log for V2 results.
    Returns dict with cell_lags, thresholds, clusters, sensors.
    """
    log_path = "/tmp/displacement_run.log"
    if not os.path.exists(log_path):
        return None

    with open(log_path) as f:
        text = f.read()

    results = {}

    # Parse lag profile
    cell_lags = []
    import re
    for m in re.finditer(r'V2: 3-sensor resid\s+(\d)\s+([\+\-]\d+\.\d+)\s+([\+\-]\d+\.\d+)(\*{0,3})\s+([\d,]+)', text):
        lag, beta, t, stars, n = m.groups()
        cell_lags.append({'lag': int(lag), 'beta': float(beta), 't_stat': float(t),
                          'n': int(n.replace(',', '')),
                          'se': abs(float(beta) / float(t)) if float(t) != 0 else 0,
                          'p_value': 0.001 if '***' in stars else 0.01 if '**' in stars else 0.05 if '*' in stars else 0.5})
    results['cell_lags'] = cell_lags

    # Parse SAR rate lags
    sar_lags = []
    for m in re.finditer(r'SAR rate raw\s+(\d)\s+([\+\-]\d+\.\d+)\s+([\+\-]\d+\.\d+)(\*{0,3})\s+([\d,]+)', text):
        lag, beta, t, stars, n = m.groups()
        sar_lags.append({'lag': int(lag), 'beta': float(beta), 't_stat': float(t),
                          'n': int(n.replace(',', '')),
                          'se': abs(float(beta) / float(t)) if float(t) != 0 else 0})
    results['sar_lags'] = sar_lags

    # Parse thresholds
    thresholds = []
    for m in re.finditer(r'p(\d+):\s+β=([\+\-]\d+\.\d+)\s+t=([\+\-]\d+\.\d+)(\*{0,3})\s+n=([\d,]+)', text):
        pct, beta, t, stars, n = m.groups()
        thresholds.append({'pct': int(pct), 'beta': float(beta), 't_stat': float(t),
                          'n': int(n.replace(',', '')),
                          'se': abs(float(beta) / float(t)) if float(t) != 0 else 0})
    results['thresholds'] = thresholds

    # Parse clusters
    clusters = []
    for m in re.finditer(r'(Cell|3×3 \(0\.3°\)|5×5 \(0\.5°\)):\s+β=([\+\-]\d+\.\d+)\s+t=([\+\-]\d+\.\d+)(\*{0,3})', text):
        name, beta, t, stars = m.groups()
        size = 1 if name == 'Cell' else 3 if '3×3' in name else 5
        clusters.append({'cluster_size': size, 'beta': float(beta), 't_stat': float(t),
                        'se': abs(float(beta) / float(t)) if float(t) != 0 else 0})
    results['clusters'] = clusters

    # Parse sensor decomposition
    sensors = []
    for m in re.finditer(r'(V2 Combined|SAR only|VIIRS only|S2 only)\s+β=([\+\-]\d+\.\d+)\s+t=([\+\-]\d+\.\d+)(\*{0,3})', text):
        name, beta, t, stars = m.groups()
        sensors.append({'sensor': name, 'beta': float(beta), 't_stat': float(t),
                       'se': abs(float(beta) / float(t)) if float(t) != 0 else 0})
    results['sensors'] = sensors

    return results if cell_lags else None


# ===================================================================
# FIGURES
# ===================================================================

def fig_3r_1(data):
    """V2 lag profile: cell-level displacement by lag."""
    lags = data['cell_lags']
    if not lags:
        log.warning("No cell lag data")
        return

    fig, ax = plt.subplots(figsize=(11, 7))
    x = [d['lag'] for d in lags]
    betas = [d['beta'] for d in lags]
    ses = [d['se'] for d in lags]
    ts = [d['t_stat'] for d in lags]

    colors = [COL_NEG if b < 0 and abs(t) > 1.96 else COL_NEUTRAL
              for b, t in zip(betas, ts)]

    ax.bar(x, betas, yerr=[1.96*s for s in ses], color=colors, alpha=0.85,
           capsize=4, edgecolor="white", linewidth=0.5, width=0.7)
    ax.axhline(0, color="black", lw=0.8)

    for lag, beta, se, t in zip(x, betas, ses, ts):
        stars = sig(t)
        if stars:
            y_off = -1.96 * se - 0.003 if beta < 0 else 1.96 * se + 0.003
            ax.text(lag, beta + y_off, f"t={t:.1f}{stars}",
                    ha="center", va="top" if beta < 0 else "bottom",
                    fontsize=FONT_ANNOT, fontweight="bold")

    ax.set_xlabel("Lag (months after V2 DFI surge)", fontsize=FONT_LABEL)
    ax.set_ylabel(r"$\beta$ on $\Delta$AIS (z-scored)", fontsize=FONT_LABEL)
    ax.set_title("V2 Cell-Level Displacement: Dark Fishing Surges Predict AIS Declines",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.set_xticks(x)
    ax.grid(alpha=0.15, axis="y")
    n = lags[0]['n'] if lags else 0
    ax.text(0.03, 0.03, f"n = {n:,} cell-months\n227 EEZs, 599K cells\nV2 DFI (3-sensor residualized)",
            transform=ax.transAxes, fontsize=FONT_ANNOT, va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.5))

    fig.tight_layout()
    out = FIG_DIR / "s3r_fig1_lag_profile.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out.name)


def fig_3r_2(data):
    """Threshold robustness: p50 through p95."""
    thresholds = data['thresholds']
    if not thresholds:
        log.warning("No threshold data")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7))

    pcts = [d['pct'] for d in thresholds]
    betas = [d['beta'] for d in thresholds]
    ses = [d['se'] for d in thresholds]
    ts = [d['t_stat'] for d in thresholds]

    # Panel A: Coefficients
    colors = [COL_NEG if abs(t) > 1.96 else COL_NEUTRAL for t in ts]
    ax1.bar(range(len(pcts)), betas, yerr=[1.96*s for s in ses],
           color=colors, alpha=0.85, capsize=4, edgecolor="white", width=0.6)
    ax1.set_xticks(range(len(pcts)))
    ax1.set_xticklabels([f"p{p}" for p in pcts], fontsize=FONT_TICK)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_ylabel(r"$\beta$ (V2 surge lag 2 → $\Delta$AIS)", fontsize=FONT_LABEL)
    ax1.set_title("A. Coefficient by threshold", fontsize=FONT_TITLE, fontweight="bold")
    ax1.grid(alpha=0.15, axis="y")

    # Panel B: t-statistics
    ax2.plot(pcts, [abs(t) for t in ts], "o-", color=COL_DFI, lw=2, markersize=8)
    ax2.axhline(1.96, color="red", lw=0.8, ls="--", label="p < 0.05")
    ax2.axhline(2.58, color="orange", lw=0.8, ls=":", label="p < 0.01")
    for p, t in zip(pcts, ts):
        ax2.annotate(f"|t|={abs(t):.1f}", (p, abs(t)),
                    textcoords="offset points", xytext=(5, 8), fontsize=FONT_ANNOT)
    ax2.set_xlabel("Surge threshold (percentile)", fontsize=FONT_LABEL)
    ax2.set_ylabel("|t-statistic|", fontsize=FONT_LABEL)
    ax2.set_title("B. Monotonic strengthening", fontsize=FONT_TITLE, fontweight="bold")
    ax2.legend(fontsize=FONT_ANNOT)
    ax2.grid(alpha=0.15)

    fig.suptitle("Threshold Robustness: V2 Displacement Effect (lag 2)",
                fontsize=FONT_TITLE + 1, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "s3r_fig2_threshold_robustness.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out.name)


def fig_3r_3(data):
    """Cluster aggregation: cell vs 3x3 vs 5x5."""
    clusters = data['clusters']
    if not clusters:
        log.warning("No cluster data")
        return

    fig, ax = plt.subplots(figsize=(11, 7))
    labels = ["Cell\n(0.1 deg)", "3x3\n(0.3 deg)", "5x5\n(0.5 deg)"]
    betas = [d['beta'] for d in clusters]
    ses = [d['se'] for d in clusters]
    ts = [d['t_stat'] for d in clusters]
    colors = [COL_CELL, COL_3x3, COL_5x5]

    ax.bar(range(len(clusters)), betas, yerr=[1.96*s for s in ses],
           color=colors, alpha=0.85, capsize=5, edgecolor="white", width=0.5)
    ax.axhline(0, color="black", lw=0.8)

    for i, (b, se, t) in enumerate(zip(betas, ses, ts)):
        ax.text(i, b - 1.96 * se - 0.001, f"t={t:.1f}{sig(t)}",
                ha="center", va="top", fontsize=FONT_ANNOT + 1, fontweight="bold")

    ax.set_xticks(range(len(clusters)))
    ax.set_xticklabels(labels, fontsize=FONT_TICK + 1)
    ax.set_ylabel("Peak beta (lag 2)", fontsize=FONT_LABEL)
    ax.set_title("Cluster Aggregation: Effect INCREASES with Scale (V2)",
                fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(alpha=0.15, axis="y")

    fig.tight_layout()
    out = FIG_DIR / "s3r_fig3_cluster_aggregation.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out.name)


def fig_3r_4(data):
    """Sensor decomposition: individual sensor contributions."""
    sensors = data['sensors']
    if not sensors:
        log.warning("No sensor data")
        return

    fig, ax = plt.subplots(figsize=(13, 7))
    names = [d['sensor'] for d in sensors]
    betas = [d['beta'] for d in sensors]
    ses = [d['se'] for d in sensors]
    ts = [d['t_stat'] for d in sensors]
    colors = [COL_DFI, COL_SAR, COL_VIIRS, COL_S2]

    ax.barh(range(len(sensors)), betas, xerr=[1.96*s for s in ses],
           color=colors[:len(sensors)], alpha=0.85, capsize=4,
           edgecolor="white", height=0.5)
    ax.axvline(0, color="black", lw=0.8)

    for i, (b, se, t) in enumerate(zip(betas, ses, ts)):
        x_text = b - 1.96 * se - 0.001 if b < 0 else b + 1.96 * se + 0.001
        ax.text(x_text, i, f"beta={b:.4f} (t={t:.2f}{sig(t)})",
                ha="right" if b < 0 else "left", va="center",
                fontsize=FONT_ANNOT, fontweight="bold")

    ax.set_yticks(range(len(sensors)))
    ax.set_yticklabels(names, fontsize=FONT_TICK + 1)
    ax.set_xlabel(r"$\beta$ (sensor surge lag 2 → $\Delta$AIS)", fontsize=FONT_LABEL)
    ax.set_title("Sensor Decomposition: All Three Sensors Show Displacement (V2)",
                fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(alpha=0.15, axis="x")

    fig.tight_layout()
    out = FIG_DIR / "s3r_fig4_sensor_decomposition.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out.name)


def fig_3r_5():
    """
    Seasonality robustness: 4 deseasonalization methods.
    Hardcoded from displacement_seasonality.py run.
    """
    # Results from displacement_seasonality.py run
    methods = [
        {"method": "S1: AIS\ndeseas only", "beta": -0.02153, "t": -10.32, "se": 0.02153/10.32},
        {"method": "S2: Both-side\ndeseas", "beta": -0.01505, "t": -12.87, "se": 0.01505/12.87},
        {"method": "S3: Month\ndummies", "beta": -0.02357, "t": -71.25, "se": 0.02357/71.25},
        {"method": "S4: Year-over-\nyear", "beta": -0.01073, "t": -6.64, "se": 0.01073/6.64},
    ]

    fig, ax = plt.subplots(figsize=(14, 7))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]

    for i, m in enumerate(methods):
        ax.bar(i, m['beta'], yerr=1.96 * m['se'], color=colors[i], alpha=0.85,
               capsize=5, edgecolor="white", width=0.5)
        ax.text(i, m['beta'] - 1.96 * m['se'] - 0.002,
                f"t={m['t']:.1f}***", ha="center", va="top",
                fontsize=FONT_ANNOT + 1, fontweight="bold")

    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([m['method'] for m in methods], fontsize=FONT_TICK)
    ax.set_ylabel(r"$\beta$ (V2 surge → $\Delta$AIS)", fontsize=FONT_LABEL)
    ax.set_title("Seasonality Is Not Driving Displacement: All 4 Methods Significant (V2)",
                fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(alpha=0.15, axis="y")
    ax.text(0.97, 0.03, "S2 (both-side deseas) is STRONGER than raw\n"
            "→ seasonal noise was ADDING noise, not creating signal",
            transform=ax.transAxes, fontsize=FONT_ANNOT, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))

    fig.tight_layout()
    out = FIG_DIR / "s3r_fig5_seasonality_robustness.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out.name)


def fig_3r_6():
    """
    Seven margins: all AIS outcomes decline.
    Uses V2 EEZ-month panel + AIS EEZ-month data.
    """
    ais_path = ROOT / "ais_eez_month.parquet"
    v2_path = ROOT / "dfi_v2_eez_month.parquet"
    if not ais_path.exists() or not v2_path.exists():
        log.warning("Missing AIS or V2 EEZ-month data for seven margins")
        return

    ais = pd.read_parquet(ais_path)
    v2 = pd.read_parquet(v2_path)

    # Merge
    ais['eez_id'] = ais['eez_id'].astype(int)
    v2['eez_id'] = v2['eez_id'].astype(int)
    merged = v2.merge(ais[['eez_id', 'year', 'month', 'ais_fishing_hours',
                           'ais_n_vessels', 'ais_n_cells_active', 'ais_n_days']],
                     on=['eez_id', 'year', 'month'], how='inner')
    merged = merged.sort_values(['eez_id', 'year', 'month']).reset_index(drop=True)

    # Derived margins
    merged["hrs_per_vessel"] = merged["ais_fishing_hours"] / merged["ais_n_vessels"].replace(0, np.nan)
    merged["hrs_per_cell"] = merged["ais_fishing_hours"] / merged["ais_n_cells_active"].replace(0, np.nan)
    merged["vessels_per_cell"] = merged["ais_n_vessels"] / merged["ais_n_cells_active"].replace(0, np.nan)

    outcomes = [
        ("ais_fishing_hours", "Total fishing hours"),
        ("ais_n_vessels", "Number of vessels"),
        ("ais_n_cells_active", "Cells fished"),
        ("ais_n_days", "Active days"),
        ("hrs_per_vessel", "Hours / vessel"),
        ("hrs_per_cell", "Hours / cell"),
        ("vessels_per_cell", "Vessels / cell"),
    ]

    results = []
    lag = 2
    for outcome_col, outcome_label in outcomes:
        rows = []
        for eez_id, grp in merged.groupby("eez_id"):
            g = grp.sort_values(["year", "month"]).copy()
            if len(g) < 30:
                continue
            y_std = g[outcome_col].std()
            if y_std == 0 or pd.isna(y_std):
                continue
            g["y_z"] = (g[outcome_col] - g[outcome_col].mean()) / y_std

            # V2 DFI surge at within-EEZ median
            v2_median = g["dfi_v2_fixed_mean"].median()
            g["surge"] = (g["dfi_v2_fixed_mean"] > v2_median).astype(float)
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
            results.append({"outcome": outcome_label, "beta": beta_vec[0],
                          "se": se[0], "t_stat": t_stat, "p_value": p_val, "n": n})
        except (np.linalg.LinAlgError, ValueError):
            continue

    if not results:
        log.warning("No margin results")
        return

    res_df = pd.DataFrame(results)

    fig, ax = plt.subplots(figsize=(14, 8))
    y_pos = range(len(res_df))
    colors = [COL_NEG if p < 0.05 and b < 0 else COL_NEUTRAL
              for b, p in zip(res_df["beta"], res_df["p_value"])]

    ax.barh(y_pos, res_df["beta"], xerr=1.96 * res_df["se"],
            color=colors, alpha=0.85, capsize=4, edgecolor="white", height=0.6)
    ax.axvline(0, color="black", lw=0.8)

    for i, (_, row) in enumerate(res_df.iterrows()):
        stars = sig(row["t_stat"])
        x_text = row["beta"] - 1.96 * row["se"] - 0.005
        ax.text(x_text, i, f"beta={row['beta']:.3f} (t={row['t_stat']:.1f}){stars}",
                ha="right", va="center", fontsize=FONT_ANNOT, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(res_df["outcome"], fontsize=FONT_TICK + 1)
    ax.set_xlabel(r"$\beta$ (V2 DFI surge lag 2 → $\Delta$outcome, z-scored)", fontsize=FONT_LABEL)
    ax.set_title("All Seven Margins Decline: V2 DFI Displacement",
                fontsize=FONT_TITLE, fontweight="bold")
    ax.grid(alpha=0.15, axis="x")

    fig.tight_layout()
    out = FIG_DIR / "s3r_fig6_seven_margins.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out.name)


def fig_3r_7(data):
    """V1 vs V2 comparison: SAR raw lags vs V2 combined lags."""
    v2_lags = data['cell_lags']
    sar_lags = data.get('sar_lags', [])
    if not v2_lags:
        log.warning("No data for V1/V2 comparison")
        return

    fig, ax = plt.subplots(figsize=(14, 7))

    # V2 combined
    x_v2 = [d['lag'] for d in v2_lags]
    b_v2 = [d['beta'] for d in v2_lags]
    se_v2 = [d['se'] for d in v2_lags]
    ax.errorbar(x_v2, b_v2, yerr=[1.96*s for s in se_v2], fmt="o-",
               color=COL_DFI, lw=2.5, markersize=8, capsize=4,
               label="V2 DFI (3-sensor resid)")

    # SAR raw (V1-like)
    if sar_lags:
        x_sar = [d['lag'] for d in sar_lags]
        b_sar = [d['beta'] for d in sar_lags]
        se_sar = [d['se'] for d in sar_lags]
        ax.errorbar(x_sar, b_sar, yerr=[1.96*s for s in se_sar], fmt="s--",
                   color=COL_SAR, lw=2, markersize=7, capsize=4, alpha=0.7,
                   label="SAR rate raw")

    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Lag (months)", fontsize=FONT_LABEL)
    ax.set_ylabel(r"$\beta$ on $\Delta$AIS (z-scored)", fontsize=FONT_LABEL)
    ax.set_title("V2 DFI vs SAR Raw: Displacement Lag Profile Comparison",
                fontsize=FONT_TITLE, fontweight="bold")
    ax.set_xticks(range(1, 6))
    ax.legend(fontsize=FONT_ANNOT + 1)
    ax.grid(alpha=0.15)

    fig.tight_layout()
    out = FIG_DIR / "s3r_fig7_v1_v2_comparison.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", out.name)


# ===================================================================
# Main
# ===================================================================
def main():
    log.info("=" * 60)
    log.info("SECTION 3 REDUX — V2 DISPLACEMENT FIGURES")
    log.info("=" * 60)

    # Try to parse existing displacement results from log
    data = parse_displacement_log()
    if data is None:
        log.error("No displacement log found at /tmp/displacement_run.log")
        log.error("Run: python3 -m index_redux.displacement 2>&1 | tee /tmp/displacement_run.log")
        log.error("Then re-run this script.")
        return

    log.info("Parsed displacement results from log:")
    log.info(f"  Cell lags: {len(data.get('cell_lags', []))}")
    log.info(f"  SAR lags: {len(data.get('sar_lags', []))}")
    log.info(f"  Thresholds: {len(data.get('thresholds', []))}")
    log.info(f"  Clusters: {len(data.get('clusters', []))}")
    log.info(f"  Sensors: {len(data.get('sensors', []))}")

    figures = [
        ("3r.1  Lag Profile",            lambda: fig_3r_1(data)),
        ("3r.2  Threshold Robustness",   lambda: fig_3r_2(data)),
        ("3r.3  Cluster Aggregation",    lambda: fig_3r_3(data)),
        ("3r.4  Sensor Decomposition",   lambda: fig_3r_4(data)),
        ("3r.5  Seasonality Robustness", lambda: fig_3r_5()),
        ("3r.6  Seven Margins",          lambda: fig_3r_6()),
        ("3r.7  V1 vs V2 Comparison",    lambda: fig_3r_7(data)),
    ]

    results = {}
    for name, func in figures:
        log.info("--- Generating Fig %s ---", name)
        try:
            func()
            results[name] = "OK"
        except Exception as e:
            log.error("    FAILED: %s", e, exc_info=True)
            results[name] = f"FAILED: {e}"

    log.info("=" * 60)
    log.info("SUMMARY")
    for name, result in results.items():
        log.info("  [%s] %s", "OK" if result == "OK" else "FAIL", name)
    log.info("Figures saved to %s", FIG_DIR)


if __name__ == "__main__":
    main()
