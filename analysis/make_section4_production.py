#!/usr/bin/env python3
"""
Production Section 4 figures — full 217-EEZ sample at p90 threshold.

Generates:
  1. within_eez_distance_decay.png  — Distance decay with CHL overlay
  2. within_eez_lag_evolution.png    — Temporal evolution by distance bin
  3. destination_quality_profile.png — CHL targeting + revealed preference

All figures use the EXACT graphing style of the benchmark originals.
"""
import os, gc, warnings
from time import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "analysis", "output", "cell_panel_v2_cache.npz")
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

HORIZONS = [-2, -1, 0, 1, 2, 3]
MIN_SURGE_MONTHS = 8  # "repeatedly targeted" threshold for CHL figure

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return "***" if abs(t)>3.29 else "**" if abs(t)>2.58 else "*" if abs(t)>1.96 else ""

def ym_add(ym, k):
    yr, mo = ym // 100, ym % 100
    mo += k
    while mo > 12: yr += 1; mo -= 12
    while mo <= 0: yr -= 1; mo += 12
    return yr * 100 + mo


# ═══════════════════════════════════════════════════════════════
# Part 1: Spatial profile (distance decay + lag evolution)
# ═══════════════════════════════════════════════════════════════

def compute_profile(surge_by_eez_ym, eez_cell_indices, cell_ilat, cell_ilon,
                    y_matrix, ym_to_idx, chl_cell_arr, eez_set):
    """Full spatial-temporal profile (6 horizons x 4 bins) + CHL by bin."""
    pr(f"  Computing spatial profile ({len(eez_set)} EEZs)...")
    t1 = time()

    profile = {h: {"sum": np.zeros(4), "count": np.zeros(4, dtype=np.int64),
                    "eez_data": {bi: {} for bi in range(4)}} for h in HORIZONS}
    chl_by_bin = {bi: [] for bi in range(4)}

    filtered = {k: v for k, v in surge_by_eez_ym.items() if k[0] in eez_set}

    for (eid, ym_surge), surge_cidx in filtered.items():
        eid = int(eid)
        eez_ci = eez_cell_indices.get(eid)
        if eez_ci is None: continue

        s_coords = np.column_stack([cell_ilat[surge_cidx].astype(np.float64),
                                     cell_ilon[surge_cidx].astype(np.float64)])
        e_coords = np.column_stack([cell_ilat[eez_ci].astype(np.float64),
                                     cell_ilon[eez_ci].astype(np.float64)])
        dists, _ = cKDTree(s_coords).query(e_coords, p=np.inf)
        md = dists.astype(np.int32)
        ba = np.full(len(md), -1, dtype=np.int8)
        ba[(md >= 0) & (md <= 5)] = 0
        ba[(md >= 6) & (md <= 10)] = 1
        ba[(md >= 11) & (md <= 20)] = 2
        ba[(md >= 21) & (md <= 50)] = 3

        for h in HORIZONS:
            ym_t = ym_add(int(ym_surge), h)
            yi = ym_to_idx.get(ym_t)
            if yi is None: continue
            yv = y_matrix[eez_ci, yi]; has = np.isfinite(yv)
            for bi in range(4):
                m = (ba == bi) & has
                if m.any():
                    vals = yv[m]
                    profile[h]["sum"][bi] += vals.sum()
                    profile[h]["count"][bi] += len(vals)
                    if eid not in profile[h]["eez_data"][bi]:
                        profile[h]["eez_data"][bi][eid] = [0., 0]
                    profile[h]["eez_data"][bi][eid][0] += vals.sum()
                    profile[h]["eez_data"][bi][eid][1] += len(vals)

        # CHL by distance bin (deduplicated per EEZ-month)
        for bi in range(4):
            m = ba == bi
            if m.any():
                c = chl_cell_arr[eez_ci[m]]; valid = np.isfinite(c)
                if valid.any(): chl_by_bin[bi].extend(c[valid].tolist())

    # Compute means, cluster SEs, t-stats
    results = {}
    for h in HORIZONS:
        means = np.zeros(4); ses = np.zeros(4); ts = np.zeros(4); ns = np.zeros(4, dtype=np.int64)
        for bi in range(4):
            n = int(profile[h]["count"][bi]); ns[bi] = n
            if n > 0:
                m_val = profile[h]["sum"][bi] / n; means[bi] = m_val
                eez_d = profile[h]["eez_data"][bi]
                eez_m = []; eez_n = []
                for _, (s, c) in eez_d.items():
                    if c > 0: eez_m.append(s / c); eez_n.append(c)
                if len(eez_m) >= 2:
                    eez_m_a = np.array(eez_m); eez_n_a = np.array(eez_n)
                    cvar = np.average((eez_m_a - m_val)**2, weights=eez_n_a)
                    se = np.sqrt(cvar / len(eez_m))
                    ses[bi] = se; ts[bi] = m_val / se if se > 1e-15 else 0
        results[h] = {"means": means, "ses": ses, "ts": ts, "ns": ns}

    chl_means = np.array([np.mean(chl_by_bin[bi]) if chl_by_bin[bi] else np.nan for bi in range(4)])
    chl_ns = np.array([len(chl_by_bin[bi]) for bi in range(4)])
    valid_chl = np.isfinite(chl_means) & (chl_ns > 0)
    chl_area = np.average(chl_means[valid_chl], weights=chl_ns[valid_chl]) if valid_chl.any() else 0
    chl_dev = chl_means - chl_area

    pr(f"  Done ({time() - t1:.0f}s)")
    return results, chl_means, chl_dev, chl_area


def make_distance_decay(results, chl_means, chl_dev, n_eezs, path):
    """Distance decay bar chart — benchmark style."""
    lag1 = results[1]
    fig, ax1 = plt.subplots(1, 1, figsize=(13, 8))
    x_pos = np.arange(4); bar_width = 0.38

    colors_ais = ["#E53935", "#1E88E5", "#1E88E5", "#9E9E9E"]
    bins_labels = ["0-5\n(~0-50 km)", "6-10\n(~60-100 km)",
                   "11-20\n(~110-200 km)", "21-50\n(~210-500 km)"]

    ax1.bar(x_pos - bar_width / 2, lag1["means"], width=bar_width,
            yerr=1.96 * lag1["ses"], capsize=4,
            color=colors_ais, alpha=0.85, edgecolor="white", linewidth=1.2,
            label="$\\Delta$AIS z-score (left)", zorder=3)

    for i, (m, t) in enumerate(zip(lag1["means"], lag1["ts"])):
        if m < 0:
            y_pos = m - 1.96 * lag1["ses"][i] - 0.001
            va = "top"
        else:
            y_pos = m + 1.96 * lag1["ses"][i] + 0.001
            va = "bottom"
        ax1.text(x_pos[i] - bar_width / 2, y_pos,
                 f"t={t:+.1f}{sig(t)}",
                 ha="center", va=va,
                 fontsize=15, fontweight="bold", color="#333333")

    ax1.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    ax1.set_ylabel("Mean $\\Delta$AIS z-score (lag 1)", fontsize=19, color="#333333")
    ax1.tick_params(axis="y", labelcolor="#333333")

    # CHL on right axis
    ax2 = ax1.twinx()
    chl_colors = ["#2E7D32" if d >= 0 else "#81C784" for d in chl_dev]
    ax2.bar(x_pos + bar_width / 2, chl_dev, width=bar_width,
            color=chl_colors, alpha=0.75, edgecolor="white", linewidth=1.2,
            label="CHL vs. area mean (right)", zorder=2)
    for i, (d, c) in enumerate(zip(chl_dev, chl_means)):
        offset = 0.01 if d >= 0 else -0.01
        va = "bottom" if d >= 0 else "top"
        ax2.text(x_pos[i] + bar_width / 2, d + offset,
                 f"{c:.2f}", ha="center", va=va,
                 fontsize=15, fontweight="bold", color="#2E7D32")
    ax2.set_ylabel("CHL deviation from area mean (mg/m$^3$)", fontsize=19, color="#2E7D32")
    ax2.tick_params(axis="y", labelcolor="#2E7D32")

    # Align zeros
    ais_vals = lag1["means"]; ais_ses = lag1["ses"]
    ais_lo = min((ais_vals - 1.96 * ais_ses).min(), 0) * 1.4
    ais_hi = max((ais_vals + 1.96 * ais_ses).max(), 0) * 1.4
    chl_lo = min(chl_dev.min(), 0) * 1.4
    chl_hi = max(chl_dev.max(), 0) * 1.4
    if abs(ais_lo) + abs(ais_hi) > 0 and abs(chl_lo) + abs(chl_hi) > 0:
        af = abs(ais_lo) / (abs(ais_lo) + abs(ais_hi))
        cf = abs(chl_lo) / (abs(chl_lo) + abs(chl_hi))
        frac = max(af, cf)
        if af < frac: ais_lo = -frac * abs(ais_hi) / (1 - frac)
        else: ais_hi = (1 - frac) * abs(ais_lo) / frac
        if cf < frac: chl_lo = -frac * abs(chl_hi) / (1 - frac)
        else: chl_hi = (1 - frac) * abs(chl_lo) / frac
    ax1.set_ylim(ais_lo, ais_hi); ax2.set_ylim(chl_lo, chl_hi)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(bins_labels, fontsize=19)
    ax1.set_xlabel("Distance from Nearest Surge Cell", fontsize=19)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=15, frameon=True, framealpha=0.9)
    ax1.set_title("Intrusion Zone and Relocation: Effort Declines Where Productivity Is Highest",
                  fontsize=21, fontweight="bold", pad=10)
    plt.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close()
    pr(f"  Saved: {path}")


def make_lag_evolution(results, n_eezs, path):
    """Temporal evolution by distance bin — benchmark style."""
    series = [
        (0, "0--50 km — Fishing ground",    "#E53935", "s", 9),
        (1, "60--100 km — Relocation zone", "#1E88E5", "o", 8),
        (2, "110--200 km",                   "#43A047", "^", 8),
        (3, "210--500 km — Far field",       "#9E9E9E", "D", 7),
    ]
    fig, ax = plt.subplots(1, 1, figsize=(13, 8))
    x_labels = ["Lead 2\n($t_s - 2$)", "Lead 1\n($t_s - 1$)", "Lag 0\n(surge)",
                "Lag 1\n(+1 mo)", "Lag 2\n(+2 mo)", "Lag 3\n(+3 mo)"]
    x_vals = np.arange(6)

    for bi, lab, color, marker, ms in series:
        means_h = [results[h]["means"][bi] for h in HORIZONS]
        ses_h = [results[h]["ses"][bi] for h in HORIZONS]
        ts_h = [results[h]["ts"][bi] for h in HORIZONS]
        ax.errorbar(x_vals, means_h, yerr=[1.96 * s for s in ses_h],
                    marker=marker, markersize=ms, linewidth=2, capsize=4,
                    color=color, label=lab, alpha=0.9)
        for i, (m, t) in enumerate(zip(means_h, ts_h)):
            if abs(t) > 1.96:
                stars = sig(t)
                y_off = 0.0012 if m > 0 else -0.0012
                ax.text(x_vals[i], m + y_off, stars, ha="center",
                        va="bottom" if m > 0 else "top",
                        fontsize=16, fontweight="bold", color=color)

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=0)
    ax.axvline(x=2, color="gray", linestyle=":", linewidth=0.8, alpha=0.5, zorder=0)
    ax.set_xticks(x_vals)
    ax.set_xticklabels(x_labels, fontsize=17)
    ax.set_ylabel("Mean $\\Delta$AIS z-score", fontsize=19)
    ax.set_xlabel("Horizon Relative to Surge", fontsize=19)
    ax.set_title("Temporal Evolution of Displacement by Distance\n(Conley 50km SEs)",
                 fontsize=21, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=14, frameon=True, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight"); plt.close()
    pr(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════
# Part 2: CHL targeting + revealed preference
# ═══════════════════════════════════════════════════════════════

def compute_targeting_and_preference(
        surge_by_eez_ym, eez_cell_indices, cell_ilat, cell_ilon,
        y_matrix, ym_to_idx, chl_cell_arr, surge_months_per_cell, eez_set):
    """
    Panel A: CHL in repeatedly-targeted cells vs rarely-targeted cells.
    Panel B: Ring-1 revealed preference split by CHL tercile.
    """
    pr("  Computing CHL targeting and revealed preference...")
    t1 = time()

    # ── Panel A: Cell-level CHL targeting ──
    # "Repeatedly targeted" = >=MIN_SURGE_MONTHS surge months at p90
    targeted = surge_months_per_cell >= MIN_SURGE_MONTHS
    has_chl = np.isfinite(chl_cell_arr)

    t_mask = targeted & has_chl
    n_mask = (~targeted) & has_chl
    chl_targeted = chl_cell_arr[t_mask].mean()
    chl_nontarget = chl_cell_arr[n_mask].mean()
    chl_pct = (chl_targeted - chl_nontarget) / chl_nontarget * 100
    n_targeted = int(t_mask.sum())
    n_nontarget = int(n_mask.sum())

    # t-stat for difference
    chl_t_vals = chl_cell_arr[t_mask]
    chl_n_vals = chl_cell_arr[n_mask]
    se_diff = np.sqrt(np.var(chl_t_vals) / len(chl_t_vals) +
                      np.var(chl_n_vals) / len(chl_n_vals))
    t_diff = (chl_targeted - chl_nontarget) / se_diff if se_diff > 0 else 0

    targeting = {
        "chl_targeted": chl_targeted, "chl_nontarget": chl_nontarget,
        "pct_diff": chl_pct, "t_stat": t_diff,
        "n_targeted": n_targeted, "n_nontarget": n_nontarget,
    }
    pr(f"    CHL targeting: {chl_targeted:.3f} vs {chl_nontarget:.3f} "
       f"(+{chl_pct:.0f}%, t={t_diff:.0f})")

    # ── Panel B: Ring-1 revealed preference by CHL tercile ──
    # CHL terciles for all cells with CHL
    chl_valid = chl_cell_arr.copy()
    chl_valid[~has_chl] = np.nan
    t33 = np.nanpercentile(chl_valid[has_chl], 33.33)
    t67 = np.nanpercentile(chl_valid[has_chl], 66.67)
    cell_tercile = np.full(len(chl_cell_arr), -1, dtype=np.int8)
    cell_tercile[has_chl & (chl_cell_arr <= t33)] = 0   # low
    cell_tercile[has_chl & (chl_cell_arr > t33) & (chl_cell_arr <= t67)] = 1  # mid
    cell_tercile[has_chl & (chl_cell_arr > t67)] = 2    # high

    # Ring-1 = Chebyshev distance 1 from surge cells
    lags_pref = [0, 1, 2, 3, 4]
    pref = {tercile: {lag: [] for lag in lags_pref} for tercile in [0, 1, 2]}

    filtered = {k: v for k, v in surge_by_eez_ym.items() if k[0] in eez_set}
    n_events = 0

    for (eid, ym_surge), surge_cidx in filtered.items():
        eid = int(eid)
        eez_ci = eez_cell_indices.get(eid)
        if eez_ci is None: continue

        s_coords = np.column_stack([cell_ilat[surge_cidx].astype(np.float64),
                                     cell_ilon[surge_cidx].astype(np.float64)])
        e_coords = np.column_stack([cell_ilat[eez_ci].astype(np.float64),
                                     cell_ilon[eez_ci].astype(np.float64)])
        dists, _ = cKDTree(s_coords).query(e_coords, p=np.inf)
        md = dists.astype(np.int32)

        ring1 = md == 1  # exactly 1 cell away
        if not ring1.any():
            continue
        n_events += 1

        for lag in lags_pref:
            ym_t = ym_add(int(ym_surge), lag)
            yi = ym_to_idx.get(ym_t)
            if yi is None: continue
            yv = y_matrix[eez_ci, yi]
            for tercile in [0, 1, 2]:
                m = ring1 & (cell_tercile[eez_ci] == tercile) & np.isfinite(yv)
                if m.any():
                    pref[tercile][lag].extend(yv[m].tolist())

    # Compute means and SEs
    pref_results = {}
    for tercile in [0, 1, 2]:
        means = []; ses = []
        for lag in lags_pref:
            arr = np.array(pref[tercile][lag])
            if len(arr) > 0:
                means.append(np.mean(arr))
                ses.append(np.std(arr) / np.sqrt(len(arr)))
            else:
                means.append(np.nan)
                ses.append(np.nan)
        pref_results[tercile] = {"means": means, "ses": ses}

    pr(f"    Revealed preference: {n_events} surge events processed")
    pr(f"    Tercile thresholds: low<{t33:.3f}, mid<{t67:.3f}, high>={t67:.3f}")
    for tercile, label in [(0, "Low"), (1, "Mid"), (2, "High")]:
        m = pref_results[tercile]["means"]
        pr(f"    {label}: lag1={m[0]:+.4f}, lag2={m[1]:+.4f}, "
           f"lag3={m[2]:+.4f}, lag4={m[3]:+.4f}")

    pr(f"  Done ({time() - t1:.0f}s)")
    return targeting, pref_results, lags_pref


def make_destination_quality(targeting, pref_results, lags_pref, path):
    """Two-panel figure (stacked): CHL targeting + revealed preference."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 16),
                                    gridspec_kw={"height_ratios": [1, 1.5]})

    # ── Panel A: CHL targeting ──
    cats = ["Repeatedly\ntargeted", "Rarely/never\ntargeted"]
    vals = [targeting["chl_targeted"], targeting["chl_nontarget"]]
    colors = ["#E53935", "#1E88E5"]
    bars = ax1.bar(cats, vals, color=colors, alpha=0.85, edgecolor="white", linewidth=1.5, width=0.5)

    for bar, v in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
                 f"{v:.2f}", ha="center", va="bottom", fontsize=16, fontweight="bold")

    pct = targeting["pct_diff"]
    t_stat = targeting["t_stat"]
    mid_y = (vals[0] + vals[1]) / 2
    ax1.annotate("", xy=(0, vals[0]), xytext=(1, vals[1]),
                 arrowprops=dict(arrowstyle="<->", color="#333333", lw=2))
    ax1.text(0.5, mid_y, f"+{pct:.0f}%\n(t = {t_stat:.0f})",
             ha="center", va="center", fontsize=15, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#333333", alpha=0.9))

    ax1.set_ylim(0, max(vals) * 1.22)
    ax1.set_ylabel("Mean chlorophyll-$a$ (mg/m$^3$)", fontsize=16)
    ax1.set_title("(a)  Dark Fishing Targets Productive Waters", fontsize=17, fontweight="bold", loc="left")
    n_t = targeting["n_targeted"]; n_n = targeting["n_nontarget"]
    ax1.text(0.5, -0.12, f"n = {n_t:,} targeted; {n_n:,} other cells",
             ha="center", va="top", transform=ax1.transAxes, fontsize=11, color="#666666")

    # ── Panel B: Revealed preference (grouped bars) ──
    tercile_info = [
        (0, "Low CHL",  "#555555"),
        (1, "Mid CHL",  "#AAAAAA"),
        (2, "High CHL", "#66BB6A"),
    ]
    n_groups = len(lags_pref)
    n_bars = len(tercile_info)
    bar_width = 0.22
    x_vals = np.arange(n_groups)

    for idx, (tercile, label, color) in enumerate(tercile_info):
        means = pref_results[tercile]["means"]
        ses = pref_results[tercile]["ses"]
        offset = (idx - (n_bars - 1) / 2) * bar_width
        ax2.bar(x_vals + offset, means, width=bar_width,
                yerr=[1.96 * s for s in ses], capsize=3,
                color=color, alpha=0.85, edgecolor="white", linewidth=0.8,
                label=label, zorder=3,
                error_kw=dict(elinewidth=1.2, capthick=1.2, color="#333333"))

    ax2.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=0)
    ax2.set_xticks(x_vals)
    ax2.set_xticklabels([f"Lag {k}" for k in lags_pref], fontsize=15)
    ax2.set_ylabel("Mean $\\Delta$AIS in ring-1 cells (z-scored)", fontsize=14)
    ax2.set_xlabel("Months After Surge", fontsize=15)
    ax2.set_title("(b)  Revealed Preference: Return to Productive Waters", fontsize=17, fontweight="bold", loc="left")
    ax2.legend(loc="lower right", fontsize=13, frameon=True, framealpha=0.9)

    fig.suptitle("Destination Quality: Dark Fishing Displaces Fishermen\nfrom Productive to Less Productive Waters",
                 fontsize=19, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close()
    pr(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    t0 = time()

    # ── Load cache ──
    pr("Loading cache...")
    d = np.load(CACHE, allow_pickle=False)
    cell_id = d["cell_id"]; eez_id = d["eez_id"]; yyyymm = d["yyyymm"]
    y = d["y"]; v2_90 = d["v2_90"]
    N = len(y)

    unique_cells, cell_inverse = np.unique(cell_id, return_inverse=True)
    n_uc = len(unique_cells)
    cell_ilat = (unique_cells // 10000).astype(np.int32)
    cell_ilon = (unique_cells % 10000).astype(np.int32)
    cell_eez = np.full(n_uc, -1, dtype=np.int64)
    for i in range(N):
        ci = cell_inverse[i]
        if cell_eez[ci] == -1: cell_eez[ci] = int(eez_id[i])

    all_yms = np.unique(yyyymm)
    ym_to_idx = {int(ym): i for i, ym in enumerate(all_yms)}
    n_yms = len(all_yms)
    y_matrix = np.full((n_uc, n_yms), np.nan, dtype=np.float32)
    for i in range(N):
        ci = cell_inverse[i]
        yi = ym_to_idx.get(int(yyyymm[i]))
        if yi is not None: y_matrix[ci, yi] = y[i]

    eez_cell_indices = {}
    for ci in range(n_uc):
        eid = int(cell_eez[ci])
        if eid >= 0: eez_cell_indices.setdefault(eid, []).append(ci)
    for eid in eez_cell_indices:
        eez_cell_indices[eid] = np.array(eez_cell_indices[eid])

    all_eezs = set(eez_cell_indices.keys())
    pr(f"  {N:,} obs, {n_uc:,} cells, {len(all_eezs)} EEZs ({time() - t0:.0f}s)")

    # ── Surge months per cell (for targeting) ──
    surge_months_per_cell = np.zeros(n_uc, dtype=np.int32)
    for i in range(N):
        if v2_90[i, 2] > 0:
            surge_months_per_cell[cell_inverse[i]] += 1

    # ── Build surge lookup ──
    pr("Building surge lookup (p90)...")
    surge_by_eez_ym = {}
    for i in range(N):
        if v2_90[i, 2] > 0:
            ci = cell_inverse[i]
            key = (int(eez_id[i]), int(yyyymm[i]))
            if key not in surge_by_eez_ym: surge_by_eez_ym[key] = set()
            surge_by_eez_ym[key].add(ci)
    for key in surge_by_eez_ym:
        surge_by_eez_ym[key] = np.array(list(surge_by_eez_ym[key]))
    pr(f"  {len(surge_by_eez_ym):,} EEZ-months with surges ({time() - t0:.0f}s)")

    # ── Load CHL ──
    pr("Loading CHL...")
    CHL_DIR = os.path.join(ROOT, "chl_monthly_grid")
    N_LAT, N_LON = 1800, 3600; N_CHL = N_LAT * N_LON
    chl_sum_g = np.zeros(N_CHL, dtype=np.float64)
    chl_cnt_g = np.zeros(N_CHL, dtype=np.int32)
    for f in sorted(os.listdir(CHL_DIR)):
        if not f.endswith('.parquet'): continue
        yr = int(f.split('_')[-1][:4])
        if yr < 2017 or yr > 2025: continue
        df = pd.read_parquet(os.path.join(CHL_DIR, f), columns=['i_lat', 'i_lon', 'chl_mean'])
        lt = df['i_lat'].values.astype(np.int32)
        ln = df['i_lon'].values.astype(np.int32)
        vl = df['chl_mean'].values
        ok = np.isfinite(vl) & (lt >= 0) & (lt < N_LAT) & (ln >= 0) & (ln < N_LON)
        ix = lt[ok] * N_LON + ln[ok]
        chl_sum_g += np.bincount(ix, weights=vl[ok], minlength=N_CHL)
        chl_cnt_g += np.bincount(ix, minlength=N_CHL).astype(np.int32)
    chl_cell_arr = np.full(n_uc, np.nan, dtype=np.float32)
    for ci in range(n_uc):
        ilat = int(cell_ilat[ci]); ilon = int(cell_ilon[ci])
        if 0 <= ilat < N_LAT and 0 <= ilon < N_LON:
            fi = ilat * N_LON + ilon
            if chl_cnt_g[fi] > 0: chl_cell_arr[ci] = chl_sum_g[fi] / chl_cnt_g[fi]
    del chl_sum_g, chl_cnt_g; gc.collect()
    pr(f"  CHL loaded ({time() - t0:.0f}s)")

    # ══════════════════════════════════════════════════════════
    # Figure 2: Distance decay + lag evolution
    # ══════════════════════════════════════════════════════════
    pr("\n" + "=" * 80)
    pr("  FIGURE 2: Spatial displacement profile (217 EEZs, p90)")
    pr("=" * 80)

    results, chl_means, chl_dev, chl_area = compute_profile(
        surge_by_eez_ym, eez_cell_indices, cell_ilat, cell_ilon,
        y_matrix, ym_to_idx, chl_cell_arr, all_eezs)

    # Print results
    labels = ["0-50km", "60-100km", "110-200km", "210-500km"]
    for h in HORIZONS:
        r = results[h]
        h_label = {-2: "Lead 2", -1: "Lead 1", 0: "Surge", 1: "Lag 1", 2: "Lag 2", 3: "Lag 3"}[h]
        pr(f"  {h_label:>8}:", end="")
        for bi in range(4):
            pr(f"  {r['means'][bi]:+.5f} (t={r['ts'][bi]:+.1f}{sig(r['ts'][bi])})", end="")
        pr()

    pr(f"\n  CHL by bin: {', '.join(f'{c:.2f}' for c in chl_means)}")
    pr(f"  CHL area mean: {chl_area:.3f}")

    # Conservation test at lag 1
    r1 = results[1]
    weighted_sum = sum(r1["means"][bi] * r1["ns"][bi] for bi in range(4))
    total_n = sum(r1["ns"][bi] for bi in range(4))
    weighted_mean = weighted_sum / total_n if total_n > 0 else 0
    pr(f"  Conservation (lag 1): weighted sum = {weighted_sum:+,.0f}, "
       f"weighted mean = {weighted_mean:+.4f}, N = {total_n:,}")

    make_distance_decay(results, chl_means, chl_dev, len(all_eezs),
                        os.path.join(FIG_DIR, "within_eez_distance_decay.png"))
    make_lag_evolution(results, len(all_eezs),
                      os.path.join(FIG_DIR, "within_eez_lag_evolution.png"))

    # ══════════════════════════════════════════════════════════
    # Figure 3: Targeting + revealed preference
    # ══════════════════════════════════════════════════════════
    pr("\n" + "=" * 80)
    pr(f"  FIGURE 3: CHL targeting (>={MIN_SURGE_MONTHS} surge months) + revealed preference")
    pr("=" * 80)

    targeting, pref_results, lags_pref = compute_targeting_and_preference(
        surge_by_eez_ym, eez_cell_indices, cell_ilat, cell_ilon,
        y_matrix, ym_to_idx, chl_cell_arr, surge_months_per_cell, all_eezs)

    make_destination_quality(targeting, pref_results, lags_pref,
                            os.path.join(FIG_DIR, "destination_quality_profile.png"))

    # ══════════════════════════════════════════════════════════
    # Save numeric results
    # ══════════════════════════════════════════════════════════
    rows = []
    for h in HORIZONS:
        r = results[h]
        for bi in range(4):
            rows.append({
                "lag": h,
                "bin": ["0-5", "6-10", "11-20", "21-50"][bi],
                "bin_km": ["~0-50", "~60-100", "~110-200", "~210-500"][bi],
                "mean": r["means"][bi], "se": r["ses"][bi],
                "t": r["ts"][bi], "n": int(r["ns"][bi]),
                "chl_mean": float(chl_means[bi]),
            })
    pd.DataFrame(rows).to_parquet(
        os.path.join(ROOT, "analysis", "output", "spatial_profile_production.parquet"),
        index=False)
    pr(f"\n  Total time: {time() - t0:.0f}s")


if __name__ == "__main__":
    main()
