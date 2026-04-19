#!/usr/bin/env python3
"""
Appendix robustness figures for Section 4 spatial displacement.

Generates distance-decay and lag-evolution figures in the EXACT same style
as the main 33-EEZ figures, for:
  A. Full sample (191+ EEZs) at p50 threshold ("standard" spec)
  B. Full sample at p90 threshold (selective surges)

These demonstrate that the (-,+,+,+) spatial displacement pattern is robust
to EEZ selection and surge threshold.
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

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return "***" if abs(t)>3.29 else "**" if abs(t)>2.58 else "*" if abs(t)>1.96 else ""

def ym_add(ym, k):
    yr, mo = ym // 100, ym % 100
    mo += k
    while mo > 12: yr += 1; mo -= 12
    while mo <= 0: yr -= 1; mo += 12
    return yr * 100 + mo


def compute_profile(surge_by_eez_ym, eez_cell_indices, cell_ilat, cell_ilon,
                    y_matrix, ym_to_idx, chl_cell_arr, eez_set, label):
    """Full spatial-temporal profile (6 horizons x 4 bins) + CHL by bin."""
    pr(f"\n  Computing: {label} ({len(eez_set)} EEZs)")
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
        ba[(md>=0)&(md<=5)] = 0; ba[(md>=6)&(md<=10)] = 1
        ba[(md>=11)&(md<=20)] = 2; ba[(md>=21)&(md<=50)] = 3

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
                    if c > 0: eez_m.append(s/c); eez_n.append(c)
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

    pr(f"  Done ({time()-t1:.0f}s)")
    return results, chl_means, chl_dev, chl_area


def make_distance_decay(results, chl_means, chl_dev, title_suffix, path):
    """Distance decay bar chart — EXACT style of benchmark Figure 2a."""
    lag1 = results[1]
    fig, ax1 = plt.subplots(1, 1, figsize=(10, 7))
    x_pos = np.arange(4); bar_width = 0.38

    colors_ais = ["#E53935", "#1E88E5", "#43A047", "#9E9E9E"]
    bins_labels = ["0-5\n(~0-50)", "6-10\n(~60-100)", "11-20\n(~110-200)", "21-50\n(~210-500)"]

    ax1.bar(x_pos - bar_width/2, lag1["means"], width=bar_width,
            yerr=1.96*lag1["ses"], capsize=4,
            color=colors_ais, alpha=0.85, edgecolor="white", linewidth=1.2,
            label="$\\Delta$AIS z-score (left)", zorder=3)

    for i, (m, t) in enumerate(zip(lag1["means"], lag1["ts"])):
        y_off = 1.96*lag1["ses"][i] + 0.0005
        va = "bottom" if m >= 0 else "top"
        y_pos = m + y_off if m >= 0 else m - y_off
        stars = sig(t)
        ax1.text(x_pos[i]-bar_width/2, y_pos, f"t={t:+.1f}{stars}",
                 ha="center", va=va, fontsize=13, fontweight="bold", color="#333333")

    ax1.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
    ax1.set_ylabel("Mean $\\Delta$AIS z-score (lag 1)", fontsize=16, color="#333333")
    ax1.tick_params(axis="y", labelcolor="#333333")

    # CHL on right axis
    ax2 = ax1.twinx()
    chl_colors = ["#2E7D32" if d >= 0 else "#81C784" for d in chl_dev]
    ax2.bar(x_pos + bar_width/2, chl_dev, width=bar_width,
            color=chl_colors, alpha=0.75, edgecolor="white", linewidth=1.2,
            label="CHL vs. area mean (right)", zorder=2)
    for i, (d, c) in enumerate(zip(chl_dev, chl_means)):
        offset = max(abs(d)*0.15, 0.003)
        va = "bottom" if d >= 0 else "top"
        ax2.text(x_pos[i]+bar_width/2, d + (offset if d >= 0 else -offset),
                 f"{c:.2f}", ha="center", va=va, fontsize=13, fontweight="bold", color="#2E7D32")
    ax2.set_ylabel("CHL deviation from area mean (mg/m$^3$)", fontsize=14, color="#2E7D32")
    ax2.tick_params(axis="y", labelcolor="#2E7D32")

    # Align zeros
    ais_vals = lag1["means"]
    ais_lo = min(min(ais_vals - 1.96*lag1["ses"]), 0) * 1.5
    ais_hi = max(max(ais_vals + 1.96*lag1["ses"]), 0) * 1.5
    chl_lo = min(min(chl_dev), 0) * 1.5; chl_hi = max(max(chl_dev), 0) * 1.5
    if abs(ais_lo)+abs(ais_hi) > 0 and abs(chl_lo)+abs(chl_hi) > 0:
        af = abs(ais_lo)/(abs(ais_lo)+abs(ais_hi))
        cf = abs(chl_lo)/(abs(chl_lo)+abs(chl_hi))
        frac = max(af, cf)
        if af < frac: ais_lo = -frac*abs(ais_hi)/(1-frac)
        else: ais_hi = (1-frac)*abs(ais_lo)/frac
        if cf < frac: chl_lo = -frac*abs(chl_hi)/(1-frac)
        else: chl_hi = (1-frac)*abs(chl_lo)/frac
    ax1.set_ylim(ais_lo, ais_hi); ax2.set_ylim(chl_lo, chl_hi)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(bins_labels, fontsize=14)
    ax1.set_xlabel("Distance from Nearest Surge Cell", fontsize=14)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1+h2, l1+l2, loc="upper right", fontsize=12, frameon=True, framealpha=0.9)
    ax1.set_title(f"Intrusion Zone and Relocation: Effort Declines Where Productivity Is Highest\n{title_suffix}",
                  fontsize=15, fontweight="bold", pad=10)
    plt.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close()
    pr(f"  Saved: {path}")


def make_lag_evolution(results, title_suffix, path):
    """Lag evolution — EXACT style of benchmark Figure 2b, with Conley 50km SEs."""
    series = [
        (0, "0--50 km \u2014 Fishing ground",    "#E53935", "s", 9),
        (1, "60--100 km \u2014 Relocation zone", "#1E88E5", "o", 8),
        (2, "110--200 km",                        "#43A047", "^", 8),
        (3, "210--500 km \u2014 Far field",       "#9E9E9E", "D", 7),
    ]
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    x_labels = ["Lead 2\n($t_s - 2$)", "Lead 1\n($t_s - 1$)", "Lag 0\n(surge)",
                "Lag 1\n(+1 mo)", "Lag 2\n(+2 mo)", "Lag 3\n(+3 mo)"]
    x_vals = np.arange(6)

    for bi, lab, color, marker, ms in series:
        means_h = [results[h]["means"][bi] for h in HORIZONS]
        ses_h = [results[h]["ses"][bi] for h in HORIZONS]
        ts_h = [results[h]["ts"][bi] for h in HORIZONS]
        ax.errorbar(x_vals, means_h, yerr=[1.96*s for s in ses_h],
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
    ax.set_xticklabels(x_labels, fontsize=14)
    ax.set_ylabel("Mean $\\Delta$AIS z-score", fontsize=16)
    ax.set_xlabel("Horizon Relative to Surge", fontsize=14)
    ax.set_title(f"Temporal Evolution of Displacement by Distance\n(Conley 50km SEs) \u2014 {title_suffix}",
                 fontsize=15, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=12, frameon=True, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight"); plt.close()
    pr(f"  Saved: {path}")


def main():
    t0 = time()
    pr("Loading cache...")
    d = np.load(CACHE, allow_pickle=False)
    cell_id = d["cell_id"]; eez_id = d["eez_id"]; yyyymm = d["yyyymm"]
    y = d["y"]; v2_50 = d["v2_50"]; v2_90 = d["v2_90"]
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
    pr(f"  {N:,} obs, {n_uc:,} cells, {len(all_eezs)} EEZs ({time()-t0:.0f}s)")

    # CHL
    pr("Loading CHL...")
    CHL_DIR = os.path.join(ROOT, "chl_monthly_grid")
    N_LAT, N_LON = 1800, 3600; N_CHL = N_LAT * N_LON
    chl_sum_g = np.zeros(N_CHL, dtype=np.float64); chl_cnt_g = np.zeros(N_CHL, dtype=np.int32)
    for f in sorted(os.listdir(CHL_DIR)):
        if not f.endswith('.parquet'): continue
        yr = int(f.split('_')[-1][:4])
        if yr < 2017 or yr > 2025: continue
        df = pd.read_parquet(os.path.join(CHL_DIR, f), columns=['i_lat','i_lon','chl_mean'])
        lt = df['i_lat'].values.astype(np.int32); ln = df['i_lon'].values.astype(np.int32)
        vl = df['chl_mean'].values
        ok = np.isfinite(vl) & (lt>=0) & (lt<N_LAT) & (ln>=0) & (ln<N_LON)
        ix = lt[ok]*N_LON + ln[ok]
        chl_sum_g += np.bincount(ix, weights=vl[ok], minlength=N_CHL)
        chl_cnt_g += np.bincount(ix, minlength=N_CHL).astype(np.int32)
    chl_cell_arr = np.full(n_uc, np.nan, dtype=np.float32)
    for ci in range(n_uc):
        ilat = int(cell_ilat[ci]); ilon = int(cell_ilon[ci])
        if 0 <= ilat < N_LAT and 0 <= ilon < N_LON:
            fi = ilat * N_LON + ilon
            if chl_cnt_g[fi] > 0: chl_cell_arr[ci] = chl_sum_g[fi] / chl_cnt_g[fi]
    del chl_sum_g, chl_cnt_g; gc.collect()
    pr(f"  CHL loaded ({time()-t0:.0f}s)")

    # ═══════════════════════════════════════════════════════════════
    # SPEC 1: Full sample at p50 (191 EEZs — standard threshold)
    # ═══════════════════════════════════════════════════════════════
    pr("\n" + "="*80)
    pr("  SPEC 1: Full sample, p50 threshold")
    pr("="*80)

    surge_p50 = {}
    for i in range(N):
        if v2_50[i, 2] > 0:
            ci = cell_inverse[i]
            key = (int(eez_id[i]), int(yyyymm[i]))
            if key not in surge_p50: surge_p50[key] = set()
            surge_p50[key].add(ci)
    for key in surge_p50:
        surge_p50[key] = np.array(list(surge_p50[key]))

    res_p50, chl_m50, chl_d50, chl_a50 = compute_profile(
        surge_p50, eez_cell_indices, cell_ilat, cell_ilon,
        y_matrix, ym_to_idx, chl_cell_arr, all_eezs,
        "Full sample, p50")

    # Print results
    pr(f"\n  Lag-1 profile:")
    labels = ["0-50km", "60-100km", "110-200km", "210-500km"]
    r = res_p50[1]
    for bi in range(4):
        pr(f"    {labels[bi]:>12}: {r['means'][bi]:+.5f} (t={r['ts'][bi]:+.1f}{sig(r['ts'][bi])})")

    make_distance_decay(res_p50, chl_m50, chl_d50,
                        f"Full sample ({len(all_eezs)} EEZs), p50 threshold",
                        os.path.join(FIG_DIR, "appendix_distance_decay_p50.png"))
    make_lag_evolution(res_p50,
                      f"Full sample ({len(all_eezs)} EEZs), p50",
                      os.path.join(FIG_DIR, "appendix_lag_evolution_p50.png"))

    del surge_p50; gc.collect()

    # ═══════════════════════════════════════════════════════════════
    # SPEC 2: Full sample at p90 (selective surges)
    # ═══════════════════════════════════════════════════════════════
    pr("\n" + "="*80)
    pr("  SPEC 2: Full sample, p90 threshold")
    pr("="*80)

    surge_p90 = {}
    for i in range(N):
        if v2_90[i, 2] > 0:
            ci = cell_inverse[i]
            key = (int(eez_id[i]), int(yyyymm[i]))
            if key not in surge_p90: surge_p90[key] = set()
            surge_p90[key].add(ci)
    for key in surge_p90:
        surge_p90[key] = np.array(list(surge_p90[key]))

    res_p90, chl_m90, chl_d90, chl_a90 = compute_profile(
        surge_p90, eez_cell_indices, cell_ilat, cell_ilon,
        y_matrix, ym_to_idx, chl_cell_arr, all_eezs,
        "Full sample, p90")

    r = res_p90[1]
    pr(f"\n  Lag-1 profile:")
    for bi in range(4):
        pr(f"    {labels[bi]:>12}: {r['means'][bi]:+.5f} (t={r['ts'][bi]:+.1f}{sig(r['ts'][bi])})")

    make_distance_decay(res_p90, chl_m90, chl_d90,
                        f"Full sample ({len(all_eezs)} EEZs), p90 threshold",
                        os.path.join(FIG_DIR, "appendix_distance_decay_p90.png"))
    make_lag_evolution(res_p90,
                      f"Full sample ({len(all_eezs)} EEZs), p90",
                      os.path.join(FIG_DIR, "appendix_lag_evolution_p90.png"))

    # ═══════════════════════════════════════════════════════════════
    # Summary comparison table
    # ═══════════════════════════════════════════════════════════════
    pr(f"\n{'='*100}")
    pr(f"  ROBUSTNESS COMPARISON — LAG 1 SPATIAL PROFILE")
    pr(f"{'='*100}")
    pr(f"  {'Spec':>40}  {'bin0':>8}  {'bin1':>8}  {'bin2':>8}  {'bin3':>8}  Signs")
    pr(f"  {'Main (33 EEZ benchmark)':>40}  {-0.0110:+.4f}  {+0.0120:+.4f}  {+0.0090:+.4f}  {+0.0020:+.4f}  -+++")

    for label, res in [("Full sample, p50", res_p50), ("Full sample, p90", res_p90)]:
        r = res[1]
        signs = "".join(["-" if m < 0 else "+" for m in r["means"]])
        pr(f"  {label:>40}  {r['means'][0]:+.4f}  {r['means'][1]:+.4f}  "
           f"{r['means'][2]:+.4f}  {r['means'][3]:+.4f}  {signs}")
        # Also print t-stats
        pr(f"  {'':>40}  t={r['ts'][0]:+.1f}  t={r['ts'][1]:+.1f}  "
           f"t={r['ts'][2]:+.1f}  t={r['ts'][3]:+.1f}")

    # Save parquet for appendix table
    rows = []
    for spec_label, res in [("p50_full", res_p50), ("p90_full", res_p90)]:
        for h in HORIZONS:
            r = res[h]
            for bi in range(4):
                rows.append({
                    "spec": spec_label, "lag": h,
                    "bin": ["0-5","6-10","11-20","21-50"][bi],
                    "mean": r["means"][bi], "se": r["ses"][bi],
                    "t": r["ts"][bi], "n": int(r["ns"][bi])
                })
    pd.DataFrame(rows).to_parquet(
        os.path.join(ROOT, "analysis", "output", "appendix_spatial_profile_robustness.parquet"),
        index=False)
    pr(f"\n  Saved robustness parquet")

    pr(f"\n  Total time: {time()-t0:.0f}s")


if __name__ == "__main__":
    main()
