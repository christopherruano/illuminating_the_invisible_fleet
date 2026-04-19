#!/usr/bin/env python3
"""
Generate distance-decay and lag-evolution figures for candidate EEZ cuts at p90.

Candidates:
  A. sf>=12%&CHL>=0.2 (11 EEZs) — best magnitude match
  B. Top 50 surge_CHL (50 EEZs) — larger sample, decent match
  C. Full sample (all 217 EEZs) — broadest, smallest magnitudes
"""
import os, gc, warnings
from time import time
import numpy as np
from scipy.spatial import cKDTree
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "analysis", "output", "cell_panel_v2_cache.npz")
FIG_DIR = os.path.join(ROOT, "figures", "candidate_cuts")
os.makedirs(FIG_DIR, exist_ok=True)

BENCH = np.array([-0.0110, +0.0120, +0.0090, +0.0020])
HORIZONS = [-2, -1, 0, 1, 2, 3]

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return "***" if abs(t)>3.29 else "**" if abs(t)>2.58 else "*" if abs(t)>1.96 else ""

def ym_add(ym, k):
    yr, mo = ym // 100, ym % 100
    mo += k
    while mo > 12: yr += 1; mo -= 12
    while mo <= 0: yr -= 1; mo += 12
    return yr * 100 + mo


def main():
    t0 = time()
    pr("Loading cache...")
    d = np.load(CACHE, allow_pickle=False)
    cell_id = d["cell_id"]; eez_id = d["eez_id"]; yyyymm = d["yyyymm"]
    y = d["y"]; v2_90 = d["v2_90"]; dist_shore = d["dist_shore"]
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

    surge_by_eez_ym = {}
    for i in range(N):
        if v2_90[i, 2] > 0:
            ci = cell_inverse[i]
            key = (int(eez_id[i]), int(yyyymm[i]))
            if key not in surge_by_eez_ym: surge_by_eez_ym[key] = set()
            surge_by_eez_ym[key].add(ci)
    for key in surge_by_eez_ym:
        surge_by_eez_ym[key] = np.array(list(surge_by_eez_ym[key]))

    eez_cell_indices = {}
    for ci in range(n_uc):
        eid = int(cell_eez[ci])
        if eid >= 0: eez_cell_indices.setdefault(eid, []).append(ci)
    for eid in eez_cell_indices:
        eez_cell_indices[eid] = np.array(eez_cell_indices[eid])

    # Compute per-EEZ characteristics needed for EEZ selection
    eez_surge_frac = {}; eez_total_obs = {}; eez_surge_obs = {}
    for i in range(N):
        eid = int(eez_id[i])
        eez_total_obs[eid] = eez_total_obs.get(eid, 0) + 1
        if v2_90[i, 2] > 0: eez_surge_obs[eid] = eez_surge_obs.get(eid, 0) + 1
    for eid in eez_total_obs:
        eez_surge_frac[eid] = eez_surge_obs.get(eid, 0) / eez_total_obs[eid]

    pr(f"  {N:,} obs, {n_uc:,} cells, {len(eez_cell_indices)} EEZs ({time()-t0:.0f}s)")

    # Load CHL
    pr("Loading CHL...")
    import pandas as pd
    CHL_DIR = os.path.join(ROOT, "chl_monthly_grid")
    N_LAT, N_LON = 1800, 3600; N_CHL = N_LAT * N_LON
    chl_sum_g = np.zeros(N_CHL, dtype=np.float64); chl_cnt_g = np.zeros(N_CHL, dtype=np.int32)
    for f in sorted(os.listdir(CHL_DIR)):
        if not f.endswith('.parquet'): continue
        yr = int(f.split('_')[-1][:4])
        if yr < 2017 or yr > 2025: continue
        df = pd.read_parquet(os.path.join(CHL_DIR, f), columns=['i_lat','i_lon','chl_mean'])
        lats_c = df['i_lat'].values.astype(np.int32); lons_c = df['i_lon'].values.astype(np.int32)
        vals_c = df['chl_mean'].values
        valid_c = np.isfinite(vals_c) & (lats_c>=0) & (lats_c<N_LAT) & (lons_c>=0) & (lons_c<N_LON)
        idx_c = lats_c[valid_c]*N_LON + lons_c[valid_c]
        chl_sum_g += np.bincount(idx_c, weights=vals_c[valid_c], minlength=N_CHL)
        chl_cnt_g += np.bincount(idx_c, minlength=N_CHL).astype(np.int32)
    chl_cell_arr = np.full(n_uc, np.nan, dtype=np.float32)
    for ci in range(n_uc):
        ilat = int(cell_ilat[ci]); ilon = int(cell_ilon[ci])
        if 0 <= ilat < N_LAT and 0 <= ilon < N_LON:
            fi = ilat * N_LON + ilon
            if chl_cnt_g[fi] > 0: chl_cell_arr[ci] = chl_sum_g[fi] / chl_cnt_g[fi]
    del chl_sum_g, chl_cnt_g; gc.collect()

    # Per-EEZ CHL
    eez_mean_chl = {}
    for eid, ci_arr in eez_cell_indices.items():
        cvals = chl_cell_arr[ci_arr]; valid = np.isfinite(cvals)
        if valid.any(): eez_mean_chl[eid] = float(np.mean(cvals[valid]))
    eez_surge_chl_data = {}
    for (eid, ym), surge_cidx in surge_by_eez_ym.items():
        eid = int(eid); cvals = chl_cell_arr[surge_cidx]; valid = np.isfinite(cvals)
        if valid.any():
            if eid not in eez_surge_chl_data: eez_surge_chl_data[eid] = [0., 0]
            eez_surge_chl_data[eid][0] += float(cvals[valid].sum())
            eez_surge_chl_data[eid][1] += int(valid.sum())
    eez_mean_surge_chl = {eid: s/c if c > 0 else 0 for eid, (s, c) in eez_surge_chl_data.items()}

    pr(f"  CHL loaded ({time()-t0:.0f}s)")

    # Define candidate cuts
    all_eezs = sorted(eez_cell_indices.keys())
    sorted_surge_chl = sorted(eez_mean_surge_chl.items(), key=lambda x: x[1], reverse=True)

    candidates = {
        "A: High treatment + productive\n(sf$\\geq$12%, CHL$\\geq$0.2, N=11)":
            set(eid for eid in all_eezs
                if eez_surge_frac.get(eid, 0) >= 0.12
                and eez_mean_chl.get(eid, 0) >= 0.2),
        "B: Top 50 surge-cell CHL\n(N=50)":
            set(eid for eid, _ in sorted_surge_chl[:50]),
        "C: Full sample\n(N=217)":
            set(all_eezs),
    }

    pr(f"\nCandidates:")
    for label, eez_set in candidates.items():
        eez_set_valid = eez_set & set(eez_cell_indices.keys())
        pr(f"  {label.split(chr(10))[0]}: {len(eez_set_valid)} EEZs")

    # ═══════════════════════════════════════════════════════════════
    # Compute full spatial-temporal profiles (all 6 horizons × 4 bins)
    # ═══════════════════════════════════════════════════════════════

    for cand_label, eez_set in candidates.items():
        eez_set = eez_set & set(eez_cell_indices.keys())
        short_label = cand_label.split("\n")[0]
        pr(f"\n{'='*80}")
        pr(f"  Computing: {short_label} ({len(eez_set)} EEZs)")
        pr(f"{'='*80}")

        t1 = time()

        # For each horizon, accumulate bins
        profile = {h: {"sum": np.zeros(4), "count": np.zeros(4, dtype=np.int64),
                        "eez_data": {bi: {} for bi in range(4)}} for h in HORIZONS}

        # Also accumulate CHL by bin (for lag 1 only)
        chl_by_bin = {bi: [] for bi in range(4)}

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

            ba = np.full(len(md), -1, dtype=np.int8)
            ba[(md>=0)&(md<=5)] = 0; ba[(md>=6)&(md<=10)] = 1
            ba[(md>=11)&(md<=20)] = 2; ba[(md>=21)&(md<=50)] = 3

            for h in HORIZONS:
                ym_t = ym_add(int(ym_surge), h)
                yi = ym_to_idx.get(ym_t)
                if yi is None: continue
                yv = y_matrix[eez_ci, yi]
                has = np.isfinite(yv)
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

            # CHL by bin (only once per surge event)
            for bi in range(4):
                m = ba == bi
                if m.any():
                    c = chl_cell_arr[eez_ci[m]]
                    valid = np.isfinite(c)
                    if valid.any():
                        chl_by_bin[bi].extend(c[valid].tolist())

            n_events += 1

        pr(f"  {n_events} surge events processed ({time()-t1:.0f}s)")

        # Compute means, SEs, t-stats
        results = {}
        for h in HORIZONS:
            means = np.zeros(4); ses = np.zeros(4); ts = np.zeros(4); ns = np.zeros(4, dtype=np.int64)
            for bi in range(4):
                n = int(profile[h]["count"][bi])
                ns[bi] = n
                if n > 0:
                    m = profile[h]["sum"][bi] / n
                    means[bi] = m
                    # Cluster SE
                    eez_d = profile[h]["eez_data"][bi]
                    eez_means = []; eez_ns = []
                    for eid, (s, c) in eez_d.items():
                        if c > 0: eez_means.append(s/c); eez_ns.append(c)
                    if len(eez_means) >= 2:
                        eez_means = np.array(eez_means); eez_ns_a = np.array(eez_ns)
                        cvar = np.average((eez_means - m)**2, weights=eez_ns_a)
                        se = np.sqrt(cvar / len(eez_means))
                        ses[bi] = se
                        ts[bi] = m / se if se > 1e-15 else 0
            results[h] = {"means": means, "ses": ses, "ts": ts, "ns": ns}

        # Print profile
        pr(f"\n  Full spatial-temporal profile:")
        pr(f"  {'Horizon':>8}  {'bin0':>8}  {'bin1':>8}  {'bin2':>8}  {'bin3':>8}  {'t0':>6}  {'t1':>6}  {'t2':>6}  {'t3':>6}")
        for h in HORIZONS:
            r = results[h]
            pr(f"  {'Lead '+str(-h) if h < 0 else 'Lag '+str(h):>8}  "
               f"{r['means'][0]:+.4f}  {r['means'][1]:+.4f}  {r['means'][2]:+.4f}  {r['means'][3]:+.4f}  "
               f"{r['ts'][0]:+5.1f}  {r['ts'][1]:+5.1f}  {r['ts'][2]:+5.1f}  {r['ts'][3]:+5.1f}")

        # CHL by bin
        chl_means = []
        chl_ns_bin = []
        for bi in range(4):
            arr = np.array(chl_by_bin[bi])
            chl_means.append(np.mean(arr) if len(arr) > 0 else np.nan)
            chl_ns_bin.append(len(arr))
        chl_area_mean = np.average(chl_means, weights=chl_ns_bin)
        chl_dev = np.array(chl_means) - chl_area_mean

        pr(f"\n  CHL by distance bin:")
        bin_labels = ["0-50km", "60-100km", "110-200km", "210-500km"]
        for bi in range(4):
            pr(f"    {bin_labels[bi]:>12}: CHL={chl_means[bi]:.3f} mg/m³ (dev={chl_dev[bi]:+.3f}), n={chl_ns_bin[bi]:,}")
        pr(f"    Area mean: {chl_area_mean:.3f} mg/m³")

        # ═══════════════════════════════════════════════════════════
        # FIGURE 1: Distance decay with CHL overlay (like Fig 2a)
        # ═══════════════════════════════════════════════════════════
        tag = short_label[0]  # A, B, or C
        lag1 = results[1]

        fig, ax1 = plt.subplots(1, 1, figsize=(13, 8))
        x_pos = np.arange(4)
        bar_width = 0.38

        colors_ais = ["#E53935", "#1E88E5", "#1E88E5", "#9E9E9E"]
        bins_labels = ["0-5\n(~0-50km)", "6-10\n(~60-100km)", "11-20\n(~110-200km)", "21-50\n(~210-500km)"]

        bars1 = ax1.bar(x_pos - bar_width/2, lag1["means"], width=bar_width,
                        yerr=1.96*lag1["ses"], capsize=4,
                        color=colors_ais, alpha=0.85, edgecolor="white", linewidth=1.2,
                        label="$\\Delta$AIS z-score (left)", zorder=3)

        for i, (m, t) in enumerate(zip(lag1["means"], lag1["ts"])):
            y_off = 1.96*lag1["ses"][i] + 0.0008
            va = "bottom" if m >= 0 else "top"
            y_pos = m + y_off if m >= 0 else m - y_off
            ax1.text(x_pos[i]-bar_width/2, y_pos, f"t={t:+.1f}{sig(t)}",
                     ha="center", va=va, fontsize=14, fontweight="bold", color="#333333")

        ax1.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=1)
        ax1.set_ylabel("Mean $\\Delta$AIS z-score (lag 1)", fontsize=17, color="#333333")

        # CHL on right axis
        ax2 = ax1.twinx()
        chl_colors = ["#2E7D32" if d >= 0 else "#81C784" for d in chl_dev]
        bars2 = ax2.bar(x_pos + bar_width/2, chl_dev, width=bar_width,
                        color=chl_colors, alpha=0.75, edgecolor="white", linewidth=1.2,
                        label="CHL vs. area mean (right)", zorder=2)
        for i, (d, c) in enumerate(zip(chl_dev, chl_means)):
            offset = max(abs(d)*0.15, 0.005)
            va = "bottom" if d >= 0 else "top"
            ax2.text(x_pos[i]+bar_width/2, d + (offset if d >= 0 else -offset),
                     f"{c:.2f}", ha="center", va=va, fontsize=14, fontweight="bold", color="#2E7D32")
        ax2.set_ylabel("CHL deviation from area mean (mg/m$^3$)", fontsize=15, color="#2E7D32")
        ax2.tick_params(axis="y", labelcolor="#2E7D32")

        # Align zeros
        ais_vals = lag1["means"]
        ais_lo = min(min(ais_vals - 1.96*lag1["ses"]), 0) * 1.4
        ais_hi = max(max(ais_vals + 1.96*lag1["ses"]), 0) * 1.4
        chl_lo = min(min(chl_dev), 0) * 1.4
        chl_hi = max(max(chl_dev), 0) * 1.4
        if abs(ais_lo) + abs(ais_hi) > 0 and abs(chl_lo) + abs(chl_hi) > 0:
            ais_frac = abs(ais_lo) / (abs(ais_lo) + abs(ais_hi))
            chl_frac = abs(chl_lo) / (abs(chl_lo) + abs(chl_hi))
            frac = max(ais_frac, chl_frac)
            if ais_frac < frac: ais_lo = -frac * abs(ais_hi) / (1 - frac)
            else: ais_hi = (1 - frac) * abs(ais_lo) / frac
            if chl_frac < frac: chl_lo = -frac * abs(chl_hi) / (1 - frac)
            else: chl_hi = (1 - frac) * abs(chl_lo) / frac
        ax1.set_ylim(ais_lo, ais_hi)
        ax2.set_ylim(chl_lo, chl_hi)

        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(bins_labels, fontsize=15)
        ax1.set_xlabel("Distance from Nearest Surge Cell", fontsize=15)

        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(handles1+handles2, labels1+labels2, loc="upper right", fontsize=13, frameon=True)
        ax1.set_title(f"Spatial Displacement Profile — {short_label}",
                      fontsize=17, fontweight="bold", pad=10)
        plt.tight_layout()
        path = os.path.join(FIG_DIR, f"distance_decay_{tag}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close()
        pr(f"  Saved: {path}")

        # ═══════════════════════════════════════════════════════════
        # FIGURE 2: Lag evolution (like Fig 2b)
        # ═══════════════════════════════════════════════════════════
        series = [
            (0, "0-50km — Intrusion zone",   "#E53935", "s", 9),
            (1, "60-100km — Relocation",     "#1E88E5", "o", 8),
            (2, "110-200km",                  "#43A047", "^", 8),
            (3, "210-500km — Far field",      "#9E9E9E", "D", 7),
        ]

        fig, ax = plt.subplots(1, 1, figsize=(13, 8))
        x_labels = ["Lead 2\n($t_s - 2$)", "Lead 1\n($t_s - 1$)", "Lag 0\n(surge)",
                     "Lag 1\n(+1 mo)", "Lag 2\n(+2 mo)", "Lag 3\n(+3 mo)"]
        x_vals = np.arange(6)

        for bi, label_s, color, marker, ms in series:
            means_h = [results[h]["means"][bi] for h in HORIZONS]
            ses_h = [results[h]["ses"][bi] for h in HORIZONS]
            ts_h = [results[h]["ts"][bi] for h in HORIZONS]

            ax.errorbar(x_vals, means_h, yerr=[1.96*s for s in ses_h],
                        marker=marker, markersize=ms, linewidth=2, capsize=4,
                        color=color, label=label_s, alpha=0.9)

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
        ax.set_xticklabels(x_labels, fontsize=15)
        ax.set_ylabel("Mean $\\Delta$AIS z-score", fontsize=17)
        ax.set_xlabel("Horizon Relative to Surge", fontsize=15)
        ax.set_title(f"Temporal Evolution — {short_label}",
                     fontsize=17, fontweight="bold", pad=10)
        ax.legend(loc="upper left", fontsize=13, frameon=True, framealpha=0.9)
        plt.tight_layout()
        path = os.path.join(FIG_DIR, f"lag_evolution_{tag}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close()
        pr(f"  Saved: {path}")

    pr(f"\nAll figures generated ({time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
