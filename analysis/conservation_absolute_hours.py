#!/usr/bin/env python3
"""
Conservation test in ABSOLUTE AIS fishing hours (not z-scores).

Critique: summing unitless z-scores across distance bins doesn't prove that
absolute fishing effort is conserved — high-variance cells could mask asymmetric
hour changes. This script re-runs the conservation accounting using raw
first-differenced AIS fishing hours.

Output: prints the distance-bin × lag matrix in absolute hours, with
N-weighted sums and a conservation ratio.
"""
import os, sys, warnings
from time import time
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""

def forward_month(year, month, k):
    m = month + k
    y = year
    while m > 12: m -= 12; y += 1
    while m <= 0: m += 12; y -= 1
    return y, m

def backward_month(year, month, k):
    return forward_month(year, month, -k)


def main():
    t0 = time()

    # ── Load data ───────────────────────────────────────────────────────
    pr("Loading cell_ais_dfi_merged.parquet...")
    cols = ["eez_id", "i_lat", "i_lon", "year", "month",
            "ais_fishing_hours", "surge", "d_ais_z"]
    df = pd.read_parquet(os.path.join(ROOT, "cell_ais_dfi_merged.parquet"),
                         columns=cols)
    pr(f"  {len(df):,} rows, {df['eez_id'].nunique()} EEZs")

    # ── Compute first difference of absolute AIS hours within each cell ─
    pr("Computing Δ(AIS hours) within cells...")
    df = df.sort_values(["eez_id", "i_lat", "i_lon", "year", "month"])
    cell_key = (df["i_lat"].values.astype(np.int64) * 100000
                + df["i_lon"].values.astype(np.int64))
    df["cell_key"] = cell_key

    # First difference within cell (same cell, next month)
    df["d_hours"] = df.groupby("cell_key")["ais_fishing_hours"].diff()

    # Also deseasonalize: subtract cell × month-of-year mean
    pr("Deseasonalizing hours...")
    cell_mo_mean = df.groupby(["cell_key", "month"])["ais_fishing_hours"].transform("mean")
    df["hours_deseas"] = df["ais_fishing_hours"] - cell_mo_mean
    df["d_hours_deseas"] = df.groupby("cell_key")["hours_deseas"].diff()

    valid_hours = df["d_hours"].notna().sum()
    pr(f"  Valid Δ(hours): {valid_hours:,}")
    pr(f"  Mean hours: {df['ais_fishing_hours'].mean():.2f}, "
       f"SD: {df['ais_fishing_hours'].std():.2f}")
    pr(f"  Mean Δ(hours): {df['d_hours'].mean():.4f}, "
       f"SD(Δhours): {df['d_hours'].std():.2f}")

    # ── Build lookups ───────────────────────────────────────────────────
    pr("Building lookups...")
    eez_vals = df["eez_id"].values
    lat_vals = df["i_lat"].values
    lon_vals = df["i_lon"].values
    yr_vals = df["year"].values
    mo_vals = df["month"].values
    dh_vals = df["d_hours"].values
    dh_deseas_vals = df["d_hours_deseas"].values
    dz_vals = df["d_ais_z"].values
    surge_vals = df["surge"].values

    # Lookups: (eez, lat, lon, year, month) → value
    hours_lookup = {}
    hours_deseas_lookup = {}
    zscore_lookup = {}
    surge_events = []
    eez_cells = {}

    for i in range(len(df)):
        key = (int(eez_vals[i]), int(lat_vals[i]), int(lon_vals[i]),
               int(yr_vals[i]), int(mo_vals[i]))
        dh = dh_vals[i]
        if np.isfinite(dh):
            hours_lookup[key] = dh
        dhd = dh_deseas_vals[i]
        if np.isfinite(dhd):
            hours_deseas_lookup[key] = dhd
        dz = dz_vals[i]
        if np.isfinite(dz):
            zscore_lookup[key] = dz
        if surge_vals[i] == 1:
            surge_events.append(key)
        eid = int(eez_vals[i])
        if eid not in eez_cells:
            eez_cells[eid] = set()
        eez_cells[eid].add((int(lat_vals[i]), int(lon_vals[i])))

    pr(f"  hours_lookup: {len(hours_lookup):,}, surge_events: {len(surge_events):,}")
    del df
    pr(f"  Built in {time()-t0:.0f}s")

    # ── Group surges by EEZ-month ───────────────────────────────────────
    surge_by_eez_ym = {}
    for eid, slat, slon, syear, smonth in surge_events:
        key = (eid, syear, smonth)
        if key not in surge_by_eez_ym:
            surge_by_eez_ym[key] = []
        surge_by_eez_ym[key].append((slat, slon))

    pr(f"  {len(surge_by_eez_ym):,} surge EEZ-months")

    # ── Distance bins (same as paper) ───────────────────────────────────
    bin_edges = [(0, 5), (6, 10), (11, 20), (21, 50)]
    bin_labels = ["0-5", "6-10", "11-20", "21-50"]
    bin_km = ["~0-50km", "~60-100km", "~110-200km", "~210-500km"]
    bin_type = ["Intrusion", "Relocation", "Relocation", "Far"]

    # ── Run for leads -2, -1 and lags 0, 1, 2, 3 ───────────────────────
    horizons = [("Lead 2", -2), ("Lead 1", -1), ("Surge", 0),
                ("Lag 1", 1), ("Lag 2", 2), ("Lag 3", 3)]

    all_results = []

    for horizon_name, lag_k in horizons:
        pr(f"\n{'='*70}")
        pr(f"{horizon_name} (k={lag_k}): Δ(AIS hours) at t_s + {lag_k}")
        pr(f"{'='*70}")

        # Three measures: raw Δhours, deseasonalized Δhours, Δz-score (for comparison)
        bin_raw = {b: [] for b in range(len(bin_edges))}
        bin_deseas = {b: [] for b in range(len(bin_edges))}
        bin_z = {b: [] for b in range(len(bin_edges))}

        t1 = time()
        for idx, ((eid, syear, smonth), surge_locs) in enumerate(surge_by_eez_ym.items()):
            if idx % 1000 == 0 and idx > 0:
                pr(f"  EEZ-month {idx:,}/{len(surge_by_eez_ym):,} ({time()-t1:.0f}s)")

            ty, tm = forward_month(syear, smonth, lag_k)
            surge_arr = np.array(surge_locs, dtype=float)

            for clat, clon in eez_cells.get(eid, set()):
                dists = np.max(np.abs(surge_arr - [clat, clon]), axis=1)
                min_dist = int(np.min(dists))

                for b_idx, (lo, hi) in enumerate(bin_edges):
                    if lo <= min_dist <= hi:
                        look_key = (eid, clat, clon, ty, tm)
                        raw = hours_lookup.get(look_key)
                        if raw is not None:
                            bin_raw[b_idx].append(raw)
                        des = hours_deseas_lookup.get(look_key)
                        if des is not None:
                            bin_deseas[b_idx].append(des)
                        zv = zscore_lookup.get(look_key)
                        if zv is not None:
                            bin_z[b_idx].append(zv)
                        break

        pr(f"  Done in {time()-t1:.0f}s")

        # ── Print results ───────────────────────────────────────────────
        pr(f"\n  {'Bin':>8} {'Type':>11} {'N':>10}  "
           f"{'Δhrs(raw)':>10} {'N×Mean':>12}  "
           f"{'Δhrs(des)':>10} {'N×Mean':>12}  "
           f"{'Δz':>8} {'N×Mean':>10}")
        pr("  " + "-" * 105)

        total_n_raw = 0; total_wt_raw = 0.0
        total_n_des = 0; total_wt_des = 0.0
        total_n_z = 0; total_wt_z = 0.0

        for b_idx in range(len(bin_edges)):
            vals_raw = np.array(bin_raw[b_idx])
            vals_des = np.array(bin_deseas[b_idx])
            vals_z = np.array(bin_z[b_idx])

            n_raw = len(vals_raw)
            n_des = len(vals_des)
            n_z = len(vals_z)
            n_display = max(n_raw, n_z)

            if n_display < 10:
                continue

            mean_raw = np.mean(vals_raw) if n_raw > 0 else 0
            mean_des = np.mean(vals_des) if n_des > 0 else 0
            mean_z = np.mean(vals_z) if n_z > 0 else 0

            nxm_raw = mean_raw * n_raw
            nxm_des = mean_des * n_des
            nxm_z = mean_z * n_z

            total_n_raw += n_raw; total_wt_raw += nxm_raw
            total_n_des += n_des; total_wt_des += nxm_des
            total_n_z += n_z; total_wt_z += nxm_z

            pr(f"  {bin_labels[b_idx]:>8} {bin_type[b_idx]:>11} {n_display:>10,}  "
               f"{mean_raw:>+10.4f} {nxm_raw:>+12.1f}  "
               f"{mean_des:>+10.4f} {nxm_des:>+12.1f}  "
               f"{mean_z:>+8.4f} {nxm_z:>+10.1f}")

            all_results.append({
                "horizon": horizon_name, "k": lag_k,
                "bin": bin_labels[b_idx], "km": bin_km[b_idx],
                "type": bin_type[b_idx],
                "n": n_display,
                "mean_d_hours_raw": mean_raw,
                "nxmean_d_hours_raw": nxm_raw,
                "mean_d_hours_deseas": mean_des,
                "nxmean_d_hours_deseas": nxm_des,
                "mean_d_zscore": mean_z,
                "nxmean_d_zscore": nxm_z,
            })

        wm_raw = total_wt_raw / total_n_raw if total_n_raw > 0 else 0
        wm_des = total_wt_des / total_n_des if total_n_des > 0 else 0
        wm_z = total_wt_z / total_n_z if total_n_z > 0 else 0

        pr(f"\n  CONSERVATION TEST:")
        pr(f"    Δhours (raw):   N-weighted mean = {wm_raw:+.6f} hrs, "
           f"total N = {total_n_raw:,}, sum(N×M) = {total_wt_raw:+.1f}")
        pr(f"    Δhours (deseas): N-weighted mean = {wm_des:+.6f} hrs, "
           f"total N = {total_n_des:,}, sum(N×M) = {total_wt_des:+.1f}")
        pr(f"    Δz-score:        N-weighted mean = {wm_z:+.6f}, "
           f"total N = {total_n_z:,}, sum(N×M) = {total_wt_z:+.1f}")

    # ── Save results ────────────────────────────────────────────────────
    results_df = pd.DataFrame(all_results)
    out_path = os.path.join(ROOT, "analysis", "output",
                            "conservation_absolute_hours.parquet")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results_df.to_parquet(out_path, index=False)
    pr(f"\nResults saved to {out_path}")
    pr(f"Total runtime: {time()-t0:.0f}s")


if __name__ == "__main__":
    main()
