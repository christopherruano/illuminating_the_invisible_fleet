#!/usr/bin/env python3
"""
Ring × Lag table with Conley SEs.

Recomputes Analysis 1 but stores per-observation coordinates so we can
compute Conley spatial HAC SEs in addition to EEZ-clustered SEs.

This is the SURGE-CENTERED analysis: each surge contributes its ring-k
neighbors at lag-l. Cells near multiple surges contribute multiple times,
weighted by exposure intensity. This is the correct weighting for the
"fishing ground degradation" hypothesis.
"""
import os, sys, warnings
from time import time
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from within_eez_gravity import (
    load_data, build_lookups, forward_month, conley_se_mean, sig, pr
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def ring_lag_conley(surge_events, ais_lookup, eez_cells,
                    max_ring=5, max_lag=3):
    """Ring × Lag table with all 4 SE specifications.

    Extended to ring 5 (50km) and lag 3 to capture the full propagation.
    """
    pr(f"\n{'=' * 90}")
    pr(f"RING × LAG TABLE WITH CONLEY SEs (rings 0-{max_ring}, lags 0-{max_lag})")
    pr("=" * 90)
    pr("  Surge-centered: each surge contributes its ring-k neighbors at lag-l")
    pr("  Cells near multiple surges contribute proportionally (exposure-weighted)")

    # Pre-build EEZ cell sets and surge events grouped by EEZ
    t0 = time()
    n_surges = len(surge_events)

    # Collect per-observation data for each (ring, lag)
    # Lists of (value, eez_id, lat_deg, lon_deg)
    obs = {(r, l): {"vals": [], "eezs": [], "lats": [], "lons": []}
           for r in range(max_ring + 1) for l in range(max_lag + 1)}

    for idx, (eid, slat, slon, syear, smonth) in enumerate(surge_events):
        if idx % 10000 == 0 and idx > 0:
            pr(f"  Processing surge {idx:,}/{n_surges:,} ({time()-t0:.0f}s)")

        cells_in_eez = eez_cells.get(eid, set())

        for lag in range(max_lag + 1):
            ty, tm = forward_month(syear, smonth, lag)
            for ring in range(max_ring + 1):
                if ring == 0:
                    neighbors = [(slat, slon)]
                else:
                    neighbors = []
                    for di in range(-ring, ring + 1):
                        for dj in range(-ring, ring + 1):
                            if max(abs(di), abs(dj)) == ring:
                                neighbors.append((slat + di, slon + dj))

                for nlat, nlon in neighbors:
                    if (nlat, nlon) not in cells_in_eez:
                        continue
                    val = ais_lookup.get((eid, nlat, nlon, ty, tm))
                    if val is not None:
                        d = obs[(ring, lag)]
                        d["vals"].append(val)
                        d["eezs"].append(eid)
                        d["lats"].append(nlat / 10.0)
                        d["lons"].append(nlon / 10.0)

    pr(f"  Ring-lag computation done in {time()-t0:.0f}s")

    # Compute all SE specifications
    pr(f"\n  {'Ring':>4} {'Lag':>4} {'Mean':>10} {'N':>10} "
       f"{'Simple(t)':>11} {'CM-EEZ(t)':>11} {'Con50(t)':>11} {'Con100(t)':>11}")
    pr("  " + "-" * 85)

    results = []
    for ring in range(max_ring + 1):
        for lag in range(max_lag + 1):
            d = obs[(ring, lag)]
            vals = np.array(d["vals"])
            eezs = np.array(d["eezs"])
            lats = np.array(d["lats"])
            lons = np.array(d["lons"])
            n = len(vals)
            if n < 10:
                continue
            mean_val = np.mean(vals)

            # SE 1: Simple
            se_simple = np.std(vals, ddof=1) / np.sqrt(n)
            t_simple = mean_val / se_simple if se_simple > 0 else 0.0

            # SE 2: Cameron-Miller EEZ-clustered
            cluster_means = []
            for eid in np.unique(eezs):
                m = eezs == eid
                if m.sum() > 0:
                    cluster_means.append(np.mean(vals[m]))
            cluster_means = np.array(cluster_means)
            G = len(cluster_means)
            se_cl = (np.std(cluster_means, ddof=1) / np.sqrt(G)
                     if G > 1 else np.nan)
            t_cl = mean_val / se_cl if (se_cl and se_cl > 0) else 0.0

            # SE 3 & 4: Conley 50km, 100km
            conley = conley_se_mean(vals, lats, lons, bandwidths=[50, 100])
            se_c50 = conley[50]
            se_c100 = conley[100]
            t_c50 = mean_val / se_c50 if se_c50 > 0 else 0.0
            t_c100 = mean_val / se_c100 if se_c100 > 0 else 0.0

            results.append({
                "ring": ring, "lag": lag, "mean": mean_val, "n": n, "G": G,
                "t_simple": t_simple, "t_cl": t_cl,
                "t_c50": t_c50, "t_c100": t_c100,
                "se_simple": se_simple, "se_cl": se_cl,
                "se_c50": se_c50, "se_c100": se_c100,
            })
            pr(f"  {ring:>4} {lag:>4} {mean_val:>+10.5f} {n:>10,} "
               f"{t_simple:>+6.2f}{sig(t_simple):3s}  "
               f"{t_cl:>+6.2f}{sig(t_cl):3s}  "
               f"{t_c50:>+6.2f}{sig(t_c50):3s}  "
               f"{t_c100:>+6.2f}{sig(t_c100):3s}")

    # Summary: Conley 50km heatmap
    pr(f"\n  --- Conley 50km t-stat heatmap ---")
    pr(f"  {'Ring':>6}" + "".join(f"{'Lag '+str(l):>12}" for l in range(max_lag+1)))
    pr("  " + "-" * (6 + 12 * (max_lag + 1)))
    for ring in range(max_ring + 1):
        row = f"  {ring:>6}"
        for lag in range(max_lag + 1):
            match = [r for r in results if r["ring"] == ring and r["lag"] == lag]
            if match:
                t = match[0]["t_c50"]
                row += f"  {t:>+6.2f}{sig(t):3s}"
            else:
                row += f"  {'—':>9}"
        pr(row)

    return results


if __name__ == "__main__":
    t_start = time()
    df = load_data()
    ais_lookup, hrs_lookup, surge_events, eez_cells = build_lookups(df)
    del df
    results = ring_lag_conley(surge_events, ais_lookup, eez_cells,
                              max_ring=5, max_lag=3)
    pr(f"\nTotal wall time: {time()-t_start:.0f}s")
