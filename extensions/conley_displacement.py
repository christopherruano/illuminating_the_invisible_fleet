#!/usr/bin/env python3
"""
conley_displacement.py - Conley Spatial HAC Standard Errors for Displacement
============================================================================
Computes spatially-corrected standard errors for the headline displacement
regression:  delta_AIS_z(c,t) = beta * surge(c, t-2) + cell_FE + epsilon

Two levels:
  1. EEZ-level:  fast, uses existing EEZ-month panel
     - Centroids from cell_eez_lookup.parquet
     - Bandwidths: 500, 1000, 2000, 3000, 5000, 7500, 10000 km
  2. Cell-level:  KD-tree for neighbor lookup
     - Bandwidths: 50, 100, 200 km
     - Bartlett kernel: w(d) = max(0, 1 - d/bandwidth)
"""
import os, sys, gc, warnings
from time import time
import numpy as np
import pandas as pd
from scipy.spatial import KDTree

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def pr(*a, **kw):
    print(*a, **kw, flush=True)

def sig(t):
    return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def eez_level_conley():
    pr("=" * 70)
    pr("PART 1: EEZ-LEVEL CONLEY SPATIAL HAC")
    pr("=" * 70)

    v2 = pd.read_parquet(os.path.join(ROOT, "dfi_v2_eez_month.parquet"))
    ais = pd.read_parquet(os.path.join(ROOT, "ais_eez_month.parquet"))

    v2["eez_id"] = v2["eez_id"].astype(int)
    ais["eez_id"] = ais["eez_id"].astype(int)
    ais["yyyymm"] = ais["yyyymm"].astype(int)
    v2["yyyymm"] = v2["yyyymm"].astype(int)

    panel = v2.merge(
        ais[["eez_id", "year", "month", "ais_fishing_hours"]],
        on=["eez_id", "year", "month"], how="inner",
    )
    panel = panel.sort_values(["eez_id", "yyyymm"]).reset_index(drop=True)
    n_eez_raw = panel["eez_id"].nunique()
    pr("Merged panel: {:,} rows, {} EEZs".format(len(panel), n_eez_raw))

    emo = panel.groupby("eez_id")["yyyymm"].nunique()
    good_eez = set(emo[emo >= 24].index)
    panel = panel[panel["eez_id"].isin(good_eez)].copy()
    pr("After >=24 month filter: {} EEZs".format(panel["eez_id"].nunique()))

    g = panel.groupby("eez_id")["ais_fishing_hours"]
    panel["ais_mean"] = g.transform("mean")
    panel["ais_std"] = g.transform("std").replace(0, np.nan)
    panel["ais_z"] = (panel["ais_fishing_hours"] - panel["ais_mean"]) / panel["ais_std"]
    panel["d_ais_z"] = panel.groupby("eez_id")["ais_z"].diff()

    dfi_med = panel.groupby("eez_id")["dfi_v2_fixed_mean"].transform("median")
    panel["surge"] = (panel["dfi_v2_fixed_mean"] > dfi_med).astype(float)
    panel["surge_lag2"] = panel.groupby("eez_id")["surge"].shift(2)
    panel["d_ais_z_lag1"] = panel.groupby("eez_id")["d_ais_z"].shift(1)

    reg = panel[["eez_id", "d_ais_z", "surge_lag2", "d_ais_z_lag1"]].dropna().copy()
    pr("Regression sample: {:,} obs, {} EEZs".format(len(reg), reg["eez_id"].nunique()))

    for col in ["d_ais_z", "surge_lag2", "d_ais_z_lag1"]:
        reg[col] = reg[col] - reg.groupby("eez_id")[col].transform("mean")

    y = reg["d_ais_z"].values
    X = reg[["surge_lag2", "d_ais_z_lag1"]].values
    eez_ids = reg["eez_id"].values
    n, k = X.shape

    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    s2 = (resid @ resid) / (n - k)
    ols_se = np.sqrt(np.diag(s2 * XtX_inv))
    ols_t = beta / ols_se

    pr("")
    pr("OLS: beta = {:+.6f}, SE = {:.6f}, t = {:+.2f}{}".format(
        beta[0], ols_se[0], ols_t[0], sig(ols_t[0])))
    pr("     (d_ais_z_lag1: beta = {:+.6f}, t = {:+.2f})".format(beta[1], ols_t[1]))

    # EEZ-clustered SE (Liang-Zeger)
    unique_eez = np.unique(eez_ids)
    n_clusters = len(unique_eez)
    meat_cluster = np.zeros((k, k))
    for eez in unique_eez:
        mask = eez_ids == eez
        Xi = X[mask]
        ei = resid[mask]
        score = Xi.T @ ei
        meat_cluster += np.outer(score, score)

    correction = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - k))
    V_cluster = correction * XtX_inv @ meat_cluster @ XtX_inv
    cluster_se = np.sqrt(np.diag(V_cluster))
    cluster_t = beta / cluster_se
    pr("EEZ-clustered: SE = {:.6f}, t = {:+.2f}{}".format(
        cluster_se[0], cluster_t[0], sig(cluster_t[0])))

    # EEZ centroids
    eez_lookup = pd.read_parquet(os.path.join(ROOT, "eezs", "cell_eez_lookup.parquet"))
    centroids = eez_lookup.groupby("eez_id").agg(
        lat=("cell_ll_lat", "mean"), lon=("cell_ll_lon", "mean")
    ).reset_index()
    centroid_dict = {int(r["eez_id"]): (r["lat"], r["lon"]) for _, r in centroids.iterrows()}
    pr("")
    pr("EEZ centroids computed for {} EEZs".format(len(centroid_dict)))

    obs_lat = np.array([centroid_dict.get(e, (np.nan, np.nan))[0] for e in eez_ids])
    obs_lon = np.array([centroid_dict.get(e, (np.nan, np.nan))[1] for e in eez_ids])
    valid_coords = np.isfinite(obs_lat) & np.isfinite(obs_lon)
    pr("Observations with valid coords: {:,} / {:,}".format(valid_coords.sum(), len(obs_lat)))

    if valid_coords.sum() < len(obs_lat):
        y = y[valid_coords]
        X = X[valid_coords]
        resid = resid[valid_coords]
        eez_ids = eez_ids[valid_coords]
        n = len(y)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        XtX_inv = np.linalg.inv(X.T @ X)
        s2 = (resid @ resid) / (n - k)
        ols_se = np.sqrt(np.diag(s2 * XtX_inv))
        ols_t = beta / ols_se
        pr("Re-estimated on valid coords: n={}, beta={:+.6f}, t={:+.2f}".format(n, beta[0], ols_t[0]))

    # Pairwise EEZ centroid distances
    unique_eez_list = np.unique(eez_ids)
    n_eez = len(unique_eez_list)
    eez_lats = np.array([centroid_dict.get(e, (0, 0))[0] for e in unique_eez_list])
    eez_lons = np.array([centroid_dict.get(e, (0, 0))[1] for e in unique_eez_list])

    pr("Computing pairwise EEZ centroid distances...")
    eez_coords_rad = np.column_stack([np.radians(eez_lats), np.radians(eez_lons)])
    dist_eez = np.zeros((n_eez, n_eez))
    R_earth = 6371.0
    for i in range(n_eez):
        lat1, lon1 = eez_coords_rad[i]
        dlat = eez_coords_rad[:, 0] - lat1
        dlon = eez_coords_rad[:, 1] - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(eez_coords_rad[:, 0]) * np.sin(dlon / 2) ** 2
        dist_eez[i] = R_earth * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    pr("Pairwise distances: {}x{}, range [{:.0f}, {:.0f}] km".format(
        n_eez, n_eez, dist_eez[dist_eez > 0].min(), dist_eez.max()))

    # Conley HAC scores per EEZ
    eez_scores = {}
    for eez in unique_eez_list:
        mask = eez_ids == eez
        eez_scores[eez] = X[mask].T @ resid[mask]

    bandwidths_eez = [500, 1000, 2000, 3000, 5000, 7500, 10000]

    pr("")
    pr("{:>8s}  {:>10s}  {:>10s}  {:>10s}  {:>10s}".format(
        "BW (km)", "Conley SE", "Conley t", "vs OLS t", "vs Clust t"))
    pr("-" * 55)

    results_eez = []
    for bw in bandwidths_eez:
        W = np.maximum(0, 1 - dist_eez / bw)
        meat_conley = np.zeros((k, k))
        for i, eez_i in enumerate(unique_eez_list):
            si = eez_scores[eez_i]
            for j, eez_j in enumerate(unique_eez_list):
                w = W[i, j]
                if w > 0:
                    meat_conley += w * np.outer(si, eez_scores[eez_j])

        V_conley = XtX_inv @ meat_conley @ XtX_inv
        conley_se = np.sqrt(np.diag(V_conley))
        conley_t = beta / conley_se

        results_eez.append({
            "bw_km": bw, "conley_se": conley_se[0], "conley_t": conley_t[0],
            "ols_t": ols_t[0], "cluster_t": cluster_t[0],
        })
        pr("{:>8d}  {:>10.6f}  {:>+10.2f}{:3s}  {:>+10.2f}  {:>+10.2f}".format(
            bw, conley_se[0], conley_t[0], sig(conley_t[0]), ols_t[0], cluster_t[0]))

    pr("")
    pr("--- EEZ-LEVEL SUMMARY ---")
    pr("Beta (surge_lag2): {:+.6f}".format(beta[0]))
    pr("OLS SE: {:.6f}  -> t = {:+.2f}{}".format(ols_se[0], ols_t[0], sig(ols_t[0])))
    pr("EEZ-clustered SE: {:.6f}  -> t = {:+.2f}{}".format(cluster_se[0], cluster_t[0], sig(cluster_t[0])))
    pr("Conley (1000km): {:.6f}  -> t = {:+.2f}{}".format(
        results_eez[1]["conley_se"], results_eez[1]["conley_t"], sig(results_eez[1]["conley_t"])))
    pr("Conley (5000km): {:.6f}  -> t = {:+.2f}{}".format(
        results_eez[4]["conley_se"], results_eez[4]["conley_t"], sig(results_eez[4]["conley_t"])))

    return results_eez, beta[0]


def cell_level_conley(n_sample=50000, seed=42):
    pr("")
    pr("=" * 70)
    pr("PART 2: CELL-LEVEL CONLEY SPATIAL HAC (KD-tree)")
    pr("=" * 70)

    merged_path = os.path.join(ROOT, "cell_ais_dfi_merged.parquet")
    if not os.path.exists(merged_path):
        pr("ERROR: cell_ais_dfi_merged.parquet not found")
        return None, None, None

    pr("Loading cell_ais_dfi_merged.parquet...")
    df = pd.read_parquet(merged_path)
    pr("Raw: {:,} rows".format(len(df)))

    reg = df[["eez_id", "i_lat", "i_lon", "d_ais_z", "surge_lag2", "d_ais_z_lag1"]].dropna().copy()
    n_full = len(reg)
    n_cells_full = reg.groupby(["i_lat", "i_lon"]).ngroups
    n_eez_full = reg["eez_id"].nunique()
    pr("Regression sample: {:,} obs, {:,} cells, {} EEZs".format(n_full, n_cells_full, n_eez_full))

    reg["lat"] = reg["i_lat"].values.astype(float) / 10.0
    reg["lon"] = reg["i_lon"].values.astype(float) / 10.0

    # Cell FE demeaning
    cell_key = reg["i_lat"].astype(str) + "_" + reg["i_lon"].astype(str)
    for col in ["d_ais_z", "surge_lag2", "d_ais_z_lag1"]:
        reg[col] = reg[col] - reg.groupby(cell_key)[col].transform("mean")

    y_full = reg["d_ais_z"].values
    X_full = reg[["surge_lag2", "d_ais_z_lag1"]].values
    eez_full = reg["eez_id"].values
    n, k_vars = X_full.shape

    beta_full = np.linalg.lstsq(X_full, y_full, rcond=None)[0]
    resid_full = y_full - X_full @ beta_full
    XtX_inv_full = np.linalg.inv(X_full.T @ X_full)
    s2_full = (resid_full @ resid_full) / (n - k_vars)
    ols_se_full = np.sqrt(np.diag(s2_full * XtX_inv_full))
    ols_t_full = beta_full / ols_se_full

    pr("")
    pr("Full sample OLS: beta = {:+.6f}, SE = {:.6f}, t = {:+.2f}{}".format(
        beta_full[0], ols_se_full[0], ols_t_full[0], sig(ols_t_full[0])))

    # EEZ-clustered SE
    unique_eez_c = np.unique(eez_full)
    n_clusters_c = len(unique_eez_c)
    meat_cluster_c = np.zeros((k_vars, k_vars))
    for eez in unique_eez_c:
        mask = eez_full == eez
        Xi = X_full[mask]
        ei = resid_full[mask]
        score = Xi.T @ ei
        meat_cluster_c += np.outer(score, score)

    corr_c = (n_clusters_c / (n_clusters_c - 1)) * ((n - 1) / (n - k_vars))
    V_cluster_c = corr_c * XtX_inv_full @ meat_cluster_c @ XtX_inv_full
    cluster_se_c = np.sqrt(np.diag(V_cluster_c))
    cluster_t_c = beta_full / cluster_se_c
    pr("EEZ-clustered:   SE = {:.6f}, t = {:+.2f}{}".format(
        cluster_se_c[0], cluster_t_c[0], sig(cluster_t_c[0])))

    # Sampling
    unique_cells = reg[["i_lat", "i_lon"]].drop_duplicates()
    n_unique_cells = len(unique_cells)
    pr("")
    pr("Unique cells: {:,}".format(n_unique_cells))

    if n_unique_cells > n_sample:
        pr("Sampling {:,} cells (seed={})...".format(n_sample, seed))
        rng = np.random.RandomState(seed)
        sample_idx = rng.choice(n_unique_cells, n_sample, replace=False)
        sample_cells = unique_cells.iloc[sample_idx]
    else:
        pr("Using all {:,} cells (below sample threshold)".format(n_unique_cells))
        sample_cells = unique_cells
        n_sample = n_unique_cells

    sample_keys = set(
        zip(sample_cells["i_lat"].values, sample_cells["i_lon"].values)
    )
    mask_sample = np.array(
        [(int(lat), int(lon)) in sample_keys
         for lat, lon in zip(reg["i_lat"].values, reg["i_lon"].values)]
    )
    reg_s = reg[mask_sample].copy()
    pr("Sampled regression data: {:,} obs, {:,} cells".format(len(reg_s), n_sample))

    y_s = reg_s["d_ais_z"].values
    X_s = reg_s[["surge_lag2", "d_ais_z_lag1"]].values
    n_s, k_s = X_s.shape

    beta_s = np.linalg.lstsq(X_s, y_s, rcond=None)[0]
    resid_s = y_s - X_s @ beta_s
    XtX_inv_s = np.linalg.inv(X_s.T @ X_s)
    s2_s = (resid_s @ resid_s) / (n_s - k_s)
    ols_se_s = np.sqrt(np.diag(s2_s * XtX_inv_s))
    ols_t_s = beta_s / ols_se_s

    pr("Sampled OLS:     beta = {:+.6f}, SE = {:.6f}, t = {:+.2f}{}".format(
        beta_s[0], ols_se_s[0], ols_t_s[0], sig(ols_t_s[0])))

    # KD-tree on sampled cells
    sorted_keys = sorted(sample_keys)
    cell_ilats = np.array([c[0] for c in sorted_keys])
    cell_ilons = np.array([c[1] for c in sorted_keys])
    cell_lats = cell_ilats.astype(float) / 10.0
    cell_lons = cell_ilons.astype(float) / 10.0

    lat_rad = np.radians(cell_lats)
    lon_rad = np.radians(cell_lons)
    cart_coords = np.column_stack([
        np.cos(lat_rad) * np.cos(lon_rad),
        np.cos(lat_rad) * np.sin(lon_rad),
        np.sin(lat_rad),
    ])

    pr("")
    pr("Building KD-tree on cell coordinates...")
    tree = KDTree(cart_coords)

    cell_idx_map = {(int(ilat), int(ilon)): i
                    for i, (ilat, ilon) in enumerate(zip(cell_ilats, cell_ilons))}
    obs_cell_idx = np.array([
        cell_idx_map.get((int(ilat), int(ilon)), -1)
        for ilat, ilon in zip(reg_s["i_lat"].values, reg_s["i_lon"].values)
    ])

    n_cells_sampled = len(cell_idx_map)
    cell_scores = np.zeros((n_cells_sampled, k_s))
    xe = X_s * resid_s[:, np.newaxis]
    for idx in range(n_cells_sampled):
        mask = obs_cell_idx == idx
        if mask.any():
            cell_scores[idx] = xe[mask].sum(axis=0)

    pr("Cell scores computed: {:,} cells".format(n_cells_sampled))

    bandwidths_cell = [50, 100, 200]
    R_earth = 6371.0

    pr("")
    pr("{:>8s}  {:>10s}  {:>10s}  {:>10s}  {:>10s}  {:>12s}  {:>8s}".format(
        "BW (km)", "Conley SE", "Conley t", "vs OLS t", "vs Clust t", "Pairs", "Time (s)"))
    pr("-" * 75)

    results_cell = []
    for bw in bandwidths_cell:
        t0 = time()
        angle = bw / R_earth
        chord = 2 * np.sin(angle / 2)
        meat_conley = np.zeros((k_s, k_s))
        total_pairs = 0

        for i in range(n_cells_sampled):
            si = cell_scores[i]
            if np.all(si == 0):
                continue
            neighbors = tree.query_ball_point(cart_coords[i], chord)
            for j in neighbors:
                d = haversine_km(cell_lats[i], cell_lons[i], cell_lats[j], cell_lons[j])
                if d > bw:
                    continue
                w = max(0, 1 - d / bw)
                if w > 0:
                    meat_conley += w * np.outer(si, cell_scores[j])
                    if i != j:
                        total_pairs += 1

        V_conley = XtX_inv_s @ meat_conley @ XtX_inv_s
        conley_se = np.sqrt(np.diag(V_conley))
        conley_t = beta_s / conley_se
        elapsed = time() - t0

        results_cell.append({
            "bw_km": bw, "conley_se": conley_se[0], "conley_t": conley_t[0],
            "ols_t": ols_t_s[0], "cluster_t": cluster_t_c[0],
            "pairs": total_pairs, "time_s": elapsed,
        })
        pr("{:>8d}  {:>10.6f}  {:>+10.2f}{:3s}  {:>+10.2f}  {:>+10.2f}  {:>12,}  {:>8.1f}".format(
            bw, conley_se[0], conley_t[0], sig(conley_t[0]),
            ols_t_s[0], cluster_t_c[0], total_pairs, elapsed))

    pr("")
    pr("--- CELL-LEVEL SUMMARY ---")
    pr("Beta (surge_lag2): {:+.6f}  (full: {:+.6f})".format(beta_s[0], beta_full[0]))
    pr("Sample: {:,} cells, {:,} obs".format(n_sample, n_s))
    pr("OLS SE: {:.6f}  -> t = {:+.2f}{}".format(ols_se_s[0], ols_t_s[0], sig(ols_t_s[0])))
    pr("Full-sample OLS SE: {:.6f}  -> t = {:+.2f}{}".format(
        ols_se_full[0], ols_t_full[0], sig(ols_t_full[0])))
    pr("EEZ-clustered SE: {:.6f}  -> t = {:+.2f}{}".format(
        cluster_se_c[0], cluster_t_c[0], sig(cluster_t_c[0])))
    for r in results_cell:
        pr("Conley ({}km): {:.6f}  -> t = {:+.2f}{}".format(
            r["bw_km"], r["conley_se"], r["conley_t"], sig(r["conley_t"])))

    return results_cell, beta_s[0], beta_full[0]


def main():
    t_start = time()
    pr("=" * 70)
    pr("CONLEY SPATIAL HAC STANDARD ERRORS FOR DISPLACEMENT")
    pr("=" * 70)
    pr("Headline result: beta = -0.00422, t = -10.61 (227 EEZs, V2 cell-level)")
    pr("This script tests whether spatial autocorrelation in residuals")
    pr("inflates the OLS t-statistics.")
    pr("")

    results_eez, beta_eez = eez_level_conley()
    results_cell, beta_cell_sample, beta_cell_full = cell_level_conley(n_sample=50000, seed=42)

    pr("")
    pr("=" * 70)
    pr("FINAL SUMMARY: DOES DISPLACEMENT SURVIVE CONLEY CORRECTION?")
    pr("=" * 70)

    pr("")
    pr("EEZ-level (all EEZs with >=24 months):")
    pr("  Beta: {:+.6f}".format(beta_eez))
    for r in results_eez:
        star = sig(r["conley_t"])
        pr("  BW={:>5d}km:  Conley t = {:+.2f}{}".format(r["bw_km"], r["conley_t"], star))

    if results_cell:
        pr("")
        pr("Cell-level (33 EEZs, sampled cells):")
        pr("  Beta (sample): {:+.6f}  (full: {:+.6f})".format(beta_cell_sample, beta_cell_full))
        for r in results_cell:
            star = sig(r["conley_t"])
            pr("  BW={:>5d}km:  Conley t = {:+.2f}{}".format(r["bw_km"], r["conley_t"], star))

    pr("")
    pr("Total time: {:.0f}s".format(time() - t_start))


if __name__ == "__main__":
    main()
