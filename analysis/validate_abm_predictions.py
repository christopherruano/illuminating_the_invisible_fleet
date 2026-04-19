#!/usr/bin/env python3
"""Empirical validation of minimal ABM predictions against real data.

ABM Predictions (from 13-parameter model):
  P1: Displacement magnitude increases with dark/AIS fleet ratio
  P2: Legal fishing retreats toward shore after dark surges
  P3: Legal fishing becomes spatially more concentrated after surges
  P4: Displacement is mediated by biomass depletion (CHL proxy)
  P5: Spatial exploration (cell spread) mitigates displacement

Each prediction is tested with:
  - Point estimate + clustered standard errors
  - Multiple specifications (lags, thresholds)
  - Falsification/placebo where applicable
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import statsmodels.api as sm
import time

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)

t0 = time.time()

# ─────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────
print("Loading data...")

# Cell-level merged (AIS + DFI + surge indicators), 33 EEZs
cell = pd.read_parquet(ROOT / "cell_ais_dfi_merged.parquet")
print(f"  cell_ais_dfi_merged: {len(cell):,} rows, {cell.eez_id.nunique()} EEZs")

# EEZ-month AIS
ais_eez = pd.read_parquet(ROOT / "ais_eez_month.parquet")
print(f"  ais_eez_month: {len(ais_eez):,} rows, {ais_eez.eez_id.nunique()} EEZs")

# Dark detections EEZ-month
dark_eez = pd.read_parquet(ROOT / "dark_detections_eez_month.parquet")
print(f"  dark_detections_eez_month: {len(dark_eez):,} rows")

# Distance to shore — from one month of cell_indices
idx_files = sorted((ROOT / "cell_indices_month").glob("cell_indices_*.parquet"))
if idx_files:
    dist_df = pd.read_parquet(idx_files[0], columns=["i_lat", "i_lon", "distance_to_shore_km"])
    print(f"  distance_to_shore: {len(dist_df):,} cells from {idx_files[0].name}")
else:
    dist_df = None
    print("  WARNING: no cell_indices_month files found")

# CHL (load mean across all months for each cell)
chl_files = sorted((ROOT / "chl_monthly_grid").glob("*.parquet"))
print(f"  CHL files: {len(chl_files)}")

print(f"  Data loaded in {time.time()-t0:.1f}s")

# ─────────────────────────────────────────────────────────────
# HELPER: OLS with clustered SEs
# ─────────────────────────────────────────────────────────────
def ols_cluster(y, X, cluster_ids, add_const=True):
    """OLS regression with cluster-robust standard errors.
    Returns dict with beta, se, t, p, n, n_clusters, r2.
    """
    mask = y.notna() & X.notna().all(axis=1)
    y, X, cl = y[mask].values, X[mask].values, cluster_ids[mask].values
    if add_const:
        X = np.column_stack([np.ones(len(X)), X])
    try:
        model = sm.OLS(y, X).fit(
            cov_type="cluster", cov_kwds={"groups": cl}, use_t=True
        )
        # Return results for the LAST column (the variable of interest)
        k = X.shape[1] - 1  # last covariate index
        return {
            "beta": model.params[k],
            "se": model.bse[k],
            "t": model.tvalues[k],
            "p": model.pvalues[k],
            "n": int(model.nobs),
            "n_clusters": len(np.unique(cl)),
            "r2": model.rsquared,
        }
    except Exception as e:
        return {"beta": np.nan, "se": np.nan, "t": np.nan, "p": np.nan,
                "n": 0, "n_clusters": 0, "r2": np.nan, "error": str(e)}


def ols_multi(y, X_df, cluster_ids):
    """OLS with multiple regressors. Returns full model summary dict."""
    mask = y.notna() & X_df.notna().all(axis=1)
    y_c, X_c, cl = y[mask].values, X_df[mask].values, cluster_ids[mask].values
    X_c = np.column_stack([np.ones(len(X_c)), X_c])
    names = ["const"] + list(X_df.columns)
    try:
        model = sm.OLS(y_c, X_c).fit(
            cov_type="cluster", cov_kwds={"groups": cl}, use_t=True
        )
        results = {}
        for i, name in enumerate(names):
            results[name] = {
                "beta": model.params[i], "se": model.bse[i],
                "t": model.tvalues[i], "p": model.pvalues[i],
            }
        results["_model"] = {"n": int(model.nobs), "r2": model.rsquared,
                             "n_clusters": len(np.unique(cl))}
        return results
    except Exception as e:
        return {"_error": str(e)}


# ─────────────────────────────────────────────────────────────
# PREP: Compute EEZ-level fleet ratio (dark/AIS)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("COMPUTING FLEET RATIOS")
print("="*70)

# Mean dark detections per EEZ-month
dark_agg = dark_eez.groupby("eez_id").agg(
    mean_dark=("total_dark_detections", "mean"),
    total_dark=("total_dark_detections", "sum"),
    mean_sar_dark=("sar_detect_dark_fishing", "mean"),
).reset_index()

# Mean AIS effort per EEZ-month
ais_agg = ais_eez.groupby("eez_id").agg(
    mean_ais_hours=("ais_fishing_hours", "mean"),
    total_ais_hours=("ais_fishing_hours", "sum"),
    mean_ais_vessels=("ais_n_vessels", "mean"),
    mean_ais_cells=("ais_n_cells_active", "mean"),
).reset_index()

# Merge and compute ratio
fleet = dark_agg.merge(ais_agg, on="eez_id", how="inner")
fleet["dark_ais_ratio"] = fleet["mean_dark"] / fleet["mean_ais_hours"].clip(lower=1)
fleet["dark_vessel_ratio"] = fleet["mean_dark"] / fleet["mean_ais_vessels"].clip(lower=1)

# Only keep EEZs that are also in the cell-level displacement data
cell_eezs = set(cell.eez_id.unique())
fleet = fleet[fleet.eez_id.isin(cell_eezs)].copy()
print(f"Fleet ratios computed for {len(fleet)} EEZs (intersection of dark + AIS + cell data)")

# Terciles of dark/AIS ratio
fleet["ratio_tercile"] = pd.qcut(fleet["dark_ais_ratio"], 3, labels=["Low", "Mid", "High"])
print(f"\nFleet ratio terciles (dark detections / AIS hours):")
for t in ["Low", "Mid", "High"]:
    sub = fleet[fleet.ratio_tercile == t]
    print(f"  {t}: n={len(sub)} EEZs, ratio range [{sub.dark_ais_ratio.min():.4f}, {sub.dark_ais_ratio.max():.4f}]")

# Merge ratio into cell-level data
cell = cell.merge(fleet[["eez_id", "dark_ais_ratio", "dark_vessel_ratio", "ratio_tercile"]],
                  on="eez_id", how="left")

# ─────────────────────────────────────────────────────────────
# MERGE: Distance to shore
# ─────────────────────────────────────────────────────────────
if dist_df is not None:
    cell = cell.merge(dist_df, on=["i_lat", "i_lon"], how="left")
    print(f"\nDistance to shore merged: {cell.distance_to_shore_km.notna().sum():,} / {len(cell):,} cells have distance")

# ─────────────────────────────────────────────────────────────
# P1: FLEET RATIO × DISPLACEMENT INTERACTION
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("P1: FLEET RATIO AMPLIFIES DISPLACEMENT")
print("="*70)
print("ABM prediction: Higher dark/AIS ratio → stronger displacement (β more negative)")

# Subset to rows with valid surge + response
work = cell.dropna(subset=["surge", "d_ais_z", "dark_ais_ratio"]).copy()
print(f"Working sample: {len(work):,} rows, {work.eez_id.nunique()} EEZs")

# Standardize dark_ais_ratio for interpretability
work["ratio_z"] = (work["dark_ais_ratio"] - work["dark_ais_ratio"].mean()) / work["dark_ais_ratio"].std()

# --- P1a: Interaction regression ---
# Δ(AIS_z) = β₁·Surge + β₂·(Surge × DarkRatio_z) + ε, clustered by EEZ
print("\n--- P1a: Interaction regression (lag 2) ---")
for lag_col, lag_name in [("surge", "lag0"), ("surge_lag1", "lag1"), ("surge_lag2", "lag2")]:
    if lag_col not in work.columns:
        continue
    sub = work.dropna(subset=[lag_col, "d_ais_z"])
    X = pd.DataFrame({
        "surge": sub[lag_col].astype(float),
        "surge_x_ratio": sub[lag_col].astype(float) * sub["ratio_z"],
    })
    res = ols_multi(sub["d_ais_z"], X, sub["eez_id"])
    if "_error" not in res:
        s = res["surge"]
        ix = res["surge_x_ratio"]
        m = res["_model"]
        print(f"  {lag_name}: surge β={s['beta']:+.4f} (t={s['t']:.2f}, p={s['p']:.1e})"
              f"  interaction β={ix['beta']:+.4f} (t={ix['t']:.2f}, p={ix['p']:.1e})"
              f"  n={m['n']:,}, R²={m['r2']:.4f}")

# --- P1b: Within-tercile regressions ---
print("\n--- P1b: Displacement by fleet-ratio tercile (lag 2) ---")
tercile_results = []
for tercile in ["Low", "Mid", "High"]:
    sub = work[work.ratio_tercile == tercile].dropna(subset=["surge_lag2", "d_ais_z"])
    if len(sub) < 100:
        continue
    res = ols_cluster(sub["d_ais_z"], sub[["surge_lag2"]].astype(float), sub["eez_id"])
    tercile_results.append({"tercile": tercile, **res})
    print(f"  {tercile}: β={res['beta']:+.4f} (t={res['t']:.2f}, p={res['p']:.1e}), "
          f"n={res['n']:,}, EEZs={res['n_clusters']}")

# --- P1c: Continuous interaction across all lags ---
print("\n--- P1c: Interaction across lags 1-5 ---")
interaction_results = []
for lag in range(1, 6):
    lag_col = f"surge_lag{lag}"
    if lag_col not in work.columns:
        continue
    sub = work.dropna(subset=[lag_col, "d_ais_z"])
    X = pd.DataFrame({
        "surge": sub[lag_col].astype(float),
        "surge_x_ratio": sub[lag_col].astype(float) * sub["ratio_z"],
    })
    res = ols_multi(sub["d_ais_z"], X, sub["eez_id"])
    if "_error" not in res:
        ix = res["surge_x_ratio"]
        interaction_results.append({
            "lag": lag, "beta_interaction": ix["beta"],
            "t_interaction": ix["t"], "p_interaction": ix["p"],
            "beta_surge": res["surge"]["beta"], "t_surge": res["surge"]["t"],
        })
        print(f"  lag{lag}: surge β={res['surge']['beta']:+.4f} (t={res['surge']['t']:.2f})"
              f"  interaction β={ix['beta']:+.4f} (t={ix['t']:.2f}, p={ix['p']:.3f})")


# ─────────────────────────────────────────────────────────────
# P2: DISTANCE RETREAT TOWARD SHORE
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("P2: FISHING RETREATS TOWARD SHORE AFTER SURGE")
print("="*70)
print("ABM prediction: After surge, legal fishing moves closer to shore (dock)")

if "distance_to_shore_km" in cell.columns:
    # Compute change in distance-weighted AIS presence
    # For each cell-month: AIS_hours × distance_to_shore → weighted mean distance per EEZ-month
    dist_work = cell.dropna(subset=["ais_fishing_hours", "distance_to_shore_km", "surge"]).copy()
    dist_work = dist_work[dist_work.ais_fishing_hours > 0]

    # EEZ-month weighted mean distance
    dist_work["hrs_x_dist"] = dist_work["ais_fishing_hours"] * dist_work["distance_to_shore_km"]
    eez_dist = dist_work.groupby(["eez_id", "year", "month"]).agg(
        total_hrs=("ais_fishing_hours", "sum"),
        sum_hrs_dist=("hrs_x_dist", "sum"),
        max_surge=("surge", "max"),
        mean_surge=("surge", "mean"),
        n_cells=("ais_fishing_hours", "count"),
    ).reset_index()
    eez_dist["wmean_dist"] = eez_dist["sum_hrs_dist"] / eez_dist["total_hrs"]
    eez_dist["log_wmean_dist"] = np.log(eez_dist["wmean_dist"].clip(lower=0.1))

    # Compute lags of surge within each EEZ
    eez_dist = eez_dist.sort_values(["eez_id", "year", "month"])
    for lag in range(1, 4):
        eez_dist[f"surge_lag{lag}"] = eez_dist.groupby("eez_id")["mean_surge"].shift(lag)

    # Compute change in distance
    eez_dist["d_log_dist"] = eez_dist.groupby("eez_id")["log_wmean_dist"].diff()
    eez_dist["d_dist"] = eez_dist.groupby("eez_id")["wmean_dist"].diff()

    print(f"EEZ-month distance panel: {len(eez_dist):,} rows, {eez_dist.eez_id.nunique()} EEZs")

    # --- P2a: Regression ---
    print("\n--- P2a: Δlog(distance) ~ surge_lag ---")
    for lag in range(1, 4):
        lag_col = f"surge_lag{lag}"
        sub = eez_dist.dropna(subset=[lag_col, "d_log_dist"])
        res = ols_cluster(sub["d_log_dist"], sub[[lag_col]], sub["eez_id"])
        direction = "TOWARD shore" if res["beta"] < 0 else "AWAY from shore"
        sig = "***" if res["p"] < 0.001 else "**" if res["p"] < 0.01 else "*" if res["p"] < 0.05 else ""
        print(f"  lag{lag}: β={res['beta']:+.4f} (t={res['t']:.2f}, p={res['p']:.3f}{sig}) → {direction}")
        print(f"         n={res['n']:,}, EEZs={res['n_clusters']}, R²={res['r2']:.4f}")

    # --- P2b: In km ---
    print("\n--- P2b: Δ(distance_km) ~ surge_lag ---")
    for lag in range(1, 4):
        lag_col = f"surge_lag{lag}"
        sub = eez_dist.dropna(subset=[lag_col, "d_dist"])
        res = ols_cluster(sub["d_dist"], sub[[lag_col]], sub["eez_id"])
        print(f"  lag{lag}: β={res['beta']:+.2f} km (t={res['t']:.2f}, p={res['p']:.3f})")

    # --- P2c: By fleet ratio tercile ---
    print("\n--- P2c: Distance retreat by fleet-ratio tercile ---")
    eez_dist = eez_dist.merge(fleet[["eez_id", "ratio_tercile"]], on="eez_id", how="left")
    for tercile in ["Low", "Mid", "High"]:
        sub = eez_dist[(eez_dist.ratio_tercile == tercile)].dropna(subset=["surge_lag2", "d_log_dist"])
        if len(sub) < 30:
            continue
        res = ols_cluster(sub["d_log_dist"], sub[["surge_lag2"]], sub["eez_id"])
        print(f"  {tercile}: β={res['beta']:+.4f} (t={res['t']:.2f}, p={res['p']:.3f}), EEZs={res['n_clusters']}")
else:
    print("  SKIPPED: no distance_to_shore_km available")


# ─────────────────────────────────────────────────────────────
# P3: SPATIAL CONCENTRATION (HHI)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("P3: SPATIAL CONCENTRATION INCREASES AFTER SURGE")
print("="*70)
print("ABM prediction: Legal fleet concentrates into fewer cells (higher HHI)")

# Compute HHI of AIS fishing hours across cells within each EEZ-month
hhi_work = cell[cell.ais_fishing_hours > 0].copy()
eez_hrs = hhi_work.groupby(["eez_id", "year", "month"])["ais_fishing_hours"].sum().rename("eez_total_hrs")
hhi_work = hhi_work.merge(eez_hrs, on=["eez_id", "year", "month"])
hhi_work["share"] = hhi_work["ais_fishing_hours"] / hhi_work["eez_total_hrs"]
hhi_work["share_sq"] = hhi_work["share"] ** 2

hhi_eez = hhi_work.groupby(["eez_id", "year", "month"]).agg(
    hhi=("share_sq", "sum"),
    n_cells=("share", "count"),
    mean_surge=("surge", "mean"),
).reset_index()
hhi_eez["log_hhi"] = np.log(hhi_eez["hhi"].clip(lower=1e-6))

# Lags
hhi_eez = hhi_eez.sort_values(["eez_id", "year", "month"])
for lag in range(1, 4):
    hhi_eez[f"surge_lag{lag}"] = hhi_eez.groupby("eez_id")["mean_surge"].shift(lag)
hhi_eez["d_log_hhi"] = hhi_eez.groupby("eez_id")["log_hhi"].diff()
hhi_eez["d_hhi"] = hhi_eez.groupby("eez_id")["hhi"].diff()
hhi_eez["d_n_cells"] = hhi_eez.groupby("eez_id")["n_cells"].diff()

print(f"HHI panel: {len(hhi_eez):,} rows, {hhi_eez.eez_id.nunique()} EEZs")
print(f"Mean HHI: {hhi_eez.hhi.mean():.4f}, mean cells: {hhi_eez.n_cells.mean():.1f}")

# --- P3a: Regression ---
print("\n--- P3a: Δlog(HHI) ~ surge_lag ---")
for lag in range(1, 4):
    lag_col = f"surge_lag{lag}"
    sub = hhi_eez.dropna(subset=[lag_col, "d_log_hhi"])
    res = ols_cluster(sub["d_log_hhi"], sub[[lag_col]], sub["eez_id"])
    direction = "MORE concentrated" if res["beta"] > 0 else "MORE dispersed"
    sig = "***" if res["p"] < 0.001 else "**" if res["p"] < 0.01 else "*" if res["p"] < 0.05 else ""
    print(f"  lag{lag}: β={res['beta']:+.4f} (t={res['t']:.2f}, p={res['p']:.3f}{sig}) → {direction}")

# --- P3b: Δ(unique cells) ~ surge_lag ---
print("\n--- P3b: Δ(unique cells) ~ surge_lag ---")
for lag in range(1, 4):
    lag_col = f"surge_lag{lag}"
    sub = hhi_eez.dropna(subset=[lag_col, "d_n_cells"])
    res = ols_cluster(sub["d_n_cells"], sub[[lag_col]], sub["eez_id"])
    direction = "FEWER cells" if res["beta"] < 0 else "MORE cells"
    sig = "***" if res["p"] < 0.001 else "**" if res["p"] < 0.01 else "*" if res["p"] < 0.05 else ""
    print(f"  lag{lag}: β={res['beta']:+.2f} cells (t={res['t']:.2f}, p={res['p']:.3f}{sig}) → {direction}")


# ─────────────────────────────────────────────────────────────
# P4: DEPLETION CHANNEL (CHL MEDIATION)
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("P4: DEPLETION CHANNEL — CHL AS BIOMASS PROXY")
print("="*70)
print("ABM prediction: Dark fishing → depletes biomass → legal fleet leaves")
print("Test: (a) surge → ΔCHL, (b) ΔCHL → ΔAIS, (c) mediation significance")

# Load CHL data and merge with cell-level panel
# Build cell-month CHL panel from monthly files
if chl_files:
    # Sample a subset of CHL files (every 6th month for efficiency)
    chl_sample = chl_files[::6]
    print(f"  Loading {len(chl_sample)} CHL files (every 6th month)...")
    chl_parts = []
    for f in chl_sample:
        try:
            df = pd.read_parquet(f, columns=["i_lat", "i_lon", "year", "month", "chl_mean"])
            chl_parts.append(df)
        except Exception:
            pass
    if chl_parts:
        chl_panel = pd.concat(chl_parts, ignore_index=True)
        print(f"  CHL panel: {len(chl_panel):,} rows")

        # Merge CHL into cell-level data (on i_lat, i_lon, year, month)
        cell_chl = cell.merge(chl_panel, on=["i_lat", "i_lon", "year", "month"], how="inner")
        cell_chl["log_chl"] = np.log(cell_chl["chl_mean"].clip(lower=0.001))
        print(f"  Merged cell+CHL: {len(cell_chl):,} rows")

        if len(cell_chl) > 1000:
            # (a) Surge → ΔCHL
            cell_chl = cell_chl.sort_values(["eez_id", "i_lat", "i_lon", "year", "month"])
            cell_chl["d_log_chl"] = cell_chl.groupby(["eez_id", "i_lat", "i_lon"])["log_chl"].diff()

            print("\n--- P4a: Δlog(CHL) ~ surge (does dark fishing deplete biomass?) ---")
            for lag_col, lag_name in [("surge", "lag0"), ("surge_lag1", "lag1"), ("surge_lag2", "lag2")]:
                if lag_col not in cell_chl.columns:
                    continue
                sub = cell_chl.dropna(subset=[lag_col, "d_log_chl"])
                if len(sub) < 100:
                    continue
                res = ols_cluster(sub["d_log_chl"], sub[[lag_col]].astype(float), sub["eez_id"])
                direction = "CHL DECLINES" if res["beta"] < 0 else "CHL INCREASES"
                sig = "***" if res["p"] < 0.001 else "**" if res["p"] < 0.01 else "*" if res["p"] < 0.05 else ""
                print(f"  {lag_name}: β={res['beta']:+.4f} (t={res['t']:.2f}, p={res['p']:.3f}{sig}) → {direction}")

            # (b) ΔCHL → ΔAIS
            print("\n--- P4b: ΔAIS ~ ΔCHL (does depletion drive displacement?) ---")
            sub = cell_chl.dropna(subset=["d_log_chl", "d_ais_z"])
            if len(sub) > 100:
                res = ols_cluster(sub["d_ais_z"], sub[["d_log_chl"]], sub["eez_id"])
                direction = "AIS follows CHL" if res["beta"] > 0 else "AIS opposes CHL"
                sig = "***" if res["p"] < 0.001 else "**" if res["p"] < 0.01 else "*" if res["p"] < 0.05 else ""
                print(f"  β={res['beta']:+.4f} (t={res['t']:.2f}, p={res['p']:.1e}{sig}) → {direction}")
                print(f"  n={res['n']:,}, EEZs={res['n_clusters']}")

            # (c) Mediation: controlling for CHL change attenuates surge coefficient
            print("\n--- P4c: Mediation — does controlling for ΔCHL attenuate surge effect? ---")
            sub = cell_chl.dropna(subset=["surge_lag2", "d_ais_z", "d_log_chl"])
            if len(sub) > 100:
                # Without mediator
                res_no = ols_cluster(sub["d_ais_z"], sub[["surge_lag2"]].astype(float), sub["eez_id"])
                # With mediator
                X_med = pd.DataFrame({
                    "surge_lag2": sub["surge_lag2"].astype(float),
                    "d_log_chl": sub["d_log_chl"],
                })
                res_med = ols_multi(sub["d_ais_z"], X_med, sub["eez_id"])
                if "_error" not in res_med:
                    b_no = res_no["beta"]
                    b_with = res_med["surge_lag2"]["beta"]
                    attenuation = (1 - b_with / b_no) * 100 if b_no != 0 else 0
                    print(f"  Without ΔCHL: surge β={b_no:+.4f} (t={res_no['t']:.2f})")
                    print(f"  With ΔCHL:    surge β={b_with:+.4f} (t={res_med['surge_lag2']['t']:.2f})")
                    print(f"  Attenuation:  {attenuation:+.1f}% of surge effect explained by CHL channel")
    else:
        print("  No CHL data loaded")
else:
    print("  No CHL files found")


# ─────────────────────────────────────────────────────────────
# P5: SPATIAL EXPLORATION MITIGATES DISPLACEMENT
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("P5: SPATIAL EXPLORATION MITIGATES DISPLACEMENT")
print("="*70)
print("ABM prediction: EEZs where fleet spreads to more cells after surge suffer less")
print("(LLM agents explored 2-3x more cells and suffered less displacement)")

# Compute EEZ-month cell spread and displacement
# Use ais_eez_month for cell counts, merge with dark surge indicator
surge_eez = cell.dropna(subset=["surge"]).groupby(["eez_id", "year", "month"]).agg(
    mean_surge=("surge", "mean"),
    max_surge=("surge", "max"),
    n_surge_cells=("surge", "count"),
).reset_index()

explore = ais_eez.merge(surge_eez, on=["eez_id", "year", "month"], how="inner")
explore = explore.sort_values(["eez_id", "year", "month"])

# Compute changes
explore["d_log_hrs"] = explore.groupby("eez_id")["ais_fishing_hours"].transform(
    lambda x: np.log(x.clip(lower=1)).diff()
)
explore["d_cells"] = explore.groupby("eez_id")["ais_n_cells_active"].diff()
explore["d_log_cells"] = explore.groupby("eez_id")["ais_n_cells_active"].transform(
    lambda x: np.log(x.clip(lower=1)).diff()
)

# Lag the surge
for lag in range(1, 4):
    explore[f"surge_lag{lag}"] = explore.groupby("eez_id")["mean_surge"].shift(lag)
    explore[f"d_cells_lag{lag}"] = explore.groupby("eez_id")["d_cells"].shift(lag)

# Merge fleet ratio
explore = explore.merge(fleet[["eez_id", "ratio_tercile", "dark_ais_ratio"]], on="eez_id", how="left")

print(f"Exploration panel: {len(explore):,} rows, {explore.eez_id.nunique()} EEZs")

# --- P5a: Does cell spread change with surge? ---
print("\n--- P5a: Δ(cells) ~ surge (does fleet spread or contract?) ---")
for lag in range(1, 4):
    lag_col = f"surge_lag{lag}"
    sub = explore.dropna(subset=[lag_col, "d_cells"])
    res = ols_cluster(sub["d_cells"], sub[[lag_col]], sub["eez_id"])
    direction = "CONTRACTS" if res["beta"] < 0 else "EXPANDS"
    sig = "***" if res["p"] < 0.001 else "**" if res["p"] < 0.01 else "*" if res["p"] < 0.05 else ""
    print(f"  lag{lag}: β={res['beta']:+.2f} cells (t={res['t']:.2f}, p={res['p']:.3f}{sig}) → {direction}")

# --- P5b: Interaction — does spreading mitigate displacement? ---
print("\n--- P5b: Δlog(hours) ~ surge + surge×Δcells (does exploration help?) ---")
for lag in range(1, 4):
    surge_col = f"surge_lag{lag}"
    dcells_col = f"d_cells_lag{lag}"
    sub = explore.dropna(subset=[surge_col, dcells_col, "d_log_hrs"])
    if len(sub) < 50:
        continue
    # Standardize d_cells
    sub = sub.copy()
    sub["dcells_z"] = (sub[dcells_col] - sub[dcells_col].mean()) / max(sub[dcells_col].std(), 0.01)
    X = pd.DataFrame({
        "surge": sub[surge_col].astype(float),
        "surge_x_spread": sub[surge_col].astype(float) * sub["dcells_z"],
    })
    res = ols_multi(sub["d_log_hrs"], X, sub["eez_id"])
    if "_error" not in res:
        s = res["surge"]
        ix = res["surge_x_spread"]
        m = res["_model"]
        helps = "HELPS" if ix["beta"] > 0 else "HURTS"
        sig = "***" if ix["p"] < 0.001 else "**" if ix["p"] < 0.01 else "*" if ix["p"] < 0.05 else ""
        print(f"  lag{lag}: surge β={s['beta']:+.4f} (t={s['t']:.2f})"
              f"  spread interaction β={ix['beta']:+.4f} (t={ix['t']:.2f}, p={ix['p']:.3f}{sig}) → spreading {helps}")


# ─────────────────────────────────────────────────────────────
# P6: EEZ CLASSIFICATION — THREE DISPLACEMENT TYPES
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("P6: THREE DISPLACEMENT TYPES (ABM-predicted classification)")
print("="*70)
print("ABM predicts three types based on fleet ratio:")
print("  Type A (Philippines): ratio >> 1 → overwhelming displacement, structural")
print("  Type B (Guinea):      ratio ~ 1  → depletion damage, moderate")
print("  Type C (Chile):       ratio << 1 → spatial partition, gradual")

# Run per-EEZ displacement regression and correlate with fleet ratio
print("\n--- Per-EEZ displacement coefficients ---")
eez_betas = []
for eez_id in cell.eez_id.unique():
    sub = cell[(cell.eez_id == eez_id)].dropna(subset=["surge_lag2", "d_ais_z"])
    if len(sub) < 50:
        continue
    y = sub["d_ais_z"].values
    X = sm.add_constant(sub["surge_lag2"].astype(float).values)
    try:
        model = sm.OLS(y, X).fit()
        eez_betas.append({
            "eez_id": eez_id,
            "beta": model.params[1],
            "t": model.tvalues[1],
            "p": model.pvalues[1],
            "n": int(model.nobs),
        })
    except Exception:
        pass

eez_betas = pd.DataFrame(eez_betas)
eez_betas = eez_betas.merge(fleet[["eez_id", "dark_ais_ratio", "dark_vessel_ratio", "ratio_tercile",
                                    "mean_dark", "mean_ais_hours"]], on="eez_id", how="left")

print(f"Per-EEZ regressions: {len(eez_betas)} EEZs with sufficient data")

# Correlation: fleet ratio × displacement magnitude
if len(eez_betas) > 5:
    r_ratio, p_ratio = stats.pearsonr(eez_betas["dark_ais_ratio"], eez_betas["beta"])
    r_rank, p_rank = stats.spearmanr(eez_betas["dark_ais_ratio"], eez_betas["beta"])
    print(f"\n  Pearson r(ratio, β_displacement) = {r_ratio:+.3f} (p={p_ratio:.4f})")
    print(f"  Spearman ρ(ratio, β_displacement) = {r_rank:+.3f} (p={p_rank:.4f})")

    # Regression: β = α + γ·log(ratio) + ε
    valid = eez_betas.dropna(subset=["dark_ais_ratio", "beta"])
    valid = valid[valid.dark_ais_ratio > 0]
    log_ratio = np.log(valid["dark_ais_ratio"])
    X_r = sm.add_constant(log_ratio)
    model_r = sm.OLS(valid["beta"].values, X_r.values).fit()
    print(f"  β_displacement = {model_r.params[0]:+.4f} + {model_r.params[1]:+.4f}·log(ratio)")
    print(f"  γ t-stat: {model_r.tvalues[1]:.2f} (p={model_r.pvalues[1]:.4f})")
    direction = "MORE negative β (stronger displacement)" if model_r.params[1] < 0 else "LESS negative β (weaker displacement)"
    print(f"  Interpretation: Higher dark/AIS ratio → {direction}")

    # By tercile
    print("\n--- Displacement β by fleet-ratio tercile ---")
    for t in ["Low", "Mid", "High"]:
        sub = eez_betas[eez_betas.ratio_tercile == t]
        if len(sub) > 0:
            print(f"  {t}: mean β={sub.beta.mean():+.4f}, median β={sub.beta.median():+.4f}, "
                  f"n={len(sub)} EEZs, % significant (p<.05): {(sub.p < 0.05).mean()*100:.0f}%")


# ─────────────────────────────────────────────────────────────
# FALSIFICATION: Pre-incursion placebo
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("FALSIFICATION: Does fleet ratio predict displacement in PRE-PERIOD?")
print("="*70)
print("If fleet ratio drives displacement ONLY post-surge, it should be null pre-surge")

# Use early months (2017) as placebo period — before dark fishing intensified
early = cell[(cell.year <= 2018)]
late_data = cell[(cell.year >= 2020)]

for period_name, period_data in [("2017-2018 (early)", early), ("2020-2024 (late)", late_data)]:
    sub = period_data.dropna(subset=["surge_lag2", "d_ais_z", "dark_ais_ratio"])
    if len(sub) < 100:
        print(f"  {period_name}: insufficient data")
        continue
    sub = sub.copy()
    sub["ratio_z"] = (sub["dark_ais_ratio"] - sub["dark_ais_ratio"].mean()) / sub["dark_ais_ratio"].std()
    X = pd.DataFrame({
        "surge": sub["surge_lag2"].astype(float),
        "surge_x_ratio": sub["surge_lag2"].astype(float) * sub["ratio_z"],
    })
    res = ols_multi(sub["d_ais_z"], X, sub["eez_id"])
    if "_error" not in res:
        ix = res["surge_x_ratio"]
        sig = "***" if ix["p"] < 0.001 else "**" if ix["p"] < 0.01 else "*" if ix["p"] < 0.05 else ""
        print(f"  {period_name}: interaction β={ix['beta']:+.4f} (t={ix['t']:.2f}, p={ix['p']:.3f}{sig})")


# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SUMMARY: ABM PREDICTION VALIDATION")
print("="*70)

elapsed = time.time() - t0
print(f"\nTotal analysis time: {elapsed:.1f}s")

# Save per-EEZ results
eez_betas.to_parquet(OUT / "abm_validation_eez_betas.parquet", index=False)
if interaction_results:
    pd.DataFrame(interaction_results).to_parquet(OUT / "abm_validation_interaction.parquet", index=False)
print(f"\nResults saved to {OUT}/")
