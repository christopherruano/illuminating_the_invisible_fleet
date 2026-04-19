"""
Spatial Autocorrelation Robustness Tests for Moratorium TWFE
=============================================================
The moratorium TWFE (beta=+0.018, t=2.84, p=0.005) uses HC1 SEs with
only 4 treated EEZs (VNM, PHL, MYS, IDN). Neighboring SCS EEZs could
have correlated residuals. This script tests:

1. Moran's I on TWFE residuals
2. Wild cluster bootstrap (Webb 6-point) with 4 clusters
3. Block bootstrap by subregion (SCS vs broader East Asia)
4. Pairs cluster bootstrap (Cameron, Gelbach, Miller 2008)
5. Conley SEs with distance-based kernel
6. Year-by-year spatial robustness
7. Distance decay robustness

Key spec (from moratorium_deep_dive.py):
  - Panel: 4 SCS neighbors, n=432 (108 months x 4 EEZs)
  - DV: sar_rate (SAR dark fishing rate, levels)
  - Treatment: moratorium = I(month in {6,7,8})
  - FE: eez_id + year
  - Prior SE: HC1 robust
"""

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.spatial.distance import cdist
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

np.random.seed(20240224)

OUT = Path("/Users/chrisruano/Research/Thesis_redux/analysis/output")

# ── EEZ definitions ───────────────────────────────────────────────────
CHINA = 8486
SCS_NEIGHBORS = [8484, 8322, 8483, 8492]  # VNM, PHL, MYS, IDN

EEZ_NAMES = {
    8486: "China", 8484: "Vietnam", 8322: "Philippines",
    8483: "Malaysia", 8492: "Indonesia", 8327: "South Korea",
    8487: "Japan", 8321: "Taiwan",
}

# Approximate centroids (lat, lon) for distance computations
EEZ_CENTROIDS = {
    8484: (12.5, 109.5),   # Vietnam
    8322: (11.5, 120.0),   # Philippines
    8483: (5.0, 112.0),    # Malaysia (Borneo coast)
    8492: (0.0, 117.0),    # Indonesia
}

SCS_CLAIM_CENTER = (12.0, 113.0)

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))

DIST_TO_SCS = {eid: haversine_km(c[0], c[1], SCS_CLAIM_CENTER[0], SCS_CLAIM_CENTER[1])
               for eid, c in EEZ_CENTROIDS.items()}


# ── Load data ─────────────────────────────────────────────────────────
print("Loading data...")
dfi = pd.read_parquet("/Users/chrisruano/Research/Thesis_redux/dfi_eez_month.parquet")
dfi = dfi[dfi["min_dist"] == 0].copy()
dfi["eez_id"] = dfi["eez_id"].astype(int)

ais = pd.read_parquet("/Users/chrisruano/Research/Thesis_redux/ais_eez_month.parquet")
ais["eez_id"] = ais["eez_id"].astype(int)

scs = dfi[dfi["eez_id"].isin(SCS_NEIGHBORS)].copy()
scs["moratorium"] = scs["month"].isin([6, 7, 8]).astype(float)

print(f"SCS panel: {len(scs)} rows, {scs['eez_id'].nunique()} EEZs, "
      f"years {scs['year'].min()}-{scs['year'].max()}")
print()


# ── Helpers ───────────────────────────────────────────────────────────
def demean_twfe(y, fe1, fe2, n_iter=15):
    y = y.copy().astype(float)
    for _ in range(n_iter):
        y -= pd.Series(y).groupby(fe1).transform("mean").values
        y -= pd.Series(y).groupby(fe2).transform("mean").values
    return y


def get_twfe_residuals_and_beta(df, y_col, x_cols, fe1_col="eez_id", fe2_col="year"):
    """Return beta, SE(HC1), residuals, demeaned X, demeaned Y."""
    fe1 = df[fe1_col].values
    fe2 = df[fe2_col].values
    y_dm = demean_twfe(df[y_col].values, fe1, fe2)
    X_dm = np.column_stack([demean_twfe(df[x].values, fe1, fe2) for x in x_cols])
    betas, _, _, _ = np.linalg.lstsq(X_dm, y_dm, rcond=None)
    resid = y_dm - X_dm @ betas
    n, k = len(y_dm), len(x_cols)
    XtX_inv = np.linalg.inv(X_dm.T @ X_dm)
    e2 = resid**2
    V_hc1 = (n/(n-k)) * XtX_inv @ (X_dm.T * e2) @ X_dm @ XtX_inv
    se_hc1 = np.sqrt(np.maximum(np.diag(V_hc1), 0))
    return betas, se_hc1, resid, X_dm, y_dm


# ══════════════════════════════════════════════════════════════════════
# STEP 0: REPLICATE BASELINE
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("STEP 0: BASELINE REPLICATION")
print("=" * 72)

betas, se_hc1, resid, X_dm, y_dm = get_twfe_residuals_and_beta(
    scs, "sar_rate", ["moratorium"])
beta_hat = betas[0]
t_hc1 = beta_hat / se_hc1[0]
p_hc1 = 2 * sp_stats.t.sf(abs(t_hc1), df=len(scs)-1)
print(f"  beta  = {beta_hat:+.6f}")
print(f"  HC1:  SE={se_hc1[0]:.6f}, t={t_hc1:.3f}, p={p_hc1:.4f}")
print(f"  n={len(scs)}, k=1 (moratorium dummy)")
print()


# ══════════════════════════════════════════════════════════════════════
# TEST 1: MORAN'S I ON TWFE RESIDUALS
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("TEST 1: MORAN'S I ON TWFE RESIDUALS")
print("=" * 72)
print("Spatial weight matrix: inverse distance between EEZ centroids.")
print("Test computed per-month, then averaged.\n")

# Build spatial weight matrix for 4 EEZs
eez_ids = sorted(SCS_NEIGHBORS)
n_eez = len(eez_ids)
centroids_arr = np.array([EEZ_CENTROIDS[e] for e in eez_ids])
dist_matrix = cdist(centroids_arr, centroids_arr,
                    metric=lambda u, v: haversine_km(u[0], u[1], v[0], v[1]))

# Inverse distance weights (zero diagonal)
W = np.zeros_like(dist_matrix)
for i in range(n_eez):
    for j in range(n_eez):
        if i != j:
            W[i, j] = 1.0 / dist_matrix[i, j]

# Row-standardize
row_sums = W.sum(axis=1, keepdims=True)
W_std = W / row_sums

print("Distance matrix (km):")
for i, e1 in enumerate(eez_ids):
    for j, e2 in enumerate(eez_ids):
        if i < j:
            print(f"  {EEZ_NAMES[e1]:15s} - {EEZ_NAMES[e2]:15s}: {dist_matrix[i,j]:,.0f} km")
print()

# Add residuals to panel
scs_with_resid = scs.copy()
scs_with_resid["resid"] = resid

# Compute Moran's I per time period
eez_to_idx = {e: i for i, e in enumerate(eez_ids)}

moran_per_period = []
periods = sorted(scs_with_resid["yyyymm"].unique())

for yyyymm in periods:
    sub = scs_with_resid[scs_with_resid["yyyymm"] == yyyymm].copy()
    if len(sub) != n_eez:
        continue  # skip incomplete periods

    e_vec = np.zeros(n_eez)
    for _, row in sub.iterrows():
        idx = eez_to_idx[int(row["eez_id"])]
        e_vec[idx] = row["resid"]

    e_bar = e_vec.mean()
    e_dev = e_vec - e_bar
    ss = np.sum(e_dev**2)
    if ss < 1e-15:
        continue

    S0 = W_std.sum()
    num = n_eez * np.sum(W_std * np.outer(e_dev, e_dev))
    I = num / (S0 * ss)

    # Expected value under null
    E_I = -1.0 / (n_eez - 1)

    moran_per_period.append({
        "yyyymm": yyyymm,
        "moran_I": I,
        "expected_I": E_I,
        "month": int(yyyymm[4:6]),
        "moratorium": int(yyyymm[4:6]) in [6, 7, 8],
    })

moran_df = pd.DataFrame(moran_per_period)
avg_I = moran_df["moran_I"].mean()
avg_E = moran_df["expected_I"].mean()
sd_I = moran_df["moran_I"].std()
# Z-test for average Moran's I
z_morans = (avg_I - avg_E) / (sd_I / np.sqrt(len(moran_df)))
p_morans = 2 * sp_stats.norm.sf(abs(z_morans))

# Split by moratorium vs non-moratorium
mora_I = moran_df[moran_df["moratorium"]]["moran_I"]
non_I = moran_df[~moran_df["moratorium"]]["moran_I"]

print(f"Average Moran's I:  {avg_I:+.4f}  (expected under null: {avg_E:+.4f})")
print(f"SD of Moran's I:    {sd_I:.4f}")
print(f"Z-test:             z={z_morans:.3f}, p={p_morans:.4f}")
print(f"  Moratorium months:     I={mora_I.mean():+.4f} (n={len(mora_I)})")
print(f"  Non-moratorium months: I={non_I.mean():+.4f} (n={len(non_I)})")
print()
if abs(avg_I) < 0.3 and p_morans > 0.05:
    print("  INTERPRETATION: No strong evidence of spatial autocorrelation in residuals.")
elif avg_I > 0 and p_morans < 0.05:
    print("  WARNING: Positive spatial autocorrelation detected. HC1 SEs may be anti-conservative.")
else:
    print(f"  INTERPRETATION: Moran's I = {avg_I:+.4f}, p={p_morans:.4f}. "
          "Moderate evidence of spatial dependence.")
print()


# ══════════════════════════════════════════════════════════════════════
# TEST 2: WILD CLUSTER BOOTSTRAP (Webb 6-point weights)
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("TEST 2: WILD CLUSTER BOOTSTRAP (Webb 6-point)")
print("=" * 72)
print("With G=4 clusters, conventional cluster SEs have poor finite-sample")
print("properties. Wild cluster bootstrap (Cameron, Gelbach, Miller 2008)")
print("with Webb 6-point weights ({-sqrt(3/2), -1, -sqrt(1/2),")
print(" +sqrt(1/2), +1, +sqrt(3/2)}) is recommended for G<=20.\n")

B_WILD = 9999  # number of bootstrap replications

# Webb 6-point weights
webb_weights = np.array([-np.sqrt(3/2), -1.0, -np.sqrt(1/2),
                          np.sqrt(1/2),  1.0,  np.sqrt(3/2)])

clusters = scs["eez_id"].values
cluster_ids = np.unique(clusters)
G = len(cluster_ids)
n = len(scs)

# Cluster-level residuals for wild bootstrap
# Under H0: beta=0, restricted residuals = demeaned y
# Under H1: unrestricted residuals = resid from full model
# We use the "unrestricted" (WCR-U) variant following Cameron et al.
cluster_masks = {c: (clusters == c) for c in cluster_ids}

# Pre-compute
XtX_inv = np.linalg.inv(X_dm.T @ X_dm)
XtX_inv_Xt = XtX_inv @ X_dm.T

t_boot = np.zeros(B_WILD)
for b in range(B_WILD):
    # Draw one Webb weight per cluster
    w = webb_weights[np.random.randint(0, 6, size=G)]

    # Construct wild bootstrap residuals
    e_star = np.zeros(n)
    for g_idx, c in enumerate(cluster_ids):
        mask = cluster_masks[c]
        e_star[mask] = resid[mask] * w[g_idx]

    # Bootstrap y*
    y_star = X_dm @ betas + e_star  # X*beta + e*

    # OLS on bootstrap sample
    beta_star = XtX_inv_Xt @ y_star
    resid_star = y_star - X_dm @ beta_star

    # Cluster-robust SE for bootstrap sample
    meat_star = np.zeros((1, 1))
    for c in cluster_ids:
        mask = cluster_masks[c]
        Xc = X_dm[mask]
        ec = resid_star[mask]
        score = Xc.T @ ec
        meat_star += np.outer(score, score)
    dfc_cl = (G / (G - 1)) * ((n - 1) / (n - 1))
    V_cl_star = dfc_cl * XtX_inv @ meat_star @ XtX_inv
    se_cl_star = np.sqrt(max(V_cl_star[0, 0], 1e-30))

    t_boot[b] = (beta_star[0] - beta_hat) / se_cl_star

# p-value: proportion of |t_boot| >= |t_original|
# First compute original cluster t-stat
meat_orig = np.zeros((1, 1))
for c in cluster_ids:
    mask = cluster_masks[c]
    Xc = X_dm[mask]
    ec = resid[mask]
    score = Xc.T @ ec
    meat_orig += np.outer(score, score)
dfc_cl = (G / (G - 1)) * ((n - 1) / (n - 1))
V_cl_orig = dfc_cl * XtX_inv @ meat_orig @ XtX_inv
se_cl_orig = np.sqrt(max(V_cl_orig[0, 0], 1e-30))
t_cl_orig = beta_hat / se_cl_orig

# Two-sided bootstrap p-value
p_wild = np.mean(np.abs(t_boot) >= np.abs(t_cl_orig))

# Also compute bootstrap confidence interval (percentile method on betas)
beta_boot = np.zeros(B_WILD)
for b in range(B_WILD):
    w = webb_weights[np.random.randint(0, 6, size=G)]
    e_star = np.zeros(n)
    for g_idx, c in enumerate(cluster_ids):
        mask = cluster_masks[c]
        e_star[mask] = resid[mask] * w[g_idx]
    y_star = X_dm @ betas + e_star
    beta_star = XtX_inv_Xt @ y_star
    beta_boot[b] = beta_star[0]

ci_lo = np.percentile(beta_boot, 2.5)
ci_hi = np.percentile(beta_boot, 97.5)

print(f"  Original beta:          {beta_hat:+.6f}")
print(f"  Original t (HC1):       {t_hc1:.3f}")
print(f"  Original t (clustered): {t_cl_orig:.3f} (G={G})")
print(f"  Bootstrap replications: {B_WILD:,}")
print()
print(f"  Wild cluster bootstrap p-value: {p_wild:.4f}")
print(f"  Bootstrap 95% CI: [{ci_lo:+.6f}, {ci_hi:+.6f}]")
print(f"  CI contains zero: {'YES' if ci_lo <= 0 <= ci_hi else 'NO'}")
print()
if p_wild < 0.05:
    print("  RESULT: beta=+0.018 SURVIVES wild cluster bootstrap (p<0.05).")
elif p_wild < 0.10:
    print("  RESULT: beta=+0.018 is MARGINAL under wild cluster bootstrap (0.05<p<0.10).")
else:
    print("  RESULT: beta=+0.018 DOES NOT SURVIVE wild cluster bootstrap (p>=0.10).")
print()


# ══════════════════════════════════════════════════════════════════════
# TEST 3: PAIRS CLUSTER BOOTSTRAP
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("TEST 3: PAIRS CLUSTER BOOTSTRAP")
print("=" * 72)
print("Resample entire EEZ time series with replacement (B=9999).")
print("With G=4, we can get 4^4=256 distinct bootstrap samples.\n")

B_PAIRS = 9999

# Pre-organize data by cluster
cluster_data = {}
for c in cluster_ids:
    mask = cluster_masks[c]
    cluster_data[c] = {
        "y_dm": y_dm[mask].copy(),
        "X_dm": X_dm[mask].copy(),
    }

beta_pairs = np.zeros(B_PAIRS)
for b in range(B_PAIRS):
    # Resample clusters with replacement
    boot_clusters = np.random.choice(cluster_ids, size=G, replace=True)

    y_b = np.concatenate([cluster_data[c]["y_dm"] for c in boot_clusters])
    X_b = np.concatenate([cluster_data[c]["X_dm"] for c in boot_clusters])

    try:
        beta_b = np.linalg.lstsq(X_b, y_b, rcond=None)[0]
        beta_pairs[b] = beta_b[0]
    except:
        beta_pairs[b] = np.nan

beta_pairs = beta_pairs[~np.isnan(beta_pairs)]

se_pairs = np.std(beta_pairs, ddof=1)
t_pairs = beta_hat / se_pairs
p_pairs = 2 * np.mean(beta_pairs <= 0)  # fraction on wrong side * 2
ci_pairs_lo = np.percentile(beta_pairs, 2.5)
ci_pairs_hi = np.percentile(beta_pairs, 97.5)

print(f"  Pairs bootstrap SE:     {se_pairs:.6f}")
print(f"  Pairs bootstrap t:      {t_pairs:.3f}")
print(f"  Pairs bootstrap p:      {p_pairs:.4f} (percentile method)")
print(f"  95% CI: [{ci_pairs_lo:+.6f}, {ci_pairs_hi:+.6f}]")
print(f"  CI contains zero: {'YES' if ci_pairs_lo <= 0 <= ci_pairs_hi else 'NO'}")
print()
if ci_pairs_lo > 0:
    print("  RESULT: beta=+0.018 SURVIVES pairs cluster bootstrap.")
else:
    print("  RESULT: beta=+0.018 CI includes zero under pairs cluster bootstrap.")
print()


# ══════════════════════════════════════════════════════════════════════
# TEST 4: BLOCK BOOTSTRAP BY SUBREGION
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("TEST 4: BLOCK BOOTSTRAP BY SUBREGION")
print("=" * 72)
print("Block = all 4 EEZs in the same time period (month-year).")
print("Preserves cross-sectional spatial correlation.\n")

B_BLOCK = 9999

# Organize data by time period
time_periods = sorted(scs["yyyymm"].unique())
T = len(time_periods)

period_data = {}
for ym in time_periods:
    mask = (scs["yyyymm"] == ym).values
    period_data[ym] = {
        "y_dm": y_dm[mask].copy(),
        "X_dm": X_dm[mask].copy(),
    }

beta_block = np.zeros(B_BLOCK)
for b in range(B_BLOCK):
    # Resample time periods with replacement
    boot_periods = np.random.choice(time_periods, size=T, replace=True)

    y_b = np.concatenate([period_data[p]["y_dm"] for p in boot_periods])
    X_b = np.concatenate([period_data[p]["X_dm"] for p in boot_periods])

    try:
        beta_b = np.linalg.lstsq(X_b, y_b, rcond=None)[0]
        beta_block[b] = beta_b[0]
    except:
        beta_block[b] = np.nan

beta_block = beta_block[~np.isnan(beta_block)]

se_block = np.std(beta_block, ddof=1)
t_block = beta_hat / se_block
ci_block_lo = np.percentile(beta_block, 2.5)
ci_block_hi = np.percentile(beta_block, 97.5)
p_block = 2 * min(np.mean(beta_block <= 0), np.mean(beta_block >= 0))

print(f"  Block bootstrap SE:     {se_block:.6f}")
print(f"  Block bootstrap t:      {t_block:.3f}")
print(f"  Block bootstrap p:      {p_block:.4f}")
print(f"  95% CI: [{ci_block_lo:+.6f}, {ci_block_hi:+.6f}]")
print(f"  CI contains zero: {'YES' if ci_block_lo <= 0 <= ci_block_hi else 'NO'}")
print()


# ══════════════════════════════════════════════════════════════════════
# TEST 5: CONLEY SEs (HAC with spatial kernel)
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("TEST 5: CONLEY STANDARD ERRORS")
print("=" * 72)
print("Spatial HAC: Bartlett kernel over distance between EEZ centroids.")
print("Bandwidth choices: 500 km, 1000 km, 1500 km, 2000 km.\n")

# Build pairwise distance for each observation pair
eez_vals = scs["eez_id"].values
year_vals = scs["year"].values
month_vals = scs["month"].values

# Map each observation to its centroid
obs_lat = np.array([EEZ_CENTROIDS[int(e)][0] for e in eez_vals])
obs_lon = np.array([EEZ_CENTROIDS[int(e)][1] for e in eez_vals])

# For Conley SEs, we need: V = (X'X)^{-1} * OMEGA * (X'X)^{-1}
# where OMEGA = sum_{i,j} K(d_ij, h) * K(|t_i-t_j|, L) * e_i * e_j * x_i' * x_j
# We use spatial kernel only (no temporal kernel beyond what FE handle)

XtX_inv_conley = np.linalg.inv(X_dm.T @ X_dm)

for bandwidth_km in [500, 1000, 1500, 2000]:
    omega = np.zeros((1, 1))

    # For efficiency, compute pairwise only for same time period
    # (different time periods after demeaning are approximately uncorrelated)
    for ym in time_periods:
        mask = (scs["yyyymm"] == ym).values
        idx_in_period = np.where(mask)[0]
        n_p = len(idx_in_period)

        for i_loc in range(n_p):
            i = idx_in_period[i_loc]
            for j_loc in range(n_p):
                j = idx_in_period[j_loc]
                d = haversine_km(obs_lat[i], obs_lon[i], obs_lat[j], obs_lon[j])
                # Bartlett kernel
                k = max(0, 1 - d / bandwidth_km)
                omega += k * resid[i] * resid[j] * np.outer(X_dm[i], X_dm[j])

    V_conley = XtX_inv_conley @ omega @ XtX_inv_conley
    se_conley = np.sqrt(max(V_conley[0, 0], 0))
    t_conley = beta_hat / se_conley if se_conley > 1e-15 else np.nan
    p_conley = 2 * sp_stats.norm.sf(abs(t_conley)) if not np.isnan(t_conley) else np.nan

    print(f"  Bandwidth={bandwidth_km:>5d} km:  SE={se_conley:.6f}  t={t_conley:.3f}  p={p_conley:.4f}")

# Also with temporal kernel (allow 3-month HAC within clusters)
print()
print("  With temporal Bartlett kernel (L=6 months):")
for bandwidth_km in [1000, 1500]:
    omega_st = np.zeros((1, 1))
    time_bandwidth = 6  # months

    for i in range(n):
        for j in range(n):
            d = haversine_km(obs_lat[i], obs_lon[i], obs_lat[j], obs_lon[j])
            # Temporal distance in months
            t_diff = abs((year_vals[i] - year_vals[j]) * 12 + (month_vals[i] - month_vals[j]))
            k_s = max(0, 1 - d / bandwidth_km)
            k_t = max(0, 1 - t_diff / time_bandwidth)
            if k_s * k_t > 0:
                omega_st += k_s * k_t * resid[i] * resid[j] * np.outer(X_dm[i], X_dm[j])

    V_conley_st = XtX_inv_conley @ omega_st @ XtX_inv_conley
    se_conley_st = np.sqrt(max(V_conley_st[0, 0], 0))
    t_conley_st = beta_hat / se_conley_st if se_conley_st > 1e-15 else np.nan
    p_conley_st = 2 * sp_stats.norm.sf(abs(t_conley_st)) if not np.isnan(t_conley_st) else np.nan

    print(f"  Bandwidth={bandwidth_km:>5d} km, L=6mo:  SE={se_conley_st:.6f}  "
          f"t={t_conley_st:.3f}  p={p_conley_st:.4f}")
print()


# ══════════════════════════════════════════════════════════════════════
# TEST 6: YEAR-BY-YEAR WITH SPATIAL ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("TEST 6: YEAR-BY-YEAR MORATORIUM WITH WILD CLUSTER BOOTSTRAP")
print("=" * 72)
print("Peak year 2021: beta=+0.065, t=2.93, p=0.003 (HC1).")
print("Running wild cluster bootstrap for each year.\n")

years = sorted(scs["year"].unique())

yby_results = []
for yr in years:
    sub = scs[scs["year"] == yr].copy()
    if len(sub) < 12:  # need at least some data
        continue

    sub_mora = sub["moratorium"].values
    sub_sar = sub["sar_rate"].values

    # Demean by eez_id only (single year, no year FE needed)
    fe = sub["eez_id"].values
    y_dm_yr = sub_sar.copy()
    x_dm_yr = sub_mora.copy()
    for _ in range(10):
        y_dm_yr -= pd.Series(y_dm_yr).groupby(fe).transform("mean").values
        x_dm_yr -= pd.Series(x_dm_yr).groupby(fe).transform("mean").values

    if np.std(x_dm_yr) < 1e-10:
        continue

    b_yr = np.sum(x_dm_yr * y_dm_yr) / np.sum(x_dm_yr**2)
    resid_yr = y_dm_yr - b_yr * x_dm_yr
    n_yr = len(sub)

    # HC1 SE
    se_hc1_yr = np.sqrt(np.sum(resid_yr**2 * x_dm_yr**2) / (np.sum(x_dm_yr**2)**2) * n_yr / (n_yr - 2))
    t_hc1_yr = b_yr / se_hc1_yr if se_hc1_yr > 0 else np.nan

    # Wild cluster bootstrap
    cl_yr = sub["eez_id"].values
    cl_ids_yr = np.unique(cl_yr)
    G_yr = len(cl_ids_yr)
    cl_masks_yr = {c: (cl_yr == c) for c in cl_ids_yr}

    X_yr = x_dm_yr.reshape(-1, 1)
    XtX_inv_yr = 1.0 / np.sum(x_dm_yr**2)

    B_yr = 4999
    t_boot_yr = np.zeros(B_yr)
    for b in range(B_yr):
        w = webb_weights[np.random.randint(0, 6, size=G_yr)]
        e_star = np.zeros(n_yr)
        for g_idx, c in enumerate(cl_ids_yr):
            mask = cl_masks_yr[c]
            e_star[mask] = resid_yr[mask] * w[g_idx]
        y_star = x_dm_yr * b_yr + e_star
        b_star = np.sum(x_dm_yr * y_star) / np.sum(x_dm_yr**2)
        resid_star = y_star - x_dm_yr * b_star

        # Cluster SE
        meat_s = 0.0
        for c in cl_ids_yr:
            mask = cl_masks_yr[c]
            score = np.sum(x_dm_yr[mask] * resid_star[mask])
            meat_s += score**2
        dfc_s = (G_yr / (G_yr - 1)) * ((n_yr - 1) / (n_yr - 1))
        se_s = np.sqrt(max(dfc_s * XtX_inv_yr**2 * meat_s, 1e-30))
        t_boot_yr[b] = (b_star - b_yr) / se_s

    # Original cluster t
    meat_orig_yr = 0.0
    for c in cl_ids_yr:
        mask = cl_masks_yr[c]
        score = np.sum(x_dm_yr[mask] * resid_yr[mask])
        meat_orig_yr += score**2
    dfc_yr = (G_yr / (G_yr - 1)) * ((n_yr - 1) / (n_yr - 1))
    se_cl_yr = np.sqrt(max(dfc_yr * XtX_inv_yr**2 * meat_orig_yr, 1e-30))
    t_cl_yr = b_yr / se_cl_yr

    p_wild_yr = np.mean(np.abs(t_boot_yr) >= np.abs(t_cl_yr))

    stars = ""
    if p_wild_yr < 0.001: stars = "***"
    elif p_wild_yr < 0.01: stars = "**"
    elif p_wild_yr < 0.05: stars = "*"
    elif p_wild_yr < 0.10: stars = "+"

    print(f"  {yr}: beta={b_yr:+.4f}  t(HC1)={t_hc1_yr:.2f}  "
          f"t(cl)={t_cl_yr:.2f}  p(wild)={p_wild_yr:.4f} {stars}")

    yby_results.append({
        "year": yr, "beta": b_yr, "se_hc1": se_hc1_yr,
        "tstat_hc1": t_hc1_yr, "tstat_cl": t_cl_yr,
        "p_wild": p_wild_yr, "n": n_yr,
    })

yby_df = pd.DataFrame(yby_results)
print()
yr21 = yby_df[yby_df["year"] == 2021]
if len(yr21) > 0:
    r = yr21.iloc[0]
    print(f"  2021 FOCUS: beta={r['beta']:+.4f}, HC1 t={r['tstat_hc1']:.2f}, "
          f"cluster t={r['tstat_cl']:.2f}, wild bootstrap p={r['p_wild']:.4f}")
    if r["p_wild"] < 0.05:
        print("  --> 2021 peak SURVIVES wild cluster bootstrap.")
    else:
        print("  --> 2021 peak does NOT survive wild cluster bootstrap.")
print()


# ══════════════════════════════════════════════════════════════════════
# TEST 7: DISTANCE DECAY ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("TEST 7: DISTANCE DECAY INTERACTION ROBUSTNESS")
print("=" * 72)
print("Original: moratorium x dist interaction t=-2.43, p=0.016.")
print("With 4 EEZs, distance is a cross-sectional variable.")
print("Permutation test: randomly reassign distances to EEZs.\n")

# Reconstruct the distance interaction regression
p_dist = scs.copy()
p_dist["dist_km"] = p_dist["eez_id"].map(DIST_TO_SCS)
dist_mean = p_dist["dist_km"].mean()
dist_sd = p_dist["dist_km"].std()
p_dist["dist_z"] = (p_dist["dist_km"] - dist_mean) / dist_sd
p_dist["mora_x_dist"] = p_dist["moratorium"] * p_dist["dist_z"]

# Original regression
betas_dist, se_dist, resid_dist, X_dist_dm, y_dist_dm = get_twfe_residuals_and_beta(
    p_dist, "sar_rate", ["moratorium", "mora_x_dist"])

print(f"  Original interaction beta: {betas_dist[1]:+.6f}")
print(f"  Original interaction t:    {betas_dist[1]/se_dist[1]:.3f}")
print()

# Permutation test: shuffle distance assignment across EEZs
# With 4 EEZs, there are 4! = 24 permutations. Run all of them.
from itertools import permutations

dist_values = [DIST_TO_SCS[e] for e in eez_ids]
all_perms = list(permutations(dist_values))

perm_betas = []
for perm in all_perms:
    perm_map = {eez_ids[i]: perm[i] for i in range(len(eez_ids))}
    p_perm = scs.copy()
    p_perm["moratorium"] = p_perm["month"].isin([6, 7, 8]).astype(float)
    p_perm["dist_km"] = p_perm["eez_id"].map(perm_map)
    d_mean = p_perm["dist_km"].mean()
    d_sd = p_perm["dist_km"].std()
    p_perm["dist_z"] = (p_perm["dist_km"] - d_mean) / d_sd
    p_perm["mora_x_dist"] = p_perm["moratorium"] * p_perm["dist_z"]

    betas_p, _, _, _, _ = get_twfe_residuals_and_beta(
        p_perm, "sar_rate", ["moratorium", "mora_x_dist"])
    perm_betas.append(betas_p[1])

perm_betas = np.array(perm_betas)
# Exact permutation p-value
p_perm_exact = np.mean(perm_betas <= betas_dist[1])  # one-sided (negative interaction)
p_perm_two = 2 * min(p_perm_exact, 1 - p_perm_exact)

print(f"  All {len(all_perms)} permutations of distance across 4 EEZs:")
print(f"  Interaction betas: min={perm_betas.min():+.6f}, max={perm_betas.max():+.6f}")
print(f"  Original rank: {np.sum(perm_betas <= betas_dist[1])}/{len(all_perms)}")
print(f"  Exact permutation p (one-sided): {p_perm_exact:.4f}")
print(f"  Exact permutation p (two-sided): {p_perm_two:.4f}")
print()

# Correlation robustness: r=-0.921 with 4 points
# Under H0 (no relationship), test via Fisher z-transform
r_dist = np.corrcoef(
    [DIST_TO_SCS[e] for e in eez_ids],
    [dist_df_lookup(eez_ids)]  # Need to compute per-EEZ betas
)[0, 1] if False else np.nan  # placeholder

# Just compute directly
per_eez_betas = []
for eid in eez_ids:
    sub = scs[scs["eez_id"] == eid].copy()
    sub["moratorium"] = sub["month"].isin([6, 7, 8]).astype(float)

    y_s = sub["sar_rate"].values.copy()
    x_s = sub["moratorium"].values.copy()
    # Demean by year
    for yr in sub["year"].unique():
        mask_yr = (sub["year"] == yr).values
        y_s[mask_yr] -= y_s[mask_yr].mean()
        x_s[mask_yr] -= x_s[mask_yr].mean()
    if np.std(x_s) < 1e-10:
        per_eez_betas.append(np.nan)
        continue
    b = np.sum(x_s * y_s) / np.sum(x_s**2)
    per_eez_betas.append(b)

dists = [DIST_TO_SCS[e] for e in eez_ids]
r_val = np.corrcoef(dists, per_eez_betas)[0, 1]

# With n=4, what p-value does r=-0.921 give?
t_r = r_val * np.sqrt(2) / np.sqrt(1 - r_val**2) if abs(r_val) < 1 else np.inf
p_r = 2 * sp_stats.t.sf(abs(t_r), df=2)

# Permutation test on correlation
r_perms = []
for perm in permutations(per_eez_betas):
    r_perms.append(np.corrcoef(dists, list(perm))[0, 1])
r_perms = np.array(r_perms)
p_corr_perm = np.mean(r_perms <= r_val) if r_val < 0 else np.mean(r_perms >= r_val)
p_corr_perm_two = 2 * min(p_corr_perm, 1 - p_corr_perm)

print(f"  Distance-beta correlation:")
print(f"    r = {r_val:.3f} (n=4 EEZs)")
print(f"    t-test: t={t_r:.3f}, p={p_r:.4f} (df=2)")
print(f"    Exact permutation p (one-sided): {p_corr_perm:.4f}")
print(f"    Exact permutation p (two-sided): {p_corr_perm_two:.4f}")
print(f"    ({len(r_perms)} total permutations)")

for i, eid in enumerate(eez_ids):
    print(f"    {EEZ_NAMES[eid]:15s}: dist={dists[i]:>6,.0f} km, beta={per_eez_betas[i]:+.4f}")
print()


# ══════════════════════════════════════════════════════════════════════
# TEST 8: EXHAUSTIVE ENUMERATION (with G=4, enumerate all 6^4=1296 WCB)
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("TEST 8: EXHAUSTIVE WEBB ENUMERATION (6^4 = 1,296 possibilities)")
print("=" * 72)
print("With only G=4 clusters and 6 weight values, we can enumerate")
print("ALL possible wild cluster bootstrap samples exactly.\n")

from itertools import product

all_weight_combos = list(product(webb_weights, repeat=G))
n_combos = len(all_weight_combos)

t_exhaustive = np.zeros(n_combos)
beta_exhaustive = np.zeros(n_combos)

for idx, w_combo in enumerate(all_weight_combos):
    w = np.array(w_combo)
    e_star = np.zeros(n)
    for g_idx, c in enumerate(cluster_ids):
        mask = cluster_masks[c]
        e_star[mask] = resid[mask] * w[g_idx]
    y_star = X_dm @ betas + e_star
    b_star = XtX_inv_Xt @ y_star
    resid_star = y_star - X_dm @ b_star

    beta_exhaustive[idx] = b_star[0]

    # Cluster SE
    meat_e = np.zeros((1, 1))
    for c in cluster_ids:
        mask = cluster_masks[c]
        Xc = X_dm[mask]
        ec = resid_star[mask]
        score = Xc.T @ ec
        meat_e += np.outer(score, score)
    dfc_e = (G / (G - 1)) * ((n - 1) / (n - 1))
    V_e = dfc_e * XtX_inv @ meat_e @ XtX_inv
    se_e = np.sqrt(max(V_e[0, 0], 1e-30))
    t_exhaustive[idx] = (b_star[0] - beta_hat) / se_e

p_exact_wcb = np.mean(np.abs(t_exhaustive) >= np.abs(t_cl_orig))
ci_exact_lo = np.percentile(beta_exhaustive, 2.5)
ci_exact_hi = np.percentile(beta_exhaustive, 97.5)

print(f"  Total enumerated samples: {n_combos}")
print(f"  Original t (clustered): {t_cl_orig:.3f}")
print(f"  EXACT wild cluster bootstrap p-value: {p_exact_wcb:.4f}")
print(f"  EXACT 95% CI: [{ci_exact_lo:+.6f}, {ci_exact_hi:+.6f}]")
print(f"  CI contains zero: {'YES' if ci_exact_lo <= 0 <= ci_exact_hi else 'NO'}")
print(f"  Fraction |t*| > |t_orig|: {np.sum(np.abs(t_exhaustive) >= np.abs(t_cl_orig))}/{n_combos}")
print()


# ══════════════════════════════════════════════════════════════════════
# TEST 9: RANDOMIZATION INFERENCE
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("TEST 9: RANDOMIZATION INFERENCE (Fisher Exact Test)")
print("=" * 72)
print("Randomly reassign moratorium months across the calendar.")
print("This breaks the treatment assignment while preserving EEZ FE.\n")

B_RI = 9999

# Original beta
beta_orig_ri = beta_hat

ri_betas = np.zeros(B_RI)
for b in range(B_RI):
    # For each EEZ-year, randomly pick 3 months as "moratorium"
    p_ri = scs.copy()
    p_ri["fake_mora"] = 0.0
    for eid in SCS_NEIGHBORS:
        for yr in p_ri["year"].unique():
            mask = (p_ri["eez_id"] == eid) & (p_ri["year"] == yr)
            months_avail = p_ri.loc[mask, "month"].values
            if len(months_avail) >= 3:
                chosen = np.random.choice(months_avail, size=3, replace=False)
                p_ri.loc[mask & p_ri["month"].isin(chosen), "fake_mora"] = 1.0

    try:
        betas_ri, _, _, _, _ = get_twfe_residuals_and_beta(
            p_ri, "sar_rate", ["fake_mora"])
        ri_betas[b] = betas_ri[0]
    except:
        ri_betas[b] = np.nan

ri_betas = ri_betas[~np.isnan(ri_betas)]

p_ri_one = np.mean(ri_betas >= beta_orig_ri)
p_ri_two = 2 * min(p_ri_one, 1 - p_ri_one)

print(f"  Original beta: {beta_orig_ri:+.6f}")
print(f"  Randomization distribution: mean={ri_betas.mean():+.6f}, "
      f"sd={ri_betas.std():.6f}")
print(f"  Randomization p (one-sided): {p_ri_one:.4f}")
print(f"  Randomization p (two-sided): {p_ri_two:.4f}")
print(f"  Percentile rank of original: {100*(1-p_ri_one):.1f}th")
print()


# ══════════════════════════════════════════════════════════════════════
# COMPREHENSIVE SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("COMPREHENSIVE SUMMARY: DOES beta=+0.018 SURVIVE?")
print("=" * 72)
print()
print(f"{'Test':40s} {'SE/p':>10s} {'t-stat':>8s} {'p-value':>10s} {'Survives?':>10s}")
print("-" * 82)

summary_rows = [
    ("HC1 (original)", f"{se_hc1[0]:.6f}", f"{t_hc1:.3f}", f"{p_hc1:.4f}",
     "YES" if p_hc1 < 0.05 else "NO"),
    ("Cluster SE (G=4)", f"{se_cl_orig:.6f}", f"{t_cl_orig:.3f}",
     f"{2*sp_stats.t.sf(abs(t_cl_orig), df=G-1):.4f}",
     "YES" if 2*sp_stats.t.sf(abs(t_cl_orig), df=G-1) < 0.05 else "NO"),
]

# Wild cluster bootstrap
summary_rows.append(
    ("Wild cluster bootstrap (Webb)", f"B={B_WILD}", "", f"{p_wild:.4f}",
     "YES" if p_wild < 0.05 else ("MARGINAL" if p_wild < 0.10 else "NO")))

# Exhaustive WCB
summary_rows.append(
    ("Exhaustive WCB (1296 combos)", f"exact", "", f"{p_exact_wcb:.4f}",
     "YES" if p_exact_wcb < 0.05 else ("MARGINAL" if p_exact_wcb < 0.10 else "NO")))

# Pairs cluster
summary_rows.append(
    ("Pairs cluster bootstrap", f"{se_pairs:.6f}", f"{t_pairs:.3f}", f"{p_pairs:.4f}",
     "YES" if ci_pairs_lo > 0 else "NO"))

# Block bootstrap
summary_rows.append(
    ("Block bootstrap (time blocks)", f"{se_block:.6f}", f"{t_block:.3f}", f"{p_block:.4f}",
     "YES" if ci_block_lo > 0 else ("MARGINAL" if p_block < 0.10 else "NO")))

# Conley SEs
for bw in [500, 1000, 1500]:
    omega_c = np.zeros((1, 1))
    for ym in time_periods:
        mask = (scs["yyyymm"] == ym).values
        idx_p = np.where(mask)[0]
        for i_l in range(len(idx_p)):
            i = idx_p[i_l]
            for j_l in range(len(idx_p)):
                j = idx_p[j_l]
                d = haversine_km(obs_lat[i], obs_lon[i], obs_lat[j], obs_lon[j])
                k = max(0, 1 - d / bw)
                omega_c += k * resid[i] * resid[j] * np.outer(X_dm[i], X_dm[j])
    V_c = XtX_inv_conley @ omega_c @ XtX_inv_conley
    se_c = np.sqrt(max(V_c[0, 0], 0))
    t_c = beta_hat / se_c if se_c > 1e-15 else np.nan
    p_c = 2 * sp_stats.norm.sf(abs(t_c))
    summary_rows.append(
        (f"Conley SE (bw={bw}km)", f"{se_c:.6f}", f"{t_c:.3f}", f"{p_c:.4f}",
         "YES" if p_c < 0.05 else ("MARGINAL" if p_c < 0.10 else "NO")))

# Randomization inference
summary_rows.append(
    ("Randomization inference", f"B={len(ri_betas)}", "", f"{p_ri_two:.4f}",
     "YES" if p_ri_two < 0.05 else ("MARGINAL" if p_ri_two < 0.10 else "NO")))

# Moran's I
summary_rows.append(
    ("Moran's I (spatial autocorr)", f"I={avg_I:+.3f}", f"z={z_morans:.2f}", f"{p_morans:.4f}",
     "LOW" if p_morans > 0.05 else "HIGH"))

for row in summary_rows:
    print(f"{row[0]:40s} {row[1]:>10s} {row[2]:>8s} {row[3]:>10s} {row[4]:>10s}")

print()
print("=" * 72)
print("DISTANCE DECAY SUMMARY")
print("=" * 72)
print(f"  Correlation (r): {r_val:.3f}")
print(f"  t-test p:        {p_r:.4f}")
print(f"  Permutation p:   {p_corr_perm_two:.4f}")
print(f"  Interaction permutation p: {p_perm_two:.4f}")
print()

print("=" * 72)
print("YEAR-BY-YEAR WILD CLUSTER BOOTSTRAP")
print("=" * 72)
for _, row in yby_df.iterrows():
    stars = ""
    if row["p_wild"] < 0.01: stars = "**"
    elif row["p_wild"] < 0.05: stars = "*"
    elif row["p_wild"] < 0.10: stars = "+"
    print(f"  {int(row['year'])}: beta={row['beta']:+.4f}  "
          f"p(wild)={row['p_wild']:.4f} {stars}")
print()

# ── Final verdict ─────────────────────────────────────────────────────
print("=" * 72)
print("FINAL VERDICT")
print("=" * 72)
n_survive = sum(1 for r in summary_rows if r[4] == "YES" and "Moran" not in r[0])
n_marginal = sum(1 for r in summary_rows if r[4] == "MARGINAL" and "Moran" not in r[0])
n_fail = sum(1 for r in summary_rows if r[4] == "NO" and "Moran" not in r[0])
n_tests = n_survive + n_marginal + n_fail
print(f"  Tests at p<0.05:  {n_survive}/{n_tests}")
print(f"  Tests at p<0.10:  {n_survive + n_marginal}/{n_tests}")
print(f"  Tests failing:    {n_fail}/{n_tests}")
print()

# Save results
all_summary = pd.DataFrame(summary_rows, columns=["test", "se_or_B", "tstat", "pval", "survives"])
all_summary.to_parquet(OUT / "moratorium_spatial_robustness.parquet", index=False)
print(f"Saved: {OUT / 'moratorium_spatial_robustness.parquet'}")

if len(yby_df) > 0:
    yby_df.to_parquet(OUT / "moratorium_yby_wild_bootstrap.parquet", index=False)
    print(f"Saved: {OUT / 'moratorium_yby_wild_bootstrap.parquet'}")

print("\nDone.")
