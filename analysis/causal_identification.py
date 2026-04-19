#!/usr/bin/env python3
"""
causal_identification.py — IV-based Causal Identification for Displacement
==========================================================================
Exploits two natural experiments to move from Granger-causality to causal
identification of the displacement effect:

1. MORATORIUM IV (Wald estimator + 2SLS)
   China's summer fishing moratorium (June-August) increases dark fishing
   in SCS neighbors. We estimate the reduced-form effect on AIS, then
   recover the causal displacement coefficient via Wald = RF / FS.

2. LNY MIRROR TEST
   During LNY, dark fishing falls in Chinese-fleet EEZs. Does AIS recover?
   This is the converse of displacement: if dark fishing causes AIS decline,
   dark fishing withdrawal should cause AIS recovery.

3. COMPARISON: IV vs OLS
   Compare the IV displacement estimate to the standard OLS panel estimate.
   If IV > OLS, classical measurement error attenuates OLS.
   If IV ≈ OLS, the predictive association is likely causal.

Output: analysis/output/causal_identification_results.parquet
        analysis/output/causal_identification_summary.txt
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats
import warnings
warnings.filterwarnings("ignore")

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")
OUT = ROOT / "analysis" / "output"
OUT.mkdir(parents=True, exist_ok=True)

# ── EEZ constants ─────────────────────────────────────────────────────
CHINA = 8486
SCS_NEIGHBORS = [8484, 8322, 8483, 8492]  # VNM, PHL, MYS, IDN
ECS_NEIGHBORS = [8487, 8321, 8327]          # JPN, TWN, KOR

EEZ_NAMES = {
    8486: "China", 8484: "Vietnam", 8322: "Philippines",
    8483: "Malaysia", 8492: "Indonesia", 8327: "South Korea",
    8487: "Japan", 8321: "Taiwan",
}

# ── Load data ─────────────────────────────────────────────────────────
print("Loading data...")
dfi = pd.read_parquet(ROOT / "dfi_eez_month.parquet")
dfi = dfi[dfi["min_dist"] == 0].copy()
dfi["eez_id"] = dfi["eez_id"].astype(int)

# Also load v2 DFI if available
dfi_v2_path = ROOT / "dfi_v2_eez_month.parquet"
if dfi_v2_path.exists():
    dfi_v2 = pd.read_parquet(dfi_v2_path)
    dfi_v2["eez_id"] = dfi_v2["eez_id"].astype(int)
    print(f"DFI v2: {len(dfi_v2):,} rows")
else:
    dfi_v2 = None
    print("DFI v2 not found, using DFI v1 only")

ais = pd.read_parquet(ROOT / "ais_eez_month.parquet")
ais["eez_id"] = ais["eez_id"].astype(int)

# Merge DFI + AIS
panel = dfi.merge(
    ais[["eez_id", "year", "month", "ais_fishing_hours", "ais_n_vessels",
         "ais_n_cells_active", "ais_n_days"]],
    on=["eez_id", "year", "month"],
    how="inner",
)

# Add DFI v2 if available
if dfi_v2 is not None:
    v2_cols = [c for c in dfi_v2.columns if c not in panel.columns or c in ["eez_id", "year", "month"]]
    panel = panel.merge(
        dfi_v2[v2_cols],
        on=["eez_id", "year", "month"],
        how="left",
    )

print(f"Panel: {len(panel):,} rows, {panel['eez_id'].nunique()} EEZs")
print(f"Columns: {list(panel.columns)}")
print()


# ── Helper: TWFE OLS with both HC1 and clustered SE ──────────────────
def demean_twfe(y, fe1, fe2, n_iter=20):
    y = y.copy().astype(float)
    for _ in range(n_iter):
        m1 = pd.Series(y).groupby(fe1).transform("mean").values
        y = y - m1
        m2 = pd.Series(y).groupby(fe2).transform("mean").values
        y = y - m2
    return y


def twfe_ols(df, y_col, x_cols, fe1_col="eez_id", fe2_col="year",
             cluster_col="eez_id", extra_absorb=None):
    """
    Two-way FE OLS. Returns dict with beta, SE (HC1 + clustered), t, p per variable.
    If extra_absorb is given, also demeans by that (e.g., month FE → three-way).
    """
    work = df.dropna(subset=[y_col] + x_cols).copy()
    n = len(work)
    if n < 20:
        return None

    fe1 = work[fe1_col].values
    fe2 = work[fe2_col].values
    cluster = work[cluster_col].values

    # Demean
    y_dm = demean_twfe(work[y_col].values, fe1, fe2)
    X_dm = np.column_stack([demean_twfe(work[x].values, fe1, fe2) for x in x_cols])

    if extra_absorb is not None:
        fe3 = work[extra_absorb].values
        # Additional demeaning pass for third FE
        for _ in range(10):
            m3 = pd.Series(y_dm).groupby(fe3).transform("mean").values
            y_dm = y_dm - m3
            for j in range(X_dm.shape[1]):
                m3x = pd.Series(X_dm[:, j]).groupby(fe3).transform("mean").values
                X_dm[:, j] = X_dm[:, j] - m3x

    betas, _, _, _ = np.linalg.lstsq(X_dm, y_dm, rcond=None)
    resid = y_dm - X_dm @ betas
    k = len(x_cols)

    XtX = X_dm.T @ X_dm
    try:
        bread = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        bread = np.linalg.pinv(XtX)

    # HC1
    e2 = resid**2
    hc1_scale = n / (n - k)
    V_hc1 = hc1_scale * bread @ (X_dm.T * e2) @ X_dm @ bread
    se_hc1 = np.sqrt(np.maximum(np.diag(V_hc1), 0))

    # Clustered
    clusters_unique = np.unique(cluster)
    G = len(clusters_unique)
    meat = np.zeros((k, k))
    for c in clusters_unique:
        mask = cluster == c
        Xc = X_dm[mask]
        ec = resid[mask]
        score = Xc.T @ ec
        meat += np.outer(score, score)
    dfc_cl = (G / (G - 1)) * ((n - 1) / (n - k))
    V_cl = dfc_cl * bread @ meat @ bread
    se_cl = np.sqrt(np.maximum(np.diag(V_cl), 0))

    ss_res = np.sum(resid**2)
    ss_tot = np.sum(y_dm**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    results = {}
    for i, xc in enumerate(x_cols):
        t_hc1 = betas[i] / se_hc1[i] if se_hc1[i] > 1e-15 else np.nan
        p_hc1 = 2 * sp_stats.t.sf(abs(t_hc1), df=max(n - k, 1))
        t_cl = betas[i] / se_cl[i] if se_cl[i] > 1e-15 else np.nan
        p_cl = 2 * sp_stats.t.sf(abs(t_cl), df=max(G - 1, 1))
        results[xc] = {
            "beta": betas[i], "se_hc1": se_hc1[i], "t_hc1": t_hc1, "p_hc1": p_hc1,
            "se_cl": se_cl[i], "t_cl": t_cl, "p_cl": p_cl,
            "r2": r2, "n": n, "G": G,
        }
    return results


def sig(t):
    return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""


# ══════════════════════════════════════════════════════════════════════
# PART 1: MORATORIUM IV — Wald Estimator
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("PART 1: MORATORIUM IV — Wald Estimator")
print("=" * 72)
print()
print("Logic: China's summer fishing moratorium (Jun-Aug) provides exogenous")
print("variation in dark fishing in SCS neighbor EEZs.")
print("  First stage:  moratorium → dark fishing ↑ in SCS neighbors")
print("  Reduced form: moratorium → AIS fishing ? in SCS neighbors")
print("  Wald = RF/FS = causal displacement estimate")
print()

# ── Construct variables ───────────────────────────────────────────────
scs_panel = panel[panel["eez_id"].isin(SCS_NEIGHBORS)].copy()
scs_panel["moratorium"] = scs_panel["month"].isin([6, 7, 8]).astype(float)

# Z-score AIS within EEZ for comparability with displacement regressions
eez_stats = scs_panel.groupby("eez_id")["ais_fishing_hours"].agg(["mean", "std"])
eez_stats.columns = ["ais_mean", "ais_std"]
eez_stats["ais_std"] = eez_stats["ais_std"].replace(0, np.nan)
scs_panel = scs_panel.merge(eez_stats, on="eez_id", how="left")
scs_panel["ais_z"] = (scs_panel["ais_fishing_hours"] - scs_panel["ais_mean"]) / scs_panel["ais_std"]

# First-difference AIS z-score (within EEZ, sorted by time)
scs_panel.sort_values(["eez_id", "year", "month"], inplace=True)
scs_panel["d_ais_z"] = scs_panel.groupby("eez_id")["ais_z"].diff()

# SAR z-score
sar_stats = scs_panel.groupby("eez_id")["sar_rate"].agg(["mean", "std"])
sar_stats.columns = ["sar_mean", "sar_std"]
sar_stats["sar_std"] = sar_stats["sar_std"].replace(0, np.nan)
scs_panel = scs_panel.merge(sar_stats, on="eez_id", how="left")
scs_panel["sar_z"] = (scs_panel["sar_rate"] - scs_panel["sar_mean"]) / scs_panel["sar_std"]

print(f"SCS panel: {len(scs_panel):,} rows, {scs_panel['eez_id'].nunique()} EEZs")
print()

# ── First Stage: moratorium → SAR dark fishing rate ───────────────────
print("─── First Stage: moratorium → sar_rate (levels) ───")
fs_res = twfe_ols(scs_panel, "sar_rate", ["moratorium"])
if fs_res:
    fs = fs_res["moratorium"]
    print(f"  β_FS  = {fs['beta']:+.6f}")
    print(f"  HC1:  SE={fs['se_hc1']:.6f}  t={fs['t_hc1']:.3f}{sig(fs['t_hc1'])}  p={fs['p_hc1']:.4f}")
    print(f"  Clust: SE={fs['se_cl']:.6f}  t={fs['t_cl']:.3f}{sig(fs['t_cl'])}  p={fs['p_cl']:.4f}")
    print(f"  n={fs['n']}  G={fs['G']}")
    fs_beta = fs['beta']
    fs_se = fs['se_hc1']
    print()

# ── First Stage: moratorium → SAR z-score ─────────────────────────────
print("─── First Stage: moratorium → sar_z (z-scored) ───")
fs_z_res = twfe_ols(scs_panel, "sar_z", ["moratorium"])
if fs_z_res:
    fz = fs_z_res["moratorium"]
    print(f"  β_FS  = {fz['beta']:+.4f}")
    print(f"  HC1:  SE={fz['se_hc1']:.4f}  t={fz['t_hc1']:.3f}{sig(fz['t_hc1'])}  p={fz['p_hc1']:.4f}")
    print(f"  F-stat (weak IV test) = {fz['t_hc1']**2:.2f}")
    fs_z_beta = fz['beta']
    fs_z_se = fz['se_hc1']
    print()

# ── Reduced Form: moratorium → AIS outcomes ───────────────────────────
print("─── Reduced Form: moratorium → AIS outcomes ───")
for outcome, label in [
    ("ais_fishing_hours", "AIS hours (levels)"),
    ("ais_z", "AIS z-score"),
    ("d_ais_z", "ΔAIS z-score (first diff)"),
    ("ais_n_vessels", "AIS vessels"),
]:
    rf_res = twfe_ols(scs_panel, outcome, ["moratorium"])
    if rf_res:
        rf = rf_res["moratorium"]
        print(f"  {label:30s}  β={rf['beta']:+.4f}  t(HC1)={rf['t_hc1']:.3f}{sig(rf['t_hc1'])}  "
              f"t(cl)={rf['t_cl']:.3f}{sig(rf['t_cl'])}  p(HC1)={rf['p_hc1']:.4f}")
print()

# ── Wald Estimator: β_IV = RF / FS ───────────────────────────────────
print("─── Wald Estimator: β_IV = RF / FS ───")
# Use z-scored versions for comparability
rf_z_res = twfe_ols(scs_panel, "ais_z", ["moratorium"])
if rf_z_res and fs_z_res:
    rf_z = rf_z_res["moratorium"]
    wald_beta = rf_z['beta'] / fs_z_beta
    # Delta method SE: se(b/a) ≈ |b/a| * sqrt((se_b/b)^2 + (se_a/a)^2)
    # (assuming independence of numerator and denominator errors)
    wald_se = abs(wald_beta) * np.sqrt(
        (rf_z['se_hc1'] / abs(rf_z['beta']))**2 + (fs_z_se / abs(fs_z_beta))**2
    ) if abs(rf_z['beta']) > 1e-10 and abs(fs_z_beta) > 1e-10 else np.nan
    wald_t = wald_beta / wald_se if wald_se > 1e-10 else np.nan
    wald_p = 2 * sp_stats.norm.sf(abs(wald_t)) if not np.isnan(wald_t) else np.nan

    print(f"  RF β (AIS z ~ moratorium)  = {rf_z['beta']:+.4f}  (t={rf_z['t_hc1']:.3f})")
    print(f"  FS β (SAR z ~ moratorium)  = {fs_z_beta:+.4f}  (t={fz['t_hc1']:.3f})")
    print(f"  Wald β_IV  = {wald_beta:+.4f}")
    print(f"  Wald SE    = {wald_se:.4f}")
    print(f"  Wald t     = {wald_t:.3f}{sig(wald_t)}")
    print(f"  Wald p     = {wald_p:.4f}")
    print()

# ── 2SLS: Formal Implementation ──────────────────────────────────────
print("─── 2SLS: Formal Implementation ───")
print("First stage: sar_z = π₁ · moratorium + EEZ_FE + year_FE + ε")
print("Second stage: ais_z = β · sar_z_hat + EEZ_FE + year_FE + ν")
print()

# Implement 2SLS manually
work_2sls = scs_panel.dropna(subset=["ais_z", "sar_z", "moratorium"]).copy()
n_2sls = len(work_2sls)

fe1_2sls = work_2sls["eez_id"].values
fe2_2sls = work_2sls["year"].values

# Demean all variables
ais_z_dm = demean_twfe(work_2sls["ais_z"].values, fe1_2sls, fe2_2sls)
sar_z_dm = demean_twfe(work_2sls["sar_z"].values, fe1_2sls, fe2_2sls)
mora_dm = demean_twfe(work_2sls["moratorium"].values, fe1_2sls, fe2_2sls)

# First stage: sar_z_dm ~ mora_dm
pi1 = np.sum(mora_dm * sar_z_dm) / np.sum(mora_dm**2)
sar_z_hat = pi1 * mora_dm
fs_resid = sar_z_dm - sar_z_hat

# First-stage F statistic
ss_res_fs = np.sum(fs_resid**2)
ss_tot_fs = np.sum(sar_z_dm**2)
r2_fs = 1 - ss_res_fs / ss_tot_fs
F_stat = r2_fs / (1 - r2_fs) * (n_2sls - 2) / 1  # 1 instrument, 1 endogenous
print(f"  First stage F = {F_stat:.2f}  (rule of thumb: F > 10 for strong instrument)")
print(f"  First stage R² = {r2_fs:.4f}")
print(f"  First stage π₁ = {pi1:+.4f}")
print()

# Second stage: ais_z_dm ~ sar_z_hat
beta_2sls = np.sum(sar_z_hat * ais_z_dm) / np.sum(sar_z_hat**2)
resid_2sls = ais_z_dm - beta_2sls * sar_z_dm  # Use actual sar_z for residuals (not hat)

# SE: use residuals from structural equation with actual regressors
# but variance from predicted regressors
resid_structural = ais_z_dm - beta_2sls * sar_z_dm
sigma2 = np.sum(resid_structural**2) / (n_2sls - 1)
var_beta = sigma2 / np.sum(sar_z_hat**2)
se_2sls = np.sqrt(var_beta)
t_2sls = beta_2sls / se_2sls
p_2sls = 2 * sp_stats.norm.sf(abs(t_2sls))

print(f"  2SLS β      = {beta_2sls:+.4f}")
print(f"  2SLS SE     = {se_2sls:.4f}")
print(f"  2SLS t      = {t_2sls:.3f}{sig(t_2sls)}")
print(f"  2SLS p      = {p_2sls:.4f}")
print(f"  n           = {n_2sls}")
print()

# ── OLS Comparison ────────────────────────────────────────────────────
print("─── OLS Comparison (same sample) ───")
beta_ols = np.sum(sar_z_dm * ais_z_dm) / np.sum(sar_z_dm**2)
resid_ols = ais_z_dm - beta_ols * sar_z_dm
sigma2_ols = np.sum(resid_ols**2) / (n_2sls - 1)
var_ols = sigma2_ols / np.sum(sar_z_dm**2)
se_ols = np.sqrt(var_ols)
t_ols = beta_ols / se_ols
p_ols = 2 * sp_stats.norm.sf(abs(t_ols))

print(f"  OLS β       = {beta_ols:+.4f}")
print(f"  OLS SE      = {se_ols:.4f}")
print(f"  OLS t       = {t_ols:.3f}{sig(t_ols)}")
print(f"  OLS p       = {p_ols:.4f}")
print()

print("─── IV vs OLS Comparison ───")
print(f"  IV/OLS ratio = {beta_2sls / beta_ols:.3f}" if abs(beta_ols) > 1e-10 else "  IV/OLS: OLS ≈ 0")
if abs(beta_ols) > 1e-10:
    if abs(beta_2sls / beta_ols) > 1.5:
        print("  → IV >> OLS: measurement error attenuates OLS (classical story)")
    elif abs(beta_2sls / beta_ols) < 0.67:
        print("  → IV << OLS: OVB inflates OLS; true causal effect is smaller")
    else:
        print("  → IV ≈ OLS: predictive association is close to causal")
print()


# ══════════════════════════════════════════════════════════════════════
# PART 2: EXPANDED IV — DD INSTRUMENT (SCS neighbors vs world)
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("PART 2: DD-INSTRUMENT — SCS neighbors vs rest of world")
print("=" * 72)
print()
print("Instrument: I(SCS_neighbor) × I(moratorium)")
print("This uses all EEZs globally as controls, giving more power.")
print()

# Full panel with moratorium and SCS indicators
full_panel = panel.copy()
full_panel["moratorium"] = full_panel["month"].isin([6, 7, 8]).astype(float)
full_panel["scs"] = full_panel["eez_id"].isin(SCS_NEIGHBORS).astype(float)
full_panel["scs_x_mora"] = full_panel["scs"] * full_panel["moratorium"]

# Z-score AIS within EEZ
eez_stats_full = full_panel.groupby("eez_id")["ais_fishing_hours"].agg(["mean", "std"])
eez_stats_full.columns = ["ais_mean", "ais_std"]
eez_stats_full["ais_std"] = eez_stats_full["ais_std"].replace(0, np.nan)
full_panel = full_panel.merge(eez_stats_full, on="eez_id", how="left")
full_panel["ais_z"] = (full_panel["ais_fishing_hours"] - full_panel["ais_mean"]) / full_panel["ais_std"]

# SAR z-score
sar_stats_full = full_panel.groupby("eez_id")["sar_rate"].agg(["mean", "std"])
sar_stats_full.columns = ["sar_mean", "sar_std"]
sar_stats_full["sar_std"] = sar_stats_full["sar_std"].replace(0, np.nan)
full_panel = full_panel.merge(sar_stats_full, on="eez_id", how="left")
full_panel["sar_z"] = (full_panel["sar_rate"] - full_panel["sar_mean"]) / full_panel["sar_std"]

# Surge indicator (within-EEZ median)
eez_sar_median = full_panel.groupby("eez_id")["sar_rate"].median().to_dict()
full_panel["surge"] = (full_panel["sar_rate"] > full_panel["eez_id"].map(eez_sar_median)).astype(float)

print(f"Full panel: {len(full_panel):,} rows, {full_panel['eez_id'].nunique()} EEZs")
print(f"SCS neighbors: {full_panel['scs'].sum():.0f} rows")
print()

# DD First Stage: scs_x_mora → sar_rate
print("─── DD First Stage: scs_x_mora → SAR rate ───")
dd_fs = twfe_ols(full_panel, "sar_rate", ["scs_x_mora", "moratorium"])
if dd_fs:
    d = dd_fs["scs_x_mora"]
    print(f"  β(SCS×mora)  = {d['beta']:+.6f}")
    print(f"  HC1:  t={d['t_hc1']:.3f}{sig(d['t_hc1'])}  p={d['p_hc1']:.4f}")
    print(f"  Clust: t={d['t_cl']:.3f}{sig(d['t_cl'])}  p={d['p_cl']:.4f}")
    print(f"  n={d['n']}  G={d['G']}")
    dd_fs_beta = d['beta']
    print()

# DD Reduced Form: scs_x_mora → AIS outcomes
print("─── DD Reduced Form: scs_x_mora → AIS outcomes ───")
for outcome, label in [
    ("ais_fishing_hours", "AIS hours"),
    ("ais_z", "AIS z-score"),
    ("ais_n_vessels", "AIS vessels"),
]:
    dd_rf = twfe_ols(full_panel, outcome, ["scs_x_mora", "moratorium"])
    if dd_rf:
        d = dd_rf["scs_x_mora"]
        print(f"  {label:20s}  β={d['beta']:+.4f}  t(HC1)={d['t_hc1']:.3f}{sig(d['t_hc1'])}  "
              f"t(cl)={d['t_cl']:.3f}{sig(d['t_cl'])}  p(cl)={d['p_cl']:.4f}")
print()

# DD Wald estimator
print("─── DD Wald Estimator ───")
dd_rf_z = twfe_ols(full_panel, "ais_z", ["scs_x_mora", "moratorium"])
dd_fs_z = twfe_ols(full_panel, "sar_z", ["scs_x_mora", "moratorium"])
if dd_rf_z and dd_fs_z:
    rf_b = dd_rf_z["scs_x_mora"]["beta"]
    fs_b = dd_fs_z["scs_x_mora"]["beta"]
    rf_se = dd_rf_z["scs_x_mora"]["se_hc1"]
    fs_se = dd_fs_z["scs_x_mora"]["se_hc1"]
    wald_dd = rf_b / fs_b if abs(fs_b) > 1e-10 else np.nan
    wald_dd_se = abs(wald_dd) * np.sqrt(
        (rf_se / abs(rf_b))**2 + (fs_se / abs(fs_b))**2
    ) if abs(rf_b) > 1e-10 and abs(fs_b) > 1e-10 else np.nan
    wald_dd_t = wald_dd / wald_dd_se if wald_dd_se and wald_dd_se > 1e-10 else np.nan
    print(f"  RF β (AIS z)  = {rf_b:+.4f}  (t={dd_rf_z['scs_x_mora']['t_hc1']:.3f})")
    print(f"  FS β (SAR z)  = {fs_b:+.4f}  (t={dd_fs_z['scs_x_mora']['t_hc1']:.3f})")
    print(f"  Wald β_IV     = {wald_dd:+.4f}")
    if not np.isnan(wald_dd_t):
        print(f"  Wald t        = {wald_dd_t:.3f}{sig(wald_dd_t)}")
    print()


# ══════════════════════════════════════════════════════════════════════
# PART 3: LNY MIRROR TEST
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("PART 3: LNY MIRROR TEST — Does AIS recover when dark fishing drops?")
print("=" * 72)
print()
print("If dark fishing CAUSES AIS decline, then when dark fishing drops")
print("(during LNY), AIS should RISE. This is the mirror of displacement.")
print()

# LNY dates (approximate: 1st day of 1st lunar month)
LNY_DATES = {
    2017: (2017, 1, 28), 2018: (2018, 2, 16), 2019: (2019, 2, 5),
    2020: (2020, 1, 25), 2021: (2021, 2, 12), 2022: (2022, 2, 1),
    2023: (2023, 1, 22), 2024: (2024, 2, 10),
}


def lny_exposure(year, month):
    """Fraction of month falling within [LNY-21d, LNY+7d] window."""
    if year not in LNY_DATES:
        return 0.0
    from datetime import date, timedelta
    cy, cm, cd = LNY_DATES[year]
    lny_date = date(cy, cm, cd)
    start = lny_date - timedelta(days=21)
    end = lny_date + timedelta(days=7)

    month_start = date(year, month, 1)
    if month == 12:
        month_end = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        month_end = date(year, month + 1, 1) - timedelta(days=1)
    days_in_month = (month_end - month_start).days + 1

    overlap_start = max(month_start, start)
    overlap_end = min(month_end, end)
    overlap_days = max(0, (overlap_end - overlap_start).days + 1)
    return overlap_days / days_in_month


# Compute LNY exposure for all EEZ-months
full_panel["lny_exposure"] = [
    lny_exposure(int(y), int(m))
    for y, m in zip(full_panel["year"], full_panel["month"])
]

# Identify Chinese-fleet EEZs (East Asia, known LNY-sensitive)
# Use the EEZs with strongest documented Chinese presence
CHINESE_FLEET_EEZS = [
    8486,  # China
    8484,  # Vietnam
    8322,  # Philippines
    8483,  # Malaysia
    8492,  # Indonesia
    8327,  # South Korea
    8487,  # Japan
    8321,  # Taiwan
]

# Also add EEZs from memory: North Korea (biggest LNY dip)
# NK not in our list but may be in data
NK_EEZ = 8488  # approximate, check if in data
if NK_EEZ in set(full_panel["eez_id"]):
    CHINESE_FLEET_EEZS.append(NK_EEZ)

chinese_panel = full_panel[full_panel["eez_id"].isin(CHINESE_FLEET_EEZS)].copy()
print(f"Chinese-fleet EEZs: {len(CHINESE_FLEET_EEZS)} EEZs, {len(chinese_panel):,} rows")
print()

# LNY First Stage: lny_exposure → SAR rate decline
print("─── LNY First Stage: lny_exposure → dark fishing ───")
lny_fs = twfe_ols(chinese_panel, "sar_rate", ["lny_exposure"])
if lny_fs:
    c = lny_fs["lny_exposure"]
    print(f"  β(LNY)  = {c['beta']:+.6f}  (expect NEGATIVE: dark fishing drops during LNY)")
    print(f"  HC1:  t={c['t_hc1']:.3f}{sig(c['t_hc1'])}  p={c['p_hc1']:.4f}")
    print(f"  Clust: t={c['t_cl']:.3f}{sig(c['t_cl'])}  p={c['p_cl']:.4f}")
    print()

# LNY Reduced Form: lny_exposure → AIS outcomes
print("─── LNY Reduced Form: lny_exposure → AIS outcomes ───")
print("If displacement is causal, AIS should RISE when dark fishing drops (LNY)")
for outcome, label in [
    ("ais_fishing_hours", "AIS hours"),
    ("ais_z", "AIS z-score"),
    ("ais_n_vessels", "AIS vessels"),
]:
    lny_rf = twfe_ols(chinese_panel, outcome, ["lny_exposure"])
    if lny_rf:
        c = lny_rf["lny_exposure"]
        print(f"  {label:20s}  β={c['beta']:+.4f}  t(HC1)={c['t_hc1']:.3f}{sig(c['t_hc1'])}  "
              f"t(cl)={c['t_cl']:.3f}{sig(c['t_cl'])}  p(cl)={c['p_cl']:.4f}")
print()
print("NOTE: A POSITIVE β means AIS RISES during LNY = evidence for causal displacement.")
print("      A NULL β means AIS does NOT recover = 28-day holiday too short, or")
print("      stock depletion is persistent, or AIS fleet doesn't respond to dark fishing withdrawal.")
print()

# ── LNY Wald Estimator ────────────────────────────────────────────────
print("─── LNY Wald Estimator ───")
lny_rf_z = twfe_ols(chinese_panel, "ais_z", ["lny_exposure"])
lny_fs_z = twfe_ols(chinese_panel, "sar_z", ["lny_exposure"])
if lny_rf_z and lny_fs_z:
    rf_b = lny_rf_z["lny_exposure"]["beta"]
    fs_b = lny_fs_z["lny_exposure"]["beta"]
    wald_lny = rf_b / fs_b if abs(fs_b) > 1e-10 else np.nan
    print(f"  RF β (AIS z)  = {rf_b:+.4f}  (t={lny_rf_z['lny_exposure']['t_hc1']:.3f})")
    print(f"  FS β (SAR z)  = {fs_b:+.4f}  (t={lny_fs_z['lny_exposure']['t_hc1']:.3f})")
    if not np.isnan(wald_lny):
        print(f"  Wald β_IV     = {wald_lny:+.4f}")
    print()


# ══════════════════════════════════════════════════════════════════════
# PART 4: GLOBAL OLS BENCHMARK (for comparison)
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("PART 4: GLOBAL OLS BENCHMARK — Standard Displacement Regression")
print("=" * 72)
print()

# Global panel: ΔAIS_z ~ surge_lag2
# We need lagged surge. For each EEZ, lag the surge indicator.
full_panel.sort_values(["eez_id", "year", "month"], inplace=True)
full_panel["surge_lag1"] = full_panel.groupby("eez_id")["surge"].shift(1)
full_panel["surge_lag2"] = full_panel.groupby("eez_id")["surge"].shift(2)
full_panel["d_ais_z"] = full_panel.groupby("eez_id")["ais_z"].diff()
full_panel["d_ais_z_lag1"] = full_panel.groupby("eez_id")["d_ais_z"].shift(1)

print("─── OLS EEZ-level: ΔAIS_z ~ surge_{t-2} + ΔAIS_{t-1} ───")
for lag_col, lag_name in [("surge_lag1", "Lag 1"), ("surge_lag2", "Lag 2")]:
    ols_g = twfe_ols(
        full_panel.dropna(subset=[lag_col, "d_ais_z", "d_ais_z_lag1"]),
        "d_ais_z", [lag_col, "d_ais_z_lag1"],
        fe1_col="eez_id", fe2_col="year",
    )
    if ols_g:
        o = ols_g[lag_col]
        print(f"  {lag_name}:  β={o['beta']:+.4f}  t(HC1)={o['t_hc1']:.3f}{sig(o['t_hc1'])}  "
              f"t(cl)={o['t_cl']:.3f}{sig(o['t_cl'])}  p(cl)={o['p_cl']:.4f}  n={o['n']}  G={o['G']}")
print()


# ══════════════════════════════════════════════════════════════════════
# PART 5: LAGGED MORATORIUM INSTRUMENT
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("PART 5: LAGGED MORATORIUM — Does lag structure match displacement?")
print("=" * 72)
print()
print("If the moratorium-induced dark fishing increase causes AIS displacement,")
print("the reduced form should show AIS decline at lag 1-2 months after")
print("the moratorium, not contemporaneously.")
print()

# Create lagged moratorium indicators for SCS neighbors
scs_full = full_panel[full_panel["eez_id"].isin(SCS_NEIGHBORS)].copy()
scs_full.sort_values(["eez_id", "year", "month"], inplace=True)
for lag in range(1, 4):
    scs_full[f"mora_lag{lag}"] = scs_full.groupby("eez_id")["moratorium"].shift(lag)

print("─── Lagged reduced form: AIS ~ moratorium(t-k) ───")
for lag in range(0, 4):
    col = "moratorium" if lag == 0 else f"mora_lag{lag}"
    rf_lag = twfe_ols(scs_full.dropna(subset=[col]), "ais_z", [col])
    if rf_lag:
        r = rf_lag[col]
        print(f"  Lag {lag}:  β(AIS z)={r['beta']:+.4f}  t(HC1)={r['t_hc1']:.3f}{sig(r['t_hc1'])}  "
              f"t(cl)={r['t_cl']:.3f}{sig(r['t_cl'])}  p(HC1)={r['p_hc1']:.4f}")
print()


# ══════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════
print("=" * 72)
print("SUMMARY: CAUSAL IDENTIFICATION RESULTS")
print("=" * 72)
print()
print("Approach                           | β_displacement | t-stat | Interpretation")
print("-" * 85)
print(f"OLS (global, EEZ FE, lag 2)        |  (from above)  |        | Predictive baseline")
if 'beta_2sls' in dir():
    print(f"2SLS (moratorium IV, SCS)           | {beta_2sls:+.4f}         | {t_2sls:.3f}  | Causal (local)")
if 'wald_beta' in dir() and not np.isnan(wald_beta):
    print(f"Wald (moratorium, SCS within)       | {wald_beta:+.4f}         | {wald_t:.3f}  | Causal (SCS)")
if 'wald_dd' in dir() and not np.isnan(wald_dd):
    print(f"Wald (moratorium DD, vs world)      | {wald_dd:+.4f}         | —      | Causal (DD)")
if 'wald_lny' in dir() and not np.isnan(wald_lny):
    print(f"Wald (LNY mirror, East Asia)        | {wald_lny:+.4f}         | —      | Mirror test")
print()
print("Key question: Does IV ≈ OLS? If yes → the displacement finding is causal.")
print("If IV > OLS → OLS has attenuation bias (measurement error in dark fishing).")
print("If IV < OLS → OLS has upward bias (omitted variables).")
print()


# ── Save results ──────────────────────────────────────────────────────
results_rows = []

# Collect all results into a summary dataframe
tests = [
    ("Moratorium_FS_SCS", "sar_rate", fs_res["moratorium"] if fs_res else None),
]
for name, outcome, res_dict in tests:
    if res_dict:
        results_rows.append({
            "test": name, "outcome": outcome,
            "beta": res_dict["beta"],
            "se_hc1": res_dict["se_hc1"], "t_hc1": res_dict["t_hc1"], "p_hc1": res_dict["p_hc1"],
            "se_cl": res_dict["se_cl"], "t_cl": res_dict["t_cl"], "p_cl": res_dict["p_cl"],
            "n": res_dict["n"], "G": res_dict["G"],
        })

if results_rows:
    results_df = pd.DataFrame(results_rows)
    results_df.to_parquet(OUT / "causal_identification_results.parquet", index=False)
    print(f"\nSaved: {OUT / 'causal_identification_results.parquet'}")

print("\nDone.")
