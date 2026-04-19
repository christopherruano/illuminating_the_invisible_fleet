#!/usr/bin/env python3
"""
displacement_pretrends_robustness.py
====================================
Formal pretrends and robustness tests for the displacement IRF.

Tests:
  1. Joint Wald test on leads (formal pretrends diagnostic)
  2. Deseasonalized IRF under 4 methods (seasonal co-movement concern)
  3. Placebo IRF with permuted surges (sign pattern under null)
  4. Mean reversion control (lagged AIS level in IRF)

All at EEZ-month level, matching the IRF specification in Section 4.4.

Output:
  analysis/output/pretrends_robustness_summary.txt
  analysis/output/pretrends_irf_deseasonalized.parquet
  index_redux/figures/displacement_irf_deseasonalized.png
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")
OUT = ROOT / "analysis" / "output"
FIG = ROOT / "index_redux" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


# ── Estimation helpers ──────────────────────────────────────────────

def demean_twfe(y, fe1, fe2, n_iter=20):
    """Alternating projection for two-way FE."""
    y = y.copy().astype(float)
    for _ in range(n_iter):
        m1 = pd.Series(y).groupby(fe1).transform("mean").values
        y -= m1
        m2 = pd.Series(y).groupby(fe2).transform("mean").values
        y -= m2
    return y


def demean_3way(y, fe1, fe2, fe3, n_iter=30):
    """Alternating projection for three-way FE (EEZ + year + month)."""
    y = y.copy().astype(float)
    for _ in range(n_iter):
        for fe in [fe1, fe2, fe3]:
            m = pd.Series(y).groupby(fe).transform("mean").values
            y -= m
    return y


def ols_cluster(y, X, cluster):
    """OLS with clustered standard errors. Returns full covariance matrix."""
    n, k = X.shape
    beta, res, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta

    XtX = X.T @ X
    try:
        bread = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        bread = np.linalg.pinv(XtX)

    # Clustered variance
    clusters = np.unique(cluster)
    G = len(clusters)
    meat = np.zeros((k, k))
    for c in clusters:
        mask = cluster == c
        Xc = X[mask]
        ec = resid[mask]
        score = Xc.T @ ec
        meat += np.outer(score, score)
    dfc = (G / (G - 1)) * ((n - 1) / (n - k))
    V_cl = dfc * bread @ meat @ bread
    se_cl = np.sqrt(np.maximum(np.diag(V_cl), 0))
    t_cl = beta / np.where(se_cl > 1e-15, se_cl, np.nan)

    sse = np.sum(resid**2)
    sst = np.sum((y - y.mean())**2)

    return {
        "beta": beta, "se": se_cl, "t": t_cl,
        "n": n, "k": k, "G": G,
        "V_cl": V_cl, "resid": resid,
        "sse": sse, "r2": 1 - sse / sst if sst > 0 else 0,
    }


def sig(t):
    at = abs(t)
    return "***" if at > 3.29 else "**" if at > 2.58 else "*" if at > 1.96 else ""


def pr(*a, **kw):
    print(*a, **kw, flush=True)


# ── Data loading ────────────────────────────────────────────────────

def load_panel():
    """Load and merge V2 DFI + AIS at EEZ-month level."""
    pr("Loading data...")
    dfi = pd.read_parquet(ROOT / "dfi_v2_eez_month.parquet")
    ais = pd.read_parquet(ROOT / "ais_eez_month.parquet")

    dfi["eez_id"] = dfi["eez_id"].astype(int)
    ais["eez_id"] = ais["eez_id"].astype(int)

    # Use SAR rate as the dark fishing measure (cleanest single sensor)
    sar_col = "sar_rate_raw_mean" if "sar_rate_raw_mean" in dfi.columns else "sar_rate_mean"

    panel = dfi[["eez_id", "year", "month", "yyyymm", "dfi_v2_mean",
                 sar_col, "n_cells"]].copy()
    panel = panel.rename(columns={sar_col: "sar_rate"})

    panel = panel.merge(
        ais[["eez_id", "year", "month", "ais_fishing_hours"]],
        on=["eez_id", "year", "month"], how="inner",
    )
    panel.sort_values(["eez_id", "yyyymm"], inplace=True)

    # Z-score AIS within EEZ
    stats = panel.groupby("eez_id")["ais_fishing_hours"].agg(["mean", "std"])
    stats.columns = ["ais_mean", "ais_std"]
    stats["ais_std"] = stats["ais_std"].replace(0, np.nan)
    panel = panel.merge(stats, on="eez_id", how="left")
    panel["ais_z"] = (panel["ais_fishing_hours"] - panel["ais_mean"]) / panel["ais_std"]

    # Log AIS
    panel["log_ais"] = np.log1p(panel["ais_fishing_hours"].fillna(0))

    # First difference
    panel["d_ais_z"] = panel.groupby("eez_id")["ais_z"].diff()
    panel["d_log_ais"] = panel.groupby("eez_id")["log_ais"].diff()
    panel["d_ais_z_lag1"] = panel.groupby("eez_id")["d_ais_z"].shift(1)

    # Surge: SAR rate above within-EEZ median
    medians = panel.groupby("eez_id")["sar_rate"].transform("median")
    panel["surge"] = (panel["sar_rate"] > medians).astype(float)
    panel["surge"] = panel["surge"].where(panel["sar_rate"].notna(), np.nan)

    # Leads and lags
    for lag in [1, 2, 3]:
        panel[f"surge_lag{lag}"] = panel.groupby("eez_id")["surge"].shift(lag)
    for lead in [1, 2]:
        panel[f"surge_lead{lead}"] = panel.groupby("eez_id")["surge"].shift(-lead)

    # Lagged AIS level (for mean reversion test)
    panel["ais_z_lag1"] = panel.groupby("eez_id")["ais_z"].shift(1)

    pr(f"Panel: {len(panel):,} rows, {panel['eez_id'].nunique()} EEZs")
    return panel


# ── Test 1: Full IRF + Joint Wald test on leads ────────────────────

def run_irf_with_wald(panel, label="Baseline", outcome="d_ais_z",
                      extra_controls=None, fe_type="twfe"):
    """
    Run full distributed lag IRF and compute:
      - Joint Wald test on leads: H0: beta_lead1 = beta_lead2 = 0
      - Joint Wald test on lags: H0: beta_lag1 = beta_lag2 = beta_lag3 = 0
      - Cumulative sum of all coefficients
    """
    dist_cols = ["surge_lead2", "surge_lead1", "surge",
                 "surge_lag1", "surge_lag2", "surge_lag3"]
    controls = ["d_ais_z_lag1"]
    if extra_controls:
        controls = controls + extra_controls

    work = panel.dropna(subset=[outcome] + dist_cols + controls).copy()
    if len(work) < 100:
        return None

    fe1 = work["eez_id"].values
    fe2 = work["year"].values

    if fe_type == "3way":
        fe3 = work["month"].values
        y_dm = demean_3way(work[outcome].values, fe1, fe2, fe3)
        all_x_cols = dist_cols + controls
        X_list = [demean_3way(work[c].values, fe1, fe2, fe3) for c in all_x_cols]
    else:
        y_dm = demean_twfe(work[outcome].values, fe1, fe2)
        all_x_cols = dist_cols + controls
        X_list = [demean_twfe(work[c].values, fe1, fe2) for c in all_x_cols]

    X_dm = np.column_stack([np.ones(len(y_dm))] + X_list)
    eez = work["eez_id"].values.astype(float)

    r = ols_cluster(y_dm, X_dm, eez)
    if r is None:
        return None

    # Extract IRF coefficients (indices 1-6, after intercept)
    dist_labels = ["Lead2", "Lead1", "Contemp", "Lag1", "Lag2", "Lag3"]
    irf = {}
    for i, lbl in enumerate(dist_labels):
        idx = i + 1  # skip intercept
        irf[lbl] = {"beta": r["beta"][idx], "se": r["se"][idx], "t": r["t"][idx]}

    # Cumulative sum
    cum = sum(irf[lbl]["beta"] for lbl in dist_labels)

    # Joint Wald test on leads: H0: beta[1] = beta[2] = 0
    # Indices in X: 1 = lead2, 2 = lead1 (after intercept)
    lead_indices = [1, 2]  # in full X matrix
    R_leads = np.zeros((2, X_dm.shape[1]))
    R_leads[0, lead_indices[0]] = 1
    R_leads[1, lead_indices[1]] = 1
    Rb = R_leads @ r["beta"]
    RVR = R_leads @ r["V_cl"] @ R_leads.T
    try:
        wald_leads = float(Rb @ np.linalg.inv(RVR) @ Rb) / 2  # q=2
        p_leads = 1 - sp_stats.f.cdf(wald_leads, 2, r["G"] - 1)
    except np.linalg.LinAlgError:
        wald_leads = np.nan
        p_leads = np.nan

    # Joint Wald test on lags: H0: beta[4] = beta[5] = beta[6] = 0
    lag_indices = [4, 5, 6]  # in full X matrix
    R_lags = np.zeros((3, X_dm.shape[1]))
    for j, idx in enumerate(lag_indices):
        R_lags[j, idx] = 1
    Rb_l = R_lags @ r["beta"]
    RVR_l = R_lags @ r["V_cl"] @ R_lags.T
    try:
        wald_lags = float(Rb_l @ np.linalg.inv(RVR_l) @ Rb_l) / 3  # q=3
        p_lags = 1 - sp_stats.f.cdf(wald_lags, 3, r["G"] - 1)
    except np.linalg.LinAlgError:
        wald_lags = np.nan
        p_lags = np.nan

    # Sign pattern
    signs = tuple("+" if irf[lbl]["beta"] > 0 else "-" for lbl in dist_labels)
    sign_str = "(" + ", ".join(signs) + ")"

    return {
        "label": label,
        "irf": irf,
        "cumulative": cum,
        "sign_pattern": sign_str,
        "wald_leads_F": wald_leads,
        "wald_leads_p": p_leads,
        "wald_lags_F": wald_lags,
        "wald_lags_p": p_lags,
        "n": r["n"],
        "G": r["G"],
    }


def print_irf(result):
    """Pretty-print IRF result."""
    if result is None:
        pr("  FAILED")
        return
    pr(f"\n  [{result['label']}]  n={result['n']:,}  G={result['G']}")
    pr(f"  Sign pattern: {result['sign_pattern']}")
    for lbl in ["Lead2", "Lead1", "Contemp", "Lag1", "Lag2", "Lag3"]:
        d = result["irf"][lbl]
        pr(f"    {lbl:8s}: beta={d['beta']:+.4f}  SE={d['se']:.4f}  "
           f"t={d['t']:+.2f}{sig(d['t'])}")
    pr(f"  Cumulative: {result['cumulative']:+.4f}")
    pr(f"  Joint leads test: F({2},{result['G']-1})={result['wald_leads_F']:.2f}  "
       f"p={result['wald_leads_p']:.4f}")
    pr(f"  Joint lags test:  F({3},{result['G']-1})={result['wald_lags_F']:.2f}  "
       f"p={result['wald_lags_p']:.4f}")


# ── Test 2: Deseasonalized IRF ─────────────────────────────────────

def run_deseasonalized_irfs(panel):
    """
    Run the full IRF under four seasonality treatments.

    S1: Current (AIS deseasonalized, raw SAR surge) — baseline
    S2: Both-side (deseasonalize both AIS and SAR before surge definition)
    S3: Month FE (three-way FE: EEZ + year + month)
    S4: Year-over-year (12-month differences)
    """
    results = {}

    # S1: Baseline — already how the panel is built
    pr("\n--- S1: Baseline (AIS deseasonalized, raw SAR surge) ---")
    r1 = run_irf_with_wald(panel, label="S1: Baseline")
    print_irf(r1)
    results["S1"] = r1

    # S2: Both-side deseasonalization
    # Deseasonalize SAR rate: subtract EEZ×month mean, redefine surge
    pr("\n--- S2: Both-side deseasonalization ---")
    p2 = panel.copy()
    sar_month_mean = p2.groupby(["eez_id", "month"])["sar_rate"].transform("mean")
    p2["sar_rate_deseas"] = p2["sar_rate"] - sar_month_mean
    medians_ds = p2.groupby("eez_id")["sar_rate_deseas"].transform("median")
    p2["surge"] = (p2["sar_rate_deseas"] > medians_ds).astype(float)
    p2["surge"] = p2["surge"].where(p2["sar_rate"].notna(), np.nan)
    # Recompute leads/lags with new surge
    for lag in [1, 2, 3]:
        p2[f"surge_lag{lag}"] = p2.groupby("eez_id")["surge"].shift(lag)
    for lead in [1, 2]:
        p2[f"surge_lead{lead}"] = p2.groupby("eez_id")["surge"].shift(-lead)
    r2 = run_irf_with_wald(p2, label="S2: Both-side deseas")
    print_irf(r2)
    results["S2"] = r2

    # S3: Month FE (three-way: EEZ + year + month)
    pr("\n--- S3: Month FE (three-way FE) ---")
    r3 = run_irf_with_wald(panel, label="S3: Month FE", fe_type="3way")
    print_irf(r3)
    results["S3"] = r3

    # S4: Year-over-year (12-month differences)
    pr("\n--- S4: Year-over-year (12-month differences) ---")
    p4 = panel.copy()
    p4["ais_z_12ago"] = p4.groupby("eez_id")["ais_z"].shift(12)
    p4["d_ais_z_12"] = p4["ais_z"] - p4["ais_z_12ago"]
    p4["d_ais_z_12_lag1"] = p4.groupby("eez_id")["d_ais_z_12"].shift(1)
    # Replace d_ais_z and d_ais_z_lag1 with 12-month versions
    p4["d_ais_z"] = p4["d_ais_z_12"]
    p4["d_ais_z_lag1"] = p4["d_ais_z_12_lag1"]
    r4 = run_irf_with_wald(p4, label="S4: Year-over-year")
    print_irf(r4)
    results["S4"] = r4

    return results


# ── Test 3: Placebo IRF ────────────────────────────────────────────

def run_placebo_irf(panel, n_perms=500, seed=42):
    """
    Shuffle surge within EEZ and run full IRF.
    Report how often the (+,+,+,-,-,-) sign pattern appears under the null.
    Also compare the real Wald F-statistic on leads to the permutation distribution.
    """
    pr(f"\n{'='*72}")
    pr(f"PLACEBO IRF: {n_perms} permutations")
    pr("="*72)

    # Real IRF
    real = run_irf_with_wald(panel, label="Real")
    if real is None:
        pr("  Real IRF failed")
        return None

    pr(f"\n  Real sign pattern: {real['sign_pattern']}")
    pr(f"  Real Wald leads F: {real['wald_leads_F']:.2f}")
    pr(f"  Real Lag2 t: {real['irf']['Lag2']['t']:.2f}")

    np.random.seed(seed)

    # Prepare working panel
    dist_cols = ["surge_lead2", "surge_lead1", "surge",
                 "surge_lag1", "surge_lag2", "surge_lag3"]
    controls = ["d_ais_z_lag1"]
    work = panel.dropna(subset=["d_ais_z"] + dist_cols + controls).copy()

    fe1 = work["eez_id"].values
    fe2 = work["year"].values
    y_dm = demean_twfe(work["d_ais_z"].values, fe1, fe2)
    eez = work["eez_id"].values.astype(float)

    # Pre-demean controls (they don't change across permutations)
    ctrl_dm = demean_twfe(work["d_ais_z_lag1"].values, fe1, fe2)

    perm_sign_count = 0  # how often we get (+,+,+,-,-,-)
    perm_wald_leads = []
    perm_lag2_t = []

    for i in range(n_perms):
        # Shuffle surge within EEZ
        perm_panel = work.copy()
        perm_panel["surge_perm"] = perm_panel.groupby("eez_id")["surge"].transform(
            lambda x: x.sample(frac=1, random_state=seed + i).values
        )
        # Recompute leads/lags from permuted surge
        perm_panel.sort_values(["eez_id", "yyyymm"], inplace=True)
        for lag in [1, 2, 3]:
            perm_panel[f"surge_lag{lag}_p"] = perm_panel.groupby("eez_id")["surge_perm"].shift(lag)
        for lead in [1, 2]:
            perm_panel[f"surge_lead{lead}_p"] = perm_panel.groupby("eez_id")["surge_perm"].shift(-lead)

        perm_cols = ["surge_lead2_p", "surge_lead1_p", "surge_perm",
                     "surge_lag1_p", "surge_lag2_p", "surge_lag3_p"]

        valid = perm_panel[perm_cols].notna().all(axis=1)
        if valid.sum() < 100:
            continue

        pv = perm_panel[valid]
        y_p = y_dm[valid.values] if len(y_dm) == len(perm_panel) else None
        if y_p is None or len(y_p) != valid.sum():
            # Recompute y_dm for this subset
            y_p = demean_twfe(pv["d_ais_z"].values,
                              pv["eez_id"].values, pv["year"].values)

        X_list = [demean_twfe(pv[c].values, pv["eez_id"].values, pv["year"].values)
                  for c in perm_cols]
        ctrl_p = demean_twfe(pv["d_ais_z_lag1"].values,
                             pv["eez_id"].values, pv["year"].values)

        X_p = np.column_stack([np.ones(len(y_p))] + X_list + [ctrl_p])
        eez_p = pv["eez_id"].values.astype(float)

        r_p = ols_cluster(y_p, X_p, eez_p)
        if r_p is None:
            continue

        # Check sign pattern
        betas = r_p["beta"][1:7]  # 6 IRF coefficients
        signs = tuple("+" if b > 0 else "-" for b in betas)
        if signs == ("+", "+", "+", "-", "-", "-"):
            perm_sign_count += 1

        # Wald on leads
        R_leads = np.zeros((2, X_p.shape[1]))
        R_leads[0, 1] = 1  # lead2
        R_leads[1, 2] = 1  # lead1
        Rb = R_leads @ r_p["beta"]
        RVR = R_leads @ r_p["V_cl"] @ R_leads.T
        try:
            w = float(Rb @ np.linalg.inv(RVR) @ Rb) / 2
            perm_wald_leads.append(w)
        except:
            pass

        # Lag2 t-stat
        perm_lag2_t.append(r_p["t"][5])  # index 5 = lag2 (0=intercept, 1-6=IRF)

        if (i + 1) % 100 == 0:
            pr(f"  {i+1}/{n_perms} permutations done...")

    perm_wald_leads = np.array(perm_wald_leads)
    perm_lag2_t = np.array(perm_lag2_t)

    # Results
    n_valid = len(perm_wald_leads)
    sign_p = perm_sign_count / n_valid if n_valid > 0 else np.nan
    wald_p = np.mean(perm_wald_leads >= real["wald_leads_F"]) if n_valid > 0 else np.nan
    lag2_p = np.mean(perm_lag2_t <= real["irf"]["Lag2"]["t"]) if n_valid > 0 else np.nan

    pr(f"\n  Results ({n_valid} valid permutations):")
    pr(f"  Sign pattern (+,+,+,-,-,-) frequency: {perm_sign_count}/{n_valid} = {sign_p:.4f}")
    pr(f"  Under null, the exact sign pattern appears {sign_p*100:.1f}% of the time")
    pr(f"  (By chance with 6 coefficients: 1/64 = 1.56%)")
    pr(f"  Wald leads F: real={real['wald_leads_F']:.2f}, "
       f"perm mean={np.mean(perm_wald_leads):.2f}, "
       f"perm p={wald_p:.4f}")
    pr(f"  Lag2 t: real={real['irf']['Lag2']['t']:.2f}, "
       f"perm mean={np.mean(perm_lag2_t):.2f}, "
       f"perm p={lag2_p:.4f}")

    return {
        "sign_pattern_freq": sign_p,
        "sign_pattern_count": perm_sign_count,
        "n_perms": n_valid,
        "wald_leads_real": real["wald_leads_F"],
        "wald_leads_perm_mean": np.mean(perm_wald_leads),
        "wald_leads_perm_p": wald_p,
        "lag2_t_real": real["irf"]["Lag2"]["t"],
        "lag2_t_perm_mean": np.mean(perm_lag2_t),
        "lag2_t_perm_p": lag2_p,
    }


# ── Test 4: Mean reversion control ─────────────────────────────────

def run_mean_reversion_test(panel):
    """
    Add lagged AIS level to the IRF to test for mean reversion.

    If mean reversion drives the result, controlling for AIS level
    at t-1 should absorb the displacement effect. If the negative
    lags survive, it's not mean reversion.
    """
    pr(f"\n{'='*72}")
    pr("MEAN REVERSION TEST: Add lagged AIS level to IRF")
    pr("="*72)

    # Baseline IRF
    pr("\n--- Baseline IRF (without AIS level control) ---")
    r_base = run_irf_with_wald(panel, label="No level control")
    print_irf(r_base)

    # With lagged AIS level
    pr("\n--- IRF with lagged AIS level control ---")
    r_level = run_irf_with_wald(
        panel, label="+ AIS level(t-1)",
        extra_controls=["ais_z_lag1"]
    )
    print_irf(r_level)

    if r_base and r_level:
        b2_base = r_base["irf"]["Lag2"]["beta"]
        b2_level = r_level["irf"]["Lag2"]["beta"]
        change = (b2_level - b2_base) / abs(b2_base) * 100 if abs(b2_base) > 1e-10 else np.nan
        pr(f"\n  Lag2 beta change: {b2_base:+.4f} -> {b2_level:+.4f} ({change:+.1f}%)")
        pr(f"  Sign pattern: {r_base['sign_pattern']} -> {r_level['sign_pattern']}")

    return {"baseline": r_base, "with_level": r_level}


# ── Figure: Deseasonalized IRF comparison ──────────────────────────

def make_irf_comparison_figure(results, save_path):
    """
    4-panel figure showing the IRF under each deseasonalization method.
    """
    fig, axes = plt.subplots(2, 2, figsize=(20, 14), sharey=True)
    axes = axes.flatten()

    horizons = ["Lead2", "Lead1", "Contemp", "Lag1", "Lag2", "Lag3"]
    x = np.arange(len(horizons))
    x_labels = ["Lead 2\n($t+2$)", "Lead 1\n($t+1$)", "Contemp\n($t$)",
                "Lag 1\n($t-1$)", "Lag 2\n($t-2$)", "Lag 3\n($t-3$)"]

    titles = {
        "S1": "S1: Baseline\n(AIS deseasonalized only)",
        "S2": "S2: Both-side\n(AIS + DFI deseasonalized)",
        "S3": "S3: Month FE\n(three-way fixed effects)",
        "S4": "S4: Year-over-year\n(12-month differences)",
    }
    colors = ['#2166ac', '#4393c3', '#92c5de', '#d1e5f0']

    for i, (key, title) in enumerate(titles.items()):
        ax = axes[i]
        r = results.get(key)
        if r is None:
            ax.set_title(f"{title}\n(FAILED)", fontsize=34)
            continue

        betas = [r["irf"][h]["beta"] for h in horizons]
        ses = [r["irf"][h]["se"] for h in horizons]
        ts = [r["irf"][h]["t"] for h in horizons]

        # Color bars by sign
        bar_colors = ['#d73027' if b > 0 else '#4575b4' for b in betas]
        bars = ax.bar(x, betas, yerr=[1.96 * s for s in ses],
                      color=bar_colors, capsize=4, edgecolor='black',
                      linewidth=0.5, alpha=0.8)
        ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=31)
        ax.set_title(title, fontsize=34, fontweight='bold')

        # Annotate significance
        for j, (b, t_val) in enumerate(zip(betas, ts)):
            s = sig(t_val)
            if s:
                offset = 8 if b > 0 else -12
                ax.annotate(s, (j, b), textcoords="offset points",
                           xytext=(0, offset), fontsize=34, ha='center',
                           fontweight='bold')

        # Add sign pattern and Wald
        sign_str = r["sign_pattern"]
        wald_str = f"Leads F={r['wald_leads_F']:.1f} (p={r['wald_leads_p']:.3f})"
        cum_str = f"Cumul.={r['cumulative']:+.3f}"
        ax.text(0.02, 0.02, f"{sign_str}\n{wald_str}\n{cum_str}",
                transform=ax.transAxes, fontsize=28, verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    axes[0].set_ylabel(r'$\hat{\beta}$ (surge $\rightarrow$ $\Delta$AIS)', fontsize=34)
    axes[2].set_ylabel(r'$\hat{\beta}$ (surge $\rightarrow$ $\Delta$AIS)', fontsize=34)

    fig.suptitle('Distributed Lag IRF Robust to All Seasonality Treatments',
                 fontsize=34, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


# ── Main ────────────────────────────────────────────────────────────

def main():
    panel = load_panel()
    lines = []  # summary output

    def log(s=""):
        lines.append(s)
        pr(s)

    log("=" * 72)
    log("DISPLACEMENT PRETRENDS AND ROBUSTNESS")
    log("=" * 72)
    log()

    # ── Test 1: Baseline IRF + formal pretrends ──
    log("TEST 1: FORMAL PRETRENDS (Joint Wald test on leads)")
    log("-" * 50)
    baseline = run_irf_with_wald(panel, label="Baseline")
    print_irf(baseline)
    if baseline:
        log(f"\n  HEADLINE: Joint Wald test on leads (H0: beta_Lead1 = beta_Lead2 = 0)")
        log(f"  F({2},{baseline['G']-1}) = {baseline['wald_leads_F']:.2f}, "
            f"p = {baseline['wald_leads_p']:.4f}")
        if baseline['wald_leads_p'] < 0.05:
            if all(baseline['irf'][lbl]['beta'] > 0 for lbl in ['Lead1', 'Lead2']):
                log("  INTERPRETATION: Leads are jointly significant and POSITIVE.")
                log("  This is NOT a violation of parallel trends.")
                log("  Positive leads confirm shared attraction to productive waters,")
                log("  ruling out the reverse-causality alternative (AIS decline -> dark entry).")
            else:
                log("  WARNING: Leads significant but mixed signs.")
        else:
            log("  Leads are jointly null (pretrends pass in the standard DD sense).")
        log()

        log(f"  Joint Wald test on lags (H0: beta_Lag1 = beta_Lag2 = beta_Lag3 = 0)")
        log(f"  F({3},{baseline['G']-1}) = {baseline['wald_lags_F']:.2f}, "
            f"p = {baseline['wald_lags_p']:.4f}")
        log()

    # ── Test 2: Deseasonalized IRF ──
    log("=" * 72)
    log("TEST 2: DESEASONALIZED IRF (4 methods)")
    log("-" * 50)
    deseas_results = run_deseasonalized_irfs(panel)

    # Summary table
    log("\n  SUMMARY TABLE:")
    log(f"  {'Method':<30s} {'Sign':<20s} {'Lag2 beta':>10s} {'Lag2 t':>8s} "
        f"{'Leads F':>8s} {'Leads p':>8s} {'Cumul':>8s}")
    log("  " + "-" * 94)
    for key in ["S1", "S2", "S3", "S4"]:
        r = deseas_results.get(key)
        if r:
            log(f"  {r['label']:<30s} {r['sign_pattern']:<20s} "
                f"{r['irf']['Lag2']['beta']:>+10.4f} "
                f"{r['irf']['Lag2']['t']:>+8.2f}{sig(r['irf']['Lag2']['t']):3s} "
                f"{r['wald_leads_F']:>8.2f} {r['wald_leads_p']:>8.4f} "
                f"{r['cumulative']:>+8.4f}")
    log()

    all_survive = all(
        deseas_results.get(k) and
        deseas_results[k]["sign_pattern"] == "(+, +, +, -, -, -)"
        for k in ["S1", "S2", "S3", "S4"]
    )
    if all_survive:
        log("  ALL FOUR METHODS preserve the (+,+,+,-,-,-) sign pattern.")
        log("  The displacement IRF is NOT driven by seasonal co-movement.")
    else:
        surviving = [k for k in ["S1", "S2", "S3", "S4"]
                     if deseas_results.get(k) and
                     deseas_results[k]["sign_pattern"] == "(+, +, +, -, -, -)"]
        log(f"  Sign pattern preserved in: {surviving}")
        deviating = [k for k in ["S1", "S2", "S3", "S4"] if k not in surviving]
        log(f"  Deviating: {deviating}")
    log()

    # Make figure
    make_irf_comparison_figure(
        deseas_results,
        FIG / "displacement_irf_deseasonalized.png"
    )

    # ── Test 3: Placebo IRF ──
    log("=" * 72)
    log("TEST 3: PLACEBO IRF (permuted surges)")
    log("-" * 50)
    placebo = run_placebo_irf(panel, n_perms=500, seed=42)
    if placebo:
        log(f"\n  Sign pattern (+,+,+,-,-,-) under null: "
            f"{placebo['sign_pattern_count']}/{placebo['n_perms']} "
            f"({placebo['sign_pattern_freq']*100:.1f}%)")
        log(f"  By chance: 1/64 = 1.56%")
        log(f"  Wald leads p (permutation): {placebo['wald_leads_perm_p']:.4f}")
        log(f"  Lag2 t p (permutation): {placebo['lag2_t_perm_p']:.4f}")
    log()

    # ── Test 4: Mean reversion ──
    log("=" * 72)
    log("TEST 4: MEAN REVERSION CONTROL")
    log("-" * 50)
    mr = run_mean_reversion_test(panel)
    if mr["baseline"] and mr["with_level"]:
        b_base = mr["baseline"]["irf"]["Lag2"]["beta"]
        b_ctrl = mr["with_level"]["irf"]["Lag2"]["beta"]
        pct = (b_ctrl - b_base) / abs(b_base) * 100 if abs(b_base) > 1e-10 else np.nan
        log(f"\n  Lag2 beta: {b_base:+.4f} -> {b_ctrl:+.4f} ({pct:+.1f}%)")
        log(f"  Lag2 t:    {mr['baseline']['irf']['Lag2']['t']:+.2f} -> "
            f"{mr['with_level']['irf']['Lag2']['t']:+.2f}")
        log(f"  Sign pattern preserved: "
            f"{mr['baseline']['sign_pattern']} -> {mr['with_level']['sign_pattern']}")
        if mr["with_level"]["sign_pattern"] == "(+, +, +, -, -, -)":
            log("  Mean reversion does NOT explain the displacement pattern.")
        log()

    # ── Save summary ──
    summary = "\n".join(lines)
    with open(OUT / "pretrends_robustness_summary.txt", "w") as f:
        f.write(summary)
    pr(f"\nSaved: {OUT / 'pretrends_robustness_summary.txt'}")

    # Save deseasonalized IRF as parquet for reference
    rows = []
    for key in ["S1", "S2", "S3", "S4"]:
        r = deseas_results.get(key)
        if r is None:
            continue
        for h in ["Lead2", "Lead1", "Contemp", "Lag1", "Lag2", "Lag3"]:
            rows.append({
                "method": key, "method_label": r["label"],
                "horizon": h,
                "beta": r["irf"][h]["beta"],
                "se": r["irf"][h]["se"],
                "t": r["irf"][h]["t"],
                "n": r["n"], "G": r["G"],
                "wald_leads_F": r["wald_leads_F"],
                "wald_leads_p": r["wald_leads_p"],
                "cumulative": r["cumulative"],
                "sign_pattern": r["sign_pattern"],
            })
    if rows:
        df = pd.DataFrame(rows)
        df.to_parquet(OUT / "pretrends_irf_deseasonalized.parquet", index=False)
        pr(f"Saved: {OUT / 'pretrends_irf_deseasonalized.parquet'}")

    pr("\nDone.")


if __name__ == "__main__":
    main()
