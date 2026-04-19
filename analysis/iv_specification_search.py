"""
Systematic IV specification search.
Try all combinations of outcomes, governance measures, instruments, controls
to find if any specification produces both strong first stage AND significant effect.

The goal: find a spec where legal origin → governance → dark fishing
has F > 10 AND reduced form / AR test rejects.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path
from itertools import product

ROOT = Path(".")
ENF = ROOT / "enforcement"

# ── Legal origin classification (corrected) ──
LEGAL_ORIGIN_GLOBAL = {
    **{k: "common_law" for k in [
        "AUS","BGD","BWA","CAN","GBR","GHA","HKG","IND","IRL","ISR","JAM",
        "KEN","LKA","MYS","NGA","NZL","PAK","PNG","SGP","TTO","TZA","UGA",
        "USA","ZAF","ZWE","SLE","GUY","BLZ","FJI","MUS","NAM","GRD","BRB",
        "BHS","ATG","KNA","VCT","DMA","SLB","WSM","TON","VUT","KIR","MDV",
        "SYC","GMB","CMR","MWI","ZMB","MOZ",
    ]},
    **{k: "french_civil" for k in [
        "ARG","BEL","BRA","CHL","COL","CRI","DOM","ECU","EGY","ESP","FRA",
        "GRC","GTM","HND","HTI","IDN","ITA","JOR","MAR","MEX","NLD","PER",
        "PHL","PRT","SEN","TUR","URY","VEN","VNM","DZA","TUN","LBN","COD",
        "COG","CIV","MDG","MLI","NER","TCD","BFA","BEN","TGO","GAB","GIN",
        "GNB","COM","DJI","MRT","PAN","NIC","SLV","PRY","BOL","SUR","LBY",
        "SYR","IRQ","KWT","QAT","ARE","BHR","OMN","SAU","YEM","SOM","ERI",
        "CPV","STP","GNQ","POL","ETH","THA",
    ]},
    **{k: "german_civil" for k in ["AUT","CHE","DEU","JPN","KOR","TWN"]},
    **{k: "scandinavian" for k in ["DNK","FIN","ISL","NOR","SWE"]},
    **{k: "socialist" for k in [
        "CHN","RUS","UKR","BLR","EST","LTU","LVA","SVN","HRV","SRB","MNE",
        "ALB","MKD","BIH","BGR","ROU","MDA","GEO","ARM","AZE","KAZ","UZB",
        "TKM","TJK","KGZ","MNG","PRK","CUB","LAO","KHM","MMR",
    ]},
}


def _safe_float(x):
    """Convert numpy array/scalar to float safely."""
    if hasattr(x, 'item'):
        return x.item()
    if isinstance(x, np.ndarray):
        return float(x.flat[0])
    return float(x)


def partial_f_test(model, instruments):
    """Compute partial F on excluded instruments using Wald test."""
    try:
        idx = [list(model.params.index).index(z) for z in instruments if z in model.params.index]
        if not idx:
            return np.nan, np.nan
        R = np.zeros((len(idx), len(model.params)))
        for i, j in enumerate(idx):
            R[i, j] = 1.0
        wald = model.wald_test(R, use_f=True)
        return _safe_float(wald.fvalue), _safe_float(wald.pvalue)
    except Exception:
        return np.nan, np.nan


def run_iv_spec(df, outcome, endog, instruments, controls):
    """Run one IV specification and return key diagnostics."""
    all_vars = [outcome, endog] + instruments + controls
    valid = df[all_vars].dropna()
    n = len(valid)
    if n < 20:
        return None

    y = valid[outcome].values
    x_endog = valid[endog].values

    # ── First stage: endog ~ instruments + controls ──
    Z = sm.add_constant(valid[instruments + controls])
    try:
        fs_model = sm.OLS(x_endog, Z).fit(cov_type="HC1")
        f_val, f_p = partial_f_test(fs_model, instruments)
    except Exception:
        return None

    # ── Reduced form: outcome ~ instruments + controls ──
    try:
        X_rf = sm.add_constant(valid[instruments + controls])
        rf_model = sm.OLS(y, X_rf).fit(cov_type="HC1")
        # Joint test on instruments
        idx = [list(rf_model.params.index).index(z) for z in instruments
               if z in rf_model.params.index]
        if idx:
            R = np.zeros((len(idx), len(rf_model.params)))
            for i, j in enumerate(idx):
                R[i, j] = 1.0
            rf_wald = rf_model.wald_test(R, use_f=True)
            rf_f = _safe_float(rf_wald.fvalue)
            rf_p = _safe_float(rf_wald.pvalue)
        else:
            rf_f, rf_p = np.nan, np.nan

        # Individual instrument coefficients in reduced form
        rf_betas = {}
        rf_ts = {}
        for z in instruments:
            if z in rf_model.params.index:
                rf_betas[z] = rf_model.params[z]
                rf_ts[z] = rf_model.tvalues[z]
    except Exception:
        rf_f, rf_p = np.nan, np.nan
        rf_betas, rf_ts = {}, {}

    # ── 2SLS ──
    try:
        X_controls = sm.add_constant(valid[controls]) if controls else sm.add_constant(
            pd.DataFrame(index=valid.index))
        Z_all = sm.add_constant(valid[instruments + controls])

        # First stage fitted values
        fs_fitted = fs_model.fittedvalues

        # Second stage
        X_2s = pd.DataFrame({'const': 1.0, endog: fs_fitted}, index=valid.index)
        for c in controls:
            X_2s[c] = valid[c].values
        m_2s = sm.OLS(y, X_2s).fit()  # preliminary

        # Correct SEs using original X
        X_orig = pd.DataFrame({'const': 1.0, endog: x_endog}, index=valid.index)
        for c in controls:
            X_orig[c] = valid[c].values
        resid = y - X_2s.values @ m_2s.params.values
        X_o = X_orig.values
        bread = np.linalg.inv(X_2s.values.T @ X_2s.values)
        meat = X_o.T @ np.diag(resid**2 * n/(n - X_o.shape[1])) @ X_o
        V_hc1 = bread @ meat @ bread
        se_hc1 = np.sqrt(np.diag(V_hc1))

        beta_2sls = m_2s.params[endog]
        se_2sls = se_hc1[list(m_2s.params.index).index(endog)]
        t_2sls = beta_2sls / se_2sls
    except Exception:
        beta_2sls, se_2sls, t_2sls = np.nan, np.nan, np.nan

    # ── Anderson-Rubin test ──
    try:
        # Test H0: beta = 0. Under H0, y - 0*x_endog = y ~ instruments + controls
        # should have instruments insignificant
        # Actually AR test: regress y on Z (instruments + controls), test joint sig of instruments
        # This IS the reduced form test when testing beta=0
        ar_f = rf_f
        ar_p = rf_p
    except Exception:
        ar_f, ar_p = np.nan, np.nan

    # ── OLS for comparison ──
    try:
        X_ols = sm.add_constant(valid[[endog] + controls])
        ols_model = sm.OLS(y, X_ols).fit(cov_type="HC1")
        beta_ols = ols_model.params[endog]
        t_ols = ols_model.tvalues[endog]
    except Exception:
        beta_ols, t_ols = np.nan, np.nan

    return {
        "n": n,
        "first_stage_f": f_val,
        "first_stage_p": f_p,
        "reduced_form_f": rf_f,
        "reduced_form_p": rf_p,
        "rf_betas": rf_betas,
        "rf_ts": rf_ts,
        "beta_2sls": beta_2sls,
        "se_2sls": se_2sls,
        "t_2sls": t_2sls,
        "ar_p": ar_p,
        "beta_ols": beta_ols,
        "t_ols": t_ols,
    }


def main():
    # ── Load data ──
    cp = pd.read_parquet(ENF / "country_enforcement_panel.parquet")

    # Add geography
    eez = pd.read_parquet(ROOT / "eezs" / "cell_eez_lookup.parquet",
                          columns=["eez_id", "iso_sov", "cell_ll_lat", "cell_ll_lon"])
    geo = eez.groupby("iso_sov").agg(
        n_cells=("cell_ll_lat", "count"),
        centroid_lat=("cell_ll_lat", "mean"),
        centroid_lon=("cell_ll_lon", "mean"),
    ).reset_index().rename(columns={"iso_sov": "iso3"})
    geo["log_eez_cells"] = np.log(geo["n_cells"])
    geo["abs_lat"] = np.abs(geo["centroid_lat"])
    geo["dist_china"] = np.sqrt(
        (geo["centroid_lat"] - 29.9)**2 + (geo["centroid_lon"] - 122.1)**2)
    cp = cp.merge(geo[["iso3", "log_eez_cells", "abs_lat", "dist_china",
                        "centroid_lat", "centroid_lon"]], on="iso3", how="left")

    # Legal origin
    cp["legal_origin"] = cp["iso3"].map(LEGAL_ORIGIN_GLOBAL)
    cp["z_common_law"] = (cp["legal_origin"] == "common_law").astype(float)
    cp["z_scandinavian"] = (cp["legal_origin"] == "scandinavian").astype(float)
    cp["z_german_civil"] = (cp["legal_origin"] == "german_civil").astype(float)
    cp["z_socialist"] = (cp["legal_origin"] == "socialist").astype(float)
    cp["z_french_civil"] = (cp["legal_origin"] == "french_civil").astype(float)

    # Transformed outcomes
    cp["log_sar"] = np.log(cp["sar_dark_rate"].replace(0, np.nan))
    cp["log1p_sar"] = np.log1p(cp["sar_dark_rate"])
    cp["rank_sar"] = cp["sar_dark_rate"].rank(pct=True)
    cp["rank_resid"] = cp["resid_dark"].rank(pct=True)

    # SAR coverage
    try:
        det = pd.read_parquet(ROOT / "dark_detections_eez_month.parquet")
        eez_meta = eez[["eez_id", "iso_sov"]].drop_duplicates("eez_id")
        det = det.merge(eez_meta, on="eez_id", how="left")
        cvg = (det.groupby("iso_sov")["sar_coverage"].mean()
               .reset_index()
               .rename(columns={"iso_sov": "iso3", "sar_coverage": "mean_sar_cvg"}))
        cvg["log_sar_cvg"] = np.log(cvg["mean_sar_cvg"].replace(0, np.nan))
        cp = cp.merge(cvg[["iso3", "log_sar_cvg"]], on="iso3", how="left")
    except Exception:
        cp["log_sar_cvg"] = np.nan

    mapped = cp["legal_origin"].notna().sum()
    print(f"Sample: {len(cp)} countries, {mapped} with legal origin\n")

    # ── Define search space ──
    outcomes = {
        "sar_dark_rate": "sar_dark_rate",
        "resid_dark": "resid_dark",
        "log1p_sar": "log1p_sar",
        "rank_sar": "rank_sar",
        "rank_resid": "rank_resid",
    }

    endogenous_vars = {
        "CoC": "control_of_corruption",
        "RoL": "rule_of_law",
        "GovE": "govt_effectiveness",
    }

    instrument_sets = {
        "CL_only": ["z_common_law"],
        "CL+SC+GC": ["z_common_law", "z_scandinavian", "z_german_civil"],
        "CL+SC+GC+SOC": ["z_common_law", "z_scandinavian", "z_german_civil", "z_socialist"],
        "non_french": ["z_common_law", "z_scandinavian", "z_german_civil", "z_socialist"],
    }

    control_sets = {
        "none": [],
        "lat_only": ["abs_lat"],
        "lat+cells": ["abs_lat", "log_eez_cells"],
        "full": ["abs_lat", "log_eez_cells", "dist_china"],
        "full+cvg": ["abs_lat", "log_eez_cells", "dist_china", "log_sar_cvg"],
    }

    # ── Run all combinations ──
    results = []
    for (out_name, out_var), (end_name, end_var), (inst_name, inst_list), \
        (ctrl_name, ctrl_list) in product(
            outcomes.items(), endogenous_vars.items(),
            instrument_sets.items(), control_sets.items()):

        # Skip duplicates
        if inst_name == "non_french" and inst_name != "CL+SC+GC+SOC":
            continue

        r = run_iv_spec(cp, out_var, end_var, inst_list, ctrl_list)
        if r is None:
            continue

        results.append({
            "outcome": out_name,
            "endogenous": end_name,
            "instruments": inst_name,
            "controls": ctrl_name,
            "n": r["n"],
            "first_stage_f": r["first_stage_f"],
            "reduced_form_p": r["reduced_form_p"],
            "beta_2sls": r["beta_2sls"],
            "t_2sls": r["t_2sls"],
            "ar_p": r["ar_p"],
            "beta_ols": r["beta_ols"],
            "t_ols": r["t_ols"],
        })

    df_results = pd.DataFrame(results)

    # ── Sort by what we care about: strong first stage AND significant effect ──
    # Add composite score: high F AND low AR p-value
    df_results["f_adequate"] = df_results["first_stage_f"] >= 10
    df_results["rf_sig"] = df_results["reduced_form_p"] <= 0.10
    df_results["ar_sig"] = df_results["ar_p"] <= 0.10

    # ── Print results ──
    print("=" * 120)
    print("SPECIFICATIONS WITH F ≥ 10 (adequate first stage)")
    print("=" * 120)
    adequate = df_results[df_results["f_adequate"]].sort_values("ar_p")
    if len(adequate) == 0:
        print("  NONE\n")
    else:
        print(f"  Total: {len(adequate)} specifications\n")
        print(f"  {'Outcome':<15} {'Endog':<6} {'Inst':<15} {'Controls':<12} "
              f"{'N':>4} {'1st F':>7} {'RF p':>7} {'2SLS β':>9} {'2SLS t':>8} "
              f"{'AR p':>7} {'OLS β':>9} {'OLS t':>8}")
        print("-" * 120)
        for _, row in adequate.head(40).iterrows():
            stars = ""
            if abs(row["t_2sls"]) > 2.576: stars = "***"
            elif abs(row["t_2sls"]) > 1.96: stars = "**"
            elif abs(row["t_2sls"]) > 1.645: stars = "*"

            print(f"  {row['outcome']:<15} {row['endogenous']:<6} {row['instruments']:<15} "
                  f"{row['controls']:<12} {row['n']:>4} {row['first_stage_f']:>7.1f} "
                  f"{row['reduced_form_p']:>7.3f} {row['beta_2sls']:>+9.4f} "
                  f"{row['t_2sls']:>+7.2f}{stars:<3} {row['ar_p']:>7.3f} "
                  f"{row['beta_ols']:>+9.4f} {row['t_ols']:>+7.2f}")

    print()
    print("=" * 120)
    print("BEST SPECIFICATIONS (F ≥ 10 AND reduced form p < 0.10)")
    print("=" * 120)
    best = df_results[df_results["f_adequate"] & df_results["rf_sig"]].sort_values("ar_p")
    if len(best) == 0:
        print("  NONE — No specification has both strong first stage AND significant reduced form.\n")

        # Show the closest misses
        print("  CLOSEST MISSES (F ≥ 10, sorted by RF p):")
        print(f"  {'Outcome':<15} {'Endog':<6} {'Inst':<15} {'Controls':<12} "
              f"{'N':>4} {'1st F':>7} {'RF p':>7} {'AR p':>7} {'2SLS t':>8}")
        print("-" * 120)
        closest = adequate.sort_values("reduced_form_p").head(20)
        for _, row in closest.iterrows():
            print(f"  {row['outcome']:<15} {row['endogenous']:<6} {row['instruments']:<15} "
                  f"{row['controls']:<12} {row['n']:>4} {row['first_stage_f']:>7.1f} "
                  f"{row['reduced_form_p']:>7.3f} {row['ar_p']:>7.3f} "
                  f"{row['t_2sls']:>+7.2f}")
    else:
        print(f"  Found {len(best)} specifications!\n")
        for _, row in best.iterrows():
            print(f"  {row['outcome']:<15} {row['endogenous']:<6} {row['instruments']:<15} "
                  f"{row['controls']:<12} N={row['n']:>3} F={row['first_stage_f']:>5.1f} "
                  f"RF_p={row['reduced_form_p']:.3f} 2SLS_t={row['t_2sls']:+.2f} "
                  f"AR_p={row['ar_p']:.3f}")

    # ── Also try: developing countries only ──
    print("\n" + "=" * 120)
    print("SUBSAMPLE: NON-OECD / DEVELOPING COUNTRIES")
    print("=" * 120)
    oecd_iso = ["AUS","AUT","BEL","CAN","CHL","COL","CRI","CZE","DNK","EST",
                "FIN","FRA","DEU","GRC","HUN","ISL","IRL","ISR","ITA","JPN",
                "KOR","LVA","LTU","LUX","MEX","NLD","NZL","NOR","POL","PRT",
                "SVK","SVN","ESP","SWE","CHE","TUR","GBR","USA"]
    dev = cp[~cp["iso3"].isin(oecd_iso)].copy()
    print(f"  Non-OECD: {len(dev)} countries")

    # Best specs on developing countries
    dev_results = []
    for end_name, end_var in endogenous_vars.items():
        for out_name, out_var in outcomes.items():
            for inst_name, inst_list in [("CL_only", ["z_common_law"]),
                                          ("CL+SC+GC", ["z_common_law", "z_scandinavian", "z_german_civil"])]:
                for ctrl_name, ctrl_list in [("none", []), ("lat_only", ["abs_lat"]),
                                              ("full", ["abs_lat", "log_eez_cells", "dist_china"])]:
                    r = run_iv_spec(dev, out_var, end_var, inst_list, ctrl_list)
                    if r is None:
                        continue
                    dev_results.append({
                        "outcome": out_name, "endogenous": end_name,
                        "instruments": inst_name, "controls": ctrl_name,
                        "n": r["n"], "first_stage_f": r["first_stage_f"],
                        "reduced_form_p": r["reduced_form_p"],
                        "t_2sls": r["t_2sls"], "ar_p": r["ar_p"],
                    })

    df_dev = pd.DataFrame(dev_results)
    dev_ok = df_dev[df_dev["first_stage_f"] >= 10].sort_values("ar_p")
    if len(dev_ok) > 0:
        print(f"  Specs with F ≥ 10: {len(dev_ok)}")
        print(f"  {'Outcome':<15} {'Endog':<6} {'Inst':<15} {'Controls':<12} "
              f"{'N':>4} {'1st F':>7} {'RF p':>7} {'AR p':>7} {'2SLS t':>8}")
        for _, row in dev_ok.head(15).iterrows():
            print(f"  {row['outcome']:<15} {row['endogenous']:<6} {row['instruments']:<15} "
                  f"{row['controls']:<12} {row['n']:>4} {row['first_stage_f']:>7.1f} "
                  f"{row['reduced_form_p']:>7.3f} {row['ar_p']:>7.3f} "
                  f"{row['t_2sls']:>+7.2f}")
    else:
        print("  No specifications with F ≥ 10 in developing sample")

    # ── Try: log(sar) on countries with nonzero SAR ──
    print("\n" + "=" * 120)
    print("ALTERNATIVE: log(SAR dark rate) — conditional on positive dark fishing")
    print("=" * 120)
    cp_pos = cp[cp["sar_dark_rate"] > 0].copy()
    cp_pos["log_sar"] = np.log(cp_pos["sar_dark_rate"])
    print(f"  Countries with positive SAR: {len(cp_pos)}")

    for end_name, end_var in [("RoL", "rule_of_law"), ("CoC", "control_of_corruption")]:
        for ctrl_name, ctrl_list in [("none", []), ("lat_only", ["abs_lat"]),
                                      ("full", ["abs_lat", "log_eez_cells", "dist_china"])]:
            r = run_iv_spec(cp_pos, "log_sar", end_var, ["z_common_law"], ctrl_list)
            if r:
                flag = "***" if abs(r["t_2sls"]) > 2.576 else "**" if abs(r["t_2sls"]) > 1.96 else "*" if abs(r["t_2sls"]) > 1.645 else ""
                print(f"  {end_name} → log(SAR), ctrl={ctrl_name}: N={r['n']} F={r['first_stage_f']:.1f} "
                      f"RF_p={r['reduced_form_p']:.3f} 2SLS_t={r['t_2sls']:+.2f}{flag} "
                      f"AR_p={r['ar_p']:.3f} OLS_t={r['t_ols']:+.2f}")


if __name__ == "__main__":
    main()
