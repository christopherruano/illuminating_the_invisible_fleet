#!/usr/bin/env python3
"""
Belt and Road Initiative as Instrument for Chinese Fleet Expansion
==================================================================

IV Strategy:
  China's Belt and Road Initiative (BRI) creates bilateral infrastructure ties
  with coastal nations. These ties facilitate entry of Chinese distant-water
  fishing (DWF) vessels through fishing access agreements, port infrastructure,
  and political influence.

  First stage:  CHN_hours_it = α + β·BRI_it + EEZ_FE + Year_FE + ε
  Second stage: dark_fishing_it = α + β·CHN_hours_hat_it + EEZ_FE + Year_FE + ε
  Reduced form: dark_fishing_it = α + β·BRI_it + EEZ_FE + Year_FE + ε

  Bartik alternative (Dreher et al. 2021):
    Z_it = CHN_global_fleet_t × baseline_BRI_exposure_i
    → More defensible exclusion restriction (supply-push identification)

BRI MoU dates from publicly documented sources:
  Green Finance & Development Center (Fudan University)
  AidData (William & Mary)
  Government press releases and MoU registries

Design parallels enforcement/psma_parties.py — encoding known policy events.
"""
import os, sys, warnings, gc
from time import time
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
OUT_DIR = os.path.dirname(__file__)
os.makedirs(FIG_DIR, exist_ok=True)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def pr(*a, **kw):
    print(*a, **kw, flush=True)

def sig(t):
    return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""

# ============================================================================
# BRI MOU SIGNING DATES
# ============================================================================
# ISO3 → (year, month) of BRI MoU signing
# Sources: GFDC (Fudan), AidData, government press releases
# Only coastal nations with EEZs in the dataset are included.
# Countries NOT listed are never-treated controls.
BRI_MOU_DATES = {
    # --- Africa ---
    "DJI": (2017, 1),   # Djibouti
    "EGY": (2016, 1),   # Egypt (framework 2016)
    "ETH": (2017, 5),   # Ethiopia (landlocked but has Djibouti access)
    "GAB": (2018, 12),  # Gabon
    "GHA": (2018, 9),   # Ghana
    "GIN": (2018, 9),   # Guinea
    "KEN": (2017, 5),   # Kenya
    "MDG": (2017, 3),   # Madagascar
    "MRT": (2018, 9),   # Mauritania
    "MAR": (2017, 11),  # Morocco
    "MOZ": (2018, 5),   # Mozambique
    "NAM": (2018, 3),   # Namibia
    "NGA": (2018, 9),   # Nigeria
    "SEN": (2018, 7),   # Senegal
    "SLE": (2018, 12),  # Sierra Leone
    "ZAF": (2018, 9),   # South Africa
    "TZA": (2017, 5),   # Tanzania
    "TUN": (2018, 7),   # Tunisia
    "AGO": (2018, 10),  # Angola
    "CMR": (2018, 11),  # Cameroon
    "COG": (2018, 3),   # Congo (Republic)
    "GNB": (2018, 6),   # Guinea-Bissau
    "LBY": (2018, 7),   # Libya
    "MUS": (2018, 9),   # Mauritius
    "SOM": (2018, 12),  # Somalia
    "SDN": (2018, 9),   # Sudan
    # --- Southeast Asia + Pacific ---
    "BGD": (2016, 10),  # Bangladesh
    "KHM": (2017, 5),   # Cambodia
    "FJI": (2018, 11),  # Fiji
    "IDN": (2017, 5),   # Indonesia
    "LAO": (2017, 11),  # Laos (landlocked)
    "MYS": (2017, 5),   # Malaysia
    "MMR": (2018, 9),   # Myanmar
    "PAK": (2015, 4),   # Pakistan (CPEC)
    "PNG": (2018, 6),   # Papua New Guinea
    "PHL": (2018, 11),  # Philippines
    "WSM": (2018, 9),   # Samoa
    "SLB": (2019, 10),  # Solomon Islands
    "LKA": (2014, 9),   # Sri Lanka (Hambantota port)
    "THA": (2017, 9),   # Thailand
    "TLS": (2017, 9),   # Timor-Leste
    "TON": (2018, 11),  # Tonga
    "VUT": (2018, 11),  # Vanuatu
    "VNM": (2017, 11),  # Vietnam
    # --- Latin America ---
    "ARG": (2022, 2),   # Argentina
    "BOL": (2018, 6),   # Bolivia (landlocked)
    "CHL": (2018, 11),  # Chile
    "CRI": (2018, 9),   # Costa Rica
    "CUB": (2018, 9),   # Cuba
    "DOM": (2018, 11),  # Dominican Republic
    "ECU": (2018, 12),  # Ecuador
    "SLV": (2018, 11),  # El Salvador
    "JAM": (2019, 4),   # Jamaica
    "PAN": (2017, 11),  # Panama
    "PER": (2019, 4),   # Peru
    "SUR": (2018, 9),   # Suriname
    "TTO": (2018, 5),   # Trinidad and Tobago
    "URY": (2018, 8),   # Uruguay
    "VEN": (2018, 9),   # Venezuela
    # --- Middle East ---
    "IRN": (2016, 1),   # Iran
    "OMN": (2018, 5),   # Oman
    "SAU": (2017, 3),   # Saudi Arabia
    "ARE": (2018, 7),   # UAE
    "TUR": (2015, 11),  # Turkey (framework)
    "QAT": (2014, 11),  # Qatar
    "KWT": (2018, 11),  # Kuwait
    "BHR": (2018, 9),   # Bahrain
    "YEM": (2019, 1),   # Yemen
    # --- Europe (BRI signatories with EEZs) ---
    "GRC": (2018, 8),   # Greece (Piraeus port)
    "ITA": (2019, 3),   # Italy (exited Dec 2023)
    "PRT": (2018, 12),  # Portugal
    "HRV": (2017, 11),  # Croatia
    "SVN": (2018, 9),   # Slovenia
    "BGR": (2018, 7),   # Bulgaria
    "ROU": (2018, 11),  # Romania
    "EST": (2017, 11),  # Estonia
    "LVA": (2017, 11),  # Latvia
    "LTU": (2017, 4),   # Lithuania
    "HUN": (2015, 6),   # Hungary (landlocked)
    # --- South/Central Asia ---
    "MDV": (2017, 12),  # Maldives
    "MNG": (2014, 8),   # Mongolia (landlocked)
    "NPL": (2017, 5),   # Nepal (landlocked)
    "KGZ": (2018, 9),   # Kyrgyzstan (landlocked)
    "TJK": (2018, 9),   # Tajikistan (landlocked)
    "UZB": (2017, 5),   # Uzbekistan (landlocked)
}

# Notable NON-BRI coastal nations (explicit controls):
# USA, CAN, GBR, FRA, DEU, ESP, NOR, ISL, SWE, FIN, DNK, BEL, NLD,
# IRL, JPN, KOR (framework only), AUS, NZL, TWN, IND, BRA, MEX, COL, RUS


def bri_to_dataframe():
    """Convert BRI MoU dates to a DataFrame with yyyymm treatment timing."""
    rows = []
    for iso3, (year, month) in BRI_MOU_DATES.items():
        yyyymm = year * 100 + month
        rows.append({"iso3": iso3, "bri_year": year, "bri_month": month,
                      "bri_yyyymm": yyyymm})
    return pd.DataFrame(rows)


# ============================================================================
# DATA LOADING
# ============================================================================
def load_panel():
    """Build EEZ-year panel with Chinese hours, dark fishing, and BRI treatment."""
    pr("Loading data...")

    # 1. Chinese fishing share by EEZ-year
    chn = pd.read_parquet(os.path.join(ROOT, "ais_chinese_share_global.parquet"))
    chn["eez_id"] = chn["eez_id"].astype(int)

    # 2. Dark detections aggregated to EEZ-year
    dd = pd.read_parquet(os.path.join(ROOT, "dark_detections_eez_month.parquet"))
    dd["eez_id"] = dd["eez_id"].astype(int)
    dd_year = dd.groupby(["eez_id", "year"]).agg(
        sar_dark=("sar_detect_dark_fishing", "sum"),
        sar_coverage=("sar_coverage", "sum"),
        total_dark=("total_dark_detections", "sum"),
        viirs_detections=("viirs_detections", "sum"),
    ).reset_index()
    dd_year["sar_rate"] = dd_year["sar_dark"] / dd_year["sar_coverage"].replace(0, np.nan)

    # 3. DFI V2 aggregated to EEZ-year
    v2 = pd.read_parquet(os.path.join(ROOT, "dfi_v2_eez_month.parquet"))
    v2["eez_id"] = v2["eez_id"].astype(int)
    v2_year = v2.groupby(["eez_id", "year"]).agg(
        dfi_v2=("dfi_v2_exp_mean", "mean"),
        sar_rate_raw=("sar_rate_raw_mean", "mean"),
        n_cells=("n_cells", "mean"),
    ).reset_index()

    # 4. EEZ → ISO mapping
    eez_meta = pd.read_csv(os.path.join(ROOT, "eezs/eez_boundaries.csv"),
                           usecols=["eez_id", "eez_name", "sovereign", "iso_sov"])

    # 5. BRI treatment
    bri = bri_to_dataframe()

    # 6. Merge everything
    panel = chn.merge(dd_year, on=["eez_id", "year"], how="outer")
    panel = panel.merge(v2_year, on=["eez_id", "year"], how="left")
    panel = panel.merge(eez_meta, on="eez_id", how="left")

    # BRI treatment: merge by iso_sov
    panel = panel.merge(bri.rename(columns={"iso3": "iso_sov"}),
                        on="iso_sov", how="left")

    # Treatment indicator: 1 if year >= BRI signing year
    panel["bri_treated"] = 0
    mask = panel["bri_year"].notna()
    panel.loc[mask, "bri_treated"] = (
        panel.loc[mask, "year"] >= panel.loc[mask, "bri_year"]
    ).astype(int)

    # Treatment groups for CS estimator
    panel["bri_group"] = panel["bri_year"].fillna(0).astype(int)

    # Log transforms
    panel["log_chn_hrs"] = np.log1p(panel["chn_fishing_hours"].fillna(0))
    panel["log_dark"] = np.log1p(panel["total_dark"].fillna(0))
    panel["log_total_ais"] = np.log1p(panel["total_fishing_hours"].fillna(0))

    # Filter to years with fishing data overlap (2017-2024)
    panel = panel[panel["year"].between(2017, 2024)].copy()

    # Governance controls
    try:
        gov = pd.read_parquet(os.path.join(ROOT, "enforcement/wb_governance.parquet"))
        panel = panel.merge(gov.rename(columns={"iso3": "iso_sov"}),
                            on=["iso_sov", "year"], how="left")
    except Exception:
        pass

    pr(f"  Panel: {len(panel)} EEZ-years, {panel['eez_id'].nunique()} EEZs, "
       f"{panel['iso_sov'].nunique()} countries")
    pr(f"  BRI treated: {panel['bri_treated'].sum()} EEZ-years, "
       f"{panel.loc[panel['bri_group']>0, 'eez_id'].nunique()} EEZs")
    pr(f"  Never-treated: {panel.loc[panel['bri_group']==0, 'eez_id'].nunique()} EEZs")

    return panel


# ============================================================================
# OLS HELPERS (from enforcement.py pattern)
# ============================================================================
def fe_demean(v, eez_ids, year_ids, max_iter=50, tol=1e-10):
    """Alternating projection for two-way FE demeaning. Returns demeaned v."""
    v = v.astype(float).copy()
    for _ in range(max_iter):
        old = v.copy()
        # Subtract EEZ means
        for eid in np.unique(eez_ids):
            m = eez_ids == eid
            v[m] -= np.nanmean(v[m])
        # Subtract year means
        for yr in np.unique(year_ids):
            m = year_ids == yr
            v[m] -= np.nanmean(v[m])
        # Check convergence
        if np.max(np.abs(v - old)) < tol:
            break
    return v


def ols_cluster(y, X, clusters):
    """OLS with clustered standard errors."""
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X, cl = y[mask], X[mask], clusters[mask]
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    # Clustered variance (Cameron & Miller)
    uids = np.unique(cl)
    G = len(uids)
    meat = np.zeros((k, k))
    for uid in uids:
        idx = cl == uid
        Xu = X[idx]
        eu = resid[idx]
        s = Xu.T @ eu
        meat += np.outer(s, s)
    bread = np.linalg.inv(X.T @ X)
    scale = G / (G - 1) * (n - 1) / (n - k)
    V = scale * bread @ meat @ bread
    se = np.sqrt(np.diag(V))
    t = beta / se
    return beta, se, t, n, G


def iv_2sls(y, X_endog, X_exog, Z, clusters):
    """Two-stage least squares with clustered SEs.

    y = outcome
    X_endog = endogenous regressor(s) (n,1)
    X_exog = exogenous controls including constant (n,k)
    Z = instrument(s) (n,1)
    clusters = cluster IDs
    """
    mask = (np.isfinite(y) & np.all(np.isfinite(X_endog), axis=1) &
            np.all(np.isfinite(X_exog), axis=1) & np.all(np.isfinite(Z), axis=1))
    y, X_en, X_ex, Z, cl = y[mask], X_endog[mask], X_exog[mask], Z[mask], clusters[mask]

    # First stage: regress endogenous on instruments + exogenous
    W = np.column_stack([Z, X_ex])
    n, _ = W.shape
    gamma = np.linalg.lstsq(W, X_en, rcond=None)[0]
    X_en_hat = W @ gamma
    first_stage_resid = X_en - X_en_hat

    # First-stage F-stat (partial F on excluded instrument Z)
    # Full model residuals vs restricted (no Z)
    gamma_r = np.linalg.lstsq(X_ex, X_en, rcond=None)[0]
    resid_r = X_en - X_ex @ gamma_r
    ssr_full = np.sum(first_stage_resid ** 2)
    ssr_rest = np.sum(resid_r ** 2)
    k_z = Z.shape[1] if Z.ndim > 1 else 1
    k_total = W.shape[1]
    F_stat = ((ssr_rest - ssr_full) / k_z) / (ssr_full / (n - k_total))

    # Second stage: y on predicted endogenous + exogenous
    X_2 = np.column_stack([X_en_hat, X_ex])
    beta_2sls = np.linalg.lstsq(X_2, y, rcond=None)[0]

    # Residuals using ACTUAL endogenous (not predicted) for correct SEs
    X_actual = np.column_stack([X_en, X_ex])
    resid_2 = y - X_actual @ beta_2sls

    # Clustered SEs on second stage
    k2 = X_2.shape[1]
    uids = np.unique(cl)
    G = len(uids)
    meat = np.zeros((k2, k2))
    for uid in uids:
        idx = cl == uid
        Xu = X_2[idx]
        eu = resid_2[idx]
        s = Xu.T @ eu
        meat += np.outer(s, s)
    bread = np.linalg.inv(X_2.T @ X_2)
    scale = G / (G - 1) * (n - 1) / (n - k2)
    V = scale * bread @ meat @ bread
    se = np.sqrt(np.diag(V))
    t = beta_2sls / se

    return beta_2sls, se, t, n, G, F_stat


# ============================================================================
# ANALYSIS 1: REDUCED FORM — BRI → Dark Fishing
# ============================================================================
def analysis_1_reduced_form(panel):
    pr("\n" + "=" * 70)
    pr("ANALYSIS 1: REDUCED FORM — BRI Signing → Dark Fishing & Chinese Hours")
    pr("=" * 70)

    outcomes = [
        ("log_chn_hrs",     "log(Chinese AIS Hours)"),
        ("chinese_share_ais", "Chinese Share of AIS"),
        ("sar_rate",        "SAR Dark Fishing Rate"),
        ("log_dark",        "log(Total Dark Detections)"),
        ("log_total_ais",   "log(Total AIS Hours)"),
    ]

    results = []
    for col, label in outcomes:
        df = panel.dropna(subset=[col, "bri_treated", "eez_id", "year"]).copy()
        if len(df) < 50:
            pr(f"  {label}: insufficient data ({len(df)} obs)")
            continue

        # Demean by EEZ and year FE
        y_raw = df[col].values.astype(float)
        # Manual FE demeaning
        eez_ids = df["eez_id"].values
        years = df["year"].values
        x_raw = df["bri_treated"].values.astype(float)

        # Grand mean + within transformation
        eez_means_y = {}
        year_means_y = {}
        eez_means_x = {}
        year_means_x = {}
        for eid in np.unique(eez_ids):
            m = eez_ids == eid
            eez_means_y[eid] = np.nanmean(y_raw[m])
            eez_means_x[eid] = np.nanmean(x_raw[m])
        for yr in np.unique(years):
            m = years == yr
            year_means_y[yr] = np.nanmean(y_raw[m])
            year_means_x[yr] = np.nanmean(x_raw[m])

        y_dm = y_raw.copy()
        x_dm = x_raw.copy()
        for i in range(len(y_dm)):
            y_dm[i] -= eez_means_y[eez_ids[i]] + year_means_y[years[i]] - np.nanmean(y_raw)
            x_dm[i] -= eez_means_x[eez_ids[i]] + year_means_x[years[i]] - np.nanmean(x_raw)

        # OLS on demeaned with EEZ-clustered SEs
        X = x_dm.reshape(-1, 1)
        beta, se, t_stat, n, G = ols_cluster(y_dm, X, eez_ids)

        pr(f"\n  {label}:")
        pr(f"    BRI beta = {beta[0]:+.6f}, SE = {se[0]:.6f}, "
           f"t = {t_stat[0]:+.3f}{sig(t_stat[0])}")
        pr(f"    n = {n}, EEZ clusters = {G}")

        # Unconditional means
        treated = df[df["bri_treated"] == 1][col]
        control = df[df["bri_treated"] == 0][col]
        pr(f"    Treated mean = {treated.mean():.4f}, Control mean = {control.mean():.4f}")

        results.append({
            "analysis": "reduced_form", "outcome": col, "label": label,
            "beta": beta[0], "se": se[0], "t": t_stat[0], "n": n, "G": G
        })

    return results


# ============================================================================
# ANALYSIS 2: FIRST STAGE — BRI → Chinese Fleet Presence
# ============================================================================
def analysis_2_first_stage(panel):
    pr("\n" + "=" * 70)
    pr("ANALYSIS 2: FIRST STAGE — BRI → Chinese Fleet Presence (Detail)")
    pr("=" * 70)

    # Focus on EEZs with any dark fishing data
    df = panel.dropna(subset=["chn_fishing_hours", "eez_id", "year"]).copy()

    # Timing: how many EEZs signed BRI before vs during our panel?
    bri_eezs = df[df["bri_group"] > 0][["eez_id", "bri_year"]].drop_duplicates()
    pr(f"\n  BRI-signing EEZs in panel: {len(bri_eezs)}")
    pre_panel = bri_eezs[bri_eezs["bri_year"] < 2017]
    in_panel = bri_eezs[bri_eezs["bri_year"].between(2017, 2024)]
    pr(f"    Pre-panel (always-treated, signed before 2017): {len(pre_panel)}")
    pr(f"    In-panel (switchers, signed 2017-2024): {len(in_panel)}")
    pr(f"    Signing year distribution:")
    for yr in sorted(in_panel["bri_year"].unique()):
        n = len(in_panel[in_panel["bri_year"] == yr])
        pr(f"      {yr}: {n} EEZs")

    # Intensive margin: among BRI countries, Chinese hours growth
    bri_countries = df[df["bri_group"] > 0]
    non_bri = df[df["bri_group"] == 0]
    pr(f"\n  Chinese hours by BRI status:")
    for yr in sorted(df["year"].unique()):
        bri_yr = bri_countries[bri_countries["year"] == yr]["chn_fishing_hours"]
        non_yr = non_bri[non_bri["year"] == yr]["chn_fishing_hours"]
        pr(f"    {yr}: BRI mean = {bri_yr.mean():,.0f} hrs "
           f"(n={len(bri_yr)}), Non-BRI = {non_yr.mean():,.0f} hrs (n={len(non_yr)})")

    # Event study: years relative to BRI signing
    in_panel_df = df[df["bri_year"].between(2017, 2024)].copy()
    in_panel_df["rel_year"] = in_panel_df["year"] - in_panel_df["bri_year"]
    pr(f"\n  Event study around BRI signing (in-panel switchers only):")
    pr(f"  n = {len(in_panel_df)}, EEZs = {in_panel_df['eez_id'].nunique()}")

    es_data = []
    for ry in sorted(in_panel_df["rel_year"].unique()):
        sub = in_panel_df[in_panel_df["rel_year"] == ry]
        es_data.append({
            "rel_year": ry,
            "mean_chn_hrs": sub["chn_fishing_hours"].mean(),
            "mean_chn_share": sub["chinese_share_ais"].mean(),
            "mean_sar_rate": sub["sar_rate"].mean(),
            "mean_dark": sub["total_dark"].mean(),
            "n_eez": sub["eez_id"].nunique(),
            "n_obs": len(sub),
        })
    es = pd.DataFrame(es_data)
    pr(f"\n  Rel Year | CHN Hrs    | CHN Share | SAR Rate | Dark Det   | N EEZs")
    pr(f"  " + "-" * 72)
    for _, r in es.iterrows():
        marker = " <<<" if r["rel_year"] == 0 else ""
        pr(f"      {r['rel_year']:+3.0f}  | {r['mean_chn_hrs']:>10,.0f} | "
           f"{r['mean_chn_share']:.4f}    | {r['mean_sar_rate']:.4f}   | "
           f"{r['mean_dark']:>10,.0f} | {r['n_eez']:>3.0f}{marker}")

    return es


# ============================================================================
# ANALYSIS 3: BARTIK / SHIFT-SHARE IV (Dreher et al. 2021 style)
# ============================================================================
def analysis_3_bartik_iv(panel):
    pr("\n" + "=" * 70)
    pr("ANALYSIS 3: BARTIK SHIFT-SHARE IV (Dreher et al. 2021 style)")
    pr("=" * 70)

    # Construct Bartik instrument:
    # Z_it = CHN_global_fleet_t × baseline_BRI_exposure_i
    #
    # Time-varying shift: aggregate Chinese DWF fishing hours globally
    # Cross-sectional share: cumulative BRI indicator (binary or continuous)

    df = panel.dropna(subset=["chn_fishing_hours", "sar_rate", "eez_id", "year"]).copy()

    # Global Chinese fleet by year (supply-side shock)
    chn_global = df.groupby("year")["chn_fishing_hours"].sum().reset_index()
    chn_global.columns = ["year", "chn_global_hrs"]
    # Normalize to 2017 = 1
    base = chn_global.loc[chn_global["year"] == 2017, "chn_global_hrs"].values[0]
    chn_global["chn_fleet_index"] = chn_global["chn_global_hrs"] / base

    pr("\n  Chinese global fleet index (2017 = 1.0):")
    for _, r in chn_global.iterrows():
        pr(f"    {int(r['year'])}: {r['chn_fleet_index']:.3f} "
           f"({r['chn_global_hrs']:,.0f} hrs)")

    df = df.merge(chn_global[["year", "chn_fleet_index"]], on="year", how="left")

    # Cross-sectional exposure: BRI member (binary)
    df["bri_ever"] = (df["bri_group"] > 0).astype(int)

    # Bartik instrument: fleet_index × BRI_ever
    df["bartik_z"] = df["chn_fleet_index"] * df["bri_ever"]

    # Also construct lagged BRI treatment as instrument
    df["bri_lag1"] = 0
    mask = df["bri_year"].notna()
    df.loc[mask, "bri_lag1"] = (df.loc[mask, "year"] > df.loc[mask, "bri_year"]).astype(int)

    results = []

    # --- FIRST STAGE: Bartik → Chinese hours ---
    pr("\n  --- First Stage: Bartik Z → log(Chinese Hours) ---")
    y_1s = df["log_chn_hrs"].values
    z = df["bartik_z"].values.reshape(-1, 1)
    const = np.ones((len(df), 1))
    # With EEZ + Year FE: demean
    eez = df["eez_id"].values
    yrs = df["year"].values

    y_dm = fe_demean(y_1s, eez, yrs)
    z_dm = fe_demean(z.ravel(), eez, yrs)
    x_endog_dm = fe_demean(df["log_chn_hrs"].values, eez, yrs)

    # First stage OLS
    Z_mat = z_dm.reshape(-1, 1)
    beta_fs, se_fs, t_fs, n_fs, G_fs = ols_cluster(y_dm, Z_mat, eez)
    pr(f"    Bartik → log(CHN hrs): beta = {beta_fs[0]:+.4f}, "
       f"t = {t_fs[0]:+.3f}{sig(t_fs[0])}")
    pr(f"    n = {n_fs}, G = {G_fs}")

    results.append({
        "analysis": "bartik_first_stage", "outcome": "log_chn_hrs",
        "instrument": "bartik_z", "beta": beta_fs[0], "se": se_fs[0],
        "t": t_fs[0], "n": n_fs, "G": G_fs
    })

    # --- REDUCED FORM: Bartik → dark fishing ---
    pr("\n  --- Reduced Form: Bartik Z → Dark Fishing Outcomes ---")
    for col, label in [("sar_rate", "SAR Dark Rate"),
                       ("log_dark", "log(Dark Detections)")]:
        y_rf = fe_demean(df[col].fillna(0).values, eez, yrs)
        beta_rf, se_rf, t_rf, n_rf, G_rf = ols_cluster(y_rf, Z_mat, eez)
        pr(f"    Bartik → {label}: beta = {beta_rf[0]:+.6f}, "
           f"t = {t_rf[0]:+.3f}{sig(t_rf[0])}")
        results.append({
            "analysis": "bartik_reduced_form", "outcome": col,
            "instrument": "bartik_z", "beta": beta_rf[0], "se": se_rf[0],
            "t": t_rf[0], "n": n_rf, "G": G_rf
        })

    # --- 2SLS: Bartik → Chinese hours → dark fishing ---
    pr("\n  --- 2SLS: Bartik Z → CHN Hours → Dark Fishing ---")
    for col, label in [("sar_rate", "SAR Dark Rate"),
                       ("log_dark", "log(Dark Detections)")]:
        y_2s = fe_demean(df[col].fillna(0).values, eez, yrs)
        x_en = fe_demean(df["log_chn_hrs"].values, eez, yrs)
        z_iv = z_dm.copy()

        # Manual 2SLS after FE demeaning (no additional exogenous controls)
        try:
            valid = np.isfinite(y_2s) & np.isfinite(x_en) & np.isfinite(z_iv)
            y_v, x_v, z_v, cl_v = y_2s[valid], x_en[valid], z_iv[valid], eez[valid]
            n_v = len(y_v)

            # First stage: x_en = gamma * z + nu
            gamma = np.sum(z_v * x_v) / np.sum(z_v * z_v)
            x_hat = gamma * z_v
            fs_resid = x_v - x_hat
            ssr_fs = np.sum(fs_resid**2)
            sst_fs = np.sum((x_v - np.mean(x_v))**2)
            F_stat = ((sst_fs - ssr_fs) / 1) / (ssr_fs / (n_v - 2))

            # Second stage: y = beta * x_hat + e
            beta_iv = np.sum(x_hat * y_v) / np.sum(x_hat * x_hat)
            resid_iv = y_v - beta_iv * x_v  # use actual x for residuals

            # Clustered SE
            uids = np.unique(cl_v)
            G_v = len(uids)
            meat = 0.0
            xhxh = np.sum(x_hat**2)
            for uid in uids:
                idx = cl_v == uid
                s = np.sum(x_hat[idx] * resid_iv[idx])
                meat += s**2
            scale = G_v / (G_v - 1) * (n_v - 1) / (n_v - 1)
            se_iv = np.sqrt(scale * meat / xhxh**2)
            t_iv = beta_iv / se_iv

            pr(f"    CHN hrs → {label}: beta_IV = {beta_iv:+.6f}, "
               f"t = {t_iv:+.3f}{sig(t_iv)}")
            pr(f"      First-stage F = {F_stat:.1f}, n = {n_v}, G = {G_v}")
            results.append({
                "analysis": "bartik_2sls", "outcome": col,
                "endogenous": "log_chn_hrs", "instrument": "bartik_z",
                "beta": beta_iv, "se": se_iv, "t": t_iv,
                "n": n_v, "G": G_v, "F_stat": F_stat
            })
        except Exception as e:
            pr(f"    CHN hrs → {label}: 2SLS failed ({e})")

    return results


# ============================================================================
# ANALYSIS 4: EXCLUSION RESTRICTION TESTS
# ============================================================================
def analysis_4_exclusion_tests(panel):
    pr("\n" + "=" * 70)
    pr("ANALYSIS 4: EXCLUSION RESTRICTION TESTS")
    pr("=" * 70)

    results = []

    # Test 1: Does BRI predict NON-Chinese dark fishing?
    # If yes, BRI affects dark fishing through channels beyond Chinese fleet
    pr("\n  Test 1: BRI → Non-Chinese dark fishing (should be NULL)")
    df = panel.dropna(subset=["total_dark", "chn_fishing_hours", "eez_id", "year"]).copy()

    # Crude proxy: total_dark - (CHN share × total_dark) as non-Chinese dark
    # Better: residualize dark on Chinese presence first
    # Actually, we can't decompose dark by flag. But we can test:
    # Does BRI predict dark fishing CONDITIONAL on Chinese hours?
    # If beta(BRI | CHN_hrs) ≈ 0, exclusion plausible.

    eez = df["eez_id"].values
    yrs = df["year"].values

    y_dm = fe_demean(df["log_dark"].values, eez, yrs)
    x1 = fe_demean(df["bri_treated"].values.astype(float), eez, yrs)
    x2 = fe_demean(df["log_chn_hrs"].values, eez, yrs)
    X = np.column_stack([x1, x2])

    beta, se, t_stat, n, G = ols_cluster(y_dm, X, eez)
    pr(f"    log(Dark) ~ BRI + log(CHN hrs) + EEZ FE + Year FE:")
    pr(f"      BRI (conditional on CHN hrs): beta = {beta[0]:+.4f}, "
       f"t = {t_stat[0]:+.3f}{sig(t_stat[0])}")
    pr(f"      log(CHN hrs):                 beta = {beta[1]:+.4f}, "
       f"t = {t_stat[1]:+.3f}{sig(t_stat[1])}")
    pr(f"      n = {n}, G = {G}")

    results.append({
        "test": "exclusion_conditional", "outcome": "log_dark",
        "variable": "bri_treated|log_chn_hrs",
        "beta": beta[0], "se": se[0], "t": t_stat[0], "n": n, "G": G
    })

    # Test 2: BRI → governance (World Bank rule of law)
    # If BRI weakens governance, instrument has second channel
    pr("\n  Test 2: BRI → Governance (should be NULL for exclusion)")
    if "rule_of_law" in df.columns:
        df2 = df.dropna(subset=["rule_of_law"])
        if len(df2) > 50:
            y_gov = fe_demean(df2["rule_of_law"].values, df2["eez_id"].values,
                                  df2["year"].values)
            x_bri = fe_demean(df2["bri_treated"].values.astype(float),
                                  df2["eez_id"].values, df2["year"].values)
            beta_g, se_g, t_g, n_g, G_g = ols_cluster(
                y_gov, x_bri.reshape(-1, 1), df2["eez_id"].values)
            pr(f"    BRI → Rule of Law: beta = {beta_g[0]:+.4f}, "
               f"t = {t_g[0]:+.3f}{sig(t_g[0])}")
            pr(f"    n = {n_g}, G = {G_g}")
            results.append({
                "test": "exclusion_governance", "outcome": "rule_of_law",
                "variable": "bri_treated",
                "beta": beta_g[0], "se": se_g[0], "t": t_g[0], "n": n_g, "G": G_g
            })
    else:
        pr("    (governance data not available)")

    # Test 3: BRI → non-Chinese foreign fishing hours
    # If BRI attracts ALL foreign fleets, not just Chinese, instrument is weaker
    pr("\n  Test 3: BRI → non-Chinese AIS fishing (check channel specificity)")
    df["non_chn_hrs"] = df["total_fishing_hours"].fillna(0) - df["chn_fishing_hours"].fillna(0)
    df["log_non_chn"] = np.log1p(df["non_chn_hrs"].clip(lower=0))
    y_nc = fe_demean(df["log_non_chn"].values, eez, yrs)
    x_bri_dm = fe_demean(df["bri_treated"].values.astype(float), eez, yrs)
    beta_nc, se_nc, t_nc, n_nc, G_nc = ols_cluster(
        y_nc, x_bri_dm.reshape(-1, 1), eez)
    pr(f"    BRI → log(non-CHN AIS hrs): beta = {beta_nc[0]:+.4f}, "
       f"t = {t_nc[0]:+.3f}{sig(t_nc[0])}")
    pr(f"    n = {n_nc}, G = {G_nc}")
    results.append({
        "test": "exclusion_non_chn_ais", "outcome": "log_non_chn_hrs",
        "variable": "bri_treated",
        "beta": beta_nc[0], "se": se_nc[0], "t": t_nc[0], "n": n_nc, "G": G_nc
    })

    return results


# ============================================================================
# ANALYSIS 5: HETEROGENEITY — Where does BRI → IUU channel work?
# ============================================================================
def analysis_5_heterogeneity(panel):
    pr("\n" + "=" * 70)
    pr("ANALYSIS 5: HETEROGENEITY — Regional and Governance Splits")
    pr("=" * 70)

    results = []
    df = panel.dropna(subset=["sar_rate", "chn_fishing_hours", "eez_id", "year"]).copy()
    eez = df["eez_id"].values
    yrs = df["year"].values

    # Regional splits
    africa_isos = {"DJI","EGY","GAB","GHA","GIN","KEN","MDG","MRT","MAR","MOZ",
                   "NAM","NGA","SEN","SLE","ZAF","TZA","TUN","AGO","CMR","COG",
                   "GNB","LBY","MUS","SOM","SDN"}
    asia_pacific_isos = {"BGD","KHM","FJI","IDN","MYS","MMR","PAK","PNG","PHL",
                         "WSM","SLB","LKA","THA","TLS","TON","VUT","VNM"}
    latam_isos = {"ARG","CHL","CRI","CUB","DOM","ECU","SLV","JAM","PAN","PER",
                  "SUR","TTO","URY","VEN"}

    regions = [
        ("Africa", africa_isos),
        ("Asia-Pacific", asia_pacific_isos),
        ("Latin America", latam_isos),
    ]

    for region_name, iso_set in regions:
        sub = df[df["iso_sov"].isin(iso_set)].copy()
        if len(sub) < 30 or sub["eez_id"].nunique() < 5:
            pr(f"\n  {region_name}: insufficient data")
            continue

        eez_r = sub["eez_id"].values
        yrs_r = sub["year"].values
        y_r = fe_demean(sub["log_chn_hrs"].values, eez_r, yrs_r)
        x_r = fe_demean(sub["bri_treated"].values.astype(float), eez_r, yrs_r)

        try:
            beta_r, se_r, t_r, n_r, G_r = ols_cluster(y_r, x_r.reshape(-1, 1), eez_r)
            pr(f"\n  {region_name}: BRI → log(CHN hrs)")
            pr(f"    beta = {beta_r[0]:+.4f}, t = {t_r[0]:+.3f}{sig(t_r[0])}, "
               f"n = {n_r}, G = {G_r}")
            results.append({
                "analysis": "heterogeneity", "region": region_name,
                "outcome": "log_chn_hrs", "beta": beta_r[0], "se": se_r[0],
                "t": t_r[0], "n": n_r, "G": G_r
            })
        except Exception as e:
            pr(f"\n  {region_name}: regression failed ({e})")

    # Governance split: above/below median rule of law
    if "rule_of_law" in df.columns:
        gov_med = df.groupby("eez_id")["rule_of_law"].mean()
        med = gov_med.median()
        low_gov = set(gov_med[gov_med <= med].index)
        high_gov = set(gov_med[gov_med > med].index)

        for label, eez_set in [("Low governance", low_gov), ("High governance", high_gov)]:
            sub = df[df["eez_id"].isin(eez_set)].copy()
            if len(sub) < 30:
                continue
            eez_s = sub["eez_id"].values
            yrs_s = sub["year"].values
            y_s = fe_demean(sub["sar_rate"].fillna(0).values, eez_s, yrs_s)
            x_s = fe_demean(sub["bri_treated"].values.astype(float), eez_s, yrs_s)
            try:
                beta_s, se_s, t_s, n_s, G_s = ols_cluster(
                    y_s, x_s.reshape(-1, 1), eez_s)
                pr(f"\n  {label}: BRI → SAR dark rate")
                pr(f"    beta = {beta_s[0]:+.6f}, t = {t_s[0]:+.3f}{sig(t_s[0])}, "
                   f"n = {n_s}, G = {G_s}")
                results.append({
                    "analysis": "heterogeneity", "region": label,
                    "outcome": "sar_rate", "beta": beta_s[0], "se": se_s[0],
                    "t": t_s[0], "n": n_s, "G": G_s
                })
            except Exception:
                pass

    return results


# ============================================================================
# FIGURES
# ============================================================================
def make_figures(panel, event_study_df):
    pr("\n" + "=" * 70)
    pr("GENERATING FIGURES")
    pr("=" * 70)

    # Figure 1: Chinese fishing hours by BRI status over time
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    bri_ts = panel.groupby(["year", "bri_treated"]).agg(
        chn_hrs=("chn_fishing_hours", "mean"),
        dark=("total_dark", "mean"),
        sar_rate=("sar_rate", "mean"),
    ).reset_index()

    for ax, col, title in zip(axes,
                               ["chn_hrs", "dark", "sar_rate"],
                               ["Mean Chinese AIS Hours", "Mean Dark Detections",
                                "Mean SAR Dark Rate"]):
        for treated, label, color in [(0, "Non-BRI", "#2196F3"), (1, "BRI", "#F44336")]:
            sub = bri_ts[bri_ts["bri_treated"] == treated]
            ax.plot(sub["year"], sub[col], "o-", label=label, color=color,
                    markersize=5, linewidth=2)
        ax.set_xlabel("Year")
        ax.set_ylabel(title)
        ax.legend(frameon=False)
        ax.set_title(title)

    plt.suptitle("BRI vs Non-BRI Countries: Fishing Activity Over Time", fontsize=20)
    plt.tight_layout()
    path1 = os.path.join(FIG_DIR, "bri_timeseries.png")
    plt.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close()
    pr(f"  Saved: {path1}")

    # Figure 2: Event study around BRI signing
    if event_study_df is not None and len(event_study_df) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        ax = axes[0]
        es = event_study_df
        ax.bar(es["rel_year"], es["mean_chn_hrs"], color="#F44336", alpha=0.7, width=0.7)
        ax.axvline(x=-0.5, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Years Relative to BRI Signing")
        ax.set_ylabel("Mean Chinese AIS Hours")
        ax.set_title("Chinese Fleet Presence Around BRI Signing")

        ax = axes[1]
        ax.bar(es["rel_year"], es["mean_sar_rate"], color="#FF9800", alpha=0.7, width=0.7)
        ax.axvline(x=-0.5, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Years Relative to BRI Signing")
        ax.set_ylabel("Mean SAR Dark Rate")
        ax.set_title("Dark Fishing Around BRI Signing")

        plt.suptitle("Event Study: BRI MoU Signing", fontsize=20)
        plt.tight_layout()
        path2 = os.path.join(FIG_DIR, "bri_event_study.png")
        plt.savefig(path2, dpi=150, bbox_inches="tight")
        plt.close()
        pr(f"  Saved: {path2}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    t0 = time()
    pr("=" * 70)
    pr("BELT AND ROAD INITIATIVE — INSTRUMENTAL VARIABLE ANALYSIS")
    pr("=" * 70)

    panel = load_panel()

    # Analysis 1: Reduced form
    results_rf = analysis_1_reduced_form(panel)

    # Analysis 2: First stage detail + event study
    es_df = analysis_2_first_stage(panel)

    # Analysis 3: Bartik IV
    results_bartik = analysis_3_bartik_iv(panel)

    # Analysis 4: Exclusion restriction tests
    results_excl = analysis_4_exclusion_tests(panel)

    # Analysis 5: Heterogeneity
    results_hetero = analysis_5_heterogeneity(panel)

    # Figures
    make_figures(panel, es_df)

    # Save results
    all_results = []
    for r in results_rf:
        all_results.append(r)
    for r in results_bartik:
        all_results.append(r)
    for r in results_excl:
        all_results.append(r)
    for r in results_hetero:
        all_results.append(r)

    results_df = pd.DataFrame(all_results)
    out_path = os.path.join(OUT_DIR, "bri_iv_results.parquet")
    results_df.to_parquet(out_path, index=False)
    pr(f"\n  Saved results: {out_path}")

    # Save event study
    if es_df is not None:
        es_path = os.path.join(OUT_DIR, "bri_event_study.parquet")
        es_df.to_parquet(es_path, index=False)

    # Summary
    pr("\n" + "=" * 70)
    pr("BRI IV ANALYSIS — FINAL SUMMARY")
    pr("=" * 70)
    pr(f"\nAnalysis{'':>30} {'Spec':>25} {'beta':>10} {'t':>8} {'sig':>4}")
    pr("-" * 85)
    for r in all_results:
        analysis = r.get("analysis", r.get("test", ""))
        spec = r.get("outcome", r.get("variable", ""))
        pr(f"{analysis:>38} {spec:>25} {r.get('beta', 0):>+10.4f} "
           f"{r.get('t', 0):>+8.3f}   {sig(r.get('t', 0))}")

    pr(f"\nTotal time: {time()-t0:.0f}s")


if __name__ == "__main__":
    main()
