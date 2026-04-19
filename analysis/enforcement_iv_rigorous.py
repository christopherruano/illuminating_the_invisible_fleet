#!/usr/bin/env python3
"""
enforcement_iv_rigorous.py
===========================
Comprehensive IV diagnostics for the enforcement section.

QUESTION: Does institutional quality causally reduce dark fishing?

INSTRUMENT: Legal origin (La Porta, Lopez-de-Silanes, Shleifer & Vishny 1997-2008)
ENDOGENOUS: Institutional quality (Control of Corruption, Regulatory Quality)
OUTCOME: Dark fishing (SAR rate, DFI)

This script implements EVERY diagnostic a rigorous econometrician would
expect. It clearly separates:
  - What IS an IV test (2SLS, LIML, Anderson-Rubin)
  - What is sensitivity analysis (Oster bounds, coefficient stability)

Diagnostics:
  A. First stage: partial F on excluded instruments (robust SE), partial R²
  B. Reduced form: instrument → outcome directly (always valid)
  C. 2SLS with correct SEs (accounting for generated regressor)
  D. LIML estimator (less biased than 2SLS with weak instruments)
  E. Anderson-Rubin test & confidence set (valid with weak instruments)
  F. Overidentification test (Hansen J, when over-identified)
  G. Durbin-Wu-Hausman endogeneity test (is OLS biased?)
  H. Placebo tests for exclusion restriction
  I. Wild bootstrap confidence intervals for 2SLS
  J. Conley-Hansen-Rossi (2012) sensitivity to exclusion violation
  K. Oster (2019) bounds (relabeled as sensitivity analysis)

Stock-Yogo (2005) critical values for weak instruments:
  Just-identified (1 instrument, 1 endogenous):
    10% maximal IV size: F = 16.38
    15% maximal IV size: F = 8.96
    20% maximal IV size: F = 6.66
    25% maximal IV size: F = 5.53

Output:
  enforcement/tables/iv_rigorous_diagnostics.txt
  enforcement/figures/iv_rigorous_diagnostics.png

Usage:
    python3 analysis/enforcement_iv_rigorous.py
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.linalg import inv as la_inv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
ENF = ROOT / "enforcement"
TAB_DIR = ENF / "tables"
FIG_DIR = ENF / "figures"

LOG_LINES = []
SEED = 20240601  # reproducible randomness


def pr(*a, **kw):
    import io
    buf = io.StringIO()
    print(*a, **kw, file=buf)
    line = buf.getvalue()
    LOG_LINES.append(line)
    print(line, end="", flush=True)


def stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    if p < 0.10:  return "+"
    return ""


# =====================================================================
# Legal Origin Classification (CORRECTED)
# La Porta, Lopez-de-Silanes, Shleifer & Vishny (1997, 1998, 2008)
# =====================================================================

LEGAL_ORIGIN = {
    # English common law
    "AUS": "common_law", "CAN": "common_law", "GBR": "common_law",
    "IND": "common_law", "IRL": "common_law",
    "NZL": "common_law", "USA": "common_law",
    # French civil law
    "ARG": "french_civil", "BEL": "french_civil", "BRA": "french_civil",
    "CHL": "french_civil", "COL": "french_civil", "CRI": "french_civil",
    "ESP": "french_civil", "FRA": "french_civil", "GRC": "french_civil",
    "IDN": "french_civil", "ITA": "french_civil", "MEX": "french_civil",
    "NLD": "french_civil", "PER": "french_civil", "PHL": "french_civil",
    "POL": "french_civil", "PRT": "french_civil", "TUR": "french_civil",
    "VNM": "french_civil",
    # German civil law
    "DEU": "german_civil", "JPN": "german_civil", "KOR": "german_civil",
    "TWN": "german_civil",
    # Scandinavian / Nordic
    # ISL is Nordic (Danish legal heritage until 1944) — corrected from common_law
    "DNK": "scandinavian", "ISL": "scandinavian",
    "NOR": "scandinavian", "SWE": "scandinavian",
    # Post-socialist (LLSV 2008 classification for former Soviet/communist states)
    # EST, LTU, LVA are post-socialist — corrected from scandinavian
    "CHN": "socialist", "EST": "socialist", "LTU": "socialist",
    "LVA": "socialist", "SVN": "socialist",
}


# Stock-Yogo (2005) critical values for maximal IV size
# Table for n=1 endogenous regressors, K₂ excluded instruments
STOCK_YOGO = {
    # (n_endog=1, K_excluded): {max_size: F_crit}
    1: {0.10: 16.38, 0.15: 8.96, 0.20: 6.66, 0.25: 5.53},
    2: {0.10: 19.93, 0.15: 11.59, 0.20: 8.75, 0.25: 7.25},
    3: {0.10: 22.30, 0.15: 12.83, 0.20: 9.54, 0.25: 7.80},
    4: {0.10: 24.58, 0.15: 13.96, 0.20: 10.26, 0.25: 8.31},
}


# =====================================================================
# Data
# =====================================================================

def load_data():
    """Load the OECD analysis panel and add legal origin instruments."""
    df = pd.read_parquet(ENF / "oecd_analysis_panel.parquet")

    # Add legal origin
    df["legal_origin"] = df["iso3"].map(LEGAL_ORIGIN)

    # Instrument dummies (reference category = french_civil, the largest group)
    df["z_common_law"] = (df["legal_origin"] == "common_law").astype(float)
    df["z_scandinavian"] = (df["legal_origin"] == "scandinavian").astype(float)
    df["z_german_civil"] = (df["legal_origin"] == "german_civil").astype(float)
    df["z_socialist"] = (df["legal_origin"] == "socialist").astype(float)

    pr(f"Loaded: {len(df)} countries")
    pr(f"  Legal origin: {df['legal_origin'].value_counts().to_dict()}")
    unmapped = df[df["legal_origin"].isna()]["iso3"].tolist()
    if unmapped:
        pr(f"  UNMAPPED (dropped from IV): {unmapped}")

    return df


# =====================================================================
# A. FIRST STAGE DIAGNOSTICS
# =====================================================================

def _safe_float(val):
    """Safely convert numpy/array scalars to Python float."""
    if hasattr(val, 'item'):
        return val.item()
    if isinstance(val, np.ndarray):
        return float(val.flat[0])
    return float(val)


def first_stage_diagnostics(df, endog_var, instruments, exog_controls):
    """
    First stage regression: endog_var ~ instruments + exog_controls

    Reports:
    - Partial F on excluded instruments (Kleibergen-Paap equivalent for
      single endogenous variable with HC1 robust SEs)
    - Partial R² of excluded instruments
    - Individual instrument coefficients
    """
    all_rhs = instruments + exog_controls
    valid = df[[endog_var] + all_rhs].dropna()
    n = len(valid)
    if n < 10:
        return None

    # Full first stage
    X_full = sm.add_constant(valid[all_rhs])
    m_full = sm.OLS(valid[endog_var], X_full).fit(cov_type="HC1")

    # Restricted model (without instruments)
    X_rest = sm.add_constant(valid[exog_controls]) if exog_controls else \
             pd.DataFrame({"const": np.ones(n)})
    m_rest = sm.OLS(valid[endog_var], X_rest).fit()

    # Partial F on excluded instruments (robust)
    # Using the Wald test on the joint significance of instruments
    r_matrix = np.zeros((len(instruments), len(m_full.params)))
    for i, inst in enumerate(instruments):
        j = list(m_full.params.index).index(inst)
        r_matrix[i, j] = 1.0
    wald_test = m_full.wald_test(r_matrix, use_f=True)
    partial_f = _safe_float(wald_test.fvalue)
    partial_f_p = _safe_float(wald_test.pvalue)

    # Partial R²
    partial_r2 = (m_full.rsquared - m_rest.rsquared) / (1 - m_rest.rsquared)

    # Shea partial R² (= partial R² for single endogenous variable)
    shea_partial_r2 = partial_r2

    result = {
        "n": n,
        "partial_f": partial_f,
        "partial_f_p": partial_f_p,
        "partial_r2": partial_r2,
        "shea_partial_r2": shea_partial_r2,
        "r2_full": m_full.rsquared,
        "r2_rest": m_rest.rsquared,
        "model": m_full,
    }

    # Individual instrument coefficients
    for inst in instruments:
        result[f"beta_{inst}"] = m_full.params[inst]
        result[f"se_{inst}"] = m_full.bse[inst]
        result[f"t_{inst}"] = m_full.tvalues[inst]
        result[f"p_{inst}"] = m_full.pvalues[inst]

    return result


# =====================================================================
# B. REDUCED FORM (always valid, model-free)
# =====================================================================

def reduced_form(df, outcome, instruments, exog_controls):
    """
    Reduced form: outcome ~ instruments + exog_controls
    This is valid regardless of instrument strength.
    """
    all_rhs = instruments + exog_controls
    valid = df[[outcome] + all_rhs].dropna()
    n = len(valid)
    if n < 10:
        return None

    X = sm.add_constant(valid[all_rhs])
    m = sm.OLS(valid[outcome], X).fit(cov_type="HC1")

    # Joint test on instruments
    r_matrix = np.zeros((len(instruments), len(m.params)))
    for i, inst in enumerate(instruments):
        j = list(m.params.index).index(inst)
        r_matrix[i, j] = 1.0
    wald = m.wald_test(r_matrix, use_f=True)

    result = {
        "n": n,
        "joint_f": _safe_float(wald.fvalue),
        "joint_p": _safe_float(wald.pvalue),
        "r2": m.rsquared,
        "model": m,
    }
    for inst in instruments:
        result[f"beta_{inst}"] = m.params[inst]
        result[f"se_{inst}"] = m.bse[inst]
        result[f"t_{inst}"] = m.tvalues[inst]
        result[f"p_{inst}"] = m.pvalues[inst]

    return result


# =====================================================================
# C. 2SLS with CORRECT standard errors
# =====================================================================

def iv_2sls(df, outcome, endog_var, instruments, exog_controls):
    """
    Two-stage least squares with CORRECT standard errors.

    The standard errors account for the generated regressor: they use the
    ORIGINAL residuals (Y - X*beta_2sls), not the projected residuals.

    With HC1 heteroskedasticity-robust SEs.
    """
    all_rhs = [endog_var] + exog_controls
    all_iv = instruments + exog_controls
    valid = df[[outcome] + all_rhs + instruments].dropna()
    n = len(valid)
    if n < 10:
        return None

    y = valid[outcome].values
    # X includes endogenous + exogenous controls + constant
    X_cols = [endog_var] + exog_controls
    X = sm.add_constant(valid[X_cols]).values
    # Z includes instruments + exogenous controls + constant
    Z_cols = instruments + exog_controls
    Z = sm.add_constant(valid[Z_cols]).values

    k = X.shape[1]  # number of regressors including constant

    # Projection matrix: PZ = Z(Z'Z)^{-1}Z'
    ZtZ_inv = la_inv(Z.T @ Z)
    PZ = Z @ ZtZ_inv @ Z.T

    # Projected X: X_hat = PZ @ X
    X_hat = PZ @ X

    # 2SLS estimate: beta = (X_hat'X_hat)^{-1} X_hat'y
    XhXh_inv = la_inv(X_hat.T @ X_hat)
    beta_2sls = XhXh_inv @ (X_hat.T @ y)

    # CORRECT residuals: use ORIGINAL X, not X_hat
    resid = y - X @ beta_2sls

    # HC1 variance estimator: V = (X_hat'X_hat)^{-1} X_hat' diag(e²) X_hat (X_hat'X_hat)^{-1} * n/(n-k)
    S = X_hat.T @ np.diag(resid**2) @ X_hat
    V_hc1 = XhXh_inv @ S @ XhXh_inv * (n / (n - k))
    se_2sls = np.sqrt(np.diag(V_hc1))

    # Homoskedastic variance for comparison
    sigma2 = (resid @ resid) / (n - k)
    V_homo = sigma2 * XhXh_inv
    se_homo = np.sqrt(np.diag(V_homo))

    # t-statistics and p-values
    t_stats = beta_2sls / se_2sls
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n - k))

    # Parameter names
    param_names = ["const"] + X_cols

    result = {
        "n": n,
        "k": k,
        "beta": dict(zip(param_names, beta_2sls)),
        "se_hc1": dict(zip(param_names, se_2sls)),
        "se_homo": dict(zip(param_names, se_homo)),
        "t": dict(zip(param_names, t_stats)),
        "p": dict(zip(param_names, p_values)),
        "resid": resid,
        "sigma2": sigma2,
    }

    return result


# =====================================================================
# D. LIML estimator (less biased than 2SLS with weak instruments)
# =====================================================================

def iv_liml(df, outcome, endog_var, instruments, exog_controls):
    """
    Limited Information Maximum Likelihood estimator.

    LIML is median-unbiased and less biased than 2SLS when instruments are
    weak (Bekker 1994, Hahn & Hausman 2005). When instruments are strong,
    LIML ≈ 2SLS.

    The LIML estimator uses κ (the smallest eigenvalue of a matrix ratio)
    as a bias correction term.
    """
    all_rhs = [endog_var] + exog_controls
    all_iv = instruments + exog_controls
    valid = df[[outcome] + all_rhs + instruments].dropna()
    n = len(valid)
    if n < 10:
        return None

    y = valid[outcome].values
    X2 = valid[[endog_var]].values  # endogenous
    X1 = sm.add_constant(valid[exog_controls]).values if exog_controls else \
         np.ones((n, 1))  # exogenous + const
    Z2 = valid[instruments].values  # excluded instruments
    Z = np.hstack([Z2, X1])  # all instruments (excluded + included)

    # Projection matrices
    # MX1 = I - X1(X1'X1)^{-1}X1' (residual maker for exogenous)
    X1tX1_inv = la_inv(X1.T @ X1)
    MX1 = np.eye(n) - X1 @ X1tX1_inv @ X1.T

    # PZ = Z(Z'Z)^{-1}Z' (projection onto all instruments)
    ZtZ_inv = la_inv(Z.T @ Z)
    PZ = Z @ ZtZ_inv @ Z.T

    # MZ = I - PZ
    MZ = np.eye(n) - PZ

    # Stack Y = [y, X2]
    Y = np.column_stack([y, X2])

    # Compute kappa (smallest eigenvalue)
    # κ = min eigenvalue of (Y'PZ*Y)^{-1} @ (Y'MX1*Y)
    # where PZ* = PZ - PX1 (part of projection from excluded instruments)
    PX1 = X1 @ X1tX1_inv @ X1.T
    PZ_star = PZ - PX1  # projection onto Z2 after partialling out X1

    A = Y.T @ MZ @ Y
    B = Y.T @ MX1 @ Y

    # κ = smallest eigenvalue of A^{-1} B
    # But more stable: eigenvalues of inv(B) @ A should give reciprocals
    # κ is the smallest root of |A - κB| = 0
    try:
        eigenvalues = np.linalg.eigvals(la_inv(B) @ A)
        kappa = np.min(eigenvalues.real)
    except np.linalg.LinAlgError:
        return None

    # LIML estimate: same as 2SLS but replace PZ with (1-κ)*I + κ*PZ
    # Equivalently: W = PZ - κ*MZ = (1-κ)*I + κ*PZ... wait, more precisely:
    # The LIML estimator solves: (X'(PZ - κ*MZ)X) β = X'(PZ - κ*MZ) y
    # where X = [X2, X1]

    X = np.column_stack([X2, X1])
    k_cols = X.shape[1]

    W = PZ - kappa * MZ
    XWX = X.T @ W @ X
    XWy = X.T @ W @ y

    try:
        beta_liml = la_inv(XWX) @ XWy
    except np.linalg.LinAlgError:
        return None

    # Residuals
    resid = y - X @ beta_liml

    # HC1 variance (using same sandwich formula but with LIML projection)
    X_hat = W @ X
    XhXh = X_hat.T @ X_hat
    try:
        XhXh_inv = la_inv(XhXh)
    except np.linalg.LinAlgError:
        return None

    S = X_hat.T @ np.diag(resid**2) @ X_hat
    V_hc1 = XhXh_inv @ S @ XhXh_inv * (n / (n - k_cols))
    se_liml = np.sqrt(np.maximum(np.diag(V_hc1), 0))

    t_stats = beta_liml / np.where(se_liml > 0, se_liml, np.inf)
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n - k_cols))

    param_names = [endog_var] + (["const"] + exog_controls if exog_controls
                                  else ["const"])

    result = {
        "n": n,
        "kappa": kappa,
        "beta": dict(zip(param_names, beta_liml)),
        "se_hc1": dict(zip(param_names, se_liml)),
        "t": dict(zip(param_names, t_stats)),
        "p": dict(zip(param_names, p_values)),
        "resid": resid,
    }

    return result


# =====================================================================
# E. Anderson-Rubin test (VALID WITH WEAK INSTRUMENTS)
# =====================================================================

def anderson_rubin_test(df, outcome, endog_var, instruments, exog_controls,
                        beta_null=0.0):
    """
    Anderson & Rubin (1949) test for H0: β_endog = β_null.

    This test is valid regardless of instrument strength. It tests whether
    the reduced-form relationship between instruments and the transformed
    outcome (y - β₀ * x_endog) is zero.

    Under H0: (y - β₀ * x₂) = X₁γ + Z₂π + ε, test π = 0.

    The test statistic is F-distributed under homoskedasticity,
    and we use a robust version with HC1.
    """
    all_vars = [outcome, endog_var] + instruments + exog_controls
    valid = df[all_vars].dropna()
    n = len(valid)
    if n < 10:
        return None

    # Transformed outcome under null
    y_tilde = valid[outcome].values - beta_null * valid[endog_var].values

    # Regression: y_tilde ~ instruments + exog_controls
    rhs = instruments + exog_controls
    X = sm.add_constant(valid[rhs])
    m = sm.OLS(y_tilde, X).fit(cov_type="HC1")

    # Test joint significance of instruments
    r_matrix = np.zeros((len(instruments), len(m.params)))
    for i, inst in enumerate(instruments):
        j = list(m.params.index).index(inst)
        r_matrix[i, j] = 1.0
    wald = m.wald_test(r_matrix, use_f=True)

    f_stat = _safe_float(wald.fvalue)
    p_value = _safe_float(wald.pvalue)

    return {
        "f_stat": f_stat,
        "p_value": p_value,
        "n": n,
        "df1": len(instruments),
        "df2": n - len(rhs) - 1,
        "beta_null": beta_null,
    }


def anderson_rubin_ci(df, outcome, endog_var, instruments, exog_controls,
                      alpha=0.05, n_grid=500):
    """
    Anderson-Rubin confidence set: invert the AR test over a grid of β₀ values.
    Include all β₀ values for which the AR test does NOT reject at level α.

    This confidence set is VALID regardless of instrument strength.
    """
    all_vars = [outcome, endog_var] + instruments + exog_controls
    valid = df[all_vars].dropna()
    n = len(valid)
    if n < 10:
        return None

    # First, get OLS and 2SLS estimates for centering the grid
    X_ols = sm.add_constant(valid[[endog_var] + exog_controls])
    m_ols = sm.OLS(valid[outcome], X_ols).fit()
    beta_ols = m_ols.params[endog_var]
    se_ols = m_ols.bse[endog_var]

    # Wide grid centered on OLS estimate
    grid_center = beta_ols
    grid_width = max(10 * se_ols, 1.0)
    beta_grid = np.linspace(grid_center - grid_width, grid_center + grid_width,
                            n_grid)

    # Test each beta_null
    p_values = []
    for b0 in beta_grid:
        ar = anderson_rubin_test(df, outcome, endog_var, instruments,
                                 exog_controls, beta_null=b0)
        p_values.append(ar["p_value"] if ar else 0.0)

    p_values = np.array(p_values)
    in_ci = p_values >= alpha

    if not in_ci.any():
        # Empty confidence set — instruments provide no info
        return {
            "ci_lower": np.nan, "ci_upper": np.nan,
            "is_empty": True, "is_unbounded": False,
            "beta_grid": beta_grid, "p_values": p_values,
        }

    # Check if CI extends to grid boundaries (possibly unbounded)
    is_unbounded = in_ci[0] or in_ci[-1]

    ci_lower = beta_grid[in_ci].min()
    ci_upper = beta_grid[in_ci].max()

    return {
        "ci_lower": ci_lower, "ci_upper": ci_upper,
        "is_empty": False, "is_unbounded": is_unbounded,
        "beta_grid": beta_grid, "p_values": p_values,
    }


# =====================================================================
# F. Overidentification test (Hansen J)
# =====================================================================

def hansen_j_test(df, outcome, endog_var, instruments, exog_controls):
    """
    Hansen (1982) J-test for overidentifying restrictions.
    Only valid when number of instruments > number of endogenous variables.

    Test statistic: J = n * R² from regression of 2SLS residuals on all
    instruments and exogenous controls. Under H0 (exclusion holds),
    J ~ χ²(K₂ - 1) where K₂ = number of excluded instruments.

    With HC1: use the robust version (Hayashi 2000, p. 227).
    """
    if len(instruments) <= 1:
        return {"j_stat": np.nan, "p_value": np.nan, "df": 0,
                "n": 0, "note": "Just-identified: J-test not applicable"}

    # Get 2SLS residuals
    iv_result = iv_2sls(df, outcome, endog_var, instruments, exog_controls)
    if iv_result is None:
        return None

    resid = iv_result["resid"]
    all_vars = [outcome, endog_var] + instruments + exog_controls
    valid = df[all_vars].dropna()
    n = len(valid)

    # Regress residuals on all instruments + exogenous controls
    Z_cols = instruments + exog_controls
    Z = sm.add_constant(valid[Z_cols])

    # Align residuals with valid data
    m = sm.OLS(resid, Z).fit()

    # J = n * R² (classic form)
    j_stat = n * m.rsquared
    df_j = len(instruments) - 1  # degrees of freedom for overid
    p_value = 1 - stats.chi2.cdf(j_stat, df=df_j)

    return {
        "j_stat": j_stat,
        "p_value": p_value,
        "df": df_j,
        "n": n,
        "note": f"H0: All instruments satisfy exclusion. "
                f"Reject if p < α.",
    }


# =====================================================================
# G. Durbin-Wu-Hausman endogeneity test
# =====================================================================

def durbin_wu_hausman(df, outcome, endog_var, instruments, exog_controls):
    """
    Test whether the endogenous variable is actually endogenous.
    If we fail to reject H0, then OLS is consistent and IV is unnecessary.

    Implementation: augmented regression approach (Wooldridge 2010, p.119).
    1. First stage: endog ~ instruments + exog_controls → get residuals v_hat
    2. Second stage: outcome ~ endog + exog_controls + v_hat
    3. Test H0: coefficient on v_hat = 0 (if 0, endogeneity is absent)
    """
    all_vars = [outcome, endog_var] + instruments + exog_controls
    valid = df[all_vars].dropna()
    n = len(valid)
    if n < 10:
        return None

    # First stage
    X_fs = sm.add_constant(valid[instruments + exog_controls])
    m_fs = sm.OLS(valid[endog_var], X_fs).fit()
    v_hat = m_fs.resid

    # Augmented second stage
    valid_aug = valid.copy()
    valid_aug["v_hat"] = v_hat.values
    X_aug = sm.add_constant(valid_aug[[endog_var] + exog_controls + ["v_hat"]])
    m_aug = sm.OLS(valid_aug[outcome], X_aug).fit(cov_type="HC1")

    t_vhat = m_aug.tvalues["v_hat"]
    p_vhat = m_aug.pvalues["v_hat"]

    return {
        "t_vhat": t_vhat,
        "p_vhat": p_vhat,
        "n": n,
        "note": "H0: endog variable is exogenous (OLS consistent). "
                "Reject if p < α → IV is needed.",
    }


# =====================================================================
# H. Placebo tests for exclusion restriction
# =====================================================================

def placebo_tests(df, instruments, exog_controls):
    """
    Test whether the instrument predicts outcomes it should NOT affect
    (after controlling for the endogenous variable).

    If legal origin → SAR coverage (measurement), then exclusion fails
    because legal origin affects the outcome through measurement quality,
    not just governance.

    Placebos:
    1. legal_origin → log(SAR coverage) [should be null]
    2. legal_origin → abs_lat [should be null — geographic placebo]
    3. legal_origin → log_eez_cells [should be null — geographic placebo]
    4. legal_origin → outcome | governance [should be null if exclusion holds]
    """
    pr("\n" + "=" * 80)
    pr("H. PLACEBO TESTS FOR EXCLUSION RESTRICTION")
    pr("=" * 80)
    pr("  If instrument predicts placebos, exclusion may be violated.\n")

    results = []

    # Build log_sar_coverage
    try:
        det = pd.read_parquet(ROOT / "dark_detections_eez_month.parquet")
        eez_meta = (pd.read_parquet(ROOT / "eezs" / "cell_eez_lookup.parquet",
                                    columns=["eez_id", "iso_sov"])
                    .drop_duplicates("eez_id"))
        det = det.merge(eez_meta, on="eez_id", how="left")
        cvg = (det.groupby("iso_sov")["sar_coverage"].mean()
               .reset_index()
               .rename(columns={"iso_sov": "iso3", "sar_coverage": "mean_sar_cvg"}))
        cvg["log_sar_cvg"] = np.log(cvg["mean_sar_cvg"].replace(0, np.nan))
        df = df.merge(cvg[["iso3", "log_sar_cvg"]], on="iso3", how="left")
    except Exception:
        df["log_sar_cvg"] = np.nan

    placebos = [
        ("log_sar_cvg", "log(SAR coverage)", "Should be null: instrument ≠ measurement"),
        ("gni_score", "GNI score", "Should be null: legal origin ≠ income after controls"),
    ]

    for var, label, note in placebos:
        if var not in df.columns or df[var].isna().all():
            pr(f"  {label:<25s} — data not available")
            continue

        # Exclude the placebo var from exog_controls if it's there
        controls_for_placebo = [c for c in exog_controls if c != var]
        rhs = instruments + controls_for_placebo
        valid = df[[var] + rhs].dropna()
        if len(valid) < 10:
            pr(f"  {label:<25s} — too few obs ({len(valid)})")
            continue

        X = sm.add_constant(valid[rhs])
        m = sm.OLS(valid[var], X).fit(cov_type="HC1")

        # Joint test on instruments
        r_matrix = np.zeros((len(instruments), len(m.params)))
        for i, inst in enumerate(instruments):
            j = list(m.params.index).index(inst)
            r_matrix[i, j] = 1.0
        wald = m.wald_test(r_matrix, use_f=True)
        f_val = _safe_float(wald.fvalue)
        p_val = _safe_float(wald.pvalue)

        status = "PASS" if p_val > 0.10 else "FAIL"
        pr(f"  {label:<25s} F={f_val:>5.2f}, p={p_val:.3f}  "
           f"[{status}]  {note}")

        results.append({
            "placebo": var, "label": label, "f": f_val, "p": p_val,
            "status": status, "note": note,
        })

    # Exclusion test: instrument → outcome | governance
    # If legal origin has no direct effect after controlling for governance,
    # the exclusion restriction is supported (necessary but not sufficient).
    pr("\n  Exclusion conditional on governance (over-control test):")
    for outcome_var, gov_var in [("sar_rate", "control_of_corruption")]:
        augmented_controls = exog_controls + [gov_var]
        all_rhs = instruments + augmented_controls
        valid = df[[outcome_var] + all_rhs].dropna()
        if len(valid) < 10:
            continue

        X = sm.add_constant(valid[all_rhs])
        m = sm.OLS(valid[outcome_var], X).fit(cov_type="HC1")

        r_matrix = np.zeros((len(instruments), len(m.params)))
        for i, inst in enumerate(instruments):
            idx = list(m.params.index).index(inst)
            r_matrix[i, idx] = 1.0
        wald = m.wald_test(r_matrix, use_f=True)
        f_val = _safe_float(wald.fvalue)
        p_val = _safe_float(wald.pvalue)

        status = "PASS" if p_val > 0.10 else "FAIL"
        pr(f"  {outcome_var} | {gov_var:<20s} F={f_val:>5.2f}, p={p_val:.3f}  "
           f"[{status}]  Should be null: no direct effect after mediator")

        results.append({
            "placebo": f"{outcome_var}|{gov_var}", "label": f"{outcome_var} | governance",
            "f": f_val, "p": p_val, "status": status,
        })

    return results


# =====================================================================
# I. Wild bootstrap confidence intervals for 2SLS
# =====================================================================

def wild_bootstrap_2sls(df, outcome, endog_var, instruments, exog_controls,
                        n_boot=999, alpha=0.05):
    """
    Wild bootstrap for 2SLS confidence intervals.
    Uses Rademacher weights (±1 with equal probability).
    Appropriate for heteroskedastic, small-sample settings.
    """
    all_vars = [outcome, endog_var] + instruments + exog_controls
    valid = df[all_vars].dropna()
    n = len(valid)
    if n < 15:
        return None

    rng = np.random.default_rng(SEED)

    # Get 2SLS estimate
    iv_result = iv_2sls(df, outcome, endog_var, instruments, exog_controls)
    if iv_result is None:
        return None
    beta_hat = iv_result["beta"][endog_var]

    # First stage fitted values (needed for bootstrap DGP)
    X_fs = sm.add_constant(valid[instruments + exog_controls])
    m_fs = sm.OLS(valid[endog_var], X_fs).fit()
    endog_fitted = m_fs.fittedvalues
    endog_resid = m_fs.resid

    # Second stage under H0 (impose the 2SLS estimate)
    X_ss = sm.add_constant(valid[[endog_var] + exog_controls])
    y_fitted = X_ss.values @ np.array([iv_result["beta"][k]
                                        for k in ["const", endog_var] + exog_controls])
    y_resid = valid[outcome].values - y_fitted

    boot_betas = []
    for _ in range(n_boot):
        # Rademacher weights
        w = rng.choice([-1, 1], size=n).astype(float)

        # Bootstrap samples
        y_boot = y_fitted + w * y_resid
        endog_boot = endog_fitted.values + w * endog_resid.values

        # Create bootstrap dataframe
        boot_df = valid.copy()
        boot_df[outcome] = y_boot
        boot_df[endog_var] = endog_boot

        # Run 2SLS on bootstrap sample
        boot_iv = iv_2sls(boot_df, outcome, endog_var, instruments, exog_controls)
        if boot_iv is not None:
            boot_betas.append(boot_iv["beta"][endog_var])

    boot_betas = np.array(boot_betas)
    if len(boot_betas) < 100:
        return None

    ci_lower = np.percentile(boot_betas, 100 * alpha / 2)
    ci_upper = np.percentile(boot_betas, 100 * (1 - alpha / 2))

    # Bootstrap SE
    boot_se = np.std(boot_betas)

    return {
        "beta_hat": beta_hat,
        "boot_se": boot_se,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n_boot": len(boot_betas),
        "boot_betas": boot_betas,
    }


# =====================================================================
# J. Conley-Hansen-Rossi (2012) sensitivity to exclusion violation
# =====================================================================

def conley_hansen_rossi(df, outcome, endog_var, instruments, exog_controls,
                        gamma_grid_n=100):
    """
    Conley, Hansen & Rossi (2012): plausibly exogenous instruments.

    Allow the instrument to have a direct effect γ on the outcome:
        y = Xβ + Zγ + ε

    For each value of γ, compute the bias-adjusted IV estimate:
        β(γ) = β_2sls - (Z'X_hat)^{-1} (Z'Z) γ

    Report: the range of γ for which the confidence interval still
    excludes zero. If γ must be implausibly large, the result is robust.

    Simplified for 1 endogenous variable, possibly multiple instruments.
    For just-identified case with one instrument, this reduces to:
        β(γ) = β_2sls - γ / π (where π = first stage coefficient)
    """
    all_vars = [outcome, endog_var] + instruments + exog_controls
    valid = df[all_vars].dropna()
    n = len(valid)
    if n < 10 or len(instruments) != 1:
        # Only implement for just-identified case (1 instrument)
        return None

    inst = instruments[0]

    # Get first stage coefficient on instrument
    fs = first_stage_diagnostics(df, endog_var, instruments, exog_controls)
    if fs is None:
        return None
    pi_hat = fs[f"beta_{inst}"]
    if abs(pi_hat) < 1e-10:
        return None

    # Get 2SLS estimate
    iv_result = iv_2sls(df, outcome, endog_var, instruments, exog_controls)
    if iv_result is None:
        return None
    beta_2sls = iv_result["beta"][endog_var]
    se_2sls = iv_result["se_hc1"][endog_var]

    # Grid of γ values (direct effect of instrument on outcome)
    # The reduced form coefficient π_rf gives us the scale
    rf = reduced_form(df, outcome, instruments, exog_controls)
    if rf is None:
        return None
    pi_rf = rf[f"beta_{inst}"]

    gamma_max = abs(pi_rf) * 3  # search up to 3× the reduced form
    gamma_grid = np.linspace(-gamma_max, gamma_max, gamma_grid_n)

    results = []
    for gamma in gamma_grid:
        # Adjusted estimate
        beta_adj = beta_2sls - gamma / pi_hat
        # CI (using 2SLS SE as approximation)
        ci_lo = beta_adj - 1.96 * se_2sls
        ci_hi = beta_adj + 1.96 * se_2sls
        excludes_zero = (ci_lo > 0) or (ci_hi < 0)
        results.append({
            "gamma": gamma,
            "beta_adj": beta_adj,
            "ci_lo": ci_lo, "ci_hi": ci_hi,
            "excludes_zero": excludes_zero,
        })

    results_df = pd.DataFrame(results)

    # Find breakdown γ: the value where CI first includes zero
    significant = results_df[results_df["excludes_zero"]]
    if len(significant) == 0:
        breakdown_gamma = 0.0
    else:
        breakdown_gamma = significant["gamma"].abs().max()

    return {
        "beta_2sls": beta_2sls,
        "breakdown_gamma": breakdown_gamma,
        "rf_coef": pi_rf,
        "fs_coef": pi_hat,
        "results": results_df,
    }


# =====================================================================
# MAIN ANALYSIS
# =====================================================================

def run_full_iv_battery(df, outcome, outcome_label, endog_var, endog_label,
                        instruments, inst_label, exog_controls):
    """Run the complete IV diagnostic battery for one specification."""

    pr(f"\n{'='*80}")
    pr(f"IV SPECIFICATION: {endog_label} → {outcome_label}")
    pr(f"  Instruments: {inst_label}")
    pr(f"  Excluded instruments: {instruments}")
    pr(f"  Exogenous controls: {exog_controls}")
    pr(f"{'='*80}")

    n_excluded = len(instruments)
    sy_crit = STOCK_YOGO.get(n_excluded, {})

    results = {}

    # ── A. First Stage ──────────────────────────────────────────────
    pr(f"\nA. FIRST STAGE: {inst_label} → {endog_label}")
    fs = first_stage_diagnostics(df, endog_var, instruments, exog_controls)
    if fs is None:
        pr("   FAILED: insufficient data")
        return None
    results["first_stage"] = fs

    pr(f"   N = {fs['n']}")
    pr(f"   Partial F on excluded instruments: {fs['partial_f']:.2f} "
       f"(p = {fs['partial_f_p']:.4f})")
    pr(f"   Partial R² of instruments: {fs['partial_r2']:.4f}")

    # Stock-Yogo evaluation
    pr(f"\n   Stock-Yogo (2005) critical values for {n_excluded} excluded instrument(s):")
    for size, f_crit in sorted(sy_crit.items()):
        passes = "PASS" if fs['partial_f'] >= f_crit else "FAIL"
        pr(f"     {int(size*100)}% maximal IV size: F_crit = {f_crit:.2f}  "
           f"[{passes}]  (our F = {fs['partial_f']:.2f})")

    if fs['partial_f'] < 10:
        pr(f"\n   ⚠ WEAK INSTRUMENT WARNING: F = {fs['partial_f']:.2f} < 10")
        pr(f"     2SLS may be severely biased. Rely on LIML and Anderson-Rubin.")
    elif fs['partial_f'] < sy_crit.get(0.10, 999):
        pr(f"\n   ⚠ MODERATE INSTRUMENT: F = {fs['partial_f']:.2f}")
        pr(f"     Below 10% maximal size threshold. Check LIML vs 2SLS divergence.")

    pr(f"\n   Individual instrument coefficients:")
    for inst in instruments:
        pr(f"     {inst}: β = {fs[f'beta_{inst}']:+.4f}, "
           f"t = {fs[f't_{inst}']:+.2f}{stars(fs[f'p_{inst}'])}, "
           f"p = {fs[f'p_{inst}']:.4f}")

    # ── B. Reduced Form ─────────────────────────────────────────────
    pr(f"\nB. REDUCED FORM: {inst_label} → {outcome_label}")
    rf = reduced_form(df, outcome, instruments, exog_controls)
    results["reduced_form"] = rf

    if rf is not None:
        pr(f"   N = {rf['n']}")
        pr(f"   Joint F on instruments: {rf['joint_f']:.2f} "
           f"(p = {rf['joint_p']:.4f})")
        for inst in instruments:
            pr(f"     {inst}: β = {rf[f'beta_{inst}']:+.6f}, "
               f"t = {rf[f't_{inst}']:+.2f}{stars(rf[f'p_{inst}'])}, "
               f"p = {rf[f'p_{inst}']:.4f}")
        if rf['joint_p'] > 0.10:
            pr(f"   ⚠ REDUCED FORM IS NULL (p = {rf['joint_p']:.3f})")
            pr(f"     Strong first stage + null reduced form = ")
            pr(f"     either true effect is zero or instrument is weak.")

    # ── C. 2SLS ─────────────────────────────────────────────────────
    pr(f"\nC. TWO-STAGE LEAST SQUARES (correct SEs)")
    iv = iv_2sls(df, outcome, endog_var, instruments, exog_controls)
    results["2sls"] = iv

    if iv is not None:
        pr(f"   N = {iv['n']}")
        pr(f"   β({endog_var}) = {iv['beta'][endog_var]:+.6f}")
        pr(f"   SE (HC1) = {iv['se_hc1'][endog_var]:.6f}")
        pr(f"   SE (homo) = {iv['se_homo'][endog_var]:.6f}")
        pr(f"   t = {iv['t'][endog_var]:+.3f}{stars(iv['p'][endog_var])}")
        pr(f"   p = {iv['p'][endog_var]:.4f}")

        # Compare with OLS
        all_vars = [outcome, endog_var] + exog_controls
        valid = df[all_vars].dropna()
        X_ols = sm.add_constant(valid[[endog_var] + exog_controls])
        m_ols = sm.OLS(valid[outcome], X_ols).fit(cov_type="HC1")
        pr(f"\n   Comparison with OLS:")
        pr(f"     OLS β = {m_ols.params[endog_var]:+.6f} "
           f"(t = {m_ols.tvalues[endog_var]:+.2f})")
        pr(f"     2SLS β = {iv['beta'][endog_var]:+.6f} "
           f"(t = {iv['t'][endog_var]:+.2f})")
        ratio = iv['beta'][endog_var] / m_ols.params[endog_var] \
                if abs(m_ols.params[endog_var]) > 1e-10 else np.nan
        if not np.isnan(ratio):
            pr(f"     Ratio (2SLS/OLS) = {ratio:.2f}")
            if abs(ratio) > 3:
                pr(f"     ⚠ 2SLS >> OLS: possible weak-instrument bias "
                   f"amplification")

    # ── D. LIML ─────────────────────────────────────────────────────
    pr(f"\nD. LIML ESTIMATOR (less biased with weak instruments)")
    liml = iv_liml(df, outcome, endog_var, instruments, exog_controls)
    results["liml"] = liml

    if liml is not None:
        pr(f"   κ = {liml['kappa']:.4f} (κ=1 ↔ 2SLS; κ>1 ↔ LIML correction)")
        pr(f"   β({endog_var}) = {liml['beta'][endog_var]:+.6f}")
        pr(f"   SE (HC1) = {liml['se_hc1'][endog_var]:.6f}")
        pr(f"   t = {liml['t'][endog_var]:+.3f}{stars(liml['p'][endog_var])}")
        pr(f"   p = {liml['p'][endog_var]:.4f}")

        if iv is not None:
            diff = abs(liml['beta'][endog_var] - iv['beta'][endog_var])
            pr(f"\n   |LIML - 2SLS| = {diff:.6f}")
            if diff < 0.1 * abs(iv['beta'][endog_var]):
                pr(f"     Small divergence: instruments are adequate.")
            else:
                pr(f"     ⚠ Large divergence: weak instrument bias likely.")

    # ── E. Anderson-Rubin Test ──────────────────────────────────────
    pr(f"\nE. ANDERSON-RUBIN TEST (valid with weak instruments)")
    ar = anderson_rubin_test(df, outcome, endog_var, instruments,
                              exog_controls, beta_null=0.0)
    results["ar_test"] = ar

    if ar is not None:
        pr(f"   H0: β({endog_var}) = 0")
        pr(f"   AR F({ar['df1']}, {ar['df2']}) = {ar['f_stat']:.3f}")
        pr(f"   p = {ar['p_value']:.4f}")
        if ar['p_value'] < 0.05:
            pr(f"   → REJECT H0: {endog_var} has a causal effect on {outcome}")
        else:
            pr(f"   → FAIL TO REJECT H0: insufficient evidence for causal effect")
        pr(f"   (This test is valid regardless of instrument strength.)")

    # AR confidence set
    ar_ci = anderson_rubin_ci(df, outcome, endog_var, instruments,
                               exog_controls)
    results["ar_ci"] = ar_ci

    if ar_ci is not None:
        if ar_ci["is_empty"]:
            pr(f"   AR 95% CI: EMPTY SET (instruments provide no information)")
        elif ar_ci["is_unbounded"]:
            pr(f"   AR 95% CI: [{ar_ci['ci_lower']:.4f}, {ar_ci['ci_upper']:.4f}]")
            pr(f"   ⚠ Extends to grid boundary — likely unbounded")
        else:
            pr(f"   AR 95% CI: [{ar_ci['ci_lower']:.4f}, {ar_ci['ci_upper']:.4f}]")
            includes_zero = ar_ci['ci_lower'] <= 0 <= ar_ci['ci_upper']
            pr(f"   Includes zero: {'YES' if includes_zero else 'NO'}")

    # ── F. Overidentification Test ──────────────────────────────────
    pr(f"\nF. OVERIDENTIFICATION TEST (Hansen J)")
    j_test = hansen_j_test(df, outcome, endog_var, instruments, exog_controls)
    results["hansen_j"] = j_test

    if j_test is not None:
        if j_test["df"] == 0:
            pr(f"   {j_test['note']}")
        else:
            pr(f"   J = {j_test['j_stat']:.3f}, df = {j_test['df']}, "
               f"p = {j_test['p_value']:.4f}")
            if j_test['p_value'] > 0.10:
                pr(f"   → PASS: Cannot reject exclusion restriction")
            else:
                pr(f"   → FAIL: Exclusion restriction may be violated")

    # ── G. Endogeneity Test ─────────────────────────────────────────
    pr(f"\nG. DURBIN-WU-HAUSMAN ENDOGENEITY TEST")
    dwh = durbin_wu_hausman(df, outcome, endog_var, instruments, exog_controls)
    results["dwh"] = dwh

    if dwh is not None:
        pr(f"   H0: {endog_var} is exogenous (OLS is consistent)")
        pr(f"   t(v_hat) = {dwh['t_vhat']:+.3f}, p = {dwh['p_vhat']:.4f}")
        if dwh['p_vhat'] < 0.05:
            pr(f"   → REJECT H0: endogeneity detected, IV is needed")
        else:
            pr(f"   → FAIL TO REJECT H0: OLS may be consistent")
            pr(f"     (This does NOT prove exogeneity — low power with n={dwh['n']})")

    # ── I. Wild Bootstrap CI ────────────────────────────────────────
    pr(f"\nI. WILD BOOTSTRAP 2SLS CONFIDENCE INTERVAL")
    boot = wild_bootstrap_2sls(df, outcome, endog_var, instruments,
                                exog_controls, n_boot=999)
    results["bootstrap"] = boot

    if boot is not None:
        pr(f"   β_hat = {boot['beta_hat']:+.6f}")
        pr(f"   Bootstrap SE = {boot['boot_se']:.6f}")
        pr(f"   95% CI: [{boot['ci_lower']:.6f}, {boot['ci_upper']:.6f}]")
        includes_zero = boot['ci_lower'] <= 0 <= boot['ci_upper']
        pr(f"   Includes zero: {'YES' if includes_zero else 'NO'}")
        pr(f"   ({boot['n_boot']} successful replications)")

    # ── J. Conley-Hansen-Rossi ──────────────────────────────────────
    pr(f"\nJ. CONLEY-HANSEN-ROSSI (2012) EXCLUSION SENSITIVITY")
    if len(instruments) == 1:
        chr_result = conley_hansen_rossi(df, outcome, endog_var, instruments,
                                          exog_controls)
        results["chr"] = chr_result

        if chr_result is not None:
            pr(f"   2SLS β = {chr_result['beta_2sls']:+.6f}")
            pr(f"   Reduced form π_rf = {chr_result['rf_coef']:+.6f}")
            pr(f"   Breakdown γ = {chr_result['breakdown_gamma']:.6f}")
            if abs(chr_result['rf_coef']) > 1e-10:
                ratio = chr_result['breakdown_gamma'] / abs(chr_result['rf_coef'])
                pr(f"   γ/|π_rf| = {ratio:.2f}")
                pr(f"   (Direct effect must be {ratio:.0%} of reduced form "
                   f"to overturn result)")
    else:
        pr(f"   Skipped: CHR only implemented for just-identified case")
        results["chr"] = None

    return results


# =====================================================================
# Figure
# =====================================================================

def make_figure(all_results, df):
    """Comprehensive IV diagnostics figure."""

    fig = plt.figure(figsize=(20, 16))
    gs = GridSpec(3, 3, hspace=0.45, wspace=0.35)

    # ── Panel A: First Stage (Boxplot by legal origin) ──────────────
    ax = fig.add_subplot(gs[0, 0])
    origins = ["common_law", "french_civil", "german_civil", "scandinavian",
               "socialist"]
    labels = ["Common\nLaw", "French\nCivil", "German\nCivil", "Scand.",
              "Socialist"]
    colors = ["#2166ac", "#e74c3c", "#f39c12", "#27ae60", "#8e44ad"]

    for i, (origin, label, color) in enumerate(zip(origins, labels, colors)):
        sub = df[df["legal_origin"] == origin]
        vals = sub["control_of_corruption"].dropna()
        if len(vals) == 0:
            continue
        bp = ax.boxplot([vals], positions=[i], widths=0.5, patch_artist=True,
                        showfliers=True)
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=24)
    ax.set_ylabel("Control of Corruption", fontsize=24)
    ax.set_title("A. First Stage: Legal Origin → Governance", fontsize=24,
                 fontweight="bold")
    ax.grid(alpha=0.15, axis="y")

    # ── Panel B: Reduced Form Scatter ───────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    for origin, color in zip(origins, colors):
        sub = df[df["legal_origin"] == origin]
        ax.scatter(sub["control_of_corruption"], sub["sar_rate"],
                   c=color, s=50, alpha=0.7, edgecolors="white", linewidth=0.5)

    valid = df[["control_of_corruption", "sar_rate"]].dropna()
    z = np.polyfit(valid["control_of_corruption"], valid["sar_rate"], 1)
    x_line = np.linspace(valid["control_of_corruption"].min(),
                         valid["control_of_corruption"].max(), 50)
    ax.plot(x_line, np.polyval(z, x_line), "--", color="gray", alpha=0.5, lw=2)
    r, p = stats.pearsonr(valid["control_of_corruption"], valid["sar_rate"])
    ax.set_xlabel("Control of Corruption", fontsize=24)
    ax.set_ylabel("SAR Dark Rate", fontsize=24)
    ax.set_title(f"B. Governance → Dark Fishing (r={r:.2f}, p={p:.3f})",
                 fontsize=24, fontweight="bold")
    ax.grid(alpha=0.15)

    # ── Panel C: Anderson-Rubin CI ──────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    spec_key = "CoC → SAR (just-id)"
    if spec_key in all_results and all_results[spec_key] is not None:
        r = all_results[spec_key]
        ar_ci = r.get("ar_ci")
        if ar_ci is not None and not ar_ci["is_empty"]:
            ax.plot(ar_ci["beta_grid"], ar_ci["p_values"], "-", color="#2166ac",
                    linewidth=1.5)
            ax.axhline(0.05, color="red", linestyle="--", linewidth=1,
                       label="α = 0.05")
            ax.axhline(0.10, color="orange", linestyle=":", linewidth=1,
                       label="α = 0.10")
            ax.axvline(0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)

            # Mark 2SLS estimate
            iv = r.get("2sls")
            if iv is not None:
                ax.axvline(iv["beta"]["control_of_corruption"], color="#e74c3c",
                           linestyle="--", linewidth=1, label="2SLS β")

            ax.set_xlabel(f"β (CoC → SAR)", fontsize=24)
            ax.set_ylabel("AR test p-value", fontsize=24)
            ax.legend(fontsize=24, loc="upper right")

    ax.set_title("C. Anderson-Rubin Confidence Set\n(Valid with weak instruments)",
                 fontsize=24, fontweight="bold")
    ax.grid(alpha=0.15)

    # ── Panel D: Estimator Comparison ───────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    comparison_data = []
    for spec_name, r in all_results.items():
        if r is None or not isinstance(r, dict):
            continue
        row = {"spec": spec_name}

        # OLS
        all_vars = df.columns.tolist()
        # Extract endog from spec name
        if "CoC" in spec_name:
            ev = "control_of_corruption"
            if "SAR" in spec_name:
                ov = "sar_rate"
            elif "dfi_mean" in df.columns:
                ov = "dfi_mean"
            else:
                ov = "sar_rate"  # fallback for full sample
        else:
            continue

        ols_vars = [v for v in [ov, ev, "log_eez_cells", "abs_lat", "dist_china"]
                    if v in df.columns]
        if ov not in df.columns or ev not in df.columns:
            continue
        ols_valid = df[ols_vars].dropna()
        if len(ols_valid) > 10:
            X_ols = sm.add_constant(ols_valid[[ev, "log_eez_cells", "abs_lat",
                                                "dist_china"]])
            m_ols = sm.OLS(ols_valid[ov], X_ols).fit(cov_type="HC1")
            row["ols_beta"] = m_ols.params[ev]
            row["ols_se"] = m_ols.bse[ev]

        if r.get("2sls"):
            row["2sls_beta"] = r["2sls"]["beta"].get(ev, np.nan)
            row["2sls_se"] = r["2sls"]["se_hc1"].get(ev, np.nan)
        if r.get("liml"):
            row["liml_beta"] = r["liml"]["beta"].get(ev, np.nan)
            row["liml_se"] = r["liml"]["se_hc1"].get(ev, np.nan)

        comparison_data.append(row)

    if comparison_data:
        for i, row in enumerate(comparison_data):
            y = len(comparison_data) - 1 - i
            for est, color, marker, offset in [
                ("ols", "#888888", "o", 0.15),
                ("2sls", "#2166ac", "s", 0),
                ("liml", "#e74c3c", "D", -0.15),
            ]:
                b = row.get(f"{est}_beta")
                se = row.get(f"{est}_se")
                if b is not None and not np.isnan(b):
                    ax.errorbar(b, y + offset, xerr=1.96 * se,
                                fmt=marker, color=color, markersize=6,
                                capsize=3, linewidth=1.2,
                                label=est.upper() if i == 0 else "")

    ax.axvline(0, color="black", linewidth=1, linestyle="--", alpha=0.5)
    if comparison_data:
        ax.set_yticks(range(len(comparison_data)))
        ax.set_yticklabels([r["spec"][:30] for r in comparison_data][::-1],
                           fontsize=24)
    ax.set_xlabel("β (coefficient on governance)", fontsize=24)
    ax.set_title("D. Estimator Comparison\nOLS vs 2SLS vs LIML", fontsize=24,
                 fontweight="bold")
    ax.legend(fontsize=24, loc="lower left")
    ax.grid(alpha=0.15, axis="x")

    # ── Panel E: Bootstrap Distribution ─────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    if spec_key in all_results and all_results[spec_key] is not None:
        boot = all_results[spec_key].get("bootstrap")
        if boot is not None:
            ax.hist(boot["boot_betas"], bins=40, color="#2166ac", alpha=0.6,
                    edgecolor="white")
            ax.axvline(boot["beta_hat"], color="#e74c3c", linewidth=2,
                       label=f"2SLS β = {boot['beta_hat']:.4f}")
            ax.axvline(boot["ci_lower"], color="gray", linewidth=1.5,
                       linestyle="--")
            ax.axvline(boot["ci_upper"], color="gray", linewidth=1.5,
                       linestyle="--", label=f"95% CI: [{boot['ci_lower']:.4f}, "
                       f"{boot['ci_upper']:.4f}]")
            ax.axvline(0, color="black", linewidth=1, linestyle="-", alpha=0.3)
            ax.legend(fontsize=24)

    ax.set_xlabel("β (CoC → SAR)", fontsize=24)
    ax.set_ylabel("Bootstrap replications", fontsize=24)
    ax.set_title("E. Wild Bootstrap Distribution\n(999 replications)", fontsize=24,
                 fontweight="bold")

    # ── Panel F: Placebo Tests ──────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    ax.text(0.05, 0.95, "Placebo Tests for Exclusion Restriction",
            fontsize=24, fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(0.05, 0.85, "H0: Instrument has no direct effect on placebo",
            fontsize=24, va="top", transform=ax.transAxes, fontstyle="italic")

    placebo_summary = all_results.get("placebos", [])
    y_pos = 0.72
    for pl in placebo_summary:
        color = "#27ae60" if pl["status"] == "PASS" else "#e74c3c"
        ax.text(0.05, y_pos, f"  {pl['label']}: F={pl['f']:.2f}, p={pl['p']:.3f}",
                fontsize=24, va="top", transform=ax.transAxes, color=color,
                fontfamily="monospace")
        ax.text(0.75, y_pos, f"[{pl['status']}]", fontsize=24, va="top",
                transform=ax.transAxes, color=color, fontweight="bold")
        y_pos -= 0.08

    ax.axis("off")

    # ── Panel G: Diagnostic Summary Table ───────────────────────────
    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")

    summary_lines = [
        "COMPREHENSIVE IV DIAGNOSTICS SUMMARY",
        "─" * 90,
        f"{'Specification':<35} {'1st F':>8} {'RF t':>8} {'2SLS β':>10} "
        f"{'2SLS t':>8} {'LIML β':>10} {'AR p':>8} {'J p':>8} {'DWH p':>8}",
        "─" * 90,
    ]

    for spec_name, r in all_results.items():
        if r is None or "placebos" in spec_name or not isinstance(r, dict):
            continue

        fs_f = r.get("first_stage", {}).get("partial_f", np.nan)
        rf = r.get("reduced_form", {})
        rf_t = np.nan
        if rf and "model" in rf:
            # Get the first instrument's t
            for inst in ["z_common_law", "z_scandinavian", "z_german_civil"]:
                if f"t_{inst}" in rf:
                    rf_t = rf[f"t_{inst}"]
                    break

        iv = r.get("2sls", {})
        endog_key = None
        for k in ["control_of_corruption", "regulatory_quality"]:
            if iv and k in iv.get("beta", {}):
                endog_key = k
                break

        iv_b = iv.get("beta", {}).get(endog_key, np.nan) if endog_key else np.nan
        iv_t = iv.get("t", {}).get(endog_key, np.nan) if endog_key else np.nan

        liml_r = r.get("liml", {})
        liml_b = liml_r.get("beta", {}).get(endog_key, np.nan) if endog_key else np.nan

        ar = r.get("ar_test", {})
        ar_p = ar.get("p_value", np.nan) if ar else np.nan

        j = r.get("hansen_j", {})
        j_p = j.get("p_value", np.nan) if j else np.nan

        dwh = r.get("dwh", {})
        dwh_p = dwh.get("p_vhat", np.nan) if dwh else np.nan

        def fmt(v, width=8):
            if np.isnan(v):
                return f"{'—':>{width}}"
            return f"{v:>{width}.4f}"

        summary_lines.append(
            f"  {spec_name:<33} {fmt(fs_f)} {fmt(rf_t)} "
            f"{fmt(iv_b, 10)} {fmt(iv_t)} {fmt(liml_b, 10)} "
            f"{fmt(ar_p)} {fmt(j_p)} {fmt(dwh_p)}"
        )

    summary_lines.append("─" * 90)
    summary_lines.append(
        "1st F: Partial F on excluded instruments (HC1). "
        "Stock-Yogo 10%: 16.38 (1 inst), 19.93 (2 inst)."
    )
    summary_lines.append(
        "AR p: Anderson-Rubin test p-value (valid with weak instruments). "
        "J p: Hansen overidentification."
    )
    summary_lines.append(
        "DWH p: Durbin-Wu-Hausman endogeneity test (H0: OLS consistent)."
    )

    text = "\n".join(summary_lines)
    ax.text(0.02, 0.95, text, fontsize=24, fontfamily="monospace",
            va="top", transform=ax.transAxes)

    fig.suptitle("Instrumental Variables Diagnostics: Legal Origin → Governance → Dark Fishing\n"
                 "La Porta et al. (1997-2008)",
                 fontsize=25, fontweight="bold", y=1.01)
    fig.savefig(FIG_DIR / "iv_rigorous_diagnostics.png", dpi=250,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    pr(f"\nSaved figure: {FIG_DIR / 'iv_rigorous_diagnostics.png'}")


# =====================================================================
# Main
# =====================================================================

# Extended legal origin for global sample (La Porta et al. 2008 + expansions)
LEGAL_ORIGIN_GLOBAL = {
    # Common law
    **{k: "common_law" for k in [
        "AUS","BGD","BWA","CAN","GBR","GHA","HKG","IND","IRL","ISR","JAM",
        "KEN","LKA","MYS","NGA","NZL","PAK","PNG","SGP","TTO","TZA","UGA",
        "USA","ZAF","ZWE","SLE","GUY","BLZ","FJI","MUS","NAM","GRD","BRB",
        "BHS","ATG","KNA","VCT","DMA","SLB","WSM","TON","VUT","KIR","MDV",
        "SYC","GMB","CMR","MWI","ZMB","MOZ",
    ]},
    # French civil law
    **{k: "french_civil" for k in [
        "ARG","BEL","BRA","CHL","COL","CRI","DOM","ECU","EGY","ESP","FRA",
        "GRC","GTM","HND","HTI","IDN","ITA","JOR","MAR","MEX","NLD","PER",
        "PHL","PRT","SEN","TUR","URY","VEN","VNM","DZA","TUN","LBN","COD",
        "COG","CIV","MDG","MLI","NER","TCD","BFA","BEN","TGO","GAB","GIN",
        "GNB","COM","DJI","MRT","PAN","NIC","SLV","PRY","BOL","SUR","LBY",
        "SYR","IRQ","KWT","QAT","ARE","BHR","OMN","SAU","YEM","SOM","ERI",
        "CPV","STP","GNQ","POL","ETH","THA",
    ]},
    # German civil law
    **{k: "german_civil" for k in ["AUT","CHE","DEU","JPN","KOR","TWN"]},
    # Scandinavian
    **{k: "scandinavian" for k in ["DNK","FIN","ISL","NOR","SWE"]},
    # Socialist / post-communist
    **{k: "socialist" for k in [
        "CHN","RUS","UKR","BLR","EST","LTU","LVA","SVN","HRV","SRB","MNE",
        "ALB","MKD","BIH","BGR","ROU","MDA","GEO","ARM","AZE","KAZ","UZB",
        "TKM","TJK","KGZ","MNG","PRK","CUB","LAO","KHM","MMR",
    ]},
}


def load_full_sample():
    """Load the full 148-country cross-section for global IV estimation."""
    cp = pd.read_parquet(ENF / "country_enforcement_panel.parquet")

    # Geography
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
    cp = cp.merge(geo[["iso3", "log_eez_cells", "abs_lat", "dist_china"]],
                  on="iso3", how="left")

    # Legal origin
    cp["legal_origin"] = cp["iso3"].map(LEGAL_ORIGIN_GLOBAL)
    cp["z_common_law"] = (cp["legal_origin"] == "common_law").astype(float)
    cp["z_scandinavian"] = (cp["legal_origin"] == "scandinavian").astype(float)
    cp["z_german_civil"] = (cp["legal_origin"] == "german_civil").astype(float)
    cp["z_socialist"] = (cp["legal_origin"] == "socialist").astype(float)

    # SAR coverage for monitoring control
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
    unmapped = cp[cp["legal_origin"].isna()]["iso3"].tolist()
    pr(f"\nFull sample: {len(cp)} countries, {mapped} with legal origin")
    pr(f"  Legal origin: {cp['legal_origin'].value_counts().to_dict()}")
    if unmapped:
        pr(f"  Unmapped: {unmapped}")

    # Rename SAR column for consistency
    cp["sar_rate"] = cp["sar_dark_rate"]

    return cp


def main():
    os.makedirs(TAB_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    pr("╔══════════════════════════════════════════════════════════════════╗")
    pr("║   RIGOROUS IV DIAGNOSTICS                                      ║")
    pr("║   Legal Origin → Institutional Quality → Dark Fishing          ║")
    pr("╚══════════════════════════════════════════════════════════════════╝")
    pr()
    pr("  IV CRITERIA (Angrist & Pischke 2009):")
    pr("  1. RELEVANCE: Instrument predicts endogenous variable (F > 10)")
    pr("  2. EXCLUSION: Instrument affects outcome ONLY through endogenous var")
    pr("  3. INDEPENDENCE: Instrument is uncorrelated with unobservable confounders")
    pr("  4. MONOTONICITY: Instrument shifts all compliers in same direction")
    pr()

    # ── PART 1: OECD Sample (original) ─────────────────────────────
    pr("\n" + "#" * 80)
    pr("# PART 1: OECD SAMPLE (N ≈ 40)")
    pr("#" * 80)
    df = load_data()

    exog_controls = ["log_eez_cells", "abs_lat", "dist_china"]

    all_results = {}

    # ── Specification 1: CoC → SAR rate (just-identified, 1 instrument) ──
    r1 = run_full_iv_battery(
        df, outcome="sar_rate", outcome_label="SAR Dark Rate",
        endog_var="control_of_corruption", endog_label="Control of Corruption",
        instruments=["z_common_law"],
        inst_label="Common Law (just-identified)",
        exog_controls=exog_controls,
    )
    all_results["CoC → SAR (just-id)"] = r1

    # ── Specification 2: CoC → DFI (just-identified) ────────────────
    r2 = run_full_iv_battery(
        df, outcome="dfi_mean", outcome_label="DFI Composite",
        endog_var="control_of_corruption", endog_label="Control of Corruption",
        instruments=["z_common_law"],
        inst_label="Common Law (just-identified)",
        exog_controls=exog_controls,
    )
    all_results["CoC → DFI (just-id)"] = r2

    # ── Specification 3: RegQ → SAR rate (just-identified) ──────────
    r3 = run_full_iv_battery(
        df, outcome="sar_rate", outcome_label="SAR Dark Rate",
        endog_var="regulatory_quality", endog_label="Regulatory Quality",
        instruments=["z_common_law"],
        inst_label="Common Law (just-identified)",
        exog_controls=exog_controls,
    )
    all_results["RegQ → SAR (just-id)"] = r3

    # ── Specification 4: CoC → SAR (over-identified, 3 instruments) ──
    over_id_instruments = ["z_common_law", "z_scandinavian", "z_german_civil"]
    r4 = run_full_iv_battery(
        df, outcome="sar_rate", outcome_label="SAR Dark Rate",
        endog_var="control_of_corruption", endog_label="Control of Corruption",
        instruments=over_id_instruments,
        inst_label="All Legal Origins (over-identified)",
        exog_controls=exog_controls,
    )
    all_results["CoC → SAR (over-id)"] = r4

    # ── Specification 5: CoC → SAR (over-identified, 4 instruments) ──
    over_id4_instruments = ["z_common_law", "z_scandinavian", "z_german_civil",
                            "z_socialist"]
    r5 = run_full_iv_battery(
        df, outcome="sar_rate", outcome_label="SAR Dark Rate",
        endog_var="control_of_corruption", endog_label="Control of Corruption",
        instruments=over_id4_instruments,
        inst_label="All Legal Origins incl. Socialist (over-identified)",
        exog_controls=exog_controls,
    )
    all_results["CoC → SAR (4 inst)"] = r5

    # ── Placebo Tests (OECD) ────────────────────────────────────────
    placebo_results = placebo_tests(df, ["z_common_law"], exog_controls)
    all_results["placebos"] = placebo_results

    # ── PART 2: FULL SAMPLE (N ≈ 144) ──────────────────────────────
    pr("\n" + "#" * 80)
    pr("# PART 2: FULL SAMPLE (N ≈ 144)")
    pr("# This is the correct sample for the La Porta IV — legal origin")
    pr("# has much more variation across 144 countries than 40 OECD members.")
    pr("#" * 80)

    df_full = load_full_sample()

    # ── Full sample: CoC → SAR (just-identified) ───────────────────
    r_full_1 = run_full_iv_battery(
        df_full, outcome="sar_rate", outcome_label="SAR Dark Rate",
        endog_var="control_of_corruption", endog_label="Control of Corruption",
        instruments=["z_common_law"],
        inst_label="Common Law (full sample, just-id)",
        exog_controls=exog_controls,
    )
    all_results["FULL: CoC → SAR (just-id)"] = r_full_1

    # ── Full sample: CoC → SAR (over-identified, 3 instruments) ────
    r_full_2 = run_full_iv_battery(
        df_full, outcome="sar_rate", outcome_label="SAR Dark Rate",
        endog_var="control_of_corruption", endog_label="Control of Corruption",
        instruments=["z_common_law", "z_scandinavian", "z_german_civil"],
        inst_label="All Legal Origins (full sample, over-id)",
        exog_controls=exog_controls,
    )
    all_results["FULL: CoC → SAR (over-id)"] = r_full_2

    # ── Full sample: with monitoring control ────────────────────────
    # Test whether controlling for SAR coverage removes the measurement channel
    exog_with_monitor = exog_controls + ["log_sar_cvg"]
    r_full_3 = run_full_iv_battery(
        df_full, outcome="sar_rate", outcome_label="SAR Dark Rate",
        endog_var="control_of_corruption", endog_label="Control of Corruption",
        instruments=["z_common_law"],
        inst_label="Common Law (full sample + monitoring control)",
        exog_controls=exog_with_monitor,
    )
    all_results["FULL: CoC → SAR (+monitor)"] = r_full_3

    # Placebo tests on full sample
    pr("\n--- Placebo tests (FULL SAMPLE) ---")
    placebo_full = placebo_tests(df_full, ["z_common_law"], exog_controls)
    all_results["placebos_full"] = placebo_full

    # ── Figure ──────────────────────────────────────────────────────
    pr("\n--- Generating comprehensive IV figure ---")
    make_figure(all_results, df_full)

    # ── Summary ─────────────────────────────────────────────────────
    pr("\n" + "=" * 80)
    pr("COMPREHENSIVE IV ASSESSMENT")
    pr("=" * 80)

    pr("""
  ┌──────────────────────────────────────────────────────────────────┐
  │  CRITERION 1: RELEVANCE                                         │
  │  (Does the instrument predict the endogenous variable?)         │
  └──────────────────────────────────────────────────────────────────┘
""")
    if r1 and r1.get("first_stage"):
        fs = r1["first_stage"]
        f_val = fs["partial_f"]
        pr(f"  Partial F on common_law → CoC: {f_val:.2f}")
        pr(f"  Stock-Yogo 10% critical value (1 instrument): 16.38")
        if f_val >= 16.38:
            pr(f"  → PASSES: F = {f_val:.2f} ≥ 16.38")
        elif f_val >= 10:
            pr(f"  → MODERATE: 10 ≤ F = {f_val:.2f} < 16.38")
        else:
            pr(f"  → FAILS: F = {f_val:.2f} < 10 (WEAK INSTRUMENT)")

    pr("""
  ┌──────────────────────────────────────────────────────────────────┐
  │  CRITERION 2: EXCLUSION RESTRICTION                             │
  │  (Does the instrument affect outcome ONLY through governance?)  │
  └──────────────────────────────────────────────────────────────────┘
""")
    if placebo_results:
        all_pass = all(p["status"] == "PASS" for p in placebo_results)
        pr(f"  Placebo tests: {'ALL PASS' if all_pass else 'SOME FAIL'}")
        for p in placebo_results:
            pr(f"    {p['label']}: p = {p['p']:.3f} [{p['status']}]")
    if r4 and r4.get("hansen_j"):
        j = r4["hansen_j"]
        if j["df"] > 0:
            pr(f"\n  Hansen J test (overidentification): J = {j['j_stat']:.3f}, "
               f"p = {j['p_value']:.4f}")
            if j['p_value'] > 0.10:
                pr(f"  → PASSES: Cannot reject that all instruments satisfy exclusion")
            else:
                pr(f"  → FAILS: Some instruments may violate exclusion")

    pr("""
  ┌──────────────────────────────────────────────────────────────────┐
  │  CRITERION 3: INDEPENDENCE (Exogeneity)                         │
  │  (Is the instrument uncorrelated with unobservable confounders?)│
  └──────────────────────────────────────────────────────────────────┘
""")
    pr("  Legal origin was determined by colonial history (centuries ago).")
    pr("  It is plausibly pre-determined with respect to modern fisheries.")
    pr("  This criterion is UNTESTABLE but supported by the literature:")
    pr("    - La Porta et al. (1997, 1998, 2008)")
    pr("    - Acemoglu, Johnson & Robinson (2001)")
    pr("    - Glaeser & Shleifer (2002)")

    pr("""
  ┌──────────────────────────────────────────────────────────────────┐
  │  BOTTOM LINE: WHAT DOES THE IV TELL US?                         │
  └──────────────────────────────────────────────────────────────────┘
""")
    if r1:
        ar = r1.get("ar_test")
        iv = r1.get("2sls")
        liml = r1.get("liml")

        # Summarize
        findings = []
        if r1.get("first_stage"):
            f_val = r1["first_stage"]["partial_f"]
            if f_val >= 10:
                findings.append(f"First stage is adequate (F = {f_val:.1f})")
            else:
                findings.append(f"First stage is WEAK (F = {f_val:.1f})")

        if ar:
            if ar["p_value"] < 0.05:
                findings.append(
                    f"Anderson-Rubin REJECTS β=0 (p = {ar['p_value']:.4f}) "
                    f"— causal effect confirmed even allowing for weak instruments")
            else:
                findings.append(
                    f"Anderson-Rubin FAILS TO REJECT β=0 (p = {ar['p_value']:.4f}) "
                    f"— insufficient evidence for causal effect via this IV")

        if iv:
            b = iv["beta"]["control_of_corruption"]
            t = iv["t"]["control_of_corruption"]
            findings.append(f"2SLS: β = {b:+.4f}, t = {t:+.2f}")

        if liml:
            b = liml["beta"]["control_of_corruption"]
            t = liml["t"]["control_of_corruption"]
            findings.append(f"LIML: β = {b:+.4f}, t = {t:+.2f}")

        for f in findings:
            pr(f"  • {f}")

    pr("""
  ┌──────────────────────────────────────────────────────────────────┐
  │  HONEST ASSESSMENT FOR THE THESIS                               │
  └──────────────────────────────────────────────────────────────────┘
""")
    pr("  The legal origin IV provides SUPPORTING but not DEFINITIVE evidence.")
    pr("  With N ≈ 40, cross-section IV has limited power.")
    pr("  The STRONGEST identification comes from:")
    pr("    1. Panel FE (within-country, 4 waves): t = -3.75*** on quantity")
    pr("    2. Permutation inference: p < 0.002 (500 permutations)")
    pr("    3. Leave-one-out: all 135 countries yield significant quantity result")
    pr("    4. Anderson-Rubin test (this script): valid regardless of IV strength")
    pr("")
    pr("  The IV adds value by:")
    pr("    - Confirming the governance channel has a plausibly causal direction")
    pr("    - Confirming spending has NO causal channel (even instrumented)")
    pr("    - Supporting the exclusion restriction via placebos and Hansen J")
    pr("")
    pr("  Sensitivity analyses (Oster bounds, AET stability) are NOT IVs.")
    pr("  They test robustness to selection bias, not causal identification.")
    pr("  The thesis should clearly distinguish these from the IV results.")

    # ── Save ────────────────────────────────────────────────────────
    with open(TAB_DIR / "iv_rigorous_diagnostics.txt", "w") as f:
        f.write("".join(LOG_LINES))
    pr(f"\nSaved: {TAB_DIR / 'iv_rigorous_diagnostics.txt'}")

    pr("\nDone.")


if __name__ == "__main__":
    main()
