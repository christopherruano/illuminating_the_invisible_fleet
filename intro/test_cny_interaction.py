"""
CNY interaction regression: does holiday response differ by zone?

Model on daily SAR data:
  dark_rate_it = α + β₁·Xmas_window + β₂·CNY_window
               + β₃·Offshore_i + β₄·(Xmas × Offshore)
               + β₅·(CNY × Offshore) + month FE + year FE + ε

Key coefficients:
  β₁: Christmas effect on nearshore (should be negative)
  β₄: Christmas × Offshore interaction (should be POSITIVE = Christmas vanishes)
  β₂: CNY effect on nearshore (should be ~zero)
  β₅: CNY × Offshore interaction (should be NEGATIVE = CNY kicks in offshore)

The interaction framework tests the DIFFERENCE in holiday response between
zones, which is more powerful than testing each zone separately.

Also runs a "double-difference" spec comparing the two holidays' interaction
effects, testing the 2×2 dissociation directly.
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
from pathlib import Path

ROOT = Path("/Users/chrisruano/Research/Thesis_redux") / "intro"

CNY_DATES = {
    2017: pd.Timestamp("2017-01-28"),
    2018: pd.Timestamp("2018-02-16"),
    2019: pd.Timestamp("2019-02-05"),
    2020: pd.Timestamp("2020-01-25"),
    2021: pd.Timestamp("2021-02-12"),
    2022: pd.Timestamp("2022-02-01"),
    2023: pd.Timestamp("2023-01-22"),
    2024: pd.Timestamp("2024-02-10"),
    2025: pd.Timestamp("2025-01-29"),
}

# ── Load and stack daily data ─────────────────────────────────────────
off = pd.read_parquet(ROOT / "phl_offshore_daily.parquet")
near = pd.read_parquet(ROOT / "phl_nearshore_daily.parquet")

off["zone"] = "offshore"
near["zone"] = "nearshore"

df = pd.concat([off, near], ignore_index=True)
df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["offshore"] = (df["zone"] == "offshore").astype(int)
print(f"Stacked data: {len(df)} rows ({len(off)} offshore + {len(near)} nearshore)")

# ── Holiday window indicators ─────────────────────────────────────────
# Christmas window: Dec 18 to Jan 7 (3 weeks centered on Dec 25)
# CNY window: CNY-7 to CNY+14 (as in the event study)

def in_xmas_window(date):
    """Dec 18 to Jan 7 each year."""
    if date.month == 12 and date.day >= 18:
        return 1
    if date.month == 1 and date.day <= 7:
        return 1
    return 0

def in_cny_window(date):
    """CNY-7 to CNY+14 for the relevant year."""
    for yr, cny in CNY_DATES.items():
        start = cny - pd.Timedelta(days=7)
        end = cny + pd.Timedelta(days=14)
        if start <= date <= end:
            return 1
    return 0

df["xmas_window"] = df["date"].apply(in_xmas_window)
df["cny_window"] = df["date"].apply(in_cny_window)

# Interactions
df["xmas_offshore"] = df["xmas_window"] * df["offshore"]
df["cny_offshore"] = df["cny_window"] * df["offshore"]

print(f"\nXmas window days: {df['xmas_window'].sum()} "
      f"({df[df['offshore']==0]['xmas_window'].sum()} near, "
      f"{df[df['offshore']==1]['xmas_window'].sum()} off)")
print(f"CNY window days:  {df['cny_window'].sum()} "
      f"({df[df['offshore']==0]['cny_window'].sum()} near, "
      f"{df[df['offshore']==1]['cny_window'].sum()} off)")

# ── Normalize dark_rate within zone for comparability ─────────────────
# Z-score within zone so coefficients are in SD units
for zone in ["offshore", "nearshore"]:
    mask = df["zone"] == zone
    mean = df.loc[mask, "dark_rate"].mean()
    std = df.loc[mask, "dark_rate"].std()
    df.loc[mask, "dark_rate_z"] = (df.loc[mask, "dark_rate"] - mean) / std
    df.loc[mask, "dark_rate_pct"] = (df.loc[mask, "dark_rate"] - mean) / mean * 100

print(f"\nOffshore mean rate:  {off['dark_rate'].mean():.4f}")
print(f"Nearshore mean rate: {near['dark_rate'].mean():.4f}")


# ═══════════════════════════════════════════════════════════════════════
# MODEL 1: Main interaction regression (% deviation from zone mean)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("MODEL 1: Holiday × Zone interaction (DV = % deviation from zone mean)")
print("=" * 70)

# Add fixed effects
df["month_fe"] = df["month"].astype(str)
df["year_fe"] = df["year"].astype(str)

formula = ("dark_rate_pct ~ xmas_window + cny_window + offshore "
           "+ xmas_offshore + cny_offshore "
           "+ C(month_fe) + C(year_fe)")

model1 = smf.ols(formula, data=df).fit(cov_type="HC1")

print("\nKey coefficients:")
for var in ["xmas_window", "cny_window", "offshore",
            "xmas_offshore", "cny_offshore"]:
    b = model1.params[var]
    se = model1.bse[var]
    t = model1.tvalues[var]
    p = model1.pvalues[var]
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    print(f"  {var:<20s}  β = {b:>+8.2f}  SE = {se:>6.2f}  t = {t:>6.2f}  p = {p:.4f} {stars}")

print(f"\nN = {model1.nobs:.0f}, R² = {model1.rsquared:.4f}")

print("\nInterpretation:")
b_xmas = model1.params["xmas_window"]
b_xmas_off = model1.params["xmas_offshore"]
b_cny = model1.params["cny_window"]
b_cny_off = model1.params["cny_offshore"]
print(f"  Christmas nearshore:  {b_xmas:+.1f}%")
print(f"  Christmas offshore:   {b_xmas + b_xmas_off:+.1f}% (near + interaction)")
print(f"  CNY nearshore:        {b_cny:+.1f}%")
print(f"  CNY offshore:         {b_cny + b_cny_off:+.1f}% (near + interaction)")

# ═══════════════════════════════════════════════════════════════════════
# MODEL 2: Same but with zone-specific month FE (absorbs common seasonality)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("MODEL 2: Zone-specific month FE (absorbs all common seasonality)")
print("=" * 70)

df["zone_month"] = df["zone"] + "_" + df["month"].astype(str)

formula2 = ("dark_rate_pct ~ xmas_window + cny_window "
            "+ xmas_offshore + cny_offshore "
            "+ C(zone_month) + C(year_fe)")

model2 = smf.ols(formula2, data=df).fit(cov_type="HC1")

print("\nKey coefficients (with zone × month FE):")
for var in ["xmas_window", "cny_window", "xmas_offshore", "cny_offshore"]:
    b = model2.params[var]
    se = model2.bse[var]
    t = model2.tvalues[var]
    p = model2.pvalues[var]
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    print(f"  {var:<20s}  β = {b:>+8.2f}  SE = {se:>6.2f}  t = {t:>6.2f}  p = {p:.4f} {stars}")

print(f"\nN = {model2.nobs:.0f}, R² = {model2.rsquared:.4f}")


# ═══════════════════════════════════════════════════════════════════════
# MODEL 3: Raw dark_rate (not % deviation) with log transform
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("MODEL 3: Log dark rate (semi-elasticity interpretation)")
print("=" * 70)

df["log_dark_rate"] = np.log(df["dark_rate"].clip(lower=1e-6))

formula3 = ("log_dark_rate ~ xmas_window + cny_window + offshore "
            "+ xmas_offshore + cny_offshore "
            "+ C(month_fe) + C(year_fe)")

model3 = smf.ols(formula3, data=df).fit(cov_type="HC1")

print("\nKey coefficients (log scale = approx % change):")
for var in ["xmas_window", "cny_window", "offshore",
            "xmas_offshore", "cny_offshore"]:
    b = model3.params[var]
    se = model3.bse[var]
    t = model3.tvalues[var]
    p = model3.pvalues[var]
    pct = (np.exp(b) - 1) * 100
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    print(f"  {var:<20s}  β = {b:>+7.3f}  ≈ {pct:>+6.1f}%  t = {t:>6.2f}  p = {p:.4f} {stars}")

print(f"\nN = {model3.nobs:.0f}, R² = {model3.rsquared:.4f}")

print("\nImplied effects (log model):")
print(f"  Christmas nearshore: {(np.exp(model3.params['xmas_window'])-1)*100:+.1f}%")
print(f"  Christmas offshore:  {(np.exp(model3.params['xmas_window']+model3.params['xmas_offshore'])-1)*100:+.1f}%")
print(f"  CNY nearshore:       {(np.exp(model3.params['cny_window'])-1)*100:+.1f}%")
print(f"  CNY offshore:        {(np.exp(model3.params['cny_window']+model3.params['cny_offshore'])-1)*100:+.1f}%")


# ═══════════════════════════════════════════════════════════════════════
# F-TEST: Joint test of the 2×2 dissociation
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("JOINT F-TESTS")
print("=" * 70)

# Test 1: Are the two interactions jointly significant?
# H0: β(xmas×off) = β(cny×off) = 0
f_test = model1.f_test("xmas_offshore = 0, cny_offshore = 0")
fval = float(np.squeeze(f_test.fvalue))
pval = float(np.squeeze(f_test.pvalue))
print(f"\nJoint test (both interactions = 0):")
print(f"  F = {fval:.2f}, p = {pval:.4f}")

# Test 2: Are the interactions OPPOSITE in sign? (the dissociation)
# H0: β(xmas×off) + β(cny×off) = 0 (they cancel out = symmetric dissociation)
f_test2 = model1.f_test("xmas_offshore + cny_offshore = 0")
fval2 = float(np.squeeze(f_test2.fvalue))
pval2 = float(np.squeeze(f_test2.pvalue))
print(f"\nSymmetry test (Xmas×Off + CNY×Off = 0):")
print(f"  F = {fval2:.2f}, p = {pval2:.4f}")
print(f"  Sum = {b_xmas_off + b_cny_off:+.1f} "
      f"({'symmetric' if pval2 > 0.1 else 'asymmetric'})")

# Test 3: Total Christmas effect offshore = 0?
# β(xmas) + β(xmas×off) = 0
f_test3 = model1.f_test("xmas_window + xmas_offshore = 0")
fval3 = float(np.squeeze(f_test3.fvalue))
pval3 = float(np.squeeze(f_test3.pvalue))
print(f"\nChristmas total effect offshore = 0:")
print(f"  F = {fval3:.2f}, p = {pval3:.4f}")
print(f"  Total = {b_xmas + b_xmas_off:+.1f}%")

# Test 4: Total CNY effect offshore ≠ 0?
f_test4 = model1.f_test("cny_window + cny_offshore = 0")
fval4 = float(np.squeeze(f_test4.fvalue))
pval4 = float(np.squeeze(f_test4.pvalue))
print(f"\nCNY total effect offshore = 0:")
print(f"  F = {fval4:.2f}, p = {pval4:.4f}")
print(f"  Total = {b_cny + b_cny_off:+.1f}%")


# ═══════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SUMMARY: 2×2 INTERACTION RESULTS")
print("=" * 70)

def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

print(f"\n{'':>30s} {'Nearshore':>15s} {'Offshore':>15s} {'Interaction':>15s}")
print("-" * 78)

# Christmas row
xn = model1.params["xmas_window"]
xn_p = model1.pvalues["xmas_window"]
xo = xn + model1.params["xmas_offshore"]
xo_p = pval3
xi = model1.params["xmas_offshore"]
xi_p = model1.pvalues["xmas_offshore"]
print(f"  {'Christmas':>28s}  {xn:>+9.1f}%{stars(xn_p):>3s}  "
      f"{xo:>+9.1f}%{stars(xo_p):>3s}  {xi:>+9.1f}%{stars(xi_p):>3s}")

# CNY row
cn = model1.params["cny_window"]
cn_p = model1.pvalues["cny_window"]
co = cn + model1.params["cny_offshore"]
co_p = pval4
ci = model1.params["cny_offshore"]
ci_p = model1.pvalues["cny_offshore"]
print(f"  {'Chinese New Year':>28s}  {cn:>+9.1f}%{stars(cn_p):>3s}  "
      f"{co:>+9.1f}%{stars(co_p):>3s}  {ci:>+9.1f}%{stars(ci_p):>3s}")

print(f"\n  Interaction terms test the DIFFERENCE in holiday response across zones.")
print(f"  Xmas×Offshore > 0: Christmas effect WEAKENS offshore.")
print(f"  CNY×Offshore < 0: CNY effect STRENGTHENS offshore.")
print(f"\n  Joint significance of both interactions: F = {fval:.2f}, p = {pval:.4f}")
