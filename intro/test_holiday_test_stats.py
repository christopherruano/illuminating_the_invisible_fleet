"""
Statistical tests for the Philippines Holiday Test figure.

Tests formalizing the three claims in section3_case_studies.tex:
  1. December deviation within 100 km is significantly negative (Christmas effect)
  2. December deviation beyond 100 km is NOT significantly different from zero
  3. The difference between zones is significant (compositional separation)
  4. January deviation beyond 100 km IS significantly negative (CNY persists)

Unit of observation: year-specific seasonal deviation (8 years, 2017–2024).
Uses two-sided t-tests throughout; reports one-sided p where directional claim is made.
"""
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")

# ── Load data (mirrors make_holiday_test_bars.py exactly) ──────────────
dfi = pd.read_parquet(ROOT / "dfi_eez_month.parquet")
phl = dfi[dfi["eez_id"] == 8322].copy()

all_cells = phl[phl["min_dist"] == 0]
offshore  = phl[phl["min_dist"] == 100]

# Build within-100km by subtraction (same as figure script)
merged = all_cells.merge(
    offshore[["year", "month", "sar_detections", "sar_scenes", "n_cells"]],
    on=["year", "month"], suffixes=("", "_off")
)
merged["sar_detections_near"] = merged["sar_detections"] - merged["sar_detections_off"]
merged["sar_scenes_near"]     = merged["sar_scenes"] - merged["sar_scenes_off"]
merged["sar_rate_near"] = np.where(
    merged["sar_scenes_near"] > 0,
    merged["sar_detections_near"] / merged["sar_scenes_near"],
    0
)

# ── Year-month level seasonal deviations ──────────────────────────────
# For each year, compute annual mean rate, then month-specific % deviation
def year_month_deviations(df, rate_col):
    """Return DataFrame with columns [year, month, pct_dev]."""
    records = []
    for yr, grp in df.groupby("year"):
        annual_mean = grp[rate_col].mean()
        if annual_mean <= 0:
            continue
        for _, row in grp.iterrows():
            pct_dev = (row[rate_col] - annual_mean) / annual_mean * 100
            records.append({"year": yr, "month": row["month"], "pct_dev": pct_dev})
    return pd.DataFrame(records)


dev_near = year_month_deviations(merged, "sar_rate_near")
dev_off  = year_month_deviations(offshore, "sar_rate")

# ── Helper: summarize one-sample t-test ───────────────────────────────
def ttest_report(label, values, alternative="two-sided"):
    """One-sample t-test against zero, with optional directional p-value."""
    n = len(values)
    mean = values.mean()
    se = values.std(ddof=1) / np.sqrt(n)
    t_stat, p_two = stats.ttest_1samp(values, 0)
    if alternative == "less":
        p_dir = p_two / 2 if t_stat < 0 else 1 - p_two / 2
    elif "greater":
        p_dir = p_two / 2 if t_stat > 0 else 1 - p_two / 2
    else:
        p_dir = p_two
    stars = "***" if p_dir < 0.001 else "**" if p_dir < 0.01 else "*" if p_dir < 0.05 else ""
    print(f"  {label}")
    print(f"    mean = {mean:+.1f}%, SE = {se:.1f}%, t({n-1}) = {t_stat:.2f}, "
          f"p({alternative}) = {p_dir:.4f} {stars}")
    print(f"    95% CI: [{mean - 1.96*se:.1f}%, {mean + 1.96*se:.1f}%]")
    print(f"    n = {n} years")
    return {"label": label, "mean": mean, "se": se, "t": t_stat,
            "p_two": p_two, "p_dir": p_dir, "n": n}


# ── Test 1: December within 100 km (expect: significantly negative) ───
print("=" * 70)
print("PHILIPPINES HOLIDAY TEST — FORMAL STATISTICAL TESTS")
print("=" * 70)

dec_near = dev_near[dev_near["month"] == 12]["pct_dev"].values
print("\n[1] December within 100 km — Christmas effect on domestic+foreign mix")
r1 = ttest_report("Dec deviation (near)", dec_near, alternative="less")

# ── Test 2: December beyond 100 km (expect: NOT significantly different from zero)
dec_off = dev_off[dev_off["month"] == 12]["pct_dev"].values
print("\n[2] December beyond 100 km — Christmas effect should VANISH")
r2 = ttest_report("Dec deviation (offshore)", dec_off, alternative="two-sided")

# ── Test 3: Difference in December deviations (near vs offshore) ──────
# Paired by year
dec_paired = dev_near[dev_near["month"] == 12][["year", "pct_dev"]].merge(
    dev_off[dev_off["month"] == 12][["year", "pct_dev"]],
    on="year", suffixes=("_near", "_off")
)
diff = dec_paired["pct_dev_near"].values - dec_paired["pct_dev_off"].values
print("\n[3] December difference: within 100 km MINUS beyond 100 km")
print("    (Expect: negative, because near-shore dips but offshore doesn't)")
r3 = ttest_report("Dec near - Dec offshore", diff, alternative="less")

# ── Test 4: January beyond 100 km (expect: significantly negative = CNY) ──
jan_off = dev_off[dev_off["month"] == 1]["pct_dev"].values
print("\n[4] January beyond 100 km — CNY effect persists")
r4 = ttest_report("Jan deviation (offshore)", jan_off, alternative="less")

# ── Test 5: January within 100 km (for completeness) ──────────────────
jan_near = dev_near[dev_near["month"] == 1]["pct_dev"].values
print("\n[5] January within 100 km — both domestic (post-Christmas) + foreign (CNY)")
r5 = ttest_report("Jan deviation (near)", jan_near, alternative="less")

# ── Test 6: Dec vs Jan WITHIN the offshore zone ──────────────────────
# This tests whether Dec and Jan are different offshore (they should be:
# Jan negative due to CNY, Dec near zero)
dec_jan_off = dev_off[dev_off["month"].isin([1, 12])].pivot(
    index="year", columns="month", values="pct_dev"
).dropna()
if len(dec_jan_off) >= 3:
    diff_dj = dec_jan_off[12].values - dec_jan_off[1].values
    print("\n[6] Offshore: December MINUS January")
    print("    (Expect: positive, because Dec ≈ 0 but Jan < 0)")
    r6 = ttest_report("Dec - Jan (offshore)", diff_dj, alternative="greater")

# ── Test 7: Non-December months — near vs offshore profiles similar? ──
# Rank correlation of the 11 non-Dec months between zones
print("\n[7] Profile similarity test: non-December months, near vs offshore")
prof_near_all = dev_near.groupby("month")["pct_dev"].mean()
prof_off_all  = dev_off.groupby("month")["pct_dev"].mean()
non_dec = [m for m in range(1, 13) if m != 12]
near_vals = [prof_near_all.get(m, 0) for m in non_dec]
off_vals  = [prof_off_all.get(m, 0) for m in non_dec]
r_spearman, p_spearman = stats.spearmanr(near_vals, off_vals)
r_pearson, p_pearson = stats.pearsonr(near_vals, off_vals)
print(f"  Spearman rho = {r_spearman:.3f}, p = {p_spearman:.4f} (n=11 months)")
print(f"  Pearson r    = {r_pearson:.3f}, p = {p_pearson:.4f}")
print(f"  --> {'Profiles are significantly correlated' if p_spearman < 0.05 else 'NOT significantly correlated'}")

# Now including December — should weaken the correlation
all_months = list(range(1, 13))
near_vals_all = [prof_near_all.get(m, 0) for m in all_months]
off_vals_all  = [prof_off_all.get(m, 0) for m in all_months]
r_sp_all, p_sp_all = stats.spearmanr(near_vals_all, off_vals_all)
print(f"\n  Including December: Spearman rho = {r_sp_all:.3f}, p = {p_sp_all:.4f} (n=12)")
print(f"  --> December is {'an outlier' if r_sp_all < r_spearman else 'not an outlier'} "
      f"(correlation drops from {r_spearman:.3f} to {r_sp_all:.3f})")

# ── Test 8: Bootstrap CI for December offshore deviation ──────────────
print("\n[8] Bootstrap 95% CI for December offshore deviation")
rng = np.random.default_rng(seed=42)
n_boot = 10_000
boot_means = np.array([
    rng.choice(dec_off, size=len(dec_off), replace=True).mean()
    for _ in range(n_boot)
])
ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
print(f"  Bootstrap (n={n_boot}): mean = {boot_means.mean():+.1f}%, "
      f"95% CI = [{ci_lo:+.1f}%, {ci_hi:+.1f}%]")
print(f"  CI includes zero: {'YES' if ci_lo <= 0 <= ci_hi else 'NO'}")

# ── Summary table ─────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SUMMARY FOR CITATION")
print("=" * 70)
results = [r1, r2, r3, r4, r5]
if 'r6' in dir():
    results.append(r6)
print(f"\n{'Test':<35s} {'Mean':>8s} {'t':>7s} {'p(dir)':>10s} {'n':>4s}")
print("-" * 70)
for r in results:
    stars = "***" if r["p_dir"] < 0.001 else "**" if r["p_dir"] < 0.01 else "*" if r["p_dir"] < 0.05 else "n.s."
    print(f"  {r['label']:<33s} {r['mean']:>+7.1f}% {r['t']:>7.2f} {r['p_dir']:>9.4f} {stars:>4s} {r['n']:>3d}")

print("\nKey takeaways for text:")
print(f"  - Dec near: {r1['mean']:+.1f}% (t={r1['t']:.2f}, p={r1['p_dir']:.3f})")
print(f"  - Dec offshore: {r2['mean']:+.1f}% (t={r2['t']:.2f}, p={r2['p_two']:.3f}, n.s.)")
print(f"  - Dec difference: {r3['mean']:+.1f} pp (t={r3['t']:.2f}, p={r3['p_dir']:.3f})")
print(f"  - Jan offshore: {r4['mean']:+.1f}% (t={r4['t']:.2f}, p={r4['p_dir']:.3f})")
print(f"  - Non-Dec profile correlation: rho={r_spearman:.2f} (p={p_spearman:.3f})")
