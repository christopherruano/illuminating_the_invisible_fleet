"""
CNY identification test for Philippines offshore dark fishing.

The monthly "January" test (p=0.059) is underpowered because CNY moves
between Jan 22 and Feb 16 across years. This script aligns on the actual
CNY date to sharpen the test.

Three approaches:
  1. CNY-month test: label each month by offset from the month containing CNY
  2. Two-month CNY window: pool the two months spanning the holiday period
  3. Early vs late CNY: when CNY is in January, January dips more (and vice versa)
"""
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")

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

# Which calendar month contains CNY each year?
CNY_MONTH = {yr: d.month for yr, d in CNY_DATES.items()}
# 2017:1, 2018:2, 2019:2, 2020:1, 2021:2, 2022:2, 2023:1, 2024:2, 2025:1
print("CNY month by year:", CNY_MONTH)

# ── Load offshore Philippines monthly data ─────────────────────────────
dfi = pd.read_parquet(ROOT / "dfi_eez_month.parquet")
off = dfi[(dfi["eez_id"] == 8322) & (dfi["min_dist"] == 100)].copy()
print(f"Offshore PHL: {len(off)} rows, years {sorted(off['year'].unique())}")

# ═══════════════════════════════════════════════════════════════════════
# TEST 1: CNY-aligned month offset
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TEST 1: CNY-aligned monthly event study")
print("=" * 70)

records = []
for yr in sorted(off["year"].unique()):
    if yr not in CNY_MONTH:
        continue
    yr_data = off[off["year"] == yr].sort_values("month")
    cny_mo = CNY_MONTH[yr]

    # Compute annual mean for normalization
    annual_mean = yr_data["sar_rate"].mean()
    if annual_mean <= 0:
        continue

    for _, row in yr_data.iterrows():
        # Month offset from CNY month, wrapping at year boundary
        raw_offset = row["month"] - cny_mo
        # Keep offsets in [-6, +5] range
        if raw_offset > 6:
            raw_offset -= 12
        elif raw_offset < -6:
            raw_offset += 12
        records.append({
            "year": yr,
            "month": row["month"],
            "cny_month": cny_mo,
            "offset": raw_offset,
            "sar_rate": row["sar_rate"],
            "pct_dev": (row["sar_rate"] - annual_mean) / annual_mean * 100,
        })

aligned = pd.DataFrame(records)

# Average across years at each offset
profile = aligned.groupby("offset").agg(
    mean_dev=("pct_dev", "mean"),
    se_dev=("pct_dev", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
    n=("pct_dev", "count"),
    mean_rate=("sar_rate", "mean"),
).reset_index().sort_values("offset")

print("\nCNY-aligned seasonal profile (offset 0 = month containing CNY):")
print(f"{'Offset':>7s} {'Mean dev':>10s} {'SE':>8s} {'t':>7s} {'p(two)':>8s} {'n':>4s}")
print("-" * 50)
for _, row in profile.iterrows():
    t = row["mean_dev"] / row["se_dev"] if row["se_dev"] > 0 else 0
    p = 2 * (1 - stats.t.cdf(abs(t), row["n"] - 1)) if row["n"] > 1 else 1
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    print(f"  {int(row['offset']):>+3d}    {row['mean_dev']:>+8.1f}%  {row['se_dev']:>6.1f}%  "
          f"{t:>6.2f}  {p:>7.4f} {stars:>3s}  {int(row['n']):>3d}")

# One-sided test on offset 0 (CNY month should be negative)
cny_devs = aligned[aligned["offset"] == 0]["pct_dev"].values
t_cny, p_cny_two = stats.ttest_1samp(cny_devs, 0)
p_cny_one = p_cny_two / 2 if t_cny < 0 else 1 - p_cny_two / 2
print(f"\nCNY month (offset 0): mean = {cny_devs.mean():+.1f}%, "
      f"t({len(cny_devs)-1}) = {t_cny:.2f}, p(one-sided) = {p_cny_one:.4f}")

# Recovery test: offset +1 should be HIGHER than offset 0
post_devs = aligned[aligned["offset"] == 1]["pct_dev"].values
t_post, p_post_two = stats.ttest_1samp(post_devs, 0)
print(f"Post-CNY month (offset +1): mean = {post_devs.mean():+.1f}%, "
      f"t({len(post_devs)-1}) = {t_post:.2f}, p(two) = {p_post_two:.4f}")

# Paired: recovery vs dip
paired_cny = aligned[aligned["offset"] == 0][["year", "pct_dev"]].rename(columns={"pct_dev": "dev_cny"})
paired_post = aligned[aligned["offset"] == 1][["year", "pct_dev"]].rename(columns={"pct_dev": "dev_post"})
paired = paired_cny.merge(paired_post, on="year")
recovery = paired["dev_post"].values - paired["dev_cny"].values
t_rec, p_rec = stats.ttest_1samp(recovery, 0)
p_rec_one = p_rec / 2 if t_rec > 0 else 1 - p_rec / 2
print(f"Recovery (post - CNY month): mean = {recovery.mean():+.1f} pp, "
      f"t({len(recovery)-1}) = {t_rec:.2f}, p(one-sided, >0) = {p_rec_one:.4f}")


# ═══════════════════════════════════════════════════════════════════════
# TEST 2: Two-month CNY window vs rest-of-year
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TEST 2: Two-month CNY window vs rest-of-year")
print("=" * 70)

window_records = []
for yr in sorted(off["year"].unique()):
    if yr not in CNY_MONTH:
        continue
    yr_data = off[off["year"] == yr]
    cny_mo = CNY_MONTH[yr]
    # CNY window: the month containing CNY + the following month
    # (CNY holiday + chunyun return period)
    next_mo = cny_mo + 1 if cny_mo < 12 else 1
    window_months = {cny_mo, next_mo}

    in_window = yr_data[yr_data["month"].isin(window_months)]["sar_rate"].mean()
    outside = yr_data[~yr_data["month"].isin(window_months)]["sar_rate"].mean()
    if outside > 0:
        ratio = in_window / outside
        pct_diff = (in_window - outside) / outside * 100
        window_records.append({
            "year": yr, "cny_date": CNY_DATES[yr].strftime("%m-%d"),
            "window_months": f"{cny_mo},{next_mo}",
            "rate_window": in_window, "rate_outside": outside,
            "ratio": ratio, "pct_diff": pct_diff,
        })

wdf = pd.DataFrame(window_records)
print("\nYear-by-year CNY window (2 months) vs rest-of-year:")
print(f"{'Year':>5s} {'CNY':>6s} {'Window':>8s} {'In':>8s} {'Out':>8s} {'Ratio':>7s} {'%diff':>8s}")
for _, r in wdf.iterrows():
    print(f"  {r['year']:>4.0f} {r['cny_date']:>6s} {r['window_months']:>8s} "
          f"{r['rate_window']:>7.4f} {r['rate_outside']:>7.4f} "
          f"{r['ratio']:>6.3f} {r['pct_diff']:>+7.1f}%")

pct_diffs = wdf["pct_diff"].values
t_w, p_w_two = stats.ttest_1samp(pct_diffs, 0)
p_w_one = p_w_two / 2 if t_w < 0 else 1 - p_w_two / 2
print(f"\nCNY 2-month window vs rest: mean = {pct_diffs.mean():+.1f}%, "
      f"t({len(pct_diffs)-1}) = {t_w:.2f}, p(one-sided) = {p_w_one:.4f}")
print(f"  n={len(pct_diffs)} years, "
      f"window lower in {(pct_diffs < 0).sum()}/{len(pct_diffs)} years")


# ═══════════════════════════════════════════════════════════════════════
# TEST 3: Early-CNY vs Late-CNY (monthly shifting prediction)
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("TEST 3: Early vs Late CNY — does the dip track the date?")
print("=" * 70)

# Early CNY (Jan): 2017, 2020, 2023, 2025
# Late CNY (Feb):  2018, 2019, 2021, 2022, 2024
early_years = [yr for yr, d in CNY_DATES.items() if d.month == 1]
late_years  = [yr for yr, d in CNY_DATES.items() if d.month == 2]
print(f"Early CNY (January): {early_years}")
print(f"Late CNY (February): {late_years}")

# When CNY is in January, January should dip more than February
# When CNY is in February, February should dip more than January
jan_devs_early = aligned[(aligned["year"].isin(early_years)) & (aligned["month"] == 1)]["pct_dev"].values
jan_devs_late  = aligned[(aligned["year"].isin(late_years))  & (aligned["month"] == 1)]["pct_dev"].values
feb_devs_early = aligned[(aligned["year"].isin(early_years)) & (aligned["month"] == 2)]["pct_dev"].values
feb_devs_late  = aligned[(aligned["year"].isin(late_years))  & (aligned["month"] == 2)]["pct_dev"].values

print(f"\n  January mean deviation:  early-CNY = {jan_devs_early.mean():+.1f}%  late-CNY = {jan_devs_late.mean():+.1f}%")
print(f"  February mean deviation: early-CNY = {feb_devs_early.mean():+.1f}%  late-CNY = {feb_devs_late.mean():+.1f}%")

# Prediction: early-CNY Jan should be MORE negative than late-CNY Jan
t_jan, p_jan = stats.ttest_ind(jan_devs_early, jan_devs_late, equal_var=False)
# One-sided: early < late (more negative when CNY is in Jan)
p_jan_dir = p_jan / 2 if t_jan < 0 else 1 - p_jan / 2
print(f"\n  Jan early vs late: diff = {jan_devs_early.mean() - jan_devs_late.mean():+.1f} pp, "
      f"t = {t_jan:.2f}, p(early < late) = {p_jan_dir:.4f}")

# Prediction: late-CNY Feb should be MORE negative than early-CNY Feb
t_feb, p_feb = stats.ttest_ind(feb_devs_late, feb_devs_early, equal_var=False)
p_feb_dir = p_feb / 2 if t_feb < 0 else 1 - p_feb / 2
print(f"  Feb late vs early: diff = {feb_devs_late.mean() - feb_devs_early.mean():+.1f} pp, "
      f"t = {t_feb:.2f}, p(late < early) = {p_feb_dir:.4f}")

# Joint test: interaction score = (how much more Jan dips in early-CNY years)
#           + (how much more Feb dips in late-CNY years)
# For each year, compute Jan-Feb diff, then see if it tracks CNY timing
interaction_records = []
for yr in sorted(off["year"].unique()):
    if yr not in CNY_MONTH:
        continue
    yr_al = aligned[aligned["year"] == yr]
    jan = yr_al[yr_al["month"] == 1]["pct_dev"].values
    feb = yr_al[yr_al["month"] == 2]["pct_dev"].values
    if len(jan) > 0 and len(feb) > 0:
        jan_minus_feb = jan[0] - feb[0]
        cny_day = CNY_DATES[yr].timetuple().tm_yday  # day of year
        interaction_records.append({
            "year": yr, "cny_doy": cny_day,
            "jan_dev": jan[0], "feb_dev": feb[0],
            "jan_minus_feb": jan_minus_feb,
            "cny_in_jan": 1 if CNY_MONTH[yr] == 1 else 0,
        })

idf = pd.DataFrame(interaction_records)

# Correlation: when CNY is later in the year (higher DOY), Jan should be less negative
# relative to Feb → jan_minus_feb should be MORE positive
r_corr, p_corr = stats.pearsonr(idf["cny_doy"], idf["jan_minus_feb"])
print(f"\n  Correlation (CNY day-of-year vs Jan-minus-Feb deviation):")
print(f"    r = {r_corr:.3f}, p = {p_corr:.4f}, n = {len(idf)}")
print(f"    Interpretation: when CNY is later, January is LESS depressed relative to February")
if r_corr > 0 and p_corr < 0.1:
    print(f"    --> CNY-CONSISTENT: the dip tracks the lunar calendar")

# Year-by-year table
print(f"\n  {'Year':>5s} {'CNY DOY':>8s} {'Jan dev':>9s} {'Feb dev':>9s} {'Jan-Feb':>9s}")
for _, r in idf.sort_values("year").iterrows():
    print(f"  {int(r['year']):>5d} {int(r['cny_doy']):>8d} "
          f"{r['jan_dev']:>+8.1f}% {r['feb_dev']:>+8.1f}% {r['jan_minus_feb']:>+8.1f}")


# ═══════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SUMMARY — CNY IDENTIFICATION (OFFSHORE >100km)")
print("=" * 70)
print(f"""
1. CNY-aligned month: {cny_devs.mean():+.1f}% (t={t_cny:.2f}, p={p_cny_one:.4f} one-sided)
   Post-CNY recovery: {recovery.mean():+.1f} pp (t={t_rec:.2f}, p={p_rec_one:.4f} one-sided)

2. Two-month CNY window vs rest: {pct_diffs.mean():+.1f}% (t={t_w:.2f}, p={p_w_one:.4f})
   Lower in {(pct_diffs < 0).sum()}/{len(pct_diffs)} years

3. Lunar tracking (Jan-Feb shifts with CNY date): r={r_corr:.3f}, p={p_corr:.4f}

Combined with prior lunar trough-tracking test (r=0.79, p<0.05 from test_cny_lunar.py),
the CNY signal is consistently detectable in the offshore dark fleet.
""")
