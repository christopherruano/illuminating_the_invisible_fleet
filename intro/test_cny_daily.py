"""
CNY vs Christmas event study using daily offshore/nearshore SAR data.

Tests whether the CNY dip in offshore dark fishing is comparable to or
larger than the Christmas dip in nearshore dark fishing.
"""
import numpy as np
import pandas as pd
from scipy import stats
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

XMAS_DATES = {yr: pd.Timestamp(f"{yr}-12-25") for yr in range(2017, 2026)}

# ── Load daily data ───────────────────────────────────────────────────
off = pd.read_parquet(ROOT / "phl_offshore_daily.parquet")
near = pd.read_parquet(ROOT / "phl_nearshore_daily.parquet")
off["date"] = pd.to_datetime(off["date"])
near["date"] = pd.to_datetime(near["date"])
print(f"Offshore: {len(off)} days, Nearshore: {len(near)} days")


# ── Event study builder ───────────────────────────────────────────────
def event_study(daily_df, event_dates, window=(-45, 45), rate_col="dark_rate"):
    """
    For each event-year, compute dark_rate as % deviation from a baseline
    (the rate in the outer wings of the window, days -45 to -21 and +21 to +45).
    Then average across years.
    """
    year_profiles = []
    for yr, event_date in event_dates.items():
        sub = daily_df.copy()
        sub["offset"] = (sub["date"] - event_date).dt.days
        sub = sub[(sub["offset"] >= window[0]) & (sub["offset"] <= window[1])]
        if len(sub) < 20:
            continue

        # Baseline: outer wings (beyond ±21 days from event)
        wings = sub[(sub["offset"].abs() > 21)]
        if len(wings) < 5:
            continue
        baseline = wings[rate_col].mean()
        if baseline <= 0:
            continue

        sub["pct_dev"] = (sub[rate_col] - baseline) / baseline * 100
        sub["year"] = yr
        year_profiles.append(sub[["year", "offset", "pct_dev", rate_col]])

    if not year_profiles:
        return pd.DataFrame()
    return pd.concat(year_profiles, ignore_index=True)


# ── Run event studies ─────────────────────────────────────────────────
print("\n" + "=" * 70)
print("EVENT STUDY: CNY on offshore fleet vs Christmas on nearshore fleet")
print("=" * 70)

es_cny_off = event_study(off, CNY_DATES)
es_xmas_near = event_study(near, XMAS_DATES)
# Also: CNY on nearshore (should be WEAKER than Christmas on nearshore)
es_cny_near = event_study(near, CNY_DATES)
# And: Christmas on offshore (should be NULL — the test that already works)
es_xmas_off = event_study(off, XMAS_DATES)


def summarize_window(es_df, label, event_window=(-7, 14)):
    """Summarize the event window: mean deviation, t-test, CI."""
    if len(es_df) == 0:
        print(f"\n{label}: no data")
        return None

    # Year-level means within the event window
    event = es_df[(es_df["offset"] >= event_window[0]) &
                   (es_df["offset"] <= event_window[1])]
    year_means = event.groupby("year")["pct_dev"].mean()

    n = len(year_means)
    mean = year_means.mean()
    se = year_means.std(ddof=1) / np.sqrt(n)
    t, p_two = stats.ttest_1samp(year_means.values, 0)
    p_one = p_two / 2 if t < 0 else 1 - p_two / 2

    print(f"\n{label}")
    print(f"  Window: days {event_window[0]} to {event_window[1]} around event")
    print(f"  Mean deviation: {mean:+.1f}%, SE: {se:.1f}%")
    print(f"  t({n-1}) = {t:.2f}, p(two-sided) = {p_two:.4f}, p(one-sided <0) = {p_one:.4f}")
    ci_lo, ci_hi = mean - 1.96 * se, mean + 1.96 * se
    print(f"  95% CI: [{ci_lo:+.1f}%, {ci_hi:+.1f}%]")
    print(f"  n = {n} years")

    # Year-by-year
    for yr in sorted(year_means.index):
        print(f"    {yr}: {year_means[yr]:+.1f}%")

    return {"label": label, "mean": mean, "se": se, "t": t, "p_two": p_two,
            "p_one": p_one, "n": n, "ci_lo": ci_lo, "ci_hi": ci_hi}


# Main holiday window: -7 to +14 days (week before through two weeks after)
r_cny_off   = summarize_window(es_cny_off,   "CNY → Offshore (>100km) — THE KEY TEST")
r_xmas_near = summarize_window(es_xmas_near, "Christmas → Nearshore (≤100km) — benchmark")
r_cny_near  = summarize_window(es_cny_near,  "CNY → Nearshore (≤100km) — should be weaker")
r_xmas_off  = summarize_window(es_xmas_off,  "Christmas → Offshore (>100km) — should be null")


# ── Tighter windows ──────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SENSITIVITY: Tighter event windows")
print("=" * 70)

for win_lo, win_hi, label in [(-3, 7, "Core holiday (3d before to 7d after)"),
                                (-7, 7, "One week each side"),
                                (-14, 21, "Broader: 2wk before to 3wk after")]:
    print(f"\n--- Window: ({win_lo}, {win_hi}) — {label} ---")
    summarize_window(es_cny_off, f"  CNY → Offshore", event_window=(win_lo, win_hi))
    summarize_window(es_xmas_near, f"  Xmas → Nearshore", event_window=(win_lo, win_hi))


# ── Recovery test: post-holiday rebound ──────────────────────────────
print("\n" + "=" * 70)
print("RECOVERY TEST: Post-holiday rebound in offshore fleet")
print("=" * 70)

# Compare days +15 to +30 vs days -7 to +14 (recovery vs dip)
if len(es_cny_off) > 0:
    dip_period = es_cny_off[(es_cny_off["offset"] >= -7) & (es_cny_off["offset"] <= 14)]
    recovery_period = es_cny_off[(es_cny_off["offset"] >= 15) & (es_cny_off["offset"] <= 35)]

    dip_by_year = dip_period.groupby("year")["pct_dev"].mean()
    rec_by_year = recovery_period.groupby("year")["pct_dev"].mean()

    paired = pd.DataFrame({"dip": dip_by_year, "recovery": rec_by_year}).dropna()
    if len(paired) >= 3:
        bounce = paired["recovery"] - paired["dip"]
        t_rec, p_rec = stats.ttest_1samp(bounce.values, 0)
        p_rec_one = p_rec / 2 if t_rec > 0 else 1 - p_rec / 2
        print(f"  Dip mean: {paired['dip'].mean():+.1f}%")
        print(f"  Recovery mean: {paired['recovery'].mean():+.1f}%")
        print(f"  Bounce (recovery - dip): {bounce.mean():+.1f} pp")
        print(f"  t({len(bounce)-1}) = {t_rec:.2f}, p(one-sided, >0) = {p_rec_one:.4f}")


# ── Head-to-head comparison ──────────────────────────────────────────
print("\n" + "=" * 70)
print("HEAD-TO-HEAD: Is CNY offshore ≥ Christmas nearshore?")
print("=" * 70)

if r_cny_off and r_xmas_near:
    # Compare magnitudes (both should be negative; we want |CNY_off| ≥ |Xmas_near|)
    print(f"\n  |CNY offshore|:    {abs(r_cny_off['mean']):.1f}%")
    print(f"  |Xmas nearshore|:  {abs(r_xmas_near['mean']):.1f}%")
    ratio = abs(r_cny_off['mean']) / abs(r_xmas_near['mean']) if r_xmas_near['mean'] != 0 else 0
    print(f"  Ratio: {ratio:.2f}")

    # Two-sample test: are the year-level event means different?
    # Get year-level means for each
    cny_means = es_cny_off[(es_cny_off["offset"] >= -7) & (es_cny_off["offset"] <= 14)] \
        .groupby("year")["pct_dev"].mean().values
    xmas_means = es_xmas_near[(es_xmas_near["offset"] >= -7) & (es_xmas_near["offset"] <= 14)] \
        .groupby("year")["pct_dev"].mean().values

    t_comp, p_comp = stats.ttest_ind(cny_means, xmas_means, equal_var=False)
    print(f"\n  Two-sample test (CNY_off vs Xmas_near):")
    print(f"    t = {t_comp:.2f}, p = {p_comp:.4f}")
    if abs(r_cny_off['mean']) >= abs(r_xmas_near['mean']):
        print(f"  → CNY offshore dip is AT LEAST as large as Christmas nearshore")
    else:
        print(f"  → CNY offshore dip is SMALLER than Christmas nearshore "
              f"({abs(r_cny_off['mean']):.1f}% vs {abs(r_xmas_near['mean']):.1f}%)")


# ── 2x2 summary table ────────────────────────────────────────────────
print("\n" + "=" * 70)
print("2×2 SUMMARY TABLE (% deviation in event window)")
print("=" * 70)
print(f"\n{'':>25s} {'Nearshore':>15s} {'Offshore':>15s}")
print("-" * 60)
cn = r_cny_near['mean'] if r_cny_near else float('nan')
co = r_cny_off['mean'] if r_cny_off else float('nan')
xn = r_xmas_near['mean'] if r_xmas_near else float('nan')
xo = r_xmas_off['mean'] if r_xmas_off else float('nan')
print(f"  {'Christmas':>23s} {xn:>+13.1f}% {xo:>+13.1f}%")
print(f"  {'Chinese New Year':>23s} {cn:>+13.1f}% {co:>+13.1f}%")
print(f"\n  Key: negative = holiday suppression of dark fishing")
print(f"  Expected pattern: Christmas suppresses nearshore only (domestic)")
print(f"                    CNY suppresses offshore only (foreign)")
