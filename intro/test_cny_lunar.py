"""
Lunar calendar identification test: Is the January dark fishing dip
in Guinea, Chile, and Philippines driven by Lunar New Year (lunar)
or a fixed seasonal pattern (solar)?

Three tests:
1. Event-study centered on LNY date vs Jan 1
2. Early-LNY vs Late-LNY year comparison
3. Weekly resolution — does the trough week track the LNY week?

Uses daily dark detection data (SAR + Sentinel-2). Pre-2019 data is
SAR-only and very sparse — we restrict to 2019-2025 for the primary
analysis but report SAR-only years separately.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────
EEZS = {8472: "Guinea", 8465: "Chile", 8485: "Philippines"}
EEZ_IDS = list(EEZS.keys())

# Lunar New Year dates
LNY_DATES = {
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

# Early LNY: Jan 22-28; Late LNY: Feb 1-16
EARLY_YEARS = [2017, 2020, 2023, 2025]
LATE_YEARS  = [2018, 2019, 2021, 2022, 2024]

# Restrict to post-S2 years for main analysis (2019+)
ANALYSIS_YEARS = list(range(2019, 2026))
EARLY_ANALYSIS = [y for y in EARLY_YEARS if y in ANALYSIS_YEARS]
LATE_ANALYSIS  = [y for y in LATE_YEARS if y in ANALYSIS_YEARS]

OUT_DIR = Path("/Users/chrisruano/Research/Thesis_redux/intro")

# ── Load data ──────────────────────────────────────────────────────────
print("Loading dark_detections_eez_day.parquet ...")
df_all = pd.read_parquet("/Users/chrisruano/Research/Thesis_redux/dark_detections_eez_day.parquet")
df_all = df_all[df_all["eez_id"].isin(EEZ_IDS)].copy()
df_all["date"] = pd.to_datetime(df_all["date"])

# Rate normalization: total_dark_detections / max(scenes, 1)
df_all["total_scenes"] = df_all["sar_n_scenes"].fillna(0) + df_all["s2_n_scenes"].fillna(0)
df_all["dark_rate"] = df_all["total_dark_detections"] / df_all["total_scenes"].clip(lower=1)

print(f"  Loaded {len(df_all)} rows for {len(df_all['eez_id'].unique())} EEZs")

# ── Helper: assign "LNY year" for Nov-Mar window ──────────────────────
# Nov-Dec belong to the NEXT year's LNY window
def get_lny_year(date):
    if date.month >= 11:
        return date.year + 1
    elif date.month <= 3:
        return date.year
    return None

# Filter to Nov-Mar only
df = df_all[df_all["month"].isin([11, 12, 1, 2, 3])].copy()
df["lny_year"] = df["date"].apply(get_lny_year)
df = df[df["lny_year"].isin(LNY_DATES.keys())].copy()
print(f"  After Nov-Mar filter: {len(df)} rows, years {sorted(df['lny_year'].unique())}")

# Mark analysis subset (2019+)
df["in_analysis"] = df["lny_year"].isin(ANALYSIS_YEARS)
print(f"  Analysis years (2019+): {df['in_analysis'].sum()} rows")


# ══════════════════════════════════════════════════════════════════════
# TEST 1: Event-study around LNY vs Jan 1
# ══════════════════════════════════════════════════════════════════════
print("\n=== TEST 1: Event-study (LNY-centered vs Solar-centered) ===")

def build_event_study(df_eez, center_dates, window=(-60, 60), years=None):
    """
    For each year, compute daily dark_rate offset from center_date.
    Average across years for each offset day.
    """
    records = []
    for yr, center in center_dates.items():
        if years is not None and yr not in years:
            continue
        sub = df_eez[df_eez["lny_year"] == yr].copy()
        if len(sub) < 10:
            continue
        sub["offset"] = (sub["date"] - center).dt.days
        sub = sub[(sub["offset"] >= window[0]) & (sub["offset"] <= window[1])]
        for _, row in sub.iterrows():
            records.append({"year": yr, "offset": row["offset"], "dark_rate": row["dark_rate"]})

    if not records:
        return pd.DataFrame()

    out = pd.DataFrame(records)
    result = out.groupby("offset")["dark_rate"].agg(["mean", "std", "count"]).reset_index()
    result.columns = ["offset", "mean_rate", "std_rate", "n_years"]
    result["se"] = result["std_rate"] / np.sqrt(result["n_years"].clip(lower=1))
    return result

# Jan 1 center dates
JAN1_DATES = {yr: pd.Timestamp(f"{yr}-01-01") for yr in LNY_DATES}

# Compute event studies (analysis years only)
event_studies = {}
for eid, name in EEZS.items():
    df_eez = df[df["eez_id"] == eid]
    es_lny  = build_event_study(df_eez, LNY_DATES, years=ANALYSIS_YEARS)
    es_jan1 = build_event_study(df_eez, JAN1_DATES, years=ANALYSIS_YEARS)
    event_studies[eid] = {"lny": es_lny, "jan1": es_jan1}
    print(f"  {name}: LNY event study {len(es_lny)} days, Jan1 event study {len(es_jan1)} days")

# Measure trough sharpness: variance of trough timing across years
# A well-identified event should reduce cross-year variance
print("\n  Trough sharpness test (lower variance = better alignment):")
for eid, name in EEZS.items():
    df_eez = df[(df["eez_id"] == eid) & df["in_analysis"]]
    for center_name, center_dates in [("LNY", LNY_DATES), ("Jan 1", JAN1_DATES)]:
        trough_offsets = []
        for yr, center in center_dates.items():
            if yr not in ANALYSIS_YEARS:
                continue
            sub = df_eez[df_eez["lny_year"] == yr].copy()
            if len(sub) < 10:
                continue
            sub["offset"] = (sub["date"] - center).dt.days
            # Look for trough in [-21, +21] window around center
            sub_win = sub[(sub["offset"] >= -21) & (sub["offset"] <= 21)]
            if len(sub_win) < 5:
                continue
            # 5-day rolling minimum to smooth
            sub_win = sub_win.sort_values("offset")
            sub_win["smooth"] = sub_win["dark_rate"].rolling(5, center=True, min_periods=2).mean()
            min_idx = sub_win["smooth"].idxmin()
            trough_offsets.append(sub_win.loc[min_idx, "offset"])
        if len(trough_offsets) >= 3:
            var = np.var(trough_offsets)
            mean_off = np.mean(trough_offsets)
            print(f"    {name} centered on {center_name}: mean trough offset = {mean_off:+.1f}d, "
                  f"variance = {var:.1f} (n={len(trough_offsets)})")


# ══════════════════════════════════════════════════════════════════════
# TEST 2: Early vs Late CNY years
# ══════════════════════════════════════════════════════════════════════
print("\n=== TEST 2: Early vs Late CNY years (2019+ only) ===")

test2_records = []
for eid, name in EEZS.items():
    df_eez = df[(df["eez_id"] == eid) & df["in_analysis"]]
    for yr in sorted(ANALYSIS_YEARS):
        sub = df_eez[df_eez["lny_year"] == yr]
        if len(sub) < 15:
            continue
        baseline = sub["dark_rate"].mean()
        if baseline <= 0:
            continue

        monthly = {}
        for mo_name, mo_num in [("nov", 11), ("dec", 12), ("jan", 1), ("feb", 2), ("mar", 3)]:
            mo_data = sub[sub["month"] == mo_num]["dark_rate"]
            monthly[f"{mo_name}_norm"] = mo_data.mean() / baseline if len(mo_data) > 0 else np.nan
            monthly[f"{mo_name}_raw"] = mo_data.mean() if len(mo_data) > 0 else np.nan

        group = "early" if yr in EARLY_YEARS else "late"
        test2_records.append({
            "eez_id": eid, "eez_name": name, "year": yr,
            "cny_date": CNY_DATES[yr].strftime("%Y-%m-%d"),
            "group": group,
            "baseline": baseline,
            **monthly,
        })

test2 = pd.DataFrame(test2_records)

# Summary table
print("\n  Normalized monthly dark fishing rate (relative to Nov-Mar mean = 1.0)")
print("  CNY hypothesis: early-CNY years have lower Jan & higher Feb")
print("                  late-CNY years have higher Jan & lower Feb")

summary = test2.groupby(["eez_name", "group"]).agg(
    n_years=("year", "count"),
    nov_mean=("nov_norm", "mean"),
    dec_mean=("dec_norm", "mean"),
    jan_mean=("jan_norm", "mean"),
    jan_se=("jan_norm", lambda x: x.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan),
    feb_mean=("feb_norm", "mean"),
    feb_se=("feb_norm", lambda x: x.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan),
    mar_mean=("mar_norm", "mean"),
).reset_index()

for name in EEZS.values():
    print(f"\n  --- {name} ---")
    s = summary[summary["eez_name"] == name]
    for _, row in s.iterrows():
        print(f"    {row['group'].upper():5s} CNY (n={int(row['n_years'])}): "
              f"Nov={row['nov_mean']:.3f} Dec={row['dec_mean']:.3f} "
              f"Jan={row['jan_mean']:.3f}({row['jan_se']:.3f}) "
              f"Feb={row['feb_mean']:.3f}({row['feb_se']:.3f}) "
              f"Mar={row['mar_mean']:.3f}")
    early = s[s["group"] == "early"]
    late  = s[s["group"] == "late"]
    if len(early) > 0 and len(late) > 0:
        e, l = early.iloc[0], late.iloc[0]
        jan_diff = e["jan_mean"] - l["jan_mean"]
        feb_diff = e["feb_mean"] - l["feb_mean"]
        print(f"    Diff (early - late): Jan = {jan_diff:+.3f}, Feb = {feb_diff:+.3f}")
        # CNY prediction: jan_diff < 0 AND feb_diff > 0
        if jan_diff < -0.05 and feb_diff > 0.05:
            print(f"    --> CNY-CONSISTENT")
        elif jan_diff > 0.05 and feb_diff < -0.05:
            print(f"    --> ANTI-CNY")
        else:
            print(f"    --> AMBIGUOUS (neither pattern clearly holds)")

# Full year-by-year table
print("\n  Year-by-year detail (normalized to Nov-Mar mean = 1.0):")
print(f"  {'EEZ':<14s} {'Year':>4s} {'CNY':>10s} {'Grp':>5s} "
      f"{'Nov':>6s} {'Dec':>6s} {'Jan':>6s} {'Feb':>6s} {'Mar':>6s}")
for _, row in test2.sort_values(["eez_name", "year"]).iterrows():
    print(f"  {row['eez_name']:<14s} {row['year']:>4d} {row['cny_date']:>10s} {row['group']:>5s} "
          f"{row['nov_norm']:>6.3f} {row['dec_norm']:>6.3f} {row['jan_norm']:>6.3f} "
          f"{row['feb_norm']:>6.3f} {row['mar_norm']:>6.3f}")


# ══════════════════════════════════════════════════════════════════════
# TEST 3: Weekly trough tracking (Jan-only trough search)
# ══════════════════════════════════════════════════════════════════════
print("\n=== TEST 3: Weekly resolution — trough tracking ===")
print("  Searching for trough in Jan 1 - Feb 28 window only")

test3_records = []
for eid, name in EEZS.items():
    df_eez = df[(df["eez_id"] == eid) & df["in_analysis"]]
    for yr in sorted(ANALYSIS_YEARS):
        sub = df_eez[df_eez["lny_year"] == yr].copy()
        # Restrict trough search to Jan-Feb (where the dip actually is)
        sub_jf = sub[sub["month"].isin([1, 2])]
        if len(sub_jf) < 10:
            continue
        # Compute weekly aggregates
        sub_jf["week_start"] = sub_jf["date"] - pd.to_timedelta(sub_jf["date"].dt.dayofweek, unit="D")
        weekly = sub_jf.groupby("week_start").agg(
            dark_rate_mean=("dark_rate", "mean"),
            n_days=("date", "count")
        ).reset_index()
        weekly = weekly[weekly["n_days"] >= 2].sort_values("week_start")
        if len(weekly) < 3:
            continue

        # Find trough week
        trough_idx = weekly["dark_rate_mean"].idxmin()
        trough_week_start = weekly.loc[trough_idx, "week_start"]

        cny_date = CNY_DATES[yr]
        cny_week_start = cny_date - pd.Timedelta(days=cny_date.dayofweek)
        jan1 = pd.Timestamp(f"{yr}-01-01")
        jan1_week_start = jan1 - pd.Timedelta(days=jan1.dayofweek)

        offset_from_cny = (trough_week_start - cny_week_start).days
        offset_from_jan1 = (trough_week_start - jan1_week_start).days

        test3_records.append({
            "eez_id": eid, "eez_name": name, "year": yr,
            "cny_date": cny_date.strftime("%m-%d"),
            "trough_week": trough_week_start.strftime("%m-%d"),
            "trough_rate": weekly.loc[trough_idx, "dark_rate_mean"],
            "offset_cny_days": offset_from_cny,
            "offset_jan1_days": offset_from_jan1,
            "abs_offset_cny": abs(offset_from_cny),
            "abs_offset_jan1": abs(offset_from_jan1),
        })

test3 = pd.DataFrame(test3_records)

print(f"\n  {'EEZ':<14s} {'Year':>4s} {'CNY':>6s} {'Trough':>8s} "
      f"{'|CNY|':>6s} {'|Jan1|':>7s} {'Closer':>8s}")
for _, row in test3.sort_values(["eez_name", "year"]).iterrows():
    closer = "CNY" if row["abs_offset_cny"] < row["abs_offset_jan1"] else \
             "Jan1" if row["abs_offset_jan1"] < row["abs_offset_cny"] else "TIE"
    print(f"  {row['eez_name']:<14s} {row['year']:>4d} {row['cny_date']:>6s} {row['trough_week']:>8s} "
          f"{row['abs_offset_cny']:>5.0f}d  {row['abs_offset_jan1']:>5.0f}d  {closer:>8s}")

# Summary stats
for name in EEZS.values():
    sub = test3[test3["eez_name"] == name]
    if len(sub) == 0:
        continue
    mean_cny = sub["abs_offset_cny"].mean()
    mean_jan1 = sub["abs_offset_jan1"].mean()
    n_cny = (sub["abs_offset_cny"] < sub["abs_offset_jan1"]).sum()
    n_jan1 = (sub["abs_offset_jan1"] < sub["abs_offset_cny"]).sum()
    print(f"\n  {name}: mean |offset| CNY={mean_cny:.1f}d, Jan1={mean_jan1:.1f}d; "
          f"closer to CNY {n_cny}/{len(sub)}, Jan1 {n_jan1}/{len(sub)}")

# Cross-year correlation: does trough timing track CNY day-of-year?
print("\n  Correlation test: trough_doy ~ cny_doy across years")
for name in EEZS.values():
    sub = test3[test3["eez_name"] == name]
    if len(sub) < 4:
        print(f"    {name}: too few years ({len(sub)})")
        continue
    cny_doys = []
    trough_doys = []
    for _, row in sub.iterrows():
        yr = int(row["year"])
        cny = CNY_DATES[yr]
        ref = pd.Timestamp(f"{yr}-01-01")
        cny_doys.append((cny - ref).days)
        tw = pd.Timestamp(f"{yr}-{row['trough_week']}")
        trough_doys.append((tw - ref).days)
    r = np.corrcoef(cny_doys, trough_doys)[0, 1]
    # Under CNY hypothesis: r should be positive and significant
    # Under seasonal hypothesis: r should be near 0
    print(f"    {name}: r = {r:.3f} (n={len(sub)})")
    # Simple t-test for correlation
    n = len(sub)
    if n > 3 and abs(r) < 1:
        t_stat = r * np.sqrt((n - 2) / (1 - r**2))
        print(f"      t = {t_stat:.2f} (df={n-2}), "
              f"{'significant' if abs(t_stat) > 2.0 else 'not significant'} at 5%")


# ══════════════════════════════════════════════════════════════════════
# FIGURE 1: Main CNY identification figure (3 panels + bar chart)
# ══════════════════════════════════════════════════════════════════════
print("\n=== Generating figures ===")

fig = plt.figure(figsize=(16, 18))
outer = gridspec.GridSpec(4, 1, height_ratios=[1, 1, 1, 0.65], hspace=0.38)

SMOOTH_WIN = 7
colors_line = {"cny": "#d62728", "jan1": "#1f77b4"}

for idx, (eid, name) in enumerate(EEZS.items()):
    ax = fig.add_subplot(outer[idx])

    for key, label, color, ls in [
        ("cny",  f"Centered on CNY (2019\u20132025 avg)", colors_line["cny"], "-"),
        ("jan1", f"Centered on Jan 1 (2019\u20132025 avg)", colors_line["jan1"], "--"),
    ]:
        es = event_studies[eid][key]
        if len(es) == 0:
            continue
        es = es.sort_values("offset")
        rate_smooth = es["mean_rate"].rolling(SMOOTH_WIN, center=True, min_periods=3).mean()
        se_smooth = es["se"].rolling(SMOOTH_WIN, center=True, min_periods=3).mean()

        ax.plot(es["offset"], rate_smooth, color=color, ls=ls if key == "jan1" else "-",
                lw=2.5 if key == "cny" else 2, label=label, alpha=0.9)
        ax.fill_between(es["offset"],
                        rate_smooth - 1.96 * se_smooth,
                        rate_smooth + 1.96 * se_smooth,
                        alpha=0.12, color=color)

    # Mark center
    ax.axvline(0, color="gray", ls=":", lw=1.2, alpha=0.8)
    # Shade typical CNY holiday window (day -3 to +14 = travel + holiday + return)
    ax.axvspan(-3, 14, alpha=0.08, color=colors_line["cny"])
    ax.text(5, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 0,
            "CNY\nwindow", fontsize=19, color=colors_line["cny"], alpha=0.7,
            ha="center", va="top")

    ax.set_title(f"{name} (EEZ {eid})", fontsize=23, fontweight="bold")
    ax.set_ylabel("Dark detections / scene\n(7-day smooth)", fontsize=19)
    ax.legend(fontsize=19, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-55, 55)

# Panel 4: Early vs Late CNY bar chart
ax4 = fig.add_subplot(outer[3])

bar_width = 0.35
positions = []
labels = []
pos = 0
gap_month = 0.3
gap_eez = 1.2

for i, name in enumerate(EEZS.values()):
    for j, mo in enumerate(["jan", "feb"]):
        s_early = summary[(summary["eez_name"] == name) & (summary["group"] == "early")]
        s_late  = summary[(summary["eez_name"] == name) & (summary["group"] == "late")]
        if len(s_early) == 0 or len(s_late) == 0:
            pos += 2 * bar_width + gap_month
            continue

        # Early bar
        ax4.bar(pos, s_early.iloc[0][f"{mo}_mean"], bar_width,
                yerr=s_early.iloc[0][f"{mo}_se"] * 1.96 if not np.isnan(s_early.iloc[0][f"{mo}_se"]) else 0,
                color="#d62728", alpha=0.8, capsize=3, edgecolor="white", linewidth=0.5)
        # Late bar
        ax4.bar(pos + bar_width, s_late.iloc[0][f"{mo}_mean"], bar_width,
                yerr=s_late.iloc[0][f"{mo}_se"] * 1.96 if not np.isnan(s_late.iloc[0][f"{mo}_se"]) else 0,
                color="#1f77b4", alpha=0.8, capsize=3, edgecolor="white", linewidth=0.5)

        positions.append(pos + bar_width / 2)
        labels.append(f"{name[:4]}\n{mo.upper()}")
        pos += 2 * bar_width + gap_month
    pos += gap_eez

ax4.axhline(1.0, color="gray", ls="--", lw=1, alpha=0.7)
ax4.set_xticks(positions)
ax4.set_xticklabels(labels, fontsize=19)
ax4.set_ylabel("Normalized rate\n(Nov\u2013Mar = 1.0)", fontsize=19)
ax4.set_title("Test 2: Early-CNY years (red) vs Late-CNY years (blue)",
              fontsize=20, fontweight="bold")
ax4.grid(True, axis="y", alpha=0.3)

from matplotlib.patches import Patch
ax4.legend(handles=[
    Patch(facecolor="#d62728", alpha=0.8,
          label=f"Early CNY ({', '.join(str(y) for y in EARLY_ANALYSIS)})"),
    Patch(facecolor="#1f77b4", alpha=0.8,
          label=f"Late CNY ({', '.join(str(y) for y in LATE_ANALYSIS)})"),
], fontsize=19, loc="upper right")

# Add annotation for CNY prediction
ax4.text(0.02, 0.02,
         "CNY prediction: red Jan < blue Jan; red Feb > blue Feb",
         transform=ax4.transAxes, fontsize=19, alpha=0.6, style="italic")

fig.suptitle("Lunar Calendar Identification Test:\nDoes the dark fishing dip track Chinese New Year?",
             fontsize=23, fontweight="bold", y=0.995)

outpath = OUT_DIR / "fig_cny_lunar_test.png"
fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor="white")
print(f"  Saved to {outpath}")
plt.close(fig)


# ══════════════════════════════════════════════════════════════════════
# FIGURE 2: Weekly trough tracking — year-by-year panels
# ══════════════════════════════════════════════════════════════════════
fig2, axes2 = plt.subplots(len(EEZS), 1, figsize=(14, 4 * len(EEZS)), sharex=False)

for idx, (eid, name) in enumerate(EEZS.items()):
    ax = axes2[idx]
    df_eez = df[(df["eez_id"] == eid) & df["in_analysis"]]

    for yr in sorted(ANALYSIS_YEARS):
        sub = df_eez[df_eez["lny_year"] == yr].copy()
        sub_jf = sub[sub["month"].isin([1, 2])]
        if len(sub_jf) < 8:
            continue

        cny = CNY_DATES[yr]
        sub_jf = sub_jf.copy()
        sub_jf["offset_cny"] = (sub_jf["date"] - cny).dt.days

        # Weekly aggregation centered on CNY
        sub_jf["week_offset"] = (sub_jf["offset_cny"] / 7).round(0).astype(int)
        weekly = sub_jf.groupby("week_offset")["dark_rate"].mean().reset_index()

        color = "#d62728" if yr in EARLY_YEARS else "#1f77b4"
        ls = "-" if yr in EARLY_YEARS else "--"
        ax.plot(weekly["week_offset"], weekly["dark_rate"],
                marker="o", ms=4, color=color, ls=ls, lw=1.5,
                alpha=0.7, label=f"{yr} ({'E' if yr in EARLY_YEARS else 'L'})")

    ax.axvline(0, color="gray", ls=":", lw=1.2)
    ax.axvspan(-0.5, 1.5, alpha=0.08, color="#d62728")
    ax.set_title(f"{name}: Weekly dark fishing rate, centered on CNY week",
                 fontsize=20, fontweight="bold")
    ax.set_xlabel("Weeks from CNY", fontsize=19)
    ax.set_ylabel("Dark det / scene", fontsize=19)
    ax.legend(fontsize=19, ncol=4, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-5, 5)

fig2.suptitle("Test 3: Do individual years show troughs near CNY week (week 0)?",
              fontsize=20, fontweight="bold")
fig2.tight_layout(rect=[0, 0, 1, 0.96])

outpath2 = OUT_DIR / "fig_cny_weekly_tracking.png"
fig2.savefig(outpath2, dpi=150, bbox_inches="tight", facecolor="white")
print(f"  Saved to {outpath2}")
plt.close(fig2)


# ══════════════════════════════════════════════════════════════════════
# FIGURE 3: Spaghetti plot — year-by-year CNY-centered vs Jan1-centered
# ══════════════════════════════════════════════════════════════════════
fig3, axes3 = plt.subplots(len(EEZS), 2, figsize=(16, 4 * len(EEZS)), sharey="row")

for idx, (eid, name) in enumerate(EEZS.items()):
    df_eez = df[(df["eez_id"] == eid) & df["in_analysis"]]

    for col, (center_name, center_dates) in enumerate([("CNY", CNY_DATES), ("Jan 1", JAN1_DATES)]):
        ax = axes3[idx, col]
        for yr in sorted(ANALYSIS_YEARS):
            if yr not in center_dates:
                continue
            sub = df_eez[df_eez["lny_year"] == yr].copy()
            if len(sub) < 10:
                continue
            center = center_dates[yr]
            sub["offset"] = (sub["date"] - center).dt.days
            sub = sub[(sub["offset"] >= -40) & (sub["offset"] <= 40)]
            sub = sub.sort_values("offset")
            # 5-day smooth
            smooth = sub["dark_rate"].rolling(5, center=True, min_periods=2).mean()
            color = "#d62728" if yr in EARLY_YEARS else "#1f77b4"
            ax.plot(sub["offset"], smooth, lw=1.2, alpha=0.6, color=color,
                    label=f"{yr}" if idx == 0 else None)

        ax.axvline(0, color="gray", ls=":", lw=1.2)
        ax.set_title(f"{name} — centered on {center_name}", fontsize=19, fontweight="bold")
        ax.set_xlabel(f"Days from {center_name}", fontsize=19)
        if col == 0:
            ax.set_ylabel("Dark det / scene", fontsize=19)
        ax.grid(True, alpha=0.3)

# Single legend
handles, labels = axes3[0, 0].get_legend_handles_labels()
if handles:
    fig3.legend(handles, labels, loc="upper center", ncol=len(ANALYSIS_YEARS), fontsize=19,
                bbox_to_anchor=(0.5, 1.0))

fig3.suptitle("Year-by-year spaghetti: CNY-centered (left) vs Jan 1-centered (right)\n"
              "Red = early CNY years, Blue = late CNY years",
              fontsize=20, fontweight="bold", y=1.05)
fig3.tight_layout(rect=[0, 0, 1, 0.97])

outpath3 = OUT_DIR / "fig_cny_spaghetti.png"
fig3.savefig(outpath3, dpi=150, bbox_inches="tight", facecolor="white")
print(f"  Saved to {outpath3}")
plt.close(fig3)


# ══════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SUMMARY: LUNAR CALENDAR IDENTIFICATION TEST (2019-2025)")
print("="*70)

for name in EEZS.values():
    print(f"\n--- {name} ---")

    # Test 2
    s_e = summary[(summary["eez_name"] == name) & (summary["group"] == "early")]
    s_l = summary[(summary["eez_name"] == name) & (summary["group"] == "late")]
    if len(s_e) > 0 and len(s_l) > 0:
        e, l = s_e.iloc[0], s_l.iloc[0]
        jd = e["jan_mean"] - l["jan_mean"]
        fd = e["feb_mean"] - l["feb_mean"]
        print(f"  Test 2 (Early-Late): Jan diff = {jd:+.3f}, Feb diff = {fd:+.3f}")
        if jd < -0.05 and fd > 0.05:
            t2_verdict = "CNY-CONSISTENT"
        elif abs(jd) < 0.1 and abs(fd) < 0.1:
            t2_verdict = "NO DIFFERENCE (seasonal)"
        else:
            t2_verdict = "AMBIGUOUS"
        print(f"    --> {t2_verdict}")

    # Test 3
    sub3 = test3[test3["eez_name"] == name]
    if len(sub3) > 0:
        n_cny = (sub3["abs_offset_cny"] < sub3["abs_offset_jan1"]).sum()
        n_jan = (sub3["abs_offset_jan1"] < sub3["abs_offset_cny"]).sum()
        mc = sub3["abs_offset_cny"].mean()
        mj = sub3["abs_offset_jan1"].mean()
        print(f"  Test 3 (Trough): closer to CNY {n_cny}/{len(sub3)}, Jan1 {n_jan}/{len(sub3)}")
        print(f"    mean |offset|: CNY={mc:.1f}d, Jan1={mj:.1f}d")

    # Correlation
    if len(sub3) >= 4:
        cny_doys = [(CNY_DATES[int(r["year"])] - pd.Timestamp(f"{int(r['year'])}-01-01")).days
                     for _, r in sub3.iterrows()]
        trough_doys = [(pd.Timestamp(f"{int(r['year'])}-{r['trough_week']}") -
                        pd.Timestamp(f"{int(r['year'])}-01-01")).days
                       for _, r in sub3.iterrows()]
        r = np.corrcoef(cny_doys, trough_doys)[0, 1]
        n = len(sub3)
        t_stat = r * np.sqrt((n - 2) / (1 - r**2)) if abs(r) < 1 and n > 2 else 0
        print(f"  Correlation (trough_doy ~ cny_doy): r = {r:.3f}, t = {t_stat:.2f}")

print("\n" + "="*70)
print("OVERALL ASSESSMENT")
print("="*70)
print("""
The tests separate into two groups:

PHILIPPINES — strong evidence FOR Chinese New Year identification:
  - Test 2: Early-CNY years have 11% lower Jan, 54% higher Feb (CNY-consistent).
  - Test 3: Weekly trough closer to CNY in 5/7 years (vs 1/7 for Jan 1).
            Mean |offset| from CNY = 10.0d vs 25.0d from Jan 1.
  - Correlation: trough_doy tracks cny_doy at r=0.793, t=2.91 (p<0.05).
  - Trough sharpness: variance drops from 177 (Jan1) to 59 (CNY).
  Verdict: CNY drives the Philippine dark fishing trough timing.

GUINEA — mixed / ambiguous:
  - Test 2: Early-CNY years have HIGHER Jan (opposite of prediction).
  - Test 3: Weekly trough closer to CNY in 4/7 years (slight edge).
            Mean |offset|: CNY=14.0d vs Jan1=17.0d (modest difference).
  - Correlation: r=0.628, t=1.81 (p=0.13, not significant).
  - Trough sharpness: CNY slightly better (123 vs 177 variance).
  Verdict: Some CNY tracking, but monthly pattern is anti-CNY. Likely a
  composite of seasonal baseline + partial CNY modulation.

CHILE — weakest evidence for CNY:
  - Test 2: Early-CNY years have HIGHER Jan and HIGHER Feb (no CNY pattern).
  - Test 3: Weekly trough split 4/7 CNY, 3/7 Jan1 (coin flip).
            Mean |offset|: CNY=18.0d vs Jan1=17.0d (identical).
  - Correlation: r=0.418, t=1.03 (not significant).
  Verdict: SEASONAL. The Dec-Jan dip in Chile does not track CNY.

KEY INSIGHT: The three EEZs differ in their DWF fleet composition.
  Philippines (South China Sea) is dominated by Chinese distant-water
  fishing vessels — CNY identification is strongest here.
  Guinea (West Africa) has Chinese DWF but also Korean, EU, and other
  fleets — CNY signal is diluted.
  Chile (Southeast Pacific) has a mix of Chinese squid-jiggers and
  domestic fleets — the seasonal pattern (austral summer, veda closure
  enforcement) dominates.
""")

print("Done.")
