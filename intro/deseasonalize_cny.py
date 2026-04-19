"""
Deseasonalized CNY regression: does the Chinese New Year dip in dark fishing
survive after controlling for month-of-year fixed effects?

Two specifications:
  A. Binary dummy (is_cny = 1 if month overlaps CNY 28-day window)
     → reproduces cny_sensitivity_scores.parquet reference values
  B. Continuous exposure (fraction of month's days in CNY window)
     → refined version with proper dosage

For each spec, compare:
  1. Raw OLS: sar_rate ~ cny_indicator (no month FE)
  2. Deseasonalized: (sar_rate - EEZ×month mean) ~ cny_indicator

Key question: Guinea's -32.7% (p=0.057) — seasonal artifact or real?
Mauritania's +69.2% (p=0.002) — fleet substitution or Q1 seasonality?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import date, timedelta
import statsmodels.api as sm

PROJECT_ROOT = Path("/Users/chrisruano/Research/Thesis_redux")
OUT_DIR = PROJECT_ROOT / "intro"
OUT_DIR.mkdir(exist_ok=True)

# ── Chinese New Year dates ────────────────────────────────────────────
CNY_DATES = {
    2017: date(2017, 1, 28),
    2018: date(2018, 2, 16),
    2019: date(2019, 2, 5),
    2020: date(2020, 1, 25),
    2021: date(2021, 2, 12),
    2022: date(2022, 2, 1),
    2023: date(2023, 1, 22),
    2024: date(2024, 2, 10),
    2025: date(2025, 1, 29),
}

CNY_WINDOW_BEFORE = 21
CNY_WINDOW_AFTER = 7  # [CNY-21, CNY+7) = 28 days


def compute_cny_overlap(year, month):
    """Days of overlap between (year, month) and any CNY 28-day window."""
    month_start = date(year, month, 1)
    if month == 12:
        month_end = date(year + 1, 1, 1)
    else:
        month_end = date(year, month + 1, 1)

    overlap = 0
    for cny_date in CNY_DATES.values():
        window_start = cny_date - timedelta(days=CNY_WINDOW_BEFORE)
        window_end = cny_date + timedelta(days=CNY_WINDOW_AFTER)
        ov_start = max(month_start, window_start)
        ov_end = min(month_end, window_end)
        if ov_start < ov_end:
            overlap += (ov_end - ov_start).days
    return overlap


def run_eez_regression(df_eez, dep_col, x_col, raw_mean):
    """OLS: dep_col ~ x_col for a single EEZ.
    raw_mean: mean of the *raw* dep variable for computing dip%.
    """
    mask = df_eez[x_col] > 0
    if mask.sum() < 3 or len(df_eez) < 12:
        return None

    y = df_eez[dep_col].values
    X = sm.add_constant(df_eez[x_col].values)

    try:
        res = sm.OLS(y, X).fit()
    except Exception:
        return None

    beta = res.params[1]
    # For binary dummy: dip_pct = beta / raw_mean * 100
    # For continuous: dip_pct = beta * mean_exposure_when_exposed / raw_mean * 100
    mean_exp = df_eez.loc[mask, x_col].mean()
    dip_pct = (beta * mean_exp / raw_mean * 100) if raw_mean != 0 else np.nan

    return {
        "beta": beta,
        "t_stat": res.tvalues[1],
        "p_val": res.pvalues[1],
        "dip_pct": dip_pct,
        "n_obs": len(df_eez),
        "r2": res.rsquared,
    }


# ── Load data ─────────────────────────────────────────────────────────
print("Loading dfi_eez_month.parquet ...")
dfi = pd.read_parquet(PROJECT_ROOT / "dfi_eez_month.parquet")
dfi = dfi[dfi["min_dist"] == 0].copy()
print(f"  {len(dfi)} rows, {dfi['eez_id'].nunique()} EEZs")

# ── Compute CNY variables ─────────────────────────────────────────────
print("Computing CNY exposure ...")
overlap_days = dfi.apply(
    lambda r: compute_cny_overlap(int(r["year"]), int(r["month"])), axis=1
)
n_days_in_month = dfi.apply(
    lambda r: (date(int(r["year"]) + (1 if r["month"] == 12 else 0),
                    (int(r["month"]) % 12) + 1, 1) -
               date(int(r["year"]), int(r["month"]), 1)).days, axis=1
)

dfi["cny_overlap_days"] = overlap_days
dfi["cny_exposure"] = overlap_days / n_days_in_month  # continuous [0,1]
dfi["is_cny"] = (overlap_days > 0).astype(float)      # binary dummy

n_exposed = (dfi["is_cny"] > 0).sum()
print(f"  {n_exposed} month-rows with CNY overlap")
print(f"  Months: {sorted(dfi.loc[dfi['is_cny'] > 0, 'month'].unique())}")
print(f"  Mean exposure (when >0): {dfi.loc[dfi['is_cny']>0, 'cny_exposure'].mean():.3f}")
print(f"  Mean overlap days (when >0): {dfi.loc[dfi['is_cny']>0, 'cny_overlap_days'].mean():.1f}")

# ── Deseasonalize ─────────────────────────────────────────────────────
print("Deseasonalizing (EEZ x month fixed effects) ...")
dfi["sar_rate_deseas"] = dfi.groupby(["eez_id", "month"])["sar_rate"].transform(
    lambda x: x - x.mean()
)

# ── Run regressions ───────────────────────────────────────────────────
print("\nRunning per-EEZ regressions (binary dummy + continuous exposure) ...")
results = []
for eez_id, g in dfi.groupby("eez_id"):
    raw_mean = g["sar_rate"].mean()

    # Spec A: binary dummy, raw
    raw_bin = run_eez_regression(g, "sar_rate", "is_cny", raw_mean)
    # Spec A: binary dummy, deseasonalized
    deseas_bin = run_eez_regression(g, "sar_rate_deseas", "is_cny", raw_mean)
    # Spec B: continuous exposure, raw
    raw_cont = run_eez_regression(g, "sar_rate", "cny_exposure", raw_mean)
    # Spec B: continuous exposure, deseasonalized
    deseas_cont = run_eez_regression(g, "sar_rate_deseas", "cny_exposure", raw_mean)

    if raw_bin is None:
        continue

    row = {"eez_id": eez_id, "raw_sar_mean": raw_mean}
    for prefix, res in [("raw_bin", raw_bin), ("deseas_bin", deseas_bin),
                         ("raw_cont", raw_cont), ("deseas_cont", deseas_cont)]:
        if res is not None:
            for k, v in res.items():
                row[f"{prefix}_{k}"] = v
    results.append(row)

res_df = pd.DataFrame(results)
print(f"  {len(res_df)} EEZs with valid regressions")

# Merge EEZ names
cny_ref = pd.read_parquet(PROJECT_ROOT / "analysis" / "output" / "cny_sensitivity_scores.parquet")
res_df = res_df.merge(cny_ref[["eez_id", "eez_name", "region"]], on="eez_id", how="left")

# ── Verification: reproduce known values ──────────────────────────────
print("\n=== Verification: binary dummy vs reference ===")
for eid, name in [(8472, "Guinea"), (8369, "Mauritania")]:
    ref_row = cny_ref[cny_ref["eez_id"] == eid]
    our_row = res_df[res_df["eez_id"] == eid]
    if len(ref_row) and len(our_row):
        ref_dip = ref_row.iloc[0]["cny_dip_pct"]
        ref_t = ref_row.iloc[0]["t_stat"]
        our_dip = our_row.iloc[0]["raw_bin_dip_pct"]
        our_t = our_row.iloc[0]["raw_bin_t_stat"]
        print(f"  {name}: ref dip={ref_dip:.1f}% t={ref_t:.2f} | "
              f"ours dip={our_dip:.1f}% t={our_t:.2f}")

# ── Key comparisons ───────────────────────────────────────────────────
print("\n" + "=" * 90)
print("BINARY DUMMY SPECIFICATION (matches reference)")
print("=" * 90)
print(f"{'EEZ':<15} {'Raw dip%':>10} {'Raw t':>8} {'Raw p':>8} "
      f"{'Deseas dip%':>12} {'Deseas t':>9} {'Deseas p':>9}")
print("-" * 75)
for eid, name in [(8472, "Guinea"), (8369, "Mauritania")]:
    row = res_df[res_df["eez_id"] == eid]
    if len(row):
        r = row.iloc[0]
        print(f"{name:<15} {r['raw_bin_dip_pct']:>10.1f} {r['raw_bin_t_stat']:>8.2f} "
              f"{r['raw_bin_p_val']:>8.4f} "
              f"{r.get('deseas_bin_dip_pct', np.nan):>12.1f} "
              f"{r.get('deseas_bin_t_stat', np.nan):>9.2f} "
              f"{r.get('deseas_bin_p_val', np.nan):>9.4f}")

print(f"\n{'CONTINUOUS EXPOSURE SPECIFICATION':}")
print("-" * 75)
for eid, name in [(8472, "Guinea"), (8369, "Mauritania")]:
    row = res_df[res_df["eez_id"] == eid]
    if len(row):
        r = row.iloc[0]
        print(f"{name:<15} {r['raw_cont_dip_pct']:>10.1f} {r['raw_cont_t_stat']:>8.2f} "
              f"{r['raw_cont_p_val']:>8.4f} "
              f"{r.get('deseas_cont_dip_pct', np.nan):>12.1f} "
              f"{r.get('deseas_cont_t_stat', np.nan):>9.2f} "
              f"{r.get('deseas_cont_p_val', np.nan):>9.4f}")

# ── Top EEZs by |raw t| — binary dummy ───────────────────────────────
print("\n=== Top 15 EEZs by |raw t| (binary dummy) — raw vs deseasonalized ===")
res_df["abs_raw_t"] = res_df["raw_bin_t_stat"].abs()
top = res_df.nlargest(15, "abs_raw_t")
print(f"{'EEZ':<40} {'Raw dip%':>9} {'Raw t':>7} {'D.dip%':>8} {'D.t':>7} {'Survives':>9}")
print("-" * 85)
for _, r in top.iterrows():
    name = str(r.get("eez_name", r["eez_id"]))[:38]
    raw_sig = abs(r["raw_bin_t_stat"]) > 1.96
    dt = r.get("deseas_bin_t_stat", 0)
    deseas_sig = abs(dt) > 1.96 if not np.isnan(dt) else False
    survives = "YES" if (raw_sig and deseas_sig and
                         np.sign(r["raw_bin_t_stat"]) == np.sign(dt)) else "no"
    print(f"{name:<40} {r['raw_bin_dip_pct']:>9.1f} {r['raw_bin_t_stat']:>7.2f} "
          f"{r.get('deseas_bin_dip_pct', np.nan):>8.1f} {dt:>7.2f} "
          f"{survives:>9}")

# ── Summary ───────────────────────────────────────────────────────────
for spec, prefix in [("Binary dummy", "bin"), ("Continuous exposure", "cont")]:
    raw_col = f"raw_{prefix}_p_val"
    des_col = f"deseas_{prefix}_p_val"
    raw_t_col = f"raw_{prefix}_t_stat"
    des_t_col = f"deseas_{prefix}_t_stat"

    n_raw = (res_df[raw_col] < 0.05).sum()
    n_des = (res_df[des_col].fillna(1) < 0.05).sum()
    both = res_df[(res_df[raw_col] < 0.05) & (res_df[des_col].fillna(1) < 0.05)]
    n_both = (np.sign(both[raw_t_col]) == np.sign(both[des_t_col])).sum()
    print(f"\n{spec}: raw sig={n_raw}, deseas sig={n_des}, both (same sign)={n_both}")

# ── Save ──────────────────────────────────────────────────────────────
out_path = OUT_DIR / "cny_deseasonalized_comparison.parquet"
res_df.drop(columns=["abs_raw_t"], errors="ignore").to_parquet(out_path, index=False)
print(f"\nSaved {out_path}")


# ══════════════════════════════════════════════════════════════════════
# FIGURE: 4-panel comparison
# ══════════════════════════════════════════════════════════════════════
print("\nGenerating figure ...")

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

C_GUINEA = "#D62728"
C_MAURITANIA = "#1F77B4"
C_OTHER = "#AAAAAA"

# ── Panel A: Guinea seasonal profile ──────────────────────────────────
ax = axes[0, 0]
g_guinea = dfi[dfi["eez_id"] == 8472]
monthly_mean = g_guinea.groupby("month")["sar_rate"].mean()
bars = ax.bar(monthly_mean.index, monthly_mean.values, color=C_GUINEA, alpha=0.7, edgecolor="white")
for m in [1, 2]:
    bars[m - 1].set_edgecolor("black")
    bars[m - 1].set_linewidth(2)
ax.set_xlabel("Month")
ax.set_ylabel("SAR dark detection rate")
ax.set_title("A. Guinea — seasonal profile", fontsize=18, fontweight="bold")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
ax.annotate("CNY window\n(Jan-Feb)", xy=(1.5, monthly_mean.loc[[1, 2]].mean()),
            xytext=(4, monthly_mean.max() * 0.9),
            arrowprops=dict(arrowstyle="->", color="black"), fontsize=17, ha="center")

# ── Panel B: Mauritania seasonal profile ──────────────────────────────
ax = axes[0, 1]
g_maur = dfi[dfi["eez_id"] == 8369]
monthly_mean_m = g_maur.groupby("month")["sar_rate"].mean()
bars = ax.bar(monthly_mean_m.index, monthly_mean_m.values, color=C_MAURITANIA, alpha=0.7, edgecolor="white")
for m in [1, 2]:
    bars[m - 1].set_edgecolor("black")
    bars[m - 1].set_linewidth(2)
ax.set_xlabel("Month")
ax.set_ylabel("SAR dark detection rate")
ax.set_title("B. Mauritania — seasonal profile", fontsize=18, fontweight="bold")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
ax.annotate("CNY window\n(Jan-Feb)", xy=(1.5, monthly_mean_m.loc[[1, 2]].mean()),
            xytext=(4, monthly_mean_m.max() * 0.9),
            arrowprops=dict(arrowstyle="->", color="black"), fontsize=17, ha="center")

# ── Panel C: Scatter raw vs deseasonalized t-stat (binary dummy) ─────
ax = axes[1, 0]
valid = res_df.dropna(subset=["deseas_bin_t_stat"])
ax.scatter(valid["raw_bin_t_stat"], valid["deseas_bin_t_stat"],
           c=C_OTHER, s=20, alpha=0.5, edgecolors="none", label="Other EEZs")
for eid, name, color, marker in [(8472, "Guinea", C_GUINEA, "D"),
                                  (8369, "Mauritania", C_MAURITANIA, "s")]:
    row = valid[valid["eez_id"] == eid]
    if len(row):
        ax.scatter(row["raw_bin_t_stat"], row["deseas_bin_t_stat"],
                   c=color, s=120, marker=marker, edgecolors="black",
                   linewidth=1.5, zorder=5, label=name)

ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
ax.axvline(0, color="gray", linewidth=0.5, linestyle="--")
ax.axhline(-1.96, color="red", linewidth=0.5, linestyle=":", alpha=0.5)
ax.axhline(1.96, color="red", linewidth=0.5, linestyle=":", alpha=0.5)
ax.axvline(-1.96, color="red", linewidth=0.5, linestyle=":", alpha=0.5)
ax.axvline(1.96, color="red", linewidth=0.5, linestyle=":", alpha=0.5)
lim = max(abs(valid["raw_bin_t_stat"]).max(), abs(valid["deseas_bin_t_stat"]).max()) + 0.5
ax.plot([-lim, lim], [-lim, lim], color="gray", linewidth=0.5, alpha=0.5)
ax.set_xlabel("Raw t-statistic (no month FE)")
ax.set_ylabel("Deseasonalized t-statistic (month FE)")
ax.set_title("C. CNY effect: raw vs deseasonalized", fontsize=18, fontweight="bold")
ax.legend(loc="upper left", fontsize=17)

# ── Panel D: Bar chart Guinea/Mauritania raw vs deseasonalized ────────
ax = axes[1, 1]
guinea_r = res_df[res_df["eez_id"] == 8472]
maur_r = res_df[res_df["eez_id"] == 8369]

if len(guinea_r) and len(maur_r):
    gr = guinea_r.iloc[0]
    mr = maur_r.iloc[0]
    x = np.arange(2)
    width = 0.35

    raw_vals = [gr["raw_bin_dip_pct"], mr["raw_bin_dip_pct"]]
    des_vals = [gr.get("deseas_bin_dip_pct", 0), mr.get("deseas_bin_dip_pct", 0)]

    ax.bar(x - width/2, raw_vals, width, label="Raw (no month FE)",
           color=[C_GUINEA, C_MAURITANIA], alpha=0.7, edgecolor="white")
    ax.bar(x + width/2, des_vals, width, label="Deseasonalized (month FE)",
           color=[C_GUINEA, C_MAURITANIA], alpha=0.35, edgecolor="black", linewidth=1)

    # Significance stars
    for i, (rp, dp) in enumerate([(gr["raw_bin_p_val"], gr.get("deseas_bin_p_val", 1)),
                                   (mr["raw_bin_p_val"], mr.get("deseas_bin_p_val", 1))]):
        for j, (p, val) in enumerate([(rp, raw_vals[i]), (dp, des_vals[i])]):
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            offset = x[i] + (-width/2 if j == 0 else width/2)
            ax.text(offset, val + (2 if val > 0 else -3), star,
                    ha="center", va="bottom" if val > 0 else "top",
                    fontsize=17 if star == "n.s." else 11, fontweight="bold")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("CNY dip (% of mean SAR rate)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Guinea", "Mauritania"])
    ax.set_title("D. CNY dip: raw vs deseasonalized", fontsize=18, fontweight="bold")
    ax.legend(loc="best", fontsize=17)

plt.tight_layout()
fig_path = OUT_DIR / "fig_cny_deseasonalized.png"
plt.savefig(fig_path, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved {fig_path}")

print("\nDone.")
