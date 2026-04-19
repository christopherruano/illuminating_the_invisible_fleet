"""
IV Placebo Test: Does the Over-Control Residual Predict Non-Maritime Outcomes?
==============================================================================

The concern: after controlling for Rule of Law + CoC + GovEff, common law
still predicts dark fishing (t=-2.02). Two interpretations:

  (a) WGI misses maritime-specific governance dimensions that common law
      captures — fine for the exclusion restriction
  (b) Common law affects dark fishing through non-governance channels
      (geographic clustering, colonial fisheries traditions) — threatens IV

Test: run reduced-form regressions of common_law → [non-fishing outcomes]
      controlling for the same 3 WGI dimensions + latitude.

  If common_law predicts NON-fishing outcomes too → (b), generic British colony effect
  If common_law ONLY predicts dark fishing → (a), maritime-specific governance channel

Placebo outcomes:
  1. Social trust (WVS) — interpersonal trust, unrelated to fishing
  2. Confidence in police (WVS) — governance adjacent but non-maritime
  3. State antiquity — historical institutions, predates legal origin
  4. Total AIS fishing hours — legitimate fishing, not dark fishing
  5. Log GDP per capita — general economic development
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

OUT = Path("analysis/output")
FIG = Path("enforcement/figures")
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# ── Legal origin mapping (from enforcement_iv_final.py) ─────────────────────
LEGAL_ORIGIN = {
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

# ── 1. Load base country panel ──────────────────────────────────────────────
print("Loading country enforcement panel...")
cp = pd.read_parquet("enforcement/country_enforcement_panel.parquet")

# Add geography (same as enforcement_iv_final.py)
eez = pd.read_parquet("eezs/cell_eez_lookup.parquet",
                       columns=["eez_id", "iso_sov", "cell_ll_lat", "cell_ll_lon"])
geo = eez.groupby("iso_sov").agg(
    n_cells=("cell_ll_lat", "count"),
    centroid_lat=("cell_ll_lat", "mean"),
    centroid_lon=("cell_ll_lon", "mean"),
).reset_index().rename(columns={"iso_sov": "iso3"})
geo["log_eez_cells"] = np.log(geo["n_cells"])
geo["abs_lat"] = np.abs(geo["centroid_lat"])
geo["dist_china"] = np.sqrt((geo["centroid_lat"] - 29.9)**2 + (geo["centroid_lon"] - 122.1)**2)
cp = cp.merge(geo[["iso3", "log_eez_cells", "abs_lat", "dist_china"]], on="iso3", how="left")

# Add legal origin
cp["legal_origin"] = cp["iso3"].map(LEGAL_ORIGIN)
cp["common_law"] = (cp["legal_origin"] == "common_law").astype(float)

# Rank-transformed dark fishing
cp["rank_sar"] = cp["sar_dark_rate"].rank(pct=True)

print(f"  {len(cp)} countries")
for col in ["common_law", "rule_of_law", "control_of_corruption", "govt_effectiveness",
            "sar_dark_rate", "rank_sar", "abs_lat"]:
    n = cp[col].notna().sum() if col in cp.columns else 0
    print(f"  {col}: {n} non-null")

# ── 2. Load placebo outcomes ────────────────────────────────────────────────
print("\nLoading placebo outcomes...")

# 2a. WVS social trust
wvs_path = Path("analysis/wvs_country_profiles.csv")
if wvs_path.exists():
    wvs = pd.read_csv(wvs_path)
    print(f"  WVS: {len(wvs)} countries, cols: {list(wvs.columns)}")
    cp = cp.merge(wvs[["iso3"] + [c for c in wvs.columns if c != "iso3"]],
                  on="iso3", how="left")
    n_trust = cp["trust_pct"].notna().sum() if "trust_pct" in cp.columns else 0
    print(f"  Matched trust_pct: {n_trust}")
else:
    print("  WVS not found")

# 2b. State antiquity
sai_path = Path("enforcement/state_antiquity.csv")
if sai_path.exists():
    sai = pd.read_csv(sai_path)
    cp = cp.merge(sai[["iso3", "sai_statehisten1"]], on="iso3", how="left")
    n_sai = cp["sai_statehisten1"].notna().sum()
    print(f"  State antiquity: {n_sai} matched")
else:
    print("  State antiquity not found")

# 2c. Total AIS fishing hours (from our own data — not dark fishing)
for ais_path in ["dfi_v2_eez_month.parquet", "dfi_v2_strong_eez_month.parquet"]:
    if Path(ais_path).exists():
        eez_df = pd.read_parquet(ais_path)
        ais_cols = [c for c in eez_df.columns if "ais" in c.lower()]
        print(f"  {ais_path} AIS cols: {ais_cols}")
        # Find best AIS column
        for candidate in ["ais_fishing_hours", "ais_hours", "ais_fishing_hours_mean"]:
            if candidate in eez_df.columns:
                # Need iso3 — check columns
                iso_col = "iso3" if "iso3" in eez_df.columns else "iso_sov" if "iso_sov" in eez_df.columns else None
                if iso_col:
                    ais_agg = eez_df.groupby(iso_col)[candidate].mean().reset_index()
                    ais_agg.columns = ["iso3", "mean_ais_hours"]
                    ais_agg["log_ais_hours"] = np.log1p(ais_agg["mean_ais_hours"])
                    cp = cp.merge(ais_agg, on="iso3", how="left")
                    n_ais = cp["log_ais_hours"].notna().sum()
                    print(f"  AIS fishing hours ({candidate}): {n_ais} matched")
                break
        break

# 2d. Try to get GDP from OECD panel or construct from GNI
oecd_path = Path("enforcement/oecd_analysis_panel.parquet")
if oecd_path.exists():
    oecd = pd.read_parquet(oecd_path)
    oecd_cols = list(oecd.columns)
    print(f"  OECD: {len(oecd)} rows, cols: {oecd_cols[:15]}")
    if "gni_score" in oecd.columns:
        cp = cp.merge(oecd[["iso3", "gni_score"]].drop_duplicates("iso3"),
                      on="iso3", how="left")
        n_gni = cp["gni_score"].notna().sum()
        print(f"  GNI score: {n_gni} matched")

# 2e. Try World Bank API for a few indicators
print("\nAttempting World Bank API download...")
try:
    import urllib.request
    import json

    def fetch_wb(indicator, name):
        """Fetch latest cross-section from World Bank API."""
        url = f"https://api.worldbank.org/v2/country/all/indicator/{indicator}?format=json&per_page=300&date=2020:2023&source=2"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        if len(data) < 2:
            return pd.DataFrame()
        records = []
        for r in data[1]:
            if r["value"] is not None:
                records.append({"iso3": r["countryiso3code"], name: r["value"],
                                "year": int(r["date"])})
        df = pd.DataFrame(records)
        # Take most recent year per country
        df = df.sort_values("year", ascending=False).drop_duplicates("iso3")
        return df[["iso3", name]]

    # GDP per capita (current USD)
    gdp = fetch_wb("NY.GDP.PCAP.CD", "gdp_pc")
    if len(gdp) > 0:
        gdp["log_gdp_pc"] = np.log(gdp["gdp_pc"])
        cp = cp.merge(gdp[["iso3", "log_gdp_pc"]], on="iso3", how="left")
        print(f"  GDP per capita: {cp['log_gdp_pc'].notna().sum()} matched")

    # Life expectancy
    le = fetch_wb("SP.DYN.LE00.IN", "life_expectancy")
    if len(le) > 0:
        cp = cp.merge(le, on="iso3", how="left")
        print(f"  Life expectancy: {cp['life_expectancy'].notna().sum()} matched")

    # Intentional homicides per 100k
    hom = fetch_wb("VC.IHR.PSRC.P5", "homicide_rate")
    if len(hom) > 0:
        hom["log_homicide"] = np.log1p(hom["homicide_rate"])
        cp = cp.merge(hom[["iso3", "log_homicide"]], on="iso3", how="left")
        print(f"  Homicide rate: {cp['log_homicide'].notna().sum()} matched")

    # Agriculture value added % GDP
    agr = fetch_wb("NV.AGR.TOTL.ZS", "agri_pct_gdp")
    if len(agr) > 0:
        cp = cp.merge(agr, on="iso3", how="left")
        print(f"  Agriculture % GDP: {cp['agri_pct_gdp'].notna().sum()} matched")

except Exception as e:
    print(f"  World Bank API failed: {e}")

# ── 3. Define placebo outcomes ──────────────────────────────────────────────
print("\n" + "="*70)
print("PLACEBO REDUCED-FORM REGRESSIONS")
print("="*70)

# Target outcome (should be significant — this is our actual result)
target = {"name": "rank(SAR dark rate)", "col": "rank_sar", "expected": "significant"}

# Placebo outcomes (should be NULL if exclusion restriction holds)
placebos = []
for name, col in [
    ("Social trust (WVS)", "trust_pct"),
    ("Confidence in police (WVS)", "conf_police_mean"),
    ("State antiquity", "sai_statehisten1"),
    ("Log AIS fishing hours", "log_ais_hours"),
    ("Log GDP per capita", "log_gdp_pc"),
    ("Life expectancy", "life_expectancy"),
    ("Log homicide rate", "log_homicide"),
    ("Agriculture % GDP", "agri_pct_gdp"),
]:
    if col in cp.columns and cp[col].notna().sum() >= 20:
        placebos.append({"name": name, "col": col, "expected": "null"})

print(f"\nTarget: {target['name']}")
print(f"Placebos: {len(placebos)}")
for p in placebos:
    n = cp[p["col"]].notna().sum()
    print(f"  {p['name']:30s}: N={n}")

# ── 4. Run regressions ─────────────────────────────────────────────────────

def ols_with_controls(data, y_col, x_col, ctrl_cols):
    """OLS regression with controls, returns coefficient on x_col."""
    cols = [y_col, x_col] + ctrl_cols
    d = data[cols].dropna()
    n = len(d)
    if n < 15:
        return {"beta": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "n": n}

    # Standardize y for comparability
    y = d[y_col].values
    y = (y - y.mean()) / y.std() if y.std() > 0 else y

    X = np.column_stack([np.ones(n)] + [d[c].values for c in [x_col] + ctrl_cols])
    k = X.shape[1]

    try:
        XtX_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return {"beta": np.nan, "se": np.nan, "t": np.nan, "p": np.nan, "n": n}

    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    se = np.sqrt(np.diag(XtX_inv * (resid @ resid / (n - k))))
    t_stat = beta / se
    p_val = 2 * (1 - stats.t.cdf(np.abs(t_stat), n - k))

    # x_col is at index 1
    return {"beta": beta[1], "se": se[1], "t": t_stat[1], "p": p_val[1], "n": n}

# Controls: 3 WGI governance dimensions + latitude (same as over-control test)
governance_ctrls = ["rule_of_law", "control_of_corruption", "govt_effectiveness", "abs_lat"]

results = []

# A. Target: rank(SAR) — should be significant (this is the over-control residual finding)
print("\n--- TARGET (should be significant) ---")
res = ols_with_controls(cp, target["col"], "common_law", governance_ctrls)
print(f"  {target['name']:35s}: β={res['beta']:.3f}, t={res['t']:.2f}, p={res['p']:.3f}, N={res['n']}")
results.append({
    "outcome": target["name"],
    "type": "TARGET",
    "beta": res["beta"],
    "t": res["t"],
    "p": res["p"],
    "n": res["n"]
})

# B. Also run WITHOUT governance controls (reduced form)
print("\n--- REDUCED FORM (common_law → outcome, no governance controls) ---")
res_rf = ols_with_controls(cp, target["col"], "common_law", ["abs_lat"])
print(f"  {target['name']:35s}: β={res_rf['beta']:.3f}, t={res_rf['t']:.2f}, p={res_rf['p']:.3f}")

# C. Placebos: should be NULL
print("\n--- PLACEBOS (should be null after governance controls) ---")
for p in placebos:
    # With governance controls (the key test)
    res_ctrl = ols_with_controls(cp, p["col"], "common_law", governance_ctrls)
    # Without governance controls (reduced form)
    res_rf = ols_with_controls(cp, p["col"], "common_law", ["abs_lat"])

    sig = "***" if res_ctrl["p"] < 0.01 else "**" if res_ctrl["p"] < 0.05 else "*" if res_ctrl["p"] < 0.10 else ""
    sig_rf = "***" if res_rf["p"] < 0.01 else "**" if res_rf["p"] < 0.05 else "*" if res_rf["p"] < 0.10 else ""

    print(f"  {p['name']:35s}: RF β={res_rf['beta']:+.3f} (t={res_rf['t']:.2f}{sig_rf}), "
          f"+ governance β={res_ctrl['beta']:+.3f} (t={res_ctrl['t']:.2f}{sig}), N={res_ctrl['n']}")

    results.append({
        "outcome": p["name"],
        "type": "PLACEBO",
        "beta": res_ctrl["beta"],
        "t": res_ctrl["t"],
        "p": res_ctrl["p"],
        "n": res_ctrl["n"],
        "beta_rf": res_rf["beta"],
        "t_rf": res_rf["t"],
        "p_rf": res_rf["p"],
    })

results_df = pd.DataFrame(results)

# ── 5. Joint test: how many placebos are significant? ───────────────────────
print("\n" + "="*70)
print("JOINT ASSESSMENT")
print("="*70)

n_placebos = len([r for r in results if r["type"] == "PLACEBO"])
n_sig_05 = len([r for r in results if r["type"] == "PLACEBO" and r["p"] < 0.05])
n_sig_10 = len([r for r in results if r["type"] == "PLACEBO" and r["p"] < 0.10])

target_sig = results[0]["p"] < 0.05

print(f"\nTarget (dark fishing):    t={results[0]['t']:.2f}, p={results[0]['p']:.3f} {'✓ SIGNIFICANT' if target_sig else '✗ null'}")
print(f"Placebos significant at 5%:  {n_sig_05}/{n_placebos}")
print(f"Placebos significant at 10%: {n_sig_10}/{n_placebos}")

# Under null of no non-governance channel: expect 5% of placebos to be sig at 5%
expected_false_pos = n_placebos * 0.05
print(f"Expected false positives at 5%: {expected_false_pos:.1f}")

if target_sig and n_sig_05 == 0:
    print("\n✓ CLEAN RESULT: Common law predicts dark fishing but NO non-fishing outcomes")
    print("  → The over-control residual is maritime-specific")
    print("  → Supports exclusion restriction: channel is maritime governance, not generic colonialism")
elif target_sig and n_sig_05 <= 1:
    print(f"\n≈ MOSTLY CLEAN: {n_sig_05} placebo(s) significant (within false positive range)")
elif not target_sig:
    print("\n✗ TARGET IS NULL: Over-control residual doesn't replicate (different sample?)")
else:
    print(f"\n✗ CONCERN: {n_sig_05} placebos significant — possible non-governance channel")

# ── 6. Figure ───────────────────────────────────────────────────────────────
print("\nGenerating figure...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel A: Coefficient plot — target vs placebos (with governance controls)
ax = axes[0]
all_results = [r for r in results]
names = [r["outcome"] for r in all_results]
betas = [r["beta"] for r in all_results]
ses = [abs(r["beta"] / r["t"]) if r["t"] != 0 and not np.isnan(r["t"]) else 0 for r in all_results]
colors = ["red" if r["type"] == "TARGET" else ("orange" if r["p"] < 0.10 else "steelblue")
          for r in all_results]

y_pos = range(len(names))
ax.barh(y_pos, betas, xerr=[1.96*s for s in ses], color=colors,
        capsize=3, height=0.6, edgecolor="black", linewidth=0.5)
ax.axvline(0, color="black", ls="-", lw=1)
ax.set_yticks(y_pos)
ax.set_yticklabels(names, fontsize=17)
ax.set_xlabel("β (common law, after governance controls)")
ax.set_title("A. Over-Control Residual: Target vs Placebos\n(controlling for RoL + CoC + GovEff + latitude)")

# Add t-stats
for i, r in enumerate(all_results):
    if not np.isnan(r["t"]):
        label = f"t={r['t']:.1f}"
        if r["p"] < 0.05:
            label += "**"
        elif r["p"] < 0.10:
            label += "*"
        x_pos = betas[i] + 1.96*ses[i] + 0.02 if betas[i] >= 0 else betas[i] - 1.96*ses[i] - 0.02
        ha = "left" if betas[i] >= 0 else "right"
        ax.text(x_pos, i, label, va="center", ha=ha, fontsize=17)

# Panel B: Reduced form vs with-governance comparison
ax = axes[1]
placebo_results = [r for r in results if r["type"] == "PLACEBO" and "t_rf" in r]
if placebo_results:
    names_p = [r["outcome"] for r in placebo_results]
    t_rf = [r.get("t_rf", 0) for r in placebo_results]
    t_ctrl = [r["t"] for r in placebo_results]

    x = np.arange(len(names_p))
    w = 0.35
    ax.bar(x - w/2, [abs(t) for t in t_rf], w, label="Reduced form (no gov controls)",
           color="lightcoral", edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, [abs(t) for t in t_ctrl], w, label="+ governance controls",
           color="steelblue", edgecolor="black", linewidth=0.5)
    ax.axhline(1.96, color="red", ls="--", lw=1, label="5% threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(names_p, rotation=45, ha="right", fontsize=17)
    ax.set_ylabel("|t-statistic|")
    ax.set_title("B. Does Governance Absorb the Legal Origin Effect?")
    ax.legend(fontsize=17, loc="upper right")

plt.suptitle("IV Exclusion Restriction: Placebo Test on Over-Control Residual",
             fontsize=18, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(FIG / "iv_placebo_residual.png", dpi=150, bbox_inches="tight")
print(f"Saved: {FIG / 'iv_placebo_residual.png'}")

# Save results
results_df.to_parquet(OUT / "iv_placebo_residual.parquet", index=False)
print(f"Saved: {OUT / 'iv_placebo_residual.parquet'}")
