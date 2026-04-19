"""
El Niño × Displacement Natural Experiment
==========================================
Tests whether exogenous productivity shocks (ENSO-driven CHL anomalies)
modulate displacement severity.

Identification: El Niño shifts CHL spatial patterns for oceanographic reasons,
exogenous to fishing behavior. If displacement is worse when local productivity
is unusually low (negative CHL anomaly), fishermen are tracking CURRENT
productivity, not just spatial habit.

Key regressions:
  ΔAIS_{t+k} = β₁·surge_t + β₂·CHL_anom_t + β₃·surge_t × CHL_anom_t
               + cell FE + year-month FE + ε

  β₃ > 0 → positive CHL anomaly BUFFERS displacement (more local productivity
           = fishermen have nearby alternatives, recover faster)
  β₃ < 0 → positive CHL anomaly AMPLIFIES displacement (productive cells
           attract more dark fishing, intensifying the surge)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

OUT = Path("analysis/output")
FIG = Path("figures")
OUT.mkdir(exist_ok=True)

# ── 1. Load displacement panel ──────────────────────────────────────────────
print("Loading displacement panel...")
df = pd.read_parquet("cell_ais_dfi_merged.parquet")
print(f"  {len(df):,} rows, {df['i_lat'].nunique() * df['i_lon'].nunique()} potential cells")

# Need: i_lat, i_lon, year, month, surge (and lags), d_ais_z (change in AIS)
# Compute d_ais_z if not present
if "d_ais_z" not in df.columns:
    df = df.sort_values(["i_lat", "i_lon", "year", "month"])
    df["d_ais_z"] = df.groupby(["i_lat", "i_lon"])["ais_z"].diff()

print(f"  Columns: {list(df.columns)}")

# ── 2. Load CHL and compute within-cell anomalies ──────────────────────────
print("\nComputing CHL anomalies (within-cell, deseasonalized)...")

# Only load CHL for cells in displacement panel (memory efficient)
panel_cells = df[["i_lat", "i_lon"]].drop_duplicates()
# Create fast lookup key
panel_cells["_keep"] = True
print(f"  Panel has {len(panel_cells):,} unique cells")

chl_files = sorted(Path("chl_monthly_grid").glob("*.parquet"))
chl_chunks = []
for f in chl_files:
    c = pd.read_parquet(f, columns=["i_lat", "i_lon", "year", "month", "chl_mean"])
    c = c.dropna(subset=["chl_mean"])
    # Merge-based filter: only keep panel cells
    c = c.merge(panel_cells[["i_lat", "i_lon", "_keep"]], on=["i_lat", "i_lon"], how="inner")
    c = c.drop(columns=["_keep"])
    chl_chunks.append(c)
    del c

chl = pd.concat(chl_chunks, ignore_index=True)
del chl_chunks
print(f"  CHL (panel cells only): {len(chl):,} cell-months")

# Cell × calendar-month climatology (2017-2025 average for each cell in each calendar month)
chl_clim = chl.groupby(["i_lat", "i_lon", "month"])["chl_mean"].agg(["mean", "std"]).reset_index()
chl_clim.columns = ["i_lat", "i_lon", "month", "chl_clim_mean", "chl_clim_std"]

# Merge climatology back
chl = chl.merge(chl_clim, on=["i_lat", "i_lon", "month"], how="left")

# CHL anomaly = deviation from cell's seasonal norm
# Use standardized anomaly where possible (robust to heterogeneous variance)
chl["chl_anomaly"] = chl["chl_mean"] - chl["chl_clim_mean"]
chl["chl_anomaly_z"] = np.where(
    chl["chl_clim_std"] > 0.001,
    chl["chl_anomaly"] / chl["chl_clim_std"],
    0.0
)
print(f"  CHL anomaly: mean={chl['chl_anomaly'].mean():.4f}, "
      f"sd={chl['chl_anomaly'].std():.4f}")
print(f"  CHL anomaly (z): mean={chl['chl_anomaly_z'].mean():.4f}, "
      f"sd={chl['chl_anomaly_z'].std():.4f}")

# ── 3. Get ENSO state from Niño 3.4 SST ────────────────────────────────────
print("\nComputing ENSO state from SST data (Niño 3.4 region)...")

# Niño 3.4 region: 5°N-5°S, 170°W-120°W
# i_lat/i_lon use offset encoding: i_lat=(lat+90)*10, i_lon=(lon+180)*10
# So lat -5 to 5 → i_lat 850 to 950; lon -170 to -120 → i_lon 100 to 600
sst_files = sorted(Path("sst_monthly_grid").glob("*.parquet"))
nino34_chunks = []
for f in sst_files:
    s = pd.read_parquet(f, columns=["i_lat", "i_lon", "year", "month", "sst_mean"])
    # Filter to Niño 3.4 box using integer keys (fast)
    mask = (
        (s["i_lat"] >= 850) & (s["i_lat"] <= 950) &
        (s["i_lon"] >= 100) & (s["i_lon"] <= 600)
    )
    s = s[mask].dropna(subset=["sst_mean"])
    if len(s) > 0:
        nino34_chunks.append(s[["year", "month", "sst_mean"]])
    del s

nino34 = pd.concat(nino34_chunks, ignore_index=True)

# Monthly mean SST in Niño 3.4 region
oni_monthly = nino34.groupby(["year", "month"])["sst_mean"].mean().reset_index()
oni_monthly.columns = ["year", "month", "nino34_sst"]

# Compute climatology and anomaly
oni_clim = oni_monthly.groupby("month")["nino34_sst"].mean().reset_index()
oni_clim.columns = ["month", "nino34_clim"]
oni_monthly = oni_monthly.merge(oni_clim, on="month")
oni_monthly["oni"] = oni_monthly["nino34_sst"] - oni_monthly["nino34_clim"]

# Classify ENSO phase
oni_monthly["enso_phase"] = "Neutral"
oni_monthly.loc[oni_monthly["oni"] > 0.5, "enso_phase"] = "El Niño"
oni_monthly.loc[oni_monthly["oni"] < -0.5, "enso_phase"] = "La Niña"

print(f"  ENSO phases: {oni_monthly['enso_phase'].value_counts().to_dict()}")
print(f"  ONI range: [{oni_monthly['oni'].min():.2f}, {oni_monthly['oni'].max():.2f}]")

# Known El Niño periods in our data: 2018-19 (weak), 2023-24 (strong)
for yr in range(2017, 2026):
    sub = oni_monthly[oni_monthly["year"] == yr]
    n_el = (sub["enso_phase"] == "El Niño").sum()
    n_la = (sub["enso_phase"] == "La Niña").sum()
    if n_el > 0 or n_la > 0:
        print(f"    {yr}: {n_el} El Niño months, {n_la} La Niña months")

# ── 4. Merge everything ────────────────────────────────────────────────────
print("\nMerging CHL anomalies and ENSO state into displacement panel...")

# Merge CHL anomalies
df = df.merge(
    chl[["i_lat", "i_lon", "year", "month", "chl_mean", "chl_anomaly", "chl_anomaly_z"]],
    on=["i_lat", "i_lon", "year", "month"],
    how="left"
)

# Merge ONI
df = df.merge(
    oni_monthly[["year", "month", "oni", "enso_phase"]],
    on=["year", "month"],
    how="left"
)

n_with_chl = df["chl_anomaly"].notna().sum()
n_with_oni = df["oni"].notna().sum()
print(f"  Matched CHL: {n_with_chl:,} / {len(df):,} ({100*n_with_chl/len(df):.1f}%)")
print(f"  Matched ONI: {n_with_oni:,} / {len(df):,} ({100*n_with_oni/len(df):.1f}%)")

# Create lagged CHL anomaly (CHL at time of surge, not time of outcome)
# surge_lag2 means surge happened 2 months ago, so we need CHL from 2 months ago
df = df.sort_values(["i_lat", "i_lon", "year", "month"])
for lag in [1, 2, 3]:
    df[f"chl_anom_lag{lag}"] = df.groupby(["i_lat", "i_lon"])["chl_anomaly_z"].shift(lag)

# ── 5. Core regressions ────────────────────────────────────────────────────
print("\n" + "="*70)
print("CORE REGRESSIONS: El Niño × Displacement")
print("="*70)

from scipy import stats

def fe_reg(data, y_col, x_cols, fe_cols, cluster_col=None):
    """Fixed-effects regression with demeaning."""
    d = data[x_cols + [y_col] + fe_cols].dropna().copy()
    if cluster_col and cluster_col not in d.columns:
        d = d.merge(data[[cluster_col] + fe_cols[:1]].drop_duplicates(),
                     on=fe_cols[:1], how="left")

    # Demean by FE groups
    for fe in fe_cols:
        for col in x_cols + [y_col]:
            means = d.groupby(fe)[col].transform("mean")
            d[col] = d[col] - means

    X = d[x_cols].values
    y = d[y_col].values
    n, k = X.shape

    # OLS
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    # Clustered SEs if requested
    if cluster_col and cluster_col in data.columns:
        # Merge cluster ID
        cl = data.loc[d.index, cluster_col].values if cluster_col in data.columns else None
        if cl is not None:
            clusters = np.unique(cl[~pd.isna(cl)])
            meat = np.zeros((k, k))
            for c in clusters:
                mask = cl == c
                Xc = X[mask]
                ec = resid[mask]
                score = Xc.T @ ec
                meat += np.outer(score, score)
            G = len(clusters)
            scale = G / (G - 1) * (n - 1) / (n - k)
            V = XtX_inv @ meat @ XtX_inv * scale
            se = np.sqrt(np.diag(V))
        else:
            se = np.sqrt(np.diag(XtX_inv * (resid @ resid / (n - k))))
    else:
        se = np.sqrt(np.diag(XtX_inv * (resid @ resid / (n - k))))

    t_stat = beta / se
    p_val = 2 * (1 - stats.t.cdf(np.abs(t_stat), n - k))

    results = {}
    for i, col in enumerate(x_cols):
        results[col] = {"beta": beta[i], "se": se[i], "t": t_stat[i], "p": p_val[i]}
    results["n"] = n
    results["r2"] = 1 - np.var(resid) / np.var(y) if np.var(y) > 0 else 0
    return results

# Need cell FE identifier and year-month FE identifier
df["cell_id_num"] = df["i_lat"] * 100000 + df["i_lon"]
df["ym"] = df["year"] * 100 + df["month"]

# Also need eez_id for clustering
if "eez_id" not in df.columns:
    # Try to get from the data
    eez = pd.read_parquet("eezs/cell_eez_lookup.parquet", columns=["i_lat", "i_lon", "MRGID"])
    df = df.merge(eez.rename(columns={"MRGID": "eez_id"}), on=["i_lat", "i_lon"], how="left")

# Restrict to cells with CHL data
reg = df.dropna(subset=["d_ais_z", "surge_lag2", "chl_anom_lag2"]).copy()
print(f"\nRegression sample: {len(reg):,} cell-months")

# Create interaction
reg["surge_x_chl_anom"] = reg["surge_lag2"] * reg["chl_anom_lag2"]

# Also create ONI interaction
reg["surge_x_oni"] = reg["surge_lag2"] * reg["oni"].fillna(0)

# El Niño dummy
reg["elnino"] = (reg["enso_phase"] == "El Niño").astype(float)
reg["lanina"] = (reg["enso_phase"] == "La Niña").astype(float)
reg["surge_x_elnino"] = reg["surge_lag2"] * reg["elnino"]
reg["surge_x_lanina"] = reg["surge_lag2"] * reg["lanina"]

# ── Spec A: Baseline (replicate) ───────────────────────────────────────────
print("\n--- Spec A: Baseline ---")
resA = fe_reg(reg, "d_ais_z", ["surge_lag2"], ["cell_id_num", "ym"])
print(f"  surge_lag2: β={resA['surge_lag2']['beta']:.4f}, "
      f"t={resA['surge_lag2']['t']:.2f}, p={resA['surge_lag2']['p']:.4f}, N={resA['n']:,}")

# ── Spec B: CHL anomaly interaction (KEY TEST) ─────────────────────────────
print("\n--- Spec B: CHL Anomaly × Surge (within-cell temporal variation) ---")
resB = fe_reg(reg, "d_ais_z", ["surge_lag2", "chl_anom_lag2", "surge_x_chl_anom"],
              ["cell_id_num", "ym"])
for v in ["surge_lag2", "chl_anom_lag2", "surge_x_chl_anom"]:
    print(f"  {v:25s}: β={resB[v]['beta']:.4f}, t={resB[v]['t']:.2f}, p={resB[v]['p']:.4f}")
print(f"  N={resB['n']:,}")

# ── Spec C: ONI interaction (global ENSO state) ────────────────────────────
print("\n--- Spec C: ONI × Surge (global El Niño index) ---")
resC = fe_reg(reg, "d_ais_z", ["surge_lag2", "surge_x_oni"],
              ["cell_id_num", "ym"])
for v in ["surge_lag2", "surge_x_oni"]:
    print(f"  {v:25s}: β={resC[v]['beta']:.4f}, t={resC[v]['t']:.2f}, p={resC[v]['p']:.4f}")
print(f"  N={resC['n']:,}")

# ── Spec D: El Niño / La Niña dummies ──────────────────────────────────────
print("\n--- Spec D: ENSO Phase Split ---")
resD = fe_reg(reg, "d_ais_z", ["surge_lag2", "surge_x_elnino", "surge_x_lanina"],
              ["cell_id_num", "ym"])
for v in ["surge_lag2", "surge_x_elnino", "surge_x_lanina"]:
    print(f"  {v:25s}: β={resD[v]['beta']:.4f}, t={resD[v]['t']:.2f}, p={resD[v]['p']:.4f}")
print(f"  N={resD['n']:,}")

# ── Spec E: Lag structure (CHL anomaly interaction at each lag) ─────────────
print("\n--- Spec E: CHL Anomaly × Surge by Lag ---")
lag_results = []
for lag in [1, 2, 3]:
    anom_col = f"chl_anom_lag{lag}"
    surge_col = f"surge_lag{lag}" if f"surge_lag{lag}" in reg.columns else None
    if surge_col is None:
        continue
    reg[f"surge_x_anom_lag{lag}"] = reg[surge_col] * reg[anom_col]
    sub = reg.dropna(subset=["d_ais_z", surge_col, anom_col])
    if len(sub) < 100:
        continue
    res = fe_reg(sub, "d_ais_z",
                 [surge_col, anom_col, f"surge_x_anom_lag{lag}"],
                 ["cell_id_num", "ym"])
    int_var = f"surge_x_anom_lag{lag}"
    print(f"  Lag {lag}: surge β={res[surge_col]['beta']:.4f} (t={res[surge_col]['t']:.2f}), "
          f"interaction β={res[int_var]['beta']:.4f} (t={res[int_var]['t']:.2f}, p={res[int_var]['p']:.4f})")
    lag_results.append({
        "lag": lag,
        "surge_beta": res[surge_col]["beta"],
        "surge_t": res[surge_col]["t"],
        "int_beta": res[int_var]["beta"],
        "int_t": res[int_var]["t"],
        "int_p": res[int_var]["p"],
        "n": res["n"]
    })

# ── Spec F: El Niño subsample split ────────────────────────────────────────
print("\n--- Spec F: Displacement During El Niño vs Non-El Niño ---")
for phase, label in [("El Niño", "El Niño"), ("La Niña", "La Niña"), ("Neutral", "Neutral")]:
    sub = reg[reg["enso_phase"] == phase]
    if len(sub) < 1000:
        print(f"  {label}: N={len(sub)} (too few)")
        continue
    res = fe_reg(sub, "d_ais_z", ["surge_lag2"], ["cell_id_num", "ym"])
    print(f"  {label:12s}: β={res['surge_lag2']['beta']:.4f}, "
          f"t={res['surge_lag2']['t']:.2f}, p={res['surge_lag2']['p']:.4f}, "
          f"N={res['n']:,}")

# ── Spec G: CLUSTERED SEs (EEZ-level) ──────────────────────────────────────
print("\n--- Spec G: Key result with EEZ-clustered SEs ---")
if "eez_id" in reg.columns:
    # Simple approach: use reg directly with eez_id for clustering
    try:
        reg_g = reg[["d_ais_z", "surge_lag2", "chl_anom_lag2", "surge_x_chl_anom",
                      "cell_id_num", "ym", "eez_id"]].dropna().copy()
        # Demean
        for fe in ["cell_id_num", "ym"]:
            for col in ["d_ais_z", "surge_lag2", "chl_anom_lag2", "surge_x_chl_anom"]:
                reg_g[col] = reg_g[col] - reg_g.groupby(fe)[col].transform("mean")

        X = reg_g[["surge_lag2", "chl_anom_lag2", "surge_x_chl_anom"]].values
        y = reg_g["d_ais_z"].values
        cl = reg_g["eez_id"].values
        n, k = X.shape
        XtX_inv = np.linalg.inv(X.T @ X)
        beta = XtX_inv @ (X.T @ y)
        resid = y - X @ beta

        # Cluster-robust variance
        clusters = np.unique(cl)
        meat = np.zeros((k, k))
        for c in clusters:
            mask = cl == c
            score = X[mask].T @ resid[mask]
            meat += np.outer(score, score)
        G = len(clusters)
        V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
        se = np.sqrt(np.diag(V))
        t_cl = beta / se
        from scipy import stats as st2
        p_cl = 2 * (1 - st2.t.cdf(np.abs(t_cl), G - 1))

        for i, v in enumerate(["surge_lag2", "chl_anom_lag2", "surge_x_chl_anom"]):
            print(f"  {v:25s}: β={beta[i]:.4f}, t(cl)={t_cl[i]:.2f}, p={p_cl[i]:.4f} (G={G})")
    except Exception as e:
        print(f"  Clustering failed: {e}")

# ── Spec H: Regional heterogeneity ─────────────────────────────────────────
print("\n--- Spec H: CHL anomaly interaction by latitude band ---")
reg["lat_band"] = pd.cut(reg["cell_ll_lat"].abs(), bins=[0, 23.5, 45, 90],
                          labels=["Tropical", "Subtropical", "Temperate"])
for band in ["Tropical", "Subtropical", "Temperate"]:
    sub = reg[reg["lat_band"] == band]
    if len(sub) < 1000:
        continue
    sub = sub.copy()
    sub["surge_x_chl_anom"] = sub["surge_lag2"] * sub["chl_anom_lag2"]
    res = fe_reg(sub, "d_ais_z", ["surge_lag2", "chl_anom_lag2", "surge_x_chl_anom"],
                 ["cell_id_num", "ym"])
    print(f"  {band:12s}: surge β={res['surge_lag2']['beta']:.4f} (t={res['surge_lag2']['t']:.2f}), "
          f"interaction β={res['surge_x_chl_anom']['beta']:.4f} (t={res['surge_x_chl_anom']['t']:.2f}), N={res['n']:,}")

# ── 6. Figure ───────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Generating figure...")
print("="*70)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# Panel A: ONI timeseries with ENSO phases
ax = axes[0, 0]
oni_plot = oni_monthly.sort_values(["year", "month"])
dates = pd.to_datetime(oni_plot["year"].astype(str) + "-" + oni_plot["month"].astype(str).str.zfill(2) + "-01")
ax.fill_between(dates, oni_plot["oni"], 0, where=oni_plot["oni"] > 0.5,
                color="red", alpha=0.3, label="El Niño")
ax.fill_between(dates, oni_plot["oni"], 0, where=oni_plot["oni"] < -0.5,
                color="blue", alpha=0.3, label="La Niña")
ax.plot(dates, oni_plot["oni"], "k-", lw=1)
ax.axhline(0, color="gray", ls="--", lw=0.5)
ax.axhline(0.5, color="red", ls=":", lw=0.5)
ax.axhline(-0.5, color="blue", ls=":", lw=0.5)
ax.set_ylabel("ONI (°C)")
ax.set_title("A. Oceanic Niño Index (Niño 3.4)")
ax.legend(fontsize=19)

# Panel B: CHL anomaly interaction by lag
ax = axes[0, 1]
if lag_results:
    lags = [r["lag"] for r in lag_results]
    betas = [r["int_beta"] for r in lag_results]
    ses = [abs(r["int_beta"] / r["int_t"]) if r["int_t"] != 0 else 0 for r in lag_results]
    colors = ["green" if r["int_p"] < 0.05 else "gray" for r in lag_results]
    ax.bar(lags, betas, yerr=[1.96*s for s in ses], color=colors, capsize=5, width=0.6)
    ax.axhline(0, color="black", ls="-", lw=0.5)
    for i, r in enumerate(lag_results):
        ax.text(r["lag"], betas[i] + 1.96*ses[i] + 0.001,
                f"t={r['int_t']:.1f}", ha="center", fontsize=19)
    ax.set_xlabel("Lag (months)")
    ax.set_ylabel("β (surge × CHL anomaly)")
    ax.set_title("B. CHL Anomaly × Surge by Lag")
    ax.set_xticks([1, 2, 3])

# Panel C: ENSO phase split
ax = axes[0, 2]
phase_data = []
for phase in ["El Niño", "Neutral", "La Niña"]:
    sub = reg[reg["enso_phase"] == phase]
    if len(sub) < 1000:
        continue
    res = fe_reg(sub, "d_ais_z", ["surge_lag2"], ["cell_id_num", "ym"])
    phase_data.append({
        "phase": phase,
        "beta": res["surge_lag2"]["beta"],
        "se": res["surge_lag2"]["se"],
        "t": res["surge_lag2"]["t"]
    })
if phase_data:
    phases = [d["phase"] for d in phase_data]
    betas = [d["beta"] for d in phase_data]
    ses = [d["se"] for d in phase_data]
    colors_phase = ["red", "gray", "blue"][:len(phases)]
    ax.barh(range(len(phases)), betas, xerr=[1.96*s for s in ses],
            color=colors_phase, capsize=5, height=0.5)
    ax.axvline(0, color="black", ls="-", lw=0.5)
    for i, d in enumerate(phase_data):
        ax.text(d["beta"] - 1.96*d["se"] - 0.003, i,
                f"t={d['t']:.1f}", va="center", ha="right", fontsize=19)
    ax.set_yticks(range(len(phases)))
    ax.set_yticklabels(phases)
    ax.set_xlabel("Displacement β (surge → ΔAIS)")
    ax.set_title("C. Displacement by ENSO Phase")

# Panel D: CHL anomaly distribution during El Niño vs not
ax = axes[1, 0]
elnino_chl = reg[reg["enso_phase"] == "El Niño"]["chl_anomaly_z"].dropna()
neutral_chl = reg[reg["enso_phase"] == "Neutral"]["chl_anomaly_z"].dropna()
lanina_chl = reg[reg["enso_phase"] == "La Niña"]["chl_anomaly_z"].dropna()
bins = np.linspace(-4, 4, 50)
if len(elnino_chl) > 0:
    ax.hist(elnino_chl.clip(-4, 4), bins=bins, alpha=0.5, density=True,
            color="red", label=f"El Niño (n={len(elnino_chl):,})")
if len(neutral_chl) > 0:
    ax.hist(neutral_chl.clip(-4, 4), bins=bins, alpha=0.5, density=True,
            color="gray", label=f"Neutral (n={len(neutral_chl):,})")
if len(lanina_chl) > 0:
    ax.hist(lanina_chl.clip(-4, 4), bins=bins, alpha=0.3, density=True,
            color="blue", label=f"La Niña (n={len(lanina_chl):,})")
ax.set_xlabel("CHL Anomaly (z-score)")
ax.set_ylabel("Density")
ax.set_title("D. CHL Anomaly Distribution by ENSO Phase")
ax.legend(fontsize=19)

# Panel E: Latitude band heterogeneity
ax = axes[1, 1]
band_data = []
for band in ["Tropical", "Subtropical", "Temperate"]:
    sub = reg[reg["lat_band"] == band].copy()
    if len(sub) < 1000:
        continue
    sub["surge_x_chl_anom"] = sub["surge_lag2"] * sub["chl_anom_lag2"]
    res = fe_reg(sub, "d_ais_z",
                 ["surge_lag2", "chl_anom_lag2", "surge_x_chl_anom"],
                 ["cell_id_num", "ym"])
    band_data.append({
        "band": band,
        "int_beta": res["surge_x_chl_anom"]["beta"],
        "int_se": res["surge_x_chl_anom"]["se"],
        "int_t": res["surge_x_chl_anom"]["t"],
        "surge_beta": res["surge_lag2"]["beta"],
        "surge_t": res["surge_lag2"]["t"],
    })
if band_data:
    bands = [d["band"] for d in band_data]
    betas = [d["int_beta"] for d in band_data]
    ses = [d["int_se"] for d in band_data]
    ax.bar(range(len(bands)), betas, yerr=[1.96*s for s in ses],
           color=["#ff9900", "#66aa00", "#0066cc"], capsize=5, width=0.5)
    ax.axhline(0, color="black", ls="-", lw=0.5)
    for i, d in enumerate(band_data):
        ax.text(i, betas[i] + 1.96*ses[i] + 0.001,
                f"t={d['int_t']:.1f}", ha="center", fontsize=19)
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(bands)
    ax.set_ylabel("β (surge × CHL anomaly)")
    ax.set_title("E. Interaction by Latitude Band")

# Panel F: Binscatter — displacement by CHL anomaly quartile
ax = axes[1, 2]
reg["chl_anom_q"] = pd.qcut(reg["chl_anom_lag2"], 5, labels=False, duplicates="drop")
surge_cells = reg[reg["surge_lag2"] == 1]
if len(surge_cells) > 100:
    q_means = surge_cells.groupby("chl_anom_q")["d_ais_z"].agg(["mean", "sem"]).reset_index()
    ax.errorbar(q_means["chl_anom_q"], q_means["mean"],
                yerr=1.96*q_means["sem"], fmt="o-", color="darkgreen", capsize=4)
    ax.axhline(0, color="gray", ls="--", lw=0.5)
    ax.set_xlabel("CHL Anomaly Quintile (1=lowest, 5=highest)")
    ax.set_ylabel("Mean ΔAIS after surge")
    ax.set_title("F. Displacement Severity by CHL Anomaly")
    # Add quintile labels
    q_labels = surge_cells.groupby("chl_anom_q")["chl_anom_lag2"].median()
    for q in q_means["chl_anom_q"]:
        if q in q_labels.index:
            ax.text(q, q_means.loc[q_means["chl_anom_q"]==q, "mean"].values[0] + 0.003,
                    f"z={q_labels[q]:.1f}", ha="center", fontsize=19, color="gray")

plt.suptitle("El Niño × Displacement: Exogenous Productivity Shocks", fontsize=23, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(FIG / "s4_fig8_elnino_displacement.png", dpi=150, bbox_inches="tight")
print(f"Saved: {FIG / 's4_fig8_elnino_displacement.png'}")

# ── 7. Summary table ───────────────────────────────────────────────────────
print("\n" + "="*70)
print("SUMMARY")
print("="*70)

summary = []
# Spec B key result
summary.append({
    "test": "CHL anomaly × surge (lag 2)",
    "beta": resB["surge_x_chl_anom"]["beta"],
    "t": resB["surge_x_chl_anom"]["t"],
    "p": resB["surge_x_chl_anom"]["p"],
    "n": resB["n"],
    "interpretation": "Within-cell CHL variation modulates displacement"
})
# ONI
summary.append({
    "test": "ONI × surge (lag 2)",
    "beta": resC["surge_x_oni"]["beta"],
    "t": resC["surge_x_oni"]["t"],
    "p": resC["surge_x_oni"]["p"],
    "n": resC["n"],
    "interpretation": "Global ENSO state modulates displacement"
})
# Phase split
for d in phase_data:
    summary.append({
        "test": f"Displacement during {d['phase']}",
        "beta": d["beta"],
        "t": d["t"],
        "p": 2 * (1 - stats.t.cdf(abs(d["t"]), 100000)),
        "n": 0,
        "interpretation": f"Displacement β in {d['phase']} months"
    })

summary_df = pd.DataFrame(summary)
print(summary_df.to_string(index=False))

# Save
summary_df.to_parquet(OUT / "elnino_displacement_results.parquet", index=False)
print(f"\nSaved: {OUT / 'elnino_displacement_results.parquet'}")
