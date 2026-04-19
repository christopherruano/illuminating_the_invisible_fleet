"""
Port Market Structure as Moderator of IUU Displacement and Price Effects
=========================================================================
Extension Task #7

Hypothesis: EEZs with more spatially concentrated fishing (higher HHI)
experience stronger displacement and price effects from dark fishing,
because fishermen have fewer alternative fishing grounds.

Three concentration metrics:
  A. Spatial HHI: cell-level concentration of AIS fishing hours within EEZ
  B. Species diversity: Shannon entropy from SAU catch composition
  C. Vessel count: number of active AIS vessels (proxy for market thickness)

Five analyses:
  1. Spatial HHI computation across 33 EEZs (cell data)
  2. HHI as moderator of displacement (surge × HHI interaction)
  3. Species diversity computation from SAU (275 EEZs)
  4. Concentration as moderator of price channel (DFI × concentration)
  5. Cross-sectional: concentration vs damage magnitude
"""

import os
import sys
import numpy as np
import pandas as pd
from time import time

# Paths
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "extensions")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def pr(msg):
    print(msg, flush=True)

def sig(t):
    a = abs(t)
    if a > 2.576: return "***"
    if a > 1.960: return "**"
    if a > 1.645: return "*"
    return ""


def cluster_se(X, y, resid, cluster_ids):
    """Cameron & Miller sandwich estimator for OLS."""
    n, k = X.shape
    bread = np.linalg.inv(X.T @ X)
    meat = np.zeros((k, k))
    for cid in np.unique(cluster_ids):
        m = cluster_ids == cid
        Xg = X[m]
        eg = resid[m]
        score = Xg.T @ eg
        meat += np.outer(score, score)
    G = len(np.unique(cluster_ids))
    scale = G / (G - 1) * (n - 1) / (n - k)
    V = bread @ meat @ bread * scale
    return np.sqrt(np.diag(V))


# ============================================================================
# ANALYSIS 1: Spatial HHI Computation
# ============================================================================
def analysis_1_spatial_hhi(cell_df):
    pr("\n" + "=" * 70)
    pr("ANALYSIS 1: SPATIAL HHI — Concentration of AIS Fishing Within EEZs")
    pr("=" * 70)

    # Compute annual HHI: for each EEZ-year, what fraction of total AIS hours
    # is concentrated in each cell?
    cell_df = cell_df[cell_df["ais_fishing_hours"] > 0].copy()
    cell_df["eez_year"] = cell_df["eez_id"].astype(str) + "_" + cell_df["year"].astype(str)

    # Annual cell hours
    cell_annual = cell_df.groupby(["eez_id", "year", "i_lat", "i_lon"])["ais_fishing_hours"].sum().reset_index()

    # Total hours per EEZ-year
    eez_totals = cell_annual.groupby(["eez_id", "year"])["ais_fishing_hours"].sum().reset_index()
    eez_totals.columns = ["eez_id", "year", "total_hrs"]

    cell_annual = cell_annual.merge(eez_totals, on=["eez_id", "year"])
    cell_annual["share"] = cell_annual["ais_fishing_hours"] / cell_annual["total_hrs"]
    cell_annual["share_sq"] = cell_annual["share"] ** 2

    # HHI per EEZ-year
    hhi = cell_annual.groupby(["eez_id", "year"])["share_sq"].sum().reset_index()
    hhi.columns = ["eez_id", "year", "hhi"]

    # Also compute number of active cells and vessels
    n_cells = cell_annual.groupby(["eez_id", "year"])["i_lat"].count().reset_index()
    n_cells.columns = ["eez_id", "year", "n_cells"]

    n_vessels = cell_df.groupby(["eez_id", "year"])["ais_n_vessels"].mean().reset_index()
    n_vessels.columns = ["eez_id", "year", "avg_vessels"]

    hhi = hhi.merge(n_cells, on=["eez_id", "year"]).merge(n_vessels, on=["eez_id", "year"])

    # Average across years for cross-sectional
    hhi_xs = hhi.groupby("eez_id").agg(
        hhi_mean=("hhi", "mean"),
        n_cells_mean=("n_cells", "mean"),
        avg_vessels_mean=("avg_vessels", "mean"),
    ).reset_index()

    pr(f"  EEZ-years computed: {len(hhi)}")
    pr(f"  Unique EEZs: {hhi['eez_id'].nunique()}")
    pr(f"\n  HHI distribution:")
    pr(f"    Mean:   {hhi['hhi'].mean():.4f}")
    pr(f"    Median: {hhi['hhi'].median():.4f}")
    pr(f"    Min:    {hhi['hhi'].min():.4f}")
    pr(f"    Max:    {hhi['hhi'].max():.4f}")
    pr(f"    p25:    {hhi['hhi'].quantile(0.25):.4f}")
    pr(f"    p75:    {hhi['hhi'].quantile(0.75):.4f}")

    pr(f"\n  Correlation HHI vs 1/n_cells: r = {hhi['hhi'].corr(1/hhi['n_cells']):.3f}")
    pr(f"  Correlation HHI vs avg_vessels: r = {hhi['hhi'].corr(hhi['avg_vessels']):.3f}")

    return hhi, hhi_xs


# ============================================================================
# ANALYSIS 2: HHI as Moderator of Cell-Level Displacement
# ============================================================================
def analysis_2_hhi_displacement(cell_df, hhi):
    pr("\n" + "=" * 70)
    pr("ANALYSIS 2: SPATIAL HHI × DISPLACEMENT INTERACTION")
    pr("=" * 70)

    # Merge HHI onto cell data
    merged = cell_df.merge(hhi[["eez_id", "year", "hhi"]], on=["eez_id", "year"], how="left")
    valid = merged.dropna(subset=["surge_lag2", "d_ais_z", "hhi"])
    valid = valid[valid["surge_lag2"].isin([0, 1])].copy()

    pr(f"  Valid cell-months: {len(valid):,}")

    # Standardize HHI for interpretability
    valid["hhi_z"] = (valid["hhi"] - valid["hhi"].mean()) / valid["hhi"].std()

    # Regression: d_ais_z ~ surge_lag2 + hhi_z + surge_lag2 × hhi_z + EEZ FE
    y = valid["d_ais_z"].values.astype(float)
    surge = valid["surge_lag2"].values.astype(float)
    hhi_z = valid["hhi_z"].values.astype(float)
    interaction = surge * hhi_z
    eez_ids = valid["eez_id"].values

    # EEZ demeaning
    for eid in np.unique(eez_ids):
        m = eez_ids == eid
        y[m] -= np.nanmean(y[m])
        surge[m] -= np.nanmean(surge[m])
        hhi_z[m] -= np.nanmean(hhi_z[m])
        interaction[m] -= np.nanmean(interaction[m])

    X = np.column_stack([surge, hhi_z, interaction])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    se = cluster_se(X, y, resid, eez_ids)
    t = beta / se
    n = len(y)
    G = len(np.unique(eez_ids))

    pr(f"\n  d_ais_z ~ surge_lag2 + HHI_z + surge×HHI_z + EEZ FE")
    pr(f"  n = {n:,}, G = {G}")
    pr(f"  {'Variable':<20} {'beta':>10} {'SE':>10} {'t':>8}")
    pr(f"  {'-'*50}")
    labels = ["surge_lag2", "hhi_z", "surge × hhi_z"]
    for i, lab in enumerate(labels):
        pr(f"  {lab:<20} {beta[i]:>+10.6f} {se[i]:>10.6f} {t[i]:>+8.3f}{sig(t[i])}")

    pr(f"\n  Interpretation: {'Concentrated EEZs have STRONGER displacement' if beta[2] < 0 else 'Concentration does NOT amplify displacement'}")

    # Quartile split for robustness
    valid["hhi_q"] = pd.qcut(valid["hhi"], 2, labels=["Low HHI", "High HHI"])
    pr(f"\n  Split-sample displacement betas:")
    pr(f"  {'HHI group':<15} {'β(surge)':>10} {'t':>8} {'N':>10}")
    pr(f"  {'-'*45}")
    for grp in ["Low HHI", "High HHI"]:
        sub = valid[valid["hhi_q"] == grp]
        s = sub["surge_lag2"].values.astype(float)
        d = sub["d_ais_z"].values.astype(float)
        eids = sub["eez_id"].values
        # Demean
        for eid in np.unique(eids):
            m = eids == eid
            s[m] -= np.nanmean(s[m])
            d[m] -= np.nanmean(d[m])
        xTx = np.sum(s**2)
        if xTx < 1e-10:
            continue
        b = np.sum(s * d) / xTx
        r = d - b * s
        X_sub = s.reshape(-1, 1)
        se_b = cluster_se(X_sub, d, r, eids)[0]
        t_b = b / se_b
        pr(f"  {grp:<15} {b:>+10.6f} {t_b:>+8.3f}{sig(t_b)} {len(sub):>10,}")

    return {"surge": beta[0], "hhi": beta[1], "interaction": beta[2],
            "t_surge": t[0], "t_hhi": t[1], "t_interaction": t[2], "n": n, "G": G}


# ============================================================================
# ANALYSIS 3: Species Diversity from SAU
# ============================================================================
def analysis_3_species_diversity():
    pr("\n" + "=" * 70)
    pr("ANALYSIS 3: SPECIES DIVERSITY — Shannon Entropy from SAU Catch Data")
    pr("=" * 70)

    sau_path = os.path.join(BASE, "prices", "sau_exvessel_prices.parquet")
    xwalk_path = os.path.join(BASE, "prices", "sau_mrgid_crosswalk.parquet")

    if not os.path.exists(sau_path):
        pr("  SAU data not found, skipping.")
        return None

    sau = pd.read_parquet(sau_path)
    xwalk = pd.read_parquet(xwalk_path)

    # Map SAU eez_id to MRGID (our eez_id)
    xwalk = xwalk.rename(columns={"MRGID": "mrgid"})
    sau = sau.merge(xwalk[["sau_eez_id", "mrgid"]].drop_duplicates(),
                    on="sau_eez_id", how="left")
    # Use MRGID as the standard eez_id
    sau["eez_id"] = sau["mrgid"]
    sau = sau.dropna(subset=["eez_id"])
    sau["eez_id"] = sau["eez_id"].astype(int)

    eez_col = "eez_id"

    # Compute Shannon entropy per EEZ (across all years)
    # H = -Σ p_i * log(p_i), where p_i = catch_share of species i
    catch_by_species = sau.groupby([eez_col, "taxon_name"])["catch_tonnes"].sum().reset_index()
    eez_total = catch_by_species.groupby(eez_col)["catch_tonnes"].sum().reset_index()
    eez_total.columns = [eez_col, "total_catch"]
    catch_by_species = catch_by_species.merge(eez_total, on=eez_col)
    catch_by_species["share"] = catch_by_species["catch_tonnes"] / catch_by_species["total_catch"]
    catch_by_species["share"] = catch_by_species["share"].clip(lower=1e-10)
    catch_by_species["entropy_contrib"] = -catch_by_species["share"] * np.log(catch_by_species["share"])

    entropy = catch_by_species.groupby(eez_col).agg(
        shannon_h=("entropy_contrib", "sum"),
        n_species=("taxon_name", "nunique"),
        total_catch=("total_catch", "first"),
    ).reset_index()
    entropy.rename(columns={eez_col: "eez_id"}, inplace=True)

    pr(f"  EEZs with species data: {len(entropy)}")
    pr(f"\n  Shannon entropy distribution:")
    pr(f"    Mean:   {entropy['shannon_h'].mean():.3f}")
    pr(f"    Median: {entropy['shannon_h'].median():.3f}")
    pr(f"    Min:    {entropy['shannon_h'].min():.3f}")
    pr(f"    Max:    {entropy['shannon_h'].max():.3f}")
    pr(f"\n  N species: median={entropy['n_species'].median():.0f}, "
       f"range=[{entropy['n_species'].min()}, {entropy['n_species'].max()}]")

    # Low entropy = concentrated (few species dominate) = MORE vulnerable
    pr(f"\n  Low entropy (concentrated) EEZs may be more vulnerable to displacement")

    return entropy


# ============================================================================
# ANALYSIS 4: Concentration × Price Channel
# ============================================================================
def analysis_4_price_moderator(entropy):
    pr("\n" + "=" * 70)
    pr("ANALYSIS 4: CONCENTRATION × PRICE CHANNEL MODERATOR")
    pr("=" * 70)

    if entropy is None:
        pr("  No species diversity data, skipping.")
        return None

    # Load DFI EEZ-month panel
    dfi_path = os.path.join(BASE, "dfi_v2_eez_month.parquet")
    if not os.path.exists(dfi_path):
        pr("  DFI data not found, skipping.")
        return None

    dfi = pd.read_parquet(dfi_path)
    pr(f"  DFI panel: {len(dfi):,} rows, {dfi['eez_id'].nunique()} EEZs")

    # Load price data (SAU country-year)
    sau_path = os.path.join(BASE, "prices", "sau_exvessel_prices.parquet")
    xwalk_path = os.path.join(BASE, "prices", "sau_mrgid_crosswalk.parquet")
    sau = pd.read_parquet(sau_path)
    xwalk = pd.read_parquet(xwalk_path)
    xwalk = xwalk.rename(columns={"MRGID": "mrgid"})
    sau = sau.merge(xwalk[["sau_eez_id", "mrgid"]].drop_duplicates(),
                    on="sau_eez_id", how="left")
    sau["eez_id"] = sau["mrgid"]
    sau = sau.dropna(subset=["eez_id"])
    sau["eez_id"] = sau["eez_id"].astype(int)

    # Aggregate to EEZ-year prices
    eez_yr_prices = sau.groupby(["eez_id", "year"]).agg(
        catch=("catch_tonnes", "sum"),
        value=("landed_value_usd", "sum"),
    ).reset_index()
    eez_yr_prices["price"] = eez_yr_prices["value"] / eez_yr_prices["catch"].clip(lower=1)
    eez_yr_prices["log_price"] = np.log(eez_yr_prices["price"].clip(lower=1))
    eez_yr_prices["log_catch"] = np.log(eez_yr_prices["catch"].clip(lower=1))

    # Annual DFI
    dfi_yr = dfi.groupby(["eez_id", "year"]).agg(
        dfi=("dfi_v2_fixed_mean", "mean"),
    ).reset_index()

    # Merge: DFI + prices + entropy
    panel = dfi_yr.merge(eez_yr_prices[["eez_id", "year", "log_price", "log_catch"]],
                         on=["eez_id", "year"], how="inner")
    panel = panel.merge(entropy[["eez_id", "shannon_h", "n_species"]],
                        on="eez_id", how="inner")

    pr(f"  Merged panel: {len(panel)} EEZ-years, {panel['eez_id'].nunique()} EEZs")

    if len(panel) < 50:
        pr("  Too few observations for price moderator analysis.")
        return None

    # Standardize
    panel["dfi_z"] = (panel["dfi"] - panel["dfi"].mean()) / panel["dfi"].std()
    panel["entropy_z"] = (panel["shannon_h"] - panel["shannon_h"].mean()) / panel["shannon_h"].std()
    panel["interaction"] = panel["dfi_z"] * panel["entropy_z"]

    results = {}
    for outcome, label in [("log_catch", "log(Catch)"), ("log_price", "log(Price)")]:
        y = panel[outcome].values.astype(float)
        dfi_z = panel["dfi_z"].values.astype(float)
        ent_z = panel["entropy_z"].values.astype(float)
        interact = panel["interaction"].values.astype(float)
        eez_ids = panel["eez_id"].values

        # EEZ + Year FE via demeaning
        year_ids = panel["year"].values
        for eid in np.unique(eez_ids):
            m = eez_ids == eid
            y[m] -= np.nanmean(y[m])
            dfi_z[m] -= np.nanmean(dfi_z[m])
            ent_z[m] -= np.nanmean(ent_z[m])
            interact[m] -= np.nanmean(interact[m])
        for yr in np.unique(year_ids):
            m = year_ids == yr
            y[m] -= np.nanmean(y[m])
            dfi_z[m] -= np.nanmean(dfi_z[m])
            ent_z[m] -= np.nanmean(ent_z[m])
            interact[m] -= np.nanmean(interact[m])

        X = np.column_stack([dfi_z, ent_z, interact])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        se = cluster_se(X, y, resid, eez_ids)
        t = beta / se

        pr(f"\n  {label} ~ DFI + entropy + DFI×entropy + EEZ FE + Year FE")
        pr(f"  n = {len(y)}, G = {len(np.unique(eez_ids))}")
        labs = ["DFI_z", "entropy_z", "DFI × entropy"]
        pr(f"  {'Variable':<20} {'beta':>10} {'SE':>10} {'t':>8}")
        pr(f"  {'-'*50}")
        for i, l in enumerate(labs):
            pr(f"  {l:<20} {beta[i]:>+10.6f} {se[i]:>10.6f} {t[i]:>+8.3f}{sig(t[i])}")

        # Positive interaction for price = more diverse fisheries show STRONGER price response
        # Negative interaction for catch = more diverse fisheries show STRONGER catch decline
        results[outcome] = {"beta": beta.tolist(), "t": t.tolist()}

    return results


# ============================================================================
# ANALYSIS 5: Cross-Sectional — Concentration vs Damage
# ============================================================================
def analysis_5_concentration_damage(hhi_xs, entropy):
    pr("\n" + "=" * 70)
    pr("ANALYSIS 5: CROSS-SECTIONAL — Concentration vs Total Damage Estimates")
    pr("=" * 70)

    damage_path = os.path.join(BASE, "analysis", "output", "country_damage_estimates_v2.parquet")
    if not os.path.exists(damage_path):
        pr("  Damage estimates not found, skipping.")
        return None

    damage = pd.read_parquet(damage_path)
    pr(f"  Damage estimates: {len(damage)} EEZs")

    results = {}

    # A) HHI vs damage (33 EEZs overlap)
    if hhi_xs is not None:
        merged_h = damage.merge(hhi_xs, on="eez_id", how="inner")
        pr(f"\n  A) HHI × damage: {len(merged_h)} EEZs overlap")
        if len(merged_h) > 10:
            r = merged_h["hhi_mean"].corr(merged_h["total_damage"])
            pr(f"     Corr(HHI, total_damage): r = {r:+.3f}")
            r2 = merged_h["hhi_mean"].corr(merged_h["disp_catch"])
            pr(f"     Corr(HHI, disp_catch): r = {r2:+.3f}")
            r3 = merged_h["hhi_mean"].corr(merged_h["disp_rev"])
            pr(f"     Corr(HHI, disp_rev): r = {r3:+.3f}")
            results["hhi_damage"] = {"r": r, "r_catch": r2, "r_rev": r3, "n": len(merged_h)}

    # B) Species diversity vs damage (broader coverage)
    if entropy is not None:
        merged_e = damage.merge(entropy, on="eez_id", how="inner")
        pr(f"\n  B) Shannon entropy × damage: {len(merged_e)} EEZs overlap")
        if len(merged_e) > 10:
            r = merged_e["shannon_h"].corr(merged_e["total_damage"])
            pr(f"     Corr(entropy, total_damage): r = {r:+.3f}")
            r2 = merged_e["shannon_h"].corr(merged_e["disp_catch"])
            pr(f"     Corr(entropy, disp_catch): r = {r2:+.3f}")

            # Regression: damage ~ entropy + log(catch) (controlling for fishery size)
            valid = merged_e.dropna(subset=["total_damage", "shannon_h", "total_catch"])
            valid = valid[valid["total_damage"] > 0]
            if len(valid) > 10:
                y = np.log(valid["total_damage"].values.clip(1))
                X = np.column_stack([
                    valid["shannon_h"].values,
                    np.log(valid["total_catch"].values.clip(1)),
                    np.ones(len(valid))
                ])
                beta = np.linalg.lstsq(X, y, rcond=None)[0]
                resid = y - X @ beta
                n = len(y)
                se = np.sqrt(np.sum(resid**2) / (n - 3) * np.diag(np.linalg.inv(X.T @ X)))
                t = beta / se

                pr(f"\n     log(damage) ~ entropy + log(catch) + const")
                pr(f"     n = {n}")
                labs = ["Shannon entropy", "log(catch)", "const"]
                for i, l in enumerate(labs):
                    pr(f"       {l:<20} {beta[i]:>+10.4f} (t={t[i]:+.2f}{sig(t[i])})")

                pr(f"\n     {'Low diversity = MORE damage (vulnerable)' if beta[0] < 0 else 'Low diversity = LESS damage'}")
                results["entropy_damage"] = {"beta_entropy": beta[0], "t_entropy": t[0], "n": n}

    return results


# ============================================================================
# FIGURES
# ============================================================================
def make_figures(hhi, hhi_xs, entropy, damage_path):
    pr("\n" + "=" * 70)
    pr("GENERATING FIGURES")
    pr("=" * 70)

    damage = None
    if os.path.exists(damage_path):
        damage = pd.read_parquet(damage_path)

    # Figure 1: HHI distribution
    if hhi is not None and len(hhi) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].hist(hhi["hhi"], bins=30, color="#2196F3", alpha=0.7, edgecolor="white")
        axes[0].set_xlabel("Spatial HHI")
        axes[0].set_ylabel("Count (EEZ-years)")
        axes[0].set_title("Distribution of Spatial Concentration (HHI)")
        axes[0].axvline(hhi["hhi"].median(), color="red", linestyle="--",
                       label=f"Median = {hhi['hhi'].median():.4f}")
        axes[0].legend(frameon=False)

        if hhi_xs is not None and damage is not None:
            merged = hhi_xs.merge(damage, on="eez_id", how="inner")
            if len(merged) > 5:
                valid = merged[merged["total_damage"] > 0]
                axes[1].scatter(valid["hhi_mean"], valid["total_damage"] / 1e6,
                               alpha=0.6, s=40, c="#F44336", edgecolors="white")
                axes[1].set_xlabel("Mean Spatial HHI")
                axes[1].set_ylabel("Total IUU Damage ($M)")
                axes[1].set_title("Spatial Concentration vs IUU Damage")
                # Add EEZ labels for top 5
                top5 = valid.nlargest(5, "total_damage")
                for _, row in top5.iterrows():
                    axes[1].annotate(row.get("eez_name", str(row["eez_id"])),
                                     (row["hhi_mean"], row["total_damage"] / 1e6),
                                     fontsize=14, alpha=0.7)

        plt.tight_layout()
        path = os.path.join(FIG_DIR, "port_market_hhi.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        pr(f"  Saved: {path}")

    # Figure 2: Species diversity vs damage
    if entropy is not None and damage is not None:
        merged = entropy.merge(damage, on="eez_id", how="inner")
        valid = merged[merged["total_damage"] > 0]
        if len(valid) > 5:
            fig, ax = plt.subplots(1, 1, figsize=(8, 5))
            ax.scatter(valid["shannon_h"], valid["total_damage"] / 1e6,
                       alpha=0.6, s=40, c="#4CAF50", edgecolors="white")
            ax.set_xlabel("Shannon Entropy (Species Diversity)")
            ax.set_ylabel("Total IUU Damage ($M)")
            ax.set_title("Species Diversity vs IUU Damage")
            top5 = valid.nlargest(5, "total_damage")
            for _, row in top5.iterrows():
                ax.annotate(row.get("eez_name", str(row["eez_id"])),
                           (row["shannon_h"], row["total_damage"] / 1e6),
                           fontsize=14, alpha=0.7)
            plt.tight_layout()
            path = os.path.join(FIG_DIR, "port_market_diversity.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()
            pr(f"  Saved: {path}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    t0 = time()
    pr("=" * 70)
    pr("PORT MARKET STRUCTURE AS MODERATOR OF IUU EFFECTS")
    pr("=" * 70)

    # Load cell data
    cell_path = os.path.join(BASE, "cell_ais_dfi_merged.parquet")
    pr(f"\nLoading cell data...")
    cell_df = pd.read_parquet(cell_path)
    pr(f"  {len(cell_df):,} rows, {cell_df['eez_id'].nunique()} EEZs")

    # Check for surge_lag2
    if "surge_lag2" not in cell_df.columns:
        pr("  Creating surge_lag2...")
        cell_df = cell_df.sort_values(["eez_id", "i_lat", "i_lon", "year", "month"])
        cell_df["surge_lag2"] = cell_df.groupby(["eez_id", "i_lat", "i_lon"])["surge"].shift(2)

    # Analysis 1: Compute spatial HHI
    hhi, hhi_xs = analysis_1_spatial_hhi(cell_df)

    # Analysis 2: HHI × displacement interaction
    interaction_results = analysis_2_hhi_displacement(cell_df, hhi)

    # Analysis 3: Species diversity
    entropy = analysis_3_species_diversity()

    # Analysis 4: Concentration × price channel
    price_results = analysis_4_price_moderator(entropy)

    # Analysis 5: Cross-sectional damage correlations
    damage_results = analysis_5_concentration_damage(hhi_xs, entropy)

    # Figures
    damage_path = os.path.join(BASE, "analysis", "output", "country_damage_estimates_v2.parquet")
    make_figures(hhi, hhi_xs, entropy, damage_path)

    # Save outputs
    hhi.to_parquet(os.path.join(OUT_DIR, "port_market_hhi.parquet"), index=False)
    if entropy is not None:
        entropy.to_parquet(os.path.join(OUT_DIR, "port_market_entropy.parquet"), index=False)

    pr(f"\nTotal time: {time()-t0:.0f}s")


if __name__ == "__main__":
    main()
