"""
vms_cell_displacement.py

Replicates the cell-level distributed-lag displacement IRF from the main paper
but uses VMS fishing hours (from GFW public effort CSVs) as the outcome variable
instead of AIS.  This validates that mandatory government-tracked vessels show
the same displacement response to dark-fishing surges.

Key design choices:
- VMS coordinates are already at 0.1° precision (same grid as cell_indices)
- cell_indices uses i_lat = floor(lat*10) + 900, i_lon = floor(lon*10) + 1800
- IRF horizon: Lead 2, Lead 1, Surge, Lag 1, Lag 2, Lag 3
- Surge definition: dfi_combined > EEZ-level median (p50 threshold, same as main spec)
- Deseasonalization: subtract cell × month-of-year mean
- First-difference within cell
- Cell fixed effects via within-cell demeaning
- Clustered SEs by EEZ
"""

import glob
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
VMS_DIR = Path("/Users/chrisruano/Research/Thesis_redux/vms/tracks")
CELL_IDX_DIR = Path("/Users/chrisruano/Research/Thesis_redux/cell_indices_month")
OUTPUT_DIR = Path("/Users/chrisruano/Research/Thesis_redux/analysis/output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_FILE_BYTES = 200  # skip files that are effectively empty (just a header or newline)

# ---------------------------------------------------------------------------
# Step 1: Load VMS cell-month data
# ---------------------------------------------------------------------------

def load_vms_data() -> pd.DataFrame:
    """
    Recursively load all GFW public VMS fishing-effort CSVs.
    Skips files smaller than MIN_FILE_BYTES and any .md files.
    Returns a cell-month aggregation with columns:
      i_lat, i_lon, year, month, vms_hrs
    """
    csv_files = sorted(VMS_DIR.rglob("*.csv"))
    print(f"Found {len(csv_files)} CSV paths under {VMS_DIR}")

    chunks = []
    skipped = 0
    loaded = 0

    for fp in csv_files:
        if os.path.getsize(fp) < MIN_FILE_BYTES:
            skipped += 1
            continue
        try:
            df = pd.read_csv(fp, usecols=["Lat", "Lon", "Time Range", "Apparent Fishing Hours"])
        except Exception as exc:
            print(f"  WARNING: could not read {fp.name}: {exc}")
            skipped += 1
            continue

        # Drop rows with missing coordinates or fishing hours
        df = df.dropna(subset=["Lat", "Lon", "Time Range", "Apparent Fishing Hours"])

        # Grid to integer cell keys matching cell_indices convention:
        #   i_lat = floor(Lat * 10) + 900
        #   i_lon = floor(Lon * 10) + 1800
        df["i_lat"] = (np.floor(df["Lat"] * 10)).astype(int) + 900
        df["i_lon"] = (np.floor(df["Lon"] * 10)).astype(int) + 1800

        # Parse date → extract year and month
        dates = pd.to_datetime(df["Time Range"], format="mixed", errors="coerce")
        df["year"] = dates.dt.year.astype("Int16")
        df["month"] = dates.dt.month.astype("Int8")
        df = df.dropna(subset=["year", "month"])
        df["year"] = df["year"].astype(int)
        df["month"] = df["month"].astype(int)

        chunks.append(
            df[["i_lat", "i_lon", "year", "month", "Apparent Fishing Hours"]]
        )
        loaded += 1

    print(f"  Loaded {loaded} CSV files, skipped {skipped} (empty/unreadable)")

    raw = pd.concat(chunks, ignore_index=True)
    raw.rename(columns={"Apparent Fishing Hours": "vms_hrs"}, inplace=True)

    # Aggregate to cell-month level
    cell_month = (
        raw.groupby(["i_lat", "i_lon", "year", "month"], as_index=False)
        ["vms_hrs"].sum()
    )

    print(f"  VMS raw rows: {len(raw):,}  →  cell-month rows: {len(cell_month):,}")
    print(f"  VMS year range: {cell_month['year'].min()}–{cell_month['year'].max()}")
    print(f"  Unique cells: {cell_month[['i_lat','i_lon']].drop_duplicates().shape[0]:,}")

    return cell_month


# ---------------------------------------------------------------------------
# Step 2: Load cell indices (restricted to VMS years, keep memory low)
# ---------------------------------------------------------------------------

def load_cell_indices(vms_years: set, vms_cell_keys: set) -> pd.DataFrame:
    """
    Stream cell_indices_month parquets for VMS years, keeping ONLY the
    (i_lat, i_lon) cells that appear in the VMS dataset.  This avoids
    loading the full ~70 MB per file into memory.
    """
    needed_cols = [
        "i_lat", "i_lon", "year", "month",
        "dfi_combined", "ais_fishing_hours",
        "distance_to_shore_km", "eez_id",
    ]

    parquets = sorted(CELL_IDX_DIR.glob("cell_indices_*.parquet"))
    print(f"\nFound {len(parquets)} cell_indices parquets; "
          f"filtering to {len(vms_cell_keys):,} VMS cells × {len(vms_years)} years")

    chunks = []
    n_loaded = 0
    for fp in parquets:
        m = re.search(r"cell_indices_(\d{4})(\d{2})\.parquet", fp.name)
        if not m:
            continue
        yr, mo = int(m.group(1)), int(m.group(2))
        if yr not in vms_years:
            continue
        df = pd.read_parquet(fp, columns=needed_cols)
        df["year"]  = yr
        df["month"] = mo
        # Keep only rows whose (i_lat, i_lon) appear in VMS — avoids OOM
        mask = pd.Series(list(zip(df["i_lat"].tolist(), df["i_lon"].tolist()))).isin(vms_cell_keys).values
        df   = df[mask]
        if len(df) > 0:
            chunks.append(df)
        n_loaded += 1
        if n_loaded % 24 == 0:
            print(f"  ... {n_loaded} files processed")

    print(f"  Loaded {n_loaded} files")
    cell_idx = pd.concat(chunks, ignore_index=True)
    print(f"  Cell indices rows after filter: {len(cell_idx):,}")
    return cell_idx


# ---------------------------------------------------------------------------
# Step 3: Build panel
# ---------------------------------------------------------------------------

def build_panel(vms_cm: pd.DataFrame, cell_idx: pd.DataFrame) -> pd.DataFrame:
    """
    Merge VMS and cell indices; apply offshore filter and quality cuts.
    Returns panel ready for IRF estimation.
    """
    print("\nBuilding panel...")

    # Inner merge: only cells/months present in BOTH datasets
    panel = pd.merge(
        vms_cm,
        cell_idx,
        on=["i_lat", "i_lon", "year", "month"],
        how="inner",
    )
    print(f"  After inner merge: {len(panel):,} rows")

    # Offshore filter (same as main spec)
    panel = panel[panel["distance_to_shore_km"] > 100].copy()
    print(f"  After distance>100km filter: {len(panel):,} rows")

    # Drop rows without EEZ assignment or DFI
    panel = panel.dropna(subset=["eez_id", "dfi_combined"])
    print(f"  After dropping null eez_id / dfi_combined: {len(panel):,} rows")

    # Integer cell and time keys
    panel["cell_key"] = panel["i_lat"].astype(np.int64) * 100000 + (
        panel["i_lon"].astype(np.int64) + 1800
    )
    panel["ym"] = panel["year"] * 100 + panel["month"]
    panel["eez_id"] = panel["eez_id"].astype(int)

    panel = panel.sort_values(["cell_key", "ym"]).reset_index(drop=True)

    # Keep only cells with >= 12 months of positive VMS activity
    vms_months_positive = (
        panel[panel["vms_hrs"] > 0]
        .groupby("cell_key")["ym"].count()
        .rename("n_vms_positive")
    )
    panel = panel.merge(vms_months_positive, on="cell_key", how="left")
    panel = panel[panel["n_vms_positive"] >= 12].drop(columns="n_vms_positive")
    print(f"  After keeping cells with >=12 positive VMS months: {len(panel):,} rows")
    print(f"  Unique cells: {panel['cell_key'].nunique():,}")
    print(f"  EEZs covered: {panel['eez_id'].nunique()}")

    # Surge definition: cell-month DFI > EEZ-level median of dfi_combined
    eez_median = (
        panel.groupby("eez_id")["dfi_combined"]
        .median()
        .rename("eez_dfi_median")
    )
    panel = panel.merge(eez_median, on="eez_id", how="left")
    panel["surge"] = (panel["dfi_combined"] > panel["eez_dfi_median"]).astype(np.int8)

    surge_rate = panel["surge"].mean()
    print(f"  Surge rate (should be ~50%): {surge_rate:.1%}")

    return panel


# ---------------------------------------------------------------------------
# Step 4: Distributed-lag IRF
# ---------------------------------------------------------------------------

def cluster_se(X: np.ndarray, y: np.ndarray, resid: np.ndarray,
               cluster_ids: np.ndarray) -> np.ndarray:
    """
    Sandwich clustered standard errors (CR0).
    Returns variance vector for each coefficient.
    """
    XtX_inv = np.linalg.inv(X.T @ X)
    clusters = np.unique(cluster_ids)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for cl in clusters:
        mask = cluster_ids == cl
        Xc = X[mask]
        ec = resid[mask, np.newaxis]
        score = (Xc * ec).sum(axis=0)
        meat += np.outer(score, score)
    vcov = XtX_inv @ meat @ XtX_inv
    return np.sqrt(np.diag(vcov))


def run_irf(panel: pd.DataFrame, dv_col: str, dv_label: str) -> pd.DataFrame:
    """
    Estimate distributed-lag IRF of surge on log-differenced DV.

    Steps:
      1. log1p(clip(dv, lower=0))
      2. Deseasonalize: subtract cell × month mean
      3. First-difference within cell
      4. AR(1) control
      5. Build surge leads/lags: s_{k} for k in [-2,-1,0,1,2,3]
      6. Cell FE via within-cell demeaning
      7. OLS + clustered SEs by EEZ
    """
    print(f"\n{'='*60}")
    print(f"  IRF: {dv_label}")
    print(f"{'='*60}")

    df = panel.copy()

    # ---- 1. log-transform ------------------------------------------------
    df["log_dv"] = np.log1p(df[dv_col].clip(lower=0))

    # ---- 2. Deseasonalize: subtract cell × month-of-year mean -----------
    df["cell_month_mean"] = df.groupby(["cell_key", "month"])["log_dv"].transform("mean")
    df["log_dv_ds"] = df["log_dv"] - df["cell_month_mean"]

    # ---- 3. First-difference within cell ---------------------------------
    df = df.sort_values(["cell_key", "ym"])
    df["d_dv"] = df.groupby("cell_key")["log_dv_ds"].diff()

    # ---- 4. AR(1) control ------------------------------------------------
    df["d_dv_ar1"] = df.groupby("cell_key")["d_dv"].shift(1)

    # ---- 5. Surge leads/lags  -------------------------------------------
    # shift(k): k<0 → future (lead), k>0 → past (lag)
    horizons = [-2, -1, 0, 1, 2, 3]
    horizon_names = {-2: "Lead 2", -1: "Lead 1", 0: "Surge",
                     1: "Lag 1", 2: "Lag 2", 3: "Lag 3"}
    surge_cols = []
    for k in horizons:
        col = f"s_{k}"
        df[col] = df.groupby("cell_key")["surge"].shift(k)
        surge_cols.append(col)

    # ---- Drop rows with any NaN in required columns ----------------------
    required = ["d_dv", "d_dv_ar1"] + surge_cols
    df_clean = df.dropna(subset=required).copy()

    n_obs = len(df_clean)
    n_cells = df_clean["cell_key"].nunique()
    n_eezs = df_clean["eez_id"].nunique()
    print(f"  Estimation sample: {n_obs:,} obs, {n_cells:,} cells, {n_eezs} EEZs")

    # ---- 6. Cell FE via within-cell demeaning ----------------------------
    feature_cols = surge_cols + ["d_dv_ar1"]
    y_raw = df_clean["d_dv"].values
    X_raw = df_clean[feature_cols].values.astype(float)

    # Demean y
    cell_mean_y = df_clean.groupby("cell_key")["d_dv"].transform("mean").values
    y_dm = y_raw - cell_mean_y

    # Demean each X column
    X_dm = np.empty_like(X_raw)
    for j, col in enumerate(feature_cols):
        col_mean = df_clean.groupby("cell_key")[col].transform("mean").values
        X_dm[:, j] = X_raw[:, j] - col_mean

    # ---- 7. OLS ----------------------------------------------------------
    coef, resid_sum_sq, rank, sv = np.linalg.lstsq(X_dm, y_dm, rcond=None)
    resid = y_dm - X_dm @ coef

    cluster_ids = df_clean["eez_id"].values
    se = cluster_se(X_dm, y_dm, resid, cluster_ids)
    t_stats = coef / se

    # Assemble results
    rows = []
    for i, k in enumerate(horizons):
        rows.append({
            "horizon": horizon_names[k],
            "dv": dv_label,
            "beta": float(coef[i]),
            "se": float(se[i]),
            "t": float(t_stats[i]),
            "n_obs": n_obs,
            "n_cells": n_cells,
            "n_eezs": n_eezs,
        })
    # AR(1) coefficient
    rows.append({
        "horizon": "AR(1)",
        "dv": dv_label,
        "beta": float(coef[len(horizons)]),
        "se": float(se[len(horizons)]),
        "t": float(t_stats[len(horizons)]),
        "n_obs": n_obs,
        "n_cells": n_cells,
        "n_eezs": n_eezs,
    })

    result = pd.DataFrame(rows)

    # Print results
    def stars(t):
        a = abs(t)
        if a >= 3.3:  return "***"
        elif a >= 2.0: return "**"
        elif a >= 1.6: return "*"
        else:          return ""

    print(f"\n  {'Horizon':<10} {'β':>10} {'SE':>10} {'t':>8}  Sig")
    print(f"  {'-'*44}")
    for _, row in result.iterrows():
        print(f"  {row['horizon']:<10} {row['beta']:>10.4f} {row['se']:>10.4f} {row['t']:>8.2f}  {stars(row['t'])}")

    return result


# ---------------------------------------------------------------------------
# Step 5: Main — run both and print comparison
# ---------------------------------------------------------------------------

def stars(t: float) -> str:
    a = abs(t)
    if a >= 3.3:   return "***"
    elif a >= 2.0: return "**"
    elif a >= 1.6: return "*"
    else:          return ""


def print_comparison(vms_res: pd.DataFrame, ais_res: pd.DataFrame) -> None:
    """Print a side-by-side comparison table."""
    merged = pd.merge(
        vms_res[["horizon", "beta", "t"]].rename(
            columns={"beta": "vms_beta", "t": "vms_t"}
        ),
        ais_res[["horizon", "beta", "t"]].rename(
            columns={"beta": "ais_beta", "t": "ais_t"}
        ),
        on="horizon",
    )

    print("\n")
    print("=" * 72)
    print("  DISPLACEMENT IRF COMPARISON — VMS vs AIS (identical panel)")
    print("=" * 72)
    print(f"  {'Horizon':<10} {'VMS β':>10} {'VMS t':>8}  {'':4} {'AIS β':>10} {'AIS t':>8}  {''}")
    print(f"  {'-'*68}")
    for _, row in merged.iterrows():
        vms_star = stars(row["vms_t"])
        ais_star = stars(row["ais_t"])
        print(
            f"  {row['horizon']:<10} "
            f"{row['vms_beta']:>10.4f} {row['vms_t']:>8.2f}{vms_star:<4}  "
            f"{row['ais_beta']:>10.4f} {row['ais_t']:>8.2f}{ais_star:<4}"
        )
    print(f"  {'-'*68}")
    print(
        "  * p<0.10  ** p<0.05  *** p<0.01  (two-sided, clustered by EEZ)\n"
    )

    # Highlight key checks
    vms_lag2 = merged.loc[merged["horizon"] == "Lag 2", "vms_beta"].values[0]
    vms_lag2_t = merged.loc[merged["horizon"] == "Lag 2", "vms_t"].values[0]
    ais_lag2 = merged.loc[merged["horizon"] == "Lag 2", "ais_beta"].values[0]
    ais_lag2_t = merged.loc[merged["horizon"] == "Lag 2", "ais_t"].values[0]

    print("  KEY RESULTS:")
    print(f"    VMS Lag 2: β={vms_lag2:.4f}, t={vms_lag2_t:.2f}{stars(vms_lag2_t)}")
    print(f"    AIS Lag 2: β={ais_lag2:.4f}, t={ais_lag2_t:.2f}{stars(ais_lag2_t)}")

    vms_lead2_t = merged.loc[merged["horizon"] == "Lead 2", "vms_t"].values[0]
    vms_lead1_t = merged.loc[merged["horizon"] == "Lead 1", "vms_t"].values[0]
    print(f"\n  PRE-TREND TEST (VMS): Lead 2 t={vms_lead2_t:.2f}, Lead 1 t={vms_lead1_t:.2f}")
    if abs(vms_lead2_t) < 2.0 and abs(vms_lead1_t) < 2.0:
        print("    → Both leads insignificant: pre-trend test PASSES")
    else:
        print("    → At least one lead significant: pre-trend test NOTE CAUTION")
    print()


def main():
    print("=" * 60)
    print("  VMS Cell-Level Displacement IRF")
    print("=" * 60)

    # Step 1: Load VMS
    vms_cm = load_vms_data()

    # Step 2: Load cell indices (VMS years only)
    vms_years = set(vms_cm["year"].unique())
    # Restrict to years covered by cell_indices (2017–2025)
    vms_years = vms_years & set(range(2017, 2026))
    print(f"\nVMS years overlapping cell_indices: {sorted(vms_years)}")
    vms_cm = vms_cm[vms_cm["year"].isin(vms_years)].copy()
    print(f"VMS rows after year filter: {len(vms_cm):,}")

    vms_cell_keys = set(zip(vms_cm["i_lat"].tolist(), vms_cm["i_lon"].tolist()))
    cell_idx = load_cell_indices(vms_years, vms_cell_keys)

    # Step 3: Build panel
    panel = build_panel(vms_cm, cell_idx)

    if len(panel) < 1000:
        print("ERROR: Panel too small (<1000 rows) to estimate IRF. Aborting.")
        sys.exit(1)

    # Step 4 + 5: Run IRF for both outcomes on the IDENTICAL panel
    vms_res = run_irf(panel, "vms_hrs", "VMS")
    ais_res = run_irf(panel, "ais_fishing_hours", "AIS")

    # Print comparison
    print_comparison(vms_res, ais_res)

    # Save combined results
    combined = pd.concat([vms_res, ais_res], ignore_index=True)
    out_path = OUTPUT_DIR / "vms_cell_displacement.parquet"
    combined.to_parquet(out_path, index=False)
    print(f"  Results saved to: {out_path}")

    # Additional summary stats
    print("\n  PANEL SUMMARY:")
    print(f"    Total obs (after all filters): {len(panel):,}")
    print(f"    Unique cells: {panel['cell_key'].nunique():,}")
    print(f"    EEZs: {panel['eez_id'].nunique()}")
    years_in_panel = sorted(panel["year"].unique())
    print(f"    Years: {years_in_panel[0]}–{years_in_panel[-1]}")
    vms_pos = (panel["vms_hrs"] > 0).mean()
    ais_pos = (panel["ais_fishing_hours"] > 0).mean()
    print(f"    Cells with VMS>0: {vms_pos:.1%}")
    print(f"    Cells with AIS>0: {ais_pos:.1%}")


if __name__ == "__main__":
    main()
