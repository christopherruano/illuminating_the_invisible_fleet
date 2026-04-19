#!/usr/bin/env python3
"""
build_cell_indices.py
======================
Constructs two cell-month indices from satellite dark detection grids:

1. Dark Fishing Intensity (DFI) — SAR + VIIRS
   Bayesian-smoothed detection rates, log-transformed, z-scored per month,
   combined as exposure-weighted mean.

2. Untracked Vessel Presence (UVP) — Sentinel-2 only
   Bayesian-smoothed dark vessel rate, residualized against commercial
   shipping density and distance-to-shore bands via OLS.

Methodological rationale:
  SAR and VIIRS detect *fishing* activity (fishing_score, VBD composites).
  S2 detects *all* unmatched vessel presence (no fishing classifier).
  Combining them contaminates fishing signals with shipping lane noise.
  The two-index framework separates these concepts and residualizes UVP
  against known shipping lanes.

Inputs:
  - viirs_monthly_grid/viirs_cell_month_YYYYMM.parquet
  - sar_monthly_grid/sar_cell_month_YYYYMM.parquet
  - optical_monthly_grid/optical_cell_month_YYYYMM.parquet
  - eezs/cell_ship_density.parquet (static, from process_ship_density.py)
  - eezs/cell_distance_to_shore.parquet (static)
  - eezs/cell_eez_lookup.parquet (static)

Output: cell_indices_month/cell_indices_YYYYMM.parquet
  One file per month with DFI, UVP, and all raw inputs + covariates.

Usage:
    python3 src/build_cell_indices.py
    python3 src/build_cell_indices.py --months 201901 201902
    python3 src/build_cell_indices.py --skip-existing
    python3 src/build_cell_indices.py --dry-run
    python3 src/build_cell_indices.py --output-combined
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

VIIRS_DIR = PROJECT_ROOT / "viirs_monthly_grid"
SAR_DIR = PROJECT_ROOT / "sar_monthly_grid"
OPTICAL_DIR = PROJECT_ROOT / "optical_monthly_grid"
OUTPUT_DIR = PROJECT_ROOT / "cell_indices_month"

SHIP_DENSITY_PATH = PROJECT_ROOT / "eezs" / "cell_ship_density.parquet"
DISTANCE_PATH = PROJECT_ROOT / "eezs" / "cell_distance_to_shore.parquet"
EEZ_PATH = PROJECT_ROOT / "eezs" / "cell_eez_lookup.parquet"

# Bayesian prior: Beta(1,1) → add-one smoothing
ALPHA = 1
BETA = 1

# Small constant for log transforms (avoids log(0) in OLS)
EPSILON = 1e-6

# Shore distance band thresholds (km)
SHORE_BANDS = [
    (0, 10, "0-10km"),
    (10, 50, "10-50km"),
    (50, 100, "50-100km"),
    (100, np.inf, "100km+"),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Integer grid key helpers
# ---------------------------------------------------------------------------

def add_grid_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Add integer grid keys (i_lat, i_lon) from float cell_ll_lat/cell_ll_lon."""
    df["i_lat"] = np.floor((df["cell_ll_lat"].values + 90.0) * 10.0).astype(np.int32)
    df["i_lon"] = np.floor((df["cell_ll_lon"].values + 180.0) * 10.0).astype(np.int32)
    return df


def derive_display_coords(df: pd.DataFrame) -> pd.DataFrame:
    """Compute cell_ll_lat/lon from integer grid keys."""
    df["cell_ll_lat"] = (df["i_lat"].values / 10.0 - 90.0).round(1)
    df["cell_ll_lon"] = (df["i_lon"].values / 10.0 - 180.0).round(1)
    return df


# ---------------------------------------------------------------------------
# Static covariate loading
# ---------------------------------------------------------------------------

def load_ship_density() -> pd.DataFrame:
    """Load ship density with integer grid keys."""
    if not SHIP_DENSITY_PATH.exists():
        log.warning("Ship density file not found: %s — UVP residualization disabled",
                    SHIP_DENSITY_PATH)
        return None
    df = pd.read_parquet(SHIP_DENSITY_PATH)
    # File already has i_lat, i_lon from process_ship_density.py
    if "i_lat" not in df.columns:
        df = add_grid_keys(df)
    return df[["i_lat", "i_lon", "sd_global", "sd_fishing",
               "sd_nonfishing", "sd_commercial"]]


def load_distance() -> pd.DataFrame:
    """Load distance-to-shore with integer grid keys and shore bands."""
    if not DISTANCE_PATH.exists():
        log.warning("Distance file not found: %s", DISTANCE_PATH)
        return None
    df = pd.read_parquet(DISTANCE_PATH)
    df = add_grid_keys(df)

    # Assign shore bands
    dist = df["distance_to_shore_km"].values
    bands = np.full(len(df), "", dtype=object)
    for lo, hi, label in SHORE_BANDS:
        mask = (dist >= lo) & (dist < hi)
        bands[mask] = label
    df["shore_band"] = bands

    return df[["i_lat", "i_lon", "distance_to_shore_km", "shore_band"]]


def load_eez() -> pd.DataFrame:
    """Load EEZ lookup with integer grid keys."""
    if not EEZ_PATH.exists():
        log.warning("EEZ lookup not found: %s", EEZ_PATH)
        return None
    df = pd.read_parquet(EEZ_PATH,
                         columns=["cell_ll_lat", "cell_ll_lon",
                                  "eez_id", "eez_name", "iso_sov"])
    df = add_grid_keys(df)
    return df[["i_lat", "i_lon", "eez_id", "eez_name", "iso_sov"]]


# ---------------------------------------------------------------------------
# Month discovery
# ---------------------------------------------------------------------------

def discover_months() -> list[str]:
    """Find all YYYYMM strings with data in any sensor directory."""
    months = set()
    for d, pattern in [
        (VIIRS_DIR, "viirs_cell_month_*.parquet"),
        (SAR_DIR, "sar_cell_month_*.parquet"),
        (OPTICAL_DIR, "optical_cell_month_*.parquet"),
    ]:
        if d.exists():
            for f in d.glob(pattern):
                # Extract YYYYMM from filename
                stem = f.stem
                yyyymm = stem.split("_")[-1]
                if len(yyyymm) == 6 and yyyymm.isdigit():
                    months.add(yyyymm)
    return sorted(months)


# ---------------------------------------------------------------------------
# Load sensor parquets for one month
# ---------------------------------------------------------------------------

def load_viirs(yyyymm: str) -> pd.DataFrame | None:
    """Load VIIRS cell-month parquet, add grid keys, select relevant columns."""
    path = VIIRS_DIR / f"viirs_cell_month_{yyyymm}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path, columns=[
        "cell_ll_lat", "cell_ll_lon", "n_detect_sum", "cvg_sum",
    ])
    df = add_grid_keys(df)
    # Only keep observed cells (cvg > 0)
    df = df[df["cvg_sum"] > 0].copy()
    return df[["i_lat", "i_lon", "n_detect_sum", "cvg_sum"]]


def load_sar(yyyymm: str) -> pd.DataFrame | None:
    """Load SAR cell-month parquet, add grid keys, select relevant columns."""
    path = SAR_DIR / f"sar_cell_month_{yyyymm}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path, columns=[
        "cell_ll_lat", "cell_ll_lon", "n_detect_dark_fishing", "n_scenes",
    ])
    df = add_grid_keys(df)
    # Only keep observed cells (n_scenes > 0)
    df = df[df["n_scenes"] > 0].copy()
    return df[["i_lat", "i_lon", "n_detect_dark_fishing", "n_scenes"]]


def load_optical(yyyymm: str) -> pd.DataFrame | None:
    """Load optical cell-month parquet, add grid keys, select relevant columns."""
    path = OPTICAL_DIR / f"optical_cell_month_{yyyymm}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path, columns=[
        "cell_ll_lat", "cell_ll_lon",
        "s2_detect_dark_vessel", "s2_effective_cov",
    ])
    df = add_grid_keys(df)
    # Only keep observed cells (effective_cov > 0)
    df = df[df["s2_effective_cov"] > 0].copy()
    return df[["i_lat", "i_lon", "s2_detect_dark_vessel", "s2_effective_cov"]]


# ---------------------------------------------------------------------------
# DFI computation
# ---------------------------------------------------------------------------

def compute_dfi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Dark Fishing Intensity from SAR + VIIRS columns in df.

    Bayesian smoothed intensity (α=1, β=1):
        λ = (detections + 1) / (exposure + 1)

    Per-sensor: log-transform → z-score (within month's observed cells)
    Combined: exposure-weighted average of z-scores

    Mutates df in place and returns it.
    """
    # --- SAR ---
    has_sar = df["n_scenes"].notna() & (df["n_scenes"] > 0)
    df["dfi_sar_intensity"] = np.where(
        has_sar,
        (df["n_detect_dark_fishing"].fillna(0) + ALPHA) / (df["n_scenes"] + BETA),
        np.nan,
    ).astype(np.float32)

    # --- VIIRS ---
    has_viirs = df["cvg_sum"].notna() & (df["cvg_sum"] > 0)
    df["dfi_viirs_intensity"] = np.where(
        has_viirs,
        (df["n_detect_sum"].fillna(0) + ALPHA) / (df["cvg_sum"] + BETA),
        np.nan,
    ).astype(np.float32)

    # --- Z-scores per sensor ---
    for col_intensity, col_z, mask in [
        ("dfi_sar_intensity", "dfi_sar_z", has_sar),
        ("dfi_viirs_intensity", "dfi_viirs_z", has_viirs),
    ]:
        vals = df.loc[mask, col_intensity].values.astype(np.float64)
        log_vals = np.log(vals)
        mu = np.mean(log_vals)
        sigma = np.std(log_vals, ddof=1) if len(log_vals) > 1 else 1.0
        # Avoid division by zero if all values are identical
        if sigma < 1e-10:
            sigma = 1.0
        z_all = np.full(len(df), np.nan, dtype=np.float64)
        z_all[mask.values] = (log_vals - mu) / sigma
        df[col_z] = z_all.astype(np.float32)

    # --- Number of contributing sensors ---
    df["dfi_n_sources"] = (has_sar.astype(np.int8) + has_viirs.astype(np.int8))

    # --- Exposure-weighted combination ---
    # Weights = exposure, capped at 95th percentile to prevent domination
    sar_exp = df["n_scenes"].fillna(0).values.astype(np.float64)
    viirs_exp = df["cvg_sum"].fillna(0).values.astype(np.float64)

    # Cap at 95th percentile of observed values
    if has_sar.any():
        sar_cap = np.percentile(sar_exp[has_sar.values], 95)
        sar_exp = np.minimum(sar_exp, sar_cap)
    if has_viirs.any():
        viirs_cap = np.percentile(viirs_exp[has_viirs.values], 95)
        viirs_exp = np.minimum(viirs_exp, viirs_cap)

    # Zero out weights for unobserved sensors
    sar_exp[~has_sar.values] = 0
    viirs_exp[~has_viirs.values] = 0

    sar_z = df["dfi_sar_z"].fillna(0).values.astype(np.float64)
    viirs_z = df["dfi_viirs_z"].fillna(0).values.astype(np.float64)

    weighted_sum = sar_exp * sar_z + viirs_exp * viirs_z
    weight_total = sar_exp + viirs_exp

    with np.errstate(divide="ignore", invalid="ignore"):
        dfi = np.where(weight_total > 0, weighted_sum / weight_total, np.nan)
    df["dfi_combined"] = dfi.astype(np.float32)

    return df


# ---------------------------------------------------------------------------
# UVP computation
# ---------------------------------------------------------------------------

def compute_uvp(df: pd.DataFrame, ship_density: pd.DataFrame | None) -> pd.DataFrame:
    """
    Compute Untracked Vessel Presence from S2 columns in df.

    Smoothed intensity: λ_s2 = (dark_vessel + 1) / (effective_cov + 1)
    Residualized: OLS of log(λ_s2) ~ log(sd_commercial + 1) + shore_band dummies
    UVP_excess = residual from OLS

    Mutates df in place and returns it.
    """
    has_s2 = df["s2_effective_cov"].notna() & (df["s2_effective_cov"] > 0)

    # Smoothed intensity
    df["uvp_s2_intensity"] = np.where(
        has_s2,
        (df["s2_detect_dark_vessel"].fillna(0) + ALPHA) / (df["s2_effective_cov"] + BETA),
        np.nan,
    ).astype(np.float32)

    df["uvp_observed"] = has_s2

    # Residualization requires ship density and distance data
    if ship_density is None or "sd_commercial" not in df.columns:
        log.warning("  Ship density not available — skipping UVP residualization")
        df["uvp_excess"] = np.nan
        return df

    if "shore_band" not in df.columns:
        log.warning("  Distance data not available — skipping UVP residualization")
        df["uvp_excess"] = np.nan
        return df

    # Build OLS subset: observed S2 + has ship density + has distance
    ols_mask = (
        has_s2
        & df["sd_commercial"].notna()
        & df["distance_to_shore_km"].notna()
    )
    n_ols = ols_mask.sum()

    if n_ols < 50:
        log.warning("  Only %d cells for OLS — too few, skipping residualization", n_ols)
        df["uvp_excess"] = np.nan
        return df

    # Dependent variable: log(λ_s2 + ε)
    y = np.log(df.loc[ols_mask, "uvp_s2_intensity"].values.astype(np.float64) + EPSILON)

    # Regressor 1: log(sd_commercial + 1)
    x_shipping = np.log1p(df.loc[ols_mask, "sd_commercial"].values.astype(np.float64))

    # Regressor 2-4: shore band dummies (reference category = "100km+")
    shore_vals = df.loc[ols_mask, "shore_band"].values
    x_shore_0_10 = (shore_vals == "0-10km").astype(np.float64)
    x_shore_10_50 = (shore_vals == "10-50km").astype(np.float64)
    x_shore_50_100 = (shore_vals == "50-100km").astype(np.float64)

    # Design matrix: [intercept, log_shipping, shore_0_10, shore_10_50, shore_50_100]
    X = np.column_stack([
        np.ones(n_ols),
        x_shipping,
        x_shore_0_10,
        x_shore_10_50,
        x_shore_50_100,
    ])

    # OLS via normal equations: β = (X'X)^(-1) X'y
    try:
        beta, residuals, rank, sv = np.linalg.lstsq(X, y, rcond=None)
    except np.linalg.LinAlgError:
        log.warning("  OLS failed (singular matrix) — skipping residualization")
        df["uvp_excess"] = np.nan
        return df

    y_hat = X @ beta
    resid = y - y_hat

    log.info("  UVP OLS: n=%d, R²=%.3f", n_ols,
             1 - np.sum(resid**2) / np.sum((y - y.mean())**2))
    log.info("  OLS coefficients: intercept=%.3f, log_sd_commercial=%.3f, "
             "shore_0-10=%.3f, shore_10-50=%.3f, shore_50-100=%.3f",
             beta[0], beta[1], beta[2], beta[3], beta[4])

    # Store residuals as uvp_excess
    uvp_excess = np.full(len(df), np.nan, dtype=np.float64)
    uvp_excess[ols_mask.values] = resid
    df["uvp_excess"] = uvp_excess.astype(np.float32)

    return df


# ---------------------------------------------------------------------------
# Process one month
# ---------------------------------------------------------------------------

def process_month(
    yyyymm: str,
    ship_density: pd.DataFrame | None,
    distance: pd.DataFrame | None,
    eez: pd.DataFrame | None,
    output_dir: Path,
    dry_run: bool = False,
) -> Path | None:
    """Process a single month: load sensors, compute DFI + UVP, join covariates, save."""
    year = int(yyyymm[:4])
    month = int(yyyymm[4:6])
    label = f"{year}-{month:02d}"
    out_path = output_dir / f"cell_indices_{yyyymm}.parquet"

    # Load sensor data
    viirs = load_viirs(yyyymm)
    sar = load_sar(yyyymm)
    optical = load_optical(yyyymm)

    n_viirs = len(viirs) if viirs is not None else 0
    n_sar = len(sar) if sar is not None else 0
    n_optical = len(optical) if optical is not None else 0

    if n_viirs == 0 and n_sar == 0 and n_optical == 0:
        log.info("Skipping %s — no sensor data", label)
        return None

    if dry_run:
        log.info("[DRY RUN] %s: VIIRS=%s, SAR=%s, S2=%s → %s",
                 label, f"{n_viirs:,}", f"{n_sar:,}", f"{n_optical:,}",
                 out_path.name)
        return None

    log.info("=" * 60)
    log.info("Processing %s: VIIRS=%s SAR=%s S2=%s",
             label, f"{n_viirs:,}", f"{n_sar:,}", f"{n_optical:,}")
    t0 = time.time()

    # --- Outer merge all sensors on (i_lat, i_lon) ---
    dfs = []
    if viirs is not None:
        dfs.append(viirs)
    if sar is not None:
        dfs.append(sar)
    if optical is not None:
        dfs.append(optical)

    df = dfs[0]
    for other in dfs[1:]:
        df = df.merge(other, on=["i_lat", "i_lon"], how="outer")

    # Ensure all expected sensor columns exist (fill with NaN for missing sensors)
    for col in ["n_detect_sum", "cvg_sum", "n_detect_dark_fishing", "n_scenes",
                "s2_detect_dark_vessel", "s2_effective_cov"]:
        if col not in df.columns:
            df[col] = np.nan

    log.info("  Merged grid: %s cells", f"{len(df):,}")

    # --- Add display coordinates ---
    df = derive_display_coords(df)

    # --- Temporal columns ---
    df["year"] = np.int16(year)
    df["month"] = np.int8(month)
    df["month_start"] = pd.Timestamp(year, month, 1)

    # --- Join static covariates ---
    if ship_density is not None:
        df = df.merge(ship_density, on=["i_lat", "i_lon"], how="left")
        join_rate = df["sd_global"].notna().mean()
        log.info("  Ship density join: %.1f%%", join_rate * 100)

    if distance is not None:
        df = df.merge(distance, on=["i_lat", "i_lon"], how="left")
        join_rate = df["distance_to_shore_km"].notna().mean()
        log.info("  Distance join: %.1f%%", join_rate * 100)

    if eez is not None:
        df = df.merge(eez, on=["i_lat", "i_lon"], how="left")
        join_rate = df["eez_id"].notna().mean()
        log.info("  EEZ join: %.1f%%", join_rate * 100)

    # --- Compute DFI ---
    df = compute_dfi(df)

    # --- Compute UVP ---
    df = compute_uvp(df, ship_density)

    # --- AIS placeholders (future) ---
    df["ais_fishing_hours"] = np.nan
    df["ais_total_hours"] = np.nan

    # --- Column ordering ---
    col_order = [
        # Grid keys
        "i_lat", "i_lon", "cell_ll_lat", "cell_ll_lon",
        # Temporal
        "year", "month", "month_start",
        # VIIRS raw
        "n_detect_sum", "cvg_sum",
        # SAR raw
        "n_detect_dark_fishing", "n_scenes",
        # S2 raw
        "s2_detect_dark_vessel", "s2_effective_cov",
        # DFI
        "dfi_sar_intensity", "dfi_viirs_intensity",
        "dfi_sar_z", "dfi_viirs_z",
        "dfi_n_sources", "dfi_combined",
        # UVP
        "uvp_s2_intensity", "uvp_excess", "uvp_observed",
        # Ship density
        "sd_global", "sd_fishing", "sd_nonfishing", "sd_commercial",
        # Distance
        "distance_to_shore_km", "shore_band",
        # EEZ
        "eez_id", "eez_name", "iso_sov",
        # AIS placeholders
        "ais_fishing_hours", "ais_total_hours",
    ]
    present_cols = [c for c in col_order if c in df.columns]
    df = df[present_cols]

    # --- QA ---
    if "dfi_combined" in df.columns:
        dfi_valid = df["dfi_combined"].dropna()
        if len(dfi_valid) > 0:
            log.info("  DFI QA: n=%s, mean=%.3f, sd=%.3f",
                     f"{len(dfi_valid):,}", dfi_valid.mean(), dfi_valid.std())

    if "uvp_excess" in df.columns:
        uvp_valid = df["uvp_excess"].dropna()
        if len(uvp_valid) > 0:
            log.info("  UVP QA: n=%s, mean=%.3f, sd=%.3f",
                     f"{len(uvp_valid):,}", uvp_valid.mean(), uvp_valid.std())

    # --- Save ---
    df.to_parquet(out_path, index=False, engine="pyarrow")
    log.info("  Saved %s (%s rows, %.1f MB, %.1f s)",
             out_path.name, f"{len(df):,}",
             out_path.stat().st_size / 1e6, time.time() - t0)

    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build cell-month DFI + UVP indices from satellite grids"
    )
    parser.add_argument(
        "--months", nargs="+", default=None,
        help="Process specific months (YYYYMM), e.g. --months 201901 201902",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help=f"Output directory (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip months that already have output parquets",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be processed without executing",
    )
    parser.add_argument(
        "--output-combined", action="store_true",
        help="Also write a single combined parquet with all months",
    )
    args = parser.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Discover months
    if args.months:
        months = sorted(args.months)
    else:
        months = discover_months()

    if not months:
        log.warning("No processable months found")
        return

    log.info("Found %d months to process: %s ... %s", len(months), months[0], months[-1])

    # Load static covariates once
    log.info("Loading static covariates ...")
    ship_density = load_ship_density()
    distance = load_distance()
    eez = load_eez()

    if ship_density is not None:
        log.info("  Ship density: %s cells", f"{len(ship_density):,}")
    if distance is not None:
        log.info("  Distance: %s cells", f"{len(distance):,}")
    if eez is not None:
        log.info("  EEZ: %s cells", f"{len(eez):,}")

    # Process each month
    processed = []
    for yyyymm in months:
        out_path = args.output_dir / f"cell_indices_{yyyymm}.parquet"
        if args.skip_existing and out_path.exists():
            log.info("Skipping %s-%s (output exists)", yyyymm[:4], yyyymm[4:])
            processed.append(out_path)
            continue

        result = process_month(
            yyyymm, ship_density, distance, eez,
            args.output_dir, dry_run=args.dry_run,
        )
        if result:
            processed.append(result)

    # Summary
    parquets = sorted(args.output_dir.glob("cell_indices_*.parquet"))
    log.info("=" * 60)
    log.info("Done. %d monthly index parquets in %s", len(parquets), args.output_dir)
    if parquets:
        total_size = sum(p.stat().st_size for p in parquets)
        log.info("Total output size: %.1f MB", total_size / 1e6)

    # Optionally combine all months into one file
    if args.output_combined and parquets and not args.dry_run:
        log.info("Writing combined output ...")
        frames = [pd.read_parquet(p) for p in parquets]
        combined = pd.concat(frames, ignore_index=True)
        combined_path = args.output_dir / "cell_indices_all.parquet"
        combined.to_parquet(combined_path, index=False, engine="pyarrow")
        log.info("  Saved %s (%s rows, %.1f MB)",
                 combined_path.name, f"{len(combined):,}",
                 combined_path.stat().st_size / 1e6)

    elapsed = time.time() - t0
    log.info("Total time: %.1f min", elapsed / 60)


if __name__ == "__main__":
    main()
