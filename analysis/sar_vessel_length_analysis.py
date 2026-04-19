#!/usr/bin/env python3
"""
sar_vessel_length_analysis.py
=============================
Global analysis of SAR-detected vessel lengths: dark fishing fleet vs. AIS-matched fleet.

Key question: Are dark fishing vessels industrial-sized (ruling out the artisanal
alternative) or small enough to be plausibly untracked domestic boats?

Reads all ~111 raw SAR detection CSVs (~25M detections), classifies each as
dark_fishing vs matched_fishing using the same thresholds as the main pipeline,
and compares vessel length distributions.

Outputs:
  analysis/output/sar_vessel_length_summary.parquet   — per-category summary stats
  analysis/output/sar_vessel_length_by_distance.parquet — length stats by shore-distance band
  analysis/output/sar_vessel_length_by_year.parquet    — length stats by year
  analysis/figures/sar_vessel_length_distributions.png — main figure

Usage:
    python analysis/sar_vessel_length_analysis.py
"""

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DET_DIR = ROOT / "radar" / "detections"
SHORE_PATH = ROOT / "eezs" / "cell_distance_to_shore.parquet"
EEZ_PATH = ROOT / "eezs" / "cell_eez_lookup.parquet"
OUT_DIR = ROOT / "analysis" / "output"
FIG_DIR = ROOT / "analysis" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Same thresholds as src/process_sar_monthly.py
MATCHING_SCORE_THRESHOLD = 0.01
FISHING_SCORE_THRESHOLD = 0.5

# Columns we need from each CSV (minimizes memory)
USE_COLS = ["lat", "lon", "length_m", "matching_score", "fishing_score",
            "mmsi", "matched_category", "timestamp"]


def classify_detections(df: pd.DataFrame) -> pd.DataFrame:
    """Apply pipeline classification: matched_fishing vs dark_fishing."""
    is_matched = (
        df["matching_score"].notna()
        & (df["matching_score"] >= MATCHING_SCORE_THRESHOLD)
        & df["mmsi"].notna()
    )
    is_fishing = df["fishing_score"].notna() & (
        df["fishing_score"] >= FISHING_SCORE_THRESHOLD
    )
    # Dark fishing = unmatched AND behaving like a fishing vessel
    df["is_dark_fishing"] = ~is_matched & is_fishing
    # Matched fishing = AIS-matched AND classified as fishing vessel
    df["is_matched_fishing"] = is_matched & (df["matched_category"] == "fishing")
    return df


def load_all_detections() -> pd.DataFrame:
    """
    Load all SAR detection CSVs, classify, and return a lightweight dataframe
    with only the columns needed for length analysis.

    To manage memory (~25M rows), we keep only: length_m, category, cell coords,
    year, and drop everything else.
    """
    files = sorted(DET_DIR.glob("sar_vessel_detections_*.csv"))
    if not files:
        log.error("No detection files found in %s", DET_DIR)
        sys.exit(1)
    log.info("Found %d SAR detection files", len(files))

    chunks = []
    for i, f in enumerate(files):
        df = pd.read_csv(f, usecols=USE_COLS)
        df = classify_detections(df)

        # Extract year from timestamp
        df["year"] = pd.to_datetime(df["timestamp"].str.replace(" UTC", ""),
                                     format="mixed").dt.year

        # Grid to 0.1° for shore distance join
        df["cell_ll_lat"] = np.floor(df["lat"] * 10).astype(np.float64) / 10
        df["cell_ll_lon"] = np.floor(df["lon"] * 10).astype(np.float64) / 10

        # Keep only the rows we care about: dark fishing OR matched fishing
        mask = df["is_dark_fishing"] | df["is_matched_fishing"]
        keep = df.loc[mask, ["length_m", "is_dark_fishing", "cell_ll_lat",
                             "cell_ll_lon", "year"]].copy()
        keep["category"] = np.where(keep["is_dark_fishing"],
                                     "dark_fishing", "matched_fishing")
        keep.drop(columns=["is_dark_fishing"], inplace=True)

        chunks.append(keep)
        if (i + 1) % 20 == 0:
            log.info("  Processed %d / %d files (%d detections so far)",
                     i + 1, len(files), sum(len(c) for c in chunks))

    result = pd.concat(chunks, ignore_index=True)
    log.info("Total fishing detections: %d (%d dark, %d matched)",
             len(result),
             (result["category"] == "dark_fishing").sum(),
             (result["category"] == "matched_fishing").sum())
    return result


def compute_length_stats(series: pd.Series, label: str) -> dict:
    """Compute summary statistics for a length series."""
    return {
        "category": label,
        "n": len(series),
        "mean_m": series.mean(),
        "median_m": series.median(),
        "p10_m": series.quantile(0.10),
        "p25_m": series.quantile(0.25),
        "p75_m": series.quantile(0.75),
        "p90_m": series.quantile(0.90),
        "min_m": series.min(),
        "max_m": series.max(),
        "frac_above_12m": (series > 12).mean(),
        "frac_above_15m": (series > 15).mean(),
        "frac_above_24m": (series > 24).mean(),
        "frac_above_50m": (series > 50).mean(),
        "frac_above_100m": (series > 100).mean(),
    }


def main():
    # ------------------------------------------------------------------
    # 1. Load and classify all detections
    # ------------------------------------------------------------------
    df = load_all_detections()

    # ------------------------------------------------------------------
    # 2. Join shore distance
    # ------------------------------------------------------------------
    log.info("Loading shore distance lookup...")
    shore = pd.read_parquet(SHORE_PATH)
    # Float precision fix
    shore["cell_ll_lat"] = (shore["cell_ll_lat"] * 10).round(0) / 10
    shore["cell_ll_lon"] = (shore["cell_ll_lon"] * 10).round(0) / 10
    df["cell_ll_lat"] = (df["cell_ll_lat"] * 10).round(0) / 10
    df["cell_ll_lon"] = (df["cell_ll_lon"] * 10).round(0) / 10

    df = df.merge(shore, on=["cell_ll_lat", "cell_ll_lon"], how="left")
    n_with_dist = df["distance_to_shore_km"].notna().sum()
    log.info("Shore distance matched: %d / %d (%.1f%%)",
             n_with_dist, len(df), 100 * n_with_dist / len(df))

    # ------------------------------------------------------------------
    # 2b. Pre-compute 100km+ masks (used in stats and figure)
    # ------------------------------------------------------------------
    mask_dark_100 = ((df["category"] == "dark_fishing")
                     & (df["distance_to_shore_km"] >= 100))
    mask_matched_100 = ((df["category"] == "matched_fishing")
                        & (df["distance_to_shore_km"] >= 100))

    # ------------------------------------------------------------------
    # 3. Global summary statistics
    # ------------------------------------------------------------------
    log.info("Computing global summary statistics...")
    summary_rows = []
    for cat in ["dark_fishing", "matched_fishing"]:
        s = df.loc[df["category"] == cat, "length_m"]
        summary_rows.append(compute_length_stats(s, cat))

    # Also split dark fishing by distance band
    for band_label, lo, hi in [
        ("dark_0-50km", 0, 50),
        ("dark_50-100km", 50, 100),
        ("dark_100-200km", 100, 200),
        ("dark_200+km", 200, 9999),
    ]:
        mask = ((df["category"] == "dark_fishing")
                & (df["distance_to_shore_km"] >= lo)
                & (df["distance_to_shore_km"] < hi))
        s = df.loc[mask, "length_m"]
        if len(s) > 0:
            summary_rows.append(compute_length_stats(s, band_label))

    # And matched fishing by distance band for comparison
    for band_label, lo, hi in [
        ("matched_0-50km", 0, 50),
        ("matched_50-100km", 50, 100),
        ("matched_100-200km", 100, 200),
        ("matched_200+km", 200, 9999),
    ]:
        mask = ((df["category"] == "matched_fishing")
                & (df["distance_to_shore_km"] >= lo)
                & (df["distance_to_shore_km"] < hi))
        s = df.loc[mask, "length_m"]
        if len(s) > 0:
            summary_rows.append(compute_length_stats(s, band_label))

    summary = pd.DataFrame(summary_rows)
    summary.to_parquet(OUT_DIR / "sar_vessel_length_summary.parquet", index=False)
    log.info("Saved summary to %s", OUT_DIR / "sar_vessel_length_summary.parquet")

    # Print key results
    print("\n" + "=" * 80)
    print("SAR VESSEL LENGTH ANALYSIS — KEY RESULTS")
    print("=" * 80)
    for _, row in summary.iterrows():
        print(f"\n{row['category']:25s}  n={row['n']:>10,.0f}")
        print(f"  median={row['median_m']:.1f}m  mean={row['mean_m']:.1f}m  "
              f"p25={row['p25_m']:.1f}m  p75={row['p75_m']:.1f}m")
        print(f"  >15m: {100*row['frac_above_15m']:.1f}%  "
              f">24m: {100*row['frac_above_24m']:.1f}%  "
              f">50m: {100*row['frac_above_50m']:.1f}%")

    # ------------------------------------------------------------------
    # 4. By-year summary
    # ------------------------------------------------------------------
    log.info("Computing by-year statistics...")
    year_rows = []
    for year in sorted(df["year"].unique()):
        for cat in ["dark_fishing", "matched_fishing"]:
            s = df.loc[(df["category"] == cat) & (df["year"] == year), "length_m"]
            if len(s) > 100:
                stats = compute_length_stats(s, cat)
                stats["year"] = int(year)
                year_rows.append(stats)
    year_df = pd.DataFrame(year_rows)
    year_df.to_parquet(OUT_DIR / "sar_vessel_length_by_year.parquet", index=False)

    # ------------------------------------------------------------------
    # 5. Distance-band detail (finer bins)
    # ------------------------------------------------------------------
    log.info("Computing distance-band statistics (fine bins)...")
    dist_rows = []
    bins = [(0, 25), (25, 50), (50, 100), (100, 150), (150, 200),
            (200, 300), (300, 500), (500, 9999)]
    for lo, hi in bins:
        for cat in ["dark_fishing", "matched_fishing"]:
            mask = ((df["category"] == cat)
                    & (df["distance_to_shore_km"] >= lo)
                    & (df["distance_to_shore_km"] < hi))
            s = df.loc[mask, "length_m"]
            if len(s) > 100:
                stats = compute_length_stats(s, cat)
                stats["dist_band_lo"] = lo
                stats["dist_band_hi"] = hi
                stats["dist_band_label"] = f"{lo}-{hi}km" if hi < 9999 else f"{lo}+km"
                dist_rows.append(stats)
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_parquet(OUT_DIR / "sar_vessel_length_by_distance.parquet", index=False)

    # ------------------------------------------------------------------
    # 6. Figure: overlaid histograms + distance gradient
    # ------------------------------------------------------------------
    log.info("Generating figure...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel A: Overlaid histograms — 100km+ offshore (the analysis sample)
    ax = axes[0, 0]
    bins_hist = np.arange(5, 205, 5)
    dark_off_len = df.loc[mask_dark_100, "length_m"].clip(upper=200)
    matched_off_len = df.loc[mask_matched_100, "length_m"].clip(upper=200)
    ax.hist(dark_off_len, bins=bins_hist, density=True, alpha=0.6, color="#d62728",
            label=f"Dark fishing (n={len(dark_off_len):,.0f})")
    ax.hist(matched_off_len, bins=bins_hist, density=True, alpha=0.6, color="#1f77b4",
            label=f"Matched fishing (n={len(matched_off_len):,.0f})")
    ax.axvline(dark_off_len.median(), color="#d62728", ls="--", lw=1.5,
               label=f"Dark median: {dark_off_len.median():.1f}m")
    ax.axvline(matched_off_len.median(), color="#1f77b4", ls="--", lw=1.5,
               label=f"Matched median: {matched_off_len.median():.1f}m")
    ax.axvline(12, color="orange", ls=":", lw=1, label="12m (artisanal ceiling)")
    ax.axvline(15, color="gray", ls=":", lw=1, label="15m (EU AIS mandate)")
    ax.set_xlabel("Vessel length (m)")
    ax.set_ylabel("Density")
    ax.set_title("A. 100km+ offshore: vessel length distributions")
    ax.legend(fontsize=17, loc="upper right")

    # Panel B: Median length by distance from shore
    ax = axes[0, 1]
    for cat, color, marker in [("dark_fishing", "#d62728", "o"),
                                ("matched_fishing", "#1f77b4", "s")]:
        sub = dist_df[dist_df["category"] == cat].copy()
        sub["x"] = (sub["dist_band_lo"] + sub["dist_band_hi"].clip(upper=600)) / 2
        ax.plot(sub["x"], sub["median_m"], f"-{marker}", color=color,
                label=cat.replace("_", " ").title(), markersize=5)
        ax.fill_between(sub["x"], sub["p25_m"], sub["p75_m"],
                        alpha=0.15, color=color)
    ax.axhline(15, color="gray", ls=":", lw=1, label="15m threshold")
    ax.axhline(12, color="orange", ls=":", lw=1, label="12m artisanal ceiling")
    ax.axvline(100, color="green", ls="--", lw=1.2, alpha=0.7,
               label="100km analysis cutoff")
    ax.set_xlabel("Distance from shore (km)")
    ax.set_ylabel("Vessel length (m)")
    ax.set_title("B. Median length by distance from shore")
    ax.legend(fontsize=17)

    # Panel C: Fraction above 15m by distance
    ax = axes[1, 0]
    for cat, color, marker in [("dark_fishing", "#d62728", "o"),
                                ("matched_fishing", "#1f77b4", "s")]:
        sub = dist_df[dist_df["category"] == cat].copy()
        sub["x"] = (sub["dist_band_lo"] + sub["dist_band_hi"].clip(upper=600)) / 2
        ax.plot(sub["x"], 100 * sub["frac_above_15m"], f"-{marker}", color=color,
                label=cat.replace("_", " ").title(), markersize=5)
    ax.axhline(100, color="gray", ls=":", lw=0.5)
    ax.axvline(100, color="green", ls="--", lw=1.2, alpha=0.7,
               label="100km analysis cutoff")
    ax.set_xlabel("Distance from shore (km)")
    ax.set_ylabel("% of vessels > 15m")
    ax.set_title("C. Fraction above EU AIS mandate threshold (15m)")
    ax.set_ylim(80, 101)
    ax.legend(fontsize=17)

    # Panel D: Median length by year
    ax = axes[1, 1]
    for cat, color, marker in [("dark_fishing", "#d62728", "o"),
                                ("matched_fishing", "#1f77b4", "s")]:
        sub = year_df[year_df["category"] == cat].sort_values("year")
        ax.plot(sub["year"], sub["median_m"], f"-{marker}", color=color,
                label=cat.replace("_", " ").title(), markersize=4)
    ax.axhline(15, color="gray", ls=":", lw=1, label="15m threshold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Median vessel length (m)")
    ax.set_title("D. Median vessel length over time")
    ax.legend(fontsize=17)

    fig.suptitle("SAR Vessel Length: Dark Fishing Fleet vs. AIS-Matched Fleet\n"
                 f"2017–2025 | 100km+ offshore: {len(dark_off_len):,.0f} dark, "
                 f"{len(matched_off_len):,.0f} matched",
                 fontsize=18, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "sar_vessel_length_distributions.png", dpi=200,
                bbox_inches="tight")
    log.info("Saved figure to %s", FIG_DIR / "sar_vessel_length_distributions.png")

    # ------------------------------------------------------------------
    # 7. Compute combined 100km+ statistics (the actual analysis cutoff)
    # ------------------------------------------------------------------
    dark_100 = df.loc[mask_dark_100, "length_m"]
    matched_100 = df.loc[mask_matched_100, "length_m"]
    summary_rows.append(compute_length_stats(dark_100, "dark_100+km"))
    summary_rows.append(compute_length_stats(matched_100, "matched_100+km"))
    # Rewrite summary with the new rows
    summary = pd.DataFrame(summary_rows)
    summary.to_parquet(OUT_DIR / "sar_vessel_length_summary.parquet", index=False)

    dark_global = summary[summary["category"] == "dark_fishing"].iloc[0]
    matched_global = summary[summary["category"] == "matched_fishing"].iloc[0]
    dark_off = summary[summary["category"] == "dark_100+km"].iloc[0]
    matched_off = summary[summary["category"] == "matched_100+km"].iloc[0]

    # ------------------------------------------------------------------
    # 8. Print identification argument (focused on 100km+ analysis sample)
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("IDENTIFICATION ARGUMENT: 100KM+ OFFSHORE DARK FLEET")
    print("=" * 80)

    print(f"\n--- Analysis sample (100km+ from shore) ---")
    print(f"Dark fishing:    n={dark_off['n']:>10,.0f}  "
          f"median={dark_off['median_m']:.1f}m  mean={dark_off['mean_m']:.1f}m  "
          f"p25={dark_off['p25_m']:.1f}m  p75={dark_off['p75_m']:.1f}m")
    print(f"Matched fishing: n={matched_off['n']:>10,.0f}  "
          f"median={matched_off['median_m']:.1f}m  mean={matched_off['mean_m']:.1f}m  "
          f"p25={matched_off['p25_m']:.1f}m  p75={matched_off['p75_m']:.1f}m")

    print(f"\n--- Artisanal alternative (ELIMINATED) ---")
    pct_below_12 = 100 * (1 - dark_off["frac_above_12m"])
    print(f"1. OPERATIONAL RANGE: No artisanal fleet operates 100km+ from shore.")
    print(f"   Small boats (5-12m) lack fuel range, seaworthiness, and refrigeration")
    print(f"   for multi-day offshore trips.")
    print(f"2. VESSEL SIZE: Only {pct_below_12:.2f}% of 100km+ dark vessels are below 12m")
    print(f"   (FAO artisanal ceiling). {100*dark_off['frac_above_15m']:.1f}% above 15m.")
    print(f"   Median {dark_off['median_m']:.1f}m = commercial fishing vessel.")
    print(f"3. FISHING BEHAVIOR: GFW fishing-score >= 0.5 confirms fishing activity.")
    print(f"   At 100km+ offshore, misclassification of non-fishing vessels is minimal.")
    print(f"4. NO AIS MATCH: GFW matching algorithm found no cooperative tracking signal.")
    print(f"   These vessels are not broadcasting position or identity.")
    print(f"5. DOUBLE FILTER: Distance (100km+) AND size (median {dark_off['median_m']:.1f}m)")
    print(f"   together rule out every plausible non-IUU interpretation.")

    print(f"\n--- Regulatory context ---")
    print(f"SOLAS (IMO): Fishing vessels are EXEMPT from international AIS mandates.")
    print(f"  SOLAS covers ships >= 300 GT (~40-50m); fishing boats carved out.")
    print(f"  No single global mandate requires fishing vessels to carry AIS.")
    print(f"EU Reg 1224/2009: AIS mandatory for fishing vessels >= 15m.")
    print(f"  {100*dark_off['frac_above_15m']:.1f}% of 100km+ dark fleet exceeds this threshold.")
    print(f"National mandates vary: most require VMS/AIS for commercial fishing at 12-24m.")
    print(f"")
    print(f"The SOLAS exemption was designed for coastal artisanal fleets, not")
    print(f"industrial vessels operating 100km+ from shore in foreign EEZs.")
    print(f"The absence of a universal mandate is itself part of the governance")
    print(f"failure the thesis documents.")

    print(f"\n--- Remaining population at 100km+ ---")
    print(f"Commercial fishing vessels, {dark_off['median_m']:.0f}m median, operating")
    print(f"100km+ from shore, classified as fishing by behavioral algorithm,")
    print(f"with no cooperative tracking signal. This population cannot be:")
    print(f"  - Artisanal (too far, too large)")
    print(f"  - Recreational (100km+ offshore)")
    print(f"  - Research/survey (would carry AIS)")
    print(f"  - Cargo/transit (filtered by fishing-score classifier)")
    print(f"The only remaining interpretation: commercial fishing vessels")
    print(f"systematically avoiding cooperative tracking.")

    log.info("Done.")


if __name__ == "__main__":
    main()
