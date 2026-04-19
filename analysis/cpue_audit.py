"""
CPUE Audit & Calibration for Chinese DWF Economic Cost Estimates
=================================================================

Problem:
  CPUE_i = SAU_catch_tonnes_i / AIS_fishing_hours_i
  SAU catch includes ALL sectors (artisanal, small-scale, industrial)
  AIS hours only cover industrial vessels with transponders
  => In developing EEZs with low AIS coverage, CPUE is inflated by 10-100x

This script:
  Step 1: Load and diagnose current CPUE values
  Step 2: Check SAU data for sector breakdowns (spoiler: none available)
  Step 3: Literature-based CPUE benchmarking
  Step 4: Compute corrected CPUE using multiple methods
  Step 5: Recompute total catch/revenue with corrected CPUE, compare old vs new

Output: analysis/output/cpue_audit.parquet

Run:
    python3 -m analysis.cpue_audit
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = Path(__file__).resolve().parent / "output"
OUTPUT.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Literature CPUE benchmarks (tonnes per hour of active fishing)
# ---------------------------------------------------------------------------
# Sources: FAO Technical Papers, Sala et al. (2018), Pauly & Zeller (2016),
# GFW 2023 fishing effort report, Tickler et al. (2018)
CPUE_BENCHMARKS = {
    "Trawl (demersal, tropical)":       (0.05, 0.20),
    "Trawl (demersal, temperate)":      (0.03, 0.15),
    "Purse seine (small pelagics)":     (0.10, 0.50),
    "Purse seine (tuna)":               (0.10, 0.40),
    "Squid jigger":                     (0.02, 0.10),
    "Longline (tuna)":                  (0.01, 0.05),
    "Longline (demersal)":              (0.01, 0.04),
    "Gillnet":                          (0.02, 0.08),
    "Pole and line":                    (0.05, 0.15),
}

# Species-category to gear-type CPUE mapping (best estimate for Chinese DWF)
# Chinese DWF primarily uses trawl, squid jig, longline, and purse seine
SPECIES_CPUE_MAP = {
    "Small pelagics": 0.15,    # Purse seine average
    "Tuna":           0.08,    # Mix of purse seine and longline
    "Crustaceans":    0.05,    # Trawl (lower end: shrimp trawl is inefficient)
    "Molluscs":       0.06,    # Squid jigger average
    "Demersal":       0.08,    # Trawl average
    "Other":          0.08,    # Weighted average of above
}

# Global cap: the maximum CPUE that is physically plausible for any fishery
# even the most productive purse seine in an upwelling zone
CPUE_ABSOLUTE_MAX = 0.50  # tonnes/hour


def load_data() -> dict:
    """Load all required datasets."""
    log.info("Loading data...")

    dwf = pd.read_parquet(OUTPUT / "chinese_dwf_catch_estimate.parquet")
    log.info("  DWF catch estimate: %d EEZs", len(dwf))

    ais = pd.read_parquet(PROJECT_ROOT / "ais_eez_month.parquet")
    log.info("  AIS: %d rows, %d EEZs", len(ais), ais["eez_id"].nunique())

    sau = pd.read_parquet(PROJECT_ROOT / "prices" / "sau_exvessel_prices.parquet")
    log.info("  SAU prices: %d rows", len(sau))

    # Load species profiles if available
    species_path = OUTPUT / "species_profiles.parquet"
    if species_path.exists():
        species = pd.read_parquet(species_path)
        log.info("  Species profiles: %d rows", len(species))
    else:
        species = pd.DataFrame()
        log.warning("  No species profiles found")

    return {"dwf": dwf, "ais": ais, "sau": sau, "species": species}


# =========================================================================
# Step 1: Diagnose current CPUE values
# =========================================================================
def step1_diagnose_cpue(data: dict) -> None:
    """Print distribution of current CPUE values and flag implausible ones."""
    dwf = data["dwf"]

    print("\n" + "=" * 100)
    print("STEP 1: CURRENT CPUE DISTRIBUTION (tonnes per fishing hour)")
    print("=" * 100)

    cpue = dwf["cpue_capped"]
    print(f"\n  N EEZs:    {len(cpue)}")
    print(f"  Min:       {cpue.min():.4f}")
    print(f"  P25:       {cpue.quantile(0.25):.4f}")
    print(f"  Median:    {cpue.median():.4f}")
    print(f"  P75:       {cpue.quantile(0.75):.4f}")
    print(f"  Max:       {cpue.max():.4f}")
    print(f"  Mean:      {cpue.mean():.4f}")

    # Flag implausible values
    # Industrial fishing: 0.01-0.5 t/hr is the realistic range
    # Anything above 1.0 t/hr is extreme; above 0.5 t/hr is suspicious
    suspicious = dwf[cpue > 0.5].copy()
    extreme = dwf[cpue > 1.0].copy()

    print(f"\n  SUSPICIOUS (CPUE > 0.5 t/hr): {len(suspicious)} of {len(dwf)} EEZs ({100*len(suspicious)/len(dwf):.0f}%)")
    print(f"  EXTREME    (CPUE > 1.0 t/hr): {len(extreme)} of {len(dwf)} EEZs ({100*len(extreme)/len(dwf):.0f}%)")

    print(f"\n  Literature benchmarks for comparison:")
    for gear, (lo, hi) in CPUE_BENCHMARKS.items():
        print(f"    {gear:<40s}  {lo:.2f} - {hi:.2f} t/hr")

    print(f"\n  DIAGNOSTIC: Our median CPUE ({cpue.median():.2f} t/hr) is {cpue.median()/0.10:.0f}x the")
    print(f"  literature median for industrial trawling (0.10 t/hr).")
    print(f"  This inflation is caused by dividing TOTAL catch (all sectors)")
    print(f"  by INDUSTRIAL AIS hours only.")

    # Show the top 20 most inflated EEZs
    print(f"\n  TOP 20 MOST INFLATED CPUE VALUES:")
    print(f"  {'Rank':>4}  {'EEZ Name':<50}  {'CPUE':>8}  {'SAU Catch':>14}  {'AIS Hours':>14}  {'Inflation':>10}")
    print(f"  {'-'*108}")
    top20 = dwf.nlargest(20, "cpue_capped")
    for rank, (_, row) in enumerate(top20.iterrows(), 1):
        name = row["eez_name"].replace(" Exclusive Economic Zone", "")
        inflation = row["cpue_capped"] / 0.10  # relative to typical trawl CPUE
        print(
            f"  {rank:>4}  {name:<50}  {row['cpue_capped']:>8.2f}  "
            f"{row['sau_catch_tonnes']:>14,.0f}  {row['ais_annual_hours']:>14,.0f}  "
            f"{inflation:>8.0f}x"
        )


# =========================================================================
# Step 2: Check SAU data for sector breakdowns
# =========================================================================
def step2_check_sau_sectors(data: dict) -> None:
    """Check if SAU data has sector information."""
    sau = data["sau"]

    print("\n" + "=" * 100)
    print("STEP 2: SAU DATA STRUCTURE CHECK")
    print("=" * 100)

    print(f"\n  Columns available: {list(sau.columns)}")
    print(f"\n  Total rows: {len(sau):,}")
    print(f"  Unique countries: {sau['country_name'].nunique()}")
    print(f"  Unique taxa: {sau['taxon_name'].nunique()}")
    print(f"  Year range: {sau['year'].min()}-{sau['year'].max()}")

    print(f"\n  Sample rows:")
    print(sau.head(5).to_string(index=False))

    # Check for any sector-like columns
    sector_candidates = [c for c in sau.columns if any(
        kw in c.lower() for kw in ["sector", "fleet", "artisan", "industrial", "subsist"]
    )]

    if sector_candidates:
        print(f"\n  SECTOR COLUMNS FOUND: {sector_candidates}")
        for c in sector_candidates:
            print(f"    {c}: {sau[c].value_counts().to_dict()}")
    else:
        print(f"\n  NO SECTOR BREAKDOWN AVAILABLE in SAU data.")
        print(f"  SAU API (api.seaaroundus.org) fetches catch by EEZ x taxon x year.")
        print(f"  The catch_tonnes column includes ALL sectors:")
        print(f"    - Industrial (large-scale commercial)")
        print(f"    - Artisanal (small-scale commercial)")
        print(f"    - Subsistence")
        print(f"    - Recreational")
        print(f"  This means dividing by AIS industrial hours is fundamentally wrong.")
        print(f"\n  IMPLICATION: Option B (filter to industrial catch) is NOT available.")
        print(f"  Must use Option A (literature-based capping) or Option C (literature CPUE).")


# =========================================================================
# Step 3: Literature-based CPUE benchmarking
# =========================================================================
def step3_literature_benchmark(data: dict) -> pd.DataFrame:
    """Compare computed CPUE to literature benchmarks for top EEZs."""
    dwf = data["dwf"]
    species = data["species"]

    print("\n" + "=" * 100)
    print("STEP 3: LITERATURE CPUE BENCHMARK COMPARISON")
    print("=" * 100)

    # For each of the top 20 EEZs by catch estimate, show:
    # - Our computed CPUE
    # - The species composition (which determines gear type)
    # - The literature CPUE range for that gear type
    # - The inflation ratio

    top20 = dwf.nlargest(20, "recal_catch_tonnes").copy()

    # If we have species profiles, get dominant species per EEZ
    if len(species) > 0:
        real_sp = species[species["species_category"] != "Other"]
        if len(real_sp) > 0:
            dom = (
                real_sp.loc[real_sp.groupby("eez_id")["catch_share"].idxmax()]
                [["eez_id", "species_category", "catch_share"]]
            )
            top20 = top20.merge(
                dom.rename(columns={"species_category": "dominant_species",
                                    "catch_share": "dominant_share"}),
                on="eez_id", how="left",
            )
        else:
            top20["dominant_species"] = top20["top_species"]
            top20["dominant_share"] = np.nan
    else:
        top20["dominant_species"] = top20["top_species"]
        top20["dominant_share"] = np.nan

    top20["dominant_species"] = top20["dominant_species"].fillna("Other")

    # Get literature CPUE for each EEZ based on dominant species
    top20["lit_cpue"] = top20["dominant_species"].map(SPECIES_CPUE_MAP).fillna(0.08)

    # Compute inflation
    top20["inflation_factor"] = top20["cpue_capped"] / top20["lit_cpue"]

    print(f"\n  {'Rank':>4}  {'EEZ Name':<40}  {'Dom. Species':<20}  "
          f"{'Our CPUE':>8}  {'Lit CPUE':>8}  {'Inflation':>10}  {'Catch Est':>14}")
    print(f"  {'-'*122}")

    for rank, (_, row) in enumerate(top20.iterrows(), 1):
        name = row["eez_name"].replace(" Exclusive Economic Zone", "")[:38]
        print(
            f"  {rank:>4}  {name:<40}  {row['dominant_species']:<20}  "
            f"{row['cpue_capped']:>8.3f}  {row['lit_cpue']:>8.3f}  "
            f"{row['inflation_factor']:>8.0f}x  "
            f"{row['recal_catch_tonnes']:>14,.0f}"
        )

    # Summary statistics
    valid_infl = top20["inflation_factor"]
    print(f"\n  INFLATION SUMMARY (top 20 EEZs by catch):")
    print(f"    Min inflation:    {valid_infl.min():.0f}x")
    print(f"    Median inflation: {valid_infl.median():.0f}x")
    print(f"    Max inflation:    {valid_infl.max():.0f}x")
    print(f"\n    Interpretation: Our CPUEs are typically {valid_infl.median():.0f}x higher")
    print(f"    than the literature benchmarks. The total catch estimate is inflated by")
    print(f"    approximately the same factor.")

    return top20


# =========================================================================
# Step 4: Compute corrected CPUE
# =========================================================================
def step4_correct_cpue(data: dict) -> pd.DataFrame:
    """Compute corrected CPUE using three methods and select the best."""
    dwf = data["dwf"].copy()
    species = data["species"]

    print("\n" + "=" * 100)
    print("STEP 4: CORRECTED CPUE COMPUTATION")
    print("=" * 100)

    # ------------------------------------------------------------------
    # Method A: Hard cap at literature-plausible maximum
    # ------------------------------------------------------------------
    # Cap at 0.2 t/hr (generous: purse seine in upwelling zone)
    # with a 0.5 t/hr absolute ceiling for any EEZ
    CPUE_CAP_CONSERVATIVE = 0.10   # General industrial
    CPUE_CAP_GENEROUS = 0.20       # Productive purse seine waters

    dwf["cpue_methodA_conservative"] = dwf["cpue_capped"].clip(upper=CPUE_CAP_CONSERVATIVE)
    dwf["cpue_methodA_generous"] = dwf["cpue_capped"].clip(upper=CPUE_CAP_GENEROUS)

    print(f"\n  METHOD A: Hard cap on CPUE")
    print(f"    Conservative cap (0.10 t/hr): {(dwf['cpue_capped'] > CPUE_CAP_CONSERVATIVE).sum()} of {len(dwf)} EEZs capped")
    print(f"    Generous cap    (0.20 t/hr): {(dwf['cpue_capped'] > CPUE_CAP_GENEROUS).sum()} of {len(dwf)} EEZs capped")

    # ------------------------------------------------------------------
    # Method B: SAU sector filter — NOT AVAILABLE
    # ------------------------------------------------------------------
    print(f"\n  METHOD B: SAU sector filter — NOT AVAILABLE")
    print(f"    SAU data does not include sector breakdowns.")
    print(f"    Cannot isolate industrial catch from artisanal/subsistence.")

    # ------------------------------------------------------------------
    # Method C: Species-specific literature CPUE
    # ------------------------------------------------------------------
    # Use the dominant species per EEZ to assign a literature CPUE
    # This is the most defensible approach

    # Get dominant species per EEZ from species profiles
    if len(species) > 0:
        real_sp = species[species["species_category"] != "Other"]
        if len(real_sp) > 0:
            dom = (
                real_sp.loc[real_sp.groupby("eez_id")["catch_share"].idxmax()]
                [["eez_id", "species_category"]]
                .rename(columns={"species_category": "dominant_species"})
            )
            dwf = dwf.merge(dom, on="eez_id", how="left")
        else:
            dwf["dominant_species"] = dwf["top_species"]
    else:
        dwf["dominant_species"] = dwf["top_species"]

    dwf["dominant_species"] = dwf["dominant_species"].fillna("Other")

    # Assign literature CPUE based on species
    dwf["cpue_methodC_literature"] = dwf["dominant_species"].map(SPECIES_CPUE_MAP).fillna(0.08)

    print(f"\n  METHOD C: Species-specific literature CPUE")
    print(f"    Uses dominant species category to assign gear-specific CPUE")
    print(f"    from FAO/GFW literature benchmarks.")
    print(f"\n    Species assignments:")
    for sp, cpue_val in SPECIES_CPUE_MAP.items():
        n = (dwf["dominant_species"] == sp).sum()
        if n > 0:
            print(f"      {sp:<20}  CPUE = {cpue_val:.2f} t/hr  ({n} EEZs)")

    # ------------------------------------------------------------------
    # Method D: Minimum of current CPUE and literature cap
    # ------------------------------------------------------------------
    # For EEZs where the computed CPUE is LOWER than literature (high AIS coverage),
    # keep the computed value. For inflated EEZs, use literature.
    # This is the "best of both worlds" approach.
    dwf["cpue_methodD_hybrid"] = np.minimum(dwf["cpue_capped"], dwf["cpue_methodC_literature"])

    n_below_lit = (dwf["cpue_capped"] <= dwf["cpue_methodC_literature"]).sum()
    print(f"\n  METHOD D: Hybrid (min of computed CPUE and literature)")
    print(f"    {n_below_lit} EEZs have computed CPUE below literature (kept as-is)")
    print(f"    {len(dwf) - n_below_lit} EEZs capped at literature values")

    # ------------------------------------------------------------------
    # Comparison of methods
    # ------------------------------------------------------------------
    print(f"\n  CPUE SUMMARY BY METHOD:")
    print(f"  {'Method':<35}  {'Min':>8}  {'P25':>8}  {'Median':>8}  {'P75':>8}  {'Max':>8}  {'Mean':>8}")
    print(f"  {'-'*95}")
    for label, col in [
        ("Original (capped at 20 t/hr)", "cpue_capped"),
        ("A-Conservative (cap 0.10 t/hr)", "cpue_methodA_conservative"),
        ("A-Generous (cap 0.20 t/hr)", "cpue_methodA_generous"),
        ("C-Literature (species-based)", "cpue_methodC_literature"),
        ("D-Hybrid (min of orig & lit)", "cpue_methodD_hybrid"),
    ]:
        vals = dwf[col]
        print(
            f"  {label:<35}  {vals.min():>8.4f}  {vals.quantile(0.25):>8.4f}  "
            f"{vals.median():>8.4f}  {vals.quantile(0.75):>8.4f}  "
            f"{vals.max():>8.4f}  {vals.mean():>8.4f}"
        )

    return dwf


# =========================================================================
# Step 5: Recompute catch/revenue with corrected CPUE
# =========================================================================
def step5_recompute_estimates(dwf: pd.DataFrame) -> pd.DataFrame:
    """Recompute total catch/revenue using corrected CPUE values."""

    print("\n" + "=" * 100)
    print("STEP 5: RECOMPUTED CATCH AND REVENUE ESTIMATES")
    print("=" * 100)

    # The catch formula from the DWF estimate pipeline:
    #   catch = chinese_dark_hours_annual * fishing_fraction(0.75) * dwf_efficiency(0.50) * CPUE
    #   revenue = catch * sau_price_per_tonne
    #
    # But from the existing data, we can back out:
    #   recal_catch = chinese_dark_hours_annual * 0.75 * 0.50 * cpue_capped
    #   => correction_factor = new_cpue / old_cpue
    #   => new_catch = recal_catch * (new_cpue / old_cpue)

    methods = {
        "original":      "cpue_capped",
        "A_conservative": "cpue_methodA_conservative",
        "A_generous":     "cpue_methodA_generous",
        "C_literature":  "cpue_methodC_literature",
        "D_hybrid":      "cpue_methodD_hybrid",
    }

    results = {}
    for method_name, cpue_col in methods.items():
        # Correction factor: new_cpue / old_cpue
        correction = dwf[cpue_col] / dwf["cpue_capped"]
        new_catch = dwf["recal_catch_tonnes"] * correction
        new_revenue = new_catch * dwf["sau_price_per_tonne"]

        total_catch = new_catch.sum()
        total_revenue = new_revenue.sum()
        results[method_name] = {
            "total_catch_tonnes": total_catch,
            "total_revenue_usd": total_revenue,
            "catch_col": f"catch_{method_name}",
            "revenue_col": f"revenue_{method_name}",
        }
        dwf[f"catch_{method_name}"] = new_catch
        dwf[f"revenue_{method_name}"] = new_revenue

    print(f"\n  {'Method':<25}  {'Total Catch':>16}  {'Total Revenue':>18}  {'Catch Ratio':>12}  {'Rev Ratio':>12}")
    print(f"  {'-'*90}")

    orig_catch = results["original"]["total_catch_tonnes"]
    orig_rev = results["original"]["total_revenue_usd"]

    for method_name, r in results.items():
        catch_ratio = r["total_catch_tonnes"] / orig_catch
        rev_ratio = r["total_revenue_usd"] / orig_rev
        print(
            f"  {method_name:<25}  {r['total_catch_tonnes']:>14,.0f} t  "
            f"${r['total_revenue_usd']:>15,.0f}  "
            f"{catch_ratio:>10.1%}  {rev_ratio:>10.1%}"
        )

    # Highlight the recommended method
    rec_catch = results["C_literature"]["total_catch_tonnes"]
    rec_rev = results["C_literature"]["total_revenue_usd"]
    print(f"\n  RECOMMENDED METHOD: C (Species-specific literature CPUE)")
    print(f"  Rationale: This approach assigns CPUE based on the dominant species")
    print(f"  in each EEZ, using published gear-specific catch rates from FAO/GFW.")
    print(f"  It avoids the fundamental problem of dividing all-sector catch by")
    print(f"  industrial-only AIS hours.")
    print(f"\n  Recommended estimates:")
    print(f"    Total catch:   {rec_catch:>14,.0f} tonnes/yr  ({rec_catch/1e6:.2f}M)")
    print(f"    Total revenue: ${rec_rev:>14,.0f} /yr  (${rec_rev/1e9:.2f}B)")
    print(f"    vs. Original:  {rec_catch/orig_catch:.1%} of original catch")
    print(f"                   {rec_rev/orig_rev:.1%} of original revenue")

    # Show top 20 EEZs under recommended method
    print(f"\n  TOP 20 EEZS BY CORRECTED CATCH (Method C):")
    print(f"  {'Rank':>4}  {'EEZ Name':<40}  {'Species':<16}  "
          f"{'Old CPUE':>8}  {'New CPUE':>8}  {'Old Catch':>14}  {'New Catch':>14}  {'Change':>8}")
    print(f"  {'-'*130}")

    top20 = dwf.nlargest(20, "catch_C_literature")
    for rank, (_, row) in enumerate(top20.iterrows(), 1):
        name = row["eez_name"].replace(" Exclusive Economic Zone", "")[:38]
        old_catch = row["recal_catch_tonnes"]
        new_catch_val = row["catch_C_literature"]
        change = (new_catch_val / old_catch - 1) * 100 if old_catch > 0 else 0
        sp = row.get("dominant_species", row.get("top_species", "?"))
        print(
            f"  {rank:>4}  {name:<40}  {sp:<16}  "
            f"{row['cpue_capped']:>8.3f}  {row['cpue_methodC_literature']:>8.3f}  "
            f"{old_catch:>14,.0f}  {new_catch_val:>14,.0f}  {change:>+7.0f}%"
        )

    return dwf


# =========================================================================
# Save and summarize
# =========================================================================
def save_results(dwf: pd.DataFrame) -> None:
    """Save the full audit results."""
    # Select columns for output
    keep_cols = [
        "eez_id", "eez_name", "region", "top_species",
        # Original values
        "cpue_capped", "sau_catch_tonnes", "ais_annual_hours",
        "sau_price_per_tonne", "chinese_share",
        "chinese_dark_hours_annual", "chinese_sar_dark_annual",
        # Corrected CPUE columns
        "cpue_methodA_conservative", "cpue_methodA_generous",
        "cpue_methodC_literature", "cpue_methodD_hybrid",
        # Dominant species (if available)
    ]
    if "dominant_species" in dwf.columns:
        keep_cols.append("dominant_species")

    # Original estimates
    keep_cols.extend(["recal_catch_tonnes", "recal_revenue_usd"])

    # Corrected estimates
    for method in ["A_conservative", "A_generous", "C_literature", "D_hybrid"]:
        keep_cols.extend([f"catch_{method}", f"revenue_{method}"])

    # Only keep columns that exist
    keep_cols = [c for c in keep_cols if c in dwf.columns]
    out = dwf[keep_cols].copy()

    out_path = OUTPUT / "cpue_audit.parquet"
    out.to_parquet(out_path, index=False)
    log.info("Saved cpue_audit.parquet (%d rows, %d cols, %.1f KB)",
             len(out), len(out.columns), out_path.stat().st_size / 1024)

    # Print final summary
    print("\n" + "=" * 100)
    print("FINAL SUMMARY")
    print("=" * 100)

    old_catch = out["recal_catch_tonnes"].sum()
    old_rev = out["recal_revenue_usd"].sum()

    print(f"\n  ORIGINAL ESTIMATES (inflated CPUE):")
    print(f"    Total catch:     {old_catch:>14,.0f} tonnes/yr  ({old_catch/1e6:.2f}M)")
    print(f"    Total revenue:   ${old_rev:>14,.0f} /yr  (${old_rev/1e9:.2f}B)")
    print(f"    Median CPUE:     {out['cpue_capped'].median():.3f} t/hr")

    for label, method in [
        ("CONSERVATIVE (0.10 t/hr cap)", "A_conservative"),
        ("GENEROUS (0.20 t/hr cap)", "A_generous"),
        ("LITERATURE (species-based)", "C_literature"),
        ("HYBRID (min of orig & lit)", "D_hybrid"),
    ]:
        new_catch = out[f"catch_{method}"].sum()
        new_rev = out[f"revenue_{method}"].sum()
        cpue_col = f"cpue_method{method[0].upper()}_{method.split('_', 1)[1]}" if "_" in method else f"cpue_method{method}"
        # Find the right cpue column
        for c in out.columns:
            if method.lower().replace("_", "") in c.lower().replace("_", "") and "cpue" in c.lower():
                cpue_col = c
                break

        print(f"\n  {label}:")
        print(f"    Total catch:     {new_catch:>14,.0f} tonnes/yr  ({new_catch/1e6:.2f}M)")
        print(f"    Total revenue:   ${new_rev:>14,.0f} /yr  (${new_rev/1e9:.2f}B)")
        if cpue_col in out.columns:
            print(f"    Median CPUE:     {out[cpue_col].median():.3f} t/hr")
        print(f"    vs Original:     {new_catch/old_catch:.1%} catch, {new_rev/old_rev:.1%} revenue")

    print(f"\n  KEY FINDING: The original estimates are inflated by approximately")
    lit_catch = out["catch_C_literature"].sum()
    print(f"  {old_catch/lit_catch:.0f}x due to the CPUE mismatch between SAU all-sector")
    print(f"  catch and AIS industrial-only hours.")
    print(f"\n  RECOMMENDATION: Use the literature-based CPUE (Method C) for the")
    print(f"  headline estimates. Report Method A (cap) as a sensitivity check.")
    print(f"\n  Output saved to: analysis/output/cpue_audit.parquet")


# =========================================================================
# Main
# =========================================================================
def main() -> None:
    log.info("=" * 60)
    log.info("CPUE Audit & Calibration")
    log.info("=" * 60)

    data = load_data()

    # Step 1: Diagnose
    step1_diagnose_cpue(data)

    # Step 2: Check SAU sectors
    step2_check_sau_sectors(data)

    # Step 3: Literature benchmark
    step3_literature_benchmark(data)

    # Step 4: Correct CPUE
    dwf_corrected = step4_correct_cpue(data)

    # Step 5: Recompute estimates
    dwf_final = step5_recompute_estimates(dwf_corrected)

    # Save
    save_results(dwf_final)

    log.info("Done.")


if __name__ == "__main__":
    main()
