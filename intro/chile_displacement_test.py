#!/usr/bin/env python3
"""
Chile displacement test: formal spatial anti-correlation between AIS and dark fishing.

The Chile case study shows 'holes' in AIS effort that fill in with dark fishing.
This script formalizes:
  1. Cell-level spatial correlation between dark and AIS presence
  2. Chi-squared test of independence (dark × AIS contingency)
  3. Temporal anti-correlation at the cell level

Uses cell_indices_month data which has both DFI (dark) and AIS at cell resolution.
"""
import os
import glob
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def pr(*a, **kw): print(*a, **kw, flush=True)


def run():
    pr("=" * 70)
    pr("CHILE DISPLACEMENT: FORMAL SPATIAL ANTI-CORRELATION TEST")
    pr("=" * 70)

    # ── Load EEZ lookup ──
    eez = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                          columns=['cell_id', 'eez_id', 'cell_ll_lat', 'cell_ll_lon'])
    chile_cells = set(eez[eez['eez_id'] == 8465]['cell_id'].values)
    pr(f"\n  Chile EEZ cells: {len(chile_cells)}")

    # ── Try cell_ais_dfi_merged first ──
    merged_path = os.path.join(ROOT, 'cell_ais_dfi_merged.parquet')
    if os.path.exists(merged_path):
        pr("  Loading cell_ais_dfi_merged.parquet...")
        df = pd.read_parquet(merged_path)
        chile = df[df['eez_id'] == 8465].copy() if 'eez_id' in df.columns else pd.DataFrame()
        if len(chile) > 0:
            pr(f"  Chile rows in merged: {len(chile)}")
        else:
            pr("  Chile not in merged file, trying cell_indices_month...")
            chile = pd.DataFrame()
    else:
        chile = pd.DataFrame()

    # ── If no merged data, build from cell_indices_month + ais ──
    if len(chile) == 0:
        pr("  Building cell-level panel from cell_indices_month + AIS...")

        # Load cell indices (has DFI per cell-month)
        idx_dir = os.path.join(ROOT, 'cell_indices_month')
        idx_files = sorted(glob.glob(os.path.join(idx_dir, 'cell_indices_*.parquet')))

        if len(idx_files) == 0:
            pr("  ERROR: No cell_indices_month files found")
            return

        # Sample a few files to understand schema
        sample = pd.read_parquet(idx_files[0], columns=None)
        pr(f"  Cell indices columns: {list(sample.columns)[:15]}")

        # Determine which columns exist for dark and AIS
        has_ais = 'ais_fishing_hours' in sample.columns
        has_dfi = any(c.startswith('dfi') for c in sample.columns)
        has_sar = 'sar_rate' in sample.columns or 'sar_dark_rate' in sample.columns

        pr(f"  Has AIS: {has_ais}, Has DFI: {has_dfi}, Has SAR: {has_sar}")

        # Load all months for Chile cells
        # Use i_lat/i_lon or cell_id for filtering
        chunks = []
        for f in idx_files:
            try:
                ci = pd.read_parquet(f)
                # Build cell_id if needed
                if 'cell_id' not in ci.columns and 'i_lat' in ci.columns:
                    ci['cell_ll_lat'] = ci['i_lat'] / 10.0
                    ci['cell_ll_lon'] = ci['i_lon'] / 10.0
                    ci['cell_id'] = ci['cell_ll_lat'].astype(str) + '|' + ci['cell_ll_lon'].astype(str)

                # Filter to Chile
                if 'cell_id' in ci.columns:
                    ci_chile = ci[ci['cell_id'].isin(chile_cells)]
                elif 'eez_id' in ci.columns:
                    ci_chile = ci[ci['eez_id'] == 8465]
                else:
                    continue

                if len(ci_chile) > 0:
                    # Extract month from filename
                    ym = os.path.basename(f).replace('cell_indices_', '').replace('.parquet', '')
                    ci_chile = ci_chile.copy()
                    ci_chile['yyyymm'] = int(ym)
                    chunks.append(ci_chile)
            except Exception as e:
                continue

        if len(chunks) == 0:
            pr("  ERROR: No Chile data found in cell indices")
            return

        chile = pd.concat(chunks, ignore_index=True)
        pr(f"  Chile cell-months loaded: {len(chile)}")
        pr(f"  Months: {chile['yyyymm'].nunique()}")
        pr(f"  Unique cells: {chile['cell_id'].nunique() if 'cell_id' in chile.columns else 'N/A'}")

    # ── Identify dark and AIS columns ──
    cols = list(chile.columns)
    pr(f"\n  Available columns: {cols[:20]}...")

    # Find dark fishing column
    dark_col = None
    for c in ['sar_dark_rate', 'sar_rate', 'dfi_raw', 'dfi_v2', 'sar_detect_dark_fishing']:
        if c in cols:
            dark_col = c
            break
    if dark_col is None:
        # Try any column with 'sar' or 'dark' in name
        for c in cols:
            if 'sar' in c.lower() and 'rate' in c.lower():
                dark_col = c
                break

    # Find AIS column
    ais_col = None
    for c in ['ais_fishing_hours', 'ais_hours', 'total_fishing_hours', 'fishing_hours']:
        if c in cols:
            ais_col = c
            break

    pr(f"  Dark column: {dark_col}")
    pr(f"  AIS column: {ais_col}")

    if dark_col is None or ais_col is None:
        pr("  ERROR: Cannot find required columns")
        pr(f"  All columns: {cols}")
        return

    # ── Binary classification ──
    chile['dark_present'] = (chile[dark_col].fillna(0) > 0).astype(int)
    chile['ais_present'] = (chile[ais_col].fillna(0) > 0).astype(int)

    n_dark = chile['dark_present'].sum()
    n_ais = chile['ais_present'].sum()
    n_total = len(chile)

    pr(f"\n  Cell-months with dark fishing: {n_dark} ({100*n_dark/n_total:.1f}%)")
    pr(f"  Cell-months with AIS fishing: {n_ais} ({100*n_ais/n_total:.1f}%)")

    # ── 2×2 Contingency table ──
    both = ((chile['dark_present'] == 1) & (chile['ais_present'] == 1)).sum()
    dark_only = ((chile['dark_present'] == 1) & (chile['ais_present'] == 0)).sum()
    ais_only = ((chile['dark_present'] == 0) & (chile['ais_present'] == 1)).sum()
    neither = ((chile['dark_present'] == 0) & (chile['ais_present'] == 0)).sum()

    pr(f"\n  2×2 Contingency Table (cell-months):")
    pr(f"  {'':>20} {'AIS=0':>10} {'AIS≥1':>10} {'Total':>10}")
    pr(f"  {'Dark ≥ 1':>20} {dark_only:>10,} {both:>10,} {dark_only+both:>10,}")
    pr(f"  {'Dark = 0':>20} {neither:>10,} {ais_only:>10,} {neither+ais_only:>10,}")
    pr(f"  {'Total':>20} {dark_only+neither:>10,} {both+ais_only:>10,} {n_total:>10,}")

    # Chi-squared test
    contingency = np.array([[dark_only, both], [neither, ais_only]])
    chi2, p_chi2, dof, expected = stats.chi2_contingency(contingency)

    # Effect sizes
    phi = np.sqrt(chi2 / n_total)
    if both > 0 and dark_only > 0 and ais_only > 0 and neither > 0:
        odds_ratio = (dark_only * ais_only) / (both * neither)
    else:
        odds_ratio = float('inf')

    # P(dark | AIS=0) vs P(dark | AIS=1)
    p_dark_no_ais = dark_only / (dark_only + neither) if (dark_only + neither) > 0 else 0
    p_dark_yes_ais = both / (both + ais_only) if (both + ais_only) > 0 else 0

    pr(f"\n  Chi-squared test of independence:")
    pr(f"    χ² = {chi2:.1f}, df = {dof}, p = {p_chi2:.2e}")
    pr(f"    φ coefficient = {phi:.4f}")
    pr(f"    Odds ratio (dark∩no-AIS vs dark∩AIS) = {odds_ratio:.2f}")
    pr(f"    P(dark | AIS absent) = {p_dark_no_ais:.4f}")
    pr(f"    P(dark | AIS present) = {p_dark_yes_ais:.4f}")
    pr(f"    Risk ratio = {p_dark_no_ais/p_dark_yes_ais:.2f}×" if p_dark_yes_ais > 0 else "")

    # ── Correlation at cell level (collapsed across time) ──
    cell_agg = chile.groupby('cell_id' if 'cell_id' in chile.columns else 'i_lat').agg({
        dark_col: 'mean',
        ais_col: 'mean',
        'dark_present': 'mean',
        'ais_present': 'mean',
    }).dropna()

    if len(cell_agg) > 10:
        r_level, p_level = stats.pearsonr(cell_agg[dark_col], cell_agg[ais_col])
        r_binary, p_binary = stats.pearsonr(cell_agg['dark_present'], cell_agg['ais_present'])
        rho, p_rho = stats.spearmanr(cell_agg[dark_col], cell_agg[ais_col])

        pr(f"\n  Cell-level correlations (time-averaged):")
        pr(f"    Pearson r (levels): {r_level:.4f} (p = {p_level:.2e})")
        pr(f"    Pearson r (binary): {r_binary:.4f} (p = {p_binary:.2e})")
        pr(f"    Spearman ρ (levels): {rho:.4f} (p = {p_rho:.2e})")
        pr(f"    N cells: {len(cell_agg)}")

    # ── Uncontested cells: dark-only vs AIS-only ──
    if 'cell_id' in chile.columns:
        ever_dark = chile[chile['dark_present'] == 1]['cell_id'].unique()
        ever_ais = chile[chile['ais_present'] == 1]['cell_id'].unique()
        dark_set = set(ever_dark)
        ais_set = set(ever_ais)

        dark_only_cells = dark_set - ais_set
        ais_only_cells = ais_set - dark_set
        overlap_cells = dark_set & ais_set

        pr(f"\n  Cell classification (ever-active):")
        pr(f"    Dark-only cells (NEVER have AIS): {len(dark_only_cells)}")
        pr(f"    AIS-only cells (NEVER have dark): {len(ais_only_cells)}")
        pr(f"    Overlap cells (both at some point): {len(overlap_cells)}")
        pr(f"    Uncontested dark fraction: {len(dark_only_cells)/len(dark_set)*100:.1f}%"
           if len(dark_set) > 0 else "")

    # ── Within-cell temporal anti-correlation ──
    pr(f"\n  Within-cell temporal correlation (cell FE):")
    # For cells that have both dark and AIS activity at some point
    if 'cell_id' in chile.columns and len(overlap_cells) > 0:
        overlap_data = chile[chile['cell_id'].isin(overlap_cells)].copy()
        # Demean within cell
        dark_dm = overlap_data.groupby('cell_id')[dark_col].transform(lambda x: x - x.mean())
        ais_dm = overlap_data.groupby('cell_id')[ais_col].transform(lambda x: x - x.mean())
        valid = dark_dm.notna() & ais_dm.notna()
        if valid.sum() > 10:
            r_within, p_within = stats.pearsonr(dark_dm[valid], ais_dm[valid])
            pr(f"    Within-cell r: {r_within:.4f} (p = {p_within:.2e})")
            pr(f"    N cell-months: {valid.sum()}")
            pr(f"    N cells: {len(overlap_cells)}")
            if r_within < 0:
                pr(f"    → NEGATIVE within-cell correlation: months with more dark")
                pr(f"      fishing have LESS AIS fishing in the SAME cell.")
                pr(f"      This is the temporal signature of displacement.")
            else:
                pr(f"    → Positive within-cell correlation: dark and AIS co-occur")
                pr(f"      (consistent with shared attraction to productive waters)")

    # ── Seasonal pattern ──
    chile['month'] = (chile['yyyymm'] % 100).astype(int)
    seasonal = chile.groupby('month').agg({
        'dark_present': 'mean',
        'ais_present': 'mean',
    })
    pr(f"\n  Seasonal pattern:")
    pr(f"  {'Month':>5} {'P(dark)':>8} {'P(AIS)':>8} {'Ratio':>8}")
    pr("  " + "-" * 32)
    for m, row in seasonal.iterrows():
        ratio = row['dark_present'] / row['ais_present'] if row['ais_present'] > 0 else float('inf')
        pr(f"  {m:>5} {row['dark_present']:>8.4f} {row['ais_present']:>8.4f} {ratio:>8.2f}")

    # ── Summary ──
    pr(f"\n  {'=' * 60}")
    pr(f"  SUMMARY")
    pr(f"  {'=' * 60}")

    if p_chi2 < 0.05:
        direction = "ANTI-correlated" if phi < 0 or (p_dark_no_ais > p_dark_yes_ais) else "correlated"
        pr(f"\n  Dark fishing and AIS fishing are spatially {direction}")
        pr(f"  in Chilean waters (χ² = {chi2:.1f}, p = {p_chi2:.2e}).")
        if p_dark_no_ais > p_dark_yes_ais:
            pr(f"\n  Dark fishing is {p_dark_no_ais/p_dark_yes_ais:.1f}× more likely in cells")
            pr(f"  WHERE AIS IS ABSENT. The 'holes' in legal fishing effort")
            pr(f"  are systematically filled by dark vessels.")
    else:
        pr(f"\n  Dark and AIS fishing are independent (χ² = {chi2:.1f}, p = {p_chi2:.2e}).")
        pr(f"  This is itself informative: if the dark fleet were legal foreign")
        pr(f"  fishing, we would expect POSITIVE spatial correlation.")
        pr(f"  Independence or anti-correlation indicates separate operations.")


if __name__ == '__main__':
    run()
