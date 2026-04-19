#!/usr/bin/env python3
"""
Species FE robustness check for price channel regressions.

Compares:
  (A) Current spec: EEZ FE + Year FE
  (B) Augmented spec: EEZ FE + Year FE + Species FE

If β₃ survives species FE, the result is not driven by baseline
biological/market differences across taxa.
"""
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from index_redux.price_channel import build_panel, ols_cluster, sig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_dd_with_species_fe(panel, dark_col, outcome_col, include_species_fe=False, label=''):
    """
    DD interaction with optional species FE.

    log(Y) = β₁·IUU + β₂·Dark + β₃·(IUU×Dark) + α_e + δ_t [+ γ_s]
    """
    df = panel.dropna(subset=[outcome_col, dark_col, 'is_iuu_target', 'MRGID', 'taxon_key']).copy()
    if len(df) < 100:
        return None

    dwf = df['is_iuu_target'].astype(float).values
    dark = df[dark_col].values.astype(float)
    y = df[outcome_col].values.astype(float)
    eez = df['MRGID'].values.astype(float)
    yr = df['year'].values.astype(float)
    species = df['taxon_key'].values.astype(float)

    # Form interaction from RAW variables BEFORE demeaning (FWL)
    interaction = dwf * dark

    # Iterative demeaning (converges in ~3-5 iterations)
    for _iteration in range(5):
        # EEZ FE
        for eez_id in np.unique(eez):
            mask = eez == eez_id
            y[mask] -= y[mask].mean()
            dwf[mask] -= dwf[mask].mean()
            dark[mask] -= dark[mask].mean()
            interaction[mask] -= interaction[mask].mean()
        # Year FE
        for y_val in np.unique(yr):
            mask = yr == y_val
            y[mask] -= y[mask].mean()
            dwf[mask] -= dwf[mask].mean()
            dark[mask] -= dark[mask].mean()
            interaction[mask] -= interaction[mask].mean()
        # Species FE (optional)
        if include_species_fe:
            for sp in np.unique(species):
                mask = species == sp
                if mask.sum() < 2:
                    continue
                y[mask] -= y[mask].mean()
                dwf[mask] -= dwf[mask].mean()
                dark[mask] -= dark[mask].mean()
                interaction[mask] -= interaction[mask].mean()

    X = np.column_stack([dwf, dark, interaction])
    r = ols_cluster(y, X, eez)
    if r is None:
        return None

    return {
        'label': label,
        'beta_dwf': r['beta'][0], 't_dwf': r['t'][0],
        'beta_dark': r['beta'][1], 't_dark': r['t'][1],
        'beta_interact': r['beta'][2], 't_interact': r['t'][2],
        'se_interact': r['se'][2],
        'n': r['n'], 'G': r['G'], 'r2': r['r2'],
    }


def main():
    panel = build_panel()

    # Directly-measured price sample (Tier 1) — same list as run_offshore_price.py
    TIER1_ISO3 = {
        'AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN', 'FRA',
        'DEU', 'GRC', 'HUN', 'IRL', 'ITA', 'LVA', 'LTU', 'LUX', 'MLT', 'NLD',
        'POL', 'PRT', 'ROU', 'SVK', 'SVN', 'ESP', 'SWE',
        'NOR', 'ISL', 'GBR', 'USA', 'CAN', 'JPN', 'KOR', 'AUS', 'NZL',
    }

    # Get ISO3 from EEZ lookup (same method as run_offshore_price.py)
    eez_path = os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet')
    eez_lk = pd.read_parquet(eez_path, columns=['eez_id', 'iso_sov']).drop_duplicates('eez_id')
    panel = panel.merge(
        eez_lk.rename(columns={'eez_id': 'eez_lk', 'iso_sov': 'iso3'}),
        left_on='MRGID', right_on='eez_lk', how='left',
    )
    panel['is_tier1'] = panel['iso3'].str[:3].isin(TIER1_ISO3)
    tier1_mask = panel['is_tier1']
    print(f"Tier 1 EEZs: {panel.loc[tier1_mask, 'MRGID'].nunique()}, "
          f"Full: {panel['MRGID'].nunique()}")

    # Check for offshore DFI
    if 'dfi_v2_mean' in panel.columns:
        dark_col = 'dfi_v2_mean'
    elif 'dfi_mean_annual' in panel.columns:
        dark_col = 'dfi_mean_annual'
    else:
        raise ValueError("No DFI column found")

    outcomes = [
        ('log_catch', 'Catch'),
        ('log_price', 'Price'),
        ('log_revenue', 'Revenue'),
    ]

    # ========================================
    # COMPARISON: With vs Without Species FE
    # ========================================
    for sample_label, sample_mask in [
        ('Panel A: Directly measured (Tier 1)', tier1_mask),
        ('Panel B: Full sample', pd.Series(True, index=panel.index)),
    ]:
        sub = panel[sample_mask].copy()
        n_eez = sub['MRGID'].nunique()
        n_species = sub['taxon_key'].nunique()
        n_iuu = sub['is_iuu_target'].sum()

        print(f"\n{'='*80}")
        print(f"{sample_label}")
        print(f"  {n_eez} EEZs, {n_species} species, {n_iuu} IUU-target obs")
        print(f"  Dark measure: {dark_col}")
        print(f"{'='*80}")

        print(f"\n{'Outcome':<10} | {'--- Without Species FE ---':^35} | {'--- With Species FE ---':^35} | {'Δβ₃':>8} {'Δt':>8}")
        print(f"{'':10} | {'β₃':>10} {'SE':>8} {'t':>8} {'sig':>4} | {'β₃':>10} {'SE':>8} {'t':>8} {'sig':>4} |")
        print("-" * 105)

        for out_col, out_label in outcomes:
            r_base = run_dd_with_species_fe(sub, dark_col, out_col,
                                            include_species_fe=False,
                                            label=f'Base — {out_label}')
            r_spfe = run_dd_with_species_fe(sub, dark_col, out_col,
                                            include_species_fe=True,
                                            label=f'SpFE — {out_label}')

            if r_base and r_spfe:
                d_beta = r_spfe['beta_interact'] - r_base['beta_interact']
                d_t = r_spfe['t_interact'] - r_base['t_interact']
                print(f"{out_label:<10} | "
                      f"{r_base['beta_interact']:>+10.4f} {r_base['se_interact']:>8.4f} "
                      f"{r_base['t_interact']:>+8.2f} {sig(r_base['t_interact']):>4} | "
                      f"{r_spfe['beta_interact']:>+10.4f} {r_spfe['se_interact']:>8.4f} "
                      f"{r_spfe['t_interact']:>+8.2f} {sig(r_spfe['t_interact']):>4} | "
                      f"{d_beta:>+8.4f} {d_t:>+8.2f}")
            elif r_base:
                print(f"{out_label:<10} | "
                      f"{r_base['beta_interact']:>+10.4f} {r_base['se_interact']:>8.4f} "
                      f"{r_base['t_interact']:>+8.2f} {sig(r_base['t_interact']):>4} | "
                      f"{'FAILED':>35} |")

        # Also show what happened to β₁ (IUU level effect) and β₂ (DFI level effect)
        print(f"\n  Full coefficient comparison (log_catch, {dark_col}):")
        r_base = run_dd_with_species_fe(sub, dark_col, 'log_catch', include_species_fe=False)
        r_spfe = run_dd_with_species_fe(sub, dark_col, 'log_catch', include_species_fe=True)
        if r_base and r_spfe:
            print(f"    β₁ (IUU level):   base={r_base['beta_dwf']:+.4f} t={r_base['t_dwf']:+.2f}"
                  f"   →  spFE={r_spfe['beta_dwf']:+.4f} t={r_spfe['t_dwf']:+.2f}")
            print(f"    β₂ (DFI level):   base={r_base['beta_dark']:+.4f} t={r_base['t_dark']:+.2f}"
                  f"   →  spFE={r_spfe['beta_dark']:+.4f} t={r_spfe['t_dark']:+.2f}")
            print(f"    β₃ (DFI×IUU):     base={r_base['beta_interact']:+.4f} t={r_base['t_interact']:+.2f}"
                  f"   →  spFE={r_spfe['beta_interact']:+.4f} t={r_spfe['t_interact']:+.2f}")
            print(f"    R²:               base={r_base['r2']:.4f}   →  spFE={r_spfe['r2']:.4f}")

    # ========================================
    # DIAGNOSTIC: Species-level confound check
    # ========================================
    print(f"\n{'='*80}")
    print("DIAGNOSTIC: Species composition confound")
    print(f"{'='*80}")

    targets = panel[panel['is_iuu_target'] == 1].copy()
    if dark_col in targets.columns and not targets[dark_col].isna().all():
        # Global species means
        sp_means = panel.groupby('taxon_key').agg(
            global_catch=('log_catch', 'mean'),
            global_price=('log_price', 'mean'),
        )
        merged = targets.merge(sp_means, on='taxon_key', how='left')
        valid = merged.dropna(subset=[dark_col, 'global_catch'])
        if len(valid) > 10:
            r_catch = np.corrcoef(valid[dark_col], valid['global_catch'])[0, 1]
            r_price = np.corrcoef(valid[dark_col].values,
                                  valid['global_price'].fillna(0).values)[0, 1]
            print(f"  Among IUU-target obs:")
            print(f"    corr(DFI, species global mean catch) = {r_catch:+.3f}")
            print(f"    corr(DFI, species global mean price) = {r_price:+.3f}")
            print(f"    N = {len(valid)}")
            print(f"  → {'Modest' if abs(r_catch) < 0.3 else 'Substantial'} confound risk "
                  f"({'species FE should help' if abs(r_catch) > 0.1 else 'species FE unlikely to matter much'})")


if __name__ == '__main__':
    main()
