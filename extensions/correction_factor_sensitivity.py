#!/usr/bin/env python3
"""
Correction factor sensitivity analysis.

The correction factor (CF) scales proportional-AIS extraction to match
directly observed Chinese extraction (Method A-AIS). Because CF is
calibrated on China alone, we need to understand:
  1. How sensitive are global results to CF?
  2. Is CF=0.545 reasonable given first principles?
  3. What bounds can we place on CF?

This script tests CF ∈ [0.25, 1.00] and reports:
  - Global host harm at each CF
  - Net welfare under reform at each CF
  - Whether qualitative conclusions survive
  - A "break-even" CF (where harm < subsidy → reform is net negative)
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def pr(*a, **kw): print(*a, **kw, flush=True)


def run_cf_sensitivity():
    pr("=" * 70)
    pr("CORRECTION FACTOR SENSITIVITY ANALYSIS")
    pr("=" * 70)

    # ── Load data ──
    sub = pd.read_parquet(os.path.join(ROOT, 'prices', 'sumaila_subsidies.parquet'))
    rev = pd.read_parquet(os.path.join(ROOT, 'prices', 'eez_revenue_impact_v2.parquet'))
    flag = pd.read_parquet(os.path.join(ROOT, 'ais_flag_global.parquet'))
    chn_ext = pd.read_parquet(
        os.path.join(ROOT, 'analysis', 'output', 'economic_costs_ais_based.parquet'))
    # Cap catch allocation at 100% of local EEZ catch
    over = chn_ext['catch_pct_local'] > 100
    if over.any():
        cap = 100.0 / chn_ext.loc[over, 'catch_pct_local']
        for col in ['catch_A', 'revenue_A']:
            chn_ext.loc[over, col] *= cap.values
        chn_ext.loc[over, 'catch_pct_local'] = 100.0

    global_fuel = sub['fuel_subsidies'].sum()
    chn_fuel = sub.loc[sub.iso3 == 'CHN', 'fuel_subsidies'].values[0]
    extraction_A = chn_ext['revenue_A'].sum()

    # ── Build foreign flag shares (same logic as welfare script) ──
    unk_mask = flag['flag'].str.match(r'^UNKNOWN-.+', na=False)
    flag.loc[unk_mask, 'flag'] = flag.loc[unk_mask, 'flag'].str.replace(
        'UNKNOWN-', '', n=1)
    flag = flag.groupby(['eez_id', 'flag', 'year'], as_index=False).agg({
        'fishing_hours': 'sum', 'total_hours': 'sum', 'n_vessels': 'sum'})

    flag_annual = flag.groupby(['eez_id', 'flag'], as_index=False).agg({
        'fishing_hours': 'mean', 'total_hours': 'mean', 'n_vessels': 'mean'})
    flag_annual.rename(columns={
        'fishing_hours': 'flag_hrs_annual',
        'total_hours': 'flag_total_hrs_annual',
        'n_vessels': 'flag_vessels_annual'}, inplace=True)

    eez_totals = flag_annual.groupby('eez_id')['flag_hrs_annual'].sum().rename('eez_total_hrs')
    flag_annual = flag_annual.merge(eez_totals, on='eez_id')
    flag_annual['flag_share'] = np.where(
        flag_annual['eez_total_hrs'] > 0,
        flag_annual['flag_hrs_annual'] / flag_annual['eez_total_hrs'], 0.0)

    # sovereign iso3
    eez_sov = rev[['MRGID', 'iso3']].rename(columns={'MRGID': 'eez_id', 'iso3': 'sovereign_iso3'})
    attrib = flag_annual.merge(eez_sov, on='eez_id', how='inner')
    attrib['is_foreign'] = attrib['flag'] != attrib['sovereign_iso3']

    # Revenue data
    rev_cols = rev[['MRGID', 'rev_loss_annual', 'total_rev_annual']].rename(
        columns={'MRGID': 'eez_id'})
    attrib = attrib.merge(rev_cols, on='eez_id', how='left')

    foreign = attrib[attrib['is_foreign']].copy()
    foreign['extraction_proportional'] = foreign['flag_share'] * foreign['total_rev_annual']
    foreign['displacement_attributed'] = foreign['flag_share'] * foreign['rev_loss_annual']

    # Chinese proportional baseline
    chn_prop = foreign[foreign['flag'] == 'CHN']['extraction_proportional'].sum()
    observed_cf = extraction_A / chn_prop if chn_prop > 0 else 1.0
    pr(f"\n  Observed CF = Method A / proportional = "
       f"${extraction_A/1e9:.2f}B / ${chn_prop/1e9:.2f}B = {observed_cf:.3f}")

    # ── Sweep CF values ──
    cf_values = np.arange(0.20, 1.05, 0.05)
    results = []

    for cf in cf_values:
        # Apply CF to all non-Chinese foreign extraction
        f = foreign.copy()
        f['extraction_corrected'] = f['extraction_proportional'] * cf
        # Override China with directly observed
        chn_mask = f['flag'] == 'CHN'
        chn_ext_map = chn_ext.set_index('eez_id')['revenue_A'].to_dict()
        f.loc[chn_mask, 'extraction_corrected'] = (
            f.loc[chn_mask, 'eez_id'].map(chn_ext_map).fillna(0))

        total_extraction = f['extraction_corrected'].sum()
        total_displacement = f['displacement_attributed'].sum()
        total_harm = total_extraction + total_displacement

        # Per-flag totals
        flag_totals = f.groupby('flag', as_index=False).agg({
            'extraction_corrected': 'sum', 'displacement_attributed': 'sum'})
        flag_totals['total_harm'] = (flag_totals['extraction_corrected'] +
                                      flag_totals['displacement_attributed'])

        # Merge with subsidies
        sub_cols = sub[['iso3', 'fuel_subsidies']].copy()
        merged = flag_totals.rename(columns={'flag': 'iso3'}).merge(
            sub_cols, on='iso3', how='outer')
        for col in ['extraction_corrected', 'displacement_attributed',
                     'total_harm', 'fuel_subsidies']:
            merged[col] = merged[col].fillna(0)

        # Host damage
        host_damage = f.groupby('sovereign_iso3', as_index=False).agg({
            'extraction_corrected': 'sum', 'displacement_attributed': 'sum'})
        host_damage['total'] = (host_damage['extraction_corrected'] +
                                host_damage['displacement_attributed'])

        # Welfare under Sala 65%
        sala = 0.65
        net_welfare = global_fuel + total_displacement * sala  # sub saved + DWL

        # Harm per fuel dollar (Chinese)
        chn_harm = flag_totals[flag_totals['flag'] == 'CHN']['total_harm'].sum()
        chn_hpf = chn_harm / chn_fuel if chn_fuel > 0 else 0

        # Chinese non-China extraction
        non_chn_extraction = f[f['flag'] != 'CHN']['extraction_corrected'].sum()

        results.append({
            'cf': cf,
            'total_extraction': total_extraction,
            'non_chn_extraction': non_chn_extraction,
            'total_displacement': total_displacement,
            'total_harm': total_harm,
            'chn_harm': chn_harm,
            'chn_harm_per_fuel': chn_hpf,
            'net_welfare_reform': net_welfare,
            'harm_per_global_fuel': total_harm / global_fuel,
        })

    rdf = pd.DataFrame(results)

    # ── Print results ──
    pr(f"\n  {'CF':>5} {'Total ext':>12} {'Non-CHN ext':>13} {'Total harm':>12} "
       f"{'CHN $/fuel$':>12} {'Net welfare':>12} {'Harm/fuel$':>10}")
    pr("  " + "-" * 82)
    for _, r in rdf.iterrows():
        marker = " ← observed" if abs(r['cf'] - observed_cf) < 0.03 else ""
        pr(f"  {r['cf']:>5.2f} "
           f"${r['total_extraction']/1e9:>10.2f}B "
           f"${r['non_chn_extraction']/1e9:>11.2f}B "
           f"${r['total_harm']/1e9:>10.2f}B "
           f"${r['chn_harm_per_fuel']:>10.2f} "
           f"${r['net_welfare_reform']/1e9:>10.1f}B "
           f"${r['harm_per_global_fuel']:>8.2f}{marker}")

    # ── Key diagnostics ──
    pr(f"\n  === KEY DIAGNOSTICS ===")

    # 1. Net welfare is CF-invariant BY CONSTRUCTION (not an empirical finding)
    always_positive = (rdf['net_welfare_reform'] > 0).all()
    pr(f"\n  1. Net welfare is CF-invariant: {always_positive} (positive at all CFs)")
    pr(f"     This is a MODEL PROPERTY, not an empirical finding:")
    pr(f"     net welfare = subsidy savings + DWL recovered.")
    pr(f"     CF affects extraction, which is a TRANSFER (excluded from welfare).")
    pr(f"     The CF DOES matter for DISTRIBUTIONAL analysis — it determines")
    pr(f"     how much fish hosts lose and how the burden falls across countries.")

    # 2. At what CF does harm > subsidy for China?
    row_be = rdf[rdf['chn_harm_per_fuel'] >= 1.0]
    if len(row_be) > 0:
        cf_be = row_be.iloc[0]['cf']
        pr(f"\n  2. Chinese harm exceeds fuel cost at CF ≥ {cf_be:.2f}")
        pr(f"     At observed CF={observed_cf:.3f}: ${rdf.loc[rdf.cf.sub(observed_cf).abs().idxmin(), 'chn_harm_per_fuel']:.2f}/fuel$")
    else:
        pr(f"\n  2. Chinese harm never reaches $1/fuel$ in range tested")

    # 3. CF justification from first principles
    pr(f"\n  3. WHY CF < 1 (first-principles justification):")
    pr(f"     a) AIS tracks ALL foreign hours (transit, exploration, drifting)")
    pr(f"        not just fishing → overweights foreign presence")
    pr(f"     b) SAU total_rev includes ALL species, not just IUU-targeted ones")
    pr(f"     c) Domestic AIS hours contribute to denominator but not numerator")
    pr(f"     d) These biases make proportional-AIS too high → CF < 1 corrects")

    # 4. Sensitivity range
    cf_lo, cf_hi = 0.30, 0.80
    harm_lo = rdf.loc[rdf.cf.sub(cf_lo).abs().idxmin(), 'total_harm']
    harm_hi = rdf.loc[rdf.cf.sub(cf_hi).abs().idxmin(), 'total_harm']
    harm_obs = rdf.loc[rdf.cf.sub(observed_cf).abs().idxmin(), 'total_harm']
    pr(f"\n  4. Sensitivity range (CF={cf_lo:.2f} to {cf_hi:.2f}):")
    pr(f"     Total harm: ${harm_lo/1e9:.1f}B — ${harm_hi/1e9:.1f}B "
       f"(observed: ${harm_obs/1e9:.1f}B)")
    pr(f"     Harm range is ±{(harm_hi-harm_lo)/harm_obs/2*100:.0f}% around observed")

    # 5. Non-Chinese countries most affected by CF choice
    pr(f"\n  5. CF sensitivity is ONLY for non-Chinese flags.")
    pr(f"     China uses Method A directly ($5.59B). Non-Chinese extraction "
       f"scales linearly with CF.")
    non_chn_obs = rdf.loc[rdf.cf.sub(observed_cf).abs().idxmin(), 'non_chn_extraction']
    pr(f"     At observed CF: non-CHN = ${non_chn_obs/1e9:.2f}B "
       f"({non_chn_obs/(non_chn_obs + extraction_A)*100:.0f}% of total)")

    # ── Save results ──
    out_path = os.path.join(os.path.dirname(__file__), 'cf_sensitivity.parquet')
    rdf.to_parquet(out_path, index=False)
    pr(f"\n  Saved: cf_sensitivity.parquet ({len(rdf)} rows)")

    return rdf


if __name__ == '__main__':
    run_cf_sensitivity()
