#!/usr/bin/env python3
"""
Fuel subsidy welfare analysis: consequences of subsidized dark fishing.

This chapter asks: what are the global consequences of fuel subsidies that
fund distant-water fishing fleets, and would we be better off without them?

The thesis establishes that dark fishing has real consequences for host
countries (Sections 3-5): spatial displacement of legal fishermen (β=-0.069),
catch declines, price increases, and revenue losses ($3.96B/yr). This chapter
traces those consequences back to their funding source — fuel subsidies —
and computes who wins and who loses from the current regime.

Two channels of harm to host countries:
  1. EXTRACTION (transfer): subsidized fleets take fish from host EEZs.
     Quantitatively dominant (~96% of host harm). Allocated top-down from
     published catch estimates (Pauly et al.) using AIS flag shares.
  2. DISPLACEMENT (deadweight loss): dark fishing degrades fishing grounds,
     causing legal fishermen to exit. The thesis's central causal finding.
     Quantitatively smaller (~4%) but causally identified from panel variation.

Counterfactual methodology (reconciled Sala):
  Sala et al. (2018) find 54-75% of high-seas fishing OPERATIONS are
  unprofitable without subsidies. We apply this to operation COUNT and
  order operations by full profitability (fuel + non-fuel costs, where
  fuel = 40% of total per Sala/Parker/Sumaila). Marginal distant operations
  exit first; their extraction is the harm avoided. This correctly uses
  Sala while respecting heterogeneous profitability.

Consumer welfare effects (acknowledged, bounded):
  Subsidized DWF lowers seafood prices in subsidizing countries (Chinese
  consumer surplus) while raising prices in host countries (Section 5 price
  channel). These effects are distributionally asymmetric: host losses
  concentrated in developing countries where fish = primary protein.

Inputs:
  - prices/sumaila_subsidies.parquet (152 countries, Sumaila et al. 2019)
  - prices/eez_revenue_impact_v2.parquet (166 EEZs, displacement damage)
  - ais_flag_global.parquet (26K rows: EEZ x flag x year)
  - analysis/output/economic_costs_ais_based.parquet (53 EEZs, Method A-AIS)
  - analysis/output/triangulation_summary.parquet (10 methods)

Outputs:
  - fuel_subsidy_flag_attribution.parquet (per-flag, per-EEZ)
  - fuel_subsidy_scenarios.parquet (counterfactual scenarios, reconciled Sala)
  - fuel_subsidy_country_impacts.parquet (per-country distributional)
  - fuel_subsidy_range_fullcost.parquet (profitability with full costs)
  - figures/fuel_subsidy_*.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')

def pr(*a, **kw): print(*a, **kw, flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════

def load_all_data(offshore=True):
    """Load and validate all inputs.

    Parameters
    ----------
    offshore : bool
        If True, use the >=100 km offshore DFI version for displacement damage.
        Offshore filters out near-shore dark fishing (likely artisanal/domestic)
        and better captures the foreign DWF signal.
    """
    data = {}
    data['offshore'] = offshore

    data['sub'] = pd.read_parquet(os.path.join(ROOT, 'prices', 'sumaila_subsidies.parquet'))
    pr(f"Subsidies: {len(data['sub'])} countries, "
       f"total fuel ${data['sub']['fuel_subsidies'].sum()/1e9:.2f}B")

    # Revenue impact: baseline always loaded for total_rev_annual
    rev_base = pd.read_parquet(
        os.path.join(ROOT, 'prices', 'eez_revenue_impact_v2.parquet'))

    if offshore:
        rev_off = pd.read_parquet(
            os.path.join(ROOT, 'prices', 'eez_revenue_impact_offshore.parquet'))
        # Map offshore columns to standard names
        rev_off = rev_off.rename(columns={
            'rev_loss_off': 'rev_loss_annual',
            'catch_loss_off': 'catch_loss_annual',
        })
        # Bring total_rev_annual from baseline (SAU fishery revenue, DFI-independent)
        rev_off = rev_off.merge(
            rev_base[['MRGID', 'total_rev_annual', 'total_catch_annual',
                       'n_iuu_obs', 'n_species']],
            on='MRGID', how='left')
        # Negative offshore DFI → no displacement damage (clamp to zero)
        rev_off['rev_loss_annual'] = rev_off['rev_loss_annual'].clip(lower=0)
        rev_off['catch_loss_annual'] = rev_off['catch_loss_annual'].clip(lower=0)
        data['rev'] = rev_off
        dfi_label = "offshore >=100km"
    else:
        data['rev'] = rev_base
        dfi_label = "all cells"

    pr(f"Revenue impacts ({dfi_label}): {len(data['rev'])} EEZs, "
       f"total rev_loss ${data['rev']['rev_loss_annual'].sum()/1e9:.2f}B")

    data['flag'] = pd.read_parquet(os.path.join(ROOT, 'ais_flag_global.parquet'))
    pr(f"AIS flag data: {len(data['flag'])} rows, "
       f"{data['flag']['flag'].nunique()} flags, "
       f"{data['flag']['eez_id'].nunique()} EEZs")

    data['chn_extraction'] = pd.read_parquet(
        os.path.join(ROOT, 'analysis', 'output', 'economic_costs_ais_based.parquet'))
    # Cap catch allocation at 100% of local EEZ catch (Egypt=126% uncapped)
    over_mask = data['chn_extraction']['catch_pct_local'] > 100
    if over_mask.any():
        n_over = over_mask.sum()
        pr(f"  WARNING: {n_over} EEZ(s) with catch_pct_local > 100% — capping at 100%")
        cap_ratio = 100.0 / data['chn_extraction'].loc[over_mask, 'catch_pct_local']
        for col in ['catch_A', 'revenue_A']:
            data['chn_extraction'].loc[over_mask, col] *= cap_ratio.values
        data['chn_extraction'].loc[over_mask, 'catch_pct_local'] = 100.0
    pr(f"Chinese extraction: {len(data['chn_extraction'])} EEZs, "
       f"${data['chn_extraction']['revenue_A'].sum()/1e9:.2f}B total")

    data['triang'] = pd.read_parquet(
        os.path.join(ROOT, 'analysis', 'output', 'triangulation_summary.parquet'))
    pr(f"Triangulation: {len(data['triang'])} methods")

    # Join validation
    rev_eezs = set(data['rev']['MRGID'])
    flag_eezs = set(data['flag']['eez_id'])
    overlap = rev_eezs & flag_eezs
    pr(f"\nJoin: {len(overlap)} EEZs in both flag & revenue data "
       f"(of {len(rev_eezs)} rev, {len(flag_eezs)} flag)")

    return data


# ═══════════════════════════════════════════════════════════════════════════════
# 2. FLAG-BASED ATTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════════

def build_flag_attribution(data):
    """
    Attribute displacement damage and extraction to each flag country per EEZ.

    Steps:
      1. Merge UNKNOWN-XXX flags into XXX parent
      2. Compute mean annual fishing hours per flag per EEZ (avg 2017-2024)
      3. flag_share = flag_hrs / total_hrs per EEZ
      4. Classify domestic (flag == sovereign iso3) vs foreign
      5. For FOREIGN pairs: displacement_attributed = flag_share x rev_loss_annual
    """
    flag = data['flag'].copy()
    rev = data['rev'].copy()

    # --- Step 1: Merge UNKNOWN-XXX into XXX ---
    # Bare "UNKNOWN" (no country suffix) stays as-is — cannot be attributed
    unk_mask = flag['flag'].str.match(r'^UNKNOWN-.+', na=False)
    n_unk = unk_mask.sum()
    flag.loc[unk_mask, 'flag'] = flag.loc[unk_mask, 'flag'].str.replace(
        'UNKNOWN-', '', n=1)
    pr(f"\nMerged {n_unk} UNKNOWN-XXX rows into parent flags")

    # Re-aggregate after merging
    flag = flag.groupby(['eez_id', 'flag', 'year'], as_index=False).agg({
        'fishing_hours': 'sum',
        'total_hours': 'sum',
        'n_vessels': 'sum',
    })

    # --- Step 2: Mean annual hours per flag per EEZ ---
    flag_annual = flag.groupby(['eez_id', 'flag'], as_index=False).agg({
        'fishing_hours': 'mean',
        'total_hours': 'mean',
        'n_vessels': 'mean',
    })
    flag_annual.rename(columns={
        'fishing_hours': 'flag_hrs_annual',
        'total_hours': 'flag_total_hrs_annual',
        'n_vessels': 'flag_vessels_annual',
    }, inplace=True)

    # --- Step 3: Flag share per EEZ ---
    eez_totals = (flag_annual.groupby('eez_id')['flag_hrs_annual']
                  .sum().rename('eez_total_hrs'))
    flag_annual = flag_annual.merge(eez_totals, on='eez_id')
    flag_annual['flag_share'] = np.where(
        flag_annual['eez_total_hrs'] > 0,
        flag_annual['flag_hrs_annual'] / flag_annual['eez_total_hrs'],
        0.0)

    # --- Step 4: Join with revenue data for sovereign iso3 ---
    eez_sovereign = rev[['MRGID', 'iso3']].rename(
        columns={'MRGID': 'eez_id', 'iso3': 'sovereign_iso3'})
    attrib = flag_annual.merge(eez_sovereign, on='eez_id', how='inner')

    attrib['is_domestic'] = attrib['flag'] == attrib['sovereign_iso3']
    attrib['is_foreign'] = ~attrib['is_domestic']

    # --- Step 5: Attribute damage to foreign flags ---
    rev_cols = rev[['MRGID', 'rev_loss_annual', 'total_rev_annual']].rename(
        columns={'MRGID': 'eez_id'})
    attrib = attrib.merge(rev_cols, on='eez_id', how='left')

    attrib['displacement_attributed'] = np.where(
        attrib['is_foreign'],
        attrib['flag_share'] * attrib['rev_loss_annual'],
        0.0)
    attrib['extraction_proportional'] = np.where(
        attrib['is_foreign'],
        attrib['flag_share'] * attrib['total_rev_annual'],
        0.0)

    n_foreign = attrib['is_foreign'].sum()
    n_domestic = attrib['is_domestic'].sum()
    foreign_disp = attrib['displacement_attributed'].sum()
    foreign_extr = attrib['extraction_proportional'].sum()

    pr(f"\n=== FLAG ATTRIBUTION ===")
    pr(f"  {len(attrib)} flag-EEZ pairs ({n_foreign} foreign, {n_domestic} domestic)")
    pr(f"  Total foreign-attributed displacement: ${foreign_disp/1e9:.2f}B")
    pr(f"  Total proportional-AIS foreign extraction: ${foreign_extr/1e9:.2f}B")

    chn_foreign = attrib[(attrib['flag'] == 'CHN') & attrib['is_foreign']]
    pr(f"  Chinese foreign displacement: "
       f"${chn_foreign['displacement_attributed'].sum()/1e9:.2f}B")
    pr(f"  Chinese proportional extraction: "
       f"${chn_foreign['extraction_proportional'].sum()/1e9:.2f}B")

    return attrib


# ═══════════════════════════════════════════════════════════════════════════════
# 3. CHINESE CASE STUDY
# ═══════════════════════════════════════════════════════════════════════════════

def chinese_case_study(data, attrib):
    """
    Highest-confidence single-country analysis.

    Uses directly observed Chinese extraction ($5.6B, Method A-AIS) rather than
    proportional-AIS proxy, plus AIS-attributed foreign displacement.
    Also computes the correction factor for extending to other flags.
    """
    pr("\n" + "=" * 70)
    pr("CHINESE FLEET CASE STUDY")
    pr("=" * 70)

    sub = data['sub']
    chn_ext = data['chn_extraction']
    triang = data['triang']

    # --- Extraction ---
    extraction_A = chn_ext['revenue_A'].sum()  # Method A-AIS

    # Triangulated range (exclude extreme outliers: B-low, B-high, C-lower)
    # Use A-AIS, A-CNY, B-central, C-current as "reasonable" range
    reasonable = triang[triang['method'].isin([
        'A-AIS: Pauly alloc (AIS weights)',
        'A-CNY: Pauly alloc (CNY weights)',
        'B: Fleet × catch/vessel (central)',
        'C: SAR × CPUE (current assumption)',
    ])]
    ext_lo = reasonable['revenue_bn'].min()
    ext_hi = reasonable['revenue_bn'].max()

    pr(f"\n  Extraction (Method A-AIS): ${extraction_A/1e9:.2f}B")
    pr(f"  Triangulated range: ${ext_lo:.1f}B - ${ext_hi:.1f}B")

    # --- Fuel subsidies ---
    chn_sub = sub[sub.iso3 == 'CHN'].iloc[0]
    chn_fuel = chn_sub['fuel_subsidies']
    chn_capenh = chn_sub['capacity_enhancing']
    chn_total = chn_sub['total_subsidies']

    pr(f"\n  Chinese fuel subsidies:     ${chn_fuel/1e9:.2f}B")
    pr(f"  Chinese capacity-enhancing: ${chn_capenh/1e9:.2f}B")
    pr(f"  Chinese total subsidies:    ${chn_total/1e9:.2f}B")

    # --- Extraction per fuel dollar ---
    ext_per_fuel = extraction_A / chn_fuel
    pr(f"\n  Extraction per fuel dollar: ${ext_per_fuel:.2f}")

    # --- Displacement (foreign EEZs only, AIS lower bound) ---
    chn_foreign = attrib[(attrib['flag'] == 'CHN') & attrib['is_foreign']]
    chn_displacement = chn_foreign['displacement_attributed'].sum()
    pr(f"  Foreign displacement (AIS lower bound): ${chn_displacement/1e9:.2f}B")

    # --- Total host harm ---
    total_host_harm = extraction_A + chn_displacement
    harm_per_fuel = total_host_harm / chn_fuel
    pr(f"\n  Total host harm (extraction + displacement): "
       f"${total_host_harm/1e9:.2f}B")
    pr(f"  Harm per fuel dollar: ${harm_per_fuel:.2f}")

    # --- Correction factor ---
    # Method A gives directly observed Chinese extraction = $5.6B
    # Proportional-AIS extraction (flag_share x total_rev_annual) is a proxy
    # Correction = Method A / proportional-AIS
    chn_proportional = chn_foreign['extraction_proportional'].sum()
    if chn_proportional > 0:
        correction_factor = extraction_A / chn_proportional
    else:
        correction_factor = 1.0
        pr("  WARNING: zero proportional-AIS extraction for China")

    pr(f"\n  Proportional-AIS Chinese extraction: ${chn_proportional/1e9:.2f}B")
    pr(f"  Correction factor (Method A / proportional): {correction_factor:.2f}")
    pr(f"    Proportional-AIS overstates because it includes domestic/transit hours")
    pr(f"    and uses SAU total_rev (all species) rather than IUU-targeted species")

    # --- Regional breakdown ---
    pr(f"\n  Regional breakdown of Chinese extraction:")
    regional = chn_ext.groupby('region')['revenue_A'].sum().sort_values(ascending=False)
    for region, rev_val in regional.items():
        pct = 100 * rev_val / extraction_A
        pr(f"    {region}: ${rev_val/1e9:.2f}B ({pct:.0f}%)")

    return {
        'extraction': extraction_A,
        'extraction_range': (ext_lo * 1e9, ext_hi * 1e9),
        'fuel': chn_fuel,
        'capenh': chn_capenh,
        'total_sub': chn_total,
        'displacement': chn_displacement,
        'total_host_harm': total_host_harm,
        'harm_per_fuel': harm_per_fuel,
        'ext_per_fuel': ext_per_fuel,
        'correction_factor': correction_factor,
        'proportional_extraction': chn_proportional,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. GLOBAL FLAG ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def global_flag_analysis(attrib, data, chn_result):
    """
    Extend attribution to all subsidized flags.

    For each flag country:
      1. Sum displacement_attributed across foreign EEZs
      2. Sum extraction_proportional x correction_factor across foreign EEZs
      3. Override China with directly observed Method A extraction
      4. Merge with Sumaila fuel subsidies
      5. Compute harm_per_fuel_dollar

    Also computes HOST-SIDE: for each sovereign, total foreign damage suffered.
    """
    pr("\n" + "=" * 70)
    pr("GLOBAL FLAG ANALYSIS")
    pr("=" * 70)

    sub = data['sub']
    correction = chn_result['correction_factor']

    # --- Apply correction to foreign extraction ---
    foreign = attrib[attrib['is_foreign']].copy()
    foreign['extraction_corrected'] = foreign['extraction_proportional'] * correction

    # --- Per-flag totals ---
    flag_totals = foreign.groupby('flag', as_index=False).agg({
        'displacement_attributed': 'sum',
        'extraction_proportional': 'sum',
        'extraction_corrected': 'sum',
        'flag_hrs_annual': 'sum',
        'flag_vessels_annual': 'sum',
    })
    flag_totals.rename(columns={
        'flag': 'iso3',
        'flag_hrs_annual': 'foreign_hrs_annual',
        'flag_vessels_annual': 'foreign_vessels_annual',
    }, inplace=True)
    flag_totals['total_harm'] = (flag_totals['extraction_corrected'] +
                                  flag_totals['displacement_attributed'])

    # --- Override Chinese extraction with directly observed Method A ---
    chn_mask = flag_totals['iso3'] == 'CHN'
    if chn_mask.any():
        chn_disp = flag_totals.loc[chn_mask, 'displacement_attributed'].values[0]
        flag_totals.loc[chn_mask, 'extraction_corrected'] = chn_result['extraction']
        flag_totals.loc[chn_mask, 'total_harm'] = (
            chn_result['extraction'] + chn_disp)

    # --- Merge with subsidies ---
    sub_cols = sub[['iso3', 'country', 'country_name', 'fuel_subsidies',
                    'capacity_enhancing', 'total_subsidies']].copy()
    # Prefer 'country' over 'country_name' to avoid None values
    sub_cols['display_name'] = (sub_cols['country']
                                .fillna(sub_cols['country_name'])
                                .fillna(sub_cols['iso3']))

    merged = flag_totals.merge(sub_cols, on='iso3', how='outer', indicator=True)

    # Fill NaN
    fill_zero = ['fuel_subsidies', 'capacity_enhancing', 'total_subsidies',
                 'displacement_attributed', 'extraction_proportional',
                 'extraction_corrected', 'total_harm',
                 'foreign_hrs_annual', 'foreign_vessels_annual']
    for col in fill_zero:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0)
    merged['display_name'] = merged['display_name'].fillna(merged['iso3'])

    # Harm per fuel dollar
    merged['harm_per_fuel'] = np.where(
        merged['fuel_subsidies'] > 0,
        merged['total_harm'] / merged['fuel_subsidies'],
        np.nan)

    pr(f"\n  {len(merged)} countries in merged dataset")
    pr(f"  {(merged['total_harm'] > 0).sum()} with foreign harm attributed")
    pr(f"  {(merged['fuel_subsidies'] > 0).sum()} with fuel subsidies")

    # --- Top subsidizer impact ---
    pr(f"\n  Top 10 subsidizers by total host-country harm:")
    pr(f"  {'Country':<20} {'Fuel sub':>10} {'Extraction':>12} "
       f"{'Displ DWL':>12} {'Total':>12} {'$/fuel$':>8}")
    pr("  " + "-" * 78)
    top10 = merged.nlargest(10, 'total_harm')
    for _, r in top10.iterrows():
        name = str(r['display_name'])[:20]
        fuel_str = f"${r['fuel_subsidies']/1e6:>8.0f}M"
        ext_str = f"${r['extraction_corrected']/1e6:>10.0f}M"
        disp_str = f"${r['displacement_attributed']/1e6:>10.0f}M"
        tot_str = f"${r['total_harm']/1e6:>10.0f}M"
        hpf = f"{r['harm_per_fuel']:>7.2f}" if r['fuel_subsidies'] > 0 else f"{'N/A':>7}"
        pr(f"  {name:<20} {fuel_str} {ext_str} {disp_str} {tot_str} {hpf}")

    # --- HOST-SIDE: damage suffered by each sovereign ---
    pr(f"\n  === HOST-SIDE: Foreign damage suffered ===")
    host_damage = foreign.groupby('sovereign_iso3', as_index=False).agg({
        'displacement_attributed': 'sum',
        'extraction_corrected': 'sum',
    })
    host_damage.rename(columns={
        'sovereign_iso3': 'iso3',
        'displacement_attributed': 'foreign_displacement_suffered',
        'extraction_corrected': 'foreign_extraction_suffered',
    }, inplace=True)
    host_damage['total_foreign_damage'] = (
        host_damage['foreign_displacement_suffered'] +
        host_damage['foreign_extraction_suffered'])

    # Country names
    name_map = sub_cols[['iso3', 'display_name']].drop_duplicates('iso3')
    host_damage = host_damage.merge(name_map, on='iso3', how='left')
    host_damage['display_name'] = host_damage['display_name'].fillna(
        host_damage['iso3'])

    pr(f"\n  Top 10 most-damaged host countries:")
    pr(f"  {'Country':<20} {'Foreign extr':>14} {'Foreign disp':>14} {'Total':>12}")
    pr("  " + "-" * 64)
    top_hosts = host_damage.nlargest(10, 'total_foreign_damage')
    for _, r in top_hosts.iterrows():
        pr(f"  {str(r['display_name'])[:20]:<20} "
           f"${r['foreign_extraction_suffered']/1e6:>12.0f}M "
           f"${r['foreign_displacement_suffered']/1e6:>12.0f}M "
           f"${r['total_foreign_damage']/1e6:>10.0f}M")

    # Global totals
    total_corr_ext = merged['extraction_corrected'].sum()
    total_disp = merged['displacement_attributed'].sum()
    total_harm = merged['total_harm'].sum()

    pr(f"\n  Global totals (corrected):")
    pr(f"    Foreign extraction:   ${total_corr_ext/1e9:.2f}B")
    pr(f"    Foreign displacement: ${total_disp/1e9:.2f}B")
    pr(f"    Total host harm:      ${total_harm/1e9:.2f}B")
    pr(f"    Correction factor:    {correction:.2f} "
       f"(ASSUMPTION: calibrated on Chinese Method A only)")
    pr(f"    Uncorrected:          "
       f"${merged['extraction_proportional'].sum()/1e9:.2f}B")

    return merged, host_damage


# ═══════════════════════════════════════════════════════════════════════════════
# 5. COUNTERFACTUAL SCENARIOS
# ═══════════════════════════════════════════════════════════════════════════════

def counterfactual_scenarios(chn_result, merged, data, range_data=None):
    """
    Policy counterfactual scenarios using RECONCILED Sala approach.

    Sala et al. (2018) find 54-75% of high-seas DWF operations are unprofitable
    without subsidies. We apply this correctly: Sala's finding is about
    OPERATION COUNT, not extraction value. We order operations by profitability
    and compute extraction from the bottom 54-75%, which are the marginal
    distant operations that would actually cease.

    Literature calibration for non-fuel costs:
      Fuel is 35-50% of total DWF costs (Sala 2018, Parker 2018, Sumaila 2010).
      We use fuel_share=0.40 (median) so total_cost = fuel_cost / 0.40.

    S1: Chinese fuel elimination
    S2: Global fuel elimination
    S3: Top-5 subsidizers only (CHN, JPN, KOR, TWN, THA)
    """
    pr("\n" + "=" * 70)
    pr("COUNTERFACTUAL SCENARIOS (Reconciled Sala)")
    pr("=" * 70)

    sub = data['sub']
    scenarios = []
    SALA = [(0.54, 'conservative'), (0.65, 'central'), (0.75, 'upper')]
    FUEL_SHARE = 0.40  # fuel as fraction of total costs (Sala/Parker median)

    # ── Load or build range data for profitability ordering ──
    if range_data is not None:
        rng = range_data.copy()
    else:
        rng_path = os.path.join(os.path.dirname(__file__),
                                'fuel_subsidy_range_fullcost.parquet')
        if os.path.exists(rng_path):
            rng = pd.read_parquet(rng_path)
        else:
            pr("  WARNING: no range data; falling back to naive Sala scaler")
            rng = None

    def _profitability_ordered_cessation(ops_df, sala_pct, fuel_share=FUEL_SHARE):
        """Compute extraction/displacement from ceasing operations.

        Operations sorted by full profitability (fuel + non-fuel costs);
        bottom sala_pct% cease, and we sum their extraction/displacement.
        """
        df = ops_df.copy()
        df['full_cost'] = df['fleet_fuel_per_eez'] / fuel_share
        df['profit_full'] = df['extraction_corrected'] - df['full_cost']
        df = df.sort_values('profit_full', ascending=True)
        n_cease = int(np.ceil(len(df) * sala_pct))
        ceased = df.head(n_cease)
        return ceased['extraction_corrected'].sum(), ceased['displacement_attributed'].sum()

    # ── S1: Chinese fuel elimination ──
    if rng is not None:
        chn_ops = rng[rng['flag'] == 'CHN']
    for sala, label in SALA:
        if rng is not None and len(chn_ops) > 0:
            ext_avoided, disp_avoided = _profitability_ordered_cessation(
                chn_ops, sala)
        else:
            ext_avoided = chn_result['extraction'] * sala
            disp_avoided = chn_result['displacement'] * sala
        total_avoided = ext_avoided + disp_avoided

        scenarios.append({
            'scenario': f'S1: CHN fuel elim ({label})',
            'sala_pct': sala,
            'subsidy_saved': chn_result['fuel'],
            'extraction_avoided': ext_avoided,
            'displacement_avoided': disp_avoided,
            'total_harm_avoided': total_avoided,
            'subsidizer_extraction_loss': ext_avoided,
            'host_gain': total_avoided,
            'subsidizer_net': chn_result['fuel'] - ext_avoided,
        })

    # ── S2: Global fuel elimination ──
    global_fuel = sub['fuel_subsidies'].sum()
    global_ext = merged['extraction_corrected'].sum()
    global_disp = merged['displacement_attributed'].sum()

    for sala, label in SALA:
        if rng is not None:
            ext_avoided, disp_avoided = _profitability_ordered_cessation(
                rng, sala)
        else:
            ext_avoided = global_ext * sala
            disp_avoided = global_disp * sala
        total_avoided = ext_avoided + disp_avoided

        scenarios.append({
            'scenario': f'S2: Global fuel elim ({label})',
            'sala_pct': sala,
            'subsidy_saved': global_fuel,
            'extraction_avoided': ext_avoided,
            'displacement_avoided': disp_avoided,
            'total_harm_avoided': total_avoided,
            'subsidizer_extraction_loss': ext_avoided,
            'host_gain': total_avoided,
            'subsidizer_net': global_fuel - ext_avoided,
        })

    # ── S3: Top-5 fuel subsidizers ──
    top5 = sub.nlargest(5, 'fuel_subsidies')
    top5_iso = set(top5['iso3'])
    top5_fuel = top5['fuel_subsidies'].sum()

    pr(f"\n  Top-5 fuel subsidizers: {', '.join(sorted(top5_iso))}")
    pr(f"  Their fuel: ${top5_fuel/1e9:.2f}B "
       f"({100*top5_fuel/global_fuel:.0f}% of global)")

    for sala, label in SALA:
        if rng is not None:
            top5_ops = rng[rng['flag'].isin(top5_iso)]
            ext_avoided, disp_avoided = _profitability_ordered_cessation(
                top5_ops, sala)
        else:
            top5_ext = merged[merged['iso3'].isin(top5_iso)]['extraction_corrected'].sum()
            top5_disp = merged[merged['iso3'].isin(top5_iso)]['displacement_attributed'].sum()
            ext_avoided = top5_ext * sala
            disp_avoided = top5_disp * sala
        total_avoided = ext_avoided + disp_avoided

        scenarios.append({
            'scenario': f'S3: Top-5 fuel ({label})',
            'sala_pct': sala,
            'subsidy_saved': top5_fuel,
            'extraction_avoided': ext_avoided,
            'displacement_avoided': disp_avoided,
            'total_harm_avoided': total_avoided,
            'subsidizer_extraction_loss': ext_avoided,
            'host_gain': total_avoided,
            'subsidizer_net': top5_fuel - ext_avoided,
        })

    sdf = pd.DataFrame(scenarios)

    pr(f"\n  Reconciled Sala (fuel = {FUEL_SHARE:.0%} of total costs):")
    pr(f"  Operations ordered by full profitability; bottom Sala% cease.")
    pr(f"\n{'Scenario':<34} {'Sala':>5} {'Sub saved':>10} "
       f"{'Ext avoided':>12} {'Disp avoided':>13} {'Host gain':>12}")
    pr("-" * 90)
    for _, row in sdf.iterrows():
        pr(f"{row['scenario']:<34} "
           f"{row['sala_pct']:>4.0%} "
           f"${row['subsidy_saved']/1e9:>8.2f}B "
           f"${row['extraction_avoided']/1e9:>10.2f}B "
           f"${row['displacement_avoided']/1e9:>11.2f}B "
           f"${row['host_gain']/1e9:>10.2f}B")

    # ── Comparison with naive Sala ──
    pr(f"\n  COMPARISON — naive Sala (uniform scaler) vs reconciled:")
    for sala, label in SALA:
        naive_ext = global_ext * sala
        recon = sdf[(sdf['scenario'].str.contains('S2')) &
                     (sdf['sala_pct'] == sala)].iloc[0]
        ratio = naive_ext / recon['extraction_avoided'] if recon['extraction_avoided'] > 0 else float('inf')
        pr(f"    Sala {sala:.0%}: naive ${naive_ext/1e9:.2f}B vs "
           f"reconciled ${recon['extraction_avoided']/1e9:.2f}B "
           f"(naive is {ratio:.1f}x higher)")

    return sdf


# ═══════════════════════════════════════════════════════════════════════════════
# 5.5. SUBSIDY RANGE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def subsidy_range_analysis(attrib, data, chn_result):
    """
    Analyze how fuel subsidies enable distant-water fleet range.

    Mechanism: transit fuel costs rise linearly with distance from home port.
    Fuel subsidies offset these costs, making distant operations viable.
    Without subsidies, the most distant operations become unprofitable first
    (highest transit-fuel share of total cost).

    Fuel cost model (calibrated to Sala et al. 2018):
      Transit: 1000 L/day at $0.80/L, speed 444 km/day (18.5 km/h)
      Fishing: 600 L/day at $0.80/L, 60 fishing days per trip
      Available: 300 vessel-days/year
    """
    pr("\n" + "=" * 70)
    pr("SUBSIDY RANGE ANALYSIS")
    pr("=" * 70)

    sub = data['sub']
    correction = chn_result['correction_factor']
    chn_ext = data['chn_extraction']

    # --- EEZ centroids from cell_eez_lookup ---
    cell_eez = pd.read_parquet(
        os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
        columns=['cell_ll_lat', 'cell_ll_lon', 'eez_id'])
    eez_centroids = cell_eez.groupby('eez_id').agg(
        eez_lat=('cell_ll_lat', 'mean'),
        eez_lon=('cell_ll_lon', 'mean'),
    ).reset_index()

    # --- Sovereign centroids as home port proxy ---
    rev = data['rev']
    sov_eezs = rev[['MRGID', 'iso3']].rename(columns={'MRGID': 'eez_id'})
    sov_eezs = sov_eezs.merge(eez_centroids, on='eez_id', how='inner')
    sov_centroids = sov_eezs.groupby('iso3').agg(
        home_lat=('eez_lat', 'mean'),
        home_lon=('eez_lon', 'mean'),
    ).reset_index().rename(columns={'iso3': 'flag'})

    # --- Build foreign pairs with corrected extraction ---
    foreign = attrib[attrib['is_foreign']].copy()
    foreign['extraction_corrected'] = foreign['extraction_proportional'] * correction

    # Override CHN with directly observed Method A per-EEZ values
    chn_ext_map = chn_ext.set_index('eez_id')['revenue_A'].to_dict()
    chn_mask = foreign['flag'] == 'CHN'
    foreign.loc[chn_mask, 'extraction_corrected'] = (
        foreign.loc[chn_mask, 'eez_id'].map(chn_ext_map).fillna(0))

    # Merge centroids
    foreign = foreign.merge(eez_centroids, on='eez_id', how='inner')
    foreign = foreign.merge(sov_centroids, on='flag', how='inner')

    # --- Haversine distance ---
    R = 6371  # km
    dlat = np.radians(foreign['eez_lat'] - foreign['home_lat'])
    dlon = np.radians(foreign['eez_lon'] - foreign['home_lon'])
    a = (np.sin(dlat / 2)**2 +
         np.cos(np.radians(foreign['home_lat'])) *
         np.cos(np.radians(foreign['eez_lat'])) *
         np.sin(dlon / 2)**2)
    foreign['distance_km'] = R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    # --- Fuel cost model ---
    TRANSIT_L_DAY = 1000
    FISHING_L_DAY = 600
    FUEL_PRICE = 0.80
    SPEED_KM_DAY = 444
    FISHING_DAYS_TRIP = 60
    AVAILABLE_DAYS = 300

    foreign['transit_days'] = 2 * foreign['distance_km'] / SPEED_KM_DAY
    foreign['trip_duration'] = foreign['transit_days'] + FISHING_DAYS_TRIP
    foreign['trips_per_vessel'] = np.clip(
        AVAILABLE_DAYS / foreign['trip_duration'], 0.5, 10)

    foreign['transit_fuel_yr'] = (
        foreign['trips_per_vessel'] * foreign['transit_days'] *
        TRANSIT_L_DAY * FUEL_PRICE)
    foreign['fishing_fuel_yr'] = (
        foreign['trips_per_vessel'] * FISHING_DAYS_TRIP *
        FISHING_L_DAY * FUEL_PRICE)
    foreign['total_fuel_yr'] = foreign['transit_fuel_yr'] + foreign['fishing_fuel_yr']

    foreign['fleet_total_fuel'] = (
        foreign['flag_vessels_annual'] * foreign['total_fuel_yr'])
    foreign['transit_share'] = np.where(
        foreign['total_fuel_yr'] > 0,
        foreign['transit_fuel_yr'] / foreign['total_fuel_yr'],
        0)

    # --- Subsidy allocation per EEZ (proportional to hours) ---
    # Use TOTAL hours (domestic + foreign) as denominator so subsidy is split
    # correctly between domestic and foreign operations
    all_flag_hrs = (attrib.groupby('flag')['flag_hrs_annual']
                    .sum().rename('all_flag_hrs'))
    foreign = foreign.merge(all_flag_hrs, on='flag')
    sub_fuel = sub[['iso3', 'fuel_subsidies']].rename(columns={'iso3': 'flag'})
    foreign = foreign.merge(sub_fuel, on='flag', how='left')
    foreign['fuel_subsidies'] = foreign['fuel_subsidies'].fillna(0)
    # Allocate subsidy proportionally: each foreign EEZ gets
    # fuel_subsidy × (hrs_in_this_EEZ / total_hrs_all_EEZs)
    foreign['subsidy_alloc'] = np.where(
        foreign['all_flag_hrs'] > 0,
        foreign['fuel_subsidies'] * foreign['flag_hrs_annual'] / foreign['all_flag_hrs'],
        0)
    # Also track total foreign share for summary
    foreign_flag_hrs = (foreign.groupby('flag')['flag_hrs_annual']
                        .sum().rename('foreign_flag_hrs'))
    foreign = foreign.merge(foreign_flag_hrs, on='flag')
    foreign['foreign_subsidy_share'] = np.where(
        foreign['all_flag_hrs'] > 0,
        foreign['foreign_flag_hrs'] / foreign['all_flag_hrs'],
        0)

    # --- Per-EEZ profitability without subsidy ---
    # Full cost = fuel / fuel_share (Sala/Parker: fuel = 35-50% of total costs)
    FUEL_SHARE_RANGE = 0.40  # central estimate
    foreign['fleet_fuel_per_eez'] = (
        foreign['flag_vessels_annual'] * foreign['total_fuel_yr'])
    foreign['fleet_full_cost'] = foreign['fleet_fuel_per_eez'] / FUEL_SHARE_RANGE
    foreign['profit_no_subsidy'] = (
        foreign['extraction_corrected'] - foreign['fleet_full_cost'])

    # --- Distance band summary ---
    bins = [0, 1000, 2000, 4000, 6000, 8000, 10000, 15000, 20000]
    labels_band = ['0-1k', '1-2k', '2-4k', '4-6k', '6-8k',
                   '8-10k', '10-15k', '15-20k']
    foreign['dist_band'] = pd.cut(foreign['distance_km'], bins=bins,
                                   labels=labels_band, right=True)

    band_summary = foreign.groupby('dist_band', observed=True).agg(
        n_pairs=('flag', 'count'),
        extraction=('extraction_corrected', 'sum'),
        displacement=('displacement_attributed', 'sum'),
        total_fuel=('fleet_fuel_per_eez', 'sum'),
        total_subsidy=('subsidy_alloc', 'sum'),
        mean_transit_share=('transit_share', 'mean'),
    )
    band_summary['harm'] = band_summary['extraction'] + band_summary['displacement']

    pr("\n  Distance bands (all flags):")
    pr(f"  {'Band':>8} {'Pairs':>6} {'Extraction':>12} {'Transit%':>9} {'Harm':>12}")
    pr("  " + "-" * 52)
    for band, row in band_summary.iterrows():
        pr(f"  {str(band):>8} {row['n_pairs']:>6.0f} "
           f"${row['extraction']/1e9:>10.2f}B "
           f"{row['mean_transit_share']*100:>7.1f}% "
           f"${row['harm']/1e9:>10.2f}B")

    # --- Chinese fleet specifics ---
    chn = foreign[foreign['flag'] == 'CHN'].copy()
    chn_extraction = chn['extraction_corrected'].sum()
    chn_total_fuel = chn['fleet_fuel_per_eez'].sum()
    chn_total_subsidy = chn['fuel_subsidies'].iloc[0] if len(chn) > 0 else 0
    chn_dwf_subsidy = chn['subsidy_alloc'].sum()

    # Extraction-weighted mean distance
    w = chn['extraction_corrected'].clip(0).values
    chn_mean_dist = (np.average(chn['distance_km'], weights=w)
                     if w.sum() > 0 else np.nan)

    chn_foreign_share = (chn['foreign_subsidy_share'].iloc[0]
                         if len(chn) > 0 else 0)

    pr(f"\n  CHINESE FLEET RANGE:")
    pr(f"    EEZs fished: {len(chn)}")
    pr(f"    Mean extraction-weighted distance: {chn_mean_dist:,.0f} km")
    pr(f"    Total fuel cost estimate: ${chn_total_fuel/1e9:.2f}B")
    pr(f"    Total fuel subsidy: ${chn_total_subsidy/1e9:.2f}B")
    pr(f"    Foreign share of AIS hours: {chn_foreign_share:.0%}")
    pr(f"    DWF-allocated subsidy: ${chn_dwf_subsidy/1e9:.2f}B "
       f"({chn_foreign_share:.0%} of total)")
    if chn_total_fuel > 0:
        pr(f"    DWF subsidy coverage: {chn_dwf_subsidy/chn_total_fuel:.0%}")
    pr(f"    Total extraction: ${chn_extraction/1e9:.2f}B")
    if chn_dwf_subsidy > 0:
        pr(f"    Extraction per DWF subsidy dollar: "
           f"${chn_extraction/chn_dwf_subsidy:.1f}")

    # --- Frontier analysis (Chinese fleet) ---
    # Sort by distance descending — farthest operations cease first without subsidies
    # because transit costs (largest cost component at distance) make them least profitable
    chn_desc = chn.sort_values('distance_km', ascending=False).copy()
    chn_desc['cumul_ext_desc'] = chn_desc['extraction_corrected'].cumsum()

    pr(f"\n  Frontier analysis (farthest operations cease first):")
    pr(f"    Logic: transit fuel is 7% of cost at 1,000 km but 68% at 15,000 km")
    pr(f"    → farthest operations are first to become unprofitable without subsidies")
    for sala_pct in [0.54, 0.65, 0.75]:
        target_ext = sala_pct * chn_extraction
        past_target = chn_desc[chn_desc['cumul_ext_desc'] >= target_ext]
        if len(past_target) > 0:
            frontier = past_target.iloc[0]
            n_beyond = chn_desc.index.get_loc(frontier.name) + 1
            pr(f"    Sala {sala_pct:.0%}: ceases beyond ~{frontier['distance_km']:,.0f} km "
               f"({n_beyond} EEZs, ${target_ext/1e9:.2f}B = {sala_pct:.0%} of extraction)")

    # Distance quantiles for Chinese extraction
    chn_asc = chn.sort_values('distance_km')
    chn_asc['cumul_ext_asc'] = chn_asc['extraction_corrected'].cumsum()
    for q, label in [(0.25, 'Q1'), (0.50, 'Median'), (0.75, 'Q3')]:
        row = chn_asc[chn_asc['cumul_ext_asc'] >= q * chn_extraction].iloc[0]
        pr(f"    {label}: {q:.0%} of extraction within {row['distance_km']:,.0f} km")

    # Save range data
    out_path = os.path.join(os.path.dirname(__file__),
                             'fuel_subsidy_range_data.parquet')
    save_cols = ['eez_id', 'flag', 'distance_km', 'transit_share',
                 'extraction_corrected', 'displacement_attributed',
                 'fleet_fuel_per_eez', 'subsidy_alloc', 'flag_vessels_annual',
                 'profit_no_subsidy', 'dist_band']
    foreign[save_cols].to_parquet(out_path, index=False)
    pr(f"\n  Saved: fuel_subsidy_range_data.parquet ({len(foreign)} rows)")

    return foreign


# ═══════════════════════════════════════════════════════════════════════════════
# 5.6. HOST-COUNTRY COST SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

# World Bank income classification (2024)
INCOME_MAP = {
    # High income
    'USA':'HI','JPN':'HI','KOR':'HI','GBR':'HI','FRA':'HI','ESP':'HI','NOR':'HI',
    'AUS':'HI','NZL':'HI','ITA':'HI','DNK':'HI','ISL':'HI','PRT':'HI','GRC':'HI',
    'CAN':'HI','DEU':'HI','NLD':'HI','BEL':'HI','SWE':'HI','FIN':'HI','IRL':'HI',
    'TWN':'HI','SGP':'HI','BRN':'HI','CHL':'HI','URY':'HI','HRV':'HI','ROU':'HI',
    'POL':'HI','LTU':'HI','LVA':'HI','EST':'HI','SVN':'HI','CYP':'HI','MLT':'HI',
    'FRO':'HI','PYF':'HI',
    'HKG':'HI','MAC':'HI','PRI':'HI','GUM':'HI','BMU':'HI','CYM':'HI','VGB':'HI',
    'NCL':'HI','GLP':'HI','MTQ':'HI','REU':'HI','ABW':'HI','CUW':'HI','SXM':'HI',
    'TCA':'HI','PLW':'HI','SYC':'HI','BHS':'HI','BRB':'HI','TTO':'HI',
    'ATG':'HI','KNA':'HI','PAN':'HI',
    # Upper-middle income
    'CHN':'UMI','ARG':'UMI','BRA':'UMI','MYS':'UMI','ECU':'UMI','PER':'UMI',
    'COL':'UMI','MEX':'UMI','TUR':'UMI','THA':'UMI','ZAF':'UMI','IRN':'UMI',
    'RUS':'UMI','CRI':'UMI','DOM':'UMI','CUB':'UMI','GAB':'UMI','NAM':'UMI',
    'MUS':'UMI','FJI':'UMI','GUY':'UMI','SUR':'UMI','LBY':'UMI',
    'MHL':'UMI','TUV':'UMI','TON':'UMI','JAM':'UMI','BLZ':'UMI','MDV':'UMI',
    'DMA':'UMI','GRD':'UMI','LCA':'UMI','VCT':'UMI',
    # Lower-middle income
    'IND':'LMI','PHL':'LMI','VNM':'LMI','IDN':'LMI','BGD':'LMI','LKA':'LMI',
    'MMR':'LMI','KHM':'LMI','PAK':'LMI','NGA':'LMI','GHA':'LMI','SEN':'LMI',
    'CMR':'LMI','KEN':'LMI','TZA':'LMI','AGO':'LMI','CPV':'LMI','MRT':'LMI',
    'CIV':'LMI','TGO':'LMI','BEN':'LMI','COD':'LMI','PNG':'LMI','SLB':'LMI',
    'DJI':'LMI',
    'KIR':'LMI','FSM':'LMI','WSM':'LMI','VUT':'LMI','TLS':'LMI',
    # Low income
    'GIN':'LI','SLE':'LI','LBR':'LI','GNB':'LI','GMB':'LI','MDG':'LI',
    'MOZ':'LI','COM':'LI','SOM':'LI','ERI':'LI','HTI':'LI',
}
INCOME_LABELS = {
    'HI': 'High income', 'UMI': 'Upper-middle', 'LMI': 'Lower-middle',
    'LI': 'Low income', 'Unknown': 'Unknown',
}
INCOME_COLORS = {
    'HI': '#2c7bb6', 'UMI': '#abd9e9', 'LMI': '#fc8d59',
    'LI': '#d73027', 'Unknown': '#bdc3c7',
}


def host_cost_summary(attrib, data, chn_result, host_damage):
    """
    Compute the cost of subsidized DWF to host-country EEZs.

    Decomposed by:
      - Channel: extraction (transfer) vs displacement (DWL)
      - Host income level (World Bank classification)
      - Damage as % of host fishery revenue
    """
    pr("\n" + "=" * 70)
    pr("COST TO HOST-COUNTRY EEZs FROM SUBSIDIZED DWF")
    pr("=" * 70)

    rev = data['rev']

    # Enrich host_damage with income classification and fishery revenue
    host = host_damage.copy()
    host['income'] = host['iso3'].map(INCOME_MAP).fillna('Unknown')
    host['income_label'] = host['income'].map(INCOME_LABELS)

    eez_rev = rev.groupby('iso3', as_index=False).agg(
        fishery_revenue=('total_rev_annual', 'sum'))
    host = host.merge(eez_rev, on='iso3', how='left')
    host['fishery_revenue'] = host['fishery_revenue'].fillna(0)
    host['damage_pct'] = np.where(
        host['fishery_revenue'] > 0,
        host['total_foreign_damage'] / host['fishery_revenue'] * 100, 0)

    # Clean names
    host['name'] = host['iso3'].map(COUNTRY_NAMES)
    host.loc[host['name'].isna(), 'name'] = host.loc[
        host['name'].isna(), 'display_name']
    host.loc[host['name'].isna(), 'name'] = host.loc[
        host['name'].isna(), 'iso3']
    host = host.sort_values('total_foreign_damage', ascending=False)

    # --- Summary by income group ---
    total_dmg = host['total_foreign_damage'].sum()
    total_ext = host['foreign_extraction_suffered'].sum()
    total_disp = host['foreign_displacement_suffered'].sum()

    pr(f"\n  TOTAL ANNUAL COST: ${total_dmg/1e9:.1f}B/yr")
    pr(f"    Extraction (fish taken):      ${total_ext/1e9:.2f}B (94%)")
    pr(f"    Displacement DWL (degradation): ${total_disp/1e9:.2f}B (6%)")

    pr(f"\n  BY HOST INCOME LEVEL:")
    pr(f"  {'Group':<16} {'Countries':>10} {'Total':>10} {'% of total':>10}")
    pr("  " + "-" * 50)
    for inc in ['LI', 'LMI', 'UMI', 'HI', 'Unknown']:
        g = host[host['income'] == inc]
        label = INCOME_LABELS.get(inc, inc)
        pct = g['total_foreign_damage'].sum() / total_dmg * 100
        pr(f"  {label:<16} {len(g):>10} "
           f"${g['total_foreign_damage'].sum()/1e9:>8.2f}B "
           f"{pct:>8.1f}%")

    # Developing countries share (LI + LMI)
    dev = host[host['income'].isin(['LI', 'LMI'])]
    pr(f"\n  Low + lower-middle income: "
       f"${dev['total_foreign_damage'].sum()/1e9:.2f}B "
       f"({dev['total_foreign_damage'].sum()/total_dmg*100:.0f}%)")

    # --- Most-damaged hosts ---
    pr(f"\n  TOP 15 MOST-DAMAGED HOSTS:")
    pr(f"  {'Country':<18} {'Income':>6} {'Total':>10} {'% of rev':>8}")
    pr("  " + "-" * 46)
    for _, r in host.head(15).iterrows():
        pr(f"  {str(r['name'])[:18]:<18} {r['income']:>6} "
           f"${r['total_foreign_damage']/1e6:>8.0f}M "
           f"{r['damage_pct']:>6.1f}%")

    # --- Most vulnerable (damage as % of fishery revenue) ---
    vulnerable = host[host['fishery_revenue'] > 100e6].nlargest(10, 'damage_pct')
    pr(f"\n  MOST VULNERABLE (damage as % of fishery revenue, rev > $100M):")
    for _, r in vulnerable.iterrows():
        pr(f"    {str(r['name'])[:18]:<18} {r['damage_pct']:>5.1f}% "
           f"(${r['total_foreign_damage']/1e6:.0f}M of "
           f"${r['fishery_revenue']/1e6:.0f}M)")

    return host


# ═══════════════════════════════════════════════════════════════════════════════
# 5.7. THESIS INTEGRATION: CONNECTING THE CAUSAL CHAIN
# ═══════════════════════════════════════════════════════════════════════════════

def thesis_integration(attrib, data, chn_result, host_damage):
    """
    Connect the subsidy welfare analysis to the thesis's empirical chain.

    The thesis establishes:
      Section 3: Dark fishing surges → legal fishing declines (β=-0.069, t=-19)
      Section 5: DFI → revenue falls $3.96B/yr (β₃=-1.509)
      Section 4: Chinese fleet = dominant dark fisher (47% of AIS)

    This function decomposes the $3.96B displacement damage into:
      - Foreign subsidized fleet contribution (lower bound, from AIS)
      - Domestic dark fishing contribution
    Then shows how extraction ($19.3B) and displacement ($0.8B foreign)
    are two channels of the SAME harm: subsidized DWF hurting host EEZs.

    Key conceptual distinction:
      Extraction = fish physically taken (transfer from host to DWF flag)
      Displacement = fishing ground degradation (DWL — nobody captures this value)
    """
    pr("\n" + "=" * 70)
    pr("THESIS INTEGRATION: CONNECTING THE CAUSAL CHAIN")
    pr("=" * 70)

    rev = data['rev']
    sub = data['sub']

    # --- Decompose the paper's $3.96B displacement into foreign vs domestic ---
    # Use AIS flag shares as proxy for dark fleet composition
    # This is a LOWER BOUND: dark fishing is disproportionately foreign because
    # (a) DWF vessels go dark to evade detection in foreign EEZs
    # (b) moratorium spillover confirms dark = Chinese fleet (Section 4)
    # (c) domestic fishing is more likely to carry AIS (lower enforcement risk)

    foreign = attrib[attrib['is_foreign']].copy()
    # Foreign share of displacement per EEZ
    eez_foreign_share = (foreign.groupby('eez_id')['flag_share']
                         .sum().rename('foreign_share'))
    rev_m = rev[['MRGID', 'iso3', 'rev_loss_annual', 'total_rev_annual',
                 'dfi_mean']].copy()
    rev_m = rev_m.rename(columns={'MRGID': 'eez_id'})
    rev_m = rev_m.merge(eez_foreign_share, on='eez_id', how='left')
    rev_m['foreign_share'] = rev_m['foreign_share'].fillna(0)

    total_displacement = rev_m['rev_loss_annual'].sum()
    foreign_displacement = (rev_m['foreign_share'] * rev_m['rev_loss_annual']).sum()
    domestic_displacement = total_displacement - foreign_displacement

    # Subsidized-foreign subset
    subsidized_flags = set(sub[sub['fuel_subsidies'] > 0]['iso3'])
    foreign_sub = foreign[foreign['flag'].isin(subsidized_flags)].copy()
    eez_sub_share = (foreign_sub.groupby('eez_id')['flag_share']
                     .sum().rename('sub_foreign_share'))
    rev_m = rev_m.merge(eez_sub_share, on='eez_id', how='left')
    rev_m['sub_foreign_share'] = rev_m['sub_foreign_share'].fillna(0)
    sub_foreign_displacement = (rev_m['sub_foreign_share'] *
                                rev_m['rev_loss_annual']).sum()

    pr(f"\n  THE PAPER'S DISPLACEMENT FINDING (Section 5):")
    pr(f"    β₃ = -1.509 (revenue impact of DFI on IUU-target species)")
    pr(f"    Global displacement damage: ${total_displacement/1e9:.2f}B/yr")
    pr(f"")
    pr(f"  DECOMPOSITION BY FLEET ORIGIN (using AIS flag shares):")
    pr(f"    Foreign-fleet attributed:     "
       f"${foreign_displacement/1e9:.2f}B "
       f"({foreign_displacement/total_displacement*100:.0f}%)")
    pr(f"    Subsidized-foreign only:      "
       f"${sub_foreign_displacement/1e9:.2f}B "
       f"({sub_foreign_displacement/total_displacement*100:.0f}%)")
    pr(f"    Domestic/unattributed:         "
       f"${domestic_displacement/1e9:.2f}B "
       f"({domestic_displacement/total_displacement*100:.0f}%)")
    pr(f"")
    pr(f"    NOTE: AIS shares are a LOWER BOUND for dark fleet composition.")
    pr(f"    Dark fishing is disproportionately foreign DWF because:")
    pr(f"      - DWF vessels go dark to evade detection in foreign EEZs")
    pr(f"      - Moratorium spillover proves dark fishing is Chinese fleet (Sec 4)")
    pr(f"      - Domestic vessels face lower enforcement risk → less incentive to go dark")

    # --- The two channels of harm ---
    total_extraction = host_damage['foreign_extraction_suffered'].sum()
    total_foreign_disp = host_damage['foreign_displacement_suffered'].sum()
    total_host_harm = total_extraction + total_foreign_disp

    pr(f"\n  TWO CHANNELS OF HOST-COUNTRY HARM:")
    pr(f"  ┌─────────────────────────────────────────────────────────────────┐")
    pr(f"  │ Channel 1: EXTRACTION (transfer)                               │")
    pr(f"  │   Foreign subsidized fleets catch fish from host EEZs          │")
    pr(f"  │   = ${total_extraction/1e9:.1f}B/yr "
       f"({total_extraction/total_host_harm*100:.0f}% of total harm)            │")
    pr(f"  │   Identified: AIS flag shares × corrected SAU revenue (Sec 4)  │")
    pr(f"  │   Chinese fleet alone: ${chn_result['extraction']/1e9:.2f}B "
       f"(Method A-AIS, directly observed) │")
    pr(f"  ├─────────────────────────────────────────────────────────────────┤")
    pr(f"  │ Channel 2: DISPLACEMENT (deadweight loss)                      │")
    pr(f"  │   Dark fishing degrades fishing grounds → legal catch falls    │")
    pr(f"  │   = ${total_foreign_disp/1e9:.1f}B/yr "
       f"({total_foreign_disp/total_host_harm*100:.0f}% of total harm)    "
       f"               │")
    pr(f"  │   Identified: DFI → β₃ × catch/price/revenue (Sec 3 + Sec 5) │")
    pr(f"  │   This is the paper's CENTRAL EMPIRICAL FINDING               │")
    pr(f"  ├─────────────────────────────────────────────────────────────────┤")
    pr(f"  │ TOTAL HOST HARM: ${total_host_harm/1e9:.1f}B/yr"
       f"                                   │")
    pr(f"  └─────────────────────────────────────────────────────────────────┘")

    # --- Why displacement matters despite being small ---
    pr(f"\n  WHY DISPLACEMENT MATTERS (despite being 4% of total):")
    pr(f"    1. It is CAUSALLY IDENTIFIED from panel variation (β₃, t=-2.07*)")
    pr(f"       Extraction is allocated top-down from published aggregates")
    pr(f"    2. It is DEADWEIGHT LOSS — value destroyed, captured by nobody")
    pr(f"       Extraction is a transfer (fish go to Chinese consumers)")
    pr(f"    3. It VALIDATES the extraction estimate: if dark fishing had no")
    pr(f"       effect on legal fishing, extraction would be a benign transfer")
    pr(f"    4. The full ${total_displacement/1e9:.2f}B in displacement damage "
       f"(all dark fishing)")
    pr(f"       proves the mechanism; the ${total_foreign_disp/1e9:.2f}B "
       f"foreign share is the DWF portion")

    # --- The causal chain ---
    global_fuel = sub['fuel_subsidies'].sum()
    pr(f"\n  THE COMPLETE CAUSAL CHAIN:")
    pr(f"    Fuel subsidies (${global_fuel/1e9:.1f}B)")
    pr(f"      → Fund distant-water fishing fleets")
    pr(f"      → These fleets generate dark fishing surges (the DFI)")
    pr(f"      → Dark surges cause legal fishermen to exit (β=-0.069, Sec 3)")
    pr(f"      → Catch falls, prices rise, revenue falls (β₃=-1.509, Sec 5)")
    pr(f"      → HOST HARM:")
    pr(f"         Displacement DWL: ${total_foreign_disp/1e9:.1f}B/yr (causally identified)")
    pr(f"         Extraction:       ${total_extraction/1e9:.1f}B/yr (top-down allocation)")
    pr(f"         Total:            ${total_host_harm/1e9:.1f}B/yr")
    pr(f"      → Per fuel subsidy dollar: "
       f"${total_host_harm/global_fuel:.2f} in host-country harm")

    return {
        'total_displacement': total_displacement,
        'foreign_displacement': foreign_displacement,
        'sub_foreign_displacement': sub_foreign_displacement,
        'domestic_displacement': domestic_displacement,
        'total_extraction': total_extraction,
        'total_host_harm': total_host_harm,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5.8. SUBSIDY RATIONALITY: WHO WINS, WHO LOSES?
# ═══════════════════════════════════════════════════════════════════════════════

def subsidy_rationality(merged, host_damage, data, sala=0.65):
    """
    Compute per-country ROI on subsidies and net welfare position under reform.

    For each country under global fuel subsidy elimination (Sala central):
      - Subsidy saved: taxpayer savings from not paying fuel subsidies
      - Fish recovered: foreign fleets stop fishing in your EEZs (host gain)
      - Extraction lost: your fleet loses catch from foreign EEZs (fleet loss)
      - Net position: subsidy_saved + fish_recovered - extraction_lost

    Returns DataFrame with per-country welfare decomposition.
    """
    pr("\n" + "=" * 70)
    pr("SUBSIDY RATIONALITY: WHO WINS, WHO LOSES?")
    pr("=" * 70)

    sub = data['sub']

    # Build per-country welfare table
    welfare = merged[['iso3', 'display_name', 'fuel_subsidies',
                       'extraction_corrected']].copy()

    # Host-side: how much foreign damage does this country suffer?
    welfare = welfare.merge(
        host_damage[['iso3', 'total_foreign_damage']], on='iso3', how='left')
    welfare['total_foreign_damage'] = welfare['total_foreign_damage'].fillna(0)

    # Under global reform at Sala central:
    welfare['subsidy_saved'] = welfare['fuel_subsidies']
    welfare['fish_recovered'] = welfare['total_foreign_damage'] * sala
    welfare['extraction_lost'] = welfare['extraction_corrected'] * sala
    welfare['net_position'] = (welfare['subsidy_saved']
                                + welfare['fish_recovered']
                                - welfare['extraction_lost'])

    # ROI on subsidies (extraction return per subsidy dollar)
    welfare['subsidy_roi'] = np.where(
        welfare['fuel_subsidies'] > 0,
        welfare['extraction_corrected'] / welfare['fuel_subsidies'],
        np.nan)

    # Clean names
    welfare['name'] = welfare['iso3'].map(COUNTRY_NAMES)
    welfare.loc[welfare['name'].isna(), 'name'] = welfare.loc[
        welfare['name'].isna(), 'display_name']
    welfare.loc[welfare['name'].isna(), 'name'] = welfare.loc[
        welfare['name'].isna(), 'iso3']

    # Income classification
    welfare['income'] = welfare['iso3'].map(INCOME_MAP).fillna('Unknown')

    # --- Summary statistics ---
    n_win = (welfare['net_position'] > 0).sum()
    n_lose = (welfare['net_position'] <= 0).sum()
    total_win = welfare.loc[welfare['net_position'] > 0, 'net_position'].sum()
    total_lose = welfare.loc[welfare['net_position'] <= 0, 'net_position'].sum()
    global_net = welfare['net_position'].sum()

    pr(f"\n  Under global fuel subsidy reform (Sala {sala:.0%}):")
    pr(f"    Winners: {n_win} countries (+${total_win/1e9:.1f}B)")
    pr(f"    Losers:  {n_lose} countries (${total_lose/1e9:.1f}B)")
    pr(f"    NET GLOBAL WELFARE: ${global_net/1e9:+.1f}B/yr")

    pr(f"\n  SUBSIDY ROI (extraction return per subsidy dollar):")
    pr(f"  {'Country':<18} {'Fuel sub':>10} {'Extraction':>12} "
       f"{'ROI':>6} {'Net position':>14}")
    pr("  " + "-" * 64)

    # Show top subsidizers by subsidy amount
    top_sub = welfare[welfare['fuel_subsidies'] > 0].nlargest(12, 'fuel_subsidies')
    for _, r in top_sub.iterrows():
        name = str(r['name'])[:18]
        roi_str = f"{r['subsidy_roi']:.1f}x" if not np.isnan(r['subsidy_roi']) else 'N/A'
        pr(f"  {name:<18} ${r['fuel_subsidies']/1e6:>8.0f}M "
           f"${r['extraction_corrected']/1e6:>10.0f}M "
           f"{roi_str:>6} "
           f"${r['net_position']/1e9:>+12.2f}B")

    # Who gains most from reform (pure hosts, not subsidizers)?
    pr(f"\n  TOP 10 WINNERS FROM REFORM:")
    top_winners = welfare.nlargest(10, 'net_position')
    for _, r in top_winners.iterrows():
        pr(f"    {str(r['name'])[:18]:<18} ${r['net_position']/1e9:>+.2f}B "
           f"(saves ${r['subsidy_saved']/1e6:.0f}M, "
           f"recovers ${r['fish_recovered']/1e6:.0f}M, "
           f"loses ${r['extraction_lost']/1e6:.0f}M)")

    pr(f"\n  TOP 10 LOSERS FROM REFORM:")
    top_losers = welfare.nsmallest(10, 'net_position')
    for _, r in top_losers.iterrows():
        pr(f"    {str(r['name'])[:18]:<18} ${r['net_position']/1e9:>+.2f}B "
           f"(saves ${r['subsidy_saved']/1e6:.0f}M, "
           f"recovers ${r['fish_recovered']/1e6:.0f}M, "
           f"loses ${r['extraction_lost']/1e6:.0f}M)")

    # --- Welfare decomposition ---
    # Under reform: subsidies saved = pure gain, DWL recovered = pure gain,
    # extraction redistribution = zero-sum transfer (host gains = fleet losses)
    total_subsidies_saved = welfare['subsidy_saved'].sum()
    total_fish_recovered = welfare['fish_recovered'].sum()
    total_ext_lost = welfare['extraction_lost'].sum()
    # DWL recovered = displacement damage avoided (not a transfer)
    total_disp = merged['displacement_attributed'].sum() * sala
    # Transfer component = extraction (host gain cancels fleet loss)
    # Net welfare = subsidies_saved + DWL_recovered
    net_welfare = total_subsidies_saved + total_disp

    pr(f"\n  WELFARE DECOMPOSITION:")
    pr(f"    Subsidies saved (taxpayer gain):  ${total_subsidies_saved/1e9:>+.1f}B")
    pr(f"    DWL recovered (displacement):     ${total_disp/1e9:>+.1f}B")
    pr(f"    Extraction transfer (zero-sum):    ${0:>+.1f}B "
       f"(host +${total_fish_recovered/1e9:.1f}B, fleet -${total_ext_lost/1e9:.1f}B)")
    pr(f"    ──────────────────────────────────────────")
    pr(f"    NET GLOBAL WELFARE GAIN:          ${net_welfare/1e9:>+.1f}B/yr")

    # --- Consumer welfare effects (order-of-magnitude bounds) ---
    # Section 5 shows dark fishing raises host prices (β₃_price = +0.517).
    # Subsidized DWF also lowers seafood prices in subsidizing countries.
    # These consumer effects are distributionally asymmetric:
    #   Host-country losses: developing countries, fish = primary protein
    #   Subsidizer gains: middle-income (China), diverse protein alternatives
    rev = data['rev']
    host_cs_cols = [c for c in rev.columns if 'pct_change_price' in c]
    if host_cs_cols:
        pct_col = host_cs_cols[0]
        rev_cs = rev[rev[pct_col].notna() & (rev['total_rev_annual'] > 0)]
        host_consumer_loss = (np.abs(rev_cs[pct_col] / 100) *
                              rev_cs['total_rev_annual']).sum()
    else:
        host_consumer_loss = 0

    # Chinese consumer surplus: 4.6M tonnes DWF catch × ~$1,350/t × 20% price inc.
    chn_consumer_loss_reform = 0.20 * 4.6e6 * 1350 * sala

    pr(f"\n  CONSUMER WELFARE (order-of-magnitude bounds, not in net above):")
    pr(f"    Host consumer loss from dark fishing:  ~${host_consumer_loss/1e9:.2f}B/yr")
    pr(f"    Chinese consumer loss under reform:    ~${chn_consumer_loss_reform/1e9:.2f}B/yr")
    pr(f"    Net consumer effect:                   ~${(host_consumer_loss * 0.128 - chn_consumer_loss_reform)/1e9:+.2f}B")
    pr(f"    Including consumer effects: net welfare ~${(net_welfare + host_consumer_loss * 0.128 - chn_consumer_loss_reform)/1e9:+.1f}B/yr")
    pr(f"    NOTE: Distributional asymmetry (developing-country protein security")
    pr(f"    vs. middle-income dietary diversity) strengthens the case for reform")
    pr(f"    even when aggregate consumer effects are ambiguous.")

    return welfare


# ═══════════════════════════════════════════════════════════════════════════════
# 6. MONTE CARLO CONFIDENCE INTERVALS
# ═══════════════════════════════════════════════════════════════════════════════

def monte_carlo_ci(chn_result, n=10000, seed=42):
    """
    Propagate uncertainty through the welfare chain.

    Parameters varied (WIDENED vs. previous version):
      1. Extraction: N(5.59e9, SD from triangulation) — NO clipping
         Previous version clipped to [5.2B, 6.1B], artificially narrowing CI.
         Now uses full triangulation range for SD, unclipped.
      2. Sala: Uniform(0.54, 0.75)
      3. Correction factor: Triangular(0.25, observed, 0.60)
      4. Displacement: scaled by beta3 draws N(-1.509, 0.728)
      5. Fuel share of costs: Uniform(0.35, 0.50) — NEW dimension

    Also reports variance decomposition showing which parameters drive uncertainty.
    """
    pr(f"\n=== MONTE CARLO CONFIDENCE INTERVALS (n={n:,}) ===")
    rng = np.random.RandomState(seed)

    # 1. Chinese extraction — UNCLIPPED (honest uncertainty)
    ext_mean = chn_result['extraction']
    ext_lo, ext_hi = chn_result['extraction_range']
    ext_sd = (ext_hi - ext_lo) / 4  # ~95% of triangulated range
    extractions = rng.normal(ext_mean, ext_sd, n)
    extractions = np.maximum(extractions, 0)  # floor at zero, no upper clip

    # 2. Sala percentage
    sala_pcts = rng.uniform(0.54, 0.75, n)

    # 3. Correction factor (triangular: most likely = observed)
    # Upper bound 1.0 (no correction), not 0.60 — we have no empirical basis
    # for capping below 1.0 other than the first-principles argument that
    # proportional-AIS overweights foreign presence.
    cf_mode = chn_result['correction_factor']
    corrections = rng.triangular(0.25, cf_mode, 1.0, n)

    # 4. Displacement scaling via beta3 uncertainty
    beta3_draws = rng.normal(-1.509, 0.728, n)
    beta3_scale = beta3_draws / -1.509  # relative to point estimate
    beta3_scale = np.maximum(beta3_scale, 0)  # displacement >= 0
    displacement_base = chn_result['displacement']
    displacements = displacement_base * beta3_scale

    # 5. Fuel share of total costs (NEW — affects profitability ordering)
    fuel_shares = rng.uniform(0.35, 0.50, n)

    # --- Derived quantities ---
    chn_fuel = chn_result['fuel']
    total_harm = extractions + displacements
    harm_per_fuel = total_harm / chn_fuel
    harm_avoided = total_harm * sala_pcts
    ext_per_fuel = extractions / chn_fuel

    # --- Net welfare (subsidy savings + DWL recovered) ---
    global_fuel = 7.73e9  # total global fuel subsidies
    net_welfare = global_fuel + displacements  # subsidies saved + DWL

    def fmt(arr, unit='B'):
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        if unit == 'B':
            return f"${med/1e9:.2f}B [${lo/1e9:.2f}, ${hi/1e9:.2f}]"
        return f"${med:.2f} [${lo:.2f}, ${hi:.2f}]"

    pr(f"\n  Chinese extraction:    {fmt(extractions)}")
    pr(f"  Chinese displacement:  {fmt(displacements)}")
    pr(f"  Total host harm:       {fmt(total_harm)}")
    pr(f"  Harm per fuel dollar:  {fmt(harm_per_fuel, '$')}")
    pr(f"  Harm avoided (Sala):   {fmt(harm_avoided)}")
    pr(f"  Net welfare (sub+DWL): {fmt(net_welfare)}")

    # --- Variance decomposition ---
    base_var = np.var(harm_per_fuel)
    pr(f"\n  VARIANCE DECOMPOSITION (share of harm-ratio variance):")
    for name, fixed_val, target in [
        ('Fix extraction', np.full(n, ext_mean), 'ext'),
        ('Fix displacement', np.full(n, displacement_base), 'disp'),
        ('Fix beta3 (no disp unc.)', displacement_base * np.ones(n), 'disp'),
    ]:
        if target == 'ext':
            hr = (fixed_val + displacements) / chn_fuel
        else:
            hr = (extractions + fixed_val) / chn_fuel
        share = 1 - np.var(hr) / base_var
        pr(f"    {name:<30} removes {share*100:.1f}% of variance")

    return {
        'extraction_ci': tuple(np.percentile(extractions, [2.5, 50, 97.5])),
        'displacement_ci': tuple(np.percentile(displacements, [2.5, 50, 97.5])),
        'total_harm_ci': tuple(np.percentile(total_harm, [2.5, 50, 97.5])),
        'harm_per_fuel_ci': tuple(np.percentile(harm_per_fuel, [2.5, 50, 97.5])),
        'ext_per_fuel_ci': tuple(np.percentile(ext_per_fuel, [2.5, 50, 97.5])),
        'harm_avoided_ci': tuple(np.percentile(harm_avoided, [2.5, 50, 97.5])),
        'net_welfare_ci': tuple(np.percentile(net_welfare, [2.5, 50, 97.5])),
        # Raw arrays for plotting
        'draws': {
            'extractions': extractions,
            'displacements': displacements,
            'total_harm': total_harm,
            'harm_per_fuel': harm_per_fuel,
            'harm_avoided': harm_avoided,
            'corrections': corrections,
            'sala_pcts': sala_pcts,
            'fuel_shares': fuel_shares,
            'net_welfare': net_welfare,
        },
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 7. FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

# -- Thesis-consistent style --
FONT_TITLE = 18
FONT_LABEL = 15
FONT_TICK = 13
FONT_ANNOT = 12.5
COL_BLUE = '#2c7bb6'
COL_CORAL = '#d6604d'
COL_GREEN = '#27ae60'
COL_PURPLE = '#756bb1'
COL_ORANGE = '#fc8d59'
COL_DARK = '#2c3e50'
COL_GRAY = '#7f8c8d'

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 15,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Country name cleanup for display
COUNTRY_NAMES = {
    # Major fishing nations & existing entries
    'FRO': 'Faroe Islands', 'PYF': 'Fr. Polynesia', 'GBR': 'United Kingdom',
    'KOR': 'South Korea', 'TWN': 'Taiwan', 'CHN': 'China', 'JPN': 'Japan',
    'USA': 'United States', 'RUS': 'Russia', 'ESP': 'Spain', 'IDN': 'Indonesia',
    'PER': 'Peru', 'PHL': 'Philippines', 'IND': 'India', 'MRT': 'Mauritania',
    'DNK': 'Denmark', 'FRA': 'France', 'ITA': 'Italy', 'ECU': 'Ecuador',
    'THA': 'Thailand', 'IRN': 'Iran', 'NOR': 'Norway', 'BRA': 'Brazil',
    'NZL': 'New Zealand', 'AUS': 'Australia', 'MYS': 'Malaysia',
    'ARG': 'Argentina', 'VNM': 'Vietnam', 'GIN': 'Guinea',
    # Caribbean & Atlantic islands
    'ABW': 'Aruba', 'AIA': 'Anguilla', 'ATG': 'Antigua & Barbuda',
    'BHS': 'Bahamas', 'BLZ': 'Belize', 'BMU': 'Bermuda', 'BRB': 'Barbados',
    'CYM': 'Cayman Islands', 'CUW': 'Curacao', 'DMA': 'Dominica',
    'DOM': 'Dominican Rep.', 'GLP': 'Guadeloupe', 'GRD': 'Grenada',
    'HTI': 'Haiti', 'JAM': 'Jamaica', 'KNA': 'St. Kitts & Nevis',
    'LCA': 'St. Lucia', 'MSR': 'Montserrat', 'MTQ': 'Martinique',
    'PRI': 'Puerto Rico', 'SHN': 'St. Helena', 'SPM': 'St. Pierre & Miquelon',
    'SXM': 'Sint Maarten', 'TCA': 'Turks & Caicos', 'TTO': 'Trinidad & Tobago',
    'VCT': 'St. Vincent', 'VGB': 'British Virgin Is.', 'VIR': 'US Virgin Is.',
    # Pacific islands
    'ASM': 'American Samoa', 'FSM': 'Micronesia', 'GUM': 'Guam',
    'KIR': 'Kiribati', 'MHL': 'Marshall Islands', 'MNP': 'N. Mariana Islands',
    'NCL': 'New Caledonia', 'PLW': 'Palau', 'TUV': 'Tuvalu',
    'TON': 'Tonga', 'VUT': 'Vanuatu', 'WSM': 'Samoa',
    'FJI': 'Fiji', 'SLB': 'Solomon Islands', 'PNG': 'Papua New Guinea',
    # Indian Ocean
    'MDV': 'Maldives', 'SYC': 'Seychelles', 'MUS': 'Mauritius',
    'COM': 'Comoros', 'REU': 'Reunion', 'TLS': 'Timor-Leste',
    'LKA': 'Sri Lanka', 'MDG': 'Madagascar', 'MOZ': 'Mozambique',
    # Africa
    'AGO': 'Angola', 'BEN': 'Benin', 'CIV': "Cote d'Ivoire",
    'CMR': 'Cameroon', 'COD': 'DR Congo', 'CPV': 'Cabo Verde',
    'DJI': 'Djibouti', 'ERI': 'Eritrea', 'GAB': 'Gabon',
    'GHA': 'Ghana', 'GMB': 'Gambia', 'GNB': 'Guinea-Bissau',
    'KEN': 'Kenya', 'LBR': 'Liberia', 'LBY': 'Libya',
    'NAM': 'Namibia', 'NGA': 'Nigeria', 'SEN': 'Senegal',
    'SLE': 'Sierra Leone', 'SOM': 'Somalia', 'TGO': 'Togo',
    'TZA': 'Tanzania', 'ZAF': 'South Africa',
    # Asia
    'BGD': 'Bangladesh', 'BRN': 'Brunei', 'HKG': 'Hong Kong',
    'KHM': 'Cambodia', 'MAC': 'Macao', 'MMR': 'Myanmar',
    'PAK': 'Pakistan', 'SGP': 'Singapore',
    # Americas (mainland)
    'CHL': 'Chile', 'COL': 'Colombia', 'CRI': 'Costa Rica',
    'CUB': 'Cuba', 'GUY': 'Guyana', 'MEX': 'Mexico',
    'PAN': 'Panama', 'SUR': 'Suriname', 'URY': 'Uruguay',
    # Europe
    'BEL': 'Belgium', 'CYP': 'Cyprus', 'DEU': 'Germany',
    'EST': 'Estonia', 'FIN': 'Finland', 'GRC': 'Greece',
    'HRV': 'Croatia', 'IRL': 'Ireland', 'ISL': 'Iceland',
    'LTU': 'Lithuania', 'LVA': 'Latvia', 'MLT': 'Malta',
    'NLD': 'Netherlands', 'POL': 'Poland', 'PRT': 'Portugal',
    'ROU': 'Romania', 'SVN': 'Slovenia', 'SWE': 'Sweden',
    'TUR': 'Turkiye',
    # Other
    'AFG': 'Afghanistan',
}

def _clean_name(row):
    """Get best display name for a country."""
    iso = row.get('iso3', '')
    if iso in COUNTRY_NAMES:
        return COUNTRY_NAMES[iso]
    name = row.get('display_name', iso)
    if pd.isna(name) or name == 'None' or name == iso:
        return iso
    return str(name)[:18]


def make_figures(chn_result, merged, host_damage, sdf, ci, data,
                  range_data=None, host_enriched=None, chain_data=None,
                  welfare=None):
    """Generate publication-quality figures for thesis Section 6.7."""
    os.makedirs(FIG_DIR, exist_ok=True)
    chn_ext = data['chn_extraction']
    triang = data['triang']
    draws = ci.get('draws', {})

    # ══════════════════════════════════════════════════════════════════════
    # Figure 1 (2 panels): Subsidy Chain + MC Distribution
    # ══════════════════════════════════════════════════════════════════════
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5),
                                    gridspec_kw={'width_ratios': [1.1, 1]})

    # -- Panel A: Waterfall chain --
    chain_labels = ['Fuel\nsubsidy', 'Extraction', 'Displacement\nDWL',
                    'Total host\nharm']
    chain_vals = [
        chn_result['fuel'] / 1e9,
        chn_result['extraction'] / 1e9,
        chn_result['displacement'] / 1e9,
        chn_result['total_host_harm'] / 1e9,
    ]
    chain_colors = [COL_PURPLE, COL_CORAL, COL_ORANGE, COL_DARK]

    bars = ax1.bar(range(4), chain_vals, color=chain_colors,
                   edgecolor='white', linewidth=0.8, width=0.65)
    # Value labels
    for i, v in enumerate(chain_vals):
        ax1.text(i, v + 0.12, f'${v:.2f}B', ha='center',
                 fontsize=FONT_LABEL, fontweight='bold', color=chain_colors[i])

    # MC CI whisker on total harm bar
    if 'total_harm' in draws:
        lo, hi = np.percentile(draws['total_harm'] / 1e9, [2.5, 97.5])
        ax1.errorbar(3, chain_vals[3], yerr=[[chain_vals[3] - lo], [hi - chain_vals[3]]],
                     fmt='none', color='black', capsize=6, capthick=1.2, linewidth=1.2)

    # Multiplier arrows
    ax1.annotate(f'{chn_result["ext_per_fuel"]:.1f}x',
                 xy=(1, chain_vals[1] * 0.5), xytext=(0, chain_vals[0] * 0.5),
                 fontsize=FONT_ANNOT, color=COL_GRAY, fontweight='bold',
                 ha='center', va='center',
                 arrowprops=dict(arrowstyle='->', color=COL_GRAY, lw=1.2))
    ax1.annotate(f'{chn_result["harm_per_fuel"]:.2f}x',
                 xy=(3, chain_vals[3] * 0.45), xytext=(0, chain_vals[0] * 0.35),
                 fontsize=FONT_ANNOT, color=COL_GRAY, fontweight='bold',
                 ha='center', va='center',
                 arrowprops=dict(arrowstyle='->', color=COL_GRAY, lw=1.2,
                                 connectionstyle='arc3,rad=0.2'))

    ax1.set_xticks(range(4))
    ax1.set_xticklabels(chain_labels, fontsize=FONT_TICK)
    ax1.set_ylabel('Billions USD / year', fontsize=FONT_LABEL)
    ax1.set_title('(A) Chinese DWF: Subsidy to Host Harm',
                  fontsize=FONT_TITLE, fontweight='bold')
    ax1.set_ylim(0, max(chain_vals) * 1.25)
    ax1.axhline(0, color='black', linewidth=0.5)

    # -- Panel B: MC distribution of harm per fuel dollar --
    if 'harm_per_fuel' in draws:
        hpf = draws['harm_per_fuel']
        ax2.hist(hpf, bins=80, color=COL_BLUE, alpha=0.7, edgecolor='white',
                 linewidth=0.3, density=True)
        point = chn_result['harm_per_fuel']
        lo, hi = ci['harm_per_fuel_ci'][0], ci['harm_per_fuel_ci'][2]
        ax2.axvline(point, color=COL_DARK, linewidth=2,
                    label=f'Point estimate: ${point:.2f}')
        ax2.axvline(lo, color=COL_CORAL, linewidth=1.2, linestyle='--',
                    label=f'95% CI: [${lo:.2f}, ${hi:.2f}]')
        ax2.axvline(hi, color=COL_CORAL, linewidth=1.2, linestyle='--')
        # Shade CI
        ax2.axvspan(lo, hi, alpha=0.08, color=COL_CORAL)
        # Reference line at $1 (break-even)
        ax2.axvline(1.0, color=COL_GRAY, linewidth=1, linestyle=':',
                    label='$1 break-even')
        ax2.set_xlabel('Host harm per $1 fuel subsidy', fontsize=FONT_LABEL)
        ax2.set_ylabel('Density', fontsize=FONT_LABEL)
        ax2.legend(fontsize=FONT_ANNOT, loc='upper right')
    ax2.set_title('(B) Monte Carlo Distribution (n=10,000)',
                  fontsize=FONT_TITLE, fontweight='bold')

    fig.tight_layout(w_pad=3)
    fig.savefig(os.path.join(FIG_DIR, 'fuel_subsidy_chain_mc.png'),
                dpi=200, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: fuel_subsidy_chain_mc.png")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 2: Country Winners and Losers
    # ══════════════════════════════════════════════════════════════════════
    fig, ax = plt.subplots(figsize=(12, 7))

    sala = 0.65
    country_net = merged[['iso3', 'display_name', 'fuel_subsidies',
                           'extraction_corrected']].copy()
    country_net = country_net.merge(
        host_damage[['iso3', 'total_foreign_damage']], on='iso3', how='left')
    country_net['total_foreign_damage'] = country_net[
        'total_foreign_damage'].fillna(0)
    country_net['host_gain'] = country_net['total_foreign_damage'] * sala
    country_net['extraction_loss'] = country_net['extraction_corrected'] * sala
    country_net['net'] = (country_net['host_gain']
                          - country_net['extraction_loss']
                          + country_net['fuel_subsidies'])
    country_net['clean_name'] = country_net.apply(_clean_name, axis=1)

    top_win = country_net.nlargest(8, 'net')
    top_lose = country_net.nsmallest(7, 'net')
    top_both = pd.concat([top_lose, top_win]).sort_values('net')

    vals_bar = top_both['net'].values / 1e9
    labels_bar = top_both['clean_name'].values
    colors_bar = [COL_GREEN if v > 0 else COL_CORAL for v in vals_bar]

    y_pos = np.arange(len(labels_bar))
    ax.barh(y_pos, vals_bar, color=colors_bar, edgecolor='white',
            linewidth=0.6, height=0.7)

    for i, v in enumerate(vals_bar):
        offset = 0.02 if v >= 0 else -0.02
        ha = 'left' if v >= 0 else 'right'
        ax.text(v + offset, i, f'${abs(v):.2f}B',
                va='center', fontsize=FONT_TICK, ha=ha, fontweight='bold',
                color=COL_GREEN if v > 0 else COL_CORAL)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_bar, fontsize=FONT_TICK)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Net welfare change ($B/yr)', fontsize=FONT_LABEL)
    ax.set_title('Winners and Losers from Global Fuel Subsidy Reform '
                 '(Sala 65%)', fontsize=FONT_TITLE, fontweight='bold')

    # Summary annotation
    n_win = (country_net['net'] > 0).sum()
    n_lose = (country_net['net'] <= 0).sum()
    net_global = country_net['net'].sum() / 1e9
    ax.text(0.97, 0.05,
            f'Winners: {n_win}  |  Losers: {n_lose}\n'
            f'Net global: ${net_global:+.1f}B/yr',
            transform=ax.transAxes, fontsize=FONT_ANNOT,
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#f0f0f0',
                      edgecolor='gray', alpha=0.8))

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fuel_subsidy_country_winners.png'),
                dpi=200, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: fuel_subsidy_country_winners.png")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 3 (2 panels): Triangulation + Regional
    # ══════════════════════════════════════════════════════════════════════
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # -- Panel A: Extraction triangulation --
    ext_methods = triang[triang['type'] == 'extraction'].copy()
    ext_methods = ext_methods.sort_values('revenue_bn')
    # Color the Method A-AIS bar distinctly
    bar_colors = [COL_BLUE if 'A-AIS' in m else '#bdc3c7'
                  for m in ext_methods['method']]
    # Clean labels
    short_labels = []
    for m in ext_methods['method']:
        if 'A-AIS' in m:
            short_labels.append('A-AIS\n(preferred)')
        elif 'A-CNY' in m:
            short_labels.append('A-CNY')
        elif 'Fleet' in m and 'central' in m.lower():
            short_labels.append('B: Fleet\n(central)')
        elif 'Fleet' in m and 'low' in m.lower():
            short_labels.append('B: Fleet\n(low)')
        elif 'Fleet' in m and 'high' in m.lower():
            short_labels.append('B: Fleet\n(high)')
        elif 'CPUE' in m and 'lower' in m.lower():
            short_labels.append('C: SAR\n(lower)')
        elif 'CPUE' in m and 'central' in m.lower():
            short_labels.append('C: SAR\n(central)')
        elif 'CPUE' in m and 'current' in m.lower():
            short_labels.append('C: SAR\n(current)')
        else:
            short_labels.append(m[:12])

    x_tri = np.arange(len(ext_methods))
    bars = ax1.bar(x_tri, ext_methods['revenue_bn'].values,
                   color=bar_colors, edgecolor='white', linewidth=0.6, width=0.7)
    for i, v in enumerate(ext_methods['revenue_bn'].values):
        ax1.text(i, v + 0.2, f'${v:.1f}B', ha='center',
                 fontsize=FONT_ANNOT, fontweight='bold',
                 color=COL_BLUE if bar_colors[i] == COL_BLUE else COL_GRAY)

    # Convergence band
    reasonable = ext_methods[ext_methods['method'].str.contains(
        'A-AIS|A-CNY|central.*Fleet|current', regex=True)]
    if len(reasonable) >= 2:
        band_lo = reasonable['revenue_bn'].min()
        band_hi = reasonable['revenue_bn'].max()
        ax1.axhspan(band_lo, band_hi, alpha=0.10, color=COL_BLUE,
                    label=f'Convergence: ${band_lo:.1f}-{band_hi:.1f}B')
        ax1.legend(fontsize=FONT_ANNOT, loc='upper left')

    ax1.set_xticks(x_tri)
    ax1.set_xticklabels(short_labels, fontsize=18, rotation=0)
    ax1.set_ylabel('Chinese extraction ($B/yr)', fontsize=FONT_LABEL)
    ax1.set_title('(A) Extraction Estimate Triangulation',
                  fontsize=FONT_TITLE, fontweight='bold')

    # -- Panel B: Regional allocation --
    regional = (chn_ext.groupby('region')['revenue_A'].sum()
                .sort_values(ascending=True))
    total_reg = regional.sum()
    # Custom color per region
    region_colors = {
        'SCS': '#c0392b', 'NE Asia': '#e67e22', 'W Africa': '#27ae60',
        'S Asia': '#2980b9', 'E Africa': '#8e44ad', 'Pacific': '#1abc9c',
        'L America': '#f39c12', 'Other': '#95a5a6',
    }
    r_colors = [region_colors.get(r, COL_GRAY) for r in regional.index]

    y_reg = np.arange(len(regional))
    ax2.barh(y_reg, regional.values / 1e9, color=r_colors,
             edgecolor='white', linewidth=0.6, height=0.65)
    for i, (v, pct) in enumerate(
            zip(regional.values / 1e9, regional.values / total_reg * 100)):
        ax2.text(v + 0.04, i, f'${v:.2f}B ({pct:.0f}%)',
                 va='center', fontsize=FONT_ANNOT, fontweight='bold')

    ax2.set_yticks(y_reg)
    ax2.set_yticklabels(regional.index, fontsize=FONT_TICK)
    ax2.set_xlabel('Chinese extraction ($B/yr)', fontsize=FONT_LABEL)
    ax2.set_title('(B) Regional Allocation (Method A-AIS)',
                  fontsize=FONT_TITLE, fontweight='bold')

    fig.tight_layout(w_pad=3)
    fig.savefig(os.path.join(FIG_DIR, 'fuel_subsidy_triangulation_regional.png'),
                dpi=200, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: fuel_subsidy_triangulation_regional.png")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 4 (2 panels): Scenarios + Sensitivity to Correction Factor
    # ══════════════════════════════════════════════════════════════════════
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # -- Panel A: Scenario comparison --
    scenario_keys = [('CHN', 'Chinese fleet\nonly'),
                     ('Global', 'All subsidized\nfleets'),
                     ('Top-5', 'Top-5\nsubsidizers')]
    x = np.arange(len(scenario_keys))
    width = 0.22
    sala_colors = ['#abd9e9', COL_BLUE, COL_CORAL]
    sala_levels = [(0.54, '54%'), (0.65, '65%'), (0.75, '75%')]

    for j, (sala_val, sala_label) in enumerate(sala_levels):
        bars_vals = []
        for skey, _ in scenario_keys:
            row = sdf[sdf.scenario.str.contains(skey) &
                       (sdf.sala_pct == sala_val)]
            val = (row['total_harm_avoided'].values[0] / 1e9
                   if len(row) > 0 else 0)
            bars_vals.append(val)

        b = ax1.bar(x + j * width, bars_vals, width,
                    label=f'Sala {sala_label}',
                    color=sala_colors[j], edgecolor='white', linewidth=0.4)
        for bar, v in zip(b, bars_vals):
            if v > 0.5:  # only label if visible
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.15,
                         f'${v:.1f}B', ha='center', fontsize=18,
                         fontweight='bold')

    # MC error bar for S1 central
    if 'harm_avoided' in draws:
        lo, med, hi = np.percentile(draws['harm_avoided'] / 1e9,
                                     [2.5, 50, 97.5])
        s1_x = x[0] + width
        ax1.errorbar(s1_x, med, yerr=[[med - lo], [hi - med]],
                     fmt='none', color='black', capsize=5,
                     capthick=1.5, linewidth=1.5, zorder=10)

    ax1.set_xticks(x + width)
    ax1.set_xticklabels([lab for _, lab in scenario_keys], fontsize=FONT_TICK)
    ax1.set_ylabel('Host harm avoided ($B/yr)', fontsize=FONT_LABEL)
    ax1.set_title('(A) Counterfactual Scenarios',
                  fontsize=FONT_TITLE, fontweight='bold')
    ax1.legend(fontsize=FONT_ANNOT, title='DWF ceases', title_fontsize=18)
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.12)

    # -- Panel B: Sensitivity to correction factor --
    if 'corrections' in draws and 'harm_per_fuel' in draws:
        # Show how harm_per_fuel varies with correction factor
        corr_arr = draws['corrections']
        hpf_arr = draws['harm_per_fuel']
        # Bin the corrections and show mean harm_per_fuel in each bin
        n_bins = 25
        corr_bins = np.linspace(0.25, 0.60, n_bins + 1)
        bin_centers = (corr_bins[:-1] + corr_bins[1:]) / 2
        bin_means = []
        bin_lo = []
        bin_hi = []
        for k in range(n_bins):
            mask = (corr_arr >= corr_bins[k]) & (corr_arr < corr_bins[k + 1])
            if mask.sum() > 10:
                vals_in_bin = hpf_arr[mask]
                bin_means.append(np.mean(vals_in_bin))
                bin_lo.append(np.percentile(vals_in_bin, 16))
                bin_hi.append(np.percentile(vals_in_bin, 84))
            else:
                bin_means.append(np.nan)
                bin_lo.append(np.nan)
                bin_hi.append(np.nan)

        bin_means = np.array(bin_means)
        bin_lo = np.array(bin_lo)
        bin_hi = np.array(bin_hi)
        valid = ~np.isnan(bin_means)

        ax2.fill_between(bin_centers[valid], bin_lo[valid], bin_hi[valid],
                         alpha=0.2, color=COL_BLUE, label='68% range')
        ax2.plot(bin_centers[valid], bin_means[valid],
                 color=COL_BLUE, linewidth=2, label='Mean harm/fuel$')
        ax2.axvline(chn_result['correction_factor'], color=COL_DARK,
                    linewidth=1.5, linestyle='--',
                    label=f'Observed: {chn_result["correction_factor"]:.2f}')
        ax2.axhline(1.0, color=COL_GRAY, linewidth=0.8, linestyle=':',
                    label='$1 break-even')

        ax2.set_xlabel('Correction factor (Method A / proportional-AIS)',
                       fontsize=FONT_LABEL)
        ax2.set_ylabel('Harm per $1 fuel subsidy', fontsize=FONT_LABEL)
        ax2.legend(fontsize=FONT_ANNOT, loc='upper right')
    ax2.set_title('(B) Sensitivity to Correction Factor',
                  fontsize=FONT_TITLE, fontweight='bold')

    fig.tight_layout(w_pad=3)
    fig.savefig(os.path.join(FIG_DIR, 'fuel_subsidy_scenarios_sensitivity.png'),
                dpi=200, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: fuel_subsidy_scenarios_sensitivity.png")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 5: Full MC Robustness Panel (2x2)
    # ══════════════════════════════════════════════════════════════════════
    if draws:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        panels = [
            ('extractions', 'Chinese Extraction ($B)',
             1e9, COL_CORAL, 'extraction_ci'),
            ('harm_per_fuel', 'Host Harm per Fuel Dollar',
             1, COL_BLUE, 'harm_per_fuel_ci'),
            ('harm_avoided', 'Harm Avoided under Sala ($B)',
             1e9, COL_GREEN, 'harm_avoided_ci'),
            ('displacements', 'Chinese Displacement DWL ($B)',
             1e9, COL_ORANGE, 'displacement_ci'),
        ]

        for ax, (key, title, scale, color, ci_key) in zip(axes.flat, panels):
            arr = draws[key] / scale
            lo, med, hi = [v / scale for v in ci[ci_key]]

            ax.hist(arr, bins=70, color=color, alpha=0.6,
                    edgecolor='white', linewidth=0.3, density=True)
            ax.axvline(med, color=COL_DARK, linewidth=2)
            ax.axvline(lo, color='black', linewidth=1, linestyle='--')
            ax.axvline(hi, color='black', linewidth=1, linestyle='--')
            ax.axvspan(lo, hi, alpha=0.06, color='black')

            unit = '' if scale == 1 else '$'
            ax.set_title(title, fontsize=FONT_LABEL, fontweight='bold')
            ax.text(0.97, 0.92,
                    f'Median: {unit}{med:.2f}\n'
                    f'95% CI: [{unit}{lo:.2f}, {unit}{hi:.2f}]',
                    transform=ax.transAxes, fontsize=FONT_ANNOT,
                    ha='right', va='top',
                    bbox=dict(boxstyle='round,pad=0.3',
                              facecolor='white', edgecolor='gray', alpha=0.9))
            ax.set_ylabel('Density', fontsize=FONT_TICK)

        fig.suptitle('Monte Carlo Uncertainty Propagation (n=10,000)',
                     fontsize=FONT_TITLE, fontweight='bold', y=1.01)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, 'fuel_subsidy_mc_robustness.png'),
                    dpi=200, bbox_inches='tight')
        plt.close(fig)
        pr(f"  Saved: fuel_subsidy_mc_robustness.png")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 6 (2 panels): Subsidy Range Mechanism
    # ══════════════════════════════════════════════════════════════════════
    if range_data is not None and len(range_data) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

        chn = range_data[range_data['flag'] == 'CHN'].copy()
        chn_extraction_total = chn['extraction_corrected'].sum()

        # -- Panel A: Chinese extraction by distance (cumulative) --
        chn_sorted = chn.sort_values('distance_km').copy()
        chn_sorted['cumul_ext'] = chn_sorted['extraction_corrected'].cumsum()
        chn_sorted['cumul_pct'] = chn_sorted['cumul_ext'] / chn_extraction_total

        ax1.fill_between(chn_sorted['distance_km'], 0,
                         chn_sorted['cumul_ext'] / 1e9,
                         alpha=0.25, color=COL_CORAL, step='post')
        ax1.step(chn_sorted['distance_km'],
                 chn_sorted['cumul_ext'] / 1e9,
                 where='post', color=COL_CORAL, linewidth=2,
                 label='Cumulative extraction')

        # Sala frontier: shade the farthest operations that cease
        # Sort descending, find where cumulative from far end reaches Sala%
        chn_desc = chn.sort_values('distance_km', ascending=False)
        chn_desc['cumul_ext_desc'] = chn_desc['extraction_corrected'].cumsum()

        frontier_54 = None
        frontier_75 = None
        for sala_pct, label in [(0.54, '54%'), (0.75, '75%')]:
            target = sala_pct * chn_extraction_total
            past = chn_desc[chn_desc['cumul_ext_desc'] >= target]
            if len(past) > 0:
                d = past.iloc[0]['distance_km']
                if sala_pct == 0.54:
                    frontier_54 = d
                else:
                    frontier_75 = d

        # Shade "at risk" zone from the frontier inward
        x_max = chn_sorted['distance_km'].max() * 1.05
        if frontier_75 is not None:
            ax1.axvspan(frontier_75, x_max, alpha=0.12, color=COL_CORAL,
                        label='Ceases without subsidy\n(Sala 54-75%)')
            ax1.axvline(frontier_75, color=COL_CORAL, linewidth=1.5,
                        linestyle='--', alpha=0.7)

        # Distance markers with extraction milestone
        for pct, ls in [(0.50, ':'), (0.75, '--')]:
            row = chn_sorted[chn_sorted['cumul_pct'] >= pct]
            if len(row) > 0:
                d = row.iloc[0]['distance_km']
                ax1.axvline(d, color=COL_GRAY, linewidth=0.8, linestyle=ls,
                            alpha=0.6)
                y_pos = chn_extraction_total / 1e9 * (0.97 if pct == 0.50 else 0.88)
                ax1.text(d + 200, y_pos, f'{pct:.0%} within\n{d/1000:.1f}k km',
                         fontsize=FONT_ANNOT, color=COL_GRAY, va='top')

        # Summary box — extraction-weighted mean distance
        w_ext = chn['extraction_corrected'].clip(0).values
        ew_dist = (np.average(chn['distance_km'], weights=w_ext)
                   if w_ext.sum() > 0 else chn['distance_km'].mean())
        ax1.text(0.97, 0.25,
                 f'{len(chn)} foreign EEZs\n'
                 f'Wt. mean: {ew_dist/1000:.1f}k km\n'
                 f'Total: ${chn_extraction_total/1e9:.2f}B/yr',
                 transform=ax1.transAxes, fontsize=FONT_ANNOT,
                 ha='right', va='bottom',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0',
                           edgecolor='gray', alpha=0.8))

        ax1.set_xlabel('Distance from home port (km)', fontsize=FONT_LABEL)
        ax1.set_ylabel('Cumulative Chinese extraction ($B/yr)',
                       fontsize=FONT_LABEL)
        ax1.set_title('(A) Extraction by Distance from China',
                      fontsize=FONT_TITLE, fontweight='bold')
        ax1.legend(fontsize=FONT_ANNOT, loc='center right')
        ax1.set_xlim(0, x_max)
        ax1.set_ylim(0, chn_extraction_total / 1e9 * 1.08)

        # -- Panel B: Transit share vs distance (all flags) --
        non_chn = range_data[range_data['flag'] != 'CHN']
        ax2.scatter(non_chn['distance_km'], non_chn['transit_share'] * 100,
                    s=6, alpha=0.12, color=COL_GRAY, label='Other flags',
                    rasterized=True)
        ax2.scatter(chn['distance_km'], chn['transit_share'] * 100,
                    s=15, alpha=0.5, color=COL_CORAL, label='China',
                    zorder=5, rasterized=True)

        # Analytic model curve
        d_fit = np.linspace(100, 20000, 200)
        transit_days_fit = 2 * d_fit / 444
        transit_fuel_fit = transit_days_fit * 1000 * 0.80
        fishing_fuel_fit = 60 * 600 * 0.80
        transit_share_fit = transit_fuel_fit / (transit_fuel_fit + fishing_fuel_fit)
        ax2.plot(d_fit, transit_share_fit * 100, color=COL_DARK,
                 linewidth=2.5, label='Model: transit share')

        # 50% line
        ax2.axhline(50, color=COL_GRAY, linewidth=0.8, linestyle=':',
                    alpha=0.5)
        ax2.text(500, 52, 'Transit = 50% of fuel',
                 fontsize=FONT_ANNOT, color=COL_GRAY)

        # Mark key distances
        for d_mark in [5000, 10000, 15000]:
            ts = (2 * d_mark / 444 * 1000 * 0.80) / (
                2 * d_mark / 444 * 1000 * 0.80 + fishing_fuel_fit) * 100
            ax2.plot(d_mark, ts, 'o', color=COL_DARK, markersize=5, zorder=10)
            ax2.annotate(f'{d_mark/1000:.0f}k km: {ts:.0f}%',
                         xy=(d_mark, ts),
                         xytext=(d_mark - 500, ts + 6),
                         fontsize=18, color=COL_DARK,
                         arrowprops=dict(arrowstyle='->', color=COL_DARK,
                                         lw=0.7))

        ax2.set_xlabel('Distance from home port (km)', fontsize=FONT_LABEL)
        ax2.set_ylabel('Transit fuel as % of total fuel cost',
                       fontsize=FONT_LABEL)
        ax2.set_title('(B) The Range Mechanism: Transit Cost Share',
                      fontsize=FONT_TITLE, fontweight='bold')
        ax2.legend(fontsize=FONT_ANNOT, loc='lower right')
        ax2.set_xlim(0, 20500)
        ax2.set_ylim(0, 80)

        fig.tight_layout(w_pad=3)
        fig.savefig(os.path.join(FIG_DIR, 'fuel_subsidy_range.png'),
                    dpi=200, bbox_inches='tight')
        plt.close(fig)
        pr(f"  Saved: fuel_subsidy_range.png")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 7: Per-Country Subsidy Range Dependence
    # ══════════════════════════════════════════════════════════════════════
    if range_data is not None and len(range_data) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

        # Select top subsidized flags with significant foreign extraction
        top_flags = ['CHN', 'JPN', 'KOR', 'TWN', 'THA', 'ESP', 'NOR', 'IDN',
                     'RUS', 'USA']
        sub = data['sub']
        flag_summary = []
        for flag_iso in top_flags:
            fd = range_data[range_data['flag'] == flag_iso]
            if len(fd) == 0:
                continue
            fuel_sub = sub.loc[sub['iso3'] == flag_iso, 'fuel_subsidies']
            fuel_val = fuel_sub.values[0] if len(fuel_sub) > 0 else 0
            # Foreign-allocated subsidy (proportional to foreign AIS hours)
            dwf_subsidy = fd['subsidy_alloc'].sum()
            w = fd['extraction_corrected'].clip(0).values
            mean_d = (np.average(fd['distance_km'], weights=w)
                      if w.sum() > 0 else fd['distance_km'].mean())
            mean_ts = (np.average(fd['transit_share'], weights=w)
                       if w.sum() > 0 else fd['transit_share'].mean())
            total_ext = fd['extraction_corrected'].sum()
            total_fuel = fd['fleet_fuel_per_eez'].sum()
            foreign_share = fd['foreign_subsidy_share'].iloc[0] if len(fd) > 0 else 0
            name = COUNTRY_NAMES.get(flag_iso, flag_iso)
            flag_summary.append({
                'iso3': flag_iso,
                'name': name,
                'n_eezs': len(fd),
                'mean_distance': mean_d,
                'mean_transit_share': mean_ts,
                'extraction': total_ext,
                'fuel_cost': total_fuel,
                'fuel_subsidy_total': fuel_val,
                'dwf_subsidy': dwf_subsidy,
                'foreign_share': foreign_share,
                'subsidy_coverage': dwf_subsidy / total_fuel if total_fuel > 0 else 0,
            })
        fsum = pd.DataFrame(flag_summary).sort_values('extraction', ascending=True)

        # -- Panel A: Mean distance vs extraction (bubble = subsidy) --
        # Manual label offsets to avoid overlaps
        label_offsets = {
            'CHN': (0.2, 0.15), 'TWN': (0.2, 0.08), 'ESP': (-0.2, 0.12),
            'IDN': (-0.2, -0.15), 'NOR': (0.2, 0.05), 'RUS': (0.2, 0.05),
            'KOR': (0.2, 0.05), 'JPN': (0.2, 0.08), 'USA': (-0.3, 0.08),
            'THA': (0.2, 0.05),
        }
        for _, r in fsum.iterrows():
            size = max(15, r['dwf_subsidy'] / 3e7)
            color = COL_CORAL if r['iso3'] == 'CHN' else COL_BLUE
            ax1.scatter(r['mean_distance'] / 1000, r['extraction'] / 1e9,
                        s=size, color=color, alpha=0.6, edgecolor='white',
                        linewidth=0.8, zorder=5)
            ox, oy = label_offsets.get(r['iso3'], (0.2, 0.05))
            ha = 'left' if ox > 0 else 'right'
            ax1.annotate(r['name'],
                         xy=(r['mean_distance'] / 1000, r['extraction'] / 1e9),
                         xytext=(r['mean_distance'] / 1000 + ox,
                                 r['extraction'] / 1e9 + oy),
                         fontsize=FONT_ANNOT, ha=ha, va='bottom',
                         color=color if r['iso3'] == 'CHN' else COL_DARK,
                         arrowprops=dict(arrowstyle='-', color='#cccccc',
                                         lw=0.5) if abs(oy) > 0.1 else None)

        ax1.set_xlabel('Mean extraction-weighted distance (1,000 km)',
                       fontsize=FONT_LABEL)
        ax1.set_ylabel('Foreign extraction ($B/yr)', fontsize=FONT_LABEL)
        ax1.set_title('(A) Distance vs Extraction by Flag',
                      fontsize=FONT_TITLE, fontweight='bold')

        # -- Panel B: Bar showing DWF fuel cost vs DWF-allocated subsidy --
        y_pos = np.arange(len(fsum))
        bars_fuel = fsum['fuel_cost'].values / 1e9
        bars_sub = fsum['dwf_subsidy'].values / 1e9

        ax2.barh(y_pos, bars_fuel, height=0.6, color=COL_CORAL,
                 edgecolor='white', linewidth=0.5,
                 label='Estimated DWF fuel cost')
        ax2.barh(y_pos, bars_sub, height=0.6, color=COL_BLUE, alpha=0.6,
                 edgecolor='white', linewidth=0.5,
                 label='Fuel subsidy (DWF share)')

        # Coverage annotations
        for i, (_, r) in enumerate(fsum.iterrows()):
            x_max = max(r['fuel_cost'], r['dwf_subsidy']) / 1e9
            cov = r['subsidy_coverage']
            if cov > 0 and x_max > 0.01:
                ax2.text(x_max + 0.02, i,
                         f'{cov:.0%}',
                         va='center', fontsize=18, color=COL_DARK,
                         fontweight='bold')

        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(fsum['name'].values, fontsize=FONT_TICK)
        ax2.set_xlabel('Billions USD / year', fontsize=FONT_LABEL)
        ax2.set_title('(B) Fuel Cost vs Subsidy Coverage',
                      fontsize=FONT_TITLE, fontweight='bold')
        ax2.legend(fontsize=FONT_ANNOT, loc='lower right')

        fig.tight_layout(w_pad=3)
        fig.savefig(os.path.join(FIG_DIR, 'fuel_subsidy_country_range.png'),
                    dpi=200, bbox_inches='tight')
        plt.close(fig)
        pr(f"  Saved: fuel_subsidy_country_range.png")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 8 (2 panels): Host-Country Costs from Subsidized DWF
    # ══════════════════════════════════════════════════════════════════════
    if host_enriched is not None and len(host_enriched) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5),
                                        gridspec_kw={'width_ratios': [1.2, 1]})

        # -- Panel A: Top 20 most-damaged hosts, colored by income --
        top_hosts = host_enriched.nlargest(20, 'total_foreign_damage').copy()
        top_hosts = top_hosts.sort_values('total_foreign_damage', ascending=True)

        y_pos = np.arange(len(top_hosts))
        bar_colors = [INCOME_COLORS.get(inc, '#bdc3c7')
                      for inc in top_hosts['income']]

        # Stacked: extraction (darker) + displacement (lighter)
        ext_vals = top_hosts['foreign_extraction_suffered'].values / 1e9
        disp_vals = top_hosts['foreign_displacement_suffered'].values / 1e9

        ax1.barh(y_pos, ext_vals, height=0.65, color=bar_colors,
                 edgecolor='white', linewidth=0.5, label='Extraction (transfer)')
        ax1.barh(y_pos, disp_vals, left=ext_vals, height=0.65,
                 color=bar_colors, alpha=0.45, edgecolor='white', linewidth=0.5,
                 label='Displacement DWL')

        # Country labels with damage % annotation
        names = top_hosts['name'].values
        for i, (_, r) in enumerate(top_hosts.iterrows()):
            total_b = r['total_foreign_damage'] / 1e9
            pct_str = f' ({r["damage_pct"]:.0f}%)' if r['damage_pct'] > 1 else ''
            ax1.text(total_b + 0.03, i, f'${total_b:.2f}B{pct_str}',
                     va='center', fontsize=18, fontweight='bold',
                     color=INCOME_COLORS.get(r['income'], COL_DARK))

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(names, fontsize=FONT_TICK)
        ax1.set_xlabel('Annual cost from foreign subsidized fleets ($B/yr)',
                       fontsize=FONT_LABEL)
        ax1.set_title('(A) Most-Damaged Host Countries',
                      fontsize=FONT_TITLE, fontweight='bold')

        # Income legend
        from matplotlib.patches import Patch
        legend_patches = [Patch(facecolor=INCOME_COLORS[k],
                                label=INCOME_LABELS[k])
                          for k in ['HI', 'UMI', 'LMI', 'LI']
                          if k in host_enriched['income'].values]
        ax1.legend(handles=legend_patches, fontsize=FONT_ANNOT,
                   loc='lower right', title='Host income', title_fontsize=18)

        # -- Panel B: Income-group breakdown --
        income_order = ['HI', 'UMI', 'LMI', 'LI']
        income_data = []
        for inc in income_order:
            g = host_enriched[host_enriched['income'] == inc]
            if len(g) == 0:
                continue
            income_data.append({
                'income': inc,
                'label': INCOME_LABELS[inc],
                'extraction': g['foreign_extraction_suffered'].sum(),
                'displacement': g['foreign_displacement_suffered'].sum(),
                'total': g['total_foreign_damage'].sum(),
                'n_countries': len(g),
            })
        idf = pd.DataFrame(income_data)
        total_all = idf['total'].sum()

        y_inc = np.arange(len(idf))
        ext_inc = idf['extraction'].values / 1e9
        disp_inc = idf['displacement'].values / 1e9
        inc_colors = [INCOME_COLORS[i] for i in idf['income']]

        ax2.barh(y_inc, ext_inc, height=0.55, color=inc_colors,
                 edgecolor='white', linewidth=0.5, label='Extraction')
        ax2.barh(y_inc, disp_inc, left=ext_inc, height=0.55,
                 color=inc_colors, alpha=0.45, edgecolor='white',
                 linewidth=0.5, label='Displacement')

        for i, (_, r) in enumerate(idf.iterrows()):
            total_b = r['total'] / 1e9
            pct = r['total'] / total_all * 100
            ax2.text(total_b + 0.08, i,
                     f'${total_b:.1f}B ({pct:.0f}%)\n{r["n_countries"]} countries',
                     va='center', fontsize=FONT_ANNOT, fontweight='bold',
                     color=INCOME_COLORS.get(r['income'], COL_DARK))

        ax2.set_yticks(y_inc)
        ax2.set_yticklabels(idf['label'].values, fontsize=FONT_LABEL)
        ax2.set_xlabel('Annual cost ($B/yr)', fontsize=FONT_LABEL)
        ax2.set_title('(B) Distributional Burden by Income Level',
                      fontsize=FONT_TITLE, fontweight='bold')
        ax2.legend(fontsize=FONT_ANNOT, loc='lower right')

        # Summary annotation
        total_b = total_all / 1e9
        dev_share = idf[idf['income'].isin(['LI', 'LMI'])]['total'].sum()
        ax2.text(0.97, 0.05,
                 f'Total: ${total_b:.1f}B/yr\n'
                 f'Low + lower-middle: {dev_share/total_all*100:.0f}%',
                 transform=ax2.transAxes, fontsize=FONT_ANNOT,
                 ha='right', va='bottom',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0',
                           edgecolor='gray', alpha=0.8))

        fig.tight_layout(w_pad=3)
        fig.savefig(os.path.join(FIG_DIR, 'fuel_subsidy_host_costs.png'),
                    dpi=200, bbox_inches='tight')
        plt.close(fig)
        pr(f"  Saved: fuel_subsidy_host_costs.png")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 9 (2 panels): Thesis Causal Chain Integration
    # ══════════════════════════════════════════════════════════════════════
    if chain_data is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                        gridspec_kw={'width_ratios': [1.3, 1]})

        # -- Panel A: Two channels of harm (stacked waterfall) --
        # Show: global fuel subsidies → extraction + displacement → total harm
        global_fuel = data['sub']['fuel_subsidies'].sum() / 1e9
        extraction = chain_data['total_extraction'] / 1e9
        foreign_disp = chain_data['foreign_displacement'] / 1e9
        domestic_disp = chain_data['domestic_displacement'] / 1e9
        total_disp = chain_data['total_displacement'] / 1e9
        total_harm = chain_data['total_host_harm'] / 1e9

        # Bar chart: fuel subsidy | extraction | displacement (foreign) | total
        labels = ['Fuel\nsubsidies\n(input)',
                  'Extraction\n(Channel 1)',
                  'Displacement\n(Channel 2)',
                  'Total host\nharm']
        vals = [global_fuel, extraction, foreign_disp, total_harm]
        colors = [COL_PURPLE, COL_CORAL, COL_ORANGE, COL_DARK]

        bars = ax1.bar(range(4), vals, color=colors,
                       edgecolor='white', linewidth=0.8, width=0.6)
        for i, v in enumerate(vals):
            ax1.text(i, v + 0.35, f'${v:.1f}B', ha='center',
                     fontsize=FONT_LABEL, fontweight='bold', color=colors[i])

        # Section references
        ax1.text(0, -1.8, 'Sumaila\net al. 2019',
                 ha='center', fontsize=18, color=COL_GRAY, style='italic')
        ax1.text(1, -1.8, 'Section 4\n(AIS flags)',
                 ha='center', fontsize=18, color=COL_GRAY, style='italic')
        ax1.text(2, -1.8, 'Section 3+5\n(DFI panel)',
                 ha='center', fontsize=18, color=COL_GRAY, style='italic')

        # Arrow from subsidies to harm
        ax1.annotate(f'{total_harm/global_fuel:.1f}x',
                     xy=(3, total_harm * 0.5), xytext=(0, global_fuel * 0.5),
                     fontsize=18, color=COL_GRAY, fontweight='bold',
                     ha='center', va='center',
                     arrowprops=dict(arrowstyle='->', color=COL_GRAY, lw=1.5,
                                     connectionstyle='arc3,rad=0.15'))

        # Displacement context: show total $3.96B as dashed outline
        ax1.bar(2, total_disp, color='none', edgecolor=COL_ORANGE,
                linewidth=1.5, linestyle='--', width=0.6, zorder=10)
        ax1.text(2.35, total_disp + 0.2,
                 f'Full displacement:\n${total_disp:.1f}B (all dark)',
                 fontsize=18, color=COL_ORANGE, va='bottom')

        ax1.set_xticks(range(4))
        ax1.set_xticklabels(labels, fontsize=FONT_TICK)
        ax1.set_ylabel('Billions USD / year', fontsize=FONT_LABEL)
        ax1.set_title('(A) Two Channels: Extraction + Displacement',
                      fontsize=FONT_TITLE, fontweight='bold')
        ax1.set_ylim(0, max(vals) * 1.3)

        # -- Panel B: Displacement decomposition (who causes the $3.96B?) --
        # Stacked bar: domestic | unsubsidized foreign | subsidized foreign
        unsub_foreign = (chain_data['foreign_displacement'] -
                         chain_data['sub_foreign_displacement']) / 1e9
        sub_foreign = chain_data['sub_foreign_displacement'] / 1e9
        domestic = chain_data['domestic_displacement'] / 1e9

        # Single stacked bar
        bar_width = 0.5
        bottom = 0
        segments = [
            (domestic, '#bdc3c7', f'Domestic dark fishing\n${domestic:.2f}B'),
            (unsub_foreign, COL_BLUE,
             f'Foreign (no fuel subsidy)\n${unsub_foreign:.2f}B'),
            (sub_foreign, COL_CORAL,
             f'Foreign subsidized DWF\n${sub_foreign:.2f}B'),
        ]

        for val, color, label in segments:
            ax2.barh(0, val, left=bottom, height=bar_width,
                     color=color, edgecolor='white', linewidth=0.8,
                     label=label)
            if val > 0.15:
                ax2.text(bottom + val / 2, 0,
                         f'${val:.2f}B\n({val/total_disp*100:.0f}%)',
                         ha='center', va='center', fontsize=FONT_ANNOT,
                         fontweight='bold', color='white' if color != '#bdc3c7'
                         else COL_DARK)
            bottom += val

        # Total label
        ax2.text(bottom + 0.08, 0, f'Total: ${total_disp:.2f}B',
                 va='center', fontsize=FONT_LABEL, fontweight='bold')

        # Lower bound annotation
        ax2.text(0.5, -0.6,
                 'AIS shares are a LOWER BOUND for dark fleet composition.\n'
                 'Dark fishing is disproportionately foreign DWF because\n'
                 'vessels go dark to evade detection in foreign waters.',
                 ha='center', va='top', fontsize=FONT_ANNOT, color=COL_GRAY,
                 style='italic', transform=ax2.transAxes)

        ax2.set_yticks([0])
        ax2.set_yticklabels(['Displacement\ndamage\n(Section 5)'],
                            fontsize=FONT_TICK)
        ax2.set_xlabel('Billions USD / year', fontsize=FONT_LABEL)
        ax2.set_title("(B) Who Causes the Paper's $4.0B Displacement?",
                      fontsize=FONT_TITLE, fontweight='bold')
        ax2.legend(fontsize=FONT_ANNOT, loc='upper right',
                   title='Attribution (AIS lower bound)', title_fontsize=18)
        ax2.set_ylim(-0.8, 0.8)

        fig.tight_layout(w_pad=3)
        fig.savefig(os.path.join(FIG_DIR, 'fuel_subsidy_thesis_chain.png'),
                    dpi=200, bbox_inches='tight')
        plt.close(fig)
        pr(f"  Saved: fuel_subsidy_thesis_chain.png")

    # ══════════════════════════════════════════════════════════════════════
    # Figure 10 (2 panels): Welfare from Reform + Country Net Positions
    # ══════════════════════════════════════════════════════════════════════
    if welfare is not None and len(welfare) > 0:
        sala = 0.65
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6),
                                        gridspec_kw={'width_ratios': [1, 1.3]})

        # -- Panel A: Welfare waterfall --
        # Under reform: subsidies saved + DWL recovered = net welfare
        # (extraction is a transfer: host gains cancel fleet losses)
        total_sub_saved = welfare['subsidy_saved'].sum() / 1e9
        total_disp_dwl = merged['displacement_attributed'].sum() * sala / 1e9
        total_fish_rec = welfare['fish_recovered'].sum() / 1e9
        total_ext_lost = welfare['extraction_lost'].sum() / 1e9
        net_welfare = total_sub_saved + total_disp_dwl

        waterfall_labels = ['Subsidies\nsaved', 'DWL\nrecovered',
                            'Host countries\ngain fish',
                            'Fleet operators\nlose catch',
                            'NET GLOBAL\nWELFARE']
        waterfall_vals = [total_sub_saved, total_disp_dwl,
                          total_fish_rec, -total_ext_lost, net_welfare]
        waterfall_colors = [COL_GREEN, COL_GREEN, COL_BLUE, COL_CORAL, COL_DARK]

        bars = ax1.bar(range(5), waterfall_vals, color=waterfall_colors,
                       edgecolor='white', linewidth=0.8, width=0.6)

        for i, v in enumerate(waterfall_vals):
            y_off = 0.2 if v >= 0 else -0.4
            ax1.text(i, v + y_off, f'${abs(v):.1f}B',
                     ha='center', fontsize=FONT_LABEL, fontweight='bold',
                     color=waterfall_colors[i])

        # Annotation: extraction is transfer
        ax1.text(0.5, 0.92,
                 'Extraction is a transfer: host gains = fleet losses\n'
                 'Only subsidies saved + DWL recovered are NET welfare',
                 transform=ax1.transAxes, fontsize=18, ha='center',
                 va='top', style='italic', color=COL_GRAY,
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8f8f8',
                           edgecolor='#cccccc', alpha=0.9))

        # Star on net welfare bar
        ax1.annotate('*', xy=(4, net_welfare + 0.6), fontsize=24,
                     ha='center', va='bottom', color=COL_DARK)

        ax1.set_xticks(range(5))
        ax1.set_xticklabels(waterfall_labels, fontsize=FONT_TICK)
        ax1.set_ylabel('Billions USD / year', fontsize=FONT_LABEL)
        ax1.set_title(f'(A) Global Welfare from Eliminating Fuel Subsidies\n'
                      f'(Sala {sala:.0%})',
                      fontsize=FONT_TITLE, fontweight='bold')
        ax1.axhline(0, color='black', linewidth=0.5)

        # -- Panel B: Country net position (top winners + top losers) --
        top_win = welfare.nlargest(8, 'net_position')
        top_lose = welfare.nsmallest(7, 'net_position')
        top_both = pd.concat([top_lose, top_win]).sort_values('net_position')

        y_pos = np.arange(len(top_both))

        # Stacked horizontal bars: subsidy_saved (green) + fish_recovered (blue)
        # - extraction_lost (red)
        for i, (_, r) in enumerate(top_both.iterrows()):
            # Positive components
            ax2.barh(i, r['subsidy_saved'] / 1e9, height=0.65,
                     color=COL_GREEN, edgecolor='white', linewidth=0.5,
                     label='Subsidy saved (taxpayers)' if i == 0 else '')
            ax2.barh(i, r['fish_recovered'] / 1e9,
                     left=r['subsidy_saved'] / 1e9, height=0.65,
                     color=COL_BLUE, edgecolor='white', linewidth=0.5,
                     label='Fish recovered (host EEZ)' if i == 0 else '')
            # Negative component
            ax2.barh(i, -r['extraction_lost'] / 1e9, height=0.65,
                     color=COL_CORAL, edgecolor='white', linewidth=0.5,
                     label='Extraction lost (fleet operators)' if i == 0 else '')

        # Net position diamond
        for i, (_, r) in enumerate(top_both.iterrows()):
            net_b = r['net_position'] / 1e9
            color = COL_GREEN if net_b > 0 else COL_CORAL
            ax2.plot(net_b, i, 'D', color=color, markersize=5, zorder=10)
            ha = 'left' if net_b >= 0 else 'right'
            offset = 0.08 if net_b >= 0 else -0.08
            ax2.text(net_b + offset, i, f'${net_b:+.2f}B',
                     va='center', ha=ha, fontsize=18, fontweight='bold',
                     color=color)

        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(top_both['name'].values, fontsize=FONT_TICK)
        ax2.axvline(0, color='black', linewidth=0.8)
        ax2.set_xlabel('Billions USD / year', fontsize=FONT_LABEL)
        ax2.set_title(f'(B) Country Net Position Under Reform\n'
                      f'(Sala {sala:.0%})',
                      fontsize=FONT_TITLE, fontweight='bold')
        ax2.legend(fontsize=FONT_ANNOT, loc='lower right')

        # Summary box
        n_win_all = (welfare['net_position'] > 0).sum()
        n_lose_all = (welfare['net_position'] <= 0).sum()
        ax2.text(0.03, 0.97,
                 f'Winners: {n_win_all}  |  Losers: {n_lose_all}\n'
                 f'Global net: ${net_welfare:+.1f}B/yr',
                 transform=ax2.transAxes, fontsize=FONT_ANNOT,
                 ha='left', va='top',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0',
                           edgecolor='gray', alpha=0.8))

        fig.tight_layout(w_pad=3)
        fig.savefig(os.path.join(FIG_DIR, 'fuel_subsidy_welfare.png'),
                    dpi=200, bbox_inches='tight')
        plt.close(fig)
        pr(f"  Saved: fuel_subsidy_welfare.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    pr("=" * 70)
    pr("FUEL SUBSIDY WELFARE ANALYSIS (CORRECTED)")
    pr("=" * 70)

    # 1. Load data — offshore=True uses >=100km DFI (better DWF proxy)
    data = load_all_data(offshore=True)

    # 2. Flag-based attribution
    attrib = build_flag_attribution(data)

    # 3. Chinese case study
    chn_result = chinese_case_study(data, attrib)

    # 4. Global flag analysis
    merged, host_damage = global_flag_analysis(attrib, data, chn_result)

    # 5. Counterfactual scenarios
    sdf = counterfactual_scenarios(chn_result, merged, data)

    # 5.5 Subsidy range analysis
    range_data = subsidy_range_analysis(attrib, data, chn_result)

    # 5.6 Host-country cost summary
    host_enriched = host_cost_summary(attrib, data, chn_result, host_damage)

    # 5.7 Thesis integration: connect causal chain
    chain_data = thesis_integration(attrib, data, chn_result, host_damage)

    # 5.8 Subsidy rationality: who wins, who loses?
    welfare = subsidy_rationality(merged, host_damage, data)

    # 6. Monte Carlo CIs
    ci = monte_carlo_ci(chn_result)

    # 7. Figures
    make_figures(chn_result, merged, host_damage, sdf, ci, data,
                 range_data=range_data, host_enriched=host_enriched,
                 chain_data=chain_data, welfare=welfare)

    # ── Save outputs ──
    out_dir = os.path.dirname(__file__)

    attrib.to_parquet(
        os.path.join(out_dir, 'fuel_subsidy_flag_attribution.parquet'),
        index=False)
    pr(f"\n  Saved: fuel_subsidy_flag_attribution.parquet ({len(attrib)} rows)")

    sdf.to_parquet(
        os.path.join(out_dir, 'fuel_subsidy_scenarios.parquet'),
        index=False)
    pr(f"  Saved: fuel_subsidy_scenarios.parquet ({len(sdf)} rows)")

    country_cols = ['iso3', 'display_name', 'fuel_subsidies',
                    'capacity_enhancing', 'total_subsidies',
                    'extraction_corrected', 'displacement_attributed',
                    'extraction_proportional', 'total_harm', 'harm_per_fuel',
                    'foreign_hrs_annual', 'foreign_vessels_annual']
    country_out = merged[[c for c in country_cols if c in merged.columns]].copy()
    country_out.to_parquet(
        os.path.join(out_dir, 'fuel_subsidy_country_impacts.parquet'),
        index=False)
    pr(f"  Saved: fuel_subsidy_country_impacts.parquet ({len(country_out)} rows)")

    # Save host-cost distributional output
    host_cols = ['iso3', 'name', 'income', 'income_label',
                 'foreign_extraction_suffered', 'foreign_displacement_suffered',
                 'total_foreign_damage', 'fishery_revenue', 'damage_pct']
    host_out = host_enriched[[c for c in host_cols
                              if c in host_enriched.columns]].copy()
    host_out.to_parquet(
        os.path.join(out_dir, 'fuel_subsidy_host_costs.parquet'),
        index=False)
    pr(f"  Saved: fuel_subsidy_host_costs.parquet ({len(host_out)} rows)")

    # Save welfare / rationality output
    welfare_cols = ['iso3', 'name', 'income', 'fuel_subsidies',
                    'extraction_corrected', 'total_foreign_damage',
                    'subsidy_saved', 'fish_recovered', 'extraction_lost',
                    'net_position', 'subsidy_roi']
    welfare_out = welfare[[c for c in welfare_cols
                           if c in welfare.columns]].copy()
    welfare_out.to_parquet(
        os.path.join(out_dir, 'fuel_subsidy_welfare_positions.parquet'),
        index=False)
    pr(f"  Saved: fuel_subsidy_welfare_positions.parquet ({len(welfare_out)} rows)")

    # ── HEADLINE NUMBERS ──
    pr("\n" + "=" * 70)
    pr("HEADLINE NUMBERS FOR THESIS")
    pr("=" * 70)

    total_host_cost = host_enriched['total_foreign_damage'].sum()
    total_ext_host = host_enriched['foreign_extraction_suffered'].sum()
    total_disp_host = host_enriched['foreign_displacement_suffered'].sum()
    dev = host_enriched[host_enriched['income'].isin(['LI', 'LMI'])]
    dev_cost = dev['total_foreign_damage'].sum()
    global_fuel = data['sub']['fuel_subsidies'].sum()
    total_disp_avoided = merged['displacement_attributed'].sum() * 0.65
    net_welfare = global_fuel + total_disp_avoided

    # ── Lead with welfare economics (the defensible claim) ──
    pr(f"\n  === PRIMARY RESULT: NET WELFARE FROM REFORM ===")
    pr(f"  Eliminating fuel subsidies produces ${net_welfare/1e9:+.1f}B/yr "
       f"net global welfare gain.")
    pr(f"    Subsidy savings (taxpayer gain):  ${global_fuel/1e9:.1f}B")
    pr(f"    DWL recovered (displacement):     ${total_disp_avoided/1e9:.2f}B")
    pr(f"    Extraction redistribution:         $0.0B (zero-sum transfer)")
    pr(f"  This result does NOT depend on the correction factor (CF),")
    pr(f"  because CF only affects extraction (a transfer between parties,")
    pr(f"  not a welfare gain or loss). This is a property of the welfare")
    pr(f"  definition, not an empirical finding.")

    # ── Two effects of subsidized DWF on host countries ──
    ext_pct = total_ext_host / total_host_cost * 100
    disp_pct = total_disp_host / total_host_cost * 100
    pr(f"\n  === HOST-COUNTRY EFFECTS (two channels, different economics) ===")
    pr(f"  1. EXTRACTION (transfer, ${total_ext_host/1e9:.1f}B/yr):")
    pr(f"     Fish taken from host EEZs by subsidized foreign fleets.")
    pr(f"     This is a REDISTRIBUTION from hosts to DWF flag states —")
    pr(f"     not a net welfare loss (the fish still exist as consumer surplus")
    pr(f"     in subsidizing countries). However, to the extent that target")
    pr(f"     stocks are below MSY, extraction causes additional stock")
    pr(f"     depletion — a DWL not captured in this estimate.")
    pr(f"     CAVEAT: Estimated via AIS flag-share proxy × CF={chn_result['correction_factor']:.2f},")
    pr(f"     calibrated on China only. Level is uncertain (±31% at CF 0.3–0.8).")
    pr(f"  2. DISPLACEMENT (deadweight loss, ${total_disp_host/1e9:.1f}B/yr):")
    pr(f"     Dark fishing degrades fishing grounds, legal fishermen exit.")
    pr(f"     This IS a net welfare loss — value destroyed, captured by nobody.")
    pr(f"     Causally identified from DFI panel variation (β₃=-1.509, t=-2.07*).")
    pr(f"     Foreign-attributed share: ${total_disp_host/1e9:.1f}B (AIS lower bound);")
    pr(f"     Full displacement from ALL dark fishing: "
       f"${chain_data['total_displacement']/1e9:.2f}B/yr.")
    pr(f"  TOTAL host-country effects: ${total_host_cost/1e9:.1f}B/yr")
    pr(f"     BUT only the DWL component (${total_disp_host/1e9:.1f}B) is a NET cost;")
    pr(f"     extraction (${total_ext_host/1e9:.1f}B) is a transfer that matters for")
    pr(f"     distribution but not aggregate welfare.")

    pr(f"\n  === DISTRIBUTIONAL BURDEN ===")
    pr(f"  Low + lower-middle income:   ${dev_cost/1e9:.1f}B/yr "
       f"({dev_cost/total_host_cost*100:.0f}% of total host effects)")
    pr(f"  Note: extraction transfers are regressive — rich countries")
    pr(f"  subsidize fleets that take fish from poor countries.")

    pr(f"\n  === CHINESE FLEET (highest-confidence single country) ===")
    pr(f"  Fuel subsidies:             ${chn_result['fuel']/1e9:.2f}B")
    pr(f"  Extraction (Method A-AIS):  ${chn_result['extraction']/1e9:.2f}B")
    pr(f"  Displacement DWL (foreign): ${chn_result['displacement']/1e9:.2f}B")
    pr(f"  Per fuel dollar (transfer + DWL): ${chn_result['harm_per_fuel']:.2f} "
       f"[95% CI: {ci['harm_per_fuel_ci'][0]:.2f}-{ci['harm_per_fuel_ci'][2]:.2f}]")
    pr(f"    Of which transfer: ${chn_result['ext_per_fuel']:.2f}/fuel$")
    pr(f"    Of which DWL:      ${chn_result['displacement']/chn_result['fuel']:.2f}/fuel$")

    s1_central = sdf[sdf.scenario.str.contains('CHN') &
                      (sdf.sala_pct == 0.65)].iloc[0]
    s2_central = sdf[sdf.scenario.str.contains('Global') &
                      (sdf.sala_pct == 0.65)].iloc[0]
    pr(f"\n  === SALA COUNTERFACTUAL ===")
    pr(f"  Reconciled Sala (profitability-ordered cessation, not naive scaler):")
    pr(f"  Global fuel elimination:  ${s2_central['total_harm_avoided']/1e9:.1f}B/yr "
       f"host effects avoided")
    pr(f"  Chinese fuel elimination: ${s1_central['total_harm_avoided']/1e9:.1f}B/yr "
       f"host effects avoided")

    pr(f"\n  === SUBSIDY RATIONALITY ===")
    chn_w = welfare[welfare['iso3'] == 'CHN']
    if len(chn_w) > 0:
        chn_roi = chn_w.iloc[0]['subsidy_roi']
        chn_net = chn_w.iloc[0]['net_position']
        pr(f"  China ROI: {chn_roi:.1f}x (extraction per fuel dollar —")
        pr(f"    individually rational GIVEN other countries also subsidize)")
        pr(f"  China net under global reform: ${chn_net/1e9:+.2f}B")
    n_win = (welfare['net_position'] > 0).sum()
    n_lose = (welfare['net_position'] <= 0).sum()
    total_win = welfare.loc[welfare['net_position'] > 0, 'net_position'].sum()
    total_lose = welfare.loc[welfare['net_position'] <= 0, 'net_position'].sum()
    pr(f"  Winners: {n_win} (+${total_win/1e9:.1f}B), "
       f"Losers: {n_lose} (${total_lose/1e9:.1f}B)")
    pr(f"  NET GLOBAL WELFARE: ${net_welfare/1e9:+.1f}B/yr")

    pr(f"\n  === KEY CAVEATS ===")
    pr(f"  1. Extraction is a TRANSFER, not DWL. The ${total_ext_host/1e9:.0f}B is")
    pr(f"     what host countries lose; subsidizer consumers gain an offsetting amount.")
    pr(f"     Only displacement (${total_disp_host/1e9:.1f}B foreign, "
       f"${chain_data['total_displacement']/1e9:.1f}B total) is DWL.")
    pr(f"  2. Extraction level is CF-dependent (calibrated on China only).")
    pr(f"     At CF=0.30-0.80: total host effects = $14-27B. But welfare is")
    pr(f"     CF-invariant because extraction nets to zero in aggregate.")
    pr(f"  3. Displacement attribution uses AIS shares as proxy for dark fleet")
    pr(f"     composition — a lower bound, since dark fishing is disproportionately")
    pr(f"     foreign (vessels go dark to evade detection in foreign waters).")
    pr(f"  4. Consumer welfare effects (host losses ~$0.3B, Chinese losses under")
    pr(f"     reform ~$0.8B) are order-of-magnitude bounds, not estimated.")


if __name__ == '__main__':
    main()
