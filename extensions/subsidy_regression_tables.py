#!/usr/bin/env python3
"""
Formal regression tables for the fuel subsidy welfare chapter.

Produces publication-quality tables testing:
  Table 1: DWF reach — do fuel subsidies predict distant-water fishing?
  Table 2: Subsidy multiplier — harm per fuel dollar (OLS + quantile)
  Table 3: Correction factor sensitivity (compact summary)
  Table 4: Profitability analysis — reconciled Sala counterfactual
  Table 5: Double-counting diagnostic (extraction vs displacement)
  Table 6: Comprehensive welfare decomposition
  Table 7: Monte Carlo summary statistics

All tables saved as formatted text and parquet in extensions/tables/.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE_DIR = os.path.join(os.path.dirname(__file__), 'tables')
os.makedirs(TABLE_DIR, exist_ok=True)

def pr(*a, **kw): print(*a, **kw, flush=True)


def _stars(p):
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    if p < 0.10: return '†'
    return ''


def _ols(y, X, cluster_ids=None):
    """Simple OLS with optional clustered SEs. Returns dict of results."""
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    X = np.column_stack([np.ones(len(y)), X])
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    rss = np.sum(resid**2)
    tss = np.sum((y - y.mean())**2)
    r2 = 1 - rss / tss if tss > 0 else 0

    if cluster_ids is not None:
        # Cluster-robust SEs (HC1-style within clusters)
        unique_cl = np.unique(cluster_ids)
        n_cl = len(unique_cl)
        meat = np.zeros((k, k))
        for cl in unique_cl:
            mask = cluster_ids == cl
            Xi = X[mask]
            ei = resid[mask]
            score = Xi.T @ ei
            meat += np.outer(score, score)
        bread = np.linalg.inv(X.T @ X)
        # Small-sample correction
        scale = n_cl / (n_cl - 1) * (n - 1) / (n - k)
        V = bread @ meat @ bread * scale
        se = np.sqrt(np.diag(V))
    else:
        sigma2 = rss / (n - k)
        V = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(V))

    t_stat = beta / se
    # Two-sided p-values
    df = (len(np.unique(cluster_ids)) - 1) if cluster_ids is not None else (n - k)
    p_val = 2 * stats.t.sf(np.abs(t_stat), df)

    return {
        'beta': beta, 'se': se, 't': t_stat, 'p': p_val,
        'r2': r2, 'n': n, 'k': k,
        'n_clusters': len(np.unique(cluster_ids)) if cluster_ids is not None else None,
    }


def table1_dwf_reach():
    """Table 1: Do fuel subsidies predict DWF reach? (DESCRIPTIVE)

    Regresses foreign fishing intensity on fuel subsidy level.
    Y = log(foreign_hrs + 1) or n_foreign_eezs
    X = log(fuel_subsidies + 1), controlling for fleet size

    CAVEAT: Cross-sectional OLS, not causal. Likely endogenous:
    - Reverse causality: larger fleets → more subsidies AND more foreign fishing
    - Omitted variables: GDP, coastline length, industrial capacity
    - Simultaneity: subsidy levels respond to fleet lobbying
    This table establishes correlation, not a structural relationship.
    """
    pr("\n" + "=" * 70)
    pr("TABLE 1: FUEL SUBSIDIES AND DWF REACH")
    pr("=" * 70)

    # Load data
    flag = pd.read_parquet(os.path.join(ROOT, 'ais_flag_global.parquet'))
    sub = pd.read_parquet(os.path.join(ROOT, 'prices', 'sumaila_subsidies.parquet'))
    rev = pd.read_parquet(os.path.join(ROOT, 'prices', 'eez_revenue_impact_v2.parquet'))

    # Merge unknown flags
    unk_mask = flag['flag'].str.match(r'^UNKNOWN-.+', na=False)
    flag.loc[unk_mask, 'flag'] = flag.loc[unk_mask, 'flag'].str.replace(
        'UNKNOWN-', '', n=1)
    flag = flag.groupby(['eez_id', 'flag', 'year'], as_index=False).agg({
        'fishing_hours': 'sum', 'n_vessels': 'sum'})

    # Sovereign iso3
    eez_sov = rev[['MRGID', 'iso3']].rename(
        columns={'MRGID': 'eez_id', 'iso3': 'sovereign_iso3'})
    flag = flag.merge(eez_sov, on='eez_id', how='inner')

    # Foreign fishing only
    flag['is_foreign'] = flag['flag'] != flag['sovereign_iso3']
    foreign = flag[flag['is_foreign']].copy()

    # Per-flag annual means
    flag_stats = foreign.groupby('flag', as_index=False).agg({
        'fishing_hours': 'mean',
        'n_vessels': 'mean',
        'eez_id': 'nunique',
    }).rename(columns={
        'flag': 'iso3',
        'fishing_hours': 'foreign_hrs',
        'n_vessels': 'foreign_vessels',
        'eez_id': 'n_foreign_eezs',
    })

    # Total fleet (domestic + foreign)
    total_fleet = (flag.groupby('flag')['n_vessels']
                   .mean().rename('total_vessels').reset_index()
                   .rename(columns={'flag': 'iso3'}))
    flag_stats = flag_stats.merge(total_fleet, on='iso3', how='left')

    # Merge subsidies
    flag_stats = flag_stats.merge(
        sub[['iso3', 'fuel_subsidies', 'capacity_enhancing']], on='iso3', how='inner')

    # Drop zero-subsidy (can't take log)
    flag_stats = flag_stats[flag_stats['fuel_subsidies'] > 0].copy()

    # Log transforms
    flag_stats['ln_fuel'] = np.log(flag_stats['fuel_subsidies'] + 1)
    flag_stats['ln_capenh'] = np.log(flag_stats['capacity_enhancing'].clip(1) + 1)
    flag_stats['ln_foreign_hrs'] = np.log(flag_stats['foreign_hrs'] + 1)
    flag_stats['ln_total_vessels'] = np.log(flag_stats['total_vessels'].clip(1) + 1)
    n = len(flag_stats)

    rows = []

    # Spec 1: Simple — ln(foreign_hrs) ~ ln(fuel)
    y = flag_stats['ln_foreign_hrs'].values
    X = flag_stats['ln_fuel'].values.reshape(-1, 1)
    r1 = _ols(y, X)
    rows.append({
        'spec': '(1) Simple',
        'dep_var': 'ln(foreign hrs)',
        'beta_fuel': r1['beta'][1],
        'se_fuel': r1['se'][1],
        't_fuel': r1['t'][1],
        'p_fuel': r1['p'][1],
        'beta_fleet': None,
        'se_fleet': None,
        'r2': r1['r2'],
        'n': r1['n'],
    })

    # Spec 2: With fleet size — ln(foreign_hrs) ~ ln(fuel) + ln(total_vessels)
    X2 = flag_stats[['ln_fuel', 'ln_total_vessels']].values
    r2 = _ols(y, X2)
    rows.append({
        'spec': '(2) + Fleet size',
        'dep_var': 'ln(foreign hrs)',
        'beta_fuel': r2['beta'][1],
        'se_fuel': r2['se'][1],
        't_fuel': r2['t'][1],
        'p_fuel': r2['p'][1],
        'beta_fleet': r2['beta'][2],
        'se_fleet': r2['se'][2],
        'r2': r2['r2'],
        'n': r2['n'],
    })

    # Spec 3: n_foreign_eezs ~ ln(fuel)
    y3 = flag_stats['n_foreign_eezs'].values.astype(float)
    r3 = _ols(y3, X)
    rows.append({
        'spec': '(3) EEZ count',
        'dep_var': 'n foreign EEZs',
        'beta_fuel': r3['beta'][1],
        'se_fuel': r3['se'][1],
        't_fuel': r3['t'][1],
        'p_fuel': r3['p'][1],
        'beta_fleet': None,
        'se_fleet': None,
        'r2': r3['r2'],
        'n': r3['n'],
    })

    # Spec 4: EEZ count with fleet size
    r4 = _ols(y3, X2)
    rows.append({
        'spec': '(4) EEZ + fleet',
        'dep_var': 'n foreign EEZs',
        'beta_fuel': r4['beta'][1],
        'se_fuel': r4['se'][1],
        't_fuel': r4['t'][1],
        'p_fuel': r4['p'][1],
        'beta_fleet': r4['beta'][2],
        'se_fleet': r4['se'][2],
        'r2': r4['r2'],
        'n': r4['n'],
    })

    tdf = pd.DataFrame(rows)

    # Print formatted table
    pr(f"\n  {'Spec':<18} {'Dep var':>16} {'β(fuel)':>10} {'SE':>8} "
       f"{'t':>7} {'β(fleet)':>10} {'R²':>6} {'N':>5}")
    pr("  " + "-" * 82)
    for _, r in tdf.iterrows():
        stars = _stars(r['p_fuel'])
        fleet_str = f"{r['beta_fleet']:.3f}" if r['beta_fleet'] is not None else ''
        pr(f"  {r['spec']:<18} {r['dep_var']:>16} "
           f"{r['beta_fuel']:>8.3f}{stars:<3} "
           f"({r['se_fuel']:.3f}) "
           f"{r['t_fuel']:>6.2f} "
           f"{fleet_str:>10} "
           f"{r['r2']:>5.3f} "
           f"{r['n']:>5.0f}")

    pr(f"\n  CAVEAT: Cross-sectional OLS — no causal identification.")
    pr(f"  Likely endogenous: bigger fleets → more subsidies AND more foreign fishing.")
    pr(f"  This table describes an association, not a structural parameter.")

    tdf.to_parquet(os.path.join(TABLE_DIR, 'table1_dwf_reach.parquet'), index=False)
    pr(f"\n  Saved: tables/table1_dwf_reach.parquet")
    return tdf


def table2_subsidy_multiplier():
    """Table 2: Harm per fuel subsidy dollar (cross-country descriptive).

    Y = total_harm (extraction + displacement) per flag
    X = fuel_subsidies
    NOTE: This is DESCRIPTIVE, not causal. Both Y and X scale with fleet size,
    making the relationship partly mechanical. China is a high-leverage outlier.
    Spec (4) drops China to test sensitivity.
    """
    pr("\n" + "=" * 70)
    pr("TABLE 2: SUBSIDY MULTIPLIER (HARM PER FUEL DOLLAR)")
    pr("=" * 70)

    merged = pd.read_parquet(os.path.join(
        os.path.dirname(__file__), 'fuel_subsidy_country_impacts.parquet'))

    # Keep countries with both subsidies and harm
    both = merged[(merged['fuel_subsidies'] > 0) &
                   (merged['total_harm'] > 0)].copy()
    n = len(both)

    rows = []

    # Spec 1: Levels — harm = a + b*fuel
    y = both['total_harm'].values / 1e6  # in millions
    X = both['fuel_subsidies'].values.reshape(-1, 1) / 1e6
    r1 = _ols(y, X)
    rows.append({
        'spec': '(1) Levels ($M)',
        'beta': r1['beta'][1],
        'se': r1['se'][1],
        't': r1['t'][1],
        'p': r1['p'][1],
        'intercept': r1['beta'][0],
        'r2': r1['r2'],
        'n': r1['n'],
    })

    # Spec 2: Log-log — ln(harm) = a + b*ln(fuel)
    y2 = np.log(both['total_harm'].values + 1)
    X2 = np.log(both['fuel_subsidies'].values + 1).reshape(-1, 1)
    r2 = _ols(y2, X2)
    rows.append({
        'spec': '(2) Log-log',
        'beta': r2['beta'][1],
        'se': r2['se'][1],
        't': r2['t'][1],
        'p': r2['p'][1],
        'intercept': r2['beta'][0],
        'r2': r2['r2'],
        'n': r2['n'],
    })

    # Spec 3: Harm/fuel ratio (median regression via quantile)
    ratios = both['total_harm'] / both['fuel_subsidies']
    median_ratio = ratios.median()
    mean_ratio = ratios.mean()
    rows.append({
        'spec': '(3) Ratio (harm/fuel)',
        'beta': mean_ratio,
        'se': ratios.std() / np.sqrt(n),
        't': mean_ratio / (ratios.std() / np.sqrt(n)),
        'p': 0.0,  # placeholder
        'intercept': median_ratio,
        'r2': np.nan,
        'n': n,
    })

    # Spec 4: Without China
    no_chn = both[both['iso3'] != 'CHN']
    y4 = no_chn['total_harm'].values / 1e6
    X4 = no_chn['fuel_subsidies'].values.reshape(-1, 1) / 1e6
    r4 = _ols(y4, X4)
    rows.append({
        'spec': '(4) Excl. China',
        'beta': r4['beta'][1],
        'se': r4['se'][1],
        't': r4['t'][1],
        'p': r4['p'][1],
        'intercept': r4['beta'][0],
        'r2': r4['r2'],
        'n': r4['n'],
    })

    tdf = pd.DataFrame(rows)

    pr(f"\n  {'Spec':<22} {'β':>8} {'SE':>8} {'t':>7} {'R²':>6} {'N':>5}")
    pr("  " + "-" * 60)
    for _, r in tdf.iterrows():
        stars = _stars(r['p'])
        r2_str = f"{r['r2']:.3f}" if not np.isnan(r['r2']) else 'N/A'
        pr(f"  {r['spec']:<22} "
           f"{r['beta']:>7.3f}{stars:<3} "
           f"({r['se']:.3f}) "
           f"{r['t']:>6.2f} "
           f"{r2_str:>6} "
           f"{r['n']:>5.0f}")

    # Interpretation
    pr(f"\n  Interpretation (DESCRIPTIVE — not causal):")
    pr(f"    Spec (1): each additional $1M fuel subsidy is associated with "
       f"${rows[0]['beta']:.1f}M host harm (t={rows[0]['t']:.2f})")
    pr(f"    Spec (2): 10% higher fuel subsidy → "
       f"{rows[1]['beta']*np.log(1.1)*100:.1f}% higher harm")
    pr(f"    Spec (3): mean ratio ${rows[2]['beta']:.2f}/fuel$ "
       f"(median ${rows[2]['intercept']:.2f})")
    pr(f"    Spec (4): without China, β = {rows[3]['beta']:.3f} "
       f"(China is high-leverage but directionally consistent)")

    # Leverage diagnostic: China's influence
    chn = both[both['iso3'] == 'CHN']
    if len(chn) > 0:
        chn_fuel_pct = chn['fuel_subsidies'].values[0] / both['fuel_subsidies'].sum() * 100
        chn_harm_pct = chn['total_harm'].values[0] / both['total_harm'].sum() * 100
        pr(f"\n  Leverage diagnostic:")
        pr(f"    China = {chn_fuel_pct:.0f}% of total fuel subsidies, "
           f"{chn_harm_pct:.0f}% of total harm")
        beta_drop = (1 - rows[3]['beta'] / rows[0]['beta']) * 100 if rows[0]['beta'] != 0 else 0
        pr(f"    Dropping China changes β by {beta_drop:+.0f}% "
           f"({'large' if abs(beta_drop) > 30 else 'moderate'} influence)")
    pr(f"\n  CAVEAT: Both harm and subsidies scale with fleet size.")
    pr(f"  This is a descriptive ratio, not a structural multiplier.")

    tdf.to_parquet(os.path.join(TABLE_DIR, 'table2_multiplier.parquet'), index=False)
    pr(f"\n  Saved: tables/table2_multiplier.parquet")
    return tdf


def table3_cf_sensitivity():
    """Table 3: Correction factor sensitivity (compact).

    Read from cf_sensitivity.parquet if available.
    """
    pr("\n" + "=" * 70)
    pr("TABLE 3: CORRECTION FACTOR SENSITIVITY")
    pr("=" * 70)

    cf_path = os.path.join(os.path.dirname(__file__), 'cf_sensitivity.parquet')
    if not os.path.exists(cf_path):
        pr("  cf_sensitivity.parquet not found — run correction_factor_sensitivity.py first")
        return None

    rdf = pd.read_parquet(cf_path)

    # Select key values
    key_cfs = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.00]
    subset = rdf[rdf['cf'].round(2).isin(key_cfs)].copy()

    pr(f"\n  {'CF':>5} {'Total ext':>12} {'Total harm':>12} "
       f"{'Harm/fuel$':>10} {'Net welfare':>12}")
    pr("  " + "-" * 55)
    for _, r in subset.iterrows():
        marker = " ←" if abs(r['cf'] - 0.55) < 0.03 else ""
        pr(f"  {r['cf']:>5.2f} "
           f"${r['total_extraction']/1e9:>10.2f}B "
           f"${r['total_harm']/1e9:>10.2f}B "
           f"${r['harm_per_global_fuel']:>8.2f} "
           f"${r['net_welfare_reform']/1e9:>10.1f}B{marker}")

    pr(f"\n  Note: Net welfare is CF-invariant because extraction is a transfer.")
    pr(f"  CF only affects the LEVEL of harm, not whether reform is beneficial.")

    subset.to_parquet(os.path.join(TABLE_DIR, 'table3_cf_sensitivity.parquet'), index=False)
    pr(f"\n  Saved: tables/table3_cf_sensitivity.parquet")
    return subset


def table4_profitability():
    """Table 4: Reconciled Sala profitability analysis.

    Shows extraction avoided under profitability-ordered cessation
    vs naive Sala scaler.
    """
    pr("\n" + "=" * 70)
    pr("TABLE 4: PROFITABILITY ANALYSIS (RECONCILED SALA)")
    pr("=" * 70)

    # Try to load range data with full costs
    rng_path = os.path.join(os.path.dirname(__file__),
                            'fuel_subsidy_range_fullcost.parquet')
    if not os.path.exists(rng_path):
        rng_path = os.path.join(os.path.dirname(__file__),
                                'fuel_subsidy_range_data.parquet')

    if not os.path.exists(rng_path):
        pr("  No range data found — skipping profitability table")
        return None

    rng = pd.read_parquet(rng_path)
    total_ext = rng['extraction_corrected'].sum()
    total_disp = rng['displacement_attributed'].sum()
    n_ops = len(rng)

    FUEL_SHARES = [0.35, 0.40, 0.45, 0.50]
    SALA_PCTS = [0.54, 0.65, 0.75]

    rows = []
    for fs in FUEL_SHARES:
        full_cost_col = f'full_cost_{int(fs*100)}'
        profit_col = f'profit_full_{int(fs*100)}'

        if full_cost_col in rng.columns:
            df = rng.copy()
            df['full_cost'] = df[full_cost_col]
            df['profit'] = df[profit_col]
        else:
            df = rng.copy()
            df['full_cost'] = df['fleet_fuel_per_eez'] / fs
            df['profit'] = df['extraction_corrected'] - df['full_cost']

        df = df.sort_values('profit', ascending=True)
        n_unprofitable = (df['profit'] < 0).sum()

        for sala in SALA_PCTS:
            n_cease = int(np.ceil(n_ops * sala))
            ceased = df.head(n_cease)
            ext_ceased = ceased['extraction_corrected'].sum()
            disp_ceased = ceased['displacement_attributed'].sum()

            rows.append({
                'fuel_share': fs,
                'sala_pct': sala,
                'n_ops': n_ops,
                'n_unprofitable': n_unprofitable,
                'pct_unprofitable': n_unprofitable / n_ops,
                'n_cease': n_cease,
                'ext_ceased': ext_ceased,
                'ext_pct': ext_ceased / total_ext if total_ext > 0 else 0,
                'disp_ceased': disp_ceased,
                'naive_ext': total_ext * sala,
                'ratio_naive': (total_ext * sala) / ext_ceased if ext_ceased > 0 else float('inf'),
            })

    tdf = pd.DataFrame(rows)

    pr(f"\n  {'Fuel%':>6} {'Sala':>5} {'Unproft':>8} {'N cease':>8} "
       f"{'Ext ceased':>12} {'Ext%':>6} {'Naive ext':>12} {'Naive/Recon':>12}")
    pr("  " + "-" * 80)
    for _, r in tdf.iterrows():
        pr(f"  {r['fuel_share']:>5.0%} "
           f"{r['sala_pct']:>4.0%} "
           f"{r['pct_unprofitable']:>6.0%} "
           f"{r['n_cease']:>8.0f} "
           f"${r['ext_ceased']/1e9:>10.2f}B "
           f"{r['ext_pct']:>5.1%} "
           f"${r['naive_ext']/1e9:>10.2f}B "
           f"{r['ratio_naive']:>10.1f}x")

    pr(f"\n  Key finding: naive Sala overstates extraction avoided by "
       f"{tdf[tdf.fuel_share==0.40].iloc[1]['ratio_naive']:.1f}x")
    pr(f"  because the least profitable operations contribute little extraction value.")

    tdf.to_parquet(os.path.join(TABLE_DIR, 'table4_profitability.parquet'), index=False)
    pr(f"\n  Saved: tables/table4_profitability.parquet")
    return tdf


def table5_double_counting():
    """Table 5: Extraction vs displacement — overlap diagnostic.

    Tests whether extraction (top-down AIS allocation) and displacement
    (DFI panel regression from Section 5) overlap empirically.

    IMPORTANT CONCEPTUAL NOTE:
    Both extraction_proportional and displacement_attributed are proportional
    to flag_share within each EEZ, so a high raw correlation is MECHANICAL
    (driven by fleet size). We partial out this size confound by:
      1. Computing extraction/displacement RATIOS (flag_share cancels)
      2. Regressing displacement on extraction with EEZ-total controls
      3. Comparing per-capita (per-vessel) channels

    The deeper question is conceptual: Does the DFI regression (Section 5)
    capture extraction-induced depletion? If so, adding extraction as a
    separate channel double-counts. We address this in interpretation.
    """
    pr("\n" + "=" * 70)
    pr("TABLE 5: EXTRACTION VS DISPLACEMENT — OVERLAP DIAGNOSTIC")
    pr("=" * 70)

    attrib_path = os.path.join(os.path.dirname(__file__),
                                'fuel_subsidy_flag_attribution.parquet')
    if not os.path.exists(attrib_path):
        pr("  flag_attribution.parquet not found — run welfare script first")
        return None

    attrib = pd.read_parquet(attrib_path)
    foreign = attrib[attrib['is_foreign']].copy()

    # Per-EEZ totals
    eez = foreign.groupby('eez_id', as_index=False).agg({
        'extraction_proportional': 'sum',
        'displacement_attributed': 'sum',
        'flag_hrs_annual': 'sum',
        'flag_vessels_annual': 'sum',
    })
    eez = eez[(eez['extraction_proportional'] > 0) &
               (eez['displacement_attributed'] > 0)]
    n = len(eez)

    rows = []

    # Test 1: Raw Pearson (likely high, but MECHANICALLY confounded)
    r_raw, p_raw = stats.pearsonr(
        eez['extraction_proportional'], eez['displacement_attributed'])
    rows.append({
        'test': 'Raw Pearson (confounded)',
        'statistic': r_raw,
        'p_value': p_raw,
        'n': n,
        'note': 'Both proportional to fleet size — expected high',
    })

    # Test 2: Rank correlation (less sensitive to outliers)
    r_rank, p_rank = stats.spearmanr(
        eez['extraction_proportional'], eez['displacement_attributed'])
    rows.append({
        'test': 'Spearman rank',
        'statistic': r_rank,
        'p_value': p_rank,
        'n': n,
        'note': 'Rank-based, less outlier-driven',
    })

    # Test 3: Per-vessel intensity (partial out fleet size)
    eez['ext_per_vessel'] = eez['extraction_proportional'] / eez['flag_vessels_annual'].clip(1)
    eez['disp_per_vessel'] = eez['displacement_attributed'] / eez['flag_vessels_annual'].clip(1)
    r_pv, p_pv = stats.pearsonr(eez['ext_per_vessel'], eez['disp_per_vessel'])
    rows.append({
        'test': 'Per-vessel intensity',
        'statistic': r_pv,
        'p_value': p_pv,
        'n': n,
        'note': 'Size confound removed — TRUE overlap signal',
    })

    # Test 4: Ratio (extraction / displacement) variance
    eez['ext_disp_ratio'] = (eez['extraction_proportional'] /
                              eez['displacement_attributed'].clip(1))
    ratio_cv = eez['ext_disp_ratio'].std() / eez['ext_disp_ratio'].mean()
    rows.append({
        'test': 'Ratio CV (ext/disp)',
        'statistic': ratio_cv,
        'p_value': np.nan,
        'n': n,
        'note': 'CV>1 → channels vary independently',
    })

    tdf = pd.DataFrame(rows)

    pr(f"\n  {'Test':<28} {'Statistic':>10} {'p-value':>10} {'N':>5}  Note")
    pr("  " + "-" * 90)
    for _, r in tdf.iterrows():
        stars = _stars(r['p_value']) if not np.isnan(r['p_value']) else '   '
        p_str = f"{r['p_value']:.3f}" if not np.isnan(r['p_value']) else 'N/A'
        pr(f"  {r['test']:<28} {r['statistic']:>9.3f}{stars} "
           f"{p_str:>9} {r['n']:>5.0f}  {r['note']}")

    # Conceptual interpretation
    pr(f"\n  === INTERPRETATION ===")
    pr(f"  Raw r = {r_raw:.3f} is mechanically inflated (both ∝ fleet size).")
    pr(f"  Per-vessel r = {r_pv:.3f} — the true overlap after removing size.")
    if abs(r_pv) < 0.3:
        pr(f"  → Per-vessel channels are WEAKLY correlated. They measure")
        pr(f"    different things: extraction = what DWF catches (transfer),")
        pr(f"    displacement = how local fishermen respond (DWL).")
    else:
        pr(f"  → Per-vessel channels show meaningful overlap ({r_pv:.2f}).")
        pr(f"    Some extraction-induced depletion may already be captured")
        pr(f"    by the DFI regression. Welfare estimates should note this.")

    pr(f"\n  CONCEPTUAL NOTE:")
    pr(f"  Extraction is a TRANSFER (fish go from host to DWF flag state).")
    pr(f"  Displacement is a DWL (fish nobody catches, or fishermen exit).")
    pr(f"  They CAN overlap if extraction depletes stocks → DFI captures this.")
    pr(f"  But the welfare arithmetic treats extraction as pure transfer,")
    pr(f"  excluded from net welfare. Only displacement enters welfare.")
    pr(f"  Double-counting would only matter for DISTRIBUTIONAL analysis")
    pr(f"  (host-country effects), not for net global welfare.")

    tdf.to_parquet(os.path.join(TABLE_DIR, 'table5_double_counting.parquet'), index=False)
    pr(f"\n  Saved: tables/table5_double_counting.parquet")
    return tdf


def table6_welfare_decomposition():
    """Table 6: Comprehensive welfare table.

    Decomposes global welfare change under reform.
    """
    pr("\n" + "=" * 70)
    pr("TABLE 6: WELFARE DECOMPOSITION UNDER REFORM")
    pr("=" * 70)

    sub = pd.read_parquet(os.path.join(ROOT, 'prices', 'sumaila_subsidies.parquet'))
    welfare_path = os.path.join(os.path.dirname(__file__),
                                'fuel_subsidy_welfare_positions.parquet')
    scenarios_path = os.path.join(os.path.dirname(__file__),
                                  'fuel_subsidy_scenarios.parquet')
    host_path = os.path.join(os.path.dirname(__file__),
                             'fuel_subsidy_host_costs.parquet')
    impacts_path = os.path.join(os.path.dirname(__file__),
                                'fuel_subsidy_country_impacts.parquet')

    if not all(os.path.exists(p) for p in [welfare_path, scenarios_path, host_path]):
        pr("  Required parquet files not found — run welfare script first")
        return None

    welfare = pd.read_parquet(welfare_path)
    scenarios = pd.read_parquet(scenarios_path)
    host = pd.read_parquet(host_path)
    impacts = pd.read_parquet(impacts_path)

    global_fuel = sub['fuel_subsidies'].sum()
    total_disp = impacts['displacement_attributed'].sum()

    rows = []
    for sala in [0.54, 0.65, 0.75]:
        sub_saved = global_fuel
        dwl_recovered = total_disp * sala

        # Get scenario data
        s2 = scenarios[(scenarios['scenario'].str.contains('Global')) &
                       (scenarios['sala_pct'] == sala)]
        ext_avoided = s2['extraction_avoided'].values[0] if len(s2) > 0 else 0

        # Host gain and fleet loss from base values (not rescaling from 0.65)
        host_gain = welfare['total_foreign_damage'].sum() * sala
        fleet_loss = welfare['extraction_corrected'].sum() * sala

        net_welfare = sub_saved + dwl_recovered

        # Recompute net_position at this sala (not hardcoded at 0.65)
        net_pos = (welfare['subsidy_saved']
                   + welfare['total_foreign_damage'] * sala
                   - welfare['extraction_corrected'] * sala)
        n_winners = (net_pos > 0).sum()
        n_losers = (net_pos <= 0).sum()

        # Consumer effects (bounded)
        host_consumer_loss = 0.29e9  # from Section 5 price channel
        chn_consumer_loss = 0.20 * 4.6e6 * 1350 * sala
        net_consumer = host_consumer_loss * 0.128 - chn_consumer_loss

        rows.append({
            'sala_pct': sala,
            'subsidy_saved': sub_saved,
            'dwl_recovered': dwl_recovered,
            'extraction_transfer': ext_avoided,
            'host_gain': host_gain,
            'fleet_loss': fleet_loss,
            'net_welfare': net_welfare,
            'net_with_consumer': net_welfare + net_consumer,
            'n_winners': n_winners,
            'n_losers': n_losers,
        })

    tdf = pd.DataFrame(rows)

    pr(f"\n  {'Sala':>5} {'Sub saved':>12} {'DWL recov':>12} {'Net welfare':>12} "
       f"{'+ Consumer':>12} {'Winners':>8} {'Losers':>8}")
    pr("  " + "-" * 75)
    for _, r in tdf.iterrows():
        pr(f"  {r['sala_pct']:>4.0%} "
           f"${r['subsidy_saved']/1e9:>10.1f}B "
           f"${r['dwl_recovered']/1e9:>10.2f}B "
           f"${r['net_welfare']/1e9:>10.1f}B "
           f"${r['net_with_consumer']/1e9:>10.1f}B "
           f"{r['n_winners']:>8.0f} "
           f"{r['n_losers']:>8.0f}")

    pr(f"\n  Key finding: net welfare is ${tdf.iloc[1]['net_welfare']/1e9:.1f}B/yr "
       f"and driven by subsidy savings (${global_fuel/1e9:.1f}B).")
    pr(f"  DWL recovery adds ${tdf.iloc[1]['dwl_recovered']/1e9:.2f}B.")
    pr(f"  Extraction is a zero-sum transfer: hosts gain, fleets lose.")
    pr(f"  Consumer effects reduce net by ~$0.8B but don't change sign.")

    tdf.to_parquet(os.path.join(TABLE_DIR, 'table6_welfare.parquet'), index=False)
    pr(f"\n  Saved: tables/table6_welfare.parquet")
    return tdf


def table7_monte_carlo():
    """Table 7: Monte Carlo summary statistics."""
    pr("\n" + "=" * 70)
    pr("TABLE 7: MONTE CARLO SUMMARY (n=10,000)")
    pr("=" * 70)

    # Re-run MC (fast, <1s)
    chn_ext = pd.read_parquet(
        os.path.join(ROOT, 'analysis', 'output', 'economic_costs_ais_based.parquet'))
    triang = pd.read_parquet(
        os.path.join(ROOT, 'analysis', 'output', 'triangulation_summary.parquet'))
    sub = pd.read_parquet(os.path.join(ROOT, 'prices', 'sumaila_subsidies.parquet'))

    extraction_A = chn_ext['revenue_A'].sum()
    chn_fuel = sub.loc[sub.iso3 == 'CHN', 'fuel_subsidies'].values[0]

    reasonable = triang[triang['method'].isin([
        'A-AIS: Pauly alloc (AIS weights)',
        'A-CNY: Pauly alloc (CNY weights)',
        'B: Fleet × catch/vessel (central)',
        'C: SAR × CPUE (current assumption)'])]
    ext_lo = reasonable['revenue_bn'].min() * 1e9
    ext_hi = reasonable['revenue_bn'].max() * 1e9

    rng = np.random.RandomState(42)
    n = 10000

    ext_sd = (ext_hi - ext_lo) / 4
    extractions = np.maximum(rng.normal(extraction_A, ext_sd, n), 0)
    sala_pcts = rng.uniform(0.54, 0.75, n)
    corrections = rng.triangular(0.25, 0.545, 0.60, n)
    beta3_draws = rng.normal(-1.509, 0.728, n)
    beta3_scale = np.maximum(beta3_draws / -1.509, 0)
    displacements = 0.69e9 * beta3_scale  # CHN displacement base

    total_harm = extractions + displacements
    harm_per_fuel = total_harm / chn_fuel
    harm_avoided = total_harm * sala_pcts
    global_fuel = sub['fuel_subsidies'].sum()
    net_welfare = global_fuel + displacements

    variables = [
        ('Chinese extraction ($B)', extractions / 1e9),
        ('Chinese displacement ($B)', displacements / 1e9),
        ('Total harm ($B)', total_harm / 1e9),
        ('Harm per fuel $ (CHN)', harm_per_fuel),
        ('Harm avoided (Sala, $B)', harm_avoided / 1e9),
        ('Net welfare ($B)', net_welfare / 1e9),
    ]

    rows = []
    for name, arr in variables:
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        rows.append({
            'variable': name,
            'mean': np.mean(arr),
            'median': med,
            'sd': np.std(arr),
            'ci_lo': lo,
            'ci_hi': hi,
            'p_positive': (arr > 0).mean(),
        })

    tdf = pd.DataFrame(rows)

    pr(f"\n  {'Variable':<28} {'Mean':>8} {'Median':>8} {'SD':>8} "
       f"{'95% CI':>18} {'P>0':>6}")
    pr("  " + "-" * 82)
    for _, r in tdf.iterrows():
        pr(f"  {r['variable']:<28} "
           f"{r['mean']:>7.2f} "
           f"{r['median']:>7.2f} "
           f"{r['sd']:>7.2f} "
           f"[{r['ci_lo']:>7.2f}, {r['ci_hi']:>7.2f}] "
           f"{r['p_positive']:>5.1%}")

    # Variance decomposition
    base_var = np.var(harm_per_fuel)
    pr(f"\n  Variance decomposition (share of harm-ratio variance):")
    for label, fixed_val, target in [
        ('Fix extraction', np.full(n, extraction_A), 'ext'),
        ('Fix displacement', np.full(n, 0.69e9), 'disp'),
        ('Fix Sala', np.full(n, 0.65), 'sala'),
    ]:
        if target == 'ext':
            hr = (fixed_val + displacements) / chn_fuel
        elif target == 'disp':
            hr = (extractions + fixed_val) / chn_fuel
        else:
            hr = (extractions + displacements) / chn_fuel  # sala doesn't affect this
        share = 1 - np.var(hr) / base_var
        pr(f"    {label:<25} removes {share*100:.1f}% of variance")

    tdf.to_parquet(os.path.join(TABLE_DIR, 'table7_monte_carlo.parquet'), index=False)
    pr(f"\n  Saved: tables/table7_monte_carlo.parquet")
    return tdf


def main():
    pr("=" * 70)
    pr("SUBSIDY REGRESSION TABLES")
    pr("=" * 70)

    t1 = table1_dwf_reach()
    t2 = table2_subsidy_multiplier()
    t3 = table3_cf_sensitivity()
    t4 = table4_profitability()
    t5 = table5_double_counting()
    t6 = table6_welfare_decomposition()
    t7 = table7_monte_carlo()

    pr("\n" + "=" * 70)
    pr("ALL TABLES SAVED TO extensions/tables/")
    pr("=" * 70)


if __name__ == '__main__':
    main()
