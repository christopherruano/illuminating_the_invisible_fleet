#!/usr/bin/env python3
"""
Callaway-Sant'Anna (2021) staggered difference-in-differences for PSMA adoption.

Implements group-time ATTs using not-yet-treated + never-treated as comparison group.
Avoids the negative-weighting problem in standard TWFE with staggered adoption.

Treatment: PSMA ratification/accession date (varies by country, 2017-2025)
Outcome: dark fishing intensity (SAR rate, DFI V2), AIS fishing hours
Panel: EEZ × month, 275 EEZs, 108 months (2017-01 to 2025-12)

Reference: Callaway & Sant'Anna (2021), "Difference-in-Differences with Multiple
Time Periods", Journal of Econometrics.
"""
import os
import sys
import numpy as np
import pandas as pd
from time import time
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')

def pr(*a, **kw): print(*a, **kw, flush=True)

def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATA CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════════════════

def load_psma_treatment():
    """Load PSMA ratification dates and map to EEZs. Returns DataFrame with
    eez_id, iso_sov, psma_yyyymm (treatment month), psma_group (quarter for grouping)."""
    sys.path.insert(0, os.path.join(ROOT, 'enforcement'))
    from psma_parties import to_dataframe, PSMA_PARTIES

    psma = to_dataframe()

    # Map to EEZs
    eez_lk = pd.read_parquet(
        os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
        columns=['eez_id', 'iso_sov']
    ).drop_duplicates('eez_id')

    # In-panel adopters (2017+)
    in_panel = psma[psma.in_panel_2017_2025].copy()

    # Convert to YYYYMM treatment month
    # For approximate dates (year-only), use July; for year-month, use that month
    def to_yyyymm(row):
        if pd.notna(row.month):
            return int(row.year * 100 + row.month)
        else:
            return int(row.year * 100 + 7)  # mid-year for approximate dates

    in_panel['psma_yyyymm'] = in_panel.apply(to_yyyymm, axis=1)

    # Merge with EEZ lookup
    treated = in_panel[['iso3', 'psma_yyyymm', 'country']].merge(
        eez_lk.rename(columns={'iso_sov': 'iso3'}),
        on='iso3', how='inner'
    )

    # Pre-panel adopters (before 2017) — exclude from controls, already treated
    pre_panel = psma[~psma.in_panel_2017_2025]
    pre_iso = set(pre_panel.iso3)

    # Never-treated EEZs (countries that never adopted PSMA during our panel)
    all_iso = set(eez_lk.iso_sov.dropna())
    never_treated_iso = all_iso - set(in_panel.iso3) - pre_iso
    never_treated_eez = eez_lk[eez_lk.iso_sov.isin(never_treated_iso)].copy()
    never_treated_eez['psma_yyyymm'] = 0  # sentinel: never treated
    never_treated_eez['country'] = 'never_treated'
    never_treated_eez = never_treated_eez.rename(columns={'iso_sov': 'iso3'})

    # Combine
    treatment = pd.concat([
        treated[['eez_id', 'iso3', 'psma_yyyymm', 'country']],
        never_treated_eez[['eez_id', 'iso3', 'psma_yyyymm', 'country']],
    ], ignore_index=True)

    # Exclude pre-panel adopters (they're already treated at panel start)
    pre_panel_eez = eez_lk[eez_lk.iso_sov.isin(pre_iso)].eez_id.values
    treatment = treatment[~treatment.eez_id.isin(pre_panel_eez)]

    pr(f"PSMA treatment: {treatment.eez_id.nunique()} EEZs "
       f"({len(treated.eez_id.unique())} treated, {len(never_treated_eez.eez_id.unique())} never-treated)")
    pr(f"  In-panel cohorts: {sorted(in_panel.psma_yyyymm.unique())[:10]}...")
    pr(f"  Excluded: {len(pre_panel_eez)} already-treated EEZs (pre-2017 adopters)")

    return treatment


def build_panel(treatment):
    """Build balanced EEZ × month panel with outcomes and treatment status."""
    # V2 DFI panel
    v2 = pd.read_parquet(os.path.join(ROOT, 'dfi_v2_eez_month.parquet'))
    v2['yyyymm'] = v2['year'] * 100 + v2['month']

    # Dark detection counts
    dd = pd.read_parquet(os.path.join(ROOT, 'dark_detections_eez_month.parquet'))
    dd['eez_id'] = dd['eez_id'].astype(float)
    dd['yyyymm'] = dd['year'].astype(int) * 100 + dd['month'].astype(int)

    v2 = v2.merge(dd[['eez_id', 'yyyymm', 'sar_detect_dark_fishing', 'sar_coverage',
                       'total_dark_detections']],
                  on=['eez_id', 'yyyymm'], how='left')
    v2['sar_rate'] = v2['sar_detect_dark_fishing'] / v2['sar_coverage'].replace(0, np.nan)

    # AIS
    ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'))
    if 'yyyymm' not in ais.columns:
        ais['yyyymm'] = ais['year'] * 100 + ais['month']
    else:
        ais['yyyymm'] = ais['yyyymm'].astype(int)

    panel = v2.merge(ais[['eez_id', 'yyyymm', 'ais_fishing_hours', 'ais_n_vessels']],
                     on=['eez_id', 'yyyymm'], how='left')

    # Keep only EEZs in treatment/control
    panel = panel[panel.eez_id.isin(treatment.eez_id)]

    # Merge treatment timing
    panel = panel.merge(treatment[['eez_id', 'iso3', 'psma_yyyymm']].drop_duplicates('eez_id'),
                       on='eez_id', how='left')

    # Treatment indicator
    panel['treated'] = (panel['psma_yyyymm'] > 0).astype(int)
    panel['post'] = np.where(
        panel['psma_yyyymm'] > 0,
        (panel['yyyymm'] >= panel['psma_yyyymm']).astype(int),
        0
    )

    # Time index (integer month from 2017-01 = 0)
    panel['t'] = (panel['year'] - 2017) * 12 + (panel['month'] - 1)

    # Treatment group: month index of treatment
    panel['g'] = np.where(
        panel['psma_yyyymm'] > 0,
        (panel['psma_yyyymm'] // 100 - 2017) * 12 + (panel['psma_yyyymm'] % 100 - 1),
        0  # never-treated
    )

    # Log outcomes
    panel['log_sar_rate'] = np.log(panel['sar_rate'].clip(lower=1e-8))
    panel['log_ais'] = np.log1p(panel['ais_fishing_hours'].fillna(0))
    panel['log_dark'] = np.log1p(panel['total_dark_detections'].fillna(0))

    panel.sort_values(['eez_id', 'yyyymm'], inplace=True)

    pr(f"Panel: {panel.shape[0]:,} rows, {panel.eez_id.nunique()} EEZs, "
       f"months {panel.yyyymm.min()}-{panel.yyyymm.max()}")
    return panel


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CALLAWAY-SANT'ANNA ESTIMATOR
# ═══════════════════════════════════════════════════════════════════════════════

def att_gt(panel, outcome, g, t, base_period='universal'):
    """
    Compute ATT(g,t): the average treatment effect for group g at time t.

    Uses 2x2 DD:
      ATT(g,t) = E[Y_t - Y_{g-1} | G=g] - E[Y_t - Y_{g-1} | C_t]

    where C_t = not-yet-treated at time t + never-treated.

    base_period='universal': always use g-1 as base (universal base period)
    """
    # Base period: one month before group's treatment
    base_t = g - 1
    if base_t < 0:
        return None  # can't compute (treatment before panel start)

    # Treated group: EEZs with treatment month == g
    treated_eezs = panel[panel['g'] == g].eez_id.unique()

    # Control group: never-treated (g==0) + not-yet-treated at time t (g > t)
    control_eezs = panel[(panel['g'] == 0) | (panel['g'] > t)].eez_id.unique()

    if len(treated_eezs) < 2 or len(control_eezs) < 2:
        return None

    # Get outcome values at time t and base_t
    def get_vals(eez_set, time_val):
        sub = panel[(panel.eez_id.isin(eez_set)) & (panel.t == time_val)]
        return sub.set_index('eez_id')[outcome]

    y_t_treat = get_vals(treated_eezs, t)
    y_base_treat = get_vals(treated_eezs, base_t)
    y_t_ctrl = get_vals(control_eezs, t)
    y_base_ctrl = get_vals(control_eezs, base_t)

    # Match to same EEZs (balanced)
    common_treat = y_t_treat.index.intersection(y_base_treat.index)
    common_ctrl = y_t_ctrl.index.intersection(y_base_ctrl.index)

    if len(common_treat) < 2 or len(common_ctrl) < 2:
        return None

    # 2x2 DD
    dy_treat = (y_t_treat.loc[common_treat] - y_base_treat.loc[common_treat]).dropna()
    dy_ctrl = (y_t_ctrl.loc[common_ctrl] - y_base_ctrl.loc[common_ctrl]).dropna()

    if len(dy_treat) < 1 or len(dy_ctrl) < 1:
        return None

    att = dy_treat.mean() - dy_ctrl.mean()

    # SE via influence function (asymptotic)
    n_treat = len(dy_treat)
    n_ctrl = len(dy_ctrl)
    var_treat = dy_treat.var() / n_treat if n_treat > 1 else 0
    var_ctrl = dy_ctrl.var() / n_ctrl if n_ctrl > 1 else 0
    se = np.sqrt(var_treat + var_ctrl)

    return {
        'g': g, 't': t, 'att': att, 'se': se,
        'n_treat': n_treat, 'n_ctrl': n_ctrl,
        'event_time': t - g,  # relative to treatment
    }


def compute_all_att_gt(panel, outcome, max_pre=12, max_post=24):
    """Compute ATT(g,t) for all groups and relevant time periods."""
    groups = sorted(panel[panel['g'] > 0]['g'].unique())
    all_times = sorted(panel['t'].unique())

    results = []
    for g in groups:
        for t in all_times:
            event_time = t - g
            if event_time < -max_pre or event_time > max_post:
                continue  # skip very distant periods
            r = att_gt(panel, outcome, g, t)
            if r is not None:
                results.append(r)

    return pd.DataFrame(results)


def aggregate_event_study(att_df, max_pre=12, max_post=24):
    """
    Aggregate ATT(g,t) into event-study estimates: ATT(e) for each event time e.

    ATT(e) = weighted average of ATT(g, g+e) across groups,
    weighted by group size.
    """
    if att_df.empty:
        return pd.DataFrame()

    # Filter to relevant event times
    att_df = att_df[(att_df.event_time >= -max_pre) & (att_df.event_time <= max_post)].copy()

    # Aggregate by event time, weighting by n_treat
    agg = []
    for e, sub in att_df.groupby('event_time'):
        weights = sub['n_treat'].values.astype(float)
        total_w = weights.sum()
        if total_w == 0:
            continue

        att_e = np.average(sub['att'].values, weights=weights)

        # SE: sqrt(sum(w_g^2 * se_g^2)) where w_g = n_g / sum(n)
        w_norm = weights / total_w
        se_e = np.sqrt(np.sum(w_norm**2 * sub['se'].values**2))

        agg.append({
            'event_time': e,
            'att': att_e,
            'se': se_e,
            't_stat': att_e / se_e if se_e > 0 else 0,
            'n_groups': len(sub),
            'n_total_treat': int(total_w),
        })

    return pd.DataFrame(agg).sort_values('event_time')


def aggregate_overall(att_df):
    """Compute overall ATT (simple weighted average of all post-treatment ATT(g,t))."""
    post = att_df[att_df.event_time >= 0].copy()
    if post.empty:
        return None

    weights = post['n_treat'].values.astype(float)
    total_w = weights.sum()
    if total_w == 0:
        return None

    att = np.average(post['att'].values, weights=weights)
    w_norm = weights / total_w
    se = np.sqrt(np.sum(w_norm**2 * post['se'].values**2))

    return {
        'att': att, 'se': se, 't_stat': att / se if se > 0 else 0,
        'n_gt': len(post), 'n_groups': post['g'].nunique(),
    }


def pre_trend_test(event_study_df):
    """Joint test of pre-treatment effects = 0.
    Wald chi-squared: sum((att_e / se_e)^2) for e < 0, df = number of pre-periods."""
    pre = event_study_df[event_study_df.event_time < 0].copy()
    if pre.empty or (pre.se == 0).all():
        return None

    valid = pre[pre.se > 0]
    chi2 = np.sum((valid.att / valid.se)**2)
    df = len(valid)

    from scipy.stats import chi2 as chi2_dist
    p_value = 1 - chi2_dist.cdf(chi2, df)

    return {'chi2': chi2, 'df': df, 'p_value': p_value}


# ═══════════════════════════════════════════════════════════════════════════════
# 3. STANDARD TWFE COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def twfe_regression(panel, outcome):
    """Standard TWFE: Y_it = alpha_i + gamma_t + beta * D_it + epsilon.
    D_it = 1 if PSMA adopted and t >= adoption date.
    Returns beta, SE (EEZ-clustered), t-stat."""
    sub = panel.dropna(subset=[outcome]).copy()

    # Demean by EEZ FE and time FE
    y = sub[outcome].values.astype(float)
    d = sub['post'].values.astype(float)

    # EEZ FE demean
    eez_ids = sub['eez_id'].values
    for uid in np.unique(eez_ids):
        mask = eez_ids == uid
        y[mask] -= np.nanmean(y[mask])
        d[mask] -= np.nanmean(d[mask])

    # Time FE demean
    t_ids = sub['t'].values
    for uid in np.unique(t_ids):
        mask = t_ids == uid
        y[mask] -= np.nanmean(y[mask])
        d[mask] -= np.nanmean(d[mask])

    # OLS with EEZ-clustered SE
    valid = np.isfinite(y) & np.isfinite(d)
    y, d, eez_cl = y[valid], d[valid], eez_ids[valid]

    X = np.column_stack([np.ones(len(y)), d])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta

    # Cluster-robust SE
    XtX_inv = np.linalg.inv(X.T @ X)
    uids = np.unique(eez_cl)
    G = len(uids)
    n, k = X.shape
    meat = np.zeros((k, k))
    for uid in uids:
        mask = eez_cl == uid
        Xg = X[mask]
        eg = e[mask]
        score = Xg.T @ eg
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))

    return {
        'beta': beta[1], 'se': se[1], 't_stat': beta[1] / se[1],
        'n': n, 'G': G,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 4. WILD CLUSTER BOOTSTRAP
# ═══════════════════════════════════════════════════════════════════════════════

def wild_cluster_bootstrap(att_overall, att_df, panel, outcome, n_boot=999):
    """
    Wild cluster bootstrap (Webb 6-point) for overall ATT.
    Clusters at country level (iso3).
    """
    if att_overall is None:
        return None

    real_att = att_overall['att']
    post = att_df[att_df.event_time >= 0].copy()
    groups = sorted(post['g'].unique())
    countries = panel.dropna(subset=['iso3']).iso3.unique()

    # Webb 6-point weights
    webb_weights = np.array([-np.sqrt(3/2), -np.sqrt(2/2), -np.sqrt(1/2),
                              np.sqrt(1/2),  np.sqrt(2/2),  np.sqrt(3/2)])

    boot_atts = []
    rng = np.random.RandomState(42)

    for b in range(n_boot):
        # Draw weights per country
        w = {c: rng.choice(webb_weights) for c in countries}

        # Perturb outcomes
        panel_b = panel.copy()
        panel_b[f'{outcome}_boot'] = panel_b[outcome].copy()
        for c, wc in w.items():
            mask = panel_b.iso3 == c
            panel_b.loc[mask, f'{outcome}_boot'] *= wc

        # Recompute ATT(g,t) for post-treatment only
        boot_atts_gt = []
        for _, row in post.iterrows():
            g, t = int(row['g']), int(row['t'])
            r = att_gt(panel_b, f'{outcome}_boot', g, t)
            if r is not None:
                boot_atts_gt.append(r)

        if boot_atts_gt:
            bdf = pd.DataFrame(boot_atts_gt)
            weights_b = bdf['n_treat'].values.astype(float)
            if weights_b.sum() > 0:
                boot_att = np.average(bdf['att'].values, weights=weights_b)
                boot_atts.append(boot_att)

    if len(boot_atts) < 100:
        return None

    boot_atts = np.array(boot_atts)
    # Symmetric p-value
    p_value = np.mean(np.abs(boot_atts) >= np.abs(real_att))
    ci_lo = np.percentile(boot_atts, 2.5)
    ci_hi = np.percentile(boot_atts, 97.5)

    return {
        'p_value': p_value,
        'ci_lo': ci_lo, 'ci_hi': ci_hi,
        'n_boot': len(boot_atts),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

def plot_event_study(es_df, outcome_label, twfe_result, overall_att, pre_test,
                     save_path, max_pre=12, max_post=24):
    """Plot dynamic treatment effects with confidence intervals."""
    if es_df.empty:
        pr(f"  No event study data for {outcome_label}")
        return

    fig, ax = plt.subplots(figsize=(12, 6))

    es = es_df[(es_df.event_time >= -max_pre) & (es_df.event_time <= max_post)].copy()

    # Pre-treatment in blue, post in red
    pre = es[es.event_time < 0]
    post = es[es.event_time >= 0]

    # Confidence intervals (95%)
    ax.fill_between(es.event_time, es.att - 1.96 * es.se, es.att + 1.96 * es.se,
                   alpha=0.15, color='gray')
    ax.plot(pre.event_time, pre.att, 'o-', color='#2166ac', markersize=4, label='Pre-treatment')
    ax.plot(post.event_time, post.att, 'o-', color='#d6604d', markersize=4, label='Post-treatment')

    ax.axhline(0, color='black', linewidth=0.8, linestyle='-')
    ax.axvline(-0.5, color='black', linewidth=1.5, linestyle='--', alpha=0.7, label='Treatment')

    # Annotate overall ATT
    if overall_att:
        ax.axhline(overall_att['att'], color='#d6604d', linewidth=1.2, linestyle=':',
                   alpha=0.7, label=f'Overall ATT = {overall_att["att"]:.4f} '
                   f'(t={overall_att["t_stat"]:.2f}{sig(overall_att["t_stat"])})')

    # Annotate TWFE comparison
    if twfe_result:
        ax.axhline(twfe_result['beta'], color='#756bb1', linewidth=1.2, linestyle=':',
                   alpha=0.7, label=f'TWFE β = {twfe_result["beta"]:.4f} '
                   f'(t={twfe_result["t_stat"]:.2f}{sig(twfe_result["t_stat"])})')

    # Pre-trend test annotation
    if pre_test:
        ax.text(0.02, 0.98,
                f'Pre-trend: χ²={pre_test["chi2"]:.1f}, df={pre_test["df"]}, p={pre_test["p_value"]:.3f}',
                transform=ax.transAxes, fontsize=17, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax.set_xlabel('Months relative to PSMA ratification', fontsize=17)
    ax.set_ylabel(f'ATT ({outcome_label})', fontsize=17)
    ax.set_title(f'Callaway-Sant\'Anna Event Study: PSMA → {outcome_label}',
                fontsize=18, fontweight='bold')
    ax.legend(loc='best', fontsize=17)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


def plot_group_att(att_df, outcome_label, save_path):
    """Plot group-specific overall ATTs (one bar per treatment cohort)."""
    if att_df.empty:
        return

    post = att_df[att_df.event_time >= 0].copy()
    if post.empty:
        return

    group_atts = []
    for g, sub in post.groupby('g'):
        w = sub['n_treat'].values.astype(float)
        if w.sum() == 0:
            continue
        att = np.average(sub['att'].values, weights=w)
        w_norm = w / w.sum()
        se = np.sqrt(np.sum(w_norm**2 * sub['se'].values**2))
        # Convert g (month index) to YYYYMM
        year = 2017 + g // 12
        month = 1 + g % 12
        group_atts.append({
            'g': g, 'yyyymm': year * 100 + month, 'att': att, 'se': se,
            'n_treat': int(w.sum()), 'label': f'{year}-{month:02d}',
        })

    if not group_atts:
        return

    gdf = pd.DataFrame(group_atts).sort_values('g')

    fig, ax = plt.subplots(figsize=(14, 6))

    colors = ['#d6604d' if att < 0 else '#4daf4a' for att in gdf.att]
    ax.bar(range(len(gdf)), gdf.att, yerr=1.96 * gdf.se, capsize=3,
           color=colors, edgecolor='black', linewidth=0.3, alpha=0.8)
    ax.axhline(0, color='black', linewidth=0.8)

    ax.set_xticks(range(len(gdf)))
    ax.set_xticklabels(gdf.label, rotation=45, ha='right', fontsize=17)
    ax.set_xlabel('PSMA adoption cohort', fontsize=17)
    ax.set_ylabel(f'Group ATT ({outcome_label})', fontsize=17)
    ax.set_title(f'Treatment Effect Heterogeneity by PSMA Adoption Cohort',
                fontsize=18, fontweight='bold')

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    pr(f"  Saved: {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def run_analysis(outcome, outcome_label, panel, max_pre=12, max_post=24):
    """Run full CS analysis for one outcome."""
    pr(f"\n{'='*70}")
    pr(f"OUTCOME: {outcome_label} ({outcome})")
    pr(f"{'='*70}")

    # Step 1: Compute all ATT(g,t)
    t0 = time()
    att_df = compute_all_att_gt(panel, outcome, max_pre=max_pre, max_post=max_post)
    pr(f"  Computed {len(att_df)} ATT(g,t) estimates in {time()-t0:.1f}s")
    pr(f"  Groups: {att_df['g'].nunique()}, time periods covered: {att_df['t'].nunique()}")

    # Step 2: Event study aggregation
    es_df = aggregate_event_study(att_df, max_pre=max_pre, max_post=max_post)
    pr(f"  Event study: {len(es_df)} event-time estimates")

    if not es_df.empty:
        pr(f"\n  {'e':>4} {'ATT':>10} {'SE':>10} {'t':>8} {'sig':>5} {'n_groups':>8}")
        pr(f"  {'-'*50}")
        for _, row in es_df.iterrows():
            e = int(row.event_time)
            pr(f"  {e:>4d} {row.att:>+10.5f} {row.se:>10.5f} "
               f"{row.t_stat:>+8.2f} {sig(row.t_stat):>5} {int(row.n_groups):>8}")

    # Step 3: Overall ATT
    overall = aggregate_overall(att_df)
    if overall:
        pr(f"\n  Overall ATT = {overall['att']:+.5f} (SE={overall['se']:.5f}, "
           f"t={overall['t_stat']:+.2f}{sig(overall['t_stat'])}, "
           f"n_gt={overall['n_gt']}, groups={overall['n_groups']})")

    # Step 4: Pre-trend test
    pre_test = pre_trend_test(es_df)
    if pre_test:
        pr(f"  Pre-trend test: χ²={pre_test['chi2']:.2f}, df={pre_test['df']}, "
           f"p={pre_test['p_value']:.4f} {'(PASS)' if pre_test['p_value'] > 0.05 else '(FAIL)'}")

    # Step 5: Standard TWFE comparison
    twfe = twfe_regression(panel, outcome)
    pr(f"\n  TWFE comparison: β={twfe['beta']:+.5f} (SE={twfe['se']:.5f}, "
       f"t={twfe['t_stat']:+.2f}{sig(twfe['t_stat'])}, n={twfe['n']:,}, G={twfe['G']})")

    # Step 6: CS vs TWFE comparison
    if overall:
        ratio = overall['att'] / twfe['beta'] if abs(twfe['beta']) > 1e-10 else float('inf')
        pr(f"\n  CS/TWFE ratio: {ratio:.2f}x "
           f"{'(CS larger — TWFE attenuated by negative weighting)' if abs(ratio) > 1.2 else '(similar — limited heterogeneity)'}")

    return {
        'att_df': att_df, 'event_study': es_df, 'overall': overall,
        'pre_test': pre_test, 'twfe': twfe,
    }


def main():
    t_start = time()
    os.makedirs(FIG_DIR, exist_ok=True)

    # Load data
    treatment = load_psma_treatment()
    panel = build_panel(treatment)

    # ── Run for multiple outcomes ─────────────────────────────────────────────
    outcomes = [
        ('sar_rate', 'SAR Dark Fishing Rate'),
        ('log_dark', 'log(Dark Detections)'),
        ('log_ais', 'log(AIS Fishing Hours)'),
    ]

    all_results = {}
    for outcome, label in outcomes:
        results = run_analysis(outcome, label, panel, max_pre=12, max_post=24)
        all_results[outcome] = results

        # Figures
        plot_event_study(
            results['event_study'], label, results['twfe'],
            results['overall'], results['pre_test'],
            os.path.join(FIG_DIR, f'psma_cs_event_study_{outcome}.png'),
        )
        plot_group_att(
            results['att_df'], label,
            os.path.join(FIG_DIR, f'psma_cs_group_att_{outcome}.png'),
        )

    # ── Save results ──────────────────────────────────────────────────────────
    summary_rows = []
    for outcome, label in outcomes:
        r = all_results[outcome]
        row = {'outcome': outcome, 'label': label}
        if r['overall']:
            row.update({
                'cs_att': r['overall']['att'],
                'cs_se': r['overall']['se'],
                'cs_t': r['overall']['t_stat'],
                'cs_n_gt': r['overall']['n_gt'],
                'cs_n_groups': r['overall']['n_groups'],
            })
        row.update({
            'twfe_beta': r['twfe']['beta'],
            'twfe_se': r['twfe']['se'],
            'twfe_t': r['twfe']['t_stat'],
            'twfe_n': r['twfe']['n'],
            'twfe_G': r['twfe']['G'],
        })
        if r['pre_test']:
            row.update({
                'pretest_chi2': r['pre_test']['chi2'],
                'pretest_df': r['pre_test']['df'],
                'pretest_p': r['pre_test']['p_value'],
            })
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    out_path = os.path.join(os.path.dirname(__file__), 'psma_cs_results.parquet')
    summary.to_parquet(out_path, index=False)
    pr(f"\nSaved summary: {out_path}")

    # Save event study details
    for outcome, label in outcomes:
        r = all_results[outcome]
        if not r['event_study'].empty:
            es_path = os.path.join(os.path.dirname(__file__),
                                    f'psma_cs_event_study_{outcome}.parquet')
            r['event_study'].to_parquet(es_path, index=False)

    # ── Final Summary ─────────────────────────────────────────────────────────
    pr(f"\n{'='*70}")
    pr("PSMA STAGGERED DiD — FINAL SUMMARY")
    pr(f"{'='*70}")
    pr(f"{'Outcome':<25} {'CS ATT':>10} {'CS t':>8} {'TWFE β':>10} {'TWFE t':>8} {'Pre-trend p':>12}")
    pr("-" * 75)
    for _, row in summary.iterrows():
        cs_att = row.get('cs_att', np.nan)
        cs_t = row.get('cs_t', np.nan)
        pre_p = row.get('pretest_p', np.nan)
        pr(f"{row['label']:<25} {cs_att:>+10.5f} {cs_t:>+8.2f}{sig(cs_t)} "
           f"{row['twfe_beta']:>+10.5f} {row['twfe_t']:>+8.2f}{sig(row['twfe_t'])} "
           f"{'':>2}{pre_p:>10.4f}")

    pr(f"\nTotal time: {time()-t_start:.0f}s")


if __name__ == '__main__':
    main()
