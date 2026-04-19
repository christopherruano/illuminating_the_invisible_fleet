#!/usr/bin/env python3
"""
Peru Veda (Seasonal Closure) Difference-in-Differences Analysis.

Peru enforces seasonal fishing closures ("vedas") for anchovy, typically in
months 2-3 (Feb-Mar, first season) and 8-9 (Aug-Sep, second season). During
vedas, legal AIS fishing drops sharply as the domestic fleet complies, but
satellite-detected dark fishing rises offshore — evidence of an enforcement gap.

This script formalizes the veda effect as a proper DD regression:
  1. EEZ-level monthly DD: dark rate ~ veda + year FE + Newey-West SEs
  2. Cell-level DD with distance bands: dark ~ veda x offshore + cell/month FE
  3. Chile as geographic control: triple-diff veda x offshore x Peru
  4. Event study around veda start/end (daily data, 7-day bins)
  5. AIS compliance validation

Data:
  - dark_detections_eez_month.parquet  (EEZ-level monthly dark fishing)
  - dark_detections_eez_day.parquet    (daily dark fishing)
  - ais_eez_month.parquet              (monthly AIS fishing hours)
  - cell_indices_month/                (cell-level monthly, ~7k Peru cells)

EEZ IDs: Peru = 8432, Chile = 8465 (geographic control).
Veda months: {2, 3, 8, 9}.
"""
import os, sys, numpy as np, pandas as pd
from time import time
import warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')
OUT_DIR = os.path.dirname(__file__)
PERU_EEZ, CHILE_EEZ = 8432, 8465
VEDA_MONTHS = {2, 3, 8, 9}
CELL_COLS = ['eez_id','i_lat','i_lon','year','month','n_detect_dark_fishing',
             'n_scenes','distance_to_shore_km','shore_band','ais_fishing_hours','dfi_sar_z']

def pr(*a, **kw): print(*a, **kw, flush=True)
def sig(t): return '***' if abs(t)>3.29 else '**' if abs(t)>2.58 else '*' if abs(t)>1.96 else ''

# === DATA LOADING ===
def load_eez_monthly():
    pr("Loading EEZ-level monthly data...")
    dd = pd.read_parquet(os.path.join(ROOT, 'dark_detections_eez_month.parquet'))
    dd = dd[dd['eez_id'].isin([PERU_EEZ, CHILE_EEZ])].copy()
    dd['sar_dark_rate'] = dd['sar_detect_dark_fishing'] / dd['sar_coverage'].replace(0, np.nan)
    dd['veda'] = dd['month'].isin(VEDA_MONTHS).astype(int)
    dd['peru'] = (dd['eez_id'] == PERU_EEZ).astype(int)
    dd['yyyymm'] = dd['year'].astype(int) * 100 + dd['month'].astype(int)
    ais = pd.read_parquet(os.path.join(ROOT, 'ais_eez_month.parquet'))
    ais = ais[ais['eez_id'].isin([PERU_EEZ, CHILE_EEZ])].copy()
    ais['yyyymm'] = ais['year'].astype(int) * 100 + ais['month'].astype(int)
    panel = dd.merge(ais[['eez_id','yyyymm','ais_fishing_hours','ais_n_vessels']], on=['eez_id','yyyymm'], how='left')
    panel['log_ais'] = np.log1p(panel['ais_fishing_hours'].fillna(0))
    panel['log_dark'] = np.log1p(panel['total_dark_detections'].fillna(0))
    pr(f"  Peru: {(panel['peru']==1).sum()} months, Chile: {(panel['peru']==0).sum()} months")
    return panel

def load_daily():
    pr("Loading daily data for Peru...")
    dd = pd.read_parquet(os.path.join(ROOT, 'dark_detections_eez_day.parquet'))
    peru = dd[dd['eez_id'] == PERU_EEZ].copy()
    peru['date'] = pd.to_datetime(peru['date'])
    peru['veda'] = peru['month'].isin(VEDA_MONTHS).astype(int)
    peru['sar_dark_rate_daily'] = peru['sar_detect_dark_fishing'] / peru['sar_n_scenes'].replace(0, pd.NA).astype(float)
    pr(f"  {len(peru)} days, {peru['date'].min().date()} to {peru['date'].max().date()}")
    return peru

def load_cell_level():
    pr("Loading cell-level monthly data (Peru + Chile)...")
    t0 = time()
    ci_dir = os.path.join(ROOT, 'cell_indices_month')
    files = sorted([f for f in os.listdir(ci_dir) if f.endswith('.parquet')])
    pr(f"  {len(files)} monthly files to process")
    chunks = []
    for i, f in enumerate(files):
        df = pd.read_parquet(os.path.join(ci_dir, f), columns=CELL_COLS)
        df = df[df['eez_id'].isin([PERU_EEZ, CHILE_EEZ])].copy()
        chunks.append(df)
        if (i+1) % 24 == 0: pr(f"    Loaded {i+1}/{len(files)} files...")
    panel = pd.concat(chunks, ignore_index=True)
    panel['eez_id'] = panel['eez_id'].astype(int)
    panel['veda'] = panel['month'].isin(VEDA_MONTHS).astype(int)
    panel['peru'] = (panel['eez_id'] == PERU_EEZ).astype(int)
    panel['sar_dark_rate'] = panel['n_detect_dark_fishing'].fillna(0) / panel['n_scenes'].replace(0, np.nan)
    panel['offshore'] = (panel['distance_to_shore_km'] > 100).astype(int)
    panel['cell_id'] = panel['i_lat'].astype(str) + '|' + panel['i_lon'].astype(str)
    panel['yyyymm'] = panel['year'] * 100 + panel['month']
    cell_cov = panel.groupby('cell_id')['n_scenes'].apply(lambda s: (s>0).mean())
    good = cell_cov[cell_cov >= 0.25].index
    panel = panel[panel['cell_id'].isin(good)].copy()
    pr(f"  {len(panel):,} cell-months, {panel['cell_id'].nunique():,} cells "
       f"(Peru: {panel[panel['peru']==1]['cell_id'].nunique():,}, "
       f"Chile: {panel[panel['peru']==0]['cell_id'].nunique():,})")
    pr(f"  Loaded in {time()-t0:.1f}s")
    return panel

# === INFERENCE ===
def newey_west_ols(y, X, max_lag=None):
    n, k = X.shape
    if max_lag is None: max_lag = max(int(np.floor(4*(n/100)**(2/9))), 1)
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    S = np.zeros((k, k))
    for t_idx in range(n):
        xt = X[t_idx:t_idx+1].T
        S += (resid[t_idx]**2) * (xt @ xt.T)
    for lag in range(1, max_lag+1):
        bw = 1 - lag/(max_lag+1)
        gamma = np.zeros((k, k))
        for t_idx in range(lag, n):
            xt = X[t_idx:t_idx+1].T; xt_l = X[t_idx-lag:t_idx-lag+1].T
            gamma += resid[t_idx]*resid[t_idx-lag]*(xt @ xt_l.T)
        S += bw * (gamma + gamma.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V)); t_stat = beta / se
    from scipy.stats import t as td
    pv = 2*(1-td.cdf(np.abs(t_stat), df=n-k))
    return {'beta':beta,'se':se,'t_stat':t_stat,'p_value':pv,'n':n,'k':k,'r2':1-np.var(resid)/np.var(y),'resid':resid}

def cluster_robust_ols(y, X, cluster_ids):
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    uids = np.unique(cluster_ids); G = len(uids)
    meat = np.zeros((k, k))
    for cl in uids:
        mask = cluster_ids == cl; Xg = X[mask]; eg = resid[mask]
        score = Xg.T @ eg; meat += np.outer(score, score)
    scale = (G/(G-1))*((n-1)/(n-k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V)); t_stat = beta / se
    from scipy.stats import t as td
    pv = 2*(1-td.cdf(np.abs(t_stat), df=G-1))
    return {'beta':beta,'se':se,'t_stat':t_stat,'p_value':pv,'n':n,'k':k,'G':G,'r2':1-np.var(resid)/np.var(y),'resid':resid}

# === ANALYSIS 1: EEZ-LEVEL DD ===
def eez_level_dd(panel):
    pr("\n" + "="*70); pr("ANALYSIS 1: EEZ-LEVEL MONTHLY DD (Peru only)"); pr("="*70)
    peru = panel[panel['peru']==1].sort_values('yyyymm').copy()
    results = {}
    for outcome, label in [('sar_dark_rate','SAR Dark Rate (dark/coverage)'),
                           ('log_dark','log(Total Dark Detections)'),
                           ('log_ais','log(AIS Fishing Hours)'),
                           ('ais_fishing_hours','AIS Fishing Hours (level)')]:
        y_col = peru[outcome].values.astype(float); valid = np.isfinite(y_col)
        y = y_col[valid]; veda = peru['veda'].values[valid].astype(float)
        yv = peru['year'].values[valid]; years = sorted(np.unique(yv))
        yd = np.column_stack([(yv==yr).astype(float) for yr in years[1:]])
        X = np.column_stack([np.ones(len(y)), veda, yd])
        nw = newey_west_ols(y, X)
        bv,sv,tv,pv = nw['beta'][1],nw['se'][1],nw['t_stat'][1],nw['p_value'][1]
        pr(f"\n  {label}:")
        pr(f"    veda beta = {bv:+.6f}, SE = {sv:.6f}, t = {tv:+.3f}{sig(tv)}, p = {pv:.4f}")
        pr(f"    n = {nw['n']}, R2 = {nw['r2']:.4f}")
        vm = peru.loc[peru['veda']==1, outcome].mean()
        nvm = peru.loc[peru['veda']==0, outcome].mean()
        pr(f"    Veda mean = {vm:.4f}, Non-veda mean = {nvm:.4f}, Diff = {vm-nvm:+.4f}")
        results[outcome] = {'label':label,'beta_veda':bv,'se_veda':sv,'t_stat':tv,'p_value':pv,'n':nw['n'],'r2':nw['r2'],'veda_mean':vm,'nonveda_mean':nvm}
    # Peru vs Chile DD
    pr("\n  --- Peru vs Chile DD ---")
    both = panel.sort_values(['eez_id','yyyymm']).copy()
    for outcome, label in [('sar_dark_rate','SAR Dark Rate'),('log_ais','log(AIS Hours)')]:
        y_col = both[outcome].values.astype(float); valid = np.isfinite(y_col)
        y = y_col[valid]; veda = both['veda'].values[valid].astype(float)
        peru_d = both['peru'].values[valid].astype(float); inter = veda*peru_d
        yv = both['year'].values[valid]; years = sorted(np.unique(yv))
        yd = np.column_stack([(yv==yr).astype(float) for yr in years[1:]])
        X = np.column_stack([np.ones(len(y)), veda, peru_d, inter, yd])
        nw = newey_west_ols(y, X)
        pr(f"\n  Peru x Veda DD: {label}")
        pr(f"    veda:        beta = {nw['beta'][1]:+.6f}, t = {nw['t_stat'][1]:+.3f}{sig(nw['t_stat'][1])}")
        pr(f"    peru:        beta = {nw['beta'][2]:+.6f}, t = {nw['t_stat'][2]:+.3f}{sig(nw['t_stat'][2])}")
        pr(f"    veda x peru: beta = {nw['beta'][3]:+.6f}, t = {nw['t_stat'][3]:+.3f}{sig(nw['t_stat'][3])}")
        pr(f"    n = {nw['n']}, R2 = {nw['r2']:.4f}")
        results[f'{outcome}_dd'] = {'label':f'{label} (Peru x Veda DD)','beta_veda':nw['beta'][1],'beta_peru':nw['beta'][2],'beta_interaction':nw['beta'][3],'se_interaction':nw['se'][3],'t_interaction':nw['t_stat'][3],'p_interaction':nw['p_value'][3],'n':nw['n'],'r2':nw['r2']}
    return results

# === ANALYSIS 2: CELL-LEVEL DD ===
def _demean_fe(arrays, enc):
    for uid in np.unique(enc):
        mask = enc == uid
        for arr in arrays: arr[mask] -= np.nanmean(arr[mask])

def cell_level_dd(cell_panel):
    pr("\n" + "="*70); pr("ANALYSIS 2: CELL-LEVEL DD WITH DISTANCE BANDS (Peru)"); pr("="*70)
    pc = cell_panel[(cell_panel['peru']==1) & (cell_panel['n_scenes']>0)].copy()
    pr(f"  Cell-months with SAR coverage: {len(pc):,}, Unique cells: {pc['cell_id'].nunique():,}")
    results = {}
    # Main spec
    pr("\n  --- Main specification: veda x offshore (>100km) ---")
    df = pc.copy()
    y=df['sar_dark_rate'].values.astype(float); veda=df['veda'].values.astype(float)
    off=df['offshore'].values.astype(float); inter=veda*off
    ce=pd.Categorical(df['cell_id']).codes; ye=pd.Categorical(df['yyyymm']).codes
    # offshore is time-invariant per cell => absorbed by cell FE. Only demean y, veda, interaction.
    _demean_fe([y,veda,inter], ce); _demean_fe([y,veda,inter], ye)
    v = np.isfinite(y)&np.isfinite(veda)&np.isfinite(inter)
    X = np.column_stack([veda[v],inter[v]])
    cr = cluster_robust_ols(y[v], X, ce[v])
    for i,nm in enumerate(['veda (within)','veda x offshore']):
        pr(f"    {nm:20s}: beta = {cr['beta'][i]:+.6f}, SE = {cr['se'][i]:.6f}, t = {cr['t_stat'][i]:+.3f}{sig(cr['t_stat'][i])}")
    pr(f"    n = {cr['n']:,}, cells = {cr['G']:,}, R2 = {cr['r2']:.4f}")
    pr(f"    (offshore main effect absorbed by cell FE)")
    results['main_100km'] = {'threshold_km':100,'beta_veda':cr['beta'][0],'beta_offshore':np.nan,'beta_interaction':cr['beta'][1],'se_interaction':cr['se'][1],'t_interaction':cr['t_stat'][1],'p_interaction':cr['p_value'][1],'n':cr['n'],'G':cr['G'],'r2':cr['r2']}
    # Dose-response
    pr("\n  --- Distance dose-response ---")
    pr(f"  {'Threshold':>10} {'beta(veda x off)':>16} {'SE':>10} {'t':>8} {'sig':>5} {'n':>8} {'cells':>6}")
    pr(f"  {'-'*65}")
    for thresh in [50,100,150,200]:
        df = pc.copy(); df['off_t'] = (df['distance_to_shore_km']>thresh).astype(int)
        yt=df['sar_dark_rate'].values.astype(float); vt=df['veda'].values.astype(float)
        ot=df['off_t'].values.astype(float); it=vt*ot
        ce2=pd.Categorical(df['cell_id']).codes; ye2=pd.Categorical(df['yyyymm']).codes
        # offshore_t absorbed by cell FE (time-invariant)
        _demean_fe([yt,vt,it], ce2); _demean_fe([yt,vt,it], ye2)
        vv = np.isfinite(yt)&np.isfinite(it)
        Xt = np.column_stack([vt[vv],it[vv]])
        crt = cluster_robust_ols(yt[vv], Xt, ce2[vv])
        b,se,t = crt['beta'][1],crt['se'][1],crt['t_stat'][1]
        pr(f"  {thresh:>8d}km {b:>+16.6f} {se:>10.6f} {t:>+8.3f} {sig(t):>5} {crt['n']:>8,} {crt['G']:>6,}")
        results[f'dose_{thresh}km'] = {'threshold_km':thresh,'beta_interaction':b,'se_interaction':se,'t_interaction':t,'p_interaction':crt['p_value'][1],'n':crt['n'],'G':crt['G'],'r2':crt['r2']}
    # Unconditional means
    pr("\n  --- Unconditional means (sanity check) ---")
    grp = pc.groupby(['veda', pc['distance_to_shore_km']>100])['sar_dark_rate'].mean().unstack()
    grp.columns = ['coastal','offshore']
    pr(f"  Non-veda: coastal = {grp.loc[0,'coastal']:.6f}, offshore = {grp.loc[0,'offshore']:.6f}")
    pr(f"  Veda:     coastal = {grp.loc[1,'coastal']:.6f}, offshore = {grp.loc[1,'offshore']:.6f}")
    dd_raw = (grp.loc[1,'offshore']-grp.loc[1,'coastal'])-(grp.loc[0,'offshore']-grp.loc[0,'coastal'])
    pr(f"  Raw DD = {dd_raw:+.6f}")
    return results

# === ANALYSIS 3: TRIPLE-DIFF ===
def triple_diff(cell_panel):
    pr("\n" + "="*70); pr("ANALYSIS 3: TRIPLE-DIFF (Peru vs Chile)"); pr("="*70)
    df = cell_panel[cell_panel['n_scenes']>0].copy()
    pr(f"  Cell-months with SAR: {len(df):,} (Peru: {(df['peru']==1).sum():,}, Chile: {(df['peru']==0).sum():,})")
    y=df['sar_dark_rate'].values.astype(float); veda=df['veda'].values.astype(float)
    off=df['offshore'].values.astype(float); peru_d=df['peru'].values.astype(float)
    v_o=veda*off; v_p=veda*peru_d; o_p=off*peru_d; v_o_p=veda*off*peru_d
    ce=pd.Categorical(df['cell_id']).codes; ye=pd.Categorical(df['yyyymm']).codes
    # After cell FE: offshore, peru, offshore x peru are time-invariant => absorbed
    # Only time-varying regressors survive: veda, veda x offshore, veda x peru, veda x offshore x peru
    arrs = [y,veda,v_o,v_p,v_o_p]
    _demean_fe(arrs, ce); _demean_fe(arrs, ye)
    valid = np.ones(len(y), dtype=bool)
    for a in arrs: valid &= np.isfinite(a)
    X = np.column_stack([veda[valid],v_o[valid],v_p[valid],v_o_p[valid]])
    cr = cluster_robust_ols(y[valid], X, ce[valid])
    names = ['veda','veda x offshore','veda x peru','veda x offshore x peru']
    pr(f"  n = {cr['n']:,}, cells = {cr['G']:,}, R2 = {cr['r2']:.4f}")
    pr(f"\n  {'Variable':25s} {'beta':>12} {'SE':>10} {'t':>8} {'sig':>5}")
    pr(f"  {'-'*62}")
    for i,nm in enumerate(names):
        pr(f"  {nm:25s} {cr['beta'][i]:>+12.6f} {cr['se'][i]:>10.6f} {cr['t_stat'][i]:>+8.3f} {sig(cr['t_stat'][i]):>5}")
    result = {'beta_triple':cr['beta'][3],'se_triple':cr['se'][3],'t_triple':cr['t_stat'][3],'p_triple':cr['p_value'][3],'n':cr['n'],'G':cr['G'],'r2':cr['r2']}
    for i,nm in enumerate(names):
        sn = nm.replace(' x ','_x_').replace(' ','_')
        result[f'beta_{sn}']=cr['beta'][i]; result[f'se_{sn}']=cr['se'][i]; result[f't_{sn}']=cr['t_stat'][i]
    return result

# === ANALYSIS 4: EVENT STUDY (DAILY) ===
def event_study_daily(daily):
    pr("\n" + "="*70); pr("ANALYSIS 4: EVENT STUDY AROUND VEDA BOUNDARIES (Daily)"); pr("="*70)
    veda_starts = []
    for yr in range(2017, 2026):
        veda_starts.append(pd.Timestamp(yr,2,1)); veda_starts.append(pd.Timestamp(yr,8,1))
    all_rel = []
    for vs in veda_starts:
        sub = daily[(daily['date']>=vs-pd.Timedelta(days=42))&(daily['date']<vs+pd.Timedelta(days=70))].copy()
        if len(sub)==0: continue
        sub['days_relative'] = (sub['date']-vs).dt.days
        sub['veda_start'] = vs; sub['veda_season'] = 'first' if vs.month==2 else 'second'
        all_rel.append(sub)
    rel = pd.concat(all_rel, ignore_index=True)
    pr(f"  {len(rel)} daily observations around {len(veda_starts)} veda starts")
    rel['bin_7d'] = (rel['days_relative']//7)*7
    bs = rel.groupby('bin_7d').agg(mean_dark=('total_dark_detections','mean'),std_dark=('total_dark_detections','std'),n_days=('total_dark_detections','count'),mean_sar_dark=('sar_detect_dark_fishing','mean')).reset_index()
    bs['se_dark'] = bs['std_dark']/np.sqrt(bs['n_days'])
    pr(f"\n  {'Bin':>6} {'Mean Dark':>10} {'SE':>8} {'n':>5} {'SAR Dark':>10}")
    pr(f"  {'-'*45}")
    for _,row in bs.iterrows():
        marker = ' <<< VEDA' if 0<=row['bin_7d']<63 else ''
        pr(f"  {int(row['bin_7d']):>+6d} {row['mean_dark']:>10.1f} {row['se_dark']:>8.2f} {int(row['n_days']):>5d} {row['mean_sar_dark']:>10.1f}{marker}")
    pre_w = rel[(rel['days_relative']>=-7)&(rel['days_relative']<0)]
    post_w = rel[(rel['days_relative']>=0)&(rel['days_relative']<7)]
    disc_t=disc_p=np.nan
    if len(pre_w)>0 and len(post_w)>0:
        from scipy.stats import ttest_ind
        disc_t,disc_p = ttest_ind(post_w['total_dark_detections'].values, pre_w['total_dark_detections'].values, equal_var=False)
        pr(f"\n  Discontinuity at veda start:")
        pr(f"    Pre-week mean = {pre_w['total_dark_detections'].mean():.2f}, Post-week mean = {post_w['total_dark_detections'].mean():.2f}")
        pr(f"    Welch t = {disc_t:+.3f}, p = {disc_p:.4f}{sig(disc_t)}")
    pr("\n  --- By veda season ---")
    for season in ['first','second']:
        sub = rel[rel['veda_season']==season]
        pre_s = sub[(sub['days_relative']>=-7)&(sub['days_relative']<0)]
        post_s = sub[(sub['days_relative']>=0)&(sub['days_relative']<7)]
        if len(pre_s)>0 and len(post_s)>0:
            pr(f"  {season.capitalize()} veda: Pre={pre_s['total_dark_detections'].mean():.2f}, Post={post_s['total_dark_detections'].mean():.2f}, Change={post_s['total_dark_detections'].mean()-pre_s['total_dark_detections'].mean():+.2f}")
    narrow = rel[(rel['days_relative']>=-21)&(rel['days_relative']<21)].copy()
    narrow['post_start'] = (narrow['days_relative']>=0).astype(float)
    y = narrow['total_dark_detections'].values.astype(float)
    X = np.column_stack([np.ones(len(y)), narrow['post_start'].values])
    yv = narrow['veda_start'].dt.year.values; years = sorted(np.unique(yv))
    for yr in years[1:]: X = np.column_stack([X, (yv==yr).astype(float)])
    X = np.column_stack([X, (narrow['veda_season']=='second').values.astype(float)])
    nw = newey_west_ols(y, X)
    pr(f"\n  Regression (+/-21 day window): dark ~ post_veda + year FE + season FE")
    pr(f"    post_veda: beta = {nw['beta'][1]:+.3f}, SE = {nw['se'][1]:.3f}, t = {nw['t_stat'][1]:+.3f}{sig(nw['t_stat'][1])}, p = {nw['p_value'][1]:.4f}")
    return {'bin_stats':bs,'discontinuity_t':disc_t,'discontinuity_p':disc_p,'regression_beta':nw['beta'][1],'regression_se':nw['se'][1],'regression_t':nw['t_stat'][1],'regression_p':nw['p_value'][1]}

# === ANALYSIS 5: AIS COMPLIANCE ===
def ais_compliance(panel):
    pr("\n" + "="*70); pr("ANALYSIS 5: AIS COMPLIANCE VALIDATION"); pr("="*70)
    peru = panel[panel['peru']==1].copy()
    monthly = peru.groupby('veda').agg(ais_hours_mean=('ais_fishing_hours','mean'),ais_hours_std=('ais_fishing_hours','std'),ais_vessels_mean=('ais_n_vessels','mean'),sar_dark_mean=('sar_detect_dark_fishing','mean'),sar_dark_std=('sar_detect_dark_fishing','std'),total_dark_mean=('total_dark_detections','mean'),sar_rate_mean=('sar_dark_rate','mean'),n_months=('sar_dark_rate','count')).round(2)
    pr("\n  Monthly means by veda status:"); pr(monthly.to_string())
    ais_pct = (monthly.loc[1,'ais_hours_mean']/monthly.loc[0,'ais_hours_mean']-1)*100
    dark_pct = (monthly.loc[1,'sar_dark_mean']/monthly.loc[0,'sar_dark_mean']-1)*100
    total_dark_pct = (monthly.loc[1,'total_dark_mean']/monthly.loc[0,'total_dark_mean']-1)*100
    rate_pct = (monthly.loc[1,'sar_rate_mean']/monthly.loc[0,'sar_rate_mean']-1)*100
    pr(f"\n  Veda vs non-veda changes:")
    pr(f"    AIS fishing hours:   {ais_pct:+.1f}%"); pr(f"    SAR dark detections: {dark_pct:+.1f}%")
    pr(f"    Total dark detect:   {total_dark_pct:+.1f}%"); pr(f"    SAR dark rate:       {rate_pct:+.1f}%")
    from scipy.stats import ttest_ind
    t_ais,p_ais = ttest_ind(peru.loc[peru['veda']==1,'ais_fishing_hours'].dropna(), peru.loc[peru['veda']==0,'ais_fishing_hours'].dropna(), equal_var=False)
    t_dark,p_dark = ttest_ind(peru.loc[peru['veda']==1,'sar_detect_dark_fishing'].dropna(), peru.loc[peru['veda']==0,'sar_detect_dark_fishing'].dropna(), equal_var=False)
    pr(f"\n  t-tests:"); pr(f"    AIS hours:   t = {t_ais:+.3f}, p = {p_ais:.4f}{sig(t_ais)}")
    pr(f"    SAR dark:    t = {t_dark:+.3f}, p = {p_dark:.4f}{sig(t_dark)}")
    if ais_pct < 0 and (dark_pct > 0 or rate_pct > 0):
        pr(f"\n  ENFORCEMENT GAP CONFIRMED: AIS drops {ais_pct:.0f}% while dark fishing {'rises' if dark_pct > 0 else 'rate rises'}")
    pr("\n  Year-by-year veda effects:")
    pr(f"  {'Year':>6} {'AIS(veda)':>12} {'AIS(non)':>12} {'AIS%':>8} {'Dark(veda)':>12} {'Dark(non)':>12} {'Dark%':>8}")
    pr(f"  {'-'*75}")
    yby = []
    for yr in sorted(peru['year'].unique()):
        yd = peru[peru['year']==yr]; v=yd[yd['veda']==1]; nv=yd[yd['veda']==0]
        if len(v)>0 and len(nv)>0:
            av=v['ais_fishing_hours'].mean(); anv=nv['ais_fishing_hours'].mean()
            dv=v['sar_detect_dark_fishing'].mean(); dnv=nv['sar_detect_dark_fishing'].mean()
            ap=(av/anv-1)*100 if anv>0 else np.nan; dp=(dv/dnv-1)*100 if dnv>0 else np.nan
            pr(f"  {yr:>6d} {av:>12.0f} {anv:>12.0f} {ap:>+8.0f}% {dv:>12.0f} {dnv:>12.0f} {dp:>+8.0f}%")
            yby.append({'year':yr,'ais_veda':av,'ais_nonveda':anv,'ais_pct':ap,'dark_veda':dv,'dark_nonveda':dnv,'dark_pct':dp})
    return {'ais_pct_change':ais_pct,'dark_pct_change':dark_pct,'rate_pct_change':rate_pct,'t_ais':t_ais,'p_ais':p_ais,'t_dark':t_dark,'p_dark':p_dark,'year_by_year':pd.DataFrame(yby)}

# === FIGURES ===
def plot_eez_timeseries(panel, save_path):
    peru = panel[panel['peru']==1].sort_values('yyyymm').copy()
    peru['date'] = pd.to_datetime(peru['month_start'])
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax, col, color, label in [(axes[0],'sar_dark_rate','#d62728','SAR dark rate'),(axes[1],'ais_fishing_hours','#1f77b4','AIS fishing hours'),(axes[2],'total_dark_detections','#2ca02c','Total dark detections')]:
        ax.plot(peru['date'], peru[col], 'o-', color=color, markersize=3, linewidth=1, label=label)
        for _,row in peru[peru['veda']==1].iterrows():
            ax.axvspan(row['date'], row['date']+pd.Timedelta(days=28), alpha=0.15, color='orange', zorder=0)
        ax.set_ylabel(label, fontsize=17); ax.legend(loc='upper right', fontsize=17)
    axes[0].set_title('Peru Veda: Dark Fishing vs AIS Compliance', fontsize=18, fontweight='bold')
    axes[0].text(0.02, 0.92, 'Orange bands = veda months (Feb-Mar, Aug-Sep)', transform=axes[0].transAxes, fontsize=17, color='darkorange')
    axes[2].set_xlabel('Date', fontsize=17)
    fig.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close(fig); pr(f"  Saved: {save_path}")

def plot_event_study_daily(es, save_path):
    bs = es['bin_stats'].sort_values('bin_7d')
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['#2166ac' if b<0 else '#d6604d' if b<63 else '#4daf4a' for b in bs['bin_7d']]
    ax.bar(bs['bin_7d'], bs['mean_dark'], width=6, color=colors, edgecolor='black', linewidth=0.3, alpha=0.8)
    ax.errorbar(bs['bin_7d'], bs['mean_dark'], yerr=1.96*bs['se_dark'], fmt='none', color='black', capsize=2, linewidth=0.8)
    ax.axvline(0, color='black', linewidth=2, linestyle='--', label='Veda start')
    ax.axvline(59, color='black', linewidth=1.5, linestyle=':', alpha=0.7, label='~Veda end')
    if not np.isnan(es.get('discontinuity_t',np.nan)):
        ax.text(0.98, 0.98, f'Discontinuity: t={es["discontinuity_t"]:+.2f}, p={es["discontinuity_p"]:.3f}', transform=ax.transAxes, fontsize=17, va='top', ha='right', bbox=dict(boxstyle='round',facecolor='wheat',alpha=0.5))
    ax.set_xlabel('Days relative to veda start', fontsize=17); ax.set_ylabel('Mean dark detections per day', fontsize=17)
    ax.set_title('Event Study: Dark Fishing Around Peru Veda Start', fontsize=18, fontweight='bold')
    ax.legend(loc='upper left', fontsize=17)
    fig.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close(fig); pr(f"  Saved: {save_path}")

def plot_distance_dose_response(cr, save_path):
    thresholds = [50,100,150,200]
    betas = [cr[f'dose_{t}km']['beta_interaction'] for t in thresholds]
    ses = [cr[f'dose_{t}km']['se_interaction'] for t in thresholds]
    ts = [cr[f'dose_{t}km']['t_interaction'] for t in thresholds]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#d6604d' if abs(t)>1.96 else '#999999' for t in ts]
    ax.bar(range(len(thresholds)), betas, yerr=[1.96*s for s in ses], capsize=5, color=colors, edgecolor='black', linewidth=0.5, alpha=0.8)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(range(len(thresholds))); ax.set_xticklabels([f'>{t}km' for t in thresholds])
    ax.set_xlabel('Offshore threshold', fontsize=17); ax.set_ylabel('beta (veda x offshore)', fontsize=17)
    ax.set_title('Distance Dose-Response: Veda Effect on Dark Fishing', fontsize=18, fontweight='bold')
    for i,(b,t) in enumerate(zip(betas,ts)):
        ax.text(i, b+0.0003 if b>0 else b-0.0003, f't={t:.2f}{sig(t)}', ha='center', fontsize=17, fontweight='bold')
    fig.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close(fig); pr(f"  Saved: {save_path}")

def plot_compliance_divergence(comp, panel, save_path):
    peru = panel[panel['peru']==1].sort_values('yyyymm').copy()
    peru['date'] = pd.to_datetime(peru['month_start'])
    ais_base = peru.loc[peru['veda']==0,'ais_fishing_hours'].mean()
    dark_base = peru.loc[peru['veda']==0,'sar_dark_rate'].mean()
    peru['ais_norm'] = peru['ais_fishing_hours']/ais_base
    peru['dark_norm'] = peru['sar_dark_rate']/dark_base
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(peru['date'], peru['ais_norm'], 'o-', color='#1f77b4', markersize=3, linewidth=1, label='AIS fishing hours (normalized)')
    ax.plot(peru['date'], peru['dark_norm'], 's-', color='#d62728', markersize=3, linewidth=1, label='SAR dark rate (normalized)')
    for _,row in peru[peru['veda']==1].iterrows():
        ax.axvspan(row['date'], row['date']+pd.Timedelta(days=28), alpha=0.12, color='orange', zorder=0)
    ax.axhline(1.0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_ylabel('Normalized to non-veda mean (=1.0)', fontsize=17); ax.set_xlabel('Date', fontsize=17)
    ax.set_title('Peru Veda: AIS Compliance vs Dark Fishing Divergence', fontsize=18, fontweight='bold')
    ax.legend(loc='upper right', fontsize=17)
    ax.text(0.02, 0.02, f'Veda effect: AIS {comp["ais_pct_change"]:+.0f}%, Dark rate {comp["rate_pct_change"]:+.0f}%\nEnforcement gap = {comp["rate_pct_change"]-comp["ais_pct_change"]:+.0f}pp divergence', transform=ax.transAxes, fontsize=17, va='bottom', bbox=dict(boxstyle='round',facecolor='lightyellow',alpha=0.7))
    fig.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches='tight'); plt.close(fig); pr(f"  Saved: {save_path}")

# === MAIN ===
def main():
    t_start = time(); os.makedirs(FIG_DIR, exist_ok=True)
    eez_panel = load_eez_monthly(); daily = load_daily(); cell_panel = load_cell_level()
    eez_results = eez_level_dd(eez_panel)
    cell_results = cell_level_dd(cell_panel)
    triple_results = triple_diff(cell_panel)
    es_results = event_study_daily(daily)
    compliance = ais_compliance(eez_panel)
    pr("\n" + "="*70); pr("GENERATING FIGURES"); pr("="*70)
    plot_eez_timeseries(eez_panel, os.path.join(FIG_DIR, 'peru_veda_timeseries.png'))
    plot_event_study_daily(es_results, os.path.join(FIG_DIR, 'peru_veda_event_study.png'))
    plot_distance_dose_response(cell_results, os.path.join(FIG_DIR, 'peru_veda_dose_response.png'))
    plot_compliance_divergence(compliance, eez_panel, os.path.join(FIG_DIR, 'peru_veda_compliance_divergence.png'))
    pr("\n" + "="*70); pr("SAVING RESULTS"); pr("="*70)
    summary_rows = []
    for key, val in eez_results.items():
        if 'beta_veda' in val and 'beta_interaction' not in val:
            summary_rows.append({'analysis':'eez_dd','spec':key,'label':val['label'],'beta':val['beta_veda'],'se':val['se_veda'],'t':val['t_stat'],'p':val['p_value'],'n':val['n'],'r2':val.get('r2',np.nan)})
        if 'beta_interaction' in val:
            summary_rows.append({'analysis':'eez_dd_interaction','spec':key,'label':val['label'],'beta':val['beta_interaction'],'se':val['se_interaction'],'t':val['t_interaction'],'p':val['p_interaction'],'n':val['n'],'r2':val.get('r2',np.nan)})
    for key, val in cell_results.items():
        summary_rows.append({'analysis':'cell_dd','spec':key,'label':f'veda x offshore ({val["threshold_km"]}km)','beta':val['beta_interaction'],'se':val['se_interaction'],'t':val['t_interaction'],'p':val['p_interaction'],'n':val['n'],'r2':val['r2'],'G':val['G']})
    summary_rows.append({'analysis':'triple_diff','spec':'veda_x_offshore_x_peru','label':'veda x offshore x peru (100km)','beta':triple_results['beta_triple'],'se':triple_results['se_triple'],'t':triple_results['t_triple'],'p':triple_results['p_triple'],'n':triple_results['n'],'r2':triple_results['r2'],'G':triple_results['G']})
    summary_rows.append({'analysis':'event_study_daily','spec':'post_veda_start','label':'Dark detect ~ post_veda (+/-21 day)','beta':es_results['regression_beta'],'se':es_results['regression_se'],'t':es_results['regression_t'],'p':es_results['regression_p'],'n':np.nan,'r2':np.nan})
    summary = pd.DataFrame(summary_rows)
    summary.to_parquet(os.path.join(OUT_DIR, 'peru_veda_dd_results.parquet'), index=False)
    pr(f"  Saved: peru_veda_dd_results.parquet")
    es_results['bin_stats'].to_parquet(os.path.join(OUT_DIR, 'peru_veda_event_study_bins.parquet'), index=False)
    pr(f"  Saved: peru_veda_event_study_bins.parquet")
    compliance['year_by_year'].to_parquet(os.path.join(OUT_DIR, 'peru_veda_compliance_yby.parquet'), index=False)
    pr(f"  Saved: peru_veda_compliance_yby.parquet")
    pr("\n" + "="*70); pr("PERU VEDA DD -- FINAL SUMMARY"); pr("="*70)
    pr(f"\n{'Analysis':<30} {'Spec':<30} {'beta':>10} {'t':>8} {'sig':>5}")
    pr("-"*85)
    for _,row in summary.iterrows():
        pr(f"{row['analysis']:<30} {row['spec']:<30} {row['beta']:>+10.6f} {row['t']:>+8.3f} {sig(row['t']):>5}")
    pr(f"\nAIS compliance: {compliance['ais_pct_change']:+.1f}% during veda (t={compliance['t_ais']:+.2f}{sig(compliance['t_ais'])})")
    pr(f"Dark fishing rate: {compliance['rate_pct_change']:+.1f}% during veda (t={compliance['t_dark']:+.2f}{sig(compliance['t_dark'])})")
    pr(f"\nTotal time: {time()-t_start:.0f}s")

if __name__ == '__main__':
    main()
