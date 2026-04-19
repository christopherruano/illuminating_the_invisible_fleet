"""
EUMOFA first-sale price validation of thesis price channel findings.

Mechanism: DFI (dark fishing) × IUU-target species → catch down, price up, revenue down.
Test: Per-country and pooled DD regressions on EU first-sale microdata.

Specification:
  ln(Price) ~ z_sar × IUU + species FE + month FE + year FE
  ln(Volume) ~ z_sar × IUU + species FE + month FE + year FE
"""

import numpy as np
import pandas as pd
from scipy import linalg
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Country → EEZ mapping ─────────────────────────────────────────────────
COUNTRY_EEZ = {
    'Belgium': 8367, 'Bulgaria': 8374, 'Cyprus': 8494,
    'Denmark': 8370, 'Estonia': 8372, 'Finland': 8382,
    'France': 8334, 'Germany': 8369, 'Greece': 8337,
    'Iceland': 8345, 'Ireland': 8338, 'Italy': 8339,
    'Latvia': 8371, 'Lithuania': 8373, 'Netherlands': 8368,
    'Norway': 8340, 'Poland': 8375, 'Portugal': 5688,
    'Spain': 5693, 'Sweden': 8381, 'United Kingdom': 8341,
}

# IUU-target species (broad classification for EU waters)
IUU_SPECIES = {
    'Cod', 'Hake', 'Mackerel', 'Squid', 'Swordfish', 'Tuna',
    'Sole', 'Shrimp', 'Herring', 'Anchovy', 'Sardine',
}


def classify_iuu(species_name):
    """Classify species as IUU-target based on common name keywords."""
    s = species_name.lower()
    for iuu in IUU_SPECIES:
        if iuu.lower() in s:
            return 1
    return 0


def robust_ols(y, X):
    """
    OLS via numpy lstsq (most robust).
    Returns (beta, se, t, p, n, k) or None on failure.
    """
    # Clean NaN/inf from both y and X
    mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y = y[mask]
    X = X[mask]

    n, k = X.shape
    if n <= k + 1:
        return None

    try:
        beta, residuals, rank, sv = np.linalg.lstsq(X, y, rcond=None)
    except np.linalg.LinAlgError:
        try:
            beta = np.linalg.pinv(X) @ y
        except Exception:
            return None

    resid = y - X @ beta
    dof = n - k
    if dof <= 0:
        return None

    s2 = np.sum(resid**2) / dof

    try:
        XtX_inv = np.linalg.pinv(X.T @ X)
    except Exception:
        return None

    se = np.sqrt(np.maximum(np.diag(XtX_inv) * s2, 0))
    with np.errstate(divide='ignore', invalid='ignore'):
        t_stat = np.where(se > 0, beta / se, 0)

    from scipy.stats import t as t_dist
    p_val = 2 * t_dist.sf(np.abs(t_stat), dof)

    return beta, se, t_stat, p_val, n, k


def make_design(df, dep_var, sar_col='z_sar_mean', lag=0):
    """
    Build design matrix for DD regression:
      dep_var ~ sar × iuu + species FE + month FE + year FE

    If lag > 0, uses lagged SAR (within country-species groups).
    Returns (y, X, var_names, df_used) or None.
    """
    d = df.copy()

    # Create dependent variable
    d['y'] = np.log(d[dep_var].clip(lower=1e-6))
    if not np.isfinite(d['y']).all():
        d = d[np.isfinite(d['y'])]

    if len(d) < 50:
        return None

    # Apply lag if needed
    if lag > 0:
        d = d.sort_values(['species', 'year', 'month'])
        d[f'{sar_col}_lag{lag}'] = d.groupby('species')[sar_col].shift(lag)
        d = d.dropna(subset=[f'{sar_col}_lag{lag}'])
        sar_var = f'{sar_col}_lag{lag}'
    else:
        sar_var = sar_col

    if len(d) < 50:
        return None

    # Build dummies via demeaning approach to avoid huge dummy matrix
    # Instead: manually construct FE-absorbed regression
    # Use within-group demeaning for species, then include month/year dummies

    # Species FE: demean within species
    species_codes = pd.Categorical(d['species']).codes
    n_species = len(np.unique(species_codes))

    if n_species > 80:
        # Too many species — use demeaning
        return _make_design_demeaned(d, dep_var='y', sar_var=sar_var)
    else:
        return _make_design_dummies(d, dep_var='y', sar_var=sar_var)


def _make_design_dummies(d, dep_var, sar_var):
    """Standard dummy approach for moderate-dimension cases."""
    # Drop species with fewer than 2 obs
    sp_counts = d.groupby('species').size()
    valid_sp = sp_counts[sp_counts >= 2].index
    d = d[d['species'].isin(valid_sp)].copy()
    if len(d) < 50:
        return None
    y = d[dep_var].values

    # Treatment variables
    sar = d[sar_var].values
    iuu = d['iuu'].values
    interaction = sar * iuu

    # Species dummies (drop first)
    species_cat = pd.Categorical(d['species'])
    sp_dummies = pd.get_dummies(species_cat, drop_first=True, dtype=float).values

    # Month dummies (drop first)
    month_cat = pd.Categorical(d['month'])
    mo_dummies = pd.get_dummies(month_cat, drop_first=True, dtype=float).values

    # Year dummies (drop first)
    year_cat = pd.Categorical(d['year'])
    yr_dummies = pd.get_dummies(year_cat, drop_first=True, dtype=float).values

    # Assemble: [intercept, sar, iuu, sar×iuu, species_FE, month_FE, year_FE]
    ones = np.ones((len(y), 1))
    X = np.column_stack([
        ones,
        sar.reshape(-1, 1),
        iuu.reshape(-1, 1),
        interaction.reshape(-1, 1),
        sp_dummies,
        mo_dummies,
        yr_dummies,
    ])

    var_names = ['const', 'z_sar', 'iuu', 'z_sar_x_iuu']
    # We only care about indices 0-3

    return y, X, var_names, d


def _make_design_demeaned(d, dep_var, sar_var):
    """
    Frisch-Waugh-Lovell: demean within species to absorb species FE,
    then include only month and year dummies.
    """
    # Drop species with fewer than 3 obs (can't demean meaningfully)
    sp_counts = d.groupby('species').size()
    valid_sp = sp_counts[sp_counts >= 3].index
    d = d[d['species'].isin(valid_sp)].copy()
    if len(d) < 50:
        return None

    species_codes = pd.Categorical(d['species']).codes
    n_sp = species_codes.max() + 1

    def group_demean(arr, codes, ng):
        sums = np.zeros(ng, dtype=np.float64)
        counts = np.zeros(ng, dtype=np.float64)
        np.add.at(sums, codes, arr)
        np.add.at(counts, codes, 1)
        counts[counts == 0] = 1
        return arr - sums[codes] / counts[codes]

    # Demean treatment variables within species
    y_dm = group_demean(d[dep_var].values.astype(float), species_codes, n_sp)
    sar_dm = group_demean(d[sar_var].values.astype(float), species_codes, n_sp)
    iuu_dm = group_demean(d['iuu'].values.astype(float), species_codes, n_sp)
    interact = d[sar_var].values.astype(float) * d['iuu'].values.astype(float)
    interact_dm = group_demean(interact, species_codes, n_sp)

    # Month and year dummies (also demeaned within species)
    mo_dum = pd.get_dummies(pd.Categorical(d['month']), drop_first=True, dtype=float).values
    mo_dm = np.column_stack([group_demean(mo_dum[:, j], species_codes, n_sp)
                             for j in range(mo_dum.shape[1])])

    yr_dum = pd.get_dummies(pd.Categorical(d['year']), drop_first=True, dtype=float).values
    yr_dm = np.column_stack([group_demean(yr_dum[:, j], species_codes, n_sp)
                             for j in range(yr_dum.shape[1])])

    X = np.column_stack([
        sar_dm.reshape(-1, 1),
        iuu_dm.reshape(-1, 1),
        interact_dm.reshape(-1, 1),
        mo_dm,
        yr_dm,
    ])

    var_names = ['z_sar', 'iuu', 'z_sar_x_iuu']

    return y_dm, X, var_names, d


def run_country_dd(eu, dfi, country, dep_var='price_eur_kg', lag=0):
    """Run DD regression for a single country."""
    eez_id = COUNTRY_EEZ.get(country)
    if eez_id is None:
        return None

    # Get country EUMOFA data
    cd = eu[eu['country'] == country].copy()
    if len(cd) < 30:
        return None

    # Classify IUU
    cd['iuu'] = cd['species'].apply(classify_iuu)

    # Get SAR for this EEZ
    sar = dfi[dfi['eez_id'] == eez_id][['year', 'month', 'z_sar_mean']].copy()
    if len(sar) == 0:
        return None

    # Merge
    merged = cd.merge(sar, on=['year', 'month'], how='inner')
    if len(merged) < 50:
        return None

    n_iuu = merged['iuu'].sum()
    n_non = (1 - merged['iuu']).sum()
    if n_iuu < 10 or n_non < 10:
        return None

    # Build design and run
    result = make_design(merged, dep_var, lag=lag)
    if result is None:
        return None

    y, X, var_names, df_used = result

    ols = robust_ols(y, X)
    if ols is None:
        return None

    beta, se, t_stat, p_val, n, k = ols

    # Find interaction coefficient
    if 'z_sar_x_iuu' in var_names:
        idx = var_names.index('z_sar_x_iuu')
    else:
        return None

    return {
        'country': country,
        'eez_id': eez_id,
        'dep_var': dep_var,
        'lag': lag,
        'beta_interaction': beta[idx],
        'se_interaction': se[idx],
        't_interaction': t_stat[idx],
        'p_interaction': p_val[idx],
        'beta_sar': beta[var_names.index('z_sar')] if 'z_sar' in var_names else np.nan,
        'n_obs': n,
        'n_species': merged['species'].nunique(),
        'n_iuu_obs': n_iuu,
        'n_months': merged.groupby(['year', 'month']).ngroups,
    }


def run_pooled_dd(eu, dfi, dep_var='price_eur_kg', lag=0):
    """
    Pooled DD across all EU countries.
    Absorb country×species FE via demeaning.
    """
    rows = []
    for country in eu['country'].unique():
        eez_id = COUNTRY_EEZ.get(country)
        if eez_id is None:
            continue
        cd = eu[eu['country'] == country].copy()
        cd['iuu'] = cd['species'].apply(classify_iuu)
        sar = dfi[dfi['eez_id'] == eez_id][['year', 'month', 'z_sar_mean']].copy()
        merged = cd.merge(sar, on=['year', 'month'], how='inner')
        merged['country_species'] = merged['country'] + '_' + merged['species']
        rows.append(merged)

    pool = pd.concat(rows, ignore_index=True)
    print(f"  Pooled: {len(pool)} obs, {pool['country'].nunique()} countries, "
          f"{pool['species'].nunique()} species")

    # Dependent variable
    pool['y'] = np.log(pool[dep_var].clip(lower=1e-6))
    pool = pool[np.isfinite(pool['y'])]

    if lag > 0:
        pool = pool.sort_values(['country_species', 'year', 'month'])
        pool['z_sar_lag'] = pool.groupby('country_species')['z_sar_mean'].shift(lag)
        pool = pool.dropna(subset=['z_sar_lag'])
        sar_var = 'z_sar_lag'
    else:
        sar_var = 'z_sar_mean'

    # Demean within country×species (absorbs country FE + species FE + interaction)
    cs_codes = pd.Categorical(pool['country_species']).codes
    n_groups = cs_codes.max() + 1
    print(f"  Country×Species groups: {n_groups}")

    def demean(arr, codes, n_groups):
        sums = np.zeros(n_groups)
        counts = np.zeros(n_groups)
        np.add.at(sums, codes, arr)
        np.add.at(counts, codes, 1)
        counts[counts == 0] = 1
        return arr - sums[codes] / counts[codes]

    y_dm = demean(pool['y'].values, cs_codes, n_groups)
    sar_dm = demean(pool[sar_var].values, cs_codes, n_groups)
    iuu_dm = demean(pool['iuu'].values, cs_codes, n_groups)
    interact = pool[sar_var].values * pool['iuu'].values
    interact_dm = demean(interact, cs_codes, n_groups)

    # Month dummies (demeaned)
    mo_dum = pd.get_dummies(pd.Categorical(pool['month']), drop_first=True, dtype=float).values
    mo_dm = np.column_stack([demean(mo_dum[:, j], cs_codes, n_groups) for j in range(mo_dum.shape[1])])

    # Year dummies (demeaned)
    yr_dum = pd.get_dummies(pd.Categorical(pool['year']), drop_first=True, dtype=float).values
    yr_dm = np.column_stack([demean(yr_dum[:, j], cs_codes, n_groups) for j in range(yr_dum.shape[1])])

    X = np.column_stack([sar_dm.reshape(-1, 1), iuu_dm.reshape(-1, 1),
                         interact_dm.reshape(-1, 1), mo_dm, yr_dm])

    ols = robust_ols(y_dm, X)
    if ols is None:
        print("  Pooled regression FAILED")
        return None

    beta, se, t_stat, p_val, n, k = ols
    # Interaction is index 2
    return {
        'beta_sar': beta[0], 'se_sar': se[0], 't_sar': t_stat[0], 'p_sar': p_val[0],
        'beta_iuu': beta[1], 'se_iuu': se[1], 't_iuu': t_stat[1], 'p_iuu': p_val[1],
        'beta_interact': beta[2], 'se_interact': se[2], 't_interact': t_stat[2], 'p_interact': p_val[2],
        'n_obs': n, 'n_groups': n_groups, 'dep_var': dep_var, 'lag': lag,
    }


# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Loading data...")
    eu = pd.read_parquet('prices/eumofa_firstsale_monthly.parquet')
    dfi = pd.read_parquet('dfi_v2_strong_eez_month.parquet')

    # ── Per-country DD: Price ──────────────────────────────────────────────
    print("\n═══ Per-country DD: ln(First-Sale Price) ~ SAR×IUU ═══")
    print(f"{'Country':<20} {'β(SAR×IUU)':>10} {'SE':>8} {'t':>8} {'p':>8} {'n':>6} {'sp':>4} {'IUU':>5}")
    print("─" * 80)

    price_results = []
    for country in sorted(COUNTRY_EEZ.keys()):
        r = run_country_dd(eu, dfi, country, dep_var='price_eur_kg', lag=0)
        if r is None:
            print(f"{country:<20} {'(skip)':>10}")
            continue
        price_results.append(r)
        sig = '***' if r['p_interaction'] < 0.001 else '**' if r['p_interaction'] < 0.01 else '*' if r['p_interaction'] < 0.05 else '†' if r['p_interaction'] < 0.10 else ''
        print(f"{country:<20} {r['beta_interaction']:>+10.4f} {r['se_interaction']:>8.4f} "
              f"{r['t_interaction']:>8.2f} {r['p_interaction']:>8.4f} {r['n_obs']:>6} "
              f"{r['n_species']:>4} {r['n_iuu_obs']:>5} {sig}")

    # ── Per-country DD: Volume ─────────────────────────────────────────────
    print("\n═══ Per-country DD: ln(Volume) ~ SAR×IUU ═══")
    print(f"{'Country':<20} {'β(SAR×IUU)':>10} {'SE':>8} {'t':>8} {'p':>8} {'n':>6}")
    print("─" * 80)

    vol_results = []
    for country in sorted(COUNTRY_EEZ.keys()):
        r = run_country_dd(eu, dfi, country, dep_var='total_volume', lag=0)
        if r is None:
            print(f"{country:<20} {'(skip)':>10}")
            continue
        vol_results.append(r)
        sig = '***' if r['p_interaction'] < 0.001 else '**' if r['p_interaction'] < 0.01 else '*' if r['p_interaction'] < 0.05 else '†' if r['p_interaction'] < 0.10 else ''
        print(f"{country:<20} {r['beta_interaction']:>+10.4f} {r['se_interaction']:>8.4f} "
              f"{r['t_interaction']:>8.2f} {r['p_interaction']:>8.4f} {r['n_obs']:>6} {sig}")

    # ── Lag-2 Price DD ─────────────────────────────────────────────────────
    print("\n═══ Per-country DD: ln(Price) ~ SAR(lag2)×IUU ═══")
    print(f"{'Country':<20} {'β(SAR×IUU)':>10} {'SE':>8} {'t':>8} {'p':>8} {'n':>6}")
    print("─" * 80)

    lag2_results = []
    for country in sorted(COUNTRY_EEZ.keys()):
        r = run_country_dd(eu, dfi, country, dep_var='price_eur_kg', lag=2)
        if r is None:
            print(f"{country:<20} {'(skip)':>10}")
            continue
        lag2_results.append(r)
        sig = '***' if r['p_interaction'] < 0.001 else '**' if r['p_interaction'] < 0.01 else '*' if r['p_interaction'] < 0.05 else '†' if r['p_interaction'] < 0.10 else ''
        print(f"{country:<20} {r['beta_interaction']:>+10.4f} {r['se_interaction']:>8.4f} "
              f"{r['t_interaction']:>8.2f} {r['p_interaction']:>8.4f} {r['n_obs']:>6} {sig}")

    # ── Pooled DD ──────────────────────────────────────────────────────────
    print("\n═══ Pooled DD (country×species FE absorbed) ═══")
    for dep, label in [('price_eur_kg', 'Price'), ('total_volume', 'Volume')]:
        for lag in [0, 2]:
            print(f"\n  {label}, lag={lag}:")
            r = run_pooled_dd(eu, dfi, dep_var=dep, lag=lag)
            if r:
                sig = '***' if r['p_interact'] < 0.001 else '**' if r['p_interact'] < 0.01 else '*' if r['p_interact'] < 0.05 else '†' if r['p_interact'] < 0.10 else ''
                print(f"  β(SAR×IUU) = {r['beta_interact']:+.4f}, "
                      f"SE = {r['se_interact']:.4f}, "
                      f"t = {r['t_interact']:.2f}, "
                      f"p = {r['p_interact']:.4f} {sig}")
                print(f"  β(SAR)     = {r['beta_sar']:+.4f}, t = {r['t_sar']:.2f}")
                print(f"  n = {r['n_obs']}, groups = {r['n_groups']}")

    # ── Save results ───────────────────────────────────────────────────────
    if price_results:
        pd.DataFrame(price_results).to_parquet('prices/eumofa_dd_price_results.parquet', index=False)
    if vol_results:
        pd.DataFrame(vol_results).to_parquet('prices/eumofa_dd_volume_results.parquet', index=False)
    if lag2_results:
        pd.DataFrame(lag2_results).to_parquet('prices/eumofa_dd_lag2_results.parquet', index=False)

    print("\n✓ Results saved to prices/eumofa_dd_*.parquet")
