#!/usr/bin/env python3
"""
Map of displacement effect by EEZ, colored by per-EEZ lag-2 coefficient.
Uses V2 DFI + AIS at EEZ-month level.
"""
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

def ym_lag(ym, lag):
    yr, mo = ym // 100, ym % 100
    mo -= lag
    while mo <= 0:
        yr -= 1
        mo += 12
    return yr * 100 + mo

# ── Load and merge ──────────────────────────────────────────
dfi = pd.read_parquet('dfi_v2_eez_month.parquet')
dfi['eez_id'] = dfi['eez_id'].astype(int)
ais = pd.read_parquet('ais_eez_month.parquet')
ais['eez_id'] = ais['eez_id'].astype(int)
ais['yyyymm'] = ais['yyyymm'].astype(int)

panel = dfi.merge(ais[['eez_id','yyyymm','ais_fishing_hours']],
                  on=['eez_id','yyyymm'], how='inner')
panel = panel.sort_values(['eez_id','yyyymm'])

# Z-score within EEZ (deseasonalized)
results = []
for eez, grp in panel.groupby('eez_id'):
    grp = grp.sort_values('yyyymm').copy()
    if len(grp) < 24:
        continue

    # Z-score AIS
    h = grp['ais_fishing_hours'].values.astype(float)
    mu, sd = np.nanmean(h), np.nanstd(h, ddof=1)
    if sd < 1e-10:
        continue
    ais_z = (h - mu) / sd
    # Deseasonalize
    mo = grp['month'].values
    for m in range(1, 13):
        mask = mo == m
        if mask.sum() > 0:
            ais_z[mask] -= np.nanmean(ais_z[mask])

    # DFI v2 surge at p50
    dfi_vals = grp['dfi_v2_mean'].values.astype(float)
    fin = np.isfinite(dfi_vals)
    if fin.sum() < 12:
        continue
    thresh = np.nanpercentile(dfi_vals[fin], 50)
    surge = (dfi_vals > thresh).astype(float)
    surge[~fin] = np.nan

    # Lag-2 regression: delta_ais_z(t) ~ surge(t-2) + delta_ais_z(t-1)
    d_ais = np.diff(ais_z)
    T = len(d_ais)
    y_list, xs_list, xa_list = [], [], []
    for t in range(2, T):
        yi = d_ais[t]
        si = surge[t - 1]  # surge at t-2 relative to diff indexing (diff shifts by 1)
        # Actually: d_ais[t] = ais_z[t+1] - ais_z[t], surge at month t-2
        # surge index t maps to yyyymm[t]. We want surge 2 months before yyyymm[t+1].
        # Simpler: use yyyymm alignment
        pass

    # Direct yyyymm alignment approach
    yms = grp['yyyymm'].values.astype(int)
    ais_z_dict = dict(zip(yms, ais_z))
    surge_dict = dict(zip(yms, surge))

    y_list, xs_list, xa_list = [], [], []
    for i in range(len(yms)):
        ym = yms[i]
        # delta AIS = ais_z(t) - ais_z(t-1)
        ym_prev = ym_lag(ym, 1)
        ym_lag2 = ym_lag(ym, 1)
        ym_prev2 = ym_lag(ym, 1)

        if ym_prev not in ais_z_dict or ym_lag2 not in surge_dict:
            continue
        yi = ais_z_dict[ym] - ais_z_dict[ym_prev]
        si = surge_dict[ym_lag2]
        # AR(1) control: previous delta
        ym_pp = ym_lag(ym_prev, 1)
        if ym_pp not in ais_z_dict:
            continue
        xa = ais_z_dict[ym_prev] - ais_z_dict[ym_pp]
        if np.isfinite(yi) and np.isfinite(si) and np.isfinite(xa):
            y_list.append(yi)
            xs_list.append(si)
            xa_list.append(xa)

    if len(y_list) < 12:
        continue

    ya = np.array(y_list)
    xsa = np.array(xs_list)
    xaa = np.array(xa_list)
    # Demean
    ya -= ya.mean()
    xsa -= xsa.mean()
    xaa -= xaa.mean()
    X = np.column_stack([xsa, xaa, np.ones(len(ya))])
    try:
        beta = np.linalg.lstsq(X, ya, rcond=None)[0]
        resid = ya - X @ beta
        s2 = (resid @ resid) / (len(ya) - 3)
        cov = s2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(cov[0, 0])
        t_stat = beta[0] / se
    except:
        continue

    results.append({
        'eez_id': int(eez),
        'beta': beta[0],
        't_stat': t_stat,
        'se': se,
        'n': len(ya),
        'sig': abs(t_stat) > 1.645,
    })

res = pd.DataFrame(results)
print(f"EEZs with results: {len(res)}")
print(f"Significant (p<0.10): {res['sig'].sum()}")
print(f"Sig negative: {(res['sig'] & (res['beta'] < 0)).sum()}")
print(f"Sig positive: {(res['sig'] & (res['beta'] > 0)).sum()}")
print(f"Beta range: [{res['beta'].min():.4f}, {res['beta'].max():.4f}]")

# ── Map ─────────────────────────────────────────────────────
eez_geo = gpd.read_file('eezs/eez_v12.gpkg')
eez_geo = eez_geo.rename(columns={'MRGID': 'eez_id'})
eez_geo['eez_id'] = eez_geo['eez_id'].astype(int)

# Merge coefficients
eez_map = eez_geo.merge(res, on='eez_id', how='left')

# Classify
eez_map['category'] = 'no_data'
has_data = eez_map['beta'].notna()
is_sig = has_data & (eez_map['t_stat'].abs() > 1.645)
eez_map.loc[has_data & ~is_sig, 'category'] = 'not_sig'
eez_map.loc[is_sig, 'category'] = 'sig'

fig, ax = plt.subplots(1, 1, figsize=(22, 11),
                        subplot_kw={'projection': None})
fig.patch.set_facecolor('#0a1128')
ax.set_facecolor('#0a1128')

# Diverging colormap centered at 0
vmax = max(abs(res['beta'].quantile(0.02)), abs(res['beta'].quantile(0.98)))
norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
cmap = plt.cm.RdBu_r  # red = positive (attraction), blue = negative (displacement)

# Plot no-data EEZs
no_data = eez_map[eez_map['category'] == 'no_data']
if len(no_data):
    no_data.plot(ax=ax, color='#1a1a2e', edgecolor='#333', linewidth=0.2)

# All EEZs with data — colored by beta
has_data_map = eez_map[eez_map['beta'].notna()].copy()
if len(has_data_map):
    has_data_map.plot(ax=ax, column='beta', cmap=cmap, norm=norm,
                      edgecolor='#555', linewidth=0.3, legend=False)

# Re-plot significant ones with white border to highlight
sig_eezs = eez_map[is_sig].copy()
not_sig = eez_map[has_data & ~is_sig]
if len(sig_eezs):
    sig_eezs.plot(ax=ax, column='beta', cmap=cmap, norm=norm,
                  edgecolor='white', linewidth=0.6, legend=False)

# Colorbar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, shrink=0.5, aspect=30, pad=0.02)
cbar.set_label('Displacement coefficient (lag-1 surge -> delta AIS-z)',
               color='white', fontsize=31)
cbar.ax.tick_params(colors='white')

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#1a1a2e', edgecolor='#555', label=f'No data'),
    Patch(facecolor='#3d3d5c', edgecolor='#555',
          label=f'Not significant (n={len(not_sig)})'),
    Patch(facecolor='#4a90d9', edgecolor='white',
          label=f'Sig. displacement (n={(sig_eezs["beta"]<0).sum()})'),
    Patch(facecolor='#d94a4a', edgecolor='white',
          label=f'Sig. attraction (n={(sig_eezs["beta"]>0).sum()})'),
]
leg = ax.legend(handles=legend_elements, loc='lower left', fontsize=28,
                facecolor='#0a1128', edgecolor='#555', labelcolor='white')

ax.set_xlim(-180, 180)
ax.set_ylim(-90, 90)
ax.set_axis_off()
ax.set_title('Displacement Effect by EEZ (V2 DFI, lag-1 coefficient)',
             color='white', fontsize=38, fontweight='bold', pad=10)

plt.tight_layout()
out = 'figures/displacement_map_v2.png'
fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='#0a1128')
print(f"Saved: {out}")
plt.close()
