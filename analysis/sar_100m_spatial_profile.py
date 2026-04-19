#!/usr/bin/env python3
"""
Spatial profile of >=100m dark fishing vessels.

Questions:
  1. Where do they concentrate geographically? (hotspot regions)
  2. How far from shore? (domestic vs distant-water)
  3. How close to EEZ boundaries? (incursion pattern)
  4. How does this compare to matched (AIS) vessels of similar size?
"""
import os
import sys
import numpy as np
import pandas as pd
from time import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def pr(*a, **kw): print(*a, **kw, flush=True)


def load_detections():
    """Load all SAR detections with EEZ + distance joins."""
    t0 = time()
    det_dir = os.path.join(ROOT, 'radar', 'detections')
    files = sorted([f for f in os.listdir(det_dir) if f.endswith('.csv') and '(1)' not in f])
    pr(f"Loading {len(files)} SAR files...")

    eez_lk = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_eez_lookup.parquet'),
                              columns=['cell_ll_lat', 'cell_ll_lon', 'eez_id', 'eez_name', 'iso_sov'])
    dist = pd.read_parquet(os.path.join(ROOT, 'eezs', 'cell_distance_to_shore.parquet'))

    parts = []
    for fi, f in enumerate(files):
        yyyymm = f.split('_')[-1].replace('.csv', '')
        if len(yyyymm) != 6:
            continue
        df = pd.read_csv(os.path.join(det_dir, f),
                         usecols=['lat', 'lon', 'length_m', 'matching_score',
                                  'mmsi', 'fishing_score'])
        df['yyyymm'] = int(yyyymm)
        df['year'] = int(yyyymm[:4])
        parts.append(df)
        if (fi + 1) % 30 == 0:
            pr(f"  {fi+1}/{len(files)} ({time()-t0:.0f}s)")

    all_det = pd.concat(parts, ignore_index=True)
    all_det['cell_ll_lat'] = np.floor(all_det['lat'] * 10) / 10
    all_det['cell_ll_lon'] = np.floor(all_det['lon'] * 10) / 10
    all_det = all_det.merge(eez_lk, on=['cell_ll_lat', 'cell_ll_lon'], how='left')
    all_det = all_det.merge(dist, on=['cell_ll_lat', 'cell_ll_lon'], how='left')

    all_det['matched'] = (all_det['matching_score'].notna() &
                          (all_det['matching_score'] >= 0.01) &
                          all_det['mmsi'].notna())
    all_det['fishing'] = (all_det['fishing_score'].notna() &
                          (all_det['fishing_score'] >= 0.5))
    all_det['dark_fishing'] = ~all_det['matched'] & all_det['fishing']

    pr(f"  Total: {len(all_det):,} ({time()-t0:.0f}s)")
    return all_det, eez_lk


def main():
    all_det, eez_lk = load_detections()

    # Focus on EEZ detections with distance data
    in_eez = all_det[all_det['eez_id'].notna() & all_det['distance_to_shore_km'].notna()].copy()

    # Define groups
    dark_100 = in_eez[in_eez['dark_fishing'] & (in_eez['length_m'] >= 100)]
    dark_sub100 = in_eez[in_eez['dark_fishing'] & (in_eez['length_m'] < 100)]
    matched_100 = in_eez[in_eez['matched'] & (in_eez['length_m'] >= 100)]

    pr(f"\n{'='*70}")
    pr(f"SAMPLE SIZES")
    pr(f"{'='*70}")
    pr(f"  Dark >=100m:    {len(dark_100):,}")
    pr(f"  Dark <100m:     {len(dark_sub100):,}")
    pr(f"  Matched >=100m: {len(matched_100):,}")

    # ============================================================
    # 1. DISTANCE FROM SHORE
    # ============================================================
    pr(f"\n{'='*70}")
    pr(f"1. DISTANCE FROM SHORE (km)")
    pr(f"{'='*70}")

    for label, grp in [('Dark >=100m', dark_100),
                        ('Dark <100m', dark_sub100),
                        ('Matched >=100m', matched_100)]:
        d = grp['distance_to_shore_km']
        pr(f"  {label:>18}: mean={d.mean():.0f}  median={d.median():.0f}  "
           f"p25={d.quantile(.25):.0f}  p75={d.quantile(.75):.0f}  p90={d.quantile(.90):.0f}")

    # Shore band distribution
    pr(f"\n  Shore band distribution:")
    bands = [(0, 50, '0-50km'), (50, 100, '50-100km'), (100, 200, '100-200km'),
             (200, 500, '200-500km'), (500, 99999, '500km+')]
    pr(f"  {'Band':<12} {'Dark >=100m':>14} {'Dark <100m':>14} {'Matched >=100m':>16}")
    for lo, hi, label in bands:
        d100 = ((dark_100['distance_to_shore_km'] >= lo) & (dark_100['distance_to_shore_km'] < hi)).mean()
        dsub = ((dark_sub100['distance_to_shore_km'] >= lo) & (dark_sub100['distance_to_shore_km'] < hi)).mean()
        m100 = ((matched_100['distance_to_shore_km'] >= lo) & (matched_100['distance_to_shore_km'] < hi)).mean()
        pr(f"  {label:<12} {d100:>13.1%} {dsub:>13.1%} {m100:>15.1%}")

    # ============================================================
    # 2. TOP EEZs BY CONCENTRATION
    # ============================================================
    pr(f"\n{'='*70}")
    pr(f"2. TOP EEZs — DARK >=100m DETECTIONS")
    pr(f"{'='*70}")

    eez_counts = (dark_100.groupby(['eez_id', 'eez_name', 'iso_sov'])
                  .agg(n_dark_100=('lat', 'count'),
                       mean_dist_km=('distance_to_shore_km', 'mean'),
                       median_dist_km=('distance_to_shore_km', 'median'),
                       mean_length=('length_m', 'mean'))
                  .reset_index()
                  .sort_values('n_dark_100', ascending=False))

    # Also get matched >=100m counts per EEZ for comparison
    matched_counts = (matched_100.groupby('eez_id')
                      .agg(n_matched_100=('lat', 'count'))
                      .reset_index())
    eez_counts = eez_counts.merge(matched_counts, on='eez_id', how='left')
    eez_counts['n_matched_100'] = eez_counts['n_matched_100'].fillna(0).astype(int)
    eez_counts['dark_share'] = eez_counts['n_dark_100'] / (eez_counts['n_dark_100'] + eez_counts['n_matched_100'])

    pr(f"\n  {'EEZ':<35} {'ISO':>4} {'N dark':>7} {'N match':>8} {'Dark%':>6} "
       f"{'Mean dist':>10} {'Med dist':>9} {'Mean len':>9}")
    pr(f"  {'-'*95}")
    for _, r in eez_counts.head(25).iterrows():
        name = str(r['eez_name'])[:33]
        pr(f"  {name:<35} {str(r['iso_sov'])[:3]:>4} {int(r['n_dark_100']):>7} "
           f"{int(r['n_matched_100']):>8} {r['dark_share']:>5.0%} "
           f"{r['mean_dist_km']:>9.0f} {r['median_dist_km']:>8.0f} {r['mean_length']:>8.0f}m")

    # ============================================================
    # 3. REGIONAL BREAKDOWN
    # ============================================================
    pr(f"\n{'='*70}")
    pr(f"3. REGIONAL BREAKDOWN")
    pr(f"{'='*70}")

    # Assign regions by lat/lon
    def assign_region(row):
        lat, lon = row['lat'], row['lon']
        if -10 < lat < 30 and 95 < lon < 145:
            return 'South China Sea / SE Asia'
        elif 25 < lat < 55 and 120 < lon < 180:
            return 'NE Asia (Japan/Korea/Russia)'
        elif -60 < lat < 5 and -90 < lon < -55:
            return 'South America (Pacific+Atlantic)'
        elif -5 < lat < 35 and -25 < lon < 20:
            return 'West Africa'
        elif 50 < lat < 75 and -10 < lon < 45:
            return 'N Europe / Barents'
        elif -50 < lat < -25 and 15 < lon < 55:
            return 'SW Indian Ocean'
        elif lat < -50:
            return 'Southern Ocean'
        else:
            return 'Other'

    dark_100_reg = dark_100.copy()
    dark_100_reg['region'] = dark_100_reg.apply(assign_region, axis=1)
    dark_sub_reg = dark_sub100.copy()
    dark_sub_reg['region'] = dark_sub_reg.apply(assign_region, axis=1)

    reg_d100 = dark_100_reg.groupby('region').agg(
        n=('lat', 'count'),
        mean_dist=('distance_to_shore_km', 'mean'),
        mean_len=('length_m', 'mean'),
    ).reset_index().sort_values('n', ascending=False)
    reg_d100['pct'] = reg_d100['n'] / reg_d100['n'].sum()

    reg_dsub = dark_sub_reg.groupby('region').agg(n_sub=('lat', 'count')).reset_index()
    reg_d100 = reg_d100.merge(reg_dsub, on='region', how='left')
    reg_d100['ratio_vs_sub'] = reg_d100['n'] / reg_d100['n_sub']

    pr(f"\n  {'Region':<32} {'N >=100m':>9} {'%':>6} {'Mean dist':>10} {'Mean len':>9} "
       f"{'N <100m':>9} {'100m/sub ratio':>14}")
    pr(f"  {'-'*95}")
    for _, r in reg_d100.iterrows():
        pr(f"  {r['region']:<32} {int(r['n']):>9} {r['pct']:>5.1%} {r['mean_dist']:>9.0f} "
           f"{r['mean_len']:>8.0f}m {int(r['n_sub']):>9} {r['ratio_vs_sub']:>13.4f}")

    # ============================================================
    # 4. DARK >=100m vs MATCHED >=100m: DISTANCE COMPARISON
    # ============================================================
    pr(f"\n{'='*70}")
    pr(f"4. DARK vs MATCHED (both >=100m): DISTANCE FROM SHORE")
    pr(f"{'='*70}")

    # Per-EEZ comparison: are dark 100m+ boats further offshore than matched 100m+ boats?
    dark_eez_dist = (dark_100.groupby('eez_id')
                     .agg(dark_mean_dist=('distance_to_shore_km', 'mean'),
                          dark_median_dist=('distance_to_shore_km', 'median'),
                          n_dark=('lat', 'count'))
                     .reset_index())
    match_eez_dist = (matched_100.groupby('eez_id')
                      .agg(match_mean_dist=('distance_to_shore_km', 'mean'),
                           match_median_dist=('distance_to_shore_km', 'median'),
                           n_match=('lat', 'count'))
                      .reset_index())

    comp = dark_eez_dist.merge(match_eez_dist, on='eez_id', how='inner')
    comp = comp[(comp['n_dark'] >= 10) & (comp['n_match'] >= 10)]
    comp['dist_diff'] = comp['dark_mean_dist'] - comp['match_mean_dist']
    comp = comp.merge(eez_lk[['eez_id', 'eez_name', 'iso_sov']].drop_duplicates('eez_id'),
                      on='eez_id', how='left')

    pr(f"\n  EEZs with >=10 dark AND >=10 matched (both >=100m): {len(comp)}")
    pr(f"  Dark further offshore than matched: {(comp['dist_diff'] > 0).sum()}/{len(comp)} "
       f"({(comp['dist_diff'] > 0).mean():.0%})")
    pr(f"  Mean difference: {comp['dist_diff'].mean():+.0f} km")
    pr(f"  Median difference: {comp['dist_diff'].median():+.0f} km")

    pr(f"\n  {'EEZ':<35} {'Dark dist':>10} {'Match dist':>11} {'Diff':>8} {'N dark':>7} {'N match':>8}")
    pr(f"  {'-'*85}")
    for _, r in comp.sort_values('dist_diff', ascending=False).head(15).iterrows():
        name = str(r['eez_name'])[:33]
        pr(f"  {name:<35} {r['dark_mean_dist']:>9.0f} {r['match_mean_dist']:>10.0f} "
           f"{r['dist_diff']:>+7.0f} {int(r['n_dark']):>7} {int(r['n_match']):>8}")

    # ============================================================
    # 5. KNOWN DWF HOTSPOT CHECK
    # ============================================================
    pr(f"\n{'='*70}")
    pr(f"5. KNOWN DISTANT-WATER FLEET HOTSPOTS")
    pr(f"{'='*70}")

    # Known DWF hotspot EEZs from the Chinese interference chapter
    dwf_eezs = {
        8466: 'Argentina (Patagonian shelf)',
        8432: 'Peru',
        8465: 'Chile',
        8472: 'Guinea',
        8484: 'Vietnam',
        8322: 'Philippines',
        8492: 'Indonesia',
        8487: 'Japan',
        8486: 'China',
    }

    pr(f"\n  {'EEZ':<30} {'Dark >=100m':>12} {'Dark <100m':>12} {'Ratio':>8} {'Mean dist':>10}")
    pr(f"  {'-'*75}")
    for eid, ename in dwf_eezs.items():
        n100 = len(dark_100[dark_100['eez_id'] == eid])
        nsub = len(dark_sub100[dark_sub100['eez_id'] == eid])
        ratio = n100 / nsub if nsub > 0 else np.inf
        mdist = dark_100[dark_100['eez_id'] == eid]['distance_to_shore_km'].mean()
        mdist_str = f"{mdist:.0f}" if np.isfinite(mdist) else '--'
        pr(f"  {ename:<30} {n100:>12} {nsub:>12} {ratio:>7.3f} {mdist_str:>10}")

    # ============================================================
    # 6. LATITUDE DISTRIBUTION (proxy for tropical vs temperate)
    # ============================================================
    pr(f"\n{'='*70}")
    pr(f"6. LATITUDE DISTRIBUTION")
    pr(f"{'='*70}")

    lat_bins = [(-90, -45, 'Sub-Antarctic'), (-45, -20, 'S Temperate'),
                (-20, 0, 'S Tropics'), (0, 20, 'N Tropics'),
                (20, 45, 'N Temperate'), (45, 90, 'N High-lat')]
    pr(f"\n  {'Band':<16} {'Dark >=100m':>14} {'Dark <100m':>14} {'Matched >=100m':>16}")
    for lo, hi, label in lat_bins:
        d100_pct = ((dark_100['lat'] >= lo) & (dark_100['lat'] < hi)).mean()
        dsub_pct = ((dark_sub100['lat'] >= lo) & (dark_sub100['lat'] < hi)).mean()
        m100_pct = ((matched_100['lat'] >= lo) & (matched_100['lat'] < hi)).mean()
        pr(f"  {label:<16} {d100_pct:>13.1%} {dsub_pct:>13.1%} {m100_pct:>15.1%}")

    # ============================================================
    # 7. SAVE RESULTS
    # ============================================================
    out_path = os.path.join(ROOT, 'analysis', 'output', 'sar_100m_spatial_profile.parquet')
    eez_counts.to_parquet(out_path, index=False)
    pr(f"\nSaved: {out_path}")

    # Also save the detection-level data for mapping
    dark_100_out = dark_100[['lat', 'lon', 'length_m', 'distance_to_shore_km',
                              'eez_id', 'eez_name', 'iso_sov', 'yyyymm', 'year']].copy()
    det_path = os.path.join(ROOT, 'analysis', 'output', 'sar_dark_100m_detections.parquet')
    dark_100_out.to_parquet(det_path, index=False)
    pr(f"Saved: {det_path} ({len(dark_100_out):,} detections)")


if __name__ == '__main__':
    main()
