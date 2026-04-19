#!/usr/bin/env python3
"""
Decompose fisherman welfare loss into extraction vs. displacement channels.

Framework:
  Total fisherman loss = (A) Revenue loss from extraction
                       + (B) Revenue loss from displacement
                       + (C) Non-revenue displacement costs (fuel, time)
                       - (D) Price offset from scarcity

  Items A+B = β₃(revenue) from price channel regression ≈ $3.96B/yr
  Item C = additional cost not captured by the regression
  Item D = β₃(price) × baseline revenue (partial offset to producers)

  The mediation analysis separates A from B.

Approach:
  Piece 1 — Mediation analysis (Baron-Kenny):
    Step 1: Total effect:  log(catch) ~ DFI×DWF + FE           [β₃ = total]
    Step 2: First stage:   log(AIS)   ~ DFI×DWF + FE           [α = DFI→displacement]
    Step 3: Mediation:     log(catch) ~ DFI×DWF + log(AIS) + FE [β₃' = direct/extraction]
    Mediation fraction = (β₃ - β₃') / β₃  →  share of catch loss explained by displacement

  Piece 3 — Back-of-envelope welfare decomposition:
    Uses mediation fraction to split the $3.96B revenue loss headline,
    plus estimates non-revenue displacement costs (fuel, transit time).

Inputs:
  - prices/sau_dfi_species_panel.parquet (68K rows: EEZ × species × year, 2017-2019)
  - ais_flag_global.parquet (26K rows: EEZ × flag × year, 2017-2024)
  - dfi_v2_eez_month.parquet (30K rows: EEZ × month)
  - dark_detections_eez_month.parquet (for raw detection counts)
  - prices/eez_revenue_impact_v2.parquet (166 EEZs: headline revenue impacts)

Outputs:
  - analysis/output/decomposition_mediation.parquet
  - analysis/output/decomposition_welfare.parquet
  - analysis/output/decomposition_summary.txt

References:
  Baron & Kenny (1986) for mediation framework.
  Hicks & Schnier (2008), Smith & Wilen (2003) for spatial fishing models.
"""

import numpy as np
import pandas as pd
import os
import sys
from time import time

ROOT = "/Users/chrisruano/Research/Thesis_redux"
OUT = os.path.join(ROOT, "analysis", "output")
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, ROOT)

def pr(*a, **kw):
    print(*a, **kw, flush=True)

def sig(t):
    return '***' if abs(t) > 3.29 else '**' if abs(t) > 2.58 else '*' if abs(t) > 1.96 else ''


# ── OLS with EEZ-clustered SE ──────────────────────────────────────────
def ols_cluster(y, X, clusters):
    """OLS with Cameron-Miller cluster-robust SE."""
    valid = np.all(np.isfinite(np.column_stack([y, X])), axis=1) & np.isfinite(clusters)
    yv, Xv, cv = y[valid], X[valid], clusters[valid]
    n, k = Xv.shape
    if n < k + 2:
        return None
    beta = np.linalg.lstsq(Xv, yv, rcond=None)[0]
    e = yv - Xv @ beta
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    uids = np.unique(cv)
    G = len(uids)
    meat = np.zeros((k, k))
    for g in uids:
        mask = cv == g
        score = Xv[mask].T @ e[mask]
        meat += np.outer(score, score)
    scale = (G / (G - 1)) * ((n - 1) / (n - k))
    V = scale * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    sse = e @ e
    sst = np.sum((yv - yv.mean())**2)
    return {'beta': beta, 'se': se, 't': t, 'n': n, 'k': k, 'G': G,
            'r2': 1 - sse / sst if sst > 0 else 0}


def demean_fe(arrays, eez, yr, n_iter=5):
    """Iterative demeaning for EEZ + year fixed effects."""
    out = [a.copy().astype(float) for a in arrays]
    for _ in range(n_iter):
        for eid in np.unique(eez):
            m = eez == eid
            for a in out:
                a[m] -= a[m].mean()
        for yv in np.unique(yr):
            m = yr == yv
            for a in out:
                a[m] -= a[m].mean()
    return out


# ═══════════════════════════════════════════════════════════════════════
# PART 1: MEDIATION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════
def build_mediation_panel():
    """Merge SAU species panel with AIS hours at EEZ-year level."""
    pr("Loading SAU panel...")
    sau = pd.read_parquet(os.path.join(ROOT, 'prices', 'sau_dfi_species_panel.parquet'))
    pr(f"  SAU: {sau.shape}, {sau['MRGID'].nunique()} EEZs")

    # Build AIS hours at EEZ-year from flag data
    pr("Loading AIS flag data...")
    ais = pd.read_parquet(os.path.join(ROOT, 'ais_flag_global.parquet'))
    ais_eez_yr = ais.groupby(['eez_id', 'year']).agg(
        ais_hours=('fishing_hours', 'sum'),
        ais_vessels=('n_vessels', 'sum'),
    ).reset_index()
    ais_eez_yr['log_ais_hours'] = np.log1p(ais_eez_yr['ais_hours'])
    ais_eez_yr['log_ais_vessels'] = np.log1p(ais_eez_yr['ais_vessels'])
    pr(f"  AIS EEZ-year: {ais_eez_yr.shape}, {ais_eez_yr['eez_id'].nunique()} EEZs")

    # Build V2 DFI annual from EEZ-month panel
    pr("Loading V2 DFI panel...")
    from index_redux.price_channel import build_v2_annual
    v2_ann = build_v2_annual()

    # Merge SAU + AIS + V2
    panel = sau.merge(
        ais_eez_yr, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
        how='left'
    )
    panel = panel.merge(
        v2_ann, left_on=['MRGID', 'year'], right_on=['eez_id', 'year'],
        how='left', suffixes=('', '_v2')
    )

    has_ais = panel['ais_hours'].notna().sum()
    has_dfi = panel['dfi_v2_mean'].notna().sum()
    pr(f"  Merged panel: {panel.shape}")
    pr(f"  With AIS: {has_ais:,} ({100*has_ais/len(panel):.1f}%)")
    pr(f"  With DFI: {has_dfi:,} ({100*has_dfi/len(panel):.1f}%)")
    pr(f"  EEZs with both: {panel.dropna(subset=['ais_hours','dfi_v2_mean'])['MRGID'].nunique()}")

    return panel


def run_mediation_regression(panel, dark_col, mediator_col, outcome_col, label=''):
    """
    Baron-Kenny mediation: does displacement (mediator) absorb the DFI effect on catch?

    Step 1 (c):  Y ~ DWF + Dark + DWF×Dark + FE               → total effect β₃
    Step 2 (a):  M ~ DWF + Dark + DWF×Dark + FE               → first stage α₃
    Step 3 (b):  Y ~ DWF + Dark + DWF×Dark + M + DWF×M + FE   → direct effect β₃'

    Mediation fraction = (β₃ - β₃') / β₃
    """
    df = panel.dropna(subset=[outcome_col, dark_col, mediator_col,
                               'is_iuu_target', 'MRGID']).copy()
    if len(df) < 100:
        return None

    dwf = df['is_iuu_target'].astype(float).values
    dark = df[dark_col].values.astype(float)
    mediator = df[mediator_col].values.astype(float)
    y = df[outcome_col].values.astype(float)
    eez = df['MRGID'].values.astype(float)
    yr = df['year'].values.astype(float)
    interaction_td = dwf * dark
    interaction_tm = dwf * mediator

    # ── Step 1: Total effect (c path) ──
    y1, dwf1, dark1, int1 = demean_fe(
        [y.copy(), dwf.copy(), dark.copy(), interaction_td.copy()], eez, yr
    )
    X1 = np.column_stack([dwf1, dark1, int1])
    r1 = ols_cluster(y1, X1, eez)

    # ── Step 2: First stage (a path) — DFI → mediator ──
    m2, dwf2, dark2, int2 = demean_fe(
        [mediator.copy(), dwf.copy(), dark.copy(), interaction_td.copy()], eez, yr
    )
    X2 = np.column_stack([dwf2, dark2, int2])
    r2 = ols_cluster(m2, X2, eez)

    # ── Step 3: Mediation (b path) — Y ~ DFI + mediator ──
    y3, dwf3, dark3, int_td3, med3, int_tm3 = demean_fe(
        [y.copy(), dwf.copy(), dark.copy(), interaction_td.copy(),
         mediator.copy(), interaction_tm.copy()], eez, yr
    )
    X3 = np.column_stack([dwf3, dark3, int_td3, med3, int_tm3])
    r3 = ols_cluster(y3, X3, eez)

    if r1 is None or r2 is None or r3 is None:
        return None

    total_beta = r1['beta'][2]  # β₃ from step 1 (interaction)
    direct_beta = r3['beta'][2]  # β₃' from step 3 (controlling for mediator)
    first_stage_beta = r2['beta'][2]  # α₃ from step 2
    mediator_beta = r3['beta'][3]  # γ (mediator coefficient in step 3)

    # Mediation fraction: how much of β₃ is absorbed by the mediator
    if abs(total_beta) > 1e-10:
        mediation_frac = (total_beta - direct_beta) / total_beta
    else:
        mediation_frac = np.nan

    # Sobel test for indirect effect significance
    indirect = first_stage_beta * mediator_beta
    sobel_se = np.sqrt(
        first_stage_beta**2 * r3['se'][3]**2 +
        mediator_beta**2 * r2['se'][2]**2
    )
    sobel_t = indirect / sobel_se if sobel_se > 1e-10 else np.nan

    return {
        'label': label,
        'n': r1['n'], 'G': r1['G'],
        # Total effect (c path)
        'total_beta': total_beta, 'total_se': r1['se'][2], 'total_t': r1['t'][2],
        # First stage (a path: DFI → mediator)
        'first_stage_beta': first_stage_beta, 'first_stage_se': r2['se'][2],
        'first_stage_t': r2['t'][2],
        # Direct effect (c' path, controlling for mediator)
        'direct_beta': direct_beta, 'direct_se': r3['se'][2], 'direct_t': r3['t'][2],
        # Mediator effect (b path)
        'mediator_beta': mediator_beta, 'mediator_se': r3['se'][3],
        'mediator_t': r3['t'][3],
        # DWF × mediator interaction
        'dwf_med_beta': r3['beta'][4], 'dwf_med_t': r3['t'][4],
        # Mediation fraction and Sobel
        'mediation_frac': mediation_frac,
        'indirect_effect': indirect, 'sobel_t': sobel_t,
    }


def run_all_mediation(panel):
    """Run mediation analysis across specifications."""
    pr("\n" + "=" * 70)
    pr("PIECE 1: MEDIATION ANALYSIS — Baron-Kenny Decomposition")
    pr("=" * 70)
    pr("""
    Question: Of the catch decline caused by dark fishing (β₃ = -2.014),
    how much is mediated through displacement (legal fleet retreating)
    vs. direct extraction (stock depletion lowering CPUE)?

    If mediation fraction ≈ 0: extraction dominates (fishermen stay but catch less)
    If mediation fraction ≈ 1: displacement dominates (fishermen leave)
    """)

    dark_cols = [
        ('dfi_v2_mean', 'V2 DFI'),
        ('log_sar_dark_v2', 'V2 log(SAR)'),
    ]
    mediator_cols = [
        ('log_ais_hours', 'log(AIS hours)'),
        ('log_ais_vessels', 'log(AIS vessels)'),
    ]
    outcome_cols = [
        ('log_catch', 'Catch'),
        ('log_price', 'Price'),
        ('log_revenue', 'Revenue'),
    ]

    results = []
    for dark_col, dark_label in dark_cols:
        for med_col, med_label in mediator_cols:
            for out_col, out_label in outcome_cols:
                label = f"{dark_label} | M={med_label} | Y={out_label}"
                r = run_mediation_regression(
                    panel, dark_col, med_col, out_col, label=label
                )
                if r:
                    results.append(r)

    # Print results
    pr(f"\n{'Label':<55} {'Total β₃':>9} {'Direct β₃':>10} {'Med %':>7} {'Sobel t':>8}")
    pr("-" * 95)
    for r in results:
        pr(f"{r['label']:<55} {r['total_beta']:>+9.4f} {r['direct_beta']:>+10.4f} "
           f"{100*r['mediation_frac']:>6.1f}% {r['sobel_t']:>+8.2f}{sig(r['sobel_t'])}")

    # Detailed output for headline spec
    pr("\n" + "-" * 70)
    pr("DETAILED: V2 DFI | M=log(AIS hours) | Y=log(Catch)")
    pr("-" * 70)
    headline = [r for r in results
                if 'V2 DFI' in r['label'] and 'AIS hours' in r['label'] and 'Catch' in r['label']]
    if headline:
        h = headline[0]
        pr(f"  Step 1 — Total effect (c):     β₃ = {h['total_beta']:+.4f}  "
           f"t = {h['total_t']:+.2f}{sig(h['total_t'])}  n = {h['n']:,}  G = {h['G']}")
        pr(f"  Step 2 — First stage (a):      α₃ = {h['first_stage_beta']:+.4f}  "
           f"t = {h['first_stage_t']:+.2f}{sig(h['first_stage_t'])}")
        pr(f"  Step 3 — Direct effect (c'):   β₃' = {h['direct_beta']:+.4f}  "
           f"t = {h['direct_t']:+.2f}{sig(h['direct_t'])}")
        pr(f"  Step 3 — Mediator (b):         γ = {h['mediator_beta']:+.4f}  "
           f"t = {h['mediator_t']:+.2f}{sig(h['mediator_t'])}")
        pr(f"  Step 3 — DWF×Mediator:         δ = {h['dwf_med_beta']:+.4f}  "
           f"t = {h['dwf_med_t']:+.2f}{sig(h['dwf_med_t'])}")
        pr(f"  Indirect effect (a×b):         {h['indirect_effect']:+.4f}  "
           f"Sobel t = {h['sobel_t']:+.2f}{sig(h['sobel_t'])}")
        pr(f"  Mediation fraction:            {100*h['mediation_frac']:.1f}%")
        pr(f"  → Extraction share:            {100*(1-h['mediation_frac']):.1f}%")

        pr("\n  INTERPRETATION:")
        mf = h['mediation_frac']
        if mf < 0.20:
            pr("  Displacement mediates <20% of catch decline.")
            pr("  → Stock depletion (extraction) is the dominant channel.")
            pr("  → Fishermen's catch falls because CPUE falls, not because they move.")
        elif mf < 0.50:
            pr("  Displacement mediates 20-50% of catch decline.")
            pr("  → Both channels matter. Extraction is primary but displacement adds real cost.")
        else:
            pr("  Displacement mediates >50% of catch decline.")
            pr("  → Displacement is the dominant channel. Fishermen lose catch by relocating.")

    return results


# ═══════════════════════════════════════════════════════════════════════
# PART 2: HETEROGENEITY — WHO BEARS DISPLACEMENT COSTS?
# ═══════════════════════════════════════════════════════════════════════
def heterogeneity_analysis(panel):
    """Test if displacement matters more for some EEZ types."""
    pr("\n" + "=" * 70)
    pr("HETEROGENEITY: Does Displacement Matter More for Some EEZs?")
    pr("=" * 70)

    # Split by AIS intensity (proxy for fleet size / industrialization)
    eez_ais = panel.groupby('MRGID')['ais_hours'].mean()
    median_ais = eez_ais.median()
    high_ais_eezs = set(eez_ais[eez_ais >= median_ais].index)
    low_ais_eezs = set(eez_ais[eez_ais < median_ais].index)

    pr(f"\n  Split by AIS intensity: median = {median_ais:,.0f} hrs")
    pr(f"  High AIS (industrial): {len(high_ais_eezs)} EEZs")
    pr(f"  Low AIS (artisanal):   {len(low_ais_eezs)} EEZs")

    for label, eez_set in [('High AIS (industrial)', high_ais_eezs),
                            ('Low AIS (artisanal)', low_ais_eezs)]:
        sub = panel[panel['MRGID'].isin(eez_set)].copy()
        r = run_mediation_regression(sub, 'dfi_v2_mean', 'log_ais_hours',
                                     'log_catch', label=label)
        if r:
            pr(f"\n  {label}:")
            pr(f"    Total β₃:   {r['total_beta']:+.4f}  t={r['total_t']:+.2f}{sig(r['total_t'])}")
            pr(f"    Direct β₃': {r['direct_beta']:+.4f}  t={r['direct_t']:+.2f}{sig(r['direct_t'])}")
            pr(f"    Mediation:  {100*r['mediation_frac']:.1f}%")
            pr(f"    n={r['n']:,}  G={r['G']}")


# ═══════════════════════════════════════════════════════════════════════
# PIECE 3: BACK-OF-ENVELOPE WELFARE DECOMPOSITION
# ═══════════════════════════════════════════════════════════════════════
def welfare_decomposition(mediation_frac):
    """
    Decompose fisherman welfare loss into extraction, displacement, and price offset.

    Uses regression estimates from the thesis:
      β₃(catch)   = -2.014  (IUU-target species catch decline)
      β₃(price)   = +0.517  (scarcity price increase)
      β₃(revenue) = -1.509  (net revenue loss)

    Plus physical parameters:
      - Displacement distance: 60-100km (Section 3.6)
      - Surge cell fraction: 6.6% of observed cells (from cell data)
      - 63,165 surge cell-months per year (from cell data)
      - Average fishing vessel fuel consumption: 50-200 L/hr (FAO/literature)
      - Diesel cost: ~$0.80-1.20/L (global average for fishing fleets)

    Headline revenue impact: $3.96B/yr (from prices/eez_revenue_impact_v2.parquet)
    """
    pr("\n" + "=" * 70)
    pr("PIECE 3: BACK-OF-ENVELOPE WELFARE DECOMPOSITION")
    pr("=" * 70)

    # ── Headline numbers from thesis ──
    TOTAL_REV_LOSS = 3.96e9       # $/yr, from Section 5.5 (Tier 1 coefficient applied globally)
    TOTAL_CATCH_LOSS = 5.68e6     # tonnes/yr
    PRICE_OFFSET_FRAC = 0.517 / 2.014  # ratio of price elasticity to catch elasticity

    # ── Load EEZ-level revenue impacts for distributional analysis ──
    rev_path = os.path.join(ROOT, 'prices', 'eez_revenue_impact_v2.parquet')
    rev_impacts = pd.read_parquet(rev_path)

    # ── Physical displacement parameters ──
    # From Section 3.6: intrusion zone 0-50km, relocation zone 60-100km
    DISPLACEMENT_KM = 80          # midpoint of relocation zone
    # From cell data: 63,165 surge cell-months/yr across 33 EEZs
    SURGE_CELL_MONTHS_OBSERVED = 63165
    # Scale to global: 33 EEZs / 275 total (conservative — these are high-activity EEZs)
    # Better: use SAR coverage fraction. SAR covers ~30% of EEZ-months with detections.
    # The 33 EEZs represent ~52% of global fishing activity (by AIS hours).
    # So scale factor ≈ 1/0.52 = 1.92
    GLOBAL_SCALE = 1.92
    SURGE_CELL_MONTHS_GLOBAL = SURGE_CELL_MONTHS_OBSERVED * GLOBAL_SCALE

    # Average vessels per surge cell-month: from cell data, mean ais_n_vessels in surge cells
    VESSELS_PER_SURGE_CELL = 2.36  # from cell_ais_dfi_merged mean
    # Not all vessels in a surge cell are displaced — use the displacement fraction
    # From IRF: lag-2 β = -0.153, mean ais_z baseline ≈ 0 → ~15% of vessels displaced
    DISPLACEMENT_FRACTION = 0.15

    # Fuel parameters (conservative — artisanal vessels)
    FUEL_LITRES_PER_KM = 5        # small vessel, ~10 knots, 50L/hr
    FUEL_COST_PER_LITRE = 1.00    # USD, global average
    ROUND_TRIP_MULTIPLIER = 2     # out and back
    # Transit time opportunity cost
    VESSEL_OPPORTUNITY_COST_PER_HR = 20  # USD, artisanal (low end)
    SPEED_KMH = 18.5              # ~10 knots

    # ── Compute decomposition ──
    pr("\n  REVENUE LOSS DECOMPOSITION")
    pr("  " + "-" * 50)

    # A. Extraction (direct stock depletion)
    extraction_share = 1 - mediation_frac
    extraction_rev_loss = TOTAL_REV_LOSS * extraction_share

    # B. Displacement (catch loss from moving to worse grounds)
    displacement_share = mediation_frac
    displacement_rev_loss = TOTAL_REV_LOSS * displacement_share

    pr(f"  Total revenue loss (from β₃):        ${TOTAL_REV_LOSS/1e9:.2f}B/yr")
    pr(f"  Mediation fraction:                   {100*mediation_frac:.1f}%")
    pr(f"  (A) Extraction → revenue loss:        ${extraction_rev_loss/1e9:.2f}B/yr  "
       f"({100*extraction_share:.0f}%)")
    pr(f"  (B) Displacement → revenue loss:      ${displacement_rev_loss/1e9:.2f}B/yr  "
       f"({100*displacement_share:.0f}%)")

    # C. Non-revenue displacement costs (fuel + time)
    n_displaced_events = (SURGE_CELL_MONTHS_GLOBAL * VESSELS_PER_SURGE_CELL *
                          DISPLACEMENT_FRACTION)
    fuel_cost_per_event = (DISPLACEMENT_KM * FUEL_LITRES_PER_KM *
                           FUEL_COST_PER_LITRE * ROUND_TRIP_MULTIPLIER)
    transit_time_hrs = (DISPLACEMENT_KM * ROUND_TRIP_MULTIPLIER / SPEED_KMH)
    time_cost_per_event = transit_time_hrs * VESSEL_OPPORTUNITY_COST_PER_HR

    total_fuel_cost = n_displaced_events * fuel_cost_per_event
    total_time_cost = n_displaced_events * time_cost_per_event
    total_non_rev_cost = total_fuel_cost + total_time_cost

    pr(f"\n  NON-REVENUE DISPLACEMENT COSTS")
    pr("  " + "-" * 50)
    pr(f"  Displaced vessel-events/yr:            {n_displaced_events:,.0f}")
    pr(f"  Avg displacement distance:             {DISPLACEMENT_KM} km (round trip: {DISPLACEMENT_KM*2} km)")
    pr(f"  Fuel cost per event:                   ${fuel_cost_per_event:,.0f}")
    pr(f"  Transit time per event:                {transit_time_hrs:.1f} hrs → ${time_cost_per_event:,.0f}")
    pr(f"  (C) Total fuel cost:                   ${total_fuel_cost/1e6:.0f}M/yr")
    pr(f"  (C) Total time cost:                   ${total_time_cost/1e6:.0f}M/yr")
    pr(f"  (C) Total non-revenue costs:           ${total_non_rev_cost/1e6:.0f}M/yr")

    # D. Price offset (scarcity benefits remaining fishermen)
    # β₃(price) = +0.517: price rises, partially offsetting catch loss
    # Producer surplus gain ≈ price_increase × remaining_catch
    # Approximate: price_offset = PRICE_OFFSET_FRAC × TOTAL_REV_LOSS
    # But this overstates it — the price increase only benefits remaining producers
    # More conservative: use the revenue regression directly
    # β₃(revenue) = -1.509 already NETS OUT the price offset
    # So: price offset = β₃(catch) - β₃(revenue) = -2.014 - (-1.509) = -0.505
    # In dollar terms: -0.505 / -2.014 × $3.96B catch_loss_equivalent
    catch_loss_equivalent = TOTAL_CATCH_LOSS  # tonnes
    # Actually simpler: revenue loss < catch loss because prices rose
    # The price channel offset = catch_loss_value - revenue_loss
    # Need common units. Use: catch_loss × avg_price - revenue_loss
    avg_price_per_tonne = TOTAL_REV_LOSS / TOTAL_CATCH_LOSS  # ≈ $697/t
    implied_price_offset = (TOTAL_CATCH_LOSS * avg_price_per_tonne) - TOTAL_REV_LOSS
    # This isn't right either because the elasticities are in logs.
    # Use the regression directly:
    # Δln(rev) = Δln(catch) + Δln(price)
    # -1.509 = -2.014 + 0.517  ≈ -1.497 (close, rounding)
    # Price offset in % terms: 0.517 / 2.014 = 25.7% of catch loss is offset by price rise
    price_offset_pct = 0.517 / 2.014
    # In dollars: the catch loss "should" have been 2.014/1.509 × $3.96B ≈ $5.28B
    # But prices rose, so actual revenue loss is only $3.96B
    # Price offset = $5.28B - $3.96B = $1.32B
    gross_catch_loss = TOTAL_REV_LOSS * (2.014 / 1.509)
    price_offset_dollars = gross_catch_loss - TOTAL_REV_LOSS

    pr(f"\n  PRICE OFFSET")
    pr("  " + "-" * 50)
    pr(f"  β₃(catch) / β₃(revenue) ratio:        {2.014/1.509:.2f}")
    pr(f"  Gross catch loss (before price adj):   ${gross_catch_loss/1e9:.2f}B/yr")
    pr(f"  (D) Price offset (scarcity benefit):   ${price_offset_dollars/1e9:.2f}B/yr")
    pr(f"  Net revenue loss (after price adj):    ${TOTAL_REV_LOSS/1e9:.2f}B/yr")

    # ── SUMMARY TABLE ──
    pr("\n" + "=" * 70)
    pr("  WELFARE DECOMPOSITION SUMMARY")
    pr("=" * 70)

    total_fisherman_loss = TOTAL_REV_LOSS + total_non_rev_cost

    rows = [
        ("Gross catch value loss", gross_catch_loss, "β₃(catch) × baseline"),
        ("  (A) From extraction/stock depletion",
         gross_catch_loss * extraction_share, f"{100*extraction_share:.0f}% via mediation"),
        ("  (B) From displacement/relocation",
         gross_catch_loss * displacement_share, f"{100*displacement_share:.0f}% via mediation"),
        ("  (D) Price offset (scarcity)",
         -price_offset_dollars, "Prices rise → partial recovery"),
        ("= Net revenue loss", TOTAL_REV_LOSS, "β₃(revenue) × baseline"),
        ("+ (C) Non-revenue displacement costs",
         total_non_rev_cost, "Fuel + transit time"),
        ("= TOTAL FISHERMAN WELFARE LOSS",
         total_fisherman_loss, "Revenue + non-revenue"),
    ]

    pr(f"\n  {'Component':<45} {'$/yr':>14}  {'Note'}")
    pr("  " + "-" * 85)
    for label, val, note in rows:
        if label.startswith("="):
            pr("  " + "-" * 85)
        pr(f"  {label:<45} {val/1e9:>+13.2f}B  {note}")

    pr(f"\n  Displacement as % of total loss:")
    disp_total = displacement_rev_loss + total_non_rev_cost
    pr(f"    Revenue displacement:    ${displacement_rev_loss/1e9:.2f}B  "
       f"({100*displacement_rev_loss/total_fisherman_loss:.0f}%)")
    pr(f"    Non-revenue costs:       ${total_non_rev_cost/1e6:.0f}M  "
       f"({100*total_non_rev_cost/total_fisherman_loss:.1f}%)")
    pr(f"    Total displacement:      ${disp_total/1e9:.2f}B  "
       f"({100*disp_total/total_fisherman_loss:.0f}%)")
    pr(f"    Extraction:              ${extraction_rev_loss/1e9:.2f}B  "
       f"({100*extraction_rev_loss/total_fisherman_loss:.0f}%)")

    # Save decomposition
    decomp = pd.DataFrame(rows, columns=['component', 'value_usd', 'note'])
    decomp['mediation_frac'] = mediation_frac
    decomp.to_parquet(os.path.join(OUT, 'decomposition_welfare.parquet'), index=False)

    # Sensitivity: range of mediation fractions
    pr("\n  SENSITIVITY TO MEDIATION FRACTION")
    pr("  " + "-" * 60)
    pr(f"  {'Med %':>6} {'Extraction':>14} {'Displacement':>14} {'Non-rev':>10} {'Total':>14}")
    for mf in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
        ext = TOTAL_REV_LOSS * (1 - mf)
        disp_rev = TOTAL_REV_LOSS * mf
        total = TOTAL_REV_LOSS + total_non_rev_cost
        pr(f"  {100*mf:>5.0f}% {ext/1e9:>+13.2f}B {disp_rev/1e9:>+13.2f}B "
           f"{total_non_rev_cost/1e6:>9.0f}M {total/1e9:>+13.2f}B")

    return {
        'total_rev_loss': TOTAL_REV_LOSS,
        'extraction_rev_loss': extraction_rev_loss,
        'displacement_rev_loss': displacement_rev_loss,
        'non_rev_cost': total_non_rev_cost,
        'price_offset': price_offset_dollars,
        'total_fisherman_loss': total_fisherman_loss,
        'mediation_frac': mediation_frac,
    }


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════
def main():
    t0 = time()

    # ── Piece 1: Mediation ──
    panel = build_mediation_panel()
    med_results = run_all_mediation(panel)

    # Save mediation results
    if med_results:
        pd.DataFrame(med_results).to_parquet(
            os.path.join(OUT, 'decomposition_mediation.parquet'), index=False
        )

    # Heterogeneity
    heterogeneity_analysis(panel)

    # ── Piece 3: Welfare decomposition ──
    # Use headline mediation fraction from V2 DFI / log(AIS hours) / Catch
    headline = [r for r in med_results
                if 'V2 DFI' in r['label'] and 'AIS hours' in r['label']
                and 'Catch' in r['label']]
    if headline:
        mf = headline[0]['mediation_frac']
        # Bound the mediation fraction to [0, 1] for the welfare decomposition
        mf = max(0.0, min(1.0, mf))
    else:
        pr("\nWARNING: No headline mediation result. Using 0.15 as placeholder.")
        mf = 0.15

    welfare = welfare_decomposition(mf)

    # ── Summary text ──
    summary_path = os.path.join(OUT, 'decomposition_summary.txt')
    pr(f"\nTotal time: {time()-t0:.0f}s")
    pr(f"Results saved to: {OUT}/decomposition_*.parquet")


if __name__ == '__main__':
    main()
