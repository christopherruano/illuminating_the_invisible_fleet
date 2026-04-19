#!/usr/bin/env python3
"""Generate LaTeX table from cell_spec_table_v2_full.parquet (DFI v2 specs only)."""
import pandas as pd
import numpy as np

df = pd.read_parquet('analysis/output/cell_spec_table_v2_full.parquet')
df = df[df['spec'].isin(['(1)','(2)','(3)','(4)','(5)','(6)'])].copy()

def sig(t):
    if abs(t) > 3.29: return '***'
    if abs(t) > 2.58: return '**'
    if abs(t) > 1.96: return '*'
    return ''

specs = ['(1)','(2)','(3)','(4)','(5)','(6)']
var_order = ['Lead 2','Lead 1','Contemporaneous','Lag 1','Lag 2','Lag 3','AR(1)']

var_latex = {
    'Lead 2': r'Surge$_{t+2}$',
    'Lead 1': r'Surge$_{t+1}$',
    'Contemporaneous': r'Surge$_{t}$',
    'Lag 1': r'Surge$_{t-1}$',
    'Lag 2': r'Surge$_{t-2}$',
    'Lag 3': r'Surge$_{t-3}$',
    'AR(1)': r'$\Delta$AIS$_{t-1}$',
}

lines = []
L = lines.append

L(r'\begin{table}[H]')
L(r'\centering')
L(r'\begin{singlespace}')
L(r'\begin{threeparttable}')
L(r'\caption{Cell-Level Displacement: Full Distributed Lag}')
L(r'\label{tab:cell_spec_table}')
L(r'\footnotesize')
L(r'\begin{tabular}{@{}lcccccc@{}}')
L(r'\toprule')
L(r' & (1) & (2) & (3) & (4) & (5) & (6) \\')
L(r' & Baseline & p75 & p90 & Continuous & + Month FE & Two-way \\')
L(r' & & threshold & threshold & treatment & & cluster \\')
L(r'\midrule')

for vn in var_order:
    vl = var_latex[vn]
    row_b = vl
    row_se = ''
    for spec in specs:
        sub = df[(df['spec'] == spec) & (df['variable'] == vn)]
        if len(sub) == 0:
            row_b += ' & ---'
            row_se += ' & '
            continue
        r = sub.iloc[0]
        b, se, t = r['beta'], r['se'], r['t']
        stars = sig(t)
        sign = '$-$' if b < 0 else ''
        ab = abs(b)
        row_b += f' & {sign}{ab:.3f}'
        if stars:
            row_se += f' & ({se:.3f})$^{{{stars}}}$'
        else:
            row_se += f' & ({se:.3f})'

    row_b += r' \\'
    if vn == 'Contemporaneous':
        row_se += r' \\[4pt]'
    elif vn == 'AR(1)':
        row_se += r' \\'
    else:
        row_se += r' \\[2pt]'
    L(row_b)
    L(row_se)

L(r'\midrule')

# Observations
row = 'Observations'
for spec in specs:
    sub = df[df['spec'] == spec]
    n = int(sub.iloc[0]['n'])
    row += f' & {n:,}'
row += r' \\'
L(row)

# Cells
L(r'Cells & 406{,}950 & 406{,}950 & 406{,}950 & 406{,}950 & 406{,}950 & 406{,}950 \\')

# EEZ clusters
row = 'EEZ clusters'
for spec in specs:
    sub = df[df['spec'] == spec]
    g = int(sub.iloc[0]['G'])
    row += f' & {g}'
row += r' \\[3pt]'
L(row)

# Feature rows
L(r'Cell FE & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark \\')
L(r'Month FE & & & & & \checkmark & \\')
L(r'Distributed lag & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark \\')
L(r'AR(1) control & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark & \checkmark \\')
L(r'Treatment & binary & binary & binary & continuous & binary & binary \\')
L(r'Surge percentile & p50 & p75 & p90 & --- & p50 & p50 \\')
L(r'SE clustering & EEZ & EEZ & EEZ & EEZ & EEZ & EEZ$\times$mo \\')

L(r'\bottomrule')
L(r'\end{tabular}')
L(r'\begin{tablenotes}[flushleft]')
L(r'\footnotesize')
L(r'\item \textit{Notes:} Dependent variable: $\Delta$AIS z-score (first-differenced, within-cell '
  r'standardized legal fishing effort). Sample restricted to offshore cells ($>$100~km from shore), '
  r'covering 406{,}950 cells across 191 EEZs over 108 months. All columns estimate the full '
  r'distributed-lag model (Equation~\ref{eq:displacement}) with leads~1--2, the contemporaneous '
  r'association, and lags~1--3 estimated simultaneously. Cell fixed effects are absorbed by '
  r'within-cell demeaning. Columns~(1)--(3) and~(5)--(6) define a ``surge\'\' as the DFI exceeding '
  r'the within-cell median (p50), 75th percentile~(p75), or 90th percentile~(p90); column~(4) uses '
  r'the within-cell z-scored DFI as a continuous treatment. The dose-response pattern across '
  r'columns~(1)--(3) shows that displacement at lag~1 strengthens monotonically with surge intensity: '
  r'$-$0.019 (p50), $-$0.024 (p75), $-$0.038 (p90). At the most extreme threshold~(p90), the '
  r'lag-2 recovery disappears, indicating that the most intense dark-fishing episodes produce '
  r'persistent displacement. Column~(6) uses two-way clustering by EEZ and year-month '
  r'\citep{cameron2011}. $^{*}p<0.05$; $^{**}p<0.01$; $^{***}p<0.001$.')
L(r'\end{tablenotes}')
L(r'\end{threeparttable}')
L(r'\end{singlespace}')
L(r'\end{table}')

output = '\n'.join(lines)
print(output)

# Save
with open('analysis/output/cell_spec_table_v2.tex', 'w') as f:
    f.write(output)
print('\nSaved: analysis/output/cell_spec_table_v2.tex')
