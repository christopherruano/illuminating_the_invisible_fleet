#!/usr/bin/env python3
"""Regenerate within_eez_lag_evolution.png to include leads -2, -1."""
import pandas as pd
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def sig(t):
    return "***" if abs(t) > 3.29 else "**" if abs(t) > 2.58 else "*" if abs(t) > 1.96 else ""

# Load both datasets
leads = pd.read_parquet("extensions/gravity_cluster_lag_leads.parquet")
lags = pd.read_parquet("extensions/gravity_cluster_lag_evolution.parquet")
full = pd.concat([leads, lags], ignore_index=True)

# Define series
series = [
    ("0-5",   "~0-50km",    "0--50 km — Fishing ground",  "#E53935", "s", 9),
    ("6-10",  "~60-100km",  "60--100 km — Relocation zone","#1E88E5", "o", 8),
    ("11-20", "~110-200km", "110--200 km",                  "#43A047", "^", 8),
    ("21-50", "~210-500km", "210--500 km — Far field",      "#9E9E9E", "D", 7),
]

fig, ax = plt.subplots(1, 1, figsize=(13, 8))

x_labels = ["Lead 2\n($t_s - 2$)", "Lead 1\n($t_s - 1$)", "Lag 0\n(surge)",
            "Lag 1\n(+1 mo)", "Lag 2\n(+2 mo)", "Lag 3\n(+3 mo)"]
x_vals = np.arange(6)
lag_order = [-2, -1, 0, 1, 2, 3]

for bin_name, bin_km, label, color, marker, ms in series:
    means = []
    ses = []
    ts = []
    for lag in lag_order:
        row = full[(full["bin"] == bin_name) & (full["lag"] == lag)]
        if len(row) == 1:
            means.append(row["mean"].values[0])
            ses.append(row["se_conley50"].values[0])
            ts.append(row["t_conley50"].values[0])
        else:
            means.append(np.nan)
            ses.append(np.nan)
            ts.append(np.nan)

    means = np.array(means)
    ses = np.array(ses)
    ts = np.array(ts)

    ax.errorbar(x_vals, means, yerr=1.96 * ses,
                marker=marker, markersize=ms, linewidth=2, capsize=4,
                color=color, label=label, alpha=0.9)

    # Annotate significant points
    for i, (m, t) in enumerate(zip(means, ts)):
        if abs(t) > 1.96:
            stars = sig(t)
            y_off = 0.0015 if m > 0 else -0.0015
            ax.text(x_vals[i], m + y_off, stars, ha="center", va="bottom" if m > 0 else "top",
                    fontsize=18, fontweight="bold", color=color)

ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=0)
ax.axvline(x=2, color="gray", linestyle=":", linewidth=0.8, alpha=0.5, zorder=0)  # surge month

ax.set_xticks(x_vals)
ax.set_xticklabels(x_labels, fontsize=19)
ax.set_ylabel("Mean $\\Delta$AIS z-score", fontsize=19)
ax.set_xlabel("Horizon Relative to Surge", fontsize=19)
ax.set_title("Temporal Evolution of Displacement by Distance", fontsize=21, fontweight="bold", pad=10)
ax.legend(loc="upper left", fontsize=15, frameon=True, framealpha=0.9)

plt.tight_layout()
path = "extensions/figures/within_eez_lag_evolution.png"
plt.savefig(path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved: {path}")
