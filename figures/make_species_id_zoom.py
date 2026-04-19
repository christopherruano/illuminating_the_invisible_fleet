#!/usr/bin/env python3
"""
make_species_id_zoom.py
========================
Species identification figure for Section 5.

Returns to Argentina — the Section 1 opener — to show how species habitat
distributions overlaid on the offshore DFI hotspot identify which species
the distant-water fleet targets at the shelf break.

Two representative species:
  - Illex argentinus (shortfin squid) — IUU target, offshore habitat
  - Engraulis anchoita (Argentine anchovy) — non-target, coastal habitat

Species habitat as diverging heatmap (blue = squid, orange = anchovy).
Only shows DFI >100km from shore (matching price-channel spec).
Styling matches case study figures (PHL identification problem).

Output: figures/species_identification_pipeline.png
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from pathlib import Path

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")
OUT = ROOT / "figures" / "species_identification_pipeline.png"

# ── Map extent ──
MAP_EXTENT = (-67, -55, -50, -35)
ARGENTINA_EEZ_ID = 8466
OFFSHORE_KM = 100

# ── Colors (matching case study figures) ──
OCEAN = "#dce9f5"
LAND = "#f0ece3"
LAND_EDGE = "#b0a898"
EEZ_LINE = "#1a5276"
TEXT_DARK = "#1a1a1a"
TEXT_MID = "#555555"
BG = "#ffffff"
BUFFER_100KM = "#E91E63"

# DFI heatmap colormap (identical to case study dark fishing panels)
dark_cmap = LinearSegmentedColormap.from_list("dark_fishing", [
    (0.0,  (1.0, 0.95, 0.80, 0.0)),
    (0.08, (1.0, 0.90, 0.55, 0.30)),
    (0.20, (1.0, 0.75, 0.30, 0.55)),
    (0.40, (0.95, 0.55, 0.15, 0.70)),
    (0.65, (0.85, 0.25, 0.10, 0.80)),
    (1.0,  (0.55, 0.08, 0.08, 0.90)),
])

# Species colormaps: transparent → light color (alpha-encoded so layers blend)
# Two separate layers allow overlap to be visible as a mixed tint
squid_cmap = LinearSegmentedColormap.from_list("squid_hab", [
    (0.0, (0.08, 0.40, 0.75, 0.0)),     # transparent at p=0
    (0.5, (0.08, 0.40, 0.75, 0.06)),    # barely visible at threshold
    (1.0, (0.08, 0.40, 0.75, 0.28)),    # light blue at p=1.0
])
anchovy_cmap = LinearSegmentedColormap.from_list("anchovy_hab", [
    (0.0, (0.90, 0.32, 0.00, 0.0)),
    (0.5, (0.90, 0.32, 0.00, 0.06)),
    (1.0, (0.90, 0.32, 0.00, 0.28)),
])

# Species config
SQUID_NAME = "Illex argentinus"
SQUID_LABEL = "Shortfin squid"
SQUID_COLOR = "#1565C0"
ANCHOVY_NAME = "Engraulis anchoita"
ANCHOVY_LABEL = "Argentine anchovy"
ANCHOVY_COLOR = "#E65100"
PROB_THRESHOLD = 0.5

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "figure.facecolor": BG,
    "text.color": TEXT_DARK,
    "axes.labelcolor": TEXT_DARK,
    "axes.edgecolor": "#999999",
    "xtick.color": TEXT_MID,
    "ytick.color": TEXT_MID,
})


def main():
    lon_min, lon_max, lat_min, lat_max = MAP_EXTENT
    print("Loading data...")

    # ── Land ──
    countries = gpd.read_file(ROOT / "eezs" / "ne_50m_countries.gpkg")
    land = countries[countries["NAME"].isin(
        ["Argentina", "Chile", "Uruguay", "Brazil", "Paraguay", "Falkland Is."]
    )]

    # ── EEZ cells + shore distance ──
    eez = pd.read_parquet(ROOT / "eezs" / "cell_eez_lookup.parquet")
    shore = pd.read_parquet(ROOT / "eezs" / "cell_distance_to_shore.parquet")

    arg = eez[eez["eez_id"] == ARGENTINA_EEZ_ID][["cell_ll_lat", "cell_ll_lon"]].copy()
    arg = arg[
        (arg["cell_ll_lat"] >= lat_min) & (arg["cell_ll_lat"] <= lat_max)
        & (arg["cell_ll_lon"] >= lon_min) & (arg["cell_ll_lon"] <= lon_max)
    ]
    arg = arg.merge(shore, on=["cell_ll_lat", "cell_ll_lon"], how="left")
    arg["distance_to_shore_km"] = arg["distance_to_shore_km"].fillna(999)
    arg["is_offshore"] = arg["distance_to_shore_km"] > OFFSHORE_KM
    arg["i_lat"] = (arg["cell_ll_lat"] * 10).round(0).astype(int)
    arg["i_lon"] = (arg["cell_ll_lon"] * 10).round(0).astype(int)
    cell_set = set(zip(arg["i_lat"].values, arg["i_lon"].values))
    print(f"  EEZ cells: {len(arg):,}")

    # EEZ boundary
    bnd_mask = []
    for ilat, ilon in zip(arg["i_lat"].values, arg["i_lon"].values):
        bnd_mask.append(any(
            (ilat+d[0], ilon+d[1]) not in cell_set
            for d in [(1,0),(-1,0),(0,1),(0,-1)]
        ))
    arg["is_boundary"] = bnd_mask
    boundary = arg[arg["is_boundary"]]

    # 100km buffer line
    offshore_set = set(zip(
        arg.loc[arg["is_offshore"], "i_lat"].values,
        arg.loc[arg["is_offshore"], "i_lon"].values,
    ))
    nearshore = arg[~arg["is_offshore"]].copy()
    buf_mask = []
    for ilat, ilon in zip(nearshore["i_lat"].values, nearshore["i_lon"].values):
        buf_mask.append(any(
            (ilat+d[0], ilon+d[1]) in offshore_set
            for d in [(1,0),(-1,0),(0,1),(0,-1)]
        ))
    nearshore["is_buffer_edge"] = buf_mask
    buffer_line = nearshore[nearshore["is_buffer_edge"]]
    print(f"  Boundary: {len(boundary):,}, 100km buffer: {len(buffer_line):,}")

    # ── Annual DFI 2018 (offshore only) ──
    chunks = []
    for m in range(1, 13):
        f = ROOT / "cell_indices_month" / f"cell_indices_2018{m:02d}.parquet"
        df = pd.read_parquet(
            f, columns=["cell_ll_lat", "cell_ll_lon", "eez_id",
                        "dfi_combined", "distance_to_shore_km"],
        )
        sub = df[(df["eez_id"] == ARGENTINA_EEZ_ID)
                 & (df["cell_ll_lat"] >= lat_min) & (df["cell_ll_lat"] <= lat_max)
                 & (df["cell_ll_lon"] >= lon_min) & (df["cell_ll_lon"] <= lon_max)]
        chunks.append(sub)
    adfi = (
        pd.concat(chunks, ignore_index=True)
        .groupby(["cell_ll_lat", "cell_ll_lon"])
        .agg(adfi=("dfi_combined", "mean"), dist=("distance_to_shore_km", "first"))
        .reset_index()
    )
    adfi_offshore = adfi[(adfi["adfi"] > 0) & (adfi["dist"] > OFFSHORE_KM)]
    print(f"  DFI: {len(adfi):,} total, {len(adfi_offshore):,} offshore positive")

    # Rasterize offshore DFI at 0.1°
    n_lon = int(round((lon_max - lon_min) / 0.1))
    n_lat_g = int(round((lat_max - lat_min) / 0.1))
    lon_edges = np.linspace(lon_min, lon_max, n_lon + 1)
    lat_edges = np.linspace(lat_min, lat_max, n_lat_g + 1)
    grid_dfi = np.full((n_lat_g, n_lon), np.nan)
    for _, row in adfi_offshore.iterrows():
        j = int(round((row["cell_ll_lon"] - lon_min) / 0.1))
        i = int(round((row["cell_ll_lat"] - lat_min) / 0.1))
        if 0 <= i < n_lat_g and 0 <= j < n_lon:
            grid_dfi[i, j] = row["adfi"]

    dfi_p95 = adfi_offshore["adfi"].quantile(0.95)
    dfi_norm = PowerNorm(gamma=0.5, vmin=0, vmax=dfi_p95, clip=True)

    # ── AquaMaps species → diverging 0.5° grid ──
    dist_all = pd.read_parquet(
        ROOT / "species_distributions" / "iuu_species_distributions.parquet")
    region = dist_all[
        (dist_all["center_lat"] >= lat_min - 1) & (dist_all["center_lat"] <= lat_max + 1)
        & (dist_all["center_lon"] >= lon_min - 1) & (dist_all["center_lon"] <= lon_max + 1)
    ]

    squid_df = region[region["taxon_name"] == SQUID_NAME]
    anchovy_df = region[region["taxon_name"] == ANCHOVY_NAME]

    squid_probs = dict(zip(
        zip(squid_df["center_lat"], squid_df["center_lon"]),
        squid_df["probability"],
    ))
    anchovy_probs = dict(zip(
        zip(anchovy_df["center_lat"], anchovy_df["center_lon"]),
        anchovy_df["probability"],
    ))
    all_cells_05 = set(squid_probs.keys()) | set(anchovy_probs.keys())
    print(f"  Species: {len(squid_df)} squid, {len(anchovy_df)} anchovy, "
          f"{len(all_cells_05)} unique 0.5-deg cells")

    # Build separate 0.5° grids — two layers so overlap is visible
    n_lon_05 = int(round((lon_max - lon_min) / 0.5))
    n_lat_05 = int(round((lat_max - lat_min) / 0.5))
    lon_edges_05 = np.linspace(lon_min, lon_max, n_lon_05 + 1)
    lat_edges_05 = np.linspace(lat_min, lat_max, n_lat_05 + 1)
    grid_squid = np.full((n_lat_05, n_lon_05), np.nan)
    grid_anchovy = np.full((n_lat_05, n_lon_05), np.nan)

    for (clat, clon) in all_cells_05:
        j = int(round((clon - 0.25 - lon_min) / 0.5))
        i = int(round((clat - 0.25 - lat_min) / 0.5))
        if not (0 <= i < n_lat_05 and 0 <= j < n_lon_05):
            continue
        sp = squid_probs.get((clat, clon), 0.0)
        ap = anchovy_probs.get((clat, clon), 0.0)
        if sp >= PROB_THRESHOLD:
            grid_squid[i, j] = sp
        if ap >= PROB_THRESHOLD:
            grid_anchovy[i, j] = ap

    n_sq = np.count_nonzero(~np.isnan(grid_squid))
    n_an = np.count_nonzero(~np.isnan(grid_anchovy))
    n_both = np.count_nonzero(~np.isnan(grid_squid) & ~np.isnan(grid_anchovy))
    print(f"  Species grid: {n_sq} squid, {n_an} anchovy, {n_both} overlap")

    # ── Example cell ──
    shelf = adfi_offshore[
        (adfi_offshore["dist"] > 150) & (adfi_offshore["dist"] < 400)
        & (adfi_offshore["cell_ll_lat"] >= -48)
        & (adfi_offshore["cell_ll_lat"] <= -42)
    ]
    if len(shelf) == 0:
        shelf = adfi_offshore
    example = shelf.nlargest(1, "adfi").iloc[0]
    ex_lat, ex_lon = example["cell_ll_lat"], example["cell_ll_lon"]
    ex_dfi, ex_dist = example["adfi"], example["dist"]

    am_lat = round((ex_lat + 0.05) * 2) / 2 + 0.25
    am_lon = round((ex_lon + 0.05) * 2) / 2 + 0.25
    ex_squid_p = squid_probs.get((am_lat, am_lon), 0.0)
    ex_anchovy_p = anchovy_probs.get((am_lat, am_lon), 0.0)

    print(f"\n  Example: {ex_lat:.1f}, {ex_lon:.1f}, DFI={ex_dfi:.2f}, {ex_dist:.0f}km")
    print(f"    Squid: {ex_squid_p:.2f}, Anchovy: {ex_anchovy_p:.2f}")

    # ═══════════════════════════════════════════════════════════════
    # Build figure
    # ═══════════════════════════════════════════════════════════════
    print("\nBuilding figure...")
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16, 10))
    fig.subplots_adjust(wspace=0.14)

    def setup_panel(ax):
        ax.set_facecolor(OCEAN)
        land.plot(ax=ax, color=LAND, edgecolor=LAND_EDGE, linewidth=0.5, zorder=8)
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.scatter(
            boundary["cell_ll_lon"].values + 0.05,
            boundary["cell_ll_lat"].values + 0.05,
            s=0.5, c=EEZ_LINE, alpha=0.5, marker="s", zorder=9,
        )
        ax.scatter(
            buffer_line["cell_ll_lon"].values + 0.05,
            buffer_line["cell_ll_lat"].values + 0.05,
            s=0.8, c=BUFFER_100KM, alpha=0.65, marker="s", zorder=9,
        )
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.10, linewidth=0.3, color="#888888")
        ax.tick_params(labelsize=9.5)

    # ══════════════════════════════════════════════════════════════
    # Panel (a): Offshore DFI + species habitat heatmap
    # ══════════════════════════════════════════════════════════════
    setup_panel(ax_a)

    # Species habitat — two alpha-blended layers so overlap is visible
    grid_sq_masked = np.ma.masked_where(np.isnan(grid_squid), grid_squid)
    ax_a.pcolormesh(
        lon_edges_05, lat_edges_05, grid_sq_masked,
        cmap=squid_cmap, vmin=0, vmax=1.0,
        zorder=3, rasterized=True,
    )
    grid_an_masked = np.ma.masked_where(np.isnan(grid_anchovy), grid_anchovy)
    ax_a.pcolormesh(
        lon_edges_05, lat_edges_05, grid_an_masked,
        cmap=anchovy_cmap, vmin=0, vmax=1.0,
        zorder=4, rasterized=True,
    )

    # Offshore DFI heatmap (on top of species)
    grid_dfi_masked = np.ma.masked_where(np.isnan(grid_dfi), grid_dfi)
    ax_a.pcolormesh(
        lon_edges, lat_edges, grid_dfi_masked,
        cmap=dark_cmap, norm=dfi_norm, zorder=5, rasterized=True,
    )

    # Example cell — ring marker + annotation arrow
    ax_a.plot(ex_lon + 0.05, ex_lat + 0.05, marker="o", markersize=12,
              markerfacecolor="none", markeredgecolor="black",
              markeredgewidth=2.0, zorder=11)
    ax_a.annotate(
        f"{abs(ex_lat):.1f}\u00b0S, {abs(ex_lon):.1f}\u00b0W\n"
        f"DFI = {ex_dfi:.2f}",
        xy=(ex_lon + 0.05, ex_lat + 0.05),
        xytext=(-57.5, -43.5),
        fontsize=11, fontweight="bold", color=TEXT_DARK,
        ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=TEXT_DARK, lw=1.2,
                        connectionstyle="arc3,rad=0.2"),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=TEXT_DARK, alpha=0.92, linewidth=0.8),
        zorder=12,
    )

    # Shelf-break label
    ax_a.annotate(
        "Shelf break",
        xy=(-61.5, -44.0), xytext=(-65.5, -37.5),
        fontsize=11.5, fontweight="bold", color="#8b1a1a",
        ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color="#8b1a1a", lw=1.5,
                        connectionstyle="arc3,rad=-0.15"),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor="#8b1a1a", alpha=0.92, linewidth=0.8),
        zorder=12,
    )

    # 100km buffer label
    ax_a.annotate(
        "100 km\nfrom shore",
        xy=(-63.0, -38.5), fontsize=11.5, color=BUFFER_100KM,
        ha="center", va="center", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=BUFFER_100KM, alpha=0.88, linewidth=0.8),
        zorder=12,
    )

    # Geographic label
    ax_a.text(-57.0, -36.5, "South\nAtlantic", fontsize=10, color="#7f8c8d",
              ha="center", va="center", style="italic", alpha=0.7)

    ax_a.set_title(
        "(a)  Offshore DFI with species habitat",
        fontsize=14, fontweight="bold", color=TEXT_DARK, loc="left", pad=10,
    )
    ax_a.set_xlabel("Longitude", fontsize=11)
    ax_a.set_ylabel("Latitude", fontsize=11)

    # ══════════════════════════════════════════════════════════════
    # Panel (b): Species identification — cell callout
    # ══════════════════════════════════════════════════════════════
    ax_b.set_facecolor(BG)
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1)
    ax_b.axis("off")

    ax_b.set_title(
        "(b)  Assigning dark fishing to species",
        fontsize=14, fontweight="bold", color=TEXT_DARK, loc="left", pad=10,
    )

    # -- Cell-level habitat probabilities (pushed right to avoid overlap) --
    ax_cell = fig.add_axes([0.60, 0.53, 0.35, 0.30])

    bar_data = [
        (f"{SQUID_LABEL}\n({SQUID_NAME})", ex_squid_p, SQUID_COLOR),
        (f"{ANCHOVY_LABEL}\n({ANCHOVY_NAME})", ex_anchovy_p, ANCHOVY_COLOR),
    ]

    y_pos = np.arange(len(bar_data))
    bar_labels = [b[0] for b in bar_data]
    bar_vals = [b[1] for b in bar_data]
    bar_cols = [b[2] for b in bar_data]

    bars = ax_cell.barh(y_pos, bar_vals, color=bar_cols, edgecolor="white",
                        linewidth=0.8, height=0.50, alpha=0.85)
    ax_cell.set_yticks(y_pos)
    ax_cell.set_yticklabels(bar_labels, fontsize=10.5)
    ax_cell.set_xlabel("Habitat Probability", fontsize=10.5)
    ax_cell.set_xlim(0, 1.22)
    ax_cell.invert_yaxis()
    ax_cell.spines["top"].set_visible(False)
    ax_cell.spines["right"].set_visible(False)
    ax_cell.tick_params(axis="x", labelsize=9)

    for bar, prob in zip(bars, bar_vals):
        ax_cell.text(prob + 0.03, bar.get_y() + bar.get_height() / 2,
                     f"{prob:.2f}", va="center", fontsize=12, fontweight="bold",
                     color="#333333")

    ax_cell.set_title(
        f"Shelf-break cell: {abs(ex_lat):.1f}\u00b0S, {abs(ex_lon):.1f}\u00b0W\n"
        f"Annual DFI = {ex_dfi:.2f}  |  {ex_dist:.0f} km offshore",
        fontsize=11, fontweight="bold", pad=8, loc="left",
    )

    # Assignment box
    ax_cell.text(
        0.0, -0.22,
        f"Squid habitat (1.00) > anchovy (0.62)\n"
        f"\u2192 Cell assigned to Illex argentinus",
        transform=ax_cell.transAxes, fontsize=10.5, color=SQUID_COLOR,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#E3F2FD",
                  edgecolor=SQUID_COLOR, linewidth=0.8, alpha=0.9),
    )

    # -- Aggregate scores (pushed right) --
    agg = [
        ("Squid (I. argentinus)",  0.327, SQUID_COLOR),
        ("Anchovy (E. anchoita)", 0.254, ANCHOVY_COLOR),
        ("Yellowfin tuna",        0.144, "#9e9e9e"),
        ("Skipjack tuna",         0.104, "#9e9e9e"),
    ]

    ax_agg = fig.add_axes([0.60, 0.08, 0.35, 0.26])
    agg_names = [a[0] for a in agg]
    agg_vals = [a[1] for a in agg]
    agg_cols = [a[2] for a in agg]

    y_a = np.arange(len(agg))
    ax_agg.barh(y_a, agg_vals, color=agg_cols, edgecolor="white",
                linewidth=0.8, height=0.55, alpha=0.8)
    ax_agg.set_yticks(y_a)
    ax_agg.set_yticklabels(agg_names, fontsize=9.5, fontstyle="italic")
    ax_agg.set_xlabel("Mean Habitat Prob. in Offshore DFI Hotspot", fontsize=9.5)
    ax_agg.set_xlim(0, 0.45)
    ax_agg.invert_yaxis()
    ax_agg.spines["top"].set_visible(False)
    ax_agg.spines["right"].set_visible(False)
    ax_agg.tick_params(axis="x", labelsize=8)

    for i, val in enumerate(agg_vals):
        ax_agg.text(val + 0.008, i, f"{val:.2f}", va="center", fontsize=9.5,
                    fontweight="bold", color="#333333")

    ax_agg.set_title(
        "All candidate species: DFI-habitat overlap",
        fontsize=10, fontweight="bold", pad=8, loc="left",
    )

    # ── Shared legend ──
    legend_elements = [
        Patch(facecolor="#c0392b", alpha=0.7, edgecolor="#4a1010",
              label="Offshore DFI (dark fishing)"),
        Patch(facecolor=SQUID_COLOR, alpha=0.55, edgecolor="none",
              label="Squid habitat (high prob.)"),
        Patch(facecolor=ANCHOVY_COLOR, alpha=0.55, edgecolor="none",
              label="Anchovy habitat (high prob.)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=BUFFER_100KM,
               markersize=7, alpha=0.6, label="100 km buffer", linestyle="None"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=EEZ_LINE,
               markersize=7, alpha=0.5, label="EEZ boundary", linestyle="None"),
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center", ncol=5,
        fontsize=11, frameon=True, framealpha=0.9,
        facecolor="white", edgecolor="#cccccc",
        bbox_to_anchor=(0.5, -0.015),
    )

    # ── Save ──
    fig.savefig(OUT, dpi=250, bbox_inches="tight", facecolor=BG)
    print(f"\nSaved: {OUT}")
    print(f"Size: {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
