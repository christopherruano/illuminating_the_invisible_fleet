#!/usr/bin/env python3
"""
make_species_identification_figure.py
=====================================
Three-panel figure illustrating the species identification strategy for Section 5.
Returns to Argentina (the Section 1 opener) as a familiar example.

Panel A: AquaMaps habitat probability for Illex argentinus (Argentine shortfin squid)
Panel B: Annual mean DFI (2018) at cell level — dark fishing intensity
Panel C: Species-level catch / price / revenue comparison (target vs non-target)

Output: figures/species_identification_pipeline.png
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ── Paths ──
EEZ_PATH = "eezs/eez_v12.gpkg"
AQUAMAPS_PATH = "species_distributions/iuu_species_distributions.parquet"
CELL_INDICES_DIR = "cell_indices_month"
SAU_PANEL_PATH = "prices/sau_dfi_species_panel.parquet"
OUT_PATH = "figures/species_identification_pipeline.png"

# ── Geographic window ──
LAT_MIN, LAT_MAX = -56, -34
LON_MIN, LON_MAX = -70, -50
ARGENTINA_EEZ_ID = 8466


# ═══════════════════════════════════════════════════════════════
# Data loaders
# ═══════════════════════════════════════════════════════════════

def load_eez_boundary():
    eez = gpd.read_file(EEZ_PATH, layer="eez_v12")
    return eez[eez["MRGID"] == ARGENTINA_EEZ_ID].copy()


def load_aquamaps_illex():
    dist = pd.read_parquet(AQUAMAPS_PATH)
    illex = dist[dist["taxon_name"] == "Illex argentinus"].copy()
    illex = illex[
        (illex["center_lat"] >= LAT_MIN - 1)
        & (illex["center_lat"] <= LAT_MAX + 1)
        & (illex["center_lon"] >= LON_MIN - 1)
        & (illex["center_lon"] <= LON_MAX + 1)
    ]
    return illex


def load_annual_dfi_2018():
    chunks = []
    for m in range(1, 13):
        f = f"{CELL_INDICES_DIR}/cell_indices_2018{m:02d}.parquet"
        df = pd.read_parquet(
            f, columns=["cell_ll_lat", "cell_ll_lon", "eez_id",
                        "dfi_combined", "distance_to_shore_km"],
        )
        chunks.append(df[df["eez_id"] == ARGENTINA_EEZ_ID])

    arg_2018 = pd.concat(chunks, ignore_index=True)
    adfi = (
        arg_2018.groupby(["cell_ll_lat", "cell_ll_lon"])
        .agg(adfi=("dfi_combined", "mean"),
             dist_shore=("distance_to_shore_km", "first"))
        .reset_index()
    )
    return adfi


def load_sau_argentina():
    panel = pd.read_parquet(SAU_PANEL_PATH)
    return panel[panel["country_name"] == "Argentina"].copy()


# ═══════════════════════════════════════════════════════════════
# Panel plotters
# ═══════════════════════════════════════════════════════════════

def _base_map(ax, eez_gdf):
    """Shared map setup for Panels A and B."""
    ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#e8e8e8", edgecolor="none", zorder=1)
    ax.add_feature(cfeature.OCEAN, facecolor="#f0f5fa", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, color="#888888", zorder=2)
    eez_gdf.boundary.plot(
        ax=ax, color="#333333", linewidth=1.2,
        transform=ccrs.PlateCarree(), zorder=5,
    )
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 7}
    gl.ylabel_style = {"size": 7}


def plot_panel_a(ax, illex_habitat, eez_gdf):
    """Panel A: AquaMaps habitat probability."""
    _base_map(ax, eez_gdf)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "habitat", ["#f7fbff", "#6baed6", "#2171b5", "#08306b"],
    )
    norm = mcolors.Normalize(vmin=0, vmax=1)

    sc = ax.scatter(
        illex_habitat["center_lon"], illex_habitat["center_lat"],
        c=illex_habitat["probability"], cmap=cmap, norm=norm,
        s=20, marker="s", transform=ccrs.PlateCarree(),
        zorder=3, alpha=0.85, edgecolors="none",
    )

    cbar = plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.04, shrink=0.82)
    cbar.set_label("Habitat probability", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7)

    ax.set_title("Habitat: Illex argentinus", fontsize=10.5, fontweight="bold", pad=8)
    ax.text(0.03, 0.97, "A", transform=ax.transAxes, fontsize=13, fontweight="bold",
            va="top", bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                alpha=0.85, edgecolor="none"), zorder=10)
    ax.text(0.50, 0.05, "Argentine shortfin squid", transform=ax.transAxes,
            fontsize=7.5, fontstyle="italic", ha="center", color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      alpha=0.7, edgecolor="none"), zorder=10)


def plot_panel_b(ax, adfi, eez_gdf):
    """Panel B: Annual DFI 2018 — sequential colormap focused on hotspots."""
    _base_map(ax, eez_gdf)

    # Two-tone approach: plot all cells with a muted base,
    # then overlay only elevated DFI with a hot sequential colormap.
    # This makes the shelf-break hotspot pop.

    # Background: all cells in light gray-blue (low/negative DFI)
    low = adfi[adfi["adfi"] <= 0]
    ax.scatter(
        low["cell_ll_lon"], low["cell_ll_lat"],
        c="#d4dce6", s=1.8, marker="s",
        transform=ccrs.PlateCarree(), zorder=3, edgecolors="none",
    )

    # Foreground: positive DFI cells with hot colormap
    hot = adfi[adfi["adfi"] > 0].copy()
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "dfi_hot", ["#fee0d2", "#fc9272", "#de2d26", "#67000d"],
    )
    # Use a power norm to spread the lower range and make moderate values visible
    norm = mcolors.PowerNorm(gamma=0.6, vmin=0, vmax=2.0)

    sc = ax.scatter(
        hot["cell_ll_lon"], hot["cell_ll_lat"],
        c=hot["adfi"], cmap=cmap, norm=norm,
        s=3.5, marker="s", transform=ccrs.PlateCarree(),
        zorder=4, alpha=0.9, edgecolors="none",
    )

    cbar = plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.04, shrink=0.82)
    cbar.set_label("Annual DFI (z-score, cells > 0)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_ticks([0, 0.5, 1.0, 1.5, 2.0])

    ax.set_title("Dark Fishing Intensity (2018)", fontsize=10.5, fontweight="bold", pad=8)
    ax.text(0.03, 0.97, "B", transform=ax.transAxes, fontsize=13, fontweight="bold",
            va="top", bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                alpha=0.85, edgecolor="none"), zorder=10)
    ax.text(0.50, 0.05, "Shelf break hotspot", transform=ax.transAxes,
            fontsize=7.5, fontstyle="italic", ha="center", color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      alpha=0.7, edgecolor="none"), zorder=10)


def plot_panel_c(ax, sau_df):
    """Panel C: Species-level bar chart — target vs non-target outcomes."""
    illex = sau_df[sau_df["taxon_name"] == "Illex argentinus"]
    hake = sau_df[sau_df["taxon_name"] == "Merluccius hubbsi"]
    shrimp = sau_df[sau_df["taxon_name"] == "Pleoticus muelleri"]

    def get_change(species_df):
        y17 = species_df[species_df["year"] == 2017].iloc[0]
        y19 = species_df[species_df["year"] == 2019].iloc[0]
        catch_chg = (y19["catch_tonnes"] - y17["catch_tonnes"]) / y17["catch_tonnes"] * 100
        price_chg = (y19["price_usd_per_tonne"] - y17["price_usd_per_tonne"]) / y17["price_usd_per_tonne"] * 100
        rev_chg = (y19["landed_value_usd"] - y17["landed_value_usd"]) / y17["landed_value_usd"] * 100
        return catch_chg, price_chg, rev_chg

    illex_chg = get_change(illex)
    hake_chg = get_change(hake)
    shrimp_chg = get_change(shrimp)

    outcomes = ["Catch", "Price", "Revenue"]
    x = np.arange(len(outcomes))
    width = 0.22

    c_illex = "#c0392b"
    c_hake = "#e67e22"
    c_shrimp = "#2980b9"

    bars1 = ax.bar(x - width, illex_chg, width, label="Squid (IUU target)",
                   color=c_illex, edgecolor="white", linewidth=0.5, zorder=3)
    bars2 = ax.bar(x, hake_chg, width, label="Hake (IUU target)",
                   color=c_hake, edgecolor="white", linewidth=0.5, zorder=3)
    bars3 = ax.bar(x + width, shrimp_chg, width, label="Langostino (non-target)",
                   color=c_shrimp, edgecolor="white", linewidth=0.5, zorder=3)

    ax.axhline(0, color="black", linewidth=0.8, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(outcomes, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Change, 2017 \u2192 2019 (%)", fontsize=8.5)
    ax.set_title("Species-Level Outcomes", fontsize=10.5, fontweight="bold", pad=8)

    ax.legend(fontsize=7, loc="upper center", ncol=1, framealpha=0.9,
              edgecolor="none", bbox_to_anchor=(0.55, 0.98))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)

    # Expand y-axis for label room
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 8, ymax + 12)

    # Value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            va = "bottom" if height >= 0 else "top"
            offset = 2.0 if height >= 0 else -2.0
            ax.text(bar.get_x() + bar.get_width() / 2, height + offset,
                    f"{height:+.0f}%", ha="center", va=va,
                    fontsize=6.5, fontweight="bold", color="#333333")

    ax.text(0.03, 0.97, "C", transform=ax.transAxes, fontsize=13, fontweight="bold",
            va="top", bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                                alpha=0.85, edgecolor="none"), zorder=10)


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    print("Loading data...")
    eez_gdf = load_eez_boundary()
    illex_habitat = load_aquamaps_illex()
    print(f"  AquaMaps Illex: {len(illex_habitat)} cells")
    adfi = load_annual_dfi_2018()
    print(f"  Annual DFI 2018: {len(adfi)} cells ({(adfi['adfi'] > 0).sum()} positive)")
    sau_df = load_sau_argentina()
    print(f"  SAU Argentina: {len(sau_df)} rows")

    # ── Figure layout ──
    fig = plt.figure(figsize=(17.0, 6.2))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.88], wspace=0.18)

    # ── Panel A ──
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    plot_panel_a(ax_a, illex_habitat, eez_gdf)

    # ── Panel B ──
    ax_b = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
    plot_panel_b(ax_b, adfi, eez_gdf)

    # ── Panel C ──
    ax_c = fig.add_subplot(gs[0, 2])
    plot_panel_c(ax_c, sau_df)

    # ── Connecting annotations (between panels, in figure coords) ──
    fig.text(0.365, 0.50, "\u25B6", fontsize=18, ha="center", va="center",
             fontweight="bold", color="#888888", zorder=20)
    fig.text(0.365, 0.42, "Dark fleet\ntargets habitat",
             fontsize=7.5, ha="center", va="center", color="#666666",
             fontstyle="italic", zorder=20)

    fig.text(0.68, 0.50, "\u25B6", fontsize=18, ha="center", va="center",
             fontweight="bold", color="#888888", zorder=20)
    fig.text(0.68, 0.42, "Scarcity at\nthe dock",
             fontsize=7.5, ha="center", va="center", color="#666666",
             fontstyle="italic", zorder=20)

    # ── Title ──
    fig.suptitle(
        "Returning to Argentina: From Habitat to Harvest Loss",
        fontsize=14, fontweight="bold", y=0.99,
    )
    fig.text(
        0.5, 0.935,
        "AquaMaps confirms Illex argentinus inhabits the shelf break "
        "where dark fishing concentrates \u2014 "
        "targeted species suffer disproportionate losses",
        fontsize=9, ha="center", color="#555555", fontstyle="italic",
    )

    plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"\nSaved: {OUT_PATH}")
    plt.close()


if __name__ == "__main__":
    main()
