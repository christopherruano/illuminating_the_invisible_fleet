#!/usr/bin/env python3
"""Zoomed ABM grid-world figure for thesis (Figure 12).

Redesign of the 3-panel Brazil simulation figure:
  - Zoomed to Santos shelf-break action zone (~20-30S, ~50-40W)
  - Distinctive marker shapes (triangles for legal, diamonds for dark)
  - Enhanced depletion overlay visibility
  - Quantitative annotations on each panel
  - Optional 4th difference panel (legal fleet redistribution)

Imports simulation infrastructure from make_geo_abm_figures.py;
saves to the same path so the thesis picks it up automatically.

Usage:
    python3 experiments/spatial_incursion_tests/make_zoomed_gridworld.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.path import Path as MPath
import cartopy.crs as ccrs
import cartopy.feature as cfeature

warnings.filterwarnings("ignore")

# Import simulation infrastructure from the existing script
sys.path.insert(0, str(Path(__file__).parent))
from make_geo_abm_figures import (
    setup_brazil, run_geo_abm, _load_eez_polygon,
    OCEAN_PROD_CMAP, ABM_STRUCTURAL,
)

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")
FIG_DIR = ROOT / "figures" / "abm_mechanics"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# ZOOM CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

# Philippines: slight west emphasis to show SCS entry clearly
ZOOM_LAT = (4.0, 21.5)
ZOOM_LON = (113.5, 128.0)

# Enhanced depletion colormap — more visible reds/oranges
DEPLETION_CMAP = LinearSegmentedColormap.from_list(
    "depletion_enhanced",
    [
        (0.0, (1.0, 0.8, 0.0, 0.0)),     # transparent
        (0.2, (1.0, 0.6, 0.0, 0.35)),     # faint orange
        (0.5, (1.0, 0.3, 0.0, 0.55)),     # medium red-orange
        (0.8, (0.85, 0.1, 0.1, 0.72)),    # strong red
        (1.0, (0.6, 0.0, 0.0, 0.85)),     # dark crimson
    ],
)


# ═══════════════════════════════════════════════════════════════════════════
# CUSTOM MARKERS
# ═══════════════════════════════════════════════════════════════════════════

def _boat_marker():
    """Create a simple boat-hull shape as a matplotlib Path marker.

    Returns a Path object that looks like a boat viewed from the side:
    a flat deck on top, tapered hull below.
    """
    verts = [
        (-0.5, 0.15),   # stern (left, deck level)
        (0.55, 0.15),   # bow (right, deck level)
        (0.7, 0.0),     # bow tip (right, waterline)
        (0.4, -0.25),   # hull right
        (-0.3, -0.25),  # hull left
        (-0.5, 0.0),    # stern bottom
        (-0.5, 0.15),   # close
    ]
    codes = [MPath.MOVETO] + [MPath.LINETO] * 5 + [MPath.CLOSEPOLY]
    return MPath(verts, codes)


BOAT = _boat_marker()

# Fallback markers if boats look too busy at small scale
LEGAL_MARKER = "^"    # upward triangle — stable, planted
DARK_MARKER = "D"     # diamond — sharp, threatening


# ═══════════════════════════════════════════════════════════════════════════
# RENDERING
# ═══════════════════════════════════════════════════════════════════════════

def _count_depleted_cells(geo, depletion, threshold=0.15):
    """Count ocean cells within the zoom window that exceed the depletion threshold."""
    count = 0
    for r in range(geo.nrow):
        for c in range(geo.ncol):
            if not geo.ocean_mask[r, c]:
                continue
            lat, lon = geo.rc_to_latlon(r, c)
            if ZOOM_LAT[0] <= lat <= ZOOM_LAT[1] and ZOOM_LON[0] <= lon <= ZOOM_LON[1]:
                if depletion[r, c] >= threshold:
                    count += 1
    return count


def _count_vessels_in_zoom(positions, geo):
    """Count how many vessel positions fall within the zoom window."""
    count = 0
    for pos in positions:
        lat, lon = geo.rc_to_latlon(*pos)
        if ZOOM_LAT[0] <= lat <= ZOOM_LAT[1] and ZOOM_LON[0] <= lon <= ZOOM_LON[1]:
            count += 1
    return count


def _get_legal_cell_set(positions, geo):
    """Return the set of (r,c) cells occupied by legal vessels within zoom."""
    cells = set()
    for pos in positions:
        lat, lon = geo.rc_to_latlon(*pos)
        if ZOOM_LAT[0] <= lat <= ZOOM_LAT[1] and ZOOM_LON[0] <= lon <= ZOOM_LON[1]:
            cells.add(pos)
    return cells


def render_zoomed_snapshot(
    ax, geo, snapshot, month, title,
    show_legend=False,
    show_entry_arrows=True,
    annotation_lines=None,
):
    """Render a zoomed simulation snapshot on cartopy axes.

    Key changes from original render_snapshot():
      - Zoomed extent to shelf-break action zone
      - Distinctive marker shapes (triangles / diamonds)
      - Enhanced depletion alpha
      - Quantitative annotation box
      - Cleaner labels scaled for zoomed view
    """
    # Zoomed extent with small padding
    lat_pad = (ZOOM_LAT[1] - ZOOM_LAT[0]) * 0.04
    lon_pad = (ZOOM_LON[1] - ZOOM_LON[0]) * 0.04
    ax.set_extent([
        ZOOM_LON[0] - lon_pad, ZOOM_LON[1] + lon_pad,
        ZOOM_LAT[0] - lat_pad, ZOOM_LAT[1] + lat_pad,
    ], crs=ccrs.PlateCarree())

    # Land and coastline
    ax.add_feature(cfeature.LAND, facecolor="#f0ebe0", edgecolor="none", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=1.0, color="#555555", zorder=4)
    ax.set_facecolor("#0d2137")

    # EEZ boundary (dashed)
    try:
        eez_poly = _load_eez_polygon(geo.eez_id)
        eez_poly.boundary.plot(
            ax=ax, color="#666666", linewidth=1.5, linestyle="--",
            transform=ccrs.PlateCarree(), zorder=3,
        )
    except Exception:
        pass

    # Ocean productivity background (cell rectangles — only in zoom window)
    for r in range(geo.nrow):
        for c in range(geo.ncol):
            if not geo.ocean_mask[r, c]:
                continue
            lat0, lat1 = geo.lat_edges[r], geo.lat_edges[r + 1]
            lon0, lon1 = geo.lon_edges[c], geo.lon_edges[c + 1]
            # Skip cells entirely outside the zoom
            if lat1 < ZOOM_LAT[0] or lat0 > ZOOM_LAT[1]:
                continue
            if lon1 < ZOOM_LON[0] or lon0 > ZOOM_LON[1]:
                continue
            color = OCEAN_PROD_CMAP(geo.productivity[r, c])
            rect = plt.Rectangle(
                (lon0, lat0), lon1 - lon0, lat1 - lat0,
                facecolor=color, edgecolor="none", alpha=0.7,
                transform=ccrs.PlateCarree(), zorder=1,
            )
            ax.add_patch(rect)

    # Depletion overlay — ENHANCED visibility
    dep = snapshot["depletion"]
    for r in range(geo.nrow):
        for c in range(geo.ncol):
            if not geo.ocean_mask[r, c] or dep[r, c] < 0.05:
                continue
            lat0, lat1 = geo.lat_edges[r], geo.lat_edges[r + 1]
            lon0, lon1 = geo.lon_edges[c], geo.lon_edges[c + 1]
            if lat1 < ZOOM_LAT[0] or lat0 > ZOOM_LAT[1]:
                continue
            if lon1 < ZOOM_LON[0] or lon0 > ZOOM_LON[1]:
                continue
            # Direct red overlay — stronger alpha for visibility
            dep_alpha = min(dep[r, c] * 0.85, 0.70)
            rect = plt.Rectangle(
                (lon0, lat0), lon1 - lon0, lat1 - lat0,
                facecolor="#cc1100", edgecolor="none", alpha=dep_alpha,
                transform=ccrs.PlateCarree(), zorder=2,
            )
            ax.add_patch(rect)

    # Fleet positions — only those within zoom window, with jitter to
    # Spread vessels within cells — wider jitter and cap per cell to avoid clumping
    from collections import Counter
    rng = np.random.RandomState(month)
    cell_size = geo.lon_edges[1] - geo.lon_edges[0]  # 1.0 degrees for PHL
    jitter_scale = cell_size * 0.40  # wide spread within cell
    MAX_PER_CELL = 2  # cap rendered vessels per cell to avoid pile-ups

    legal_cell_counts = Counter()
    legal_lats, legal_lons = [], []
    for pos in snapshot["legal_positions"]:
        lat, lon = geo.rc_to_latlon(*pos)
        if ZOOM_LAT[0] <= lat <= ZOOM_LAT[1] and ZOOM_LON[0] <= lon <= ZOOM_LON[1]:
            legal_cell_counts[pos] += 1
            if legal_cell_counts[pos] <= MAX_PER_CELL:
                legal_lats.append(lat + rng.uniform(-jitter_scale, jitter_scale))
                legal_lons.append(lon + rng.uniform(-jitter_scale, jitter_scale))

    illegal_cell_counts = Counter()
    illegal_lats, illegal_lons = [], []
    for pos in snapshot["illegal_positions"]:
        lat, lon = geo.rc_to_latlon(*pos)
        if ZOOM_LAT[0] <= lat <= ZOOM_LAT[1] and ZOOM_LON[0] <= lon <= ZOOM_LON[1]:
            illegal_cell_counts[pos] += 1
            if illegal_cell_counts[pos] <= MAX_PER_CELL:
                illegal_lats.append(lat + rng.uniform(-jitter_scale, jitter_scale))
                illegal_lons.append(lon + rng.uniform(-jitter_scale, jitter_scale))

    # Legal fleet: blue boats
    if legal_lats:
        ax.scatter(
            legal_lons, legal_lats,
            s=120, marker=BOAT,
            c="#2288dd", edgecolors="white", linewidth=0.6,
            alpha=0.92, transform=ccrs.PlateCarree(), zorder=5,
            label="Domestic fleet",
        )

    # Dark fleet: red boats (larger, bolder)
    if illegal_lats:
        ax.scatter(
            illegal_lons, illegal_lats,
            s=180, marker=BOAT,
            c="#cc1100", edgecolors="white", linewidth=0.8,
            alpha=0.95, transform=ccrs.PlateCarree(), zorder=6,
            label="Dark fleet",
        )

    # Port markers (only those within zoom)
    all_port_info = [(geo.port_rc, geo.port_name)]
    if geo.extra_ports:
        all_port_info.extend(geo.extra_ports)

    for prc, pname in all_port_info:
        plat, plon = geo.rc_to_latlon(*prc)
        if ZOOM_LAT[0] <= plat <= ZOOM_LAT[1] and ZOOM_LON[0] <= plon <= ZOOM_LON[1]:
            ax.plot(
                plon, plat, "s", color="gold", markersize=10,
                markeredgecolor="black", markeredgewidth=1.2,
                transform=ccrs.PlateCarree(), zorder=7,
            )
            ax.annotate(
                pname, (plon, plat),
                textcoords="offset points", xytext=(6, 6),
                fontsize=8, fontweight="bold", color="#333333",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          alpha=0.85, edgecolor="none"),
                transform=ccrs.PlateCarree(), zorder=8,
            )

    # Dark fleet entry arrows (only in relevant panels)
    if show_entry_arrows and geo.dark_entry_cells:
        # EEZ center for arrow direction
        ocean_lats = [geo.rc_to_latlon(r, c)[0]
                      for r in range(geo.nrow) for c in range(geo.ncol)
                      if geo.ocean_mask[r, c]]
        ocean_lons = [geo.rc_to_latlon(r, c)[1]
                      for r in range(geo.nrow) for c in range(geo.ncol)
                      if geo.ocean_mask[r, c]]
        center_lat, center_lon = np.mean(ocean_lats), np.mean(ocean_lons)

        cell_w = geo.lon_edges[1] - geo.lon_edges[0]
        cell_h = geo.lat_edges[1] - geo.lat_edges[0]

        for ec in geo.dark_entry_cells[::2]:
            elat, elon = geo.rc_to_latlon(*ec)
            # Only draw arrows in the zoom window
            if not (ZOOM_LAT[0] <= elat <= ZOOM_LAT[1] and
                    ZOOM_LON[0] <= elon <= ZOOM_LON[1]):
                continue
            dlat = center_lat - elat
            dlon = center_lon - elon
            norm = max(1e-6, (dlat**2 + dlon**2)**0.5)
            arrow_len = max(cell_w, cell_h) * 2.0
            dx = dlon / norm * arrow_len
            dy = dlat / norm * arrow_len
            ax.annotate(
                "", xy=(elon + dx, elat + dy), xytext=(elon, elat),
                arrowprops=dict(arrowstyle="-|>", color="#ff3333",
                                lw=2.0, mutation_scale=14),
                transform=ccrs.PlateCarree(), zorder=6,
            )

    # Panel title
    ax.set_title(title, fontsize=11, fontweight="bold", pad=6)

    # Quantitative annotation box
    if annotation_lines:
        text = "\n".join(annotation_lines)
        ax.text(
            0.03, 0.97, text,
            transform=ax.transAxes, ha="left", va="top",
            fontsize=7.5, fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      alpha=0.92, edgecolor="#555555", linewidth=0.8),
            zorder=10,
        )

    # Legend
    if show_legend:
        handles = [
            plt.Line2D([0], [0], marker=BOAT, color="w",
                       markerfacecolor="#2288dd", markeredgecolor="white",
                       markersize=10, label="Domestic fleet"),
            plt.Line2D([0], [0], marker=BOAT, color="w",
                       markerfacecolor="#cc1100", markeredgecolor="white",
                       markersize=10, label="Dark fleet"),
            plt.Line2D([0], [0], marker="s", color="w",
                       markerfacecolor="gold", markeredgecolor="black",
                       markersize=8, label="Port"),
            mpatches.Patch(facecolor=(0.85, 0.1, 0.1, 0.55),
                           edgecolor="none", label="Depletion"),
        ]
        ax.legend(handles=handles, fontsize=7, loc="lower left",
                  framealpha=0.9, borderpad=0.4, handletextpad=0.3)


def render_difference_panel(
    ax, geo, snap_pre, snap_post,
):
    """Panel (d): difference in legal fleet cell presence between panels (a) and (c).

    Blue cells = legal fleet lost presence (was there, now gone).
    Red/orange cells = legal fleet gained presence (not there before, now present).
    """
    # Zoomed extent
    lat_pad = (ZOOM_LAT[1] - ZOOM_LAT[0]) * 0.04
    lon_pad = (ZOOM_LON[1] - ZOOM_LON[0]) * 0.04
    ax.set_extent([
        ZOOM_LON[0] - lon_pad, ZOOM_LON[1] + lon_pad,
        ZOOM_LAT[0] - lat_pad, ZOOM_LAT[1] + lat_pad,
    ], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor="#f0ebe0", edgecolor="none", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=1.0, color="#555555", zorder=4)
    ax.set_facecolor("#e8e4dd")

    # EEZ boundary
    try:
        eez_poly = _load_eez_polygon(geo.eez_id)
        eez_poly.boundary.plot(
            ax=ax, color="#666666", linewidth=1.5, linestyle="--",
            transform=ccrs.PlateCarree(), zorder=3,
        )
    except Exception:
        pass

    # Build per-cell vessel counts for pre and post
    from collections import Counter
    pre_counts = Counter(snap_pre["legal_positions"])
    post_counts = Counter(snap_post["legal_positions"])

    # Identify all cells with any legal presence in either snapshot
    all_cells = set(pre_counts.keys()) | set(post_counts.keys())

    # For each cell: compute change
    lost_cells = []    # cells where legal fleet decreased
    gained_cells = []  # cells where legal fleet increased
    unchanged_cells = []

    for rc in all_cells:
        lat, lon = geo.rc_to_latlon(*rc)
        if not (ZOOM_LAT[0] <= lat <= ZOOM_LAT[1] and ZOOM_LON[0] <= lon <= ZOOM_LON[1]):
            continue
        n_pre = pre_counts.get(rc, 0)
        n_post = post_counts.get(rc, 0)
        diff = n_post - n_pre
        if diff < 0:
            lost_cells.append((rc, lat, lon, abs(diff)))
        elif diff > 0:
            gained_cells.append((rc, lat, lon, diff))
        else:
            unchanged_cells.append((rc, lat, lon))

    # Draw ocean background (neutral gray for EEZ cells)
    for r in range(geo.nrow):
        for c in range(geo.ncol):
            if not geo.ocean_mask[r, c]:
                continue
            lat0, lat1 = geo.lat_edges[r], geo.lat_edges[r + 1]
            lon0, lon1 = geo.lon_edges[c], geo.lon_edges[c + 1]
            if lat1 < ZOOM_LAT[0] or lat0 > ZOOM_LAT[1]:
                continue
            if lon1 < ZOOM_LON[0] or lon0 > ZOOM_LON[1]:
                continue
            rect = plt.Rectangle(
                (lon0, lat0), lon1 - lon0, lat1 - lat0,
                facecolor="#d4dbe2", edgecolor="#c0c8d0", linewidth=0.3,
                alpha=0.6, transform=ccrs.PlateCarree(), zorder=1,
            )
            ax.add_patch(rect)

    # Color cells by change
    cell_w = geo.lon_edges[1] - geo.lon_edges[0]
    cell_h = geo.lat_edges[1] - geo.lat_edges[0]

    max_change = max(
        max((d for _, _, _, d in lost_cells), default=1),
        max((d for _, _, _, d in gained_cells), default=1),
    )

    for rc, lat, lon, n in lost_cells:
        r, c = rc
        lat0 = geo.lat_edges[r]
        lon0 = geo.lon_edges[c]
        intensity = min(1.0, n / max(max_change, 1))
        alpha = 0.3 + 0.5 * intensity
        rect = plt.Rectangle(
            (lon0, lat0), cell_w, cell_h,
            facecolor="#2171b5", edgecolor="none", alpha=alpha,
            transform=ccrs.PlateCarree(), zorder=2,
        )
        ax.add_patch(rect)

    for rc, lat, lon, n in gained_cells:
        r, c = rc
        lat0 = geo.lat_edges[r]
        lon0 = geo.lon_edges[c]
        intensity = min(1.0, n / max(max_change, 1))
        alpha = 0.3 + 0.5 * intensity
        rect = plt.Rectangle(
            (lon0, lat0), cell_w, cell_h,
            facecolor="#cb181d", edgecolor="none", alpha=alpha,
            transform=ccrs.PlateCarree(), zorder=2,
        )
        ax.add_patch(rect)

    # Title and annotations
    ax.set_title(
        "(d) Legal Fleet Redistribution\n(Month 36 vs Month 5)",
        fontsize=11, fontweight="bold", pad=6,
    )

    n_lost = len(lost_cells)
    n_gained = len(gained_cells)
    total_loss = sum(d for _, _, _, d in lost_cells)
    total_gain = sum(d for _, _, _, d in gained_cells)

    ann_lines = [
        f"Cells lost legal presence:   {n_lost}",
        f"Cells gained legal presence: {n_gained}",
        f"Net vessel-positions:     {total_gain - total_loss:+d}",
    ]
    ax.text(
        0.03, 0.97, "\n".join(ann_lines),
        transform=ax.transAxes, ha="left", va="top",
        fontsize=7.5, fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  alpha=0.92, edgecolor="#555555", linewidth=0.8),
        zorder=10,
    )

    # Legend
    handles = [
        mpatches.Patch(facecolor="#2171b5", alpha=0.7,
                       edgecolor="none", label="Lost legal fleet"),
        mpatches.Patch(facecolor="#cb181d", alpha=0.7,
                       edgecolor="none", label="Gained legal fleet"),
    ]
    ax.legend(handles=handles, fontsize=7, loc="lower left",
              framealpha=0.9, borderpad=0.4, handletextpad=0.3)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "=" * 70)
    print("ZOOMED GEO GRID WORLD FIGURE (Philippines — SCS Overwhelm)")
    print("=" * 70)

    # ── Setup and run simulation ──
    print("\nSetting up Philippines geography...")
    from make_geo_abm_figures import setup_philippines
    geo = setup_philippines()
    print(f"  Grid: {geo.nrow}x{geo.ncol}, ocean cells: {geo.ocean_mask.sum()}")

    # Match real PHL pattern: tiny domestic fleet overwhelmed by foreign DWF
    geo.n_legal = 20    # small artisanal fleet
    geo.n_illegal = 70  # massive foreign fleet — matches reality of 40:1 ratio
    schedule = [0.0] * 6 + [0.9] * 42  # dark fleet ramps up at month 6

    print("Running simulation (48 months, seed=42)...")
    t0 = time.time()
    res = run_geo_abm(
        geo, dark_rate_schedule=schedule, seed=42,
        total_months=48, days_per_month=12,
        min_dark_offshore_km=110.0,  # >100km from shore, matching DFI offshore restriction
    )
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    # Revenue change
    mr = pd.DataFrame(res["month_records"])
    pre_rev = mr[mr.month < 6]["legal_revenue"].mean()
    post_rev = mr[mr.month >= 12]["legal_revenue"].mean()
    if pre_rev > 0:
        pct = (post_rev / pre_rev - 1) * 100
        print(f"  Revenue change: {pct:+.0f}%")

    # ── Prepare snapshots and stats ──
    snapshots_config = [
        (4,  "(a) Pre-Incursion Equilibrium"),
        (9,  "(b) Incursion Active\n(3 months post-entry)"),
        (35, "(c) Long Run\n(29 months post-entry)"),
    ]

    # Gather per-panel statistics
    panel_annotations = []
    for month, _ in snapshots_config:
        snap = res["snapshots"][month]
        n_legal_zoom = _count_vessels_in_zoom(snap["legal_positions"], geo)
        n_dark_zoom = _count_vessels_in_zoom(snap["illegal_positions"], geo)
        n_depleted = _count_depleted_cells(geo, snap["depletion"], threshold=0.15)

        # Biomass proxy: mean depletion in zoom window (over ocean cells)
        dep_vals = []
        for r in range(geo.nrow):
            for c in range(geo.ncol):
                if not geo.ocean_mask[r, c]:
                    continue
                lat, lon = geo.rc_to_latlon(r, c)
                if ZOOM_LAT[0] <= lat <= ZOOM_LAT[1] and ZOOM_LON[0] <= lon <= ZOOM_LON[1]:
                    dep_vals.append(snap["depletion"][r, c])
        mean_dep = np.mean(dep_vals) if dep_vals else 0.0

        lines = [
            f"Legal vessels in view:  {n_legal_zoom}",
            f"Dark vessels in view:   {n_dark_zoom}",
            f"Depleted cells (>15%):  {n_depleted}",
            f"Mean depletion:         {mean_dep:.1%}",
        ]
        panel_annotations.append(lines)

    # ── Render figure ──
    print("\nRendering zoomed figure...")
    fig = plt.figure(figsize=(17, 7))

    # 3-panel layout
    gs = GridSpec(
        1, 3, figure=fig,
        wspace=0.08, left=0.02, right=0.98, top=0.82, bottom=0.04,
    )

    for i, (month, title) in enumerate(snapshots_config):
        ax = fig.add_subplot(gs[0, i], projection=ccrs.PlateCarree())
        snap = res["snapshots"][month]
        render_zoomed_snapshot(
            ax, geo, snap, month, title,
            show_legend=(i == 0),
            show_entry_arrows=(i == 1),
            annotation_lines=panel_annotations[i],
        )

    # Suptitle
    fig.suptitle(
        "How the Simulation Works (Philippines)",
        fontsize=13, fontweight="bold", y=0.97,
    )


    # Save
    path = FIG_DIR / "fig_geo_grid_world_PREVIEW.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {path}")
    print(f"  File size: {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
