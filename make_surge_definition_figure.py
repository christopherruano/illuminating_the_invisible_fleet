#!/usr/bin/env python3
"""
make_surge_definition_figure.py
================================
Explains how a "dark fishing surge" is defined. Clean 2-panel figure:

  Panel A: Detection flowchart — 3 satellites → detection → AIS match → dark → index → surge
  Panel B: Example cell time series with surge months highlighted + plain-language definition

Usage:
    python3 make_surge_definition_figure.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
INDEX_DIR = ROOT / "cell_indices_month"

# ── Colors ─────────────────────────────────────────────────────────────
C = {
    "sar":      "#2ecc71",   # green
    "viirs":    "#e67e22",   # orange
    "s2":       "#3498db",   # blue
    "detect":   "#f39c12",   # amber
    "ais":      "#1abc9c",   # teal
    "dark":     "#e74c3c",   # red
    "surge":    "#8e44ad",   # purple
    "result":   "#27ae60",   # green
    "bg_light": "#f8f9fa",
    "text":     "#2c3e50",
    "gray":     "#95a5a6",
    "white":    "#ffffff",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 15,
    "figure.facecolor": "white",
})


def find_example_cell():
    """Find a cell with balanced surge pattern for the example panel."""
    log.info("Finding example cell...")

    months = [f"2022{m:02d}" for m in range(1, 13)]
    frames = []
    for ym in months:
        path = INDEX_DIR / f"cell_indices_{ym}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=[
            "i_lat", "i_lon", "n_detect_dark_fishing", "n_scenes",
            "cell_ll_lat", "cell_ll_lon", "eez_name",
        ])
        df["ym"] = ym
        frames.append(df)

    panel = pd.concat(frames, ignore_index=True)
    panel = panel[panel["n_scenes"].notna() & (panel["n_scenes"] > 0)]
    panel["sar_rate"] = panel["n_detect_dark_fishing"].fillna(0) / panel["n_scenes"]

    cell_stats = panel.groupby(["i_lat", "i_lon"]).agg(
        n_months=("ym", "count"),
        mean_rate=("sar_rate", "mean"),
        std_rate=("sar_rate", "std"),
        max_rate=("sar_rate", "max"),
        min_rate=("sar_rate", "min"),
    )

    # Want: 12 months observed, moderate rates, balanced spread
    good = cell_stats[
        (cell_stats["n_months"] == 12)
        & (cell_stats["mean_rate"] > 0.10)
        & (cell_stats["mean_rate"] < 0.55)
        & (cell_stats["std_rate"] > 0.06)
        & (cell_stats["std_rate"] < 0.25)
        & (cell_stats["max_rate"] < cell_stats["mean_rate"] * 3)  # no crazy spikes
        & (cell_stats["min_rate"] > 0)  # no zero months
    ].copy()

    if len(good) == 0:
        # Relax
        good = cell_stats[
            (cell_stats["n_months"] == 12)
            & (cell_stats["mean_rate"] > 0.08)
            & (cell_stats["std_rate"] > 0.04)
        ].copy()

    if len(good) == 0:
        return None

    # Score by how close to 50/50 surge split (want ~5-7 surges out of 12)
    # and by coefficient of variation ~0.4-0.7
    good["cv"] = good["std_rate"] / (good["mean_rate"] + 0.001)
    good["cv_score"] = -abs(good["cv"] - 0.5)
    best = good.nlargest(100, "cv_score")

    # Check actual surge split for top candidates
    rng = np.random.RandomState(123)
    for _ in range(50):
        idx = rng.randint(0, min(30, len(best)))
        chosen = best.index[idx]
        cell_data = panel[(panel["i_lat"] == chosen[0]) & (panel["i_lon"] == chosen[1])].copy()
        cell_data = cell_data.sort_values("ym")
        rates = cell_data["sar_rate"].values
        median = np.median(rates)
        n_surge = (rates > median).sum()
        if 4 <= n_surge <= 8:  # balanced split
            meta = cell_data.iloc[0]
            eez = meta.get("eez_name", "")
            if pd.notna(eez) and len(str(eez)) > 3:
                log.info("  Chosen: (%.1f, %.1f) in %s, mean=%.3f, %d surges",
                         meta["cell_ll_lat"], meta["cell_ll_lon"], eez,
                         cell_data["sar_rate"].mean(), n_surge)
                return cell_data

    # Fallback: just use first good one
    chosen = best.index[0]
    cell_data = panel[(panel["i_lat"] == chosen[0]) & (panel["i_lon"] == chosen[1])].copy()
    return cell_data.sort_values("ym")


def _box(ax, x, y, w, h, label, color, fontsize=28, text_color="white", alpha=0.9, lw=1.5):
    """Draw a rounded box with centered text."""
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                          facecolor=color, edgecolor="white", alpha=alpha, lw=lw,
                          zorder=3)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, label, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", color=text_color, zorder=4,
            linespacing=1.3)


def _arrow(ax, x1, y1, x2, y2, color="#7f8c8d", lw=1.8, style="->"):
    """Draw an arrow between two points."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw),
                zorder=2)


def draw_flowchart(ax):
    """Panel A: Clean detection pipeline with 3 satellites converging."""
    ax.set_xlim(-0.5, 16)
    ax.set_ylim(-0.5, 8.5)
    ax.axis("off")

    # ── Row 1: Three satellites ──────────────────────────────────────
    bw, bh = 2.8, 1.0  # box width, height
    y_sat = 7.0

    _box(ax, 0.0, y_sat, bw, bh, "SAR\n(Sentinel-1 Radar)", C["sar"])
    _box(ax, 4.5, y_sat, bw, bh, "VIIRS\n(Nighttime Lights)", C["viirs"])
    _box(ax, 9.0, y_sat, bw, bh, "Sentinel-2\n(Daytime Optical)", C["s2"])

    # Satellite descriptions underneath
    descs = [
        (1.4, y_sat - 0.3, "Detects metal hulls\nvia radar backscatter", C["sar"]),
        (5.9, y_sat - 0.3, "Detects bright lights\nused to attract catch", C["viirs"]),
        (10.4, y_sat - 0.3, "Detects vessels in\nhigh-res optical imagery", C["s2"]),
    ]
    for x, y, text, color in descs:
        ax.text(x, y, text, ha="center", va="top", fontsize=26, color=color,
                style="italic", alpha=0.8)

    # ── Row 2: Detection counts ──────────────────────────────────────
    y_det = 4.8
    _box(ax, 0.0, y_det, bw, bh, "All vessels\ndetected", C["detect"], text_color=C["text"])
    _box(ax, 4.5, y_det, bw, bh, "All vessels\ndetected", C["detect"], text_color=C["text"])
    _box(ax, 9.0, y_det, bw, bh, "All vessels\ndetected", C["detect"], text_color=C["text"])

    # Arrows: satellites → detections
    for x_center in [1.4, 5.9, 10.4]:
        _arrow(ax, x_center, y_sat, x_center, y_det + bh, color=C["gray"])

    # ── Row 3: AIS matching ──────────────────────────────────────────
    y_match = 3.0
    # Central AIS matching box (wider, spanning center)
    _box(ax, 2.5, y_match, 5.5, bh, "Cross-reference with AIS\n(cooperative vessel tracking)", C["ais"])

    # Arrows: all 3 detection boxes → AIS matching
    _arrow(ax, 1.4, y_det, 4.0, y_match + bh, color=C["gray"])
    _arrow(ax, 5.9, y_det, 5.25, y_match + bh, color=C["gray"])
    _arrow(ax, 10.4, y_det, 6.5, y_match + bh, color=C["gray"])

    # ── Row 3 right: outcome split ───────────────────────────────────
    # Matched → legal (small, faded)
    _box(ax, 9.5, y_match + 0.6, 2.5, 0.7, "Matched = Legal", C["ais"],
         fontsize=28, alpha=0.5)
    _arrow(ax, 8.0, y_match + 0.5, 9.5, y_match + 0.9, color=C["ais"], lw=1.2)

    # Unmatched → dark (prominent)
    _box(ax, 9.5, y_match - 0.5, 2.5, 0.85, "Unmatched = DARK", C["dark"],
         fontsize=28)
    _arrow(ax, 8.0, y_match + 0.3, 9.5, y_match - 0.1, color=C["dark"], lw=2.0)

    # ── Row 4: Rate computation ──────────────────────────────────────
    y_rate = 1.2
    _box(ax, 1.0, y_rate, 4.5, bh,
         "Dark Fishing Rate\n= (detections + 1) / (coverage + 1)", C["dark"],
         fontsize=28)
    _arrow(ax, 10.75, y_match - 0.5, 3.25, y_rate + bh, color=C["dark"], lw=1.5)

    # ── Row 5: Surge classification ──────────────────────────────────
    y_surge = 1.2
    _box(ax, 7.5, y_surge, 4.8, bh,
         "SURGE = Rate > Cell's\nOwn Historical Median", C["surge"],
         fontsize=31)
    _arrow(ax, 5.5, y_rate + 0.5, 7.5, y_surge + 0.5, color=C["surge"], lw=2.0)

    # ── Result arrow ─────────────────────────────────────────────────
    _box(ax, 13.0, y_surge, 2.5, bh,
         "Surge = 1\nor 0", C["surge"], fontsize=31)
    _arrow(ax, 12.3, y_surge + 0.5, 13.0, y_surge + 0.5, color=C["surge"], lw=2.0)

    # Coverage note at bottom
    ax.text(8.0, -0.2,
            "Each satellite provides independent dark fishing evidence.  "
            "A surge is defined relative to the cell's own baseline -- not a global threshold.",
            ha="center", va="top", fontsize=28, color=C["gray"], style="italic")


def draw_example_and_definition(ax, cell_data):
    """Panel B: Example cell time series + plain language definition."""

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    if cell_data is not None and len(cell_data) >= 10:
        rates = cell_data["sar_rate"].values
        n = len(rates)
        x = np.arange(n)
        median_rate = np.median(rates)
        surge_mask = rates > median_rate
        eez = cell_data.iloc[0].get("eez_name", "")
        lat = cell_data.iloc[0]["cell_ll_lat"]
        lon = cell_data.iloc[0]["cell_ll_lon"]
    else:
        # Synthetic fallback
        np.random.seed(42)
        n = 12
        x = np.arange(n)
        rates = np.array([0.12, 0.35, 0.28, 0.08, 0.42, 0.15,
                          0.31, 0.09, 0.38, 0.22, 0.45, 0.18])
        median_rate = np.median(rates)
        surge_mask = rates > median_rate
        eez, lat, lon = "Example EEZ", -5.0, 108.0

    # Colors for bars
    bar_colors = [C["dark"] if s else "#bdc3c7" for s in surge_mask]
    edge_colors = [C["dark"] if s else "#95a5a6" for s in surge_mask]

    bars = ax.bar(x, rates, color=bar_colors, alpha=0.85, edgecolor=edge_colors,
                  lw=0.8, width=0.7, zorder=3)

    # Median threshold line
    ax.axhline(median_rate, color=C["text"], ls="--", lw=2.0, alpha=0.7, zorder=2)
    ax.text(n - 0.3, median_rate + 0.008,
            f"Cell median = {median_rate:.3f}",
            fontsize=28, ha="right", va="bottom", color=C["text"], fontweight="bold")

    # Shade surge months with light red background
    for i, s in enumerate(surge_mask):
        if s:
            ax.axvspan(i - 0.4, i + 0.4, alpha=0.08, color=C["dark"], zorder=1)

    # Annotate one surge bar and one normal bar
    # Find tallest surge and tallest normal
    surge_idx = np.where(surge_mask)[0]
    normal_idx = np.where(~surge_mask)[0]
    if len(surge_idx) > 0:
        best_surge = surge_idx[np.argmax(rates[surge_idx])]
        ax.annotate("SURGE",
                    xy=(best_surge, rates[best_surge]),
                    xytext=(best_surge + 0.8, rates[best_surge] + 0.04),
                    fontsize=28, fontweight="bold", color=C["dark"],
                    arrowprops=dict(arrowstyle="->", color=C["dark"], lw=1.5),
                    zorder=5)
    if len(normal_idx) > 0:
        best_normal = normal_idx[np.argmin(rates[normal_idx])]
        ax.annotate("Normal",
                    xy=(best_normal, rates[best_normal]),
                    xytext=(best_normal + 0.8, rates[best_normal] + 0.04),
                    fontsize=28, fontweight="bold", color=C["gray"],
                    arrowprops=dict(arrowstyle="->", color=C["gray"], lw=1.2),
                    zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(month_names[:n], fontsize=28)
    ax.set_xlabel("Month (2022)", fontsize=31)
    ax.set_ylabel("SAR Dark Fishing Rate\n(detections per scene)", fontsize=31)
    ax.grid(True, alpha=0.15, axis="y")
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, max(rates) * 1.25)

    # Location label
    n_surge = surge_mask.sum()
    loc_text = f"{eez}" if pd.notna(eez) and len(str(eez)) > 3 else f"({lat:.1f}, {lon:.1f})"
    ax.text(0.02, 0.97,
            f"{loc_text}\n"
            f"{n_surge} surge months out of {n}",
            transform=ax.transAxes, fontsize=28, va="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=C["bg_light"],
                      edgecolor=C["gray"], alpha=0.95))

    # ── Plain language definition box at right side ──────────────────
    # Add a text box inside the axes with the definition
    definition = (
        "What is a dark fishing surge?\n"
        "\n"
        "A surge occurs when the number of\n"
        "untracked vessels detected by satellite\n"
        "in a 0.1-degree ocean cell exceeds that\n"
        "cell's own historical median.\n"
        "\n"
        "Each cell is compared only to itself --\n"
        "a chronically active cell is judged by\n"
        "its own baseline, not a global norm.\n"
        "\n"
        f"Dark bars = rate above median (surge)\n"
        f"Gray bars = rate below median (normal)"
    )
    ax.text(0.98, 0.97, definition,
            transform=ax.transAxes, fontsize=28, va="top", ha="right",
            family="sans-serif", linespacing=1.4,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#fdf2f8",
                      edgecolor=C["surge"], alpha=0.9, lw=1.5))


def main():
    log.info("Generating surge definition figure...")
    cell_data = find_example_cell()

    fig = plt.figure(figsize=(22, 18))
    gs = GridSpec(2, 1, hspace=0.30, height_ratios=[1.0, 0.9])

    # Panel A: Flowchart
    ax_flow = fig.add_subplot(gs[0])
    ax_flow.set_title("A.  From Satellite to Surge: The Detection Pipeline",
                      fontsize=38, fontweight="bold", pad=18, loc="left")
    draw_flowchart(ax_flow)

    # Panel B: Example + definition
    ax_ts = fig.add_subplot(gs[1])
    ax_ts.set_title("B.  Example Cell: Identifying Surge Months",
                    fontsize=38, fontweight="bold", pad=18, loc="left")
    draw_example_and_definition(ax_ts, cell_data)

    fig.suptitle(
        "Defining a Dark Fishing Surge",
        fontsize=38, fontweight="bold", y=0.995,
    )

    out = FIG_DIR / "s3_fig0_surge_definition.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("Saved %s", out.name)


if __name__ == "__main__":
    main()
