#!/usr/bin/env python3
"""Stylized 'How the Simulation Works' figure — schematic, not simulation output.

Three panels on a simple rectangular ocean showing the three mechanisms:
  (a) Pre-incursion: legal fleet fans out from port toward productive waters
  (b) Dark fleet enters: invisible to legal fleet, depletion begins
  (c) Long run: legal fleet retreats toward port, dark fleet holds productive east

Saves PREVIEW to figures/abm_mechanics/ — does NOT overwrite the real figure.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

FIG_DIR = Path("/Users/chrisruano/Research/Thesis_redux/figures/abm_mechanics")

# ── Grid ──────────────────────────────────────────────────────────────────
NROW, NCOL = 12, 20  # 12 rows (north-south), 20 cols (coast → open ocean)

# Productivity gradient: low near coast (west), high offshore (east)
# With a slight vertical hotspot in the center-east
def make_productivity():
    prod = np.zeros((NROW, NCOL))
    for r in range(NROW):
        for c in range(NCOL):
            # Base east-west gradient
            ew = c / (NCOL - 1)  # 0 at coast, 1 at open ocean
            # Slight vertical concentration toward center rows
            center_dist = abs(r - NROW / 2) / (NROW / 2)
            vert = 1.0 - 0.25 * center_dist
            prod[r, c] = ew * vert
    # Normalize to [0.1, 1.0]
    prod = 0.1 + 0.9 * (prod - prod.min()) / (prod.max() - prod.min())
    return prod

PROD = make_productivity()

# Land mask: column 0 is coast (land), rest is ocean
OCEAN = np.ones((NROW, NCOL), dtype=bool)
OCEAN[:, 0] = False  # western edge is land

# Port location: middle of the coast
PORT_R, PORT_C = NROW // 2, 1  # first ocean column, center row

# ── Boat marker ───────────────────────────────────────────────────────────
def _make_boat():
    """Simple boat silhouette: hull + small cabin."""
    verts = [
        (-0.5, 0.0),    # stern waterline
        (-0.4, -0.28),  # stern hull
        (0.35, -0.28),  # bow hull
        (0.55, 0.0),    # bow tip
        (0.35, 0.08),   # deck bow
        (-0.5, 0.08),   # deck stern
        (-0.5, 0.0),    # close hull
        # cabin
        (-0.15, 0.08),
        (-0.15, 0.30),
        (0.08, 0.30),
        (0.08, 0.08),
        (-0.15, 0.08),  # close cabin
    ]
    codes = ([MPath.MOVETO] + [MPath.LINETO] * 5 + [MPath.CLOSEPOLY] +
             [MPath.MOVETO] + [MPath.LINETO] * 3 + [MPath.CLOSEPOLY])
    return MPath(verts, codes)

BOAT = _make_boat()

# ── Colormaps ─────────────────────────────────────────────────────────────
PROD_CMAP = LinearSegmentedColormap.from_list(
    "ocean_prod",
    ["#0d3b66", "#1a6b4a", "#2d9b2d", "#7ecf4f", "#c5e84b"],
)

# ── Hand-placed vessel positions ──────────────────────────────────────────
# Each position is (row, col). Jitter is added at render time.

def _legal_pre():
    """Panel (a): legal fleet fans out from port, concentrated in productive east."""
    positions = []
    # Near port (col 1-3): a few vessels
    for r in range(3, 9):
        positions.append((r, 2))
    # Mid-range (col 4-8): moderate spread
    for r in range(2, 10):
        for c in [4, 5, 6, 7]:
            if (r + c) % 2 == 0:  # every other cell
                positions.append((r, c))
    # Far range / productive east (col 9-15): most vessels
    for r in range(1, 11):
        for c in [9, 10, 11, 12, 13, 14]:
            if (r + c) % 3 != 2:
                positions.append((r, c))
    return positions

def _legal_incursion():
    """Panel (b): legal fleet still present but thinning in far east."""
    positions = []
    # Near port: same
    for r in range(3, 9):
        positions.append((r, 2))
    # Mid-range: same
    for r in range(2, 10):
        for c in [4, 5, 6, 7]:
            if (r + c) % 2 == 0:
                positions.append((r, c))
    # Far east: THINNED — some have left the depleted zone
    for r in range(1, 11):
        for c in [9, 10, 11, 12]:
            if (r + c) % 3 == 0:
                positions.append((r, c))
    # A few stragglers in the far east who haven't realized
    positions.append((4, 14))
    positions.append((7, 13))
    return positions

def _legal_longrun():
    """Panel (c): legal fleet has retreated toward port."""
    positions = []
    # Near port: MORE vessels now (retreated here)
    for r in range(2, 10):
        positions.append((r, 1))
        positions.append((r, 2))
    for r in range(1, 11):
        positions.append((r, 3))
    # Mid-range: still some
    for r in range(3, 9):
        for c in [4, 5, 6]:
            if (r + c) % 2 == 0:
                positions.append((r, c))
    # Far east: almost empty — displaced
    positions.append((5, 8))
    positions.append((3, 7))
    return positions

def _dark_incursion():
    """Panel (b): dark fleet enters from east."""
    return [(2, 17), (4, 18), (6, 16), (8, 17), (10, 18),
            (3, 15), (7, 16), (5, 14)]

def _dark_longrun():
    """Panel (c): dark fleet occupies productive eastern waters."""
    return [(2, 14), (3, 16), (4, 13), (5, 15), (6, 14),
            (7, 16), (8, 13), (9, 15), (4, 17), (7, 12)]


# ── Depletion patterns ────────────────────────────────────────────────────
def _depletion_incursion():
    """Panel (b): moderate depletion in the far east."""
    dep = np.zeros((NROW, NCOL))
    for r in range(NROW):
        for c in range(12, NCOL):
            dep[r, c] = 0.15 + 0.25 * ((c - 12) / (NCOL - 12))
    # Hotspot where dark fleet concentrates
    for r in range(3, 9):
        for c in range(14, 19):
            dep[r, c] = min(dep[r, c] + 0.15, 0.6)
    return dep

def _depletion_longrun():
    """Panel (c): heavy depletion across center and east."""
    dep = np.zeros((NROW, NCOL))
    for r in range(NROW):
        for c in range(8, NCOL):
            base = 0.1 + 0.5 * ((c - 8) / (NCOL - 8))
            dep[r, c] = base
    # Hotspot
    for r in range(2, 10):
        for c in range(12, 19):
            dep[r, c] = min(dep[r, c] + 0.2, 0.8)
    return dep


# ── Rendering ─────────────────────────────────────────────────────────────
def render_panel(ax, legal_pos, dark_pos, depletion, title, subtitle,
                 show_legend=False, show_arrows=False, annotations=None):
    """Render one panel of the stylized grid."""

    ax.set_xlim(-0.5, NCOL + 0.5)
    ax.set_ylim(-0.8, NROW + 0.8)
    ax.set_aspect("equal")
    ax.axis("off")

    # ── Draw cells ──
    for r in range(NROW):
        for c in range(NCOL):
            x, y = c, r
            if not OCEAN[r, c]:
                # Land
                rect = plt.Rectangle((x, y), 1, 1,
                    facecolor="#e8dcc8", edgecolor="#d0c8b8", linewidth=0.5)
                ax.add_patch(rect)
                continue

            # Ocean: productivity color
            color = PROD_CMAP(PROD[r, c])
            rect = plt.Rectangle((x, y), 1, 1,
                facecolor=color, edgecolor="#ffffff", linewidth=0.15, alpha=0.85)
            ax.add_patch(rect)

            # Depletion overlay
            if depletion is not None and depletion[r, c] > 0.03:
                dep_alpha = min(depletion[r, c] * 0.8, 0.65)
                rect_dep = plt.Rectangle((x, y), 1, 1,
                    facecolor="#cc2200", edgecolor="none", alpha=dep_alpha)
                ax.add_patch(rect_dep)

    # ── Port ──
    px, py = PORT_C, PORT_R
    port_rect = plt.Rectangle((px + 0.1, py + 0.1), 0.8, 0.8,
        facecolor="gold", edgecolor="black", linewidth=1.5, zorder=8)
    ax.add_patch(port_rect)
    ax.text(px + 0.5, py - 0.35, "PORT", ha="center", va="top",
            fontsize=7, fontweight="bold", color="#333333", zorder=9)

    # ── Land label ──
    ax.text(0.5, NROW / 2, "COAST", ha="center", va="center",
            fontsize=8, color="#8b7d6b", rotation=90, fontweight="bold")

    # ── Ocean label ──
    ax.text(NCOL - 0.3, NROW / 2, "OPEN\nOCEAN", ha="center", va="center",
            fontsize=7, color="#aaddff", alpha=0.7, fontweight="bold")

    # ── Productivity gradient label ──
    ax.annotate("", xy=(14, -0.4), xytext=(3, -0.4),
                arrowprops=dict(arrowstyle="-|>", color="#2d9b2d",
                                lw=1.5, mutation_scale=12))
    ax.text(8.5, -0.7, "Increasing fish productivity →", ha="center",
            fontsize=6.5, color="#2d9b2d", style="italic")

    # ── Jitter and plot vessels ──
    rng = np.random.RandomState(42)

    if legal_pos:
        lx = [c + 0.5 + rng.uniform(-0.3, 0.3) for r, c in legal_pos]
        ly = [r + 0.5 + rng.uniform(-0.3, 0.3) for r, c in legal_pos]
        ax.scatter(lx, ly, s=45, marker=BOAT, c="#3388dd",
                   edgecolors="white", linewidth=0.5, alpha=0.88, zorder=6,
                   label="Legal fleet")

    if dark_pos:
        dx = [c + 0.5 + rng.uniform(-0.2, 0.2) for r, c in dark_pos]
        dy = [r + 0.5 + rng.uniform(-0.2, 0.2) for r, c in dark_pos]
        ax.scatter(dx, dy, s=110, marker=BOAT, c="#dd2222",
                   edgecolors="white", linewidth=0.8, alpha=0.95, zorder=7,
                   label="Dark fleet")

    # ── Entry arrows ──
    if show_arrows:
        arrow_rows = [2, 5, 8]
        for ar in arrow_rows:
            ax.annotate("", xy=(NCOL - 2.5, ar + 0.5),
                        xytext=(NCOL + 0.3, ar + 0.5),
                        arrowprops=dict(arrowstyle="-|>", color="#dd2222",
                                        lw=2.5, mutation_scale=18))
        ax.text(NCOL + 0.3, 5.5, "Dark fleet\nenters", ha="left", va="center",
                fontsize=7, color="#dd2222", fontweight="bold")

    # ── Title ──
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.text(0.5, 1.02, subtitle, transform=ax.transAxes,
            ha="center", fontsize=8, style="italic", color="#555555", va="bottom")

    # ── Annotation box ──
    if annotations:
        text = "\n".join(annotations)
        ax.text(0.03, 0.97, text, transform=ax.transAxes,
                ha="left", va="top", fontsize=7, fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                          alpha=0.92, edgecolor="#888888", linewidth=0.8),
                zorder=10)

    # ── Legend ──
    if show_legend:
        handles = [
            plt.Line2D([0], [0], marker=BOAT, color="w", markerfacecolor="#3388dd",
                       markeredgecolor="white", markersize=9, label="Legal fleet"),
            plt.Line2D([0], [0], marker=BOAT, color="w", markerfacecolor="#dd2222",
                       markeredgecolor="white", markersize=9, label="Dark fleet"),
            plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="gold",
                       markeredgecolor="black", markersize=8, label="Port"),
            plt.Rectangle((0, 0), 1, 1, facecolor="#cc2200", alpha=0.45,
                           edgecolor="none", label="Stock depletion"),
        ]
        ax.legend(handles=handles, fontsize=7, loc="lower left",
                  framealpha=0.92, borderpad=0.5, handletextpad=0.4)


def main():
    legal_a = _legal_pre()
    legal_b = _legal_incursion()
    legal_c = _legal_longrun()
    dark_b = _dark_incursion()
    dark_c = _dark_longrun()
    dep_b = _depletion_incursion()
    dep_c = _depletion_longrun()

    # Count unique cells occupied
    def n_cells(pos_list):
        return len(set(pos_list))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))

    render_panel(axes[0],
        legal_pos=legal_a, dark_pos=[], depletion=None,
        title="(a) Pre-Incursion Equilibrium",
        subtitle="Legal fleet explores from port toward productive waters",
        show_legend=True,
        annotations=[
            f"Legal vessels:     {len(legal_a)}",
            f"Cells occupied:    {n_cells(legal_a)}",
            f"Dark vessels:       0",
            f"Depleted cells:     0",
        ])

    render_panel(axes[1],
        legal_pos=legal_b, dark_pos=dark_b, depletion=dep_b,
        title="(b) Incursion Active",
        subtitle="Dark fleet enters unseen; depletion begins in productive waters",
        show_arrows=True,
        annotations=[
            f"Legal vessels:     {len(legal_b)}",
            f"Cells occupied:    {n_cells(legal_b)}",
            f"Dark vessels:      {len(dark_b)}",
            f"Depleted cells:    {sum(1 for r in range(NROW) for c in range(NCOL) if dep_b[r,c] > 0.1)}",
        ])

    render_panel(axes[2],
        legal_pos=legal_c, dark_pos=dark_c, depletion=dep_c,
        title="(c) Long Run: Displacement",
        subtitle="Legal fleet retreats toward port; dark fleet holds productive grounds",
        annotations=[
            f"Legal vessels:     {len(legal_c)}",
            f"Cells occupied:    {n_cells(legal_c)}",
            f"Dark vessels:      {len(dark_c)}",
            f"Depleted cells:    {sum(1 for r in range(NROW) for c in range(NCOL) if dep_c[r,c] > 0.1)}",
        ])

    plt.tight_layout(w_pad=1.5)

    out = FIG_DIR / "fig_geo_grid_world_STYLIZED.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
