#!/usr/bin/env python3
"""Generate ABM mechanics figures for Section 7.

Figures:
  A) "How the Grid World Works" — 3-panel Guinea simulation snapshots
  B) "Three Archetypes" — 3×2 panel (positions + profit timeseries)
  C) "Emergent Prediction: Spread Buffers Displacement" — ABM vs empirical
  D) "Agent Reasoning Chain" — interpretability flowchart

Usage:
    python3 experiments/spatial_incursion_tests/make_abm_mechanics_figures.py
"""

from __future__ import annotations
import sys, math, random, warnings
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.patheffects as pe
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────
ROOT = Path("/Users/chrisruano/Research/Thesis_redux")
sys.path.insert(0, str(ROOT / "experiments" / "spatial_incursion_tests"))
from replicate_headlines import run_abm_market, ABM_STRUCTURAL

FIG_DIR = ROOT / "figures" / "abm_mechanics"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── Archetype configs (matching archetype_classifier.py) ──────
ARCH = {
    "partition":  {"label": "Chile (Partition)",      "grid": 18, "n_legal": 15, "n_illegal": 10},
    "depletion":  {"label": "Guinea (Depletion)",     "grid": 12, "n_legal": 12, "n_illegal": 10},
    "overwhelm":  {"label": "Philippines (Overwhelm)","grid": 10, "n_legal": 8,  "n_illegal": 20},
}


def make_productivity_grid(grid_size: int, seed: int = 42) -> np.ndarray:
    """Reconstruct productivity grid matching run_abm_market logic."""
    R = C = grid_size
    hrng = random.Random(seed + 42)
    centers = [(hrng.randint(max(2, R // 3), R - 1),
                hrng.randint(max(2, C // 3), C - 1),
                hrng.uniform(0.6, 1.0)) for _ in range(3)]
    sigma = 3.0
    prod = np.zeros((R, C))
    for r in range(R):
        for c in range(C):
            v = 0.05
            for cr, cc, inten in centers:
                v += inten * math.exp(-((r - cr)**2 + (c - cc)**2) / (2 * sigma**2))
            prod[r, c] = v
    prod = (prod - prod.min()) / max(prod.max() - prod.min(), 1e-8)
    return prod


def plot_snapshot(ax, prod, cp, month, gs, title, show_legend=True):
    """Plot productivity heatmap + fleet positions + depletion overlay."""
    ext = [-0.5, gs - 0.5, -0.5, gs - 0.5]
    ax.imshow(prod, cmap="YlGn", alpha=0.9, vmin=0, vmax=1,
              origin="lower", extent=ext)

    # Depletion overlay: cumulative fishing intensity up to this month
    cum = cp[cp.month <= month].groupby(["cell_r", "cell_c"]).agg(
        total=("legal_days", "sum"), dark=("illegal_days", "sum")
    ).reset_index()
    cum["combined"] = cum["total"] + cum["dark"]
    if len(cum) > 0 and cum["combined"].max() > 0:
        dep = np.full((gs, gs), np.nan)
        mx = cum["combined"].max()
        for _, row in cum.iterrows():
            dep[int(row.cell_r), int(row.cell_c)] = row.combined / mx
        ax.imshow(np.ma.masked_invalid(dep), cmap="Reds", alpha=0.4,
                  vmin=0, vmax=1, origin="lower", extent=ext)

    # Fleet positions
    snap = cp[cp.month == month]
    leg = snap[snap.legal_days > 0]
    ill = snap[snap.illegal_days > 0]
    if len(leg) > 0:
        ax.scatter(leg.cell_c, leg.cell_r,
                   s=np.clip(leg.legal_days.values * 6, 40, 350),
                   c="dodgerblue", edgecolors="navy", linewidth=1.2,
                   alpha=0.85, zorder=3, label="Legal fleet")
    if len(ill) > 0:
        ax.scatter(ill.cell_c, ill.cell_r,
                   s=np.clip(ill.illegal_days.values * 6, 40, 350),
                   c="red", edgecolors="darkred", linewidth=1.2,
                   alpha=0.85, zorder=3, label="Dark fleet")

    # Dock
    ax.plot(0, 0, "s", color="gold", markersize=18,
            markeredgecolor="black", markeredgewidth=2.5, zorder=5)

    ax.set_title(title, fontsize=50, fontweight="bold")
    ax.set_xlim(-0.5, gs - 0.5)
    ax.set_ylim(-0.5, gs - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    if show_legend:
        ax.legend(fontsize=42, loc="upper left", framealpha=0.9)


# ================================================================
# FIGURE A: How the Grid World Works
# ================================================================
def make_figure_a():
    print("Figure A: How the Grid World Works...")
    cfg = ARCH["depletion"]
    gs, seed = cfg["grid"], 42
    inc = 6  # dark fleet enters at month 6
    schedule = [0.0] * inc + [0.6] * (36 - inc)

    res = run_abm_market(
        n_legal=cfg["n_legal"], n_illegal=cfg["n_illegal"],
        grid_size=gs, dark_rate_schedule=schedule,
        seed=seed, total_months=36, days_per_month=12
    )
    cp = res["cell_panel"]
    prod = make_productivity_grid(gs, seed)

    fig, axes = plt.subplots(1, 3, figsize=(36, 14))
    snaps = [
        (4, "Month 5: Pre-Incursion\nEquilibrium"),
        (9, "Month 10: Incursion Active\n(4 months post-entry)"),
        (30, "Month 30: Long Run\n(24 months post-entry)"),
    ]
    for i, (m, t) in enumerate(snaps):
        plot_snapshot(axes[i], prod, cp, m, gs, t, show_legend=(i == 0))

    # Dock annotation
    axes[0].annotate("Dock\n(return constraint)", (0, 0), (3, 2.5),
                     fontsize=44, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color="black", lw=2.5),
                     zorder=10)

    notes = [
        "Legal fleet explores from dock.\nDock proximity limits range.",
        "Dark fleet enters far corner,\ninvisible to legal vessels.",
        "Overlap \u2192 depletion \u2192 legal\nfleet retreats toward dock.",
    ]
    for ax, note in zip(axes, notes):
        ax.text(0.5, -0.08, note, transform=ax.transAxes,
                ha="center", fontsize=42, style="italic", va="top")

    fig.suptitle("How the Grid World Works (Guinea / Depletion Archetype, 12\u00d712 grid)",
                 fontsize=52, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = FIG_DIR / "fig_a_grid_world.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  \u2192 {path}")


# ================================================================
# FIGURE B: Three Archetypes
# ================================================================
def make_figure_b():
    print("Figure B: Three Archetypes...")
    arch_order = ["partition", "depletion", "overwhelm"]
    labels = [
        "Chile (Partition)\n18\u00d718, 15 legal vs 10 dark",
        "Guinea (Depletion)\n12\u00d712, 12 legal vs 10 dark",
        "Philippines (Overwhelm)\n10\u00d710, 8 legal vs 20 dark",
    ]
    inc = 6
    fig, axes = plt.subplots(3, 2, figsize=(32, 32),
                             gridspec_kw={"width_ratios": [1, 1.2]})

    for row, (arch, label) in enumerate(zip(arch_order, labels)):
        cfg = ARCH[arch]
        gs, seed = cfg["grid"], 42
        schedule = [0.0] * inc + [0.6] * (36 - inc)

        res = run_abm_market(
            n_legal=cfg["n_legal"], n_illegal=cfg["n_illegal"],
            grid_size=gs, dark_rate_schedule=schedule,
            seed=seed, total_months=36, days_per_month=12
        )
        cp = res["cell_panel"]
        mr = pd.DataFrame(res["month_records"])
        prod = make_productivity_grid(gs, seed)

        # Col 1: spatial snapshot at month 24
        plot_snapshot(axes[row, 0], prod, cp, 24, gs, label,
                      show_legend=(row == 0))

        # Col 2: legal revenue time series
        ax2 = axes[row, 1]
        ax2.plot(mr["month"], mr["legal_revenue"], color="dodgerblue",
                 linewidth=3, label="Legal revenue")
        ax2.axvline(x=inc, color="red", linestyle="--", linewidth=2.5,
                    alpha=0.8, label="Dark fleet enters")
        ax2.axvspan(0, inc, alpha=0.04, color="green")
        ax2.axvspan(inc, 36, alpha=0.04, color="red")

        # Displacement annotation
        pre = mr[mr.month < inc]["legal_revenue"].mean()
        post = mr[mr.month >= inc + 6]["legal_revenue"].mean()
        if pre > 0:
            pct = (post / pre - 1) * 100
            ax2.text(0.95, 0.1, f"\u0394 revenue: {pct:+.0f}%",
                     transform=ax2.transAxes, ha="right", fontsize=44,
                     fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.3",
                               facecolor="lightyellow", alpha=0.9))
        ax2.set_ylabel("Legal Revenue", fontsize=44)
        ax2.legend(fontsize=42, loc="upper right")
        ax2.set_xlim(0, 35)
        if row == 2:
            ax2.set_xlabel("Month", fontsize=44)

    fig.suptitle("Three Archetypes \u2014 Same 3 Mechanisms, Same 8 Parameters.\n"
                 "Only fleet size and grid geometry differ.",
                 fontsize=52, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = FIG_DIR / "fig_b_three_archetypes.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  \u2192 {path}")


# ================================================================
# FIGURE C: Emergent Prediction — Spread Buffers Displacement
# ================================================================
def make_figure_c():
    print("Figure C: Emergent Prediction...")
    fig, (ax_abm, ax_emp) = plt.subplots(1, 2, figsize=(16, 7))

    # ── LEFT: ABM scatter ──────────────────────────────────────
    inc = 6
    n_seeds = 6
    points = []

    for arch, cfg in ARCH.items():
        for pol_label, sig in [("Greedy", 0.0), ("Informed", 0.3)]:
            for seed in range(42, 42 + n_seeds):
                schedule = [0.0] * inc + [0.6] * (36 - inc)
                res = run_abm_market(
                    n_legal=cfg["n_legal"], n_illegal=cfg["n_illegal"],
                    grid_size=cfg["grid"], dark_rate_schedule=schedule,
                    seed=seed, total_months=36, days_per_month=12,
                    signal_strength=sig
                )
                cp = res["cell_panel"]
                mr = pd.DataFrame(res["month_records"])

                n_explored = len(
                    cp[cp.legal_days > 0][["cell_r", "cell_c"]].drop_duplicates()
                )
                pre = mr[(mr.month >= 2) & (mr.month < inc)]["legal_revenue"].mean()
                post = mr[(mr.month >= 18) & (mr.month <= 35)]["legal_revenue"].mean()
                disp = (post - pre) / max(pre, 1) * 100 if pre > 0 else 0

                points.append({"archetype": arch, "policy": pol_label,
                               "cells": n_explored, "displacement": disp})

    pts = pd.DataFrame(points)
    colors = {"partition": "#1f77b4", "depletion": "#ff7f0e", "overwhelm": "#d62728"}
    names = {"partition": "Chile", "depletion": "Brazil", "overwhelm": "Philippines"}
    markers = {"Greedy": "o", "Informed": "D"}

    for arch in ARCH:
        for pol in ["Greedy", "Informed"]:
            s = pts[(pts.archetype == arch) & (pts.policy == pol)]
            ax_abm.scatter(s.cells, s.displacement, c=colors[arch],
                           marker=markers[pol], s=120, alpha=0.7,
                           edgecolors="white", linewidth=0.4,
                           label=f"{names[arch]} ({pol})")

    # Fit line
    x, y = pts.cells.values.astype(float), pts.displacement.values.astype(float)
    m, b = np.polyfit(x, y, 1)
    xl = np.linspace(x.min(), x.max(), 100)
    ax_abm.plot(xl, b + m * xl, "k--", lw=2.5, alpha=0.7)
    r = np.corrcoef(x, y)[0, 1]
    ax_abm.text(0.97, 0.97, f"r = {r:.2f}", transform=ax_abm.transAxes,
                ha="right", va="top", fontsize=20, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="white", edgecolor="gray", alpha=0.85))

    ax_abm.set_xlabel("Cells Explored by Legal Fleet", fontsize=23)
    ax_abm.set_ylabel("Legal Revenue Change (%)", fontsize=23)
    ax_abm.set_title("(a)  ABM: Exploration buffers displacement",
                      fontsize=23, fontweight="bold", loc="left")
    ax_abm.legend(fontsize=11, loc="lower right", ncol=2, framealpha=0.9)
    ax_abm.axhline(y=0, color="gray", linestyle=":", alpha=0.5)
    ax_abm.tick_params(axis="both", labelsize=20)
    ax_abm.grid(axis="y", alpha=0.15)

    # ── RIGHT: Empirical panel ─────────────────────────────────
    print("  Loading empirical data...")
    ais = pd.read_parquet(ROOT / "ais_eez_month.parquet")
    dark = pd.read_parquet(ROOT / "dark_detections_eez_month.parquet")

    panel = ais.merge(
        dark[["eez_id", "year", "month", "total_dark_detections"]],
        on=["eez_id", "year", "month"], how="left"
    )
    panel["total_dark_detections"] = panel["total_dark_detections"].fillna(0)
    for col in ["ais_n_cells_active", "total_dark_detections", "ais_fishing_hours"]:
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")

    panel["log_ais_hrs"] = np.log(panel["ais_fishing_hours"].clip(lower=1))
    panel = panel.sort_values(["eez_id", "year", "month"]).reset_index(drop=True)
    panel["d_log_ais_hrs"] = panel.groupby("eez_id")["log_ais_hrs"].diff()
    panel["d_cells"] = panel.groupby("eez_id")["ais_n_cells_active"].diff()

    eez_p75 = panel.groupby("eez_id")["total_dark_detections"].transform(
        lambda x: x.quantile(0.75))
    panel["dark_surge"] = (panel["total_dark_detections"] > eez_p75).astype(float)
    panel["dark_surge_lag1"] = panel.groupby("eez_id")["dark_surge"].shift(1)

    # Filter EEZs with sufficient data
    eez_stats = panel.groupby("eez_id").agg(
        mean_dark=("total_dark_detections", "mean"),
        mean_ais=("ais_fishing_hours", "mean"),
    ).reset_index()
    good = eez_stats[(eez_stats.mean_dark > 0) & (eez_stats.mean_ais > 100)].eez_id
    sub = panel[panel.eez_id.isin(good)].copy()
    sub = sub.dropna(subset=["dark_surge_lag1", "d_log_ais_hrs", "d_cells"])

    # Run spread-buffer regression (replicates validate_abm_expanded.py 7b)
    reg_sub = sub.copy()
    reg_sub["d_cells_z"] = ((reg_sub["d_cells"] - reg_sub["d_cells"].mean())
                            / max(reg_sub["d_cells"].std(), 1))
    X_reg = np.column_stack([
        np.ones(len(reg_sub)),
        reg_sub["dark_surge_lag1"].values,
        reg_sub["dark_surge_lag1"].values * reg_sub["d_cells_z"].values,
    ])
    y_reg = reg_sub["d_log_ais_hrs"].values
    reg_model = sm.OLS(y_reg, X_reg).fit(
        cov_type="cluster", cov_kwds={"groups": reg_sub["eez_id"].values})
    interaction_t = reg_model.tvalues[2]
    interaction_p = reg_model.pvalues[2]
    print(f"  Spread interaction: t={interaction_t:.2f}, p={interaction_p:.4f}")

    # Tercile bar chart: post-surge observations only
    post_surge = sub[sub.dark_surge_lag1 == 1].copy()
    n_eezs = post_surge.eez_id.nunique()
    print(f"  {len(post_surge):,} post-surge obs, {n_eezs} EEZs")

    try:
        post_surge["spread_tercile"] = pd.qcut(
            post_surge["d_cells"], 3,
            labels=["Low\nSpread", "Mid\nSpread", "High\nSpread"],
            duplicates="drop")
    except ValueError:
        q33, q67 = post_surge["d_cells"].quantile([0.33, 0.67])
        post_surge["spread_tercile"] = pd.cut(
            post_surge["d_cells"],
            bins=[-np.inf, q33, q67, np.inf],
            labels=["Low\nSpread", "Mid\nSpread", "High\nSpread"])

    ts = post_surge.groupby("spread_tercile", observed=True)["d_log_ais_hrs"].agg(
        ["mean", "sem", "count"]).reset_index()

    bar_colors = ["#d62728", "#ff7f0e", "#2ca02c"]
    bars = ax_emp.bar(ts["spread_tercile"], ts["mean"] * 100,
                      yerr=ts["sem"] * 100 * 1.96, capsize=8,
                      color=bar_colors, edgecolor="black",
                      linewidth=1.5, alpha=0.85, width=0.6)

    ax_emp.axhline(y=0, color="gray", linestyle=":", alpha=0.5)
    ax_emp.set_ylabel("\u0394log(AIS Hours) After Surge (\u00d7100)", fontsize=23)
    ax_emp.set_title(f"(b)  Empirical: {n_eezs} EEZs, 2017\u20132024",
                      fontsize=23, fontweight="bold", loc="left")

    p_str = f"p < 0.0001" if interaction_p < 0.0001 else f"p = {interaction_p:.4f}"
    ax_emp.text(0.97, 0.03,
                f"Spread \u00d7 Surge interaction:\nt = {interaction_t:.2f}, {p_str}",
                transform=ax_emp.transAxes, ha="right", va="bottom",
                fontsize=20,
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="white", edgecolor="gray", alpha=0.85))
    ax_emp.tick_params(axis="both", labelsize=20)
    ax_emp.grid(axis="y", alpha=0.15)

    fig.tight_layout(w_pad=3)
    path = FIG_DIR / "fig_c_spread_buffers.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  \u2192 {path}")


# ================================================================
# FIGURE D: Agent Reasoning Chain
# ================================================================
def make_figure_d():
    """Flowchart: 4-agent reasoning chain for fuel_subsidy_china."""
    print("Figure D: Agent Reasoning Chain...")

    fig, ax = plt.subplots(figsize=(32, 26))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 20)
    ax.axis("off")

    def add_box(x, y, w, h, color):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2",
                             facecolor=color, edgecolor="black",
                             linewidth=2.5, zorder=1)
        ax.add_patch(box)

    # ── INPUT ──
    add_box(3.1, 17.0, 15.7, 2.2, "#e8eaf6")
    ax.text(11.0, 18.8, "SCENARIO INPUT", ha="center", va="top",
            fontsize=48, fontweight="bold")
    ax.text(11.0, 17.25,
            "China removes DWF fuel subsidies ($7B/yr). "
            "54% of high-seas fishing unprofitable.\n"
            "EEZ: Guinea \u2014 Chinese DWF accounts for 57% of fishing effort.",
            ha="center", va="bottom", fontsize=44)

    # ── STAKEHOLDERS (row) ──
    sy, sh = 11.0, 4.7

    # Legal Fisher
    add_box(0.3, sy, 6.6, sh, "#c8e6c9")
    ax.text(3.6, sy + sh - 0.25, "LEGAL FISHING CAPTAIN",
            ha="center", va="top", fontsize=44, fontweight="bold")
    ax.text(3.6, sy + 0.25,
            "Action: Increase (+15%)\n\n"
            "\"Less competition from Chinese\n"
            "fleet \u2192 more fish, better CPUE.\n"
            "Legal fleet expands into vacated\n"
            "Chinese fishing grounds.\"",
            ha="center", va="bottom", fontsize=44)

    # IUU Operator
    add_box(7.7, sy, 6.6, sh, "#ffcdd2")
    ax.text(11.0, sy + sh - 0.25, "IUU OPERATOR",
            ha="center", va="top", fontsize=44, fontweight="bold")
    ax.text(11.0, sy + 0.25,
            "Action: Increase (+10%)\n\n"
            "\"Chinese fleet exits \u2192 vacuum.\n"
            "Other dark fleets fill the gap.\n"
            "Reduced monitoring presence\n"
            "lowers detection risk.\"",
            ha="center", va="bottom", fontsize=44)

    # Enforcement
    add_box(15.1, sy, 6.6, sh, "#fff9c4")
    ax.text(18.4, sy + sh - 0.25, "ENFORCEMENT COMMANDER",
            ha="center", va="top", fontsize=44, fontweight="bold")
    ax.text(18.4, sy + 0.25,
            "Patrol change: No change (0%)\n"
            "Capacity gap: Severe\n\n"
            "\"Guinea's patrol capacity is\n"
            "unchanged by this policy.\n"
            "Cannot respond to fleet shifts.\"",
            ha="center", va="bottom", fontsize=44)

    # ── ANALYST OVERRIDE ──
    add_box(2.4, 5.0, 17.3, 5.0, "#e1bee7")
    ax.text(11.0, 9.75,
            "POLICY ANALYST (Synthesizer) \u2014 OVERRIDE",
            ha="center", va="top", fontsize=48, fontweight="bold",
            color="#4a148c")
    ax.text(11.0, 5.25,
            "Direction: DECREASE (\u221249%)\n\n"
            "\"The IUU Operator predicts a vacuum, but Finding #11 applies: "
            "net effect = departing fleet's share.\n"
            "Chinese DWF = 57% of Guinea fishing. "
            "Subsidy removal makes 86% of that unprofitable.\n"
            "First-order arithmetic: 57% \u00d7 86% \u2248 49% net departure. "
            "Vacuum effects (Finding #10) are secondary\n"
            "because Chinese DWF dominates so heavily that "
            "replacement fleet capacity is insufficient.\"",
            ha="center", va="bottom", fontsize=44)

    # ── GROUND TRUTH ──
    add_box(5.5, 1.2, 11.0, 2.7, "#c8e6c9")
    ax.text(11.0, 3.58, "GROUND TRUTH", ha="center", va="top",
            fontsize=48, fontweight="bold")
    ax.text(11.0, 1.42,
            "Direction: DECREASE (\u221240%)\n"
            "Predicted: \u221249%  |  Actual: \u221240%  |  "
            "Error: 9pp  |  CORRECT",
            ha="center", va="bottom", fontsize=44)

    # ── ARROWS ──
    akw = dict(arrowstyle="-|>", color="#333333", lw=2.5)

    # Input bottom → stakeholder tops
    for tx, sx_off in [(3.6, -2), (11.0, 0), (18.4, 2)]:
        ax.annotate("", xy=(tx, sy + sh + 0.08),
                    xytext=(11.0 + sx_off * 0.5, 16.92),
                    arrowprops=akw)

    # Stakeholder bottoms → analyst top
    for sx in [3.6, 11.0, 18.4]:
        ax.annotate("", xy=(11.0, 10.08),
                    xytext=(sx, sy - 0.08),
                    arrowprops=akw)

    # Analyst bottom → ground truth top
    ax.annotate("", xy=(11.0, 3.92),
                xytext=(11.0, 4.92),
                arrowprops=akw)

    # ── OVERRIDE HIGHLIGHT ──
    ax.annotate(
        "Analyst applies fleet composition\n"
        "arithmetic from Finding #11,\n"
        "overriding IUU Operator's\n"
        "vacuum logic",
        xy=(19.2, 7.5), xytext=(21.2, 13.0),
        fontsize=44, fontweight="bold", color="#7b1fa2",
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color="#7b1fa2", lw=4.0,
                        connectionstyle="arc3,rad=-0.3"))

    ax.set_title("Agent Reasoning Chain \u2014 fuel_subsidy_china Scenario",
                 fontsize=52, fontweight="bold", pad=15)
    plt.tight_layout()
    path = FIG_DIR / "fig_d_reasoning_chain.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  \u2192 {path}")


# ================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("ABM MECHANICS FIGURES FOR SECTION 7")
    print("=" * 70)
    make_figure_a()
    make_figure_b()
    make_figure_c()
    make_figure_d()
    print(f"\nDone! All 4 figures saved to {FIG_DIR}")
