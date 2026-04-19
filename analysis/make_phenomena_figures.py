"""
Figures illustrating the economic phenomena of dark fishing displacement.

Generates publication-quality figures for the thesis showing:
  1. Impulse response: how AIS margins decay after a dark fishing surge
  2. Event study: average AIS fishing hours around surge events
  3. Global livelihood cost by region
  4. Species vulnerability: which fisheries bear the cost
  5. The cost identity: scatter of CPUE × price × displacement
  6. Surge frequency: temporal pattern of dark fishing intensity

Run:
    python3 -m analysis.make_phenomena_figures
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats as sps

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = Path(__file__).resolve().parent / "output"
OUTPUT.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Consistent palette
PAL = {
    "surge": "#e15759",
    "ais": "#4e79a7",
    "cost": "#e15759",
    "Small pelagics": "#4e79a7",
    "Tuna": "#f28e2b",
    "Crustaceans": "#e15759",
    "Molluscs": "#76b7b2",
    "Demersal": "#59a14f",
    "Other": "#bab0ac",
}

# Region mapping from ISO3
REGIONS = {
    "East Asia": ["CHN", "JPN", "KOR", "TWN", "HKG", "MAC", "MNG"],
    "Southeast Asia": ["IDN", "VNM", "THA", "MYS", "PHL", "MMR", "KHM", "SGP", "BRN", "TLS", "LAO"],
    "South Asia": ["IND", "BGD", "PAK", "LKA", "MDV"],
    "W. & C. Africa": [
        "MAR", "SEN", "MRT", "GHA", "NGA", "CMR", "GAB", "COG", "AGO", "CIV",
        "GNB", "GIN", "SLE", "LBR", "TGO", "BEN", "GNQ", "STP", "CPV", "GMB",
        "COD", "NAM",
    ],
    "E. & S. Africa": [
        "ZAF", "MOZ", "TZA", "KEN", "MDG", "MUS", "SYC", "COM", "SOM", "ERI",
        "DJI", "SDN", "REU",
    ],
    "Europe": [
        "GBR", "NOR", "ISL", "FRO", "ESP", "FRA", "PRT", "ITA", "GRC", "HRV",
        "DEU", "DNK", "SWE", "FIN", "POL", "NLD", "BEL", "IRL", "ROU", "BGR",
        "UKR", "RUS", "TUR", "GEO", "LTU", "LVA", "EST", "MNE", "ALB", "SVN",
        "MLT", "CYP",
    ],
    "Americas": [
        "USA", "CAN", "MEX", "BRA", "ARG", "CHL", "PER", "ECU", "COL", "VEN",
        "PAN", "CRI", "CUB", "DOM", "GTM", "HND", "NIC", "SLV", "BLZ", "JAM",
        "HTI", "TTO", "GUY", "SUR", "URY", "BHS", "BRB", "GRD", "ATG", "KNA",
        "LCA", "VCT", "DMA",
    ],
    "Middle East": [
        "IRQ", "IRN", "SAU", "ARE", "OMN", "YEM", "KWT", "BHR", "QAT", "JOR",
        "ISR", "LBN", "SYR", "EGY", "LBY", "TUN", "DZA",
    ],
    "Oceania": [
        "AUS", "NZL", "PNG", "FJI", "SLB", "VUT", "WSM", "TON", "KIR", "MHL",
        "FSM", "PLW", "NRU", "TUV", "NCL", "PYF", "GUM",
    ],
}

ISO_TO_REGION = {}
for region, isos in REGIONS.items():
    for iso in isos:
        ISO_TO_REGION[iso] = region


def load_data():
    """Load all datasets needed for figures."""
    dfi = pd.read_parquet(PROJECT_ROOT / "dfi_eez_month.parquet")
    dfi = dfi[dfi["min_dist"] == 0].copy()
    dfi["eez_id"] = dfi["eez_id"].astype(int)

    ais = pd.read_parquet(PROJECT_ROOT / "ais_eez_month.parquet")
    ais["eez_id"] = ais["eez_id"].astype(int)

    lc = pd.read_parquet(OUTPUT / "livelihood_cost.parquet")
    sp = pd.read_parquet(OUTPUT / "species_profiles.parquet")
    em = pd.read_parquet(OUTPUT / "effort_margins.parquet")
    cs = pd.read_parquet(OUTPUT / "case_studies.parquet")

    return dfi, ais, lc, sp, em, cs


# -----------------------------------------------------------------------
# Figure 1: Event study — AIS fishing hours around surge events
# -----------------------------------------------------------------------
def fig_event_study(dfi: pd.DataFrame, ais: pd.DataFrame) -> None:
    """Average DESEASONALIZED AIS fishing hours in window [-6, +6] around surge onset.

    Deseasonalization removes the confound that both dark fishing and legal
    fishing peak in the same months (e.g., summer).  After removing seasonal
    means the residual shows the causal displacement signal.
    """
    # Merge
    eez_medians = dfi.groupby("eez_id")["sar_rate"].median().rename("sar_rate_median")
    dfi_s = dfi.merge(eez_medians, on="eez_id")
    dfi_s["surge"] = (dfi_s["sar_rate"] > dfi_s["sar_rate_median"]).astype(int)

    panel = dfi_s.merge(
        ais[["eez_id", "year", "month", "ais_fishing_hours"]],
        on=["eez_id", "year", "month"],
        how="inner",
    ).sort_values(["eez_id", "year", "month"]).reset_index(drop=True)

    # Deseasonalize: subtract EEZ × month-of-year mean
    panel["ais_hours_f"] = panel["ais_fishing_hours"].astype(float)
    month_mean = panel.groupby(["eez_id", "month"])["ais_hours_f"].transform("mean")
    panel["ais_deseas"] = panel["ais_hours_f"] - month_mean

    # Z-score the deseasonalized residual within each EEZ
    eez_stats = panel.groupby("eez_id")["ais_deseas"].agg(["mean", "std"])
    eez_stats.columns = ["deseas_mean", "deseas_std"]
    panel = panel.merge(eez_stats, on="eez_id")
    panel["ais_z"] = (
        (panel["ais_deseas"] - panel["deseas_mean"])
        / panel["deseas_std"].clip(lower=1)
    )

    # Identify surge ONSETS: surge=1 preceded by surge=0
    panel["surge_prev"] = panel.groupby("eez_id")["surge"].shift(1)
    panel["onset"] = ((panel["surge"] == 1) & (panel["surge_prev"] == 0)).astype(int)

    # Build event window: for each onset, gather [-6, +6] months
    onset_rows = panel[panel["onset"] == 1].index.tolist()
    window_data = []
    for idx in onset_rows:
        eez_id = panel.loc[idx, "eez_id"]
        eez_mask = panel["eez_id"] == eez_id
        eez_indices = panel.index[eez_mask].tolist()
        pos = eez_indices.index(idx)
        for offset in range(-6, 7):
            target_pos = pos + offset
            if 0 <= target_pos < len(eez_indices):
                target_idx = eez_indices[target_pos]
                window_data.append({
                    "offset": offset,
                    "ais_z": panel.loc[target_idx, "ais_z"],
                    "eez_id": eez_id,
                })

    wdf = pd.DataFrame(window_data)
    avg = wdf.groupby("offset")["ais_z"].agg(["mean", "sem"]).reset_index()

    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Shade post-surge
    ax.axvspan(-0.5, 6.5, alpha=0.08, color=PAL["surge"], zorder=0)
    y_top = avg["mean"].max() + 1.96 * avg["sem"].max() + 0.02
    ax.annotate("Post-surge", xy=(3, y_top),
                ha="center", fontsize=19, color=PAL["surge"], fontstyle="italic")

    # Plot
    ax.fill_between(
        avg["offset"],
        avg["mean"] - 1.96 * avg["sem"],
        avg["mean"] + 1.96 * avg["sem"],
        alpha=0.2, color=PAL["ais"],
    )
    ax.plot(avg["offset"], avg["mean"], "o-", color=PAL["ais"],
            markersize=7, linewidth=2, zorder=3)

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(0, color=PAL["surge"], linestyle="-", linewidth=1.5, alpha=0.5)

    ax.set_xlabel("Months relative to dark fishing surge onset", fontsize=19)
    ax.set_ylabel("AIS fishing hours (deseasonalized z-score)", fontsize=19)
    ax.set_title("Event study: legal fishing effort around dark fishing surges", fontsize=20)
    ax.set_xticks(range(-6, 7))

    n_events = len(onset_rows)
    n_eezs = wdf["eez_id"].nunique()
    ax.text(0.02, 0.02, f"N = {n_events:,} surge onsets across {n_eezs} EEZs\n(deseasonalized)",
            transform=ax.transAxes, fontsize=19, color="gray")

    fig.tight_layout()
    fig.savefig(OUTPUT / "fig_event_study.png", dpi=200, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_event_study.png (%d events, %d EEZs)", n_events, n_eezs)


# -----------------------------------------------------------------------
# Figure 2: Impulse response — all 7 margins
# -----------------------------------------------------------------------
def fig_impulse_response(em: pd.DataFrame) -> None:
    """Coefficient plot showing how each AIS margin responds at lags 0-3.

    4×2 grid so each panel is legible.
    """
    margin_order = [
        "ais_fishing_hours", "ais_n_vessels", "ais_n_cells_active", "ais_n_days",
        "hours_per_vessel", "hours_per_cell", "vessels_per_cell",
    ]
    labels = {
        "ais_fishing_hours": "Total fishing hours",
        "ais_n_vessels": "Number of vessels",
        "ais_n_cells_active": "Active cells",
        "ais_n_days": "Fishing days",
        "hours_per_vessel": "Hours / vessel",
        "hours_per_cell": "Hours / cell",
        "vessels_per_cell": "Vessels / cell",
    }
    economic = {
        "ais_fishing_hours": "Headline outcome",
        "ais_n_vessels": "Extensive margin: boats leaving",
        "ais_n_cells_active": "Spatial margin: ground shrinks",
        "ais_n_days": "Temporal margin: fewer days",
        "hours_per_vessel": "Intensive margin: each boat fishes less",
        "hours_per_cell": "Spatial intensity: less effort per area",
        "vessels_per_cell": "Crowding: fewer boats per area",
    }

    fig, axes = plt.subplots(4, 2, figsize=(10, 14))
    axes = axes.flatten()

    for i, margin in enumerate(margin_order):
        ax = axes[i]
        sub = em[em["margin"] == margin].sort_values("lag")
        if len(sub) == 0:
            ax.set_visible(False)
            continue

        lags = sub["lag"].values
        betas = sub["beta"].values
        ci_lo = betas - 1.96 * sub["se"].values
        ci_hi = betas + 1.96 * sub["se"].values

        colors = []
        for _, row in sub.iterrows():
            if row["p_value"] < 0.01:
                colors.append(PAL["surge"])
            elif row["p_value"] < 0.05:
                colors.append("#f28e2b")
            else:
                colors.append("#bab0ac")

        ax.bar(lags, betas, color=colors, width=0.55, alpha=0.85, zorder=2)
        ax.errorbar(lags, betas, yerr=[betas - ci_lo, ci_hi - betas],
                    fmt="none", capsize=5, color="black", linewidth=1.2, zorder=3)
        ax.axhline(0, color="gray", linestyle="-", linewidth=0.8, zorder=1)
        ax.set_xlabel("Lag (months)")
        ax.set_xticks(lags)
        ax.set_ylabel("β (Δln)")
        ax.set_title(f"{labels[margin]}", fontsize=19, fontweight="bold")
        ax.text(0.97, 0.03, economic[margin], transform=ax.transAxes,
                fontsize=19, color="gray", ha="right", va="bottom", fontstyle="italic")

    # Hide unused 8th panel, put legend there
    axes[7].set_visible(False)
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=PAL["surge"], label="p < 0.01"),
        Patch(facecolor="#f28e2b", label="p < 0.05"),
        Patch(facecolor="#bab0ac", label="Not significant"),
    ]
    fig.legend(handles=legend_elements, loc="center", fontsize=19,
               frameon=True, fancybox=False, edgecolor="gray",
               bbox_to_anchor=(0.75, 0.08))

    fig.suptitle(
        "How fishermen respond to dark fishing surges:\n"
        "all effort margins decline at lags 1–3",
        fontsize=23, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUTPUT / "fig_impulse_response.png", dpi=200, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_impulse_response.png")


# -----------------------------------------------------------------------
# Figure 3: Regional livelihood cost breakdown
# -----------------------------------------------------------------------
def fig_regional_cost(cs: pd.DataFrame, sp: pd.DataFrame) -> None:
    """Horizontal bar: livelihood cost by region, colored by dominant species."""
    cs_valid = cs[
        cs["avg_annual_revenue_lost"].notna()
        & (cs["avg_annual_revenue_lost"] > 0)
    ].copy()
    cs_valid["region"] = cs_valid["iso_sov"].map(ISO_TO_REGION).fillna("Other")

    # Regional totals
    regional = (
        cs_valid.groupby("region")
        .agg(
            total_cost=("avg_annual_revenue_lost", "sum"),
            n_eezs=("eez_id", "nunique"),
        )
        .sort_values("total_cost", ascending=True)
        .reset_index()
    )

    # Species composition per region (from species profiles)
    sp_with_region = sp.merge(
        cs_valid[["eez_id", "region"]].drop_duplicates(),
        on="eez_id",
        how="inner",
    )
    sp_regional = (
        sp_with_region.groupby(["region", "species_category"])["landed_value_usd"]
        .sum()
        .unstack(fill_value=0)
    )
    sp_regional_pct = sp_regional.div(sp_regional.sum(axis=1), axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6),
                                    gridspec_kw={"width_ratios": [2, 1.2]})

    # Left panel: regional cost bars
    y_pos = range(len(regional))
    ax1.barh(
        y_pos,
        regional["total_cost"].values / 1e9,
        color=PAL["cost"],
        height=0.65,
        alpha=0.85,
    )
    ax1.set_yticks(list(y_pos))
    ax1.set_yticklabels(regional["region"])
    ax1.set_xlabel("Estimated annual livelihood cost ($ billion)", fontsize=19)
    ax1.set_title("Livelihood cost by region", fontsize=20, fontweight="bold")

    # Annotate with EEZ count
    for i, (_, row) in enumerate(regional.iterrows()):
        ax1.text(
            row["total_cost"] / 1e9 + 0.03,
            i,
            f"${row['total_cost'] / 1e9:.1f}B ({row['n_eezs']:.0f} EEZs)",
            va="center", fontsize=19,
        )

    # Right panel: species composition stacked bar per region
    categories = ["Small pelagics", "Tuna", "Crustaceans", "Molluscs", "Demersal", "Other"]
    for region_name in regional["region"]:
        if region_name not in sp_regional_pct.index:
            continue
        idx = regional[regional["region"] == region_name].index[0]
        y = list(y_pos)[idx]
        left = 0
        for cat in categories:
            if cat in sp_regional_pct.columns:
                width = sp_regional_pct.loc[region_name, cat]
                ax2.barh(y, width, left=left, color=PAL.get(cat, "#bab0ac"),
                         height=0.65)
                left += width

    ax2.set_yticks(list(y_pos))
    ax2.set_yticklabels([])
    ax2.set_xlabel("Species composition (by catch value)", fontsize=19)
    ax2.set_title("What they catch", fontsize=20, fontweight="bold")
    ax2.set_xlim(0, 1)
    ax2.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))

    # Legend for species
    from matplotlib.patches import Patch
    patches = [Patch(facecolor=PAL.get(c, "#bab0ac"), label=c) for c in categories]
    ax2.legend(handles=patches, loc="lower right", fontsize=19, frameon=True)

    fig.suptitle(
        "Where dark fishing costs livelihoods — and what's being poached",
        fontsize=23, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT / "fig_regional_cost.png", dpi=200, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_regional_cost.png")


# -----------------------------------------------------------------------
# Figure 4: The cost identity — scatter of CPUE × price vs livelihood cost
# -----------------------------------------------------------------------
def fig_cost_scatter(lc: pd.DataFrame, cs: pd.DataFrame) -> None:
    """Scatter: each EEZ's annual livelihood cost vs its CPUE × price (economic vulnerability)."""
    # Annual average per EEZ
    avg = (
        lc.groupby("eez_id")
        .agg(
            eez_name=("eez_name", "first"),
            iso_sov=("iso_sov", "first"),
            avg_cost=("total_revenue_lost_usd", "mean"),
            cpue=("cpue_tonnes_per_hour", "first"),
            price=("price_usd_per_tonne", "first"),
            baseline_hours=("ais_hours_baseline", "first"),
            n_surges=("n_surge_months", "mean"),
        )
        .reset_index()
    )
    avg = avg[avg["avg_cost"].notna() & (avg["avg_cost"] > 0)].copy()
    avg["vulnerability"] = avg["cpue"] * avg["price"]  # $/hour of fishing lost
    avg["region"] = avg["iso_sov"].map(ISO_TO_REGION).fillna("Other")

    fig, ax = plt.subplots(figsize=(11, 7))

    # Color by region
    region_colors = {
        "East Asia": "#e15759",
        "Southeast Asia": "#f28e2b",
        "South Asia": "#edc948",
        "W. & C. Africa": "#76b7b2",
        "E. & S. Africa": "#59a14f",
        "Europe": "#4e79a7",
        "Americas": "#b07aa1",
        "Middle East": "#ff9da7",
        "Oceania": "#9c755f",
        "Other": "#bab0ac",
    }

    for region, color in region_colors.items():
        sub = avg[avg["region"] == region]
        if len(sub) == 0:
            continue
        # Size: log-scaled baseline hours, with a visible floor
        sizes = np.log1p(sub["baseline_hours"].clip(upper=5e5)) * 8
        sizes = sizes.clip(lower=30)
        ax.scatter(
            sub["vulnerability"] / 1e3,  # $K per hour lost
            sub["avg_cost"] / 1e6,       # $M per year
            s=sizes,
            color=color,
            alpha=0.7,
            label=region,
            edgecolors="white",
            linewidth=0.5,
            zorder=2,
        )

    # Label top EEZs
    top = avg.nlargest(8, "avg_cost")
    for _, row in top.iterrows():
        name = row["iso_sov"] if pd.notna(row["iso_sov"]) else ""
        ax.annotate(
            name,
            (row["vulnerability"] / 1e3, row["avg_cost"] / 1e6),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=19,
            color="black",
        )

    ax.set_xlabel("Economic vulnerability: CPUE × price ($K per fishing hour lost)", fontsize=19)
    ax.set_ylabel("Annual livelihood cost ($ million)", fontsize=19)
    ax.set_title(
        "Why some fisheries lose more: high-value, high-yield waters are hardest hit",
        fontsize=20,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=19, loc="lower right", frameon=True, ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT / "fig_cost_scatter.png", dpi=200, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_cost_scatter.png")


# -----------------------------------------------------------------------
# Figure 5: Global dark fishing intensity over time
# -----------------------------------------------------------------------
def fig_surge_timeline(dfi: pd.DataFrame, ais: pd.DataFrame) -> None:
    """Monthly global dark fishing intensity and fishing effort."""
    # Global aggregates
    dfi_global = (
        dfi.groupby(["year", "month"])
        .agg(
            total_sar_det=("sar_detections", "sum"),
            total_sar_scenes=("sar_scenes", "sum"),
            n_eezs_observed=("eez_id", "nunique"),
        )
        .reset_index()
    )
    dfi_global["sar_rate_global"] = dfi_global["total_sar_det"] / dfi_global["total_sar_scenes"].clip(lower=1)
    dfi_global["date"] = pd.to_datetime(dfi_global[["year", "month"]].assign(day=1))

    ais_global = (
        ais.groupby(["year", "month"])
        .agg(
            total_hours=("ais_fishing_hours", "sum"),
            total_vessels=("ais_n_vessels", "sum"),
        )
        .reset_index()
    )
    ais_global["date"] = pd.to_datetime(ais_global[["year", "month"]].assign(day=1))

    # Merge
    combo = dfi_global.merge(ais_global, on=["year", "month", "date"], how="inner")

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax2 = ax1.twinx()

    # SAR dark detection rate
    ax1.fill_between(
        combo["date"], 0, combo["sar_rate_global"],
        alpha=0.3, color=PAL["surge"], zorder=1,
    )
    ax1.plot(combo["date"], combo["sar_rate_global"], color=PAL["surge"],
             linewidth=1.5, label="Dark fishing rate (SAR)", zorder=2)

    # AIS fishing hours
    ax2.plot(combo["date"], combo["total_hours"] / 1e6, color=PAL["ais"],
             linewidth=1.8, label="Legal fishing (AIS hours)", zorder=3)

    ax1.set_xlabel("Date", fontsize=19)
    ax1.set_ylabel("Dark fishing rate (detections / SAR scene)", fontsize=19, color=PAL["surge"])
    ax2.set_ylabel("Legal fishing effort (million AIS hours / month)", fontsize=19, color=PAL["ais"])

    ax1.tick_params(axis="y", colors=PAL["surge"])
    ax2.tick_params(axis="y", colors=PAL["ais"])

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=19)

    ax1.set_title(
        "Global dark fishing intensity and legal fishing effort, 2017–2024",
        fontsize=20,
    )

    fig.tight_layout()
    fig.savefig(OUTPUT / "fig_surge_timeline.png", dpi=200, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_surge_timeline.png")


# -----------------------------------------------------------------------
# Figure 6: Species-level global vulnerability
# -----------------------------------------------------------------------
def fig_species_vulnerability(sp: pd.DataFrame, cs: pd.DataFrame) -> None:
    """Donut chart: global livelihood cost attributed to each species category."""
    # Weight species profile by livelihood cost
    cs_valid = cs[
        cs["avg_annual_revenue_lost"].notna()
        & (cs["avg_annual_revenue_lost"] > 0)
    ][["eez_id", "avg_annual_revenue_lost"]].copy()

    sp_cost = sp.merge(cs_valid, on="eez_id", how="inner")
    # Cost attributed to each species = livelihood cost × value share
    sp_cost["attributed_cost"] = sp_cost["avg_annual_revenue_lost"] * sp_cost["value_share"]

    global_by_species = (
        sp_cost.groupby("species_category")["attributed_cost"]
        .sum()
        .sort_values(ascending=False)
    )

    # Remove "Other" for cleaner display, but keep track
    other_cost = global_by_species.get("Other", 0)
    display = global_by_species[global_by_species.index != "Other"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: donut chart
    colors = [PAL.get(c, "#bab0ac") for c in display.index]
    wedges, texts, autotexts = ax1.pie(
        display.values,
        labels=display.index,
        colors=colors,
        autopct=lambda pct: f"${pct * global_by_species.sum() / 100 / 1e9:.1f}B",
        startangle=90,
        pctdistance=0.75,
        wedgeprops={"width": 0.5, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 10},
    )
    for t in autotexts:
        t.set_fontsize(9)
    ax1.set_title("Global livelihood cost\nby species category", fontsize=20, fontweight="bold")

    # Center text
    ax1.text(0, 0, f"${global_by_species.sum() / 1e9:.1f}B\ntotal",
             ha="center", va="center", fontsize=23, fontweight="bold")

    # Right: top 15 EEZs, stacked by species
    top_eezs = cs_valid.nlargest(15, "avg_annual_revenue_lost")
    eez_names = sp[["eez_id", "eez_name"]].drop_duplicates("eez_id")
    top_eezs = top_eezs.merge(eez_names, on="eez_id", how="left")

    categories = ["Small pelagics", "Demersal", "Crustaceans", "Tuna", "Molluscs", "Other"]
    y_pos = range(len(top_eezs))
    bottom = np.zeros(len(top_eezs))

    for cat in categories:
        vals = []
        for _, eez_row in top_eezs.iterrows():
            sp_match = sp_cost[
                (sp_cost["eez_id"] == eez_row["eez_id"])
                & (sp_cost["species_category"] == cat)
            ]
            vals.append(sp_match["attributed_cost"].sum() / 1e6 if len(sp_match) > 0 else 0)
        ax2.barh(y_pos, vals, left=bottom, color=PAL.get(cat, "#bab0ac"),
                 label=cat, height=0.65)
        bottom += vals

    labels = []
    for _, row in top_eezs.iterrows():
        name = str(row["eez_name"]) if pd.notna(row["eez_name"]) else "?"
        labels.append(name[:25] + "…" if len(name) > 25 else name)
    ax2.set_yticks(list(y_pos))
    ax2.set_yticklabels(labels, fontsize=19)
    ax2.invert_yaxis()
    ax2.set_xlabel("Attributed livelihood cost ($ million / year)", fontsize=19)
    ax2.set_title("Top 15 affected EEZs\nby species", fontsize=20, fontweight="bold")
    ax2.legend(fontsize=19, loc="lower right")

    fig.suptitle(
        "Which fisheries bear the cost of dark fishing displacement",
        fontsize=23, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT / "fig_species_vulnerability.png", dpi=200, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_species_vulnerability.png")


# -----------------------------------------------------------------------
# Figure 7: Displacement gradient — betas by EEZ size
# -----------------------------------------------------------------------
def fig_displacement_gradient(dfi: pd.DataFrame, ais: pd.DataFrame) -> None:
    """Binscatter: displacement coefficient by EEZ fishing intensity tercile."""
    # Merge DFI + AIS
    eez_medians = dfi.groupby("eez_id")["sar_rate"].median().rename("sar_rate_median")
    dfi_s = dfi.merge(eez_medians, on="eez_id")
    dfi_s["surge"] = (dfi_s["sar_rate"] > dfi_s["sar_rate_median"]).astype(int)

    panel = dfi_s.merge(
        ais[["eez_id", "year", "month", "ais_fishing_hours", "eez_name", "iso_sov"]],
        on=["eez_id", "year", "month"],
        how="inner",
    ).sort_values(["eez_id", "year", "month"]).reset_index(drop=True)

    # Log and diff
    panel["ln_hours"] = np.log(panel["ais_fishing_hours"].astype(float).clip(lower=1))
    panel["dln_hours"] = panel.groupby("eez_id")["ln_hours"].diff()
    panel["dln_hours_lag1"] = panel.groupby("eez_id")["dln_hours"].shift(1)
    panel["surge_lag2"] = panel.groupby("eez_id")["surge"].shift(2)

    # EEZ baseline fishing hours
    baseline = (
        ais[(ais["year"] >= 2017) & (ais["year"] <= 2019)]
        .groupby("eez_id")["ais_fishing_hours"]
        .mean()
        .rename("baseline_hours")
    )
    panel = panel.merge(baseline, on="eez_id", how="left")

    # Assign terciles by baseline hours
    eez_baseline = panel[["eez_id", "baseline_hours"]].drop_duplicates()
    eez_baseline["tercile"] = pd.qcut(
        eez_baseline["baseline_hours"], 3,
        labels=["Small fisheries", "Medium fisheries", "Large fisheries"],
    )
    panel = panel.merge(eez_baseline[["eez_id", "tercile"]], on="eez_id", how="left")

    # Run regression per tercile at lag 2
    mask_base = (
        panel["dln_hours"].notna()
        & panel["surge_lag2"].notna()
        & panel["dln_hours_lag1"].notna()
        & np.isfinite(panel["dln_hours"].values)
        & np.isfinite(panel["dln_hours_lag1"].values)
    )

    results = []
    for tercile_name in ["Small fisheries", "Medium fisheries", "Large fisheries"]:
        mask = mask_base & (panel["tercile"] == tercile_name)
        if mask.sum() < 100:
            continue
        y = panel.loc[mask, "dln_hours"].values
        X = np.column_stack([
            panel.loc[mask, "surge_lag2"].values,
            panel.loc[mask, "dln_hours_lag1"].values,
        ])
        # Demean by EEZ
        eez_codes, _ = pd.factorize(panel.loc[mask, "eez_id"])
        gcnt = np.bincount(eez_codes).astype(float)
        gcnt[gcnt == 0] = 1.0

        y_dm = y.copy()
        gsum = np.bincount(eez_codes, weights=y_dm)
        y_dm -= (gsum / gcnt)[eez_codes]

        X_dm = X.copy().astype(float)
        for c in range(X_dm.shape[1]):
            gs = np.bincount(eez_codes, weights=X_dm[:, c])
            X_dm[:, c] -= (gs / gcnt)[eez_codes]

        beta = np.linalg.lstsq(X_dm, y_dm, rcond=None)[0]
        resid = y_dm - X_dm @ beta
        n = len(y)
        sse = np.sum(resid ** 2)
        mse = sse / (n - 2)
        XtX_inv = np.linalg.inv(X_dm.T @ X_dm)
        se = np.sqrt(np.diag(XtX_inv) * mse)

        results.append({
            "tercile": tercile_name,
            "beta": beta[0],
            "se": se[0],
            "n": n,
            "n_eez": len(np.unique(eez_codes)),
        })

    rdf = pd.DataFrame(results)

    fig, ax = plt.subplots(figsize=(8, 5))
    x_pos = range(len(rdf))
    colors = [PAL["ais"], "#f28e2b", PAL["surge"]]

    bars = ax.bar(x_pos, rdf["beta"], color=colors, width=0.55, alpha=0.85, zorder=2)
    ax.errorbar(x_pos, rdf["beta"],
                yerr=1.96 * rdf["se"],
                fmt="none", capsize=6, color="black", linewidth=1.5, zorder=3)
    ax.axhline(0, color="gray", linestyle="-", linewidth=0.8, zorder=1)

    ax.set_xticks(list(x_pos))
    ax.set_xticklabels(rdf["tercile"], fontsize=19)
    ax.set_ylabel("Displacement coefficient (β, lag 2)", fontsize=19)
    ax.set_title(
        "Displacement effect by fishery size\n"
        "(robust across all size terciles)",
        fontsize=20,
    )

    # Annotate with beta values
    for i, (_, row) in enumerate(rdf.iterrows()):
        sig = "***" if abs(row["beta"] / row["se"]) > 2.58 else ("**" if abs(row["beta"] / row["se"]) > 1.96 else "")
        ax.text(i, row["beta"] - 0.02 * np.sign(row["beta"]),
                f'β = {row["beta"]:.3f}{sig}\n(n={row["n"]:,})',
                ha="center", va="top" if row["beta"] < 0 else "bottom",
                fontsize=19)

    fig.tight_layout()
    fig.savefig(OUTPUT / "fig_displacement_gradient.png", dpi=200, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_displacement_gradient.png")


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    log.info("Generating phenomenon figures...")
    dfi, ais, lc, sp, em, cs = load_data()

    fig_event_study(dfi, ais)
    fig_impulse_response(em)
    fig_regional_cost(cs, sp)
    fig_cost_scatter(lc, cs)
    fig_surge_timeline(dfi, ais)
    fig_species_vulnerability(sp, cs)
    fig_displacement_gradient(dfi, ais)

    log.info("All phenomenon figures saved to %s", OUTPUT)


if __name__ == "__main__":
    main()
