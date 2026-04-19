#!/usr/bin/env python3
"""
make_section5_figures.py
========================
Generate publication-quality figures for Section 5: The Price and Revenue Channel.

Figures saved to figures/s5_*.png

Usage:
    python3 make_section5_figures.py
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats as sps

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent
FIGURES = PROJECT_ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---- Shared style --------------------------------------------------------

COLORS = {
    "salmon": "#E74C3C",
    "shrimp": "#F39C12",
    "fishmeal": "#8B4513",
    "dfi": "#C0392B",
    "ais": "#2980B9",
    "catch": "#27AE60",
    "price": "#8E44AD",
    "revenue": "#E67E22",
    "dark": "#34495E",
    "accent": "#1ABC9C",
    "null": "#95A5A6",
    "sig": "#2ECC71",
    "grid": "#ECF0F1",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 15,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---- Data loading ---------------------------------------------------------

def load_fred_prices():
    """Load FRED/IMF benchmark fish prices."""
    salmon = pd.read_csv(PROJECT_ROOT / "prices" / "salmon_monthly.csv")
    shrimp = pd.read_csv(PROJECT_ROOT / "prices" / "shrimp_monthly.csv")
    fishmeal = pd.read_csv(PROJECT_ROOT / "prices" / "fishmeal_monthly.csv")
    salmon["date"] = pd.to_datetime(salmon["observation_date"])
    shrimp["date"] = pd.to_datetime(shrimp["observation_date"])
    fishmeal["date"] = pd.to_datetime(fishmeal["observation_date"])
    prices = salmon[["date"]].copy()
    prices["salmon_usd_kg"] = salmon["PSALMUSDM"].values
    prices["shrimp_usd_kg"] = shrimp["PSHRIUSDM"].values
    prices["fishmeal_usd_mt"] = fishmeal["PFISHUSDM"].values
    prices["year"] = prices["date"].dt.year
    prices["month"] = prices["date"].dt.month
    prices = prices[(prices.year >= 2017) & (prices.year <= 2024)].copy()
    return prices.sort_values("date").reset_index(drop=True)


def load_global_dfi():
    """Global monthly DFI aggregates."""
    dfi = pd.read_parquet(PROJECT_ROOT / "dfi_eez_month.parquet")
    dfi = dfi[dfi["min_dist"] == 0].copy()
    global_dfi = dfi.groupby(["year", "month"]).agg(
        dfi_mean_global=("dfi_mean", "mean"),
        sar_detections_total=("sar_detections", "sum"),
        sar_scenes_total=("sar_scenes", "sum"),
        viirs_detections_total=("viirs_detections", "sum"),
        viirs_coverage_total=("viirs_coverage", "sum"),
        n_eezs=("eez_id", "nunique"),
    ).reset_index()
    global_dfi["sar_rate_global"] = (
        global_dfi["sar_detections_total"]
        / global_dfi["sar_scenes_total"].replace(0, np.nan)
    )
    return global_dfi


def load_global_ais():
    """Global AIS fishing hours."""
    ais = pd.read_parquet(PROJECT_ROOT / "ais_eez_month.parquet")
    return ais.groupby(["year", "month"]).agg(
        ais_fishing_hours=("ais_fishing_hours", "sum"),
    ).reset_index()


# ---- Figure 1: Global prices + DFI time series ---------------------------

def fig1_global_timeseries():
    """Three-panel time series: global fish prices, DFI, AIS hours."""
    prices = load_fred_prices()
    global_dfi = load_global_dfi()
    global_ais = load_global_ais()
    panel = prices.merge(global_dfi, on=["year", "month"], how="inner")
    panel = panel.merge(global_ais, on=["year", "month"], how="left")

    fig, axes = plt.subplots(3, 1, figsize=(28, 21), sharex=True)

    # A: Fish commodity prices
    ax = axes[0]
    ax.plot(panel.date, panel.salmon_usd_kg, color=COLORS["salmon"],
            lw=2, label="Salmon (USD/kg)")
    ax.plot(panel.date, panel.shrimp_usd_kg, color=COLORS["shrimp"],
            lw=2, label="Shrimp (USD/kg)")
    ax.set_ylabel("Price (USD/kg)")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.set_title("A.  Global Fish Commodity Prices (IMF/FRED Benchmarks)",
                 fontweight="bold", loc="left")
    ax.grid(alpha=0.2)
    ax2 = ax.twinx()
    ax2.plot(panel.date, panel.fishmeal_usd_mt, "--",
             color=COLORS["fishmeal"], lw=1.5, alpha=0.7,
             label="Fish Meal (USD/mt)")
    ax2.set_ylabel("Fish Meal (USD/mt)", color=COLORS["fishmeal"])
    ax2.tick_params(axis="y", labelcolor=COLORS["fishmeal"])
    ax2.legend(loc="upper right", framealpha=0.9)
    ax2.spines["right"].set_visible(True)

    # B: Global DFI
    ax = axes[1]
    ax.plot(panel.date, panel.dfi_mean_global, color=COLORS["dfi"], lw=2,
            label="Mean DFI across EEZs")
    ax.fill_between(panel.date, 0, panel.dfi_mean_global,
                    alpha=0.15, color=COLORS["dfi"])
    ax.set_ylabel("Mean DFI (z-score)")
    ax.set_title("B.  Global Dark Fishing Intensity (monthly average across 275 EEZs)",
                 fontweight="bold", loc="left")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.2)

    # C: AIS fishing hours
    ax = axes[2]
    if "ais_fishing_hours" in panel.columns:
        ax.plot(panel.date, panel.ais_fishing_hours / 1e6,
                color=COLORS["ais"], lw=2)
        ax.fill_between(panel.date, 0, panel.ais_fishing_hours / 1e6,
                        alpha=0.15, color=COLORS["ais"])
    ax.set_ylabel("Million fishing hours")
    ax.set_title("C.  Global AIS Fishing Hours (legal fleet proxy)",
                 fontweight="bold", loc="left")
    ax.grid(alpha=0.2)

    fig.suptitle(
        "Global Fish Prices and Dark Fishing: No Detectable Comovement",
        fontsize=53, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "s5_fig1_global_timeseries.png")
    plt.close()
    log.info("Saved s5_fig1_global_timeseries.png")


# ---- Figure 2: Global null regression results ----------------------------

def fig2_global_null():
    """Lag profile of global price regressions -- showing the null at every lag."""
    results = pd.read_parquet(PROJECT_ROOT / "price_regression_results.parquet")

    fig, axes = plt.subplots(1, 3, figsize=(31, 10))
    price_labels = ["Salmon", "Shrimp", "Fish Meal"]
    dfi_measure = "% EEZs with surge (deseas)"

    for j, price in enumerate(price_labels):
        ax = axes[j]
        sub = results[
            (results.price == price) &
            (results.dfi_measure == dfi_measure)
        ].sort_values("lag")
        if len(sub) == 0:
            continue

        ax.bar(sub.lag, sub.beta, yerr=1.96 * sub.se,
               color=COLORS["null"], alpha=0.7, capsize=4,
               edgecolor="gray", linewidth=0.5, error_kw=dict(lw=1.2))
        ax.axhline(0, color="black", lw=0.8)

        for _, row in sub.iterrows():
            y_pos = row.beta + 1.96 * row.se + 0.01
            if row.beta < 0:
                y_pos = row.beta - 1.96 * row.se - 0.015
            ax.text(row.lag, y_pos, f"p={row.p_value:.2f}",
                    ha="center", fontsize=36, color="gray")

        ax.set_xlabel("Lag (months)")
        ax.set_ylabel(r"$\beta$ on $\Delta$log(price)")
        ax.set_title(price, fontweight="bold")
        ax.set_xticks(range(7))
        ax.grid(alpha=0.2, axis="y")

    fig.suptitle(
        "Global Fish Prices Do Not Respond to Dark Fishing Surges\n"
        r"$\Delta$log(price)$_t$ = $\beta \cdot$ Surge%$_{t-k}$ + $\gamma \cdot \Delta$log(price)$_{t-1}$ + $\varepsilon_t$"
        "   (all p > 0.28)",
        fontsize=48, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(FIGURES / "s5_fig2_global_null.png")
    plt.close()
    log.info("Saved s5_fig2_global_null.png")


# ---- Figure 3: Comtrade unit values by DFI exposure ----------------------

def fig3_comtrade_unit_values():
    """Country-level fish export unit values, high-DFI vs low-DFI countries."""
    ct = pd.read_parquet(PROJECT_ROOT / "prices" / "comtrade_dfi_panel.parquet")
    country_dfi = ct.groupby("reporter_iso")["dfi_mean"].mean()
    dfi_median = country_dfi.median()
    ct["high_dfi_country"] = ct.reporter_iso.map(
        lambda x: country_dfi.get(x, 0) > dfi_median
    )

    monthly = ct.groupby(["year", "month", "high_dfi_country"]).agg(
        mean_uv=("unit_value", "median"),
        n_obs=("unit_value", "count"),
    ).reset_index()
    monthly["date"] = pd.to_datetime(
        monthly.year.astype(str) + "-" + monthly.month.astype(str).str.zfill(2) + "-01"
    )

    fig, axes = plt.subplots(1, 2, figsize=(31, 13))

    # A: Time series
    ax = axes[0]
    for is_high, label, color in [(True, "High-DFI countries", COLORS["dfi"]),
                                   (False, "Low-DFI countries", COLORS["ais"])]:
        sub = monthly[monthly.high_dfi_country == is_high].sort_values("date")
        ax.plot(sub.date, sub.mean_uv, color=color, lw=2, label=label, alpha=0.85)

    ax.set_ylabel("Median export unit value (USD/kg)")
    ax.set_xlabel("")
    ax.set_title("A.  Fish Export Unit Values Over Time",
                 fontweight="bold", loc="left")
    ax.legend(framealpha=0.9)
    ax.grid(alpha=0.2)

    # B: Cross-section scatter
    ax = axes[1]
    country_stats = ct.groupby("reporter_iso").agg(
        mean_uv=("unit_value", "median"),
        mean_dfi=("dfi_mean", "mean"),
        n_obs=("unit_value", "count"),
    ).reset_index()
    country_stats = country_stats[country_stats.n_obs >= 12]

    ax.scatter(country_stats.mean_dfi, np.log(country_stats.mean_uv + 0.01),
               s=np.clip(country_stats.n_obs / 5, 10, 150),
               alpha=0.6, color=COLORS["dark"], edgecolor="white", linewidth=0.5)

    mask = np.isfinite(country_stats.mean_dfi) & np.isfinite(np.log(country_stats.mean_uv + 0.01))
    x = country_stats.mean_dfi[mask].values
    y = np.log(country_stats.mean_uv[mask].values + 0.01)
    slope, intercept, r, p, se = sps.linregress(x, y)
    x_range = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_range, intercept + slope * x_range, "--",
            color=COLORS["dfi"], lw=2, alpha=0.7)
    ax.text(0.05, 0.95,
            f"slope = {slope:.3f}\nr = {r:.3f}, p = {p:.3f}",
            transform=ax.transAxes, fontsize=43,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                      edgecolor="gray", alpha=0.9))

    ax.set_xlabel("Mean DFI (z-score)")
    ax.set_ylabel("log(median unit value, USD/kg)")
    ax.set_title("B.  Cross-Country: DFI Exposure vs. Export Unit Values",
                 fontweight="bold", loc="left")
    ax.grid(alpha=0.2)

    fig.suptitle(
        "Country-Level Fish Trade Unit Values and Dark Fishing Exposure (UN Comtrade)",
        fontsize=48, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURES / "s5_fig3_comtrade_unit_values.png")
    plt.close()
    log.info("Saved s5_fig3_comtrade_unit_values.png")


# ---- Figure 4: Core EEZ-level regression results -------------------------

def fig4_core_regressions():
    """Coefficient plot for the core SAU x DFI regressions."""
    core = pd.read_parquet(PROJECT_ROOT / "prices" / "price_channel_core_results.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(31, 13))

    outcomes = ["Catch", "Price", "Revenue"]
    outcome_colors = [COLORS["catch"], COLORS["price"], COLORS["revenue"]]
    specs = core.spec.unique()
    spec_labels = []
    for s in specs:
        for prefix in ["(1) Full ", "(2) Full ", "(3) Full "]:
            s = s.replace(prefix, "")
        spec_labels.append(s)

    for j, (outcome, color) in enumerate(zip(outcomes, outcome_colors)):
        ax = axes[j]
        sub = core[core.outcome == outcome].reset_index(drop=True)
        for i, (_, row) in enumerate(sub.iterrows()):
            stars = ""
            if row.p < 0.01: stars = "***"
            elif row.p < 0.05: stars = "**"
            elif row.p < 0.10: stars = "*"
            fc = color if row.p < 0.10 else COLORS["null"]

            ax.barh(i, row.beta, xerr=1.96 * row.se, height=0.5,
                    color=fc, alpha=0.8, capsize=4,
                    edgecolor="gray", linewidth=0.5, error_kw=dict(lw=1.2))

            x_txt = row.beta + 1.96 * row.se + 0.02 if row.beta > 0 else row.beta - 1.96 * row.se - 0.02
            ha = "left" if row.beta > 0 else "right"
            ax.text(x_txt, i, f"t={row.t:.2f}{stars}",
                    va="center", ha=ha, fontsize=39)

        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(spec_labels[:len(sub)], fontsize=39)
        ax.set_xlabel(r"$\beta$ (DFI $\times$ IUU-target)")
        ax.set_title(f"log({outcome})", fontweight="bold", fontsize=48)
        ax.grid(alpha=0.2, axis="x")

    fig.suptitle(
        "EEZ-Level Regressions: Dark Fishing, Catch, Prices, and Revenue\n"
        "SAU data, EEZ + Year FE, DFI interacted with IUU-target species indicator",
        fontsize=48, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(FIGURES / "s5_fig4_core_regressions.png")
    plt.close()
    log.info("Saved s5_fig4_core_regressions.png")


# ---- Figure 5: Dose-response curve ---------------------------------------

def fig5_dose_response():
    """Dose-response: treatment effect at different percentile thresholds."""
    dr = pd.read_parquet(PROJECT_ROOT / "prices" / "dose_response_p50_p95.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(31, 11))

    outcomes = ["log(Catch)", "log(Price)", "log(Revenue)"]
    outcome_colors = [COLORS["catch"], COLORS["price"], COLORS["revenue"]]
    dark_types = ["Total Dark", "SAR Dark"]
    line_styles = ["-", "--"]
    markers = ["o", "s"]

    for j, (outcome, color) in enumerate(zip(outcomes, outcome_colors)):
        ax = axes[j]
        for dt, ls, mk in zip(dark_types, line_styles, markers):
            sub = dr[(dr.dark == dt) & (dr.outcome == outcome)].sort_values("percentile")
            if len(sub) == 0:
                continue
            ax.plot(sub.percentile, sub.beta, ls, color=color, lw=2,
                    marker=mk, markersize=6, label=dt, alpha=0.85)
            ax.fill_between(sub.percentile,
                            sub.beta - 1.96 * sub.se,
                            sub.beta + 1.96 * sub.se,
                            alpha=0.12, color=color)
            for _, row in sub.iterrows():
                if row.p < 0.05:
                    ax.plot(row.percentile, row.beta, mk, color=color,
                            markersize=10, markeredgecolor="black",
                            markeredgewidth=1.5, zorder=5)

        ax.axhline(0, color="black", lw=0.8, ls=":")
        ax.set_xlabel("Dark Fishing Percentile Threshold")
        ax.set_ylabel(r"$\beta$ (treatment effect)")
        ax.set_title(outcome, fontweight="bold")
        ax.legend(fontsize=39, framealpha=0.9)
        ax.grid(alpha=0.2)

    fig.suptitle(
        "Dose-Response: Treatment Effects Strengthen at Higher Dark Fishing Thresholds\n"
        "EEZ + Year FE; bold markers = p < 0.05",
        fontsize=48, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(FIGURES / "s5_fig5_dose_response.png")
    plt.close()
    log.info("Saved s5_fig5_dose_response.png")


# ---- Figure 6: Onshore vs Offshore ---------------------------------------

def fig6_onshore_offshore():
    """Onshore vs offshore: dark fishing raises onshore prices, depresses offshore revenue."""
    oo = pd.read_parquet(PROJECT_ROOT / "prices" / "price_channel_onshore_offshore.parquet")
    oo_cont = oo[oo.spec == "log(Dark) continuous"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(31, 11))
    outcomes = ["Catch", "Price", "Revenue"]
    outcome_colors = [COLORS["catch"], COLORS["price"], COLORS["revenue"]]

    for j, (outcome, color) in enumerate(zip(outcomes, outcome_colors)):
        ax = axes[j]
        sub = oo_cont[oo_cont.outcome == outcome]
        if len(sub) == 0:
            continue

        landings = sub.landing.values
        betas = sub.beta.values
        ses = sub.se.values
        ps = sub.p.values

        y_pos = np.arange(len(landings))
        face_colors = [color if p_val < 0.10 else COLORS["null"] for p_val in ps]

        ax.barh(y_pos, betas, xerr=1.96 * ses, height=0.4,
                color=face_colors, alpha=0.8, capsize=5,
                edgecolor="gray", linewidth=0.5, error_kw=dict(lw=1.2))
        ax.axvline(0, color="black", lw=0.8)

        for i, (b, s, p_val) in enumerate(zip(betas, ses, ps)):
            stars = ""
            if p_val < 0.01: stars = "***"
            elif p_val < 0.05: stars = "**"
            elif p_val < 0.10: stars = "*"
            x_txt = b + 1.96 * s + 0.01 if b > 0 else b - 1.96 * s - 0.01
            ha = "left" if b > 0 else "right"
            ax.text(x_txt, i, f"t={b/s:.2f}{stars}", va="center", ha=ha, fontsize=39)

        ax.set_yticks(y_pos)
        ax.set_yticklabels([l.capitalize() for l in landings], fontsize=43)
        ax.set_xlabel(r"$\beta$ on log(Dark Detections)")
        ax.set_title(f"log({outcome})", fontweight="bold")
        ax.grid(alpha=0.2, axis="x")

    fig.suptitle(
        "Onshore vs. Offshore Landings: How Dark Fishing Transmits to Markets\n"
        "Dark fishing raises onshore prices (scarcity), depresses offshore catch and revenue",
        fontsize=48, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(FIGURES / "s5_fig6_onshore_offshore.png")
    plt.close()
    log.info("Saved s5_fig6_onshore_offshore.png")


# ---- Figure 7: Welfare loss estimates -------------------------------------

def fig7_welfare_losses():
    """Bar chart of revenue losses by country, with species decomposition."""
    wl = pd.read_parquet(PROJECT_ROOT / "prices" / "welfare_loss_estimates.parquet")
    country_loss = wl.groupby("country").agg(
        total_loss=("revenue_loss_usd", "sum"),
        total_revenue=("annual_revenue", "sum"),
        mean_impact=("price_impact_pct", "mean"),
        n_species=("taxon_name", "nunique"),
    ).reset_index()
    country_loss["loss_pct"] = 100 * country_loss.total_loss / country_loss.total_revenue

    top20 = country_loss.nlargest(20, "total_loss")

    fig, axes = plt.subplots(1, 2, figsize=(31, 15))

    # A: Revenue loss (absolute)
    ax = axes[0]
    ax.barh(range(len(top20)), top20.total_loss.values / 1e6,
            color=COLORS["revenue"], alpha=0.8, edgecolor="gray", linewidth=0.5)
    for i, (_, row) in enumerate(top20.iterrows()):
        ax.text(row.total_loss / 1e6 + 2, i,
                f"{row.loss_pct:.1f}% of rev.",
                va="center", fontsize=39, color="gray")

    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(top20.country.values, fontsize=39)
    ax.invert_yaxis()
    ax.set_xlabel("Estimated Annual Revenue Loss (USD millions)")
    ax.set_title("A.  Revenue Losses from Dark Fishing (Top 20)",
                 fontweight="bold", loc="left")
    ax.grid(alpha=0.2, axis="x")

    # B: Species decomposition for top 5
    ax = axes[1]
    top5_countries = top20.head(5).country.values
    species_data = wl[wl.country.isin(top5_countries)].copy()
    species_data = species_data.sort_values(["country", "revenue_loss_usd"],
                                             ascending=[True, False])

    bottom = np.zeros(5)
    taxon_colors = plt.cm.Set2(np.linspace(0, 1, 8))
    # Get the top species across these countries
    all_taxons = []
    for c in top5_countries:
        sub = species_data[species_data.country == c].nlargest(3, "revenue_loss_usd")
        all_taxons.extend(sub.taxon_name.values)
    all_taxons = list(dict.fromkeys(all_taxons))[:8]

    y_pos = np.arange(5)
    for k, taxon in enumerate(all_taxons):
        widths = []
        for country in top5_countries:
            sub = species_data[(species_data.country == country) &
                               (species_data.taxon_name == taxon)]
            widths.append(sub.revenue_loss_usd.sum() / 1e6 if len(sub) > 0 else 0)
        widths = np.array(widths)
        ax.barh(y_pos, widths, left=bottom, height=0.5,
                color=taxon_colors[k % 8], label=taxon[:30],
                edgecolor="white", linewidth=0.5)
        bottom += widths

    ax.set_yticks(y_pos)
    ax.set_yticklabels(list(top5_countries), fontsize=39)
    ax.invert_yaxis()
    ax.set_xlabel("Revenue Loss (USD millions)")
    ax.set_title("B.  Species Decomposition (Top 5 Countries)",
                 fontweight="bold", loc="left")
    ax.legend(fontsize=36, loc="lower right", ncol=1, framealpha=0.9)
    ax.grid(alpha=0.2, axis="x")

    total_loss = wl.revenue_loss_usd.sum()
    total_rev = wl.annual_revenue.sum()
    fig.suptitle(
        f"Estimated Welfare Losses from Dark Fishing: "
        f"${total_loss/1e9:.2f}B annual across {wl.country.nunique()} countries\n"
        f"Based on SAU ex-vessel prices and DFI exposure "
        f"({total_rev/1e9:.1f}B total fishing revenue in sample)",
        fontsize=48, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(FIGURES / "s5_fig7_welfare_losses.png")
    plt.close()
    log.info("Saved s5_fig7_welfare_losses.png")


# ---- Figure 8: SAU ex-vessel prices cross-section ------------------------

def fig8_sau_exvessel():
    """Cross-sectional comparison: ex-vessel prices in high vs low DFI EEZs."""
    sp = pd.read_parquet(PROJECT_ROOT / "prices" / "sau_dfi_species_panel.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(31, 11))

    # A: Distribution of log prices by high/low DFI
    ax = axes[0]
    high_dfi = sp[sp.high_dfi == True]
    low_dfi = sp[sp.high_dfi == False]
    bins = np.linspace(2, 12, 50)
    ax.hist(low_dfi.log_price.dropna(), bins=bins, alpha=0.5,
            density=True, color=COLORS["ais"], label="Low DFI EEZs", edgecolor="white")
    ax.hist(high_dfi.log_price.dropna(), bins=bins, alpha=0.5,
            density=True, color=COLORS["dfi"], label="High DFI EEZs", edgecolor="white")
    t, p = sps.ttest_ind(
        high_dfi.log_price.dropna(), low_dfi.log_price.dropna(), equal_var=False
    )
    ax.text(0.95, 0.95, f"Welch t = {t:.2f}\np = {p:.4f}",
            transform=ax.transAxes, fontsize=39,
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                      edgecolor="gray", alpha=0.9))
    ax.set_xlabel("log(ex-vessel price, USD/tonne)")
    ax.set_ylabel("Density")
    ax.set_title("A.  Price Distributions", fontweight="bold", loc="left")
    ax.legend(framealpha=0.9)
    ax.grid(alpha=0.2)

    # B: log catch by DFI
    ax = axes[1]
    ax.hist(low_dfi.log_catch.dropna(), bins=50, alpha=0.5,
            density=True, color=COLORS["ais"], label="Low DFI", edgecolor="white")
    ax.hist(high_dfi.log_catch.dropna(), bins=50, alpha=0.5,
            density=True, color=COLORS["dfi"], label="High DFI", edgecolor="white")
    ax.set_xlabel("log(annual catch, tonnes)")
    ax.set_ylabel("Density")
    ax.set_title("B.  Catch Distributions", fontweight="bold", loc="left")
    ax.legend(framealpha=0.9)
    ax.grid(alpha=0.2)

    # C: IUU target vs non-target
    ax = axes[2]
    iuu_target = sp[sp.is_iuu_target == True]
    non_target = sp[sp.is_iuu_target == False]
    means = [non_target.log_price.mean(), iuu_target.log_price.mean()]
    sems = [non_target.log_price.sem(), iuu_target.log_price.sem()]
    labels = [f"Non-IUU target\n(n={len(non_target):,})",
              f"IUU target species\n(n={len(iuu_target):,})"]
    bar_colors = [COLORS["ais"], COLORS["dfi"]]
    ax.bar(range(2), means, yerr=[1.96 * s for s in sems],
           color=bar_colors, alpha=0.8, capsize=5,
           edgecolor="gray", linewidth=0.5, error_kw=dict(lw=1.2))
    ax.set_xticks(range(2))
    ax.set_xticklabels(labels, fontsize=39)
    ax.set_ylabel("Mean log(ex-vessel price)")
    ax.set_title("C.  IUU-Target vs. Non-Target Species",
                 fontweight="bold", loc="left")
    ax.grid(alpha=0.2, axis="y")

    fig.suptitle(
        "Ex-Vessel Price and Catch Distributions: High vs. Low Dark Fishing EEZs\n"
        f"Sea Around Us data, {sp.sau_eez_id.nunique()} EEZs, "
        f"{sp.taxon_name.nunique():,} species, {sp.year.min()}-{sp.year.max()}",
        fontsize=48, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(FIGURES / "s5_fig8_sau_exvessel.png")
    plt.close()
    log.info("Saved s5_fig8_sau_exvessel.png")


# ---- Figure 9: Mechanism decomposition -----------------------------------

def fig9_mechanism():
    """Spread/displacement/CHL mechanism decomposition."""
    mech = pd.read_parquet(
        PROJECT_ROOT / "prices" / "price_channel_mechanism_results.parquet"
    )
    fig, axes = plt.subplots(1, 3, figsize=(31, 11))

    outcomes = ["Catch", "Price", "Revenue"]
    outcome_colors = [COLORS["catch"], COLORS["price"], COLORS["revenue"]]

    for j, (outcome, color) in enumerate(zip(outcomes, outcome_colors)):
        ax = axes[j]
        sub = mech[mech.outcome == outcome].reset_index(drop=True)
        # Parse test names for short labels
        test_labels_short = []
        for t in sub.test.values:
            label = t.split(" ")[0]  # first word: Spread, Displacement, CHL
            test_labels_short.append(label)

        for i, (_, row) in enumerate(sub.iterrows()):
            stars = ""
            if row.p < 0.01: stars = "***"
            elif row.p < 0.05: stars = "**"
            elif row.p < 0.10: stars = "*"
            fc = color if row.p < 0.10 else COLORS["null"]
            ax.barh(i, row.beta, xerr=1.96 * row.se, height=0.5,
                    color=fc, alpha=0.8, capsize=4,
                    edgecolor="gray", linewidth=0.5, error_kw=dict(lw=1.2))
            x_txt = (row.beta + 1.96 * row.se + 0.05 if row.beta > 0
                     else row.beta - 1.96 * row.se - 0.05)
            ha = "left" if row.beta > 0 else "right"
            ax.text(x_txt, i, f"t={row.t:.2f}{stars}",
                    va="center", ha=ha, fontsize=39)

        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(test_labels_short, fontsize=39)
        ax.set_xlabel(r"$\beta$")
        ax.set_title(f"log({outcome})", fontweight="bold")
        ax.grid(alpha=0.2, axis="x")

    fig.suptitle(
        "Mechanism Decomposition: How Dark Fishing Affects Catch, Prices, and Revenue\n"
        "Triple interaction: Mechanism x DWF (distant-water fleet) x Dark fishing",
        fontsize=48, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(FIGURES / "s5_fig9_mechanism.png")
    plt.close()
    log.info("Saved s5_fig9_mechanism.png")


# ---- Figure 10: Global null vs local signal summary ----------------------

def fig10_null_vs_local():
    """Summary figure: global null on left, local signal on right."""
    fig = plt.figure(figsize=(31, 14))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1], wspace=0.35)

    # LEFT: Global null
    ax_left = fig.add_subplot(gs[0])
    results = pd.read_parquet(PROJECT_ROOT / "price_regression_results.parquet")
    commodities = ["Salmon", "Shrimp", "Fish Meal"]

    for i, commodity in enumerate(commodities):
        sub = results[
            (results.price == commodity) &
            (results.dfi_measure == "% EEZs with surge (deseas)")
        ]
        best = sub.nsmallest(1, "p_value")
        if len(best) > 0:
            row = best.iloc[0]
            ax_left.barh(i, row.beta, xerr=1.96 * row.se, height=0.5,
                         color=COLORS["null"], alpha=0.7, capsize=5,
                         edgecolor="gray", linewidth=0.5, error_kw=dict(lw=1.2))
            ax_left.text(0.15, i, f"p = {row.p_value:.2f}",
                         va="center", fontsize=43, color="gray")

    ax_left.set_yticks(range(3))
    ax_left.set_yticklabels(commodities, fontsize=43)
    ax_left.axvline(0, color="black", lw=0.8)
    ax_left.set_xlabel(r"$\beta$ (DFI surge on $\Delta$log price)")
    ax_left.set_title("GLOBAL: No Signal\n63 specs, 0 significant at p < 0.10",
                      fontweight="bold", fontsize=43, color=COLORS["null"])
    ax_left.grid(alpha=0.2, axis="x")
    ax_left.invert_yaxis()

    # RIGHT: Local signal
    ax_right = fig.add_subplot(gs[1])
    core = pd.read_parquet(
        PROJECT_ROOT / "prices" / "price_channel_core_results.parquet"
    )
    outcome_map = {
        "Catch": COLORS["catch"],
        "Price": COLORS["price"],
        "Revenue": COLORS["revenue"],
    }

    for i, (_, row) in enumerate(core.iterrows()):
        stars = ""
        if row.p < 0.01: stars = "***"
        elif row.p < 0.05: stars = "**"
        elif row.p < 0.10: stars = "*"
        fc = (outcome_map.get(row.outcome, COLORS["null"])
              if row.p < 0.10 else COLORS["null"])
        ax_right.barh(i, row.beta, xerr=1.96 * row.se, height=0.5,
                      color=fc, alpha=0.8, capsize=4,
                      edgecolor="gray", linewidth=0.5, error_kw=dict(lw=1.2))
        x_txt = (row.beta + 1.96 * row.se + 0.03 if row.beta > 0
                 else row.beta - 1.96 * row.se - 0.03)
        ha = "left" if row.beta > 0 else "right"
        ax_right.text(x_txt, i, f"t={row.t:.2f}{stars}",
                      va="center", ha=ha, fontsize=39)

    short_labels = []
    for _, row in core.iterrows():
        spec_short = row.spec
        for prefix in ["(1) Full ", "(2) Full ", "(3) Full "]:
            spec_short = spec_short.replace(prefix, "")
        short_labels.append(f"{row.outcome} | {spec_short}")
    ax_right.set_yticks(range(len(short_labels)))
    ax_right.set_yticklabels(short_labels, fontsize=39)
    ax_right.axvline(0, color="black", lw=0.8)
    ax_right.set_xlabel(r"$\beta$ (DFI $\times$ IUU interaction)")
    sig_count = sum(1 for _, r in core.iterrows() if r.p < 0.05)
    ax_right.set_title(
        f"EEZ-LEVEL: Strong Signal\n"
        f"{sig_count}/9 specifications significant at p < 0.05",
        fontweight="bold", fontsize=43, color=COLORS["sig"]
    )
    ax_right.grid(alpha=0.2, axis="x")
    ax_right.invert_yaxis()

    fig.suptitle(
        "The Price Channel: Global Null, Local Signal",
        fontsize=53, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURES / "s5_fig10_null_vs_local.png")
    plt.close()
    log.info("Saved s5_fig10_null_vs_local.png")


# ---- Main ----------------------------------------------------------------

def main():
    log.info("=" * 70)
    log.info("GENERATING SECTION 5 FIGURES")
    log.info("=" * 70)

    fig1_global_timeseries()
    fig2_global_null()
    fig3_comtrade_unit_values()
    fig4_core_regressions()
    fig5_dose_response()
    fig6_onshore_offshore()
    fig7_welfare_losses()
    fig8_sau_exvessel()
    fig9_mechanism()
    fig10_null_vs_local()

    log.info("\nAll Section 5 figures generated successfully.")


if __name__ == "__main__":
    main()
