"""
Clean 2-panel IV figure for Section 6.4.
Panel A: First stage — legal origin predicts governance (boxplot)
Panel B: Reduced form — governance predicts dark fishing (scatter)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

ROOT = Path(".")
ENF = ROOT / "enforcement"
FIG_DIR = ENF / "figures"

# ── Legal origin mapping ──
LEGAL_ORIGIN = {
    **{k: "Common law" for k in [
        "AUS","BGD","BWA","CAN","GBR","GHA","HKG","IND","IRL","ISR","JAM",
        "KEN","LKA","MYS","NGA","NZL","PAK","PNG","SGP","TTO","TZA","UGA",
        "USA","ZAF","ZWE","SLE","GUY","BLZ","FJI","MUS","NAM","GRD","BRB",
        "BHS","ATG","KNA","VCT","DMA","SLB","WSM","TON","VUT","KIR","MDV",
        "SYC","GMB","CMR","MWI","ZMB","MOZ",
    ]},
    **{k: "French civil" for k in [
        "ARG","BEL","BRA","CHL","COL","CRI","DOM","ECU","EGY","ESP","FRA",
        "GRC","GTM","HND","HTI","IDN","ITA","JOR","MAR","MEX","NLD","PER",
        "PHL","PRT","SEN","TUR","URY","VEN","VNM","DZA","TUN","LBN","COD",
        "COG","CIV","MDG","MLI","NER","TCD","BFA","BEN","TGO","GAB","GIN",
        "GNB","COM","DJI","MRT","PAN","NIC","SLV","PRY","BOL","SUR","LBY",
        "SYR","IRQ","KWT","QAT","ARE","BHR","OMN","SAU","YEM","SOM","ERI",
        "CPV","STP","GNQ","POL","ETH","THA",
    ]},
    **{k: "German civil" for k in ["AUT","CHE","DEU","JPN","KOR","TWN"]},
    **{k: "Scandinavian" for k in ["DNK","FIN","ISL","NOR","SWE"]},
    **{k: "Socialist" for k in [
        "CHN","RUS","UKR","BLR","EST","LTU","LVA","SVN","HRV","SRB","MNE",
        "ALB","MKD","BIH","BGR","ROU","MDA","GEO","ARM","AZE","KAZ","UZB",
        "TKM","TJK","KGZ","MNG","PRK","CUB","LAO","KHM","MMR",
    ]},
}

COLORS = {
    "Common law": "#2166ac",
    "French civil": "#b2182b",
    "German civil": "#4daf4a",
    "Scandinavian": "#ff7f00",
    "Socialist": "#984ea3",
}

MARKERS = {
    "Common law": "o",
    "French civil": "s",
    "German civil": "^",
    "Scandinavian": "D",
    "Socialist": "v",
}


def load_data():
    cp = pd.read_parquet(ENF / "country_enforcement_panel.parquet")

    # Geography (for latitude control in regression line)
    eez = pd.read_parquet(ROOT / "eezs" / "cell_eez_lookup.parquet",
                          columns=["eez_id", "iso_sov", "cell_ll_lat"])
    geo = eez.groupby("iso_sov").agg(
        centroid_lat=("cell_ll_lat", "mean"),
    ).reset_index().rename(columns={"iso_sov": "iso3"})
    geo["abs_lat"] = np.abs(geo["centroid_lat"])
    cp = cp.merge(geo[["iso3", "abs_lat"]], on="iso3", how="left")

    # Legal origin
    cp["legal_origin"] = cp["iso3"].map(LEGAL_ORIGIN)

    # Rank-transformed outcome
    cp["rank_sar"] = cp["sar_dark_rate"].rank(pct=True)

    return cp


def main():
    df = load_data()
    valid = df.dropna(subset=["rule_of_law", "rank_sar", "legal_origin"])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16, 7))

    # ── Panel A: First stage boxplot (common law vs all others) ──
    valid["iv_group"] = np.where(valid["legal_origin"] == "Common law",
                                  "Common law", "All other\nlegal traditions")
    grp_cl = valid.loc[valid["iv_group"] == "Common law", "rule_of_law"].values
    grp_other = valid.loc[valid["iv_group"] != "Common law", "rule_of_law"].values
    groups = [grp_cl, grp_other]
    labels = [f"Common law\n(n={len(grp_cl)})",
              f"All other traditions\n(n={len(grp_other)})"]

    bp = ax_a.boxplot(groups, tick_labels=labels, patch_artist=True,
                      showfliers=True, widths=0.5,
                      flierprops={"markersize": 3, "alpha": 0.5},
                      medianprops={"color": "black", "linewidth": 1.5})
    bp["boxes"][0].set_facecolor("#2166ac")
    bp["boxes"][0].set_alpha(0.55)
    bp["boxes"][1].set_facecolor("#b2182b")
    bp["boxes"][1].set_alpha(0.55)

    ax_a.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax_a.set_ylabel("Rule of Law (WGI)", fontsize=23)
    ax_a.set_title("(a)  First stage: Legal origin → Governance",
                    fontsize=23, fontweight="bold", loc="left")

    # Annotate first-stage F and mean difference
    diff = np.mean(grp_cl) - np.mean(grp_other)
    ax_a.text(0.97, 0.03,
              f"Mean difference = +{diff:.2f}\nPartial $F$ = 22.8,  $p$ < 0.0001",
              transform=ax_a.transAxes, fontsize=20,
              ha="right", va="bottom",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                        edgecolor="gray", alpha=0.85))
    ax_a.tick_params(axis="x", labelsize=20)
    ax_a.grid(axis="y", alpha=0.15)

    # ── Panel B: Reduced form — legal origin predicts dark fishing ──
    rf_cl = valid.loc[valid["legal_origin"] == "Common law", "rank_sar"].values
    rf_other = valid.loc[valid["legal_origin"] != "Common law", "rank_sar"].values
    rf_groups = [rf_cl, rf_other]
    rf_labels = [f"Common law\n(n={len(rf_cl)})",
                 f"All other traditions\n(n={len(rf_other)})"]

    bp_b = ax_b.boxplot(rf_groups, tick_labels=rf_labels, patch_artist=True,
                        showfliers=True, widths=0.5,
                        flierprops={"markersize": 3, "alpha": 0.5},
                        medianprops={"color": "black", "linewidth": 1.5})
    bp_b["boxes"][0].set_facecolor("#2166ac")
    bp_b["boxes"][0].set_alpha(0.55)
    bp_b["boxes"][1].set_facecolor("#b2182b")
    bp_b["boxes"][1].set_alpha(0.55)

    ax_b.set_ylabel("Rank(SAR dark rate)", fontsize=23)
    ax_b.set_title("(b)  Reduced form: Legal origin → Dark fishing",
                    fontsize=23, fontweight="bold", loc="left")

    # Annotate reduced-form stats
    diff_rf = np.mean(rf_cl) - np.mean(rf_other)
    ax_b.text(0.97, 0.03,
              f"Mean difference = {diff_rf:+.2f}\n"
              f"RF: $\\hat{{\\beta}}$ = −0.169,  $t$ = −3.28,  $p$ = 0.001",
              transform=ax_b.transAxes, fontsize=20,
              ha="right", va="bottom",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                        edgecolor="gray", alpha=0.85))
    ax_b.tick_params(axis="x", labelsize=20)
    ax_b.grid(axis="y", alpha=0.15)

    fig.tight_layout(w_pad=3)
    out_path = FIG_DIR / "iv_two_panel.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
