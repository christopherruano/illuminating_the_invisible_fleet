"""
Economic Cost of Dark Fishing — Global Livelihood Impact
=========================================================

Five analyses:
  1. Species targeting profiles (SAU catch composition by EEZ)
  2. Livelihood cost estimation (CPUE × displacement × price → $ lost)
  3. Effort margin decomposition (7 AIS margins × 4 lags, TWFE)
  4. Price transmission (Comtrade import prices × DFI, TWFE)
  5. Data-driven case studies (top EEZs by livelihood cost)

Outputs to analysis/output/.  Run:
    python3 -m analysis.economic_impact
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats as sps

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = Path(__file__).resolve().parent / "output"
OUTPUT.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Displacement magnitudes from gridsearch (EEZ-level, lag 2, binary surge)
BETA_BY_METRIC = {
    "sar_rate": 0.143,   # SAR dark detection rate — headline result, t=-10.4
    "dfi_mean": 0.074,   # DFI composite index — lag 1, t=-4.4 (weaker)
}
BETA_DISPLACEMENT = 0.143  # default (SAR-based)

# Module-level setting: which DFI metric to use as the IUU proxy
# Set by main() before calling analyses. "sar_rate" or "dfi_mean".
DFI_METRIC = "sar_rate"

# Species classification keywords (matched against taxon_name.lower())
# Ordered by priority: later categories override earlier ones for ambiguous matches
SPECIES_KEYWORDS: dict[str, list[str]] = {
    "Small pelagics": [
        # Anchovies, sardines, herrings, mackerels, capelin, sprats, menhaden
        "engraulis", "sardine", "sardinella", "sardinops", "anchov", "anchoa",
        "herring", "clupea", "clupeidae", "clupei",  # herring family
        "trachurus", "carangidae",  # jack mackerel, jacks
        "scomber", "rastrelliger", "scombridae",  # mackerels (not tuna)
        "sprattus", "menhaden", "pilchard", "brevoortia", "ethmalosa",
        "mallotus", "capelin",  # capelin
        "micromesistius", "blue whiting",
        "cololabis",  # Pacific saury
        "ammodytes",  # sand lance
        "decapterus",  # scad
        "stolephorus",  # tropical anchovy
        "nematalosa",  # gizzard shad
        "ilisha", "tenualosa",  # shads
        "leiognathidae",  # ponyfish
    ],
    "Tuna": [
        "thunnus", "katsuwonus", "skipjack", "scomberomorus", "auxis",
        "euthynnus", "sarda",  # bonito
    ],
    "Crustaceans": [
        "penae", "shrimp", "crab", "lobster", "metapenaeus", "nephrops",
        "pandalus", "portunus", "litopenaeus", "farfantepenaeus",
        "crustacean", "callinectes", "homarus", "palinurus", "jasus",
        "scylla", "paralithodes",  # king crab
        "chionoecetes",  # snow crab
    ],
    "Molluscs": [
        "squid", "octopus", "cephalop", "dosidicus", "loligo", "illex",
        "sepia", "todarodes",
        "mollusc", "bivalv", "mussel", "oyster", "clam", "scallop",
        "abalone", "gastropod", "conch",
        "mytilus", "crassostrea", "pecten", "haliotis",
    ],
    "Demersal": [
        "epinephelus", "lutjanus", "snapper", "grouper", "croaker",
        "sciaenidae", "gadus", "merluccius", "theragra", "pollachius",
        "pleuronect", "solea", "pangasius", "hake",
        "sebastes", "rockfish",  # rockfish/redfish
        "melanogrammus", "haddock",
        "trichiurus", "hairtail", "ribbonfish",  # cutlassfish
        "nemipteridae", "threadfin bream",
        "synodontidae", "lizardfish",
        "lates", "barramundi",
        "oreochromis", "tilapia",
        "cyprinus", "carp",
        "oncorhynchus", "salmon", "salmo",  # salmon/trout (demersal-ish)
        "hippoglossus", "halibut", "flatfish",
        "raja", "skate", "ray",
        "squalus", "shark",
        "actinopterygii",  # generic bony fish → demersal default
    ],
}

# Unit-value outlier bounds for Comtrade (USD/kg)
UV_MIN = 0.10
UV_MAX = 200.0

# Manual overrides for SAU country_name → ISO3
# Covers naming mismatches that pycountry cannot resolve automatically
MANUAL_ISO_OVERRIDES: dict[str, str] = {
    # Naming variants
    "Bosnia & Herzegovina": "BIH",
    "Cape Verde": "CPV",
    "Congo, R. of": "COG",
    "Congo, D.R. of": "COD",
    "Côte d'Ivoire": "CIV",
    "Cote d'Ivoire": "CIV",
    "Korea (South)": "KOR",
    "Korea (North)": "PRK",
    "Korea, Republic of": "KOR",
    "Micronesia": "FSM",
    "Myanmar": "MMR",
    "Palestine": "PSE",
    "Russia": "RUS",
    "Saint Kitts & Nevis": "KNA",
    "Saint Vincent & Grenadines": "VCT",
    "São Tomé & Príncipe": "STP",
    "Sao Tome & Principe": "STP",
    "Syria": "SYR",
    "Tanzania": "TZA",
    "Timor Leste": "TLS",
    "Trinidad & Tobago": "TTO",
    "Turkey": "TUR",
    "Viet Nam": "VNM",
    "Vietnam": "VNM",
    "Antigua & Barbuda": "ATG",
    "Bolivia": "BOL",
    "Brunei Darussalam": "BRN",
    "Iran": "IRN",
    "Laos": "LAO",
    "Moldova": "MDA",
    "Venezuela": "VEN",
    "Macedonia": "MKD",
    "Reunion": "REU",
    "Taiwan": "TWN",
    # European sub-regions mapped to parent country
    "Azores Isl.": "PRT",
    "Madeira Isl.": "PRT",
    "Canary Isl.": "ESP",
    "Balearic Islands": "ESP",
    "Corsica": "FRA",
    "Crete": "GRC",
    "Sardinia": "ITA",
    "Sicily": "ITA",
    # US territories
    "Hawaii Main Islands": "USA",
    "Hawaii Northwest Islands": "USA",
    "Wake Isl.": "USA",
    "Jarvis Isl.": "USA",
    "Howland & Baker Isl.": "USA",
    "Johnston Isl.": "USA",
    "Palmyra Isl.": "USA",
    "Midway Isl.": "USA",
    "Navassa Isl.": "USA",
    "US Virgin Isl.": "VIR",
    "American Samoa": "ASM",
    "Guam": "GUM",
    "Puerto Rico": "PRI",
    "Northern Mariana Isl.": "MNP",
    # UK territories
    "Falkland Isl.": "FLK",
    "South Georgia & Sandwich Isl.": "SGS",
    "Tristan da Cunha Isl.": "GBR",
    "Ascension Isl.": "GBR",
    "British Virgin Isl.": "VGB",
    "Cayman Isl.": "CYM",
    "Turks & Caicos Isl.": "TCA",
    "Bermuda": "BMU",
    "Pitcairn Isl.": "PCN",
    "St Helena Isl.": "SHN",
    "Anguilla": "AIA",
    "Montserrat": "MSR",
    "Chagos Isl.": "IOT",
    # French territories
    "French Guiana": "GUF",
    "Guadeloupe": "GLP",
    "Martinique": "MTQ",
    "Mayotte": "MYT",
    "New Caledonia": "NCL",
    "French Polynesia": "PYF",
    "St Pierre & Miquelon": "SPM",
    "Wallis & Futuna Isl.": "WLF",
    # Australian territories
    "Christmas Isl.": "CXR",
    "Cocos Isl.": "CCK",
    "Norfolk Isl.": "NFK",
    # Dutch territories
    "Aruba": "ABW",
    "Netherlands Antilles": "ANT",
    "Bonaire": "BES",
    "Curacao": "CUW",
    "Sint Maarten": "SXM",
    # Danish territories
    "Faroe Isl.": "FRO",
    "Greenland": "GRL",
    # NZ territories
    "Cook Islands": "COK",
    "Niue": "NIU",
    "Tokelau": "TKL",
    # Other
    "Comoros Isl.": "COM",
    "Solomon Isl.": "SLB",
    "Marshall Isl.": "MHL",
    "Maldive Isl.": "MDV",
    "Marianas Isl.": "MNP",
    "Okinawa Isl.": "JPN",
    "Ogasawara Isl.": "JPN",
    "Ryukyu Isl.": "JPN",
    "Andaman Isl.": "IND",
    "Nicobar Isl.": "IND",
    "Lakshadweep Isl.": "IND",
    "Kerguelen Isl.": "ATF",
    "Amsterdam & St Paul Isl.": "ATF",
    "Crozet Isl.": "ATF",
    "Prince Edward & Marion Isl.": "ZAF",
    "Heard & McDonald Isl.": "HMD",
    "Galapagos Isl.": "ECU",
    "Easter Isl.": "CHL",
    "Juan Fernandez Isl.": "CHL",
    "Zanzibar": "TZA",
    "Rodrigues": "MUS",
    "Abu Dhabi": "ARE",
    "Dubai": "ARE",
    "Ras al Khaimah": "ARE",
    "Sharjah": "ARE",
    "Sabah": "MYS",
    "Sarawak": "MYS",
    "Peninsular Malaysia": "MYS",
    "Hong Kong": "HKG",
    "Macau": "MAC",
}


# ---------------------------------------------------------------------------
# SAU → Panel EEZ Crosswalk (Step 0)
# ---------------------------------------------------------------------------
def build_sau_crosswalk() -> pd.DataFrame:
    """Map SAU country_name → ISO3 → panel eez_id.

    Returns DataFrame with columns: sau_country_name, base_name, iso3, eez_id.
    """
    import re

    sau = pd.read_parquet(PROJECT_ROOT / "prices" / "sau_exvessel_prices.parquet")
    iso_eez = pd.read_parquet(PROJECT_ROOT / "prices" / "comtrade_iso_eez_mapping.parquet")
    iso_eez_map = dict(zip(iso_eez["reporter_iso"], iso_eez["eez_id"]))

    unique_names = sorted(sau["country_name"].unique())
    log.info("SAU: %d unique country_name values", len(unique_names))

    # Strip parentheticals: "Indonesia (Central)" → "Indonesia"
    def strip_parens(name: str) -> str:
        return re.sub(r"\s*\(.*?\)\s*$", "", name).strip()

    # Try pycountry lookup
    try:
        import pycountry
        has_pycountry = True
    except ImportError:
        has_pycountry = False
        log.warning("pycountry not installed — using manual overrides only")

    rows = []
    for name in unique_names:
        base = strip_parens(name)
        iso3 = None

        # 1. Check manual overrides (full name first, then base name)
        if name in MANUAL_ISO_OVERRIDES:
            iso3 = MANUAL_ISO_OVERRIDES[name]
        elif base in MANUAL_ISO_OVERRIDES:
            iso3 = MANUAL_ISO_OVERRIDES[base]
        # 2. Try pycountry
        elif has_pycountry:
            try:
                c = pycountry.countries.lookup(base)
                iso3 = c.alpha_3
            except LookupError:
                # Try fuzzy search
                try:
                    matches = pycountry.countries.search_fuzzy(base)
                    if matches:
                        iso3 = matches[0].alpha_3
                except LookupError:
                    pass
        if iso3 is None:
            continue

        eez_id = iso_eez_map.get(iso3)
        rows.append({
            "sau_country_name": name,
            "base_name": base,
            "iso3": iso3,
            "eez_id": eez_id,  # may be None if ISO3 not in panel
        })

    xwalk = pd.DataFrame(rows)
    n_mapped = xwalk["eez_id"].notna().sum()
    log.info("SAU crosswalk: %d of %d names → ISO3, %d → panel eez_id",
             len(xwalk), len(unique_names), n_mapped)

    xwalk.to_parquet(OUTPUT / "sau_crosswalk.parquet", index=False)
    return xwalk


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
def load_dfi_eez_month() -> pd.DataFrame:
    """Load DFI at EEZ-month level, filtered to min_dist=0."""
    dfi = pd.read_parquet(PROJECT_ROOT / "dfi_eez_month.parquet")
    dfi = dfi[dfi["min_dist"] == 0].copy()
    dfi["eez_id"] = dfi["eez_id"].astype(int)
    dfi = dfi.sort_values(["eez_id", "year", "month"]).reset_index(drop=True)
    log.info("DFI: %d rows, %d EEZs, %d–%d",
             len(dfi), dfi["eez_id"].nunique(),
             dfi["year"].min(), dfi["year"].max())
    return dfi


def load_ais_eez_month() -> pd.DataFrame:
    """Load AIS effort at EEZ-month level."""
    ais = pd.read_parquet(PROJECT_ROOT / "ais_eez_month.parquet")
    ais["eez_id"] = ais["eez_id"].astype(int)
    ais = ais.sort_values(["eez_id", "year", "month"]).reset_index(drop=True)
    log.info("AIS: %d rows, %d EEZs, %d–%d",
             len(ais), ais["eez_id"].nunique(),
             ais["year"].min(), ais["year"].max())
    return ais


def load_comtrade() -> pd.DataFrame:
    """Load Comtrade fish trade (imports + exports), merge EEZ mapping, filter outliers."""
    ct = pd.read_parquet(PROJECT_ROOT / "prices" / "comtrade_fish_monthly.parquet")
    iso_eez = pd.read_parquet(
        PROJECT_ROOT / "prices" / "comtrade_iso_eez_mapping.parquet"
    )
    ct = ct.merge(iso_eez, on="reporter_iso", how="inner")
    ct["eez_id"] = ct["eez_id"].astype(int)

    n_before = len(ct)
    ct = ct[
        (ct["unit_value_usd_per_kg"] >= UV_MIN)
        & (ct["unit_value_usd_per_kg"] <= UV_MAX)
    ].copy()

    # Log by flow
    if "flow" in ct.columns:
        for flow, grp in ct.groupby("flow"):
            log.info("Comtrade %s: %d rows, %d EEZs, %d HS codes",
                     flow, len(grp), grp["eez_id"].nunique(), grp["hs_code"].nunique())
    log.info("Comtrade total: %d rows (dropped %d outliers)",
             len(ct), n_before - len(ct))
    return ct


def load_sau_prices(xwalk: pd.DataFrame) -> pd.DataFrame:
    """Load SAU ex-vessel prices, apply crosswalk to get panel eez_id."""
    sau = pd.read_parquet(PROJECT_ROOT / "prices" / "sau_exvessel_prices.parquet")
    # Join crosswalk
    xwalk_map = xwalk[xwalk["eez_id"].notna()][
        ["sau_country_name", "eez_id"]
    ].copy()
    xwalk_map["eez_id"] = xwalk_map["eez_id"].astype(int)
    sau = sau.merge(
        xwalk_map,
        left_on="country_name",
        right_on="sau_country_name",
        how="inner",
        suffixes=("_sau", ""),
    )
    # Classify species
    sau["species_category"] = classify_species(sau["taxon_name"])

    log.info("SAU (mapped): %d rows, %d EEZs, %d–%d",
             len(sau), sau["eez_id"].nunique(),
             sau["year"].min(), sau["year"].max())
    return sau


def load_imf_benchmarks() -> pd.DataFrame:
    """Load IMF/FRED commodity benchmarks (salmon, shrimp, fishmeal)."""
    frames = []
    for name, col in [
        ("salmon", "PSALMUSDM"),
        ("shrimp", "PSHRIUSDM"),
        ("fishmeal", "PFISHUSDM"),
    ]:
        path = PROJECT_ROOT / "prices" / f"{name}_monthly.csv"
        if not path.exists():
            log.warning("Missing %s", path)
            continue
        df = pd.read_csv(path)
        df["date"] = pd.to_datetime(df["observation_date"])
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month
        df = df.rename(columns={col: f"price_{name}"})
        frames.append(df[["year", "month", f"price_{name}"]])

    if not frames:
        return pd.DataFrame()
    result = frames[0]
    for f in frames[1:]:
        result = result.merge(f, on=["year", "month"], how="outer")
    log.info("IMF benchmarks: %d rows, %d–%d",
             len(result), result["year"].min(), result["year"].max())
    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def add_surge(dfi: pd.DataFrame) -> pd.DataFrame:
    """Add 'surge' column based on the active DFI_METRIC.

    Surge = IUU proxy above within-EEZ temporal median.
    Also stores the metric value as 'iuu_rate' for downstream use.
    """
    metric = DFI_METRIC
    dfi_s = dfi.copy()
    dfi_s["iuu_rate"] = dfi_s[metric]
    eez_medians = dfi_s.groupby("eez_id")["iuu_rate"].median().rename("iuu_rate_median")
    dfi_s = dfi_s.merge(eez_medians, on="eez_id")
    dfi_s["surge"] = (dfi_s["iuu_rate"] > dfi_s["iuu_rate_median"]).astype(int)
    return dfi_s


def classify_species(taxon_series: pd.Series) -> pd.Series:
    """Classify taxon_name into species categories via keyword matching."""
    result = pd.Series("Other", index=taxon_series.index)
    lower = taxon_series.str.lower()
    # Apply in reverse priority order (last match wins)
    for category, keywords in SPECIES_KEYWORDS.items():
        mask = lower.str.contains("|".join(keywords), na=False, regex=True)
        result[mask] = category
    return result


def two_way_demean(
    y: np.ndarray,
    X: np.ndarray,
    fe1: np.ndarray,
    fe2: np.ndarray,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Alternating-projection demeaning for two-way fixed effects.

    Parameters
    ----------
    y : (n,) outcome
    X : (n, k) regressors
    fe1, fe2 : (n,) integer group codes for the two FE dimensions

    Returns
    -------
    y_dm, X_dm : demeaned arrays
    """
    # Stack y and X for joint demeaning
    data = np.column_stack([y, X]).astype(np.float64)  # (n, 1+k)

    for iteration in range(max_iter):
        data_prev = data.copy()

        # Demean by fe1
        for col in range(data.shape[1]):
            group_sum = np.bincount(fe1, weights=data[:, col], minlength=fe1.max() + 1)
            group_cnt = np.bincount(fe1, minlength=fe1.max() + 1).astype(float)
            group_cnt[group_cnt == 0] = 1.0
            group_mean = group_sum / group_cnt
            data[:, col] -= group_mean[fe1]

        # Demean by fe2
        for col in range(data.shape[1]):
            group_sum = np.bincount(fe2, weights=data[:, col], minlength=fe2.max() + 1)
            group_cnt = np.bincount(fe2, minlength=fe2.max() + 1).astype(float)
            group_cnt[group_cnt == 0] = 1.0
            group_mean = group_sum / group_cnt
            data[:, col] -= group_mean[fe2]

        # Check convergence
        delta = np.max(np.abs(data - data_prev))
        if delta < tol:
            log.info("Two-way demeaning converged in %d iterations (delta=%.1e)",
                     iteration + 1, delta)
            break
    else:
        log.warning("Two-way demeaning did NOT converge after %d iterations (delta=%.1e)",
                    max_iter, delta)

    return data[:, 0], data[:, 1:]


def clustered_se(
    X: np.ndarray,
    resid: np.ndarray,
    cluster_ids: np.ndarray,
) -> np.ndarray:
    """Cluster-robust sandwich standard errors.

    Returns SE vector of length k (number of regressors).
    """
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)

    # Build meat: Σ_g (X_g' e_g)(X_g' e_g)'
    unique_clusters = np.unique(cluster_ids)
    G = len(unique_clusters)
    meat = np.zeros((k, k))
    for g in unique_clusters:
        mask = cluster_ids == g
        Xg = X[mask]
        eg = resid[mask]
        score_g = Xg.T @ eg  # (k,)
        meat += np.outer(score_g, score_g)

    # Small-sample correction: G/(G-1) × n-1/(n-k)
    correction = (G / (G - 1)) * ((n - 1) / (n - k))
    V = correction * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    return se


def ols_with_cluster_se(
    y: np.ndarray,
    X: np.ndarray,
    cluster_ids: np.ndarray,
) -> dict:
    """Run OLS and return beta, SE (clustered), t-stat, p-value for each regressor."""
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    n, k = X.shape
    se = clustered_se(X, resid, cluster_ids)
    t_stats = beta / np.where(se > 0, se, np.inf)
    dof = len(np.unique(cluster_ids)) - 1
    p_values = 2 * (1 - sps.t.cdf(np.abs(t_stats), max(dof, 1)))
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    ss_res = np.sum(resid ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "beta": beta,
        "se": se,
        "t_stat": t_stats,
        "p_value": p_values,
        "n": n,
        "k": k,
        "r2": r2,
        "n_clusters": len(np.unique(cluster_ids)),
    }


# ---------------------------------------------------------------------------
# Analysis 1: Species Targeting
# ---------------------------------------------------------------------------
def build_species_profile(sau: pd.DataFrame) -> pd.DataFrame:
    """SAU 2015-2019 catch composition by EEZ × species category."""
    df = sau[(sau["year"] >= 2015) & (sau["year"] <= 2019)].copy()
    profile = (
        df.groupby(["eez_id", "species_category"])
        .agg(
            catch_tonnes=("catch_tonnes", "sum"),
            landed_value_usd=("landed_value_usd", "sum"),
        )
        .reset_index()
    )
    # Add per-EEZ totals and shares
    eez_totals = profile.groupby("eez_id").agg(
        total_catch=("catch_tonnes", "sum"),
        total_value=("landed_value_usd", "sum"),
    )
    profile = profile.merge(eez_totals, on="eez_id")
    profile["catch_share"] = profile["catch_tonnes"] / profile["total_catch"]
    profile["value_share"] = np.where(
        profile["total_value"] > 0,
        profile["landed_value_usd"] / profile["total_value"],
        0.0,
    )
    log.info("Species profiles: %d rows, %d EEZs", len(profile), profile["eez_id"].nunique())
    return profile


def analysis_species(sau: pd.DataFrame, ais: pd.DataFrame) -> pd.DataFrame:
    """Analysis 1: global species targeting profiles."""
    profile = build_species_profile(sau)

    # Add EEZ names from AIS
    eez_names = ais[["eez_id", "eez_name", "iso_sov"]].drop_duplicates("eez_id")
    profile = profile.merge(eez_names, on="eez_id", how="left")

    profile.to_parquet(OUTPUT / "species_profiles.parquet", index=False)
    log.info("Saved species_profiles.parquet (%d rows)", len(profile))

    plot_species_profile(profile)
    return profile


# ---------------------------------------------------------------------------
# Analysis 2: Livelihood Cost Estimation
# ---------------------------------------------------------------------------
def build_livelihood_panel(
    dfi: pd.DataFrame,
    ais: pd.DataFrame,
    sau: pd.DataFrame,
    profile: pd.DataFrame,
) -> pd.DataFrame:
    """Merge DFI + AIS + SAU CPUE/prices for livelihood cost estimation."""
    dfi_s = add_surge(dfi)

    # Merge AIS
    panel = dfi_s.merge(
        ais[["eez_id", "year", "month", "ais_fishing_hours", "ais_n_vessels",
             "ais_n_cells_active", "ais_n_days", "eez_name", "iso_sov"]],
        on=["eez_id", "year", "month"],
        how="inner",
    )

    # Baseline AIS hours (2017-2019 average per EEZ)
    baseline = (
        ais[(ais["year"] >= 2017) & (ais["year"] <= 2019)]
        .groupby("eez_id")["ais_fishing_hours"]
        .mean()
        .rename("ais_hours_baseline")
    )
    panel = panel.merge(baseline, on="eez_id", how="left")

    # CPUE from SAU: catch_tonnes (2017-2019) / AIS hours (2017-2019)
    sau_catch = (
        sau[(sau["year"] >= 2017) & (sau["year"] <= 2019)]
        .groupby("eez_id")["catch_tonnes"]
        .sum()
        .rename("sau_catch_total")
    )
    # AIS hours total over 2017-2019 (sum, not average)
    ais_hours_total = (
        ais[(ais["year"] >= 2017) & (ais["year"] <= 2019)]
        .groupby("eez_id")["ais_fishing_hours"]
        .sum()
        .rename("ais_hours_total_baseline")
    )
    cpue = pd.merge(sau_catch, ais_hours_total, on="eez_id")
    # Require minimum 1000 total AIS hours over baseline period to compute CPUE.
    # EEZs with fewer hours have too little AIS coverage — CPUE is meaningless.
    cpue["cpue_tonnes_per_hour"] = np.where(
        cpue["ais_hours_total_baseline"] >= 1000,
        cpue["sau_catch_total"] / cpue["ais_hours_total_baseline"],
        np.nan,
    )
    log.info("CPUE: %d EEZs pass 1000-hour threshold (of %d with SAU+AIS data)",
             cpue["cpue_tonnes_per_hour"].notna().sum(), len(cpue))
    panel = panel.merge(cpue[["cpue_tonnes_per_hour"]], on="eez_id", how="left")

    # Ex-vessel price per tonne (weighted average, 2017-2019)
    # Filter to rows with valid (non-NaN) price AND positive catch before averaging
    sau_valid = sau[
        (sau["year"] >= 2017) & (sau["year"] <= 2019)
        & sau["price_usd_per_tonne"].notna()
        & (sau["catch_tonnes"] > 0)
    ]
    price_eez = (
        sau_valid
        .groupby("eez_id")
        .apply(
            lambda g: np.average(g["price_usd_per_tonne"], weights=g["catch_tonnes"]),
            include_groups=False,
        )
        .rename("price_usd_per_tonne")
    )
    panel = panel.merge(price_eez, on="eez_id", how="left")

    # Species category value shares (from profile)
    species_shares = (
        profile.groupby(["eez_id", "species_category"])["value_share"]
        .first()
        .unstack(fill_value=0.0)
    )
    species_shares.columns = [f"share_{c.lower().replace(' ', '_')}"
                              for c in species_shares.columns]
    panel = panel.merge(species_shares, on="eez_id", how="left")

    log.info("Livelihood panel: %d rows, %d EEZs (with CPUE: %d)",
             len(panel), panel["eez_id"].nunique(),
             panel["cpue_tonnes_per_hour"].notna().sum() // max(1, panel.groupby("eez_id").ngroups))

    return panel


def analysis_livelihood(
    dfi: pd.DataFrame,
    ais: pd.DataFrame,
    sau: pd.DataFrame,
    profile: pd.DataFrame,
) -> pd.DataFrame:
    """Analysis 2: estimate $ cost of displacement per EEZ-month."""
    panel = build_livelihood_panel(dfi, ais, sau, profile)

    # Compute livelihood cost for surge months
    panel["hours_lost"] = np.where(
        panel["surge"] == 1,
        panel["ais_hours_baseline"] * BETA_BY_METRIC.get(DFI_METRIC, BETA_DISPLACEMENT),
        0.0,
    )
    panel["catch_displaced_tonnes"] = panel["hours_lost"] * panel["cpue_tonnes_per_hour"]
    panel["revenue_lost_usd"] = panel["catch_displaced_tonnes"] * panel["price_usd_per_tonne"]

    # Annual aggregation per EEZ
    annual = (
        panel.groupby(["eez_id", "year"])
        .agg(
            eez_name=("eez_name", "first"),
            iso_sov=("iso_sov", "first"),
            n_surge_months=("surge", "sum"),
            total_hours_lost=("hours_lost", "sum"),
            total_catch_displaced_tonnes=("catch_displaced_tonnes", "sum"),
            total_revenue_lost_usd=("revenue_lost_usd", "sum"),
            cpue_tonnes_per_hour=("cpue_tonnes_per_hour", "first"),
            price_usd_per_tonne=("price_usd_per_tonne", "first"),
            ais_hours_baseline=("ais_hours_baseline", "first"),
        )
        .reset_index()
    )

    # Add species share columns
    share_cols = [c for c in panel.columns if c.startswith("share_")]
    if share_cols:
        shares = panel.groupby("eez_id")[share_cols].first().reset_index()
        annual = annual.merge(shares, on="eez_id", how="left")

    # Annual average across years
    avg = (
        annual.groupby("eez_id")
        .agg(
            eez_name=("eez_name", "first"),
            iso_sov=("iso_sov", "first"),
            avg_annual_revenue_lost=("total_revenue_lost_usd", "mean"),
            avg_surge_months_per_year=("n_surge_months", "mean"),
            avg_catch_displaced=("total_catch_displaced_tonnes", "mean"),
            cpue_tonnes_per_hour=("cpue_tonnes_per_hour", "first"),
            price_usd_per_tonne=("price_usd_per_tonne", "first"),
        )
        .reset_index()
        .sort_values("avg_annual_revenue_lost", ascending=False)
    )

    # Sanity checks
    valid = avg[avg["avg_annual_revenue_lost"].notna() & (avg["avg_annual_revenue_lost"] > 0)]
    global_total = valid["avg_annual_revenue_lost"].sum()
    log.info("Livelihood cost: %d EEZs with estimates", len(valid))
    log.info("  Global annual total: $%.1f billion", global_total / 1e9)
    log.info("  Top 5 EEZs:")
    for _, row in valid.head(5).iterrows():
        log.info("    %s (%s): $%.0f M/year",
                 row["eez_name"], row["iso_sov"],
                 row["avg_annual_revenue_lost"] / 1e6)

    # CPUE sanity check
    cpue_vals = avg["cpue_tonnes_per_hour"].dropna()
    log.info("  CPUE range: %.4f–%.4f tonnes/hour (median %.4f)",
             cpue_vals.min(), cpue_vals.max(), cpue_vals.median())

    annual.to_parquet(OUTPUT / "livelihood_cost.parquet", index=False)
    log.info("Saved livelihood_cost.parquet (%d rows)", len(annual))

    plot_livelihood_cost(avg, annual)
    return annual


# ---------------------------------------------------------------------------
# Analysis 3: Effort Margin Decomposition
# ---------------------------------------------------------------------------
MARGINS = [
    "ais_fishing_hours",
    "ais_n_vessels",
    "ais_n_cells_active",
    "ais_n_days",
    "hours_per_vessel",
    "hours_per_cell",
    "vessels_per_cell",
]

MARGIN_LABELS = {
    "ais_fishing_hours": "Fishing hours",
    "ais_n_vessels": "Vessels",
    "ais_n_cells_active": "Active cells",
    "ais_n_days": "Fishing days",
    "hours_per_vessel": "Hours / vessel",
    "hours_per_cell": "Hours / cell",
    "vessels_per_cell": "Vessels / cell",
}


def build_effort_panel(dfi: pd.DataFrame, ais: pd.DataFrame) -> pd.DataFrame:
    """Merge DFI + AIS and compute derived margins + first differences.

    Spec: Δln(margin)_t = β · surge_{t-k} + γ · Δln(margin)_{t-1} + α_i + ε_it
    Matches the displacement chapter (binary_surge, EEZ FE, AR(1) control).
    """
    dfi_s = add_surge(dfi)

    panel = dfi_s.merge(
        ais[["eez_id", "year", "month", "ais_fishing_hours", "ais_n_vessels",
             "ais_n_cells_active", "ais_n_days"]],
        on=["eez_id", "year", "month"],
        how="inner",
    )

    # Derived margins (avoid division by zero)
    panel["hours_per_vessel"] = np.where(
        panel["ais_n_vessels"] > 0,
        panel["ais_fishing_hours"] / panel["ais_n_vessels"],
        np.nan,
    )
    panel["hours_per_cell"] = np.where(
        panel["ais_n_cells_active"] > 0,
        panel["ais_fishing_hours"] / panel["ais_n_cells_active"],
        np.nan,
    )
    panel["vessels_per_cell"] = np.where(
        panel["ais_n_cells_active"] > 0,
        panel["ais_n_vessels"] / panel["ais_n_cells_active"],
        np.nan,
    )

    panel = panel.sort_values(["eez_id", "year", "month"]).reset_index(drop=True)

    # Log-transform and first-difference within each EEZ
    # Cast to float64 first to avoid nullable Int64/Float64 issues with numpy
    for m in MARGINS:
        panel[f"ln_{m}"] = np.log(panel[m].astype(float).clip(lower=1e-10))
        panel[f"dln_{m}"] = panel.groupby("eez_id")[f"ln_{m}"].diff()

    # AR(1) lag of each first-differenced margin
    for m in MARGINS:
        panel[f"dln_{m}_lag1"] = panel.groupby("eez_id")[f"dln_{m}"].shift(1)

    # Create lags of surge
    for lag in range(1, 5):
        panel[f"surge_lag{lag}"] = panel.groupby("eez_id")["surge"].shift(lag)

    log.info("Effort panel: %d rows, %d EEZs", len(panel), panel["eez_id"].nunique())
    return panel


def analysis_effort_margins(dfi: pd.DataFrame, ais: pd.DataFrame) -> pd.DataFrame:
    """Analysis 3: 7 margins × 4 lags.

    Spec: Δln(margin)_t = β · surge_{t-k} + γ · Δln(margin)_{t-1} + α_i + ε_it
    One-way FE (EEZ), clustered SE at EEZ level.
    """
    panel = build_effort_panel(dfi, ais)

    # Encode EEZ FE
    eez_codes, _ = pd.factorize(panel["eez_id"])

    results = []
    for margin in MARGINS:
        y_col = f"dln_{margin}"
        ar1_col = f"dln_{margin}_lag1"

        for lag in range(4):
            x_col = "surge" if lag == 0 else f"surge_lag{lag}"
            # Cast to float to handle nullable integer types before np.isfinite
            y_vals = panel[y_col].astype(float)
            ar1_vals = panel[ar1_col].astype(float)
            x_vals = panel[x_col].astype(float)
            mask = (
                y_vals.notna()
                & x_vals.notna()
                & ar1_vals.notna()
                & np.isfinite(y_vals)
                & np.isfinite(ar1_vals)
            )
            if mask.sum() < 100:
                continue

            y = panel.loc[mask, y_col].values
            # Regressors: [surge_lag_k, AR(1) control]
            X = np.column_stack([
                panel.loc[mask, x_col].values,
                panel.loc[mask, ar1_col].values,
            ])
            fe1 = eez_codes[mask.values]
            cluster = fe1.copy()

            try:
                # One-way demean (EEZ FE only)
                # Demean y and each X column by EEZ group mean
                y_dm = y.copy()
                gsum = np.bincount(fe1, weights=y_dm, minlength=fe1.max() + 1)
                gcnt = np.bincount(fe1, minlength=fe1.max() + 1).astype(float)
                gcnt[gcnt == 0] = 1.0
                y_dm -= (gsum / gcnt)[fe1]

                X_dm = X.copy().astype(float)
                for col_i in range(X_dm.shape[1]):
                    gsum = np.bincount(fe1, weights=X_dm[:, col_i], minlength=fe1.max() + 1)
                    X_dm[:, col_i] -= (gsum / gcnt)[fe1]

                res = ols_with_cluster_se(y_dm, X_dm, cluster)
                results.append({
                    "margin": margin,
                    "margin_label": MARGIN_LABELS[margin],
                    "lag": lag,
                    "beta": res["beta"][0],  # surge coefficient
                    "se": res["se"][0],
                    "t_stat": res["t_stat"][0],
                    "p_value": res["p_value"][0],
                    "ar1_beta": res["beta"][1],  # AR(1) coefficient
                    "n": res["n"],
                    "n_clusters": res["n_clusters"],
                    "r2": res["r2"],
                })
            except (np.linalg.LinAlgError, ValueError) as e:
                log.warning("Failed %s lag %d: %s", margin, lag, e)

    df_results = pd.DataFrame(results)
    df_results.to_parquet(OUTPUT / "effort_margins.parquet", index=False)
    log.info("Saved effort_margins.parquet (%d rows)", len(df_results))

    # Log headline results
    headline = df_results[df_results["margin"] == "ais_fishing_hours"]
    for _, row in headline.iterrows():
        sig = "***" if row["p_value"] < 0.001 else ("**" if row["p_value"] < 0.01 else ("*" if row["p_value"] < 0.05 else ""))
        log.info("  Hours lag %d: β=%.4f, t=%.2f, p=%.4f %s",
                 row["lag"], row["beta"], row["t_stat"], row["p_value"], sig)

    plot_effort_margins(df_results)
    return df_results


# ---------------------------------------------------------------------------
# Analysis 4: Price Transmission
# ---------------------------------------------------------------------------
def build_price_panel(
    dfi: pd.DataFrame,
    comtrade: pd.DataFrame,
) -> pd.DataFrame:
    """Merge Comtrade trade data (imports + exports) × DFI for price regressions."""
    metric = DFI_METRIC
    # Aggregate DFI to country-month (using active IUU metric)
    dfi_cm = (
        dfi.groupby(["eez_id", "year", "month"])
        .agg(iuu_rate=(metric, "first"))
        .reset_index()
    )

    # Merge
    panel = comtrade.merge(dfi_cm, on=["eez_id", "year", "month"], how="inner")

    # Log unit value and quantity
    panel["ln_uv"] = np.log(panel["unit_value_usd_per_kg"])
    panel["ln_qty"] = np.log(panel["net_weight_kg"].clip(lower=1))

    # Year-month code
    panel["ym"] = panel["year"] * 100 + panel["month"]

    # Ensure flow column exists (backwards compat)
    if "flow" not in panel.columns:
        panel["flow"] = "Import"

    # Country × HS × flow group key (lags must be within same flow)
    panel["eez_hs_flow"] = (
        panel["eez_id"].astype(str) + "_" + panel["hs_code"] + "_" + panel["flow"]
    )
    # Country × HS FE key (shared across flows for FE demeaning)
    panel["eez_hs"] = panel["eez_id"].astype(str) + "_" + panel["hs_code"]

    # Create lags of IUU rate (within eez_id × hs_code × flow groups)
    panel = panel.sort_values(["eez_id", "hs_code", "flow", "year", "month"]).reset_index(drop=True)
    for lag in range(1, 7):
        panel[f"iuu_rate_lag{lag}"] = (
            panel.groupby("eez_hs_flow")["iuu_rate"].shift(lag)
        )

    for flow, grp in panel.groupby("flow"):
        log.info("Price panel %s: %d rows, %d EEZs, %d HS codes",
                 flow, len(grp), grp["eez_id"].nunique(), grp["hs_code"].nunique())
    return panel


def analysis_price_panel(dfi: pd.DataFrame, comtrade: pd.DataFrame) -> pd.DataFrame:
    """Analysis 4: TWFE price transmission regressions (imports + exports)."""
    panel = build_price_panel(dfi, comtrade)

    results = []
    flows = sorted(panel["flow"].unique())

    for flow in flows:
        sub_panel = panel[panel["flow"] == flow].copy()
        flow_short = flow.lower()[:3]  # "imp" or "exp"

        # Encode FEs fresh for this subset
        eez_hs_codes, _ = pd.factorize(sub_panel["eez_hs"])
        ym_codes, _ = pd.factorize(sub_panel["ym"])
        cluster_codes, _ = pd.factorize(sub_panel["eez_id"])

        dep_vars = [
            ("ln_uv", f"ln(unit value) [{flow_short}]"),
            ("ln_qty", f"ln(quantity) [{flow_short}]"),
        ]

        for dep_var, dep_label in dep_vars:
            for lag in range(1, 7):
                x_col = f"iuu_rate_lag{lag}"
                mask = sub_panel[dep_var].notna() & sub_panel[x_col].notna()
                if mask.sum() < 100:
                    continue

                y = sub_panel.loc[mask, dep_var].values
                X = sub_panel.loc[mask, x_col].values.reshape(-1, 1)
                fe1 = eez_hs_codes[mask.values]
                fe2 = ym_codes[mask.values]
                cluster = cluster_codes[mask.values]

                try:
                    y_dm, X_dm = two_way_demean(y, X, fe1, fe2)
                    res = ols_with_cluster_se(y_dm, X_dm, cluster)
                    results.append({
                        "flow": flow,
                        "dep_var": dep_label,
                        "lag": lag,
                        "beta": res["beta"][0],
                        "se": res["se"][0],
                        "t_stat": res["t_stat"][0],
                        "p_value": res["p_value"][0],
                        "n": res["n"],
                        "n_clusters": res["n_clusters"],
                        "r2": res["r2"],
                    })
                except (np.linalg.LinAlgError, ValueError) as e:
                    log.warning("Failed %s lag %d: %s", dep_label, lag, e)

    df_results = pd.DataFrame(results)
    df_results.to_parquet(OUTPUT / "price_panel.parquet", index=False)
    log.info("Saved price_panel.parquet (%d rows)", len(df_results))

    # Log results
    for dep in df_results["dep_var"].unique():
        sub = df_results[df_results["dep_var"] == dep]
        log.info("  %s:", dep)
        for _, row in sub.iterrows():
            sig = "***" if row["p_value"] < 0.001 else ("**" if row["p_value"] < 0.01 else ("*" if row["p_value"] < 0.05 else ""))
            log.info("    lag %d: β=%.4f, t=%.2f %s (n=%d, G=%d)",
                     row["lag"], row["beta"], row["t_stat"], sig,
                     row["n"], row["n_clusters"])

    plot_price_lags(df_results)
    return df_results


# ---------------------------------------------------------------------------
# Analysis 5: Case Studies
# ---------------------------------------------------------------------------
def analysis_case_studies(
    livelihood_annual: pd.DataFrame,
    dfi: pd.DataFrame,
    ais: pd.DataFrame,
    sau: pd.DataFrame,
    comtrade: pd.DataFrame,
    profile: pd.DataFrame,
    suffix: str = "",
) -> pd.DataFrame:
    """Analysis 5: data-driven top case studies."""
    # Rank EEZs by average annual revenue lost
    avg = (
        livelihood_annual.groupby("eez_id")
        .agg(
            eez_name=("eez_name", "first"),
            iso_sov=("iso_sov", "first"),
            avg_annual_revenue_lost=("total_revenue_lost_usd", "mean"),
            avg_catch_displaced=("total_catch_displaced_tonnes", "mean"),
            n_years=("year", "nunique"),
        )
        .reset_index()
        .sort_values("avg_annual_revenue_lost", ascending=False)
    )

    # Add dominant species category (exclude "Other" — SAU catch-all)
    profile_real = profile[profile["species_category"] != "Other"]
    if len(profile_real) > 0:
        dom_species = (
            profile_real.loc[profile_real.groupby("eez_id")["value_share"].idxmax()]
            [["eez_id", "species_category"]]
            .rename(columns={"species_category": "dominant_species"})
        )
    else:
        dom_species = pd.DataFrame(columns=["eez_id", "dominant_species"])
    avg = avg.merge(dom_species, on="eez_id", how="left")

    avg.to_parquet(OUTPUT / "case_studies.parquet", index=False)
    log.info("Saved case_studies.parquet (%d rows)", len(avg))

    # Select top case studies: diversity across regions and species
    top = avg[
        avg["avg_annual_revenue_lost"].notna()
        & (avg["avg_annual_revenue_lost"] > 0)
    ].head(20)

    if len(top) == 0:
        log.warning("No case studies with positive livelihood cost")
        return avg

    # Pick up to 5 that are diverse in dominant species
    selected = []
    used_species = set()
    for _, row in top.iterrows():
        sp = row.get("dominant_species", "Other")
        # Prefer species diversity, but allow duplicates after first pass
        if sp not in used_species or len(selected) >= 3:
            selected.append(row)
            used_species.add(sp)
        if len(selected) >= 5:
            break

    # If fewer than 3 selected, just take top 3-5
    if len(selected) < 3:
        selected = [row for _, row in top.head(5).iterrows()]

    log.info("Selected %d case studies:", len(selected))
    for row in selected:
        log.info("  %s (%s): $%.0f M/year, dominant=%s",
                 row["eez_name"], row["iso_sov"],
                 row["avg_annual_revenue_lost"] / 1e6,
                 row.get("dominant_species", "?"))

    # Plot each case study
    for row in selected:
        eez_id = row["eez_id"]
        iso = row["iso_sov"] if pd.notna(row["iso_sov"]) else str(eez_id)
        plot_case_study(
            eez_id=eez_id,
            eez_name=row["eez_name"],
            iso=iso,
            dfi=dfi,
            ais=ais,
            livelihood=livelihood_annual,
            profile=profile,
            comtrade=comtrade,
            suffix=suffix,
        )

    return avg


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------
SPECIES_COLORS = {
    "Small pelagics": "#4e79a7",
    "Tuna": "#f28e2b",
    "Crustaceans": "#e15759",
    "Molluscs": "#76b7b2",
    "Demersal": "#59a14f",
    "Other": "#bab0ac",
}


def _short_name(name: str, max_len: int = 20) -> str:
    """Truncate EEZ name for axis labels."""
    if pd.isna(name):
        return "?"
    return name if len(name) <= max_len else name[:max_len - 1] + "…"


def plot_species_profile(profile: pd.DataFrame) -> None:
    """Stacked bar: top 20 EEZs by catch value, colored by species category."""
    # Top 20 EEZs by total value
    eez_totals = (
        profile.groupby(["eez_id", "eez_name"])["landed_value_usd"]
        .sum()
        .reset_index()
        .sort_values("landed_value_usd", ascending=False)
        .head(20)
    )
    top_ids = eez_totals["eez_id"].tolist()

    fig, ax = plt.subplots(figsize=(14, 8))
    categories = list(SPECIES_COLORS.keys())
    bottom = np.zeros(len(top_ids))

    for cat in categories:
        vals = []
        for eid in top_ids:
            sub = profile[(profile["eez_id"] == eid) & (profile["species_category"] == cat)]
            vals.append(sub["landed_value_usd"].sum() / 1e9 if len(sub) > 0 else 0)
        ax.barh(range(len(top_ids)), vals, left=bottom,
                color=SPECIES_COLORS[cat], label=cat, height=0.7)
        bottom += vals

    labels = []
    for eid in top_ids:
        row = eez_totals[eez_totals["eez_id"] == eid].iloc[0]
        labels.append(_short_name(str(row["eez_name"])))
    ax.set_yticks(range(len(top_ids)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Catch value ($ billion, 2015–2019)")
    ax.set_title("Species composition of top 20 fishing EEZs by catch value")
    ax.legend(loc="lower right", fontsize=21)

    fig.tight_layout()
    fig.savefig(OUTPUT / "fig_species_profile.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_species_profile.png")


def plot_livelihood_cost(avg: pd.DataFrame, annual: pd.DataFrame) -> None:
    """Bar chart: top 20 EEZs by annual revenue lost."""
    top = avg[
        avg["avg_annual_revenue_lost"].notna()
        & (avg["avg_annual_revenue_lost"] > 0)
    ].head(20)

    if len(top) == 0:
        log.warning("No EEZs with positive livelihood cost to plot")
        return

    fig, ax = plt.subplots(figsize=(12, 8))
    y_pos = range(len(top))
    bars = ax.barh(
        y_pos,
        top["avg_annual_revenue_lost"].values / 1e6,
        color="#e15759",
        height=0.7,
    )
    labels = [
        _short_name(str(row["eez_name"]))
        for _, row in top.iterrows()
    ]
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Average annual revenue lost ($ million)")
    ax.set_title(
        f"Estimated livelihood cost of dark fishing displacement\n"
        f"(global total: ${avg['avg_annual_revenue_lost'].sum() / 1e9:.1f} B/year)"
    )

    # Annotate top bars
    for i, (_, row) in enumerate(top.head(5).iterrows()):
        ax.text(
            row["avg_annual_revenue_lost"] / 1e6 + 0.5,
            i,
            f"${row['avg_annual_revenue_lost'] / 1e6:.0f}M",
            va="center", fontsize=21,
        )

    fig.tight_layout()
    fig.savefig(OUTPUT / "fig_livelihood_cost.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_livelihood_cost.png")


def plot_effort_margins(results: pd.DataFrame) -> None:
    """4×2 grid of coefficient plots for 7 margins."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=False)
    axes = axes.flatten()

    for i, margin in enumerate(MARGINS):
        ax = axes[i]
        sub = results[results["margin"] == margin].sort_values("lag")
        if len(sub) == 0:
            ax.set_visible(False)
            continue

        lags = sub["lag"].values
        betas = sub["beta"].values
        ci_lo = betas - 1.96 * sub["se"].values
        ci_hi = betas + 1.96 * sub["se"].values

        ax.errorbar(lags, betas, yerr=[betas - ci_lo, ci_hi - betas],
                    fmt="o-", capsize=4, color="#4e79a7", markersize=6)
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Lag (months)")
        ax.set_ylabel("β")
        ax.set_title(MARGIN_LABELS[margin], fontsize=21)
        ax.set_xticks(lags)

        # Mark significant lags
        for _, row in sub.iterrows():
            if row["p_value"] < 0.05:
                ax.annotate(
                    "**" if row["p_value"] < 0.01 else "*",
                    (row["lag"], row["beta"]),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha="center",
                    fontsize=21,
                    color="#e15759",
                )

    # Hide extra panel
    axes[7].set_visible(False)

    fig.suptitle(
        "Effort margin response to dark fishing surge (TWFE, EEZ-clustered SE)",
        fontsize=23,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUTPUT / "fig_effort_margins.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_effort_margins.png")


def plot_price_lags(results: pd.DataFrame) -> None:
    """Lag coefficient plot with 95% CI for price and quantity regressions."""
    dep_vars = results["dep_var"].unique()
    n_panels = len(dep_vars)
    ncols = 2
    nrows = (n_panels + 1) // 2

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 5 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    for i, dep in enumerate(dep_vars):
        ax = axes_flat[i]
        sub = results[results["dep_var"] == dep].sort_values("lag")
        if len(sub) == 0:
            ax.set_visible(False)
            continue

        lags = sub["lag"].values
        betas = sub["beta"].values
        ci_lo = betas - 1.96 * sub["se"].values
        ci_hi = betas + 1.96 * sub["se"].values

        ax.fill_between(lags, ci_lo, ci_hi, alpha=0.2, color="#4e79a7")
        ax.plot(lags, betas, "o-", color="#4e79a7", markersize=6)
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Lag (months)")
        ax.set_ylabel("β")
        ax.set_title(dep, fontsize=21)
        ax.set_xticks(lags)

        # Mark significance
        for _, row in sub.iterrows():
            if row["p_value"] < 0.05:
                marker = "***" if row["p_value"] < 0.001 else ("**" if row["p_value"] < 0.01 else "*")
                ax.annotate(
                    marker,
                    (row["lag"], row["beta"]),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha="center",
                    fontsize=21,
                    color="#e15759",
                )

    # Hide extra panels
    for j in range(n_panels, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        "Price transmission: dark fishing → trade prices / quantities\n"
        "(TWFE with country×HS + year-month FE, country-clustered SE)",
        fontsize=23,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUTPUT / "fig_price_lags.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_price_lags.png")


def plot_case_study(
    eez_id: int,
    eez_name: str,
    iso: str,
    dfi: pd.DataFrame,
    ais: pd.DataFrame,
    livelihood: pd.DataFrame,
    profile: pd.DataFrame,
    comtrade: pd.DataFrame,
    suffix: str = "",
) -> None:
    """5-panel figure for a single case study EEZ."""
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.3)

    # Panel A: Species pie chart
    ax_a = fig.add_subplot(gs[0, 0])
    sp = profile[profile["eez_id"] == eez_id].copy()
    if len(sp) > 0:
        sp = sp[sp["catch_tonnes"] > 0].sort_values("catch_tonnes", ascending=False)
        colors = [SPECIES_COLORS.get(c, "#bab0ac") for c in sp["species_category"]]
        ax_a.pie(
            sp["catch_tonnes"],
            labels=sp["species_category"],
            colors=colors,
            autopct="%1.0f%%",
            startangle=140,
            textprops={"fontsize": 9},
        )
    ax_a.set_title("A. Species composition (catch, 2015–2019)")

    # Panel B: IUU proxy timeline
    metric = DFI_METRIC
    metric_label = "SAR dark rate" if metric == "sar_rate" else "DFI index"
    ax_b = fig.add_subplot(gs[0, 1])
    d = dfi[dfi["eez_id"] == eez_id].sort_values("date").copy()
    if len(d) > 0 and metric in d.columns:
        eez_med = d[metric].median()
        ax_b.plot(d["date"], d[metric], color="#4e79a7", linewidth=1)
        ax_b.axhline(eez_med, color="gray", linestyle="--", linewidth=0.8,
                     label=f"Median = {eez_med:.3f}")
        surges = d[d[metric] > eez_med]
        for _, s in surges.iterrows():
            ax_b.axvspan(
                s["date"] - pd.Timedelta(days=15),
                s["date"] + pd.Timedelta(days=15),
                alpha=0.1, color="#e15759",
            )
        ax_b.legend(fontsize=21)
    ax_b.set_title(f"B. {metric_label}")
    ax_b.set_ylabel(metric_label)

    # Panel C: AIS effort timeline
    ax_c = fig.add_subplot(gs[1, 0])
    a = ais[ais["eez_id"] == eez_id].sort_values("date").copy()
    if len(a) > 0:
        ax_c.plot(a["date"], a["ais_fishing_hours"], color="#59a14f", linewidth=1)
    ax_c.set_title("C. Legal fishing effort (AIS hours)")
    ax_c.set_ylabel("Fishing hours")

    # Panel D: Revenue lost timeline
    ax_d = fig.add_subplot(gs[1, 1])
    lv = livelihood[livelihood["eez_id"] == eez_id].sort_values(["year"]).copy()
    if len(lv) > 0:
        ax_d.bar(lv["year"], lv["total_revenue_lost_usd"] / 1e6,
                 color="#e15759", alpha=0.8)
    ax_d.set_title("D. Estimated revenue lost")
    ax_d.set_ylabel("$ million / year")

    # Panel E: Import prices (Comtrade)
    ax_e = fig.add_subplot(gs[2, :])
    ct = comtrade[comtrade["eez_id"] == eez_id].copy()
    if len(ct) > 0:
        ct["date"] = pd.to_datetime(ct[["year", "month"]].assign(day=1))
        for hs, grp in ct.groupby("hs_code"):
            grp = grp.sort_values("date")
            ax_e.plot(grp["date"], grp["unit_value_usd_per_kg"],
                      label=f"HS {hs}", alpha=0.7, linewidth=1)
        ax_e.legend(fontsize=21, ncol=3)
        ax_e.set_ylabel("Import price ($/kg)")
    ax_e.set_title("E. Fish import prices (Comtrade)")

    fig.suptitle(f"{eez_name} ({iso})", fontsize=25, fontweight="bold")
    tag = f"_{suffix}" if suffix else ""
    fname = f"fig_case_study_{iso}{tag}.png"
    fig.savefig(OUTPUT / fname, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved %s", fname)


def plot_regression_table(
    effort_results: pd.DataFrame,
    price_results: pd.DataFrame,
) -> None:
    """Publication-ready summary table as a figure."""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.axis("off")

    # Build table data
    rows_data = []
    # Effort margins at lag 2 (headline lag)
    for _, row in effort_results[effort_results["lag"] == 2].iterrows():
        stars = (
            "***" if row["p_value"] < 0.001
            else "**" if row["p_value"] < 0.01
            else "*" if row["p_value"] < 0.05
            else ""
        )
        rows_data.append([
            row["margin_label"],
            "Lag 2",
            f"{row['beta']:.4f}{stars}",
            f"({row['se']:.4f})",
            f"{row['t_stat']:.2f}",
            f"{row['n']:,}",
            f"{row['n_clusters']}",
        ])

    # Price results at lag 2
    for _, row in price_results[price_results["lag"] == 2].iterrows():
        stars = (
            "***" if row["p_value"] < 0.001
            else "**" if row["p_value"] < 0.01
            else "*" if row["p_value"] < 0.05
            else ""
        )
        rows_data.append([
            row["dep_var"],
            "Lag 2",
            f"{row['beta']:.4f}{stars}",
            f"({row['se']:.4f})",
            f"{row['t_stat']:.2f}",
            f"{row['n']:,}",
            f"{row['n_clusters']}",
        ])

    if not rows_data:
        plt.close()
        return

    col_labels = ["Outcome", "Lag", "β", "SE", "t", "N", "Clusters"]
    table = ax.table(
        cellText=rows_data,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.5)

    # Style header
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#4e79a7")
        table[0, j].set_text_props(color="white", fontweight="bold")

    ax.set_title(
        "Summary regression table: Dark fishing surge → economic outcomes\n"
        "(TWFE with clustered SE; *** p<0.001, ** p<0.01, * p<0.05)",
        fontsize=23, pad=20,
    )

    fig.tight_layout()
    fig.savefig(OUTPUT / "fig_regression_table.png", dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Saved fig_regression_table.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_pipeline(
    dfi: pd.DataFrame,
    ais: pd.DataFrame,
    comtrade: pd.DataFrame,
    sau: pd.DataFrame,
    profile: pd.DataFrame,
    metric: str,
    suffix: str,
) -> None:
    """Run analyses 2-5 for a given IUU metric. Outputs use suffix for filenames."""
    global DFI_METRIC
    DFI_METRIC = metric
    beta = BETA_BY_METRIC.get(metric, BETA_DISPLACEMENT)
    log.info("=== IUU metric: %s  (β=%.3f, suffix='%s') ===", metric, beta, suffix)

    # Analysis 2: Livelihood cost
    log.info("--- Analysis 2: Livelihood cost ---")
    livelihood_annual = analysis_livelihood(dfi, ais, sau, profile)
    # Rename output files with suffix
    _rename_output("livelihood_cost.parquet", suffix)
    _rename_output("fig_livelihood_cost.png", suffix)

    # Analysis 3: Effort margins
    log.info("--- Analysis 3: Effort margin decomposition ---")
    effort_results = analysis_effort_margins(dfi, ais)
    _rename_output("effort_margins.parquet", suffix)
    _rename_output("fig_effort_margins.png", suffix)

    # Analysis 4: Price transmission
    log.info("--- Analysis 4: Price transmission ---")
    price_results = analysis_price_panel(dfi, comtrade)
    _rename_output("price_panel.parquet", suffix)
    _rename_output("fig_price_lags.png", suffix)

    # Analysis 5: Case studies
    log.info("--- Analysis 5: Case studies ---")
    analysis_case_studies(
        livelihood_annual, dfi, ais, sau, comtrade, profile, suffix=suffix,
    )
    _rename_output("case_studies.parquet", suffix)

    # Summary table
    log.info("--- Summary table ---")
    plot_regression_table(effort_results, price_results)
    _rename_output("fig_regression_table.png", suffix)


def _rename_output(base_name: str, suffix: str) -> None:
    """Rename output file to include metric suffix, e.g. foo.parquet → foo_sar.parquet."""
    if not suffix:
        return
    src = OUTPUT / base_name
    if not src.exists():
        return
    stem, ext = base_name.rsplit(".", 1)
    dst = OUTPUT / f"{stem}_{suffix}.{ext}"
    src.rename(dst)


def main() -> None:
    log.info("=" * 60)
    log.info("Economic Cost of Dark Fishing — Global Livelihood Impact")
    log.info("=" * 60)

    # Step 0: Build SAU crosswalk
    log.info("--- Step 0: SAU crosswalk ---")
    xwalk = build_sau_crosswalk()

    # Load data
    log.info("--- Loading data ---")
    dfi = load_dfi_eez_month()
    ais = load_ais_eez_month()
    comtrade = load_comtrade()
    sau = load_sau_prices(xwalk)

    # Analysis 1: Species profiles (metric-independent)
    log.info("--- Analysis 1: Species targeting ---")
    profile = analysis_species(sau, ais)

    # Run both IUU metrics
    for metric, suffix in [("sar_rate", "sar"), ("dfi_mean", "dfi")]:
        run_pipeline(dfi, ais, comtrade, sau, profile, metric, suffix)

    log.info("=" * 60)
    log.info("All outputs written to %s", OUTPUT)
    log.info("Done.")


if __name__ == "__main__":
    main()
