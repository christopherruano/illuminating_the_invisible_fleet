#!/usr/bin/env python3
"""
fetch_aquamaps_distributions.py
================================
Downloads AquaMaps species distribution database and extracts habitat
probability grids for all IUU-relevant taxa from the species map.

AquaMaps provides pre-computed habitat suitability probability (0–1) on a
0.5° global grid (~180K ocean cells), based on depth, SST, salinity,
primary production, ice coverage, and shore distance.

Data source: https://archive.org/download/aquamapsdb/am.db.bz2
Database: SQLite (~10 GB uncompressed from ~2 GB bz2)

Output:
  species_distributions/iuu_species_distributions.parquet
    0.5° grid: taxon_name × center_lat × center_lon × probability

  species_distributions/iuu_species_distributions_01deg.parquet
    0.1° resampled (nearest-neighbor from enclosing 0.5° cell)

  species_distributions/aquamaps_taxon_match.parquet
    Mapping of taxon_name → AquaMaps SpeciesID(s) for reproducibility

Usage:
    python3 src/fetch_aquamaps_distributions.py
    python3 src/fetch_aquamaps_distributions.py --dry-run
    python3 src/fetch_aquamaps_distributions.py --skip-download
    python3 src/fetch_aquamaps_distributions.py --keep-db
"""

import argparse
import bz2
import logging
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

AQUAMAPS_URL = "https://archive.org/download/aquamapsdb/am.db.bz2"
DB_BZ2_PATH = Path("species_distributions/am.db.bz2")
DB_PATH = Path("species_distributions/am.db")
IUU_SPECIES_PATH = Path("prices/eez_iuu_species.parquet")
OUT_DIR = Path("species_distributions")
OUT_05DEG = OUT_DIR / "iuu_species_distributions.parquet"
OUT_01DEG = OUT_DIR / "iuu_species_distributions_01deg.parquet"
OUT_MATCH = OUT_DIR / "aquamaps_taxon_match.parquet"

# Taxonomic level classification for each taxon
# Species with trinomials need special handling
TRINOMIALS = {
    "Clupea pallasii pallasii": "Clupea pallasii",
    "Merluccius gayi gayi": "Merluccius gayi",
    "Merluccius gayi peruanus": "Merluccius gayi",
}

# Higher-level taxa: family, order, class, subclass
# AquaMaps stores Family, Order, Class in speciesoccursum_r
HIGHER_TAXA = {
    "Penaeidae": ("Family", "Penaeidae"),
    "Sciaenidae": ("Family", "Sciaenidae"),
    "Elasmobranchii": ("Class", "Elasmobranchii"),
    "Holothuroidea": ("Class", "Holothuroidea"),
}


def download_db(url: str, dest: Path) -> None:
    """Download AquaMaps bz2 database using urllib."""
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s → %s", url, dest)
    log.info("  This is ~2 GB — may take 10–30 minutes")

    def _report(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, 100 * downloaded / total_size)
            mb = downloaded / 1e6
            if block_num % 500 == 0:
                log.info("  %.0f MB (%.1f%%)", mb, pct)

    urllib.request.urlretrieve(url, str(dest), reporthook=_report)
    size_mb = dest.stat().st_size / 1e6
    log.info("  Download complete: %.0f MB", size_mb)


def decompress_db(bz2_path: Path, db_path: Path) -> None:
    """Decompress bz2 file to SQLite database."""
    log.info("Decompressing %s → %s", bz2_path, db_path)
    log.info("  This may take 5–15 minutes for ~10 GB output")

    with open(bz2_path, "rb") as f_in:
        decompressor = bz2.BZ2Decompressor()
        with open(db_path, "wb") as f_out:
            bytes_written = 0
            while True:
                chunk = f_in.read(1024 * 1024)  # 1 MB chunks
                if not chunk:
                    break
                try:
                    data = decompressor.decompress(chunk)
                except EOFError:
                    break
                f_out.write(data)
                bytes_written += len(data)
                if bytes_written % (500 * 1024 * 1024) < len(data):
                    log.info("  %.1f GB decompressed", bytes_written / 1e9)

    size_gb = db_path.stat().st_size / 1e9
    log.info("  Decompression complete: %.1f GB", size_gb)


def inspect_db(conn: sqlite3.Connection) -> dict:
    """Inspect database schema and return table→column mapping."""
    tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", conn)
    schema = {}
    for tbl in tables["name"]:
        cols = pd.read_sql(f"PRAGMA table_info('{tbl}')", conn)
        schema[tbl] = list(cols["name"])
    return schema


def find_species_table(schema: dict) -> str:
    """Find the taxonomy/species summary table."""
    candidates = ["speciesoccursum_r", "speciesoccursum", "species"]
    for c in candidates:
        if c in schema:
            return c
    # Fuzzy match
    for tbl in schema:
        if "species" in tbl.lower() and "hcaf" not in tbl.lower():
            return tbl
    raise ValueError(f"Cannot find species taxonomy table. Tables: {list(schema.keys())}")


def find_distribution_table(schema: dict) -> str:
    """Find the species distribution/native range table."""
    candidates = ["hcaf_species_native", "hcaf_sp_native"]
    for c in candidates:
        if c in schema:
            return c
    for tbl in schema:
        if "hcaf" in tbl.lower() and "species" in tbl.lower():
            return tbl
    raise ValueError(f"Cannot find distribution table. Tables: {list(schema.keys())}")


def build_taxon_queries(
    taxa: list[str], conn: sqlite3.Connection, sp_table: str, schema: dict
) -> pd.DataFrame:
    """Build mapping from IUU taxon_name to AquaMaps SpeciesID(s).

    Returns DataFrame: taxon_name, SpeciesID, am_genus, am_species, match_type
    """
    sp_cols = schema[sp_table]
    # Determine column names (case may vary)
    genus_col = next((c for c in sp_cols if c.lower() == "genus"), None)
    species_col = next((c for c in sp_cols if c.lower() == "species"), None)
    family_col = next((c for c in sp_cols if c.lower() == "family"), None)
    class_col = next((c for c in sp_cols if c.lower() == "class"), None)
    order_col = next((c for c in sp_cols if c.lower() == "order"), None)
    sid_col = next((c for c in sp_cols if c.lower() == "speciesid"), None)

    if not sid_col:
        raise ValueError(f"No SpeciesID column in {sp_table}. Cols: {sp_cols}")

    log.info("Species table: %s", sp_table)
    log.info("  Columns: %s", sp_cols[:10])
    log.info("  genus=%s, species=%s, family=%s, class=%s, speciesid=%s",
             genus_col, species_col, family_col, class_col, sid_col)

    # Load full taxonomy table for lookups
    # Quote column names to handle SQL reserved words like "Order"
    def q(col):
        return f'"{col}"'

    tax_df = pd.read_sql(
        f"SELECT {q(sid_col)}, {q(genus_col)}, {q(species_col)}"
        + (f", {q(family_col)}" if family_col else "")
        + (f", {q(class_col)}" if class_col else "")
        + (f", {q(order_col)}" if order_col else "")
        + f" FROM {sp_table}",
        conn,
    )
    tax_df.columns = [c.lower() for c in tax_df.columns]
    log.info("  Loaded %d species from taxonomy table", len(tax_df))

    matches = []

    for taxon in taxa:
        if taxon == "Others":
            continue

        # 1) Higher-level taxa (family/class)
        if taxon in HIGHER_TAXA:
            level, value = HIGHER_TAXA[taxon]
            col = level.lower()
            if col in tax_df.columns:
                member_ids = tax_df.loc[tax_df[col] == value, "speciesid"].tolist()
                for sid in member_ids:
                    row = tax_df[tax_df["speciesid"] == sid].iloc[0]
                    matches.append({
                        "taxon_name": taxon,
                        "speciesid": sid,
                        "am_genus": row["genus"],
                        "am_species": row["species"],
                        "match_type": f"{level.lower()}_aggregate",
                    })
                log.info("  %s (%s): %d member species", taxon, level, len(member_ids))
            else:
                log.warning("  %s: column '%s' not in taxonomy table", taxon, col)
            continue

        # 2) Trinomials → map to binomial
        search_name = TRINOMIALS.get(taxon, taxon)
        parts = search_name.split()

        if len(parts) >= 2:
            # Species-level query
            genus, species = parts[0], parts[1]
            sp_match = tax_df[
                (tax_df["genus"] == genus) & (tax_df["species"] == species)
            ]
            if len(sp_match) > 0:
                for _, row in sp_match.iterrows():
                    matches.append({
                        "taxon_name": taxon,
                        "speciesid": row["speciesid"],
                        "am_genus": row["genus"],
                        "am_species": row["species"],
                        "match_type": "species",
                    })
            else:
                # Try genus fallback
                genus_match = tax_df[tax_df["genus"] == genus]
                if len(genus_match) > 0:
                    for _, row in genus_match.iterrows():
                        matches.append({
                            "taxon_name": taxon,
                            "speciesid": row["speciesid"],
                            "am_genus": row["genus"],
                            "am_species": row["species"],
                            "match_type": "genus_fallback",
                        })
                    log.info("  %s: no exact species, using %d genus members", taxon, len(genus_match))
                else:
                    log.warning("  %s: NO MATCH in AquaMaps", taxon)
                    matches.append({
                        "taxon_name": taxon,
                        "speciesid": None,
                        "am_genus": genus,
                        "am_species": species,
                        "match_type": "unmatched",
                    })
        elif len(parts) == 1:
            # Genus-level query
            genus = parts[0]
            genus_match = tax_df[tax_df["genus"] == genus]
            if len(genus_match) > 0:
                for _, row in genus_match.iterrows():
                    matches.append({
                        "taxon_name": taxon,
                        "speciesid": row["speciesid"],
                        "am_genus": row["genus"],
                        "am_species": row["species"],
                        "match_type": "genus_aggregate",
                    })
                log.info("  %s (genus): %d member species", taxon, len(genus_match))
            else:
                log.warning("  %s: NO MATCH in AquaMaps", taxon)
                matches.append({
                    "taxon_name": taxon,
                    "speciesid": None,
                    "am_genus": genus,
                    "am_species": None,
                    "match_type": "unmatched",
                })

    match_df = pd.DataFrame(matches)
    log.info("")
    log.info("=== Taxon Matching Summary ===")
    log.info("Total IUU taxa: %d", len(taxa))
    log.info("Match types:")
    for mt, cnt in match_df["match_type"].value_counts().items():
        n_taxa = match_df[match_df["match_type"] == mt]["taxon_name"].nunique()
        log.info("  %-20s: %d species IDs from %d taxa", mt, cnt, n_taxa)

    unmatched = match_df[match_df["match_type"] == "unmatched"]["taxon_name"].unique()
    if len(unmatched) > 0:
        log.warning("Unmatched taxa: %s", list(unmatched))

    return match_df


def extract_distributions(
    match_df: pd.DataFrame, conn: sqlite3.Connection,
    dist_table: str, schema: dict,
) -> pd.DataFrame:
    """Extract probability distributions for all matched species.

    For genus/family aggregates, takes max probability per cell.
    Returns: taxon_name × center_lat × center_lon × probability
    """
    dist_cols = [c.lower() for c in schema[dist_table]]
    log.info("Distribution table: %s", dist_table)
    log.info("  Columns: %s", schema[dist_table][:10])

    # Determine coordinate columns
    # Options: CenterLat/CenterLong, BoundBoxYCentre/BoundBoxXCentre, or need hcaf join
    lat_col_orig = None
    lon_col_orig = None
    for lat_candidate in ["centerlat", "boundboxycentre", "centerlat", "nlat"]:
        if lat_candidate in dist_cols:
            lat_col_orig = schema[dist_table][dist_cols.index(lat_candidate)]
            break
    for lon_candidate in ["centerlong", "boundboxxcentre", "centerlong", "nlong"]:
        if lon_candidate in dist_cols:
            lon_col_orig = schema[dist_table][dist_cols.index(lon_candidate)]
            break

    # Find probability and speciesid columns
    prob_col = None
    for pc in ["probability", "prob"]:
        if pc in dist_cols:
            prob_col = schema[dist_table][dist_cols.index(pc)]
            break
    sid_col = None
    for sc in ["speciesid", "specid"]:
        if sc in dist_cols:
            sid_col = schema[dist_table][dist_cols.index(sc)]
            break

    csq_col = None
    for cc in ["csquarecode", "c_square_code"]:
        if cc in dist_cols:
            csq_col = schema[dist_table][dist_cols.index(cc)]
            break

    if not sid_col or not prob_col:
        raise ValueError(f"Missing required columns. Found: {schema[dist_table]}")

    need_hcaf_join = (lat_col_orig is None or lon_col_orig is None) and csq_col

    if need_hcaf_join:
        log.info("  No direct lat/lon in distribution table — joining with hcaf")
        # Check if hcaf table exists and has coordinates
        if "hcaf" not in schema:
            raise ValueError("Need hcaf table for coordinates but it's missing")
        hcaf_cols = [c.lower() for c in schema["hcaf"]]
        hcaf_lat = None
        hcaf_lon = None
        for lc in ["centerlat", "boundboxycentre"]:
            if lc in hcaf_cols:
                hcaf_lat = schema["hcaf"][hcaf_cols.index(lc)]
                break
        for lc in ["centerlong", "boundboxxcentre"]:
            if lc in hcaf_cols:
                hcaf_lon = schema["hcaf"][hcaf_cols.index(lc)]
                break
        hcaf_csq = None
        for cc in ["csquarecode", "c_square_code"]:
            if cc in hcaf_cols:
                hcaf_csq = schema["hcaf"][hcaf_cols.index(cc)]
                break
        if not (hcaf_lat and hcaf_lon and hcaf_csq):
            raise ValueError(f"Cannot find coordinates in hcaf table. Cols: {schema['hcaf']}")

    # Get valid species IDs (exclude unmatched)
    valid_match = match_df[match_df["speciesid"].notna()].copy()
    species_ids = valid_match["speciesid"].unique().tolist()
    log.info("Querying distributions for %d unique SpeciesIDs", len(species_ids))

    # Query in batches to avoid SQLite variable limits
    all_dists = []
    batch_size = 500
    for i in range(0, len(species_ids), batch_size):
        batch = species_ids[i : i + batch_size]
        placeholders = ",".join(["?"] * len(batch))

        if need_hcaf_join:
            query = f"""
                SELECT d.{sid_col} as speciesid,
                       h.{hcaf_lat} as center_lat,
                       h.{hcaf_lon} as center_lon,
                       d.{prob_col} as probability
                FROM {dist_table} d
                JOIN hcaf h ON d.{csq_col} = h.{hcaf_csq}
                WHERE d.{sid_col} IN ({placeholders})
                  AND d.{prob_col} > 0
            """
        else:
            query = f"""
                SELECT {sid_col} as speciesid,
                       {lat_col_orig} as center_lat,
                       {lon_col_orig} as center_lon,
                       {prob_col} as probability
                FROM {dist_table}
                WHERE {sid_col} IN ({placeholders})
                  AND {prob_col} > 0
            """

        chunk = pd.read_sql(query, conn, params=batch)
        all_dists.append(chunk)
        if (i // batch_size) % 10 == 0:
            log.info("  Batch %d/%d: %d rows",
                     i // batch_size + 1,
                     (len(species_ids) + batch_size - 1) // batch_size,
                     len(chunk))

    dist_df = pd.concat(all_dists, ignore_index=True)
    log.info("  Total distribution rows: %d", len(dist_df))

    # Map speciesid back to taxon_name and aggregate
    # Build speciesid → taxon_name(s) mapping (a species can map to multiple taxa)
    sid_to_taxa = valid_match.groupby("speciesid")["taxon_name"].apply(set).to_dict()

    # For each taxon, collect its distribution and take max probability per cell
    taxon_dists = []
    taxa_processed = set()

    for taxon in valid_match["taxon_name"].unique():
        taxon_sids = valid_match[valid_match["taxon_name"] == taxon]["speciesid"].tolist()
        taxon_dist = dist_df[dist_df["speciesid"].isin(taxon_sids)].copy()

        if len(taxon_dist) == 0:
            log.warning("  %s: no distribution data (0 cells)", taxon)
            continue

        # For genus/family aggregates: take max probability per cell
        taxon_agg = (
            taxon_dist.groupby(["center_lat", "center_lon"])["probability"]
            .max()
            .reset_index()
        )
        taxon_agg["taxon_name"] = taxon
        taxon_dists.append(taxon_agg)
        taxa_processed.add(taxon)

        n_species = len(taxon_sids)
        match_type = valid_match[valid_match["taxon_name"] == taxon]["match_type"].iloc[0]
        log.info("  %s: %d cells, %d species (%s)",
                 taxon, len(taxon_agg), n_species, match_type)

    result = pd.concat(taxon_dists, ignore_index=True)
    result = result[["taxon_name", "center_lat", "center_lon", "probability"]]

    log.info("")
    log.info("=== Distribution Summary ===")
    log.info("Taxa with distributions: %d / %d", len(taxa_processed), valid_match["taxon_name"].nunique())
    log.info("Total rows (0.5°): %d", len(result))

    return result


def resample_to_01deg(dist_05: pd.DataFrame) -> pd.DataFrame:
    """Resample 0.5° distributions to 0.1° grid using nearest-neighbor.

    Each 0.5° cell (centered at e.g. 0.25, 0.75) maps to 5×5 = 25 cells
    at 0.1° resolution (lower-left corners: 0.0, 0.1, 0.2, 0.3, 0.4).
    """
    log.info("Resampling 0.5° → 0.1° grid")

    # For each 0.5° cell center, compute which 0.1° lower-left corners it covers
    # A 0.5° cell centered at (lat_c, lon_c) covers:
    #   lat: [lat_c - 0.25, lat_c + 0.25)
    #   lon: [lon_c - 0.25, lon_c + 0.25)
    # The 0.1° lower-left corners in this range are:
    #   lat_ll = floor((lat_c - 0.25) * 10) / 10, ..., floor((lat_c + 0.24) * 10) / 10
    #   That's 5 values

    offsets = np.arange(5) * 0.1  # 0.0, 0.1, 0.2, 0.3, 0.4

    # Process per taxon to control memory
    chunks = []
    for taxon, grp in dist_05.groupby("taxon_name"):
        lat_base = np.floor((grp["center_lat"].values - 0.25) * 10) / 10
        lon_base = np.floor((grp["center_lon"].values - 0.25) * 10) / 10
        prob = grp["probability"].values

        n = len(grp)
        # Expand: each 0.5° cell → 25 cells at 0.1°
        lat_01 = np.repeat(lat_base, 25) + np.tile(np.repeat(offsets, 5), n)
        lon_01 = np.repeat(lon_base, 25) + np.tile(np.tile(offsets, 5), n)
        prob_01 = np.repeat(prob, 25)

        chunk = pd.DataFrame({
            "taxon_name": taxon,
            "cell_ll_lat": np.round(lat_01, 1),
            "cell_ll_lon": np.round(lon_01, 1),
            "probability": prob_01,
        })
        # Deduplicate (in case of overlapping 0.5° cells at boundaries)
        chunk = chunk.groupby(["taxon_name", "cell_ll_lat", "cell_ll_lon"], as_index=False)["probability"].max()
        chunks.append(chunk)

    result = pd.concat(chunks, ignore_index=True)
    log.info("  0.1° grid: %d rows", len(result))
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Download AquaMaps and extract IUU species distributions"
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without writing")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download, assume am.db already exists")
    parser.add_argument("--keep-db", action="store_true",
                        help="Keep the SQLite database after extraction")
    args = parser.parse_args()

    # Load IUU species map
    if not IUU_SPECIES_PATH.exists():
        log.error("IUU species map not found: %s", IUU_SPECIES_PATH)
        log.error("Run build_iuu_species_map.py first")
        sys.exit(1)

    iuu_df = pd.read_parquet(IUU_SPECIES_PATH)
    taxa = sorted(iuu_df[iuu_df["taxon_name"] != "Others"]["taxon_name"].unique())
    log.info("IUU taxa to process: %d", len(taxa))

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Download
    if not args.skip_download:
        if not DB_PATH.exists():
            if not DB_BZ2_PATH.exists():
                if args.dry_run:
                    log.info("[DRY RUN] Would download %s", AQUAMAPS_URL)
                else:
                    download_db(AQUAMAPS_URL, DB_BZ2_PATH)
            else:
                log.info("bz2 file already exists: %s", DB_BZ2_PATH)

            if not DB_PATH.exists():
                if args.dry_run:
                    log.info("[DRY RUN] Would decompress to %s", DB_PATH)
                    return
                decompress_db(DB_BZ2_PATH, DB_PATH)
        else:
            log.info("SQLite database already exists: %s", DB_PATH)
    else:
        if not DB_PATH.exists():
            log.error("--skip-download but database not found: %s", DB_PATH)
            sys.exit(1)

    if args.dry_run:
        log.info("[DRY RUN] Would connect to %s and extract distributions", DB_PATH)
        return

    # Step 2: Connect and inspect
    log.info("Connecting to %s", DB_PATH)
    conn = sqlite3.connect(str(DB_PATH))

    schema = inspect_db(conn)
    log.info("Tables found: %s", list(schema.keys()))
    for tbl, cols in schema.items():
        log.info("  %s: %d columns", tbl, len(cols))

    sp_table = find_species_table(schema)
    dist_table = find_distribution_table(schema)

    # Step 3: Build taxon → SpeciesID mapping
    match_df = build_taxon_queries(taxa, conn, sp_table, schema)

    # Step 4: Extract distributions
    dist_05 = extract_distributions(match_df, conn, dist_table, schema)

    conn.close()

    # Step 5: Resample to 0.1°
    dist_01 = resample_to_01deg(dist_05)

    # Step 6: Save outputs
    log.info("")
    log.info("=== Saving Outputs ===")

    dist_05.to_parquet(OUT_05DEG, index=False)
    log.info("  %s: %d rows (%.1f MB)",
             OUT_05DEG, len(dist_05), OUT_05DEG.stat().st_size / 1e6)

    dist_01.to_parquet(OUT_01DEG, index=False)
    log.info("  %s: %d rows (%.1f MB)",
             OUT_01DEG, len(dist_01), OUT_01DEG.stat().st_size / 1e6)

    match_df.to_parquet(OUT_MATCH, index=False)
    log.info("  %s: %d rows", OUT_MATCH, len(match_df))

    # Step 7: Cleanup
    if not args.keep_db:
        if DB_PATH.exists():
            log.info("Deleting %s (%.1f GB)", DB_PATH, DB_PATH.stat().st_size / 1e9)
            DB_PATH.unlink()
        if DB_BZ2_PATH.exists():
            log.info("Deleting %s (%.1f GB)", DB_BZ2_PATH, DB_BZ2_PATH.stat().st_size / 1e9)
            DB_BZ2_PATH.unlink()
    else:
        log.info("Keeping database files (--keep-db)")

    # Summary stats
    log.info("")
    log.info("=== Final Summary ===")
    taxa_with_dist = dist_05["taxon_name"].nunique()
    log.info("Taxa with distributions: %d / %d", taxa_with_dist, len(taxa))
    log.info("0.5° cells covered: %d",
             dist_05.groupby(["center_lat", "center_lon"]).ngroups)
    log.info("0.1° cells covered: %d",
             dist_01.groupby(["cell_ll_lat", "cell_ll_lon"]).ngroups)

    missing_taxa = set(taxa) - set(dist_05["taxon_name"].unique())
    if missing_taxa:
        log.warning("Taxa with NO distribution data: %s", sorted(missing_taxa))


if __name__ == "__main__":
    main()
