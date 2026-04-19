#!/usr/bin/env python3
"""
compute_distance_to_shore.py
=============================
Computes distance-to-shore (km) for every 0.1° ocean cell in the global grid.

Algorithm:
  1. Rasterize Natural Earth 50m land polygons to a 1800×3600 (0.1°) boolean grid
  2. Apply scipy.ndimage.distance_transform_edt to find nearest land pixel index
  3. Compute Haversine distance from each ocean cell center to its nearest land
     cell center (handles longitude shrinkage at high latitudes)

Output: eezs/cell_distance_to_shore.parquet
  Columns: cell_ll_lat, cell_ll_lon, distance_to_shore_km

Limitation: At 0.1° resolution, small islands (<~10 km) may be missed by the
rasterization, so some nearshore cells may show inflated distances.

Usage:
    python3 src/compute_distance_to_shore.py
"""

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "eezs" / "cell_distance_to_shore.parquet"

# Grid spec: 0.1° cells, lower-left convention
N_LAT = 1800   # -90.0 to 89.9
N_LON = 3600   # -180.0 to 179.9
RES = 0.1


def rasterize_land() -> np.ndarray:
    """Rasterize Natural Earth 50m land to a (1800, 3600) boolean grid.

    Returns True where land is present. Uses rasterio.features.rasterize
    for fast vectorized burn-in. Cartopy downloads the shapefile if needed.

    Grid convention: row 0 = southernmost (-90°), consistent with
    the lower-left coordinate convention used elsewhere.
    """
    import cartopy.io.shapereader as shpreader
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds

    log.info("Loading Natural Earth 50m land polygons...")
    land_shp = shpreader.natural_earth(
        resolution="50m", category="physical", name="land"
    )
    reader = shpreader.Reader(land_shp)
    geometries = list(reader.geometries())
    log.info("  %d land polygons loaded", len(geometries))

    # Affine transform: top-left origin for rasterio convention
    # We'll rasterize top-down (row 0 = 90°N) then flip to match our
    # bottom-up convention (row 0 = 90°S)
    transform = from_bounds(-180.0, -90.0, 180.0, 90.0, N_LON, N_LAT)

    log.info("Rasterizing land to %d×%d grid via rasterio...", N_LAT, N_LON)
    shapes = [(geom, 1) for geom in geometries]
    land_arr = rasterize(
        shapes,
        out_shape=(N_LAT, N_LON),
        transform=transform,
        fill=0,
        dtype=np.uint8,
        all_touched=True,  # mark cell as land if any part touches land
    )
    # rasterio rasterize produces top-down (row 0 = north), flip to bottom-up
    land_mask = np.flipud(land_arr).astype(bool)

    n_land = land_mask.sum()
    log.info("  Land cells: %s / %s (%.1f%%)",
             f"{n_land:,}", f"{N_LAT * N_LON:,}", 100 * n_land / (N_LAT * N_LON))
    return land_mask


def compute_distances(land_mask: np.ndarray) -> pd.DataFrame:
    """Compute Haversine distance from each ocean cell to nearest land cell.

    Uses scipy EDT to find the nearest land pixel index, then vectorized
    Haversine for accurate great-circle distance.
    """
    from scipy.ndimage import distance_transform_edt

    log.info("Running distance_transform_edt...")
    # EDT on inverted mask: distance for ocean cells to nearest land cell
    # return_indices gives the row/col of the nearest land cell
    _, nearest_indices = distance_transform_edt(
        ~land_mask, return_distances=True, return_indices=True
    )

    # Build coordinate arrays for all cells
    lat_ll = (np.arange(N_LAT) * RES - 90.0).round(1)  # lower-left lat
    lon_ll = (np.arange(N_LON) * RES - 180.0).round(1)  # lower-left lon
    lat_centers = lat_ll + RES / 2
    lon_centers = lon_ll + RES / 2

    # Ocean mask = cells that are NOT land
    ocean_rows, ocean_cols = np.where(~land_mask)
    n_ocean = len(ocean_rows)
    log.info("  Ocean cells: %s", f"{n_ocean:,}")

    # Centers of ocean cells
    ocean_lat_c = lat_centers[ocean_rows]
    ocean_lon_c = lon_centers[ocean_cols]

    # Centers of their nearest land cells
    near_rows = nearest_indices[0][ocean_rows, ocean_cols]
    near_cols = nearest_indices[1][ocean_rows, ocean_cols]
    land_lat_c = lat_centers[near_rows]
    land_lon_c = lon_centers[near_cols]

    # Vectorized Haversine
    log.info("Computing Haversine distances...")
    R = 6371.0  # Earth radius in km
    lat1 = np.radians(ocean_lat_c)
    lat2 = np.radians(land_lat_c)
    dlat = lat2 - lat1
    dlon = np.radians(land_lon_c - ocean_lon_c)

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    distance_km = 2 * R * np.arcsin(np.sqrt(a))

    # Float precision fix: round coords to 0.1° grid
    cell_ll_lat = (ocean_rows * RES - 90.0)
    cell_ll_lon = (ocean_cols * RES - 180.0)
    cell_ll_lat = (cell_ll_lat * 10).round(0) / 10
    cell_ll_lon = (cell_ll_lon * 10).round(0) / 10

    df = pd.DataFrame({
        "cell_ll_lat": cell_ll_lat,
        "cell_ll_lon": cell_ll_lon,
        "distance_to_shore_km": distance_km.round(2),
    })

    log.info("  Distance range: %.1f – %.1f km", df["distance_to_shore_km"].min(),
             df["distance_to_shore_km"].max())
    return df


def main():
    t0 = time.time()

    land_mask = rasterize_land()
    df = compute_distances(land_mask)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False, engine="pyarrow")
    log.info("Saved %s (%s rows, %.1f MB)",
             OUTPUT_PATH.name, f"{len(df):,}", OUTPUT_PATH.stat().st_size / 1e6)
    log.info("Done in %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()
