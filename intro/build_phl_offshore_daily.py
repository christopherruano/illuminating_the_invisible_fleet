"""
Build daily dark fishing rate for Philippine offshore (>100km) from raw SAR detections.

Steps:
  1. Load all SAR detection CSVs, pre-filter to PHL bounding box
  2. Grid to 0.1° cells, join to PHL EEZ + distance filter
  3. Count dark detections and unique scenes per day
  4. Save to intro/phl_offshore_daily.parquet
"""
import numpy as np
import pandas as pd
from pathlib import Path
import time

ROOT = Path("/Users/chrisruano/Research/Thesis_redux")

# ── PHL offshore cell set ─────────────────────────────────────────────
eez = pd.read_parquet(ROOT / "eezs" / "cell_eez_lookup.parquet")
dist = pd.read_parquet(ROOT / "eezs" / "cell_distance_to_shore.parquet")

phl_cells = eez[eez["eez_id"] == 8322][["cell_ll_lat", "cell_ll_lon"]].merge(
    dist, on=["cell_ll_lat", "cell_ll_lon"]
)
offshore_cells = phl_cells[phl_cells["distance_to_shore_km"] > 100][["cell_ll_lat", "cell_ll_lon"]]
nearshore_cells = phl_cells[phl_cells["distance_to_shore_km"] <= 100][["cell_ll_lat", "cell_ll_lon"]]

# Convert to sets for fast lookup
offshore_set = set(zip(offshore_cells["cell_ll_lat"], offshore_cells["cell_ll_lon"]))
nearshore_set = set(zip(nearshore_cells["cell_ll_lat"], nearshore_cells["cell_ll_lon"]))
print(f"PHL offshore cells: {len(offshore_set)}, nearshore: {len(nearshore_set)}")

# PHL bounding box (generous) for pre-filtering
LAT_MIN, LAT_MAX = 4.0, 22.5
LON_MIN, LON_MAX = 115.0, 130.0

# ── Process SAR detection files ───────────────────────────────────────
det_dir = ROOT / "radar" / "detections"
det_files = sorted(det_dir.glob("*.csv"))
print(f"SAR detection files: {len(det_files)}")

records_offshore = []
records_nearshore = []
t0 = time.time()

for i, fpath in enumerate(det_files):
    # Read with pre-filter on bounding box
    df = pd.read_csv(fpath, usecols=["scene_id", "timestamp", "lat", "lon",
                                       "matching_score", "fishing_score"])

    # Bounding box filter
    mask = (df["lat"] >= LAT_MIN) & (df["lat"] <= LAT_MAX) & \
           (df["lon"] >= LON_MIN) & (df["lon"] <= LON_MAX)
    df = df[mask].copy()

    if len(df) == 0:
        continue

    # Grid to 0.1° cells (floor to lower-left)
    df["cell_ll_lat"] = np.floor(df["lat"] * 10) / 10
    df["cell_ll_lon"] = np.floor(df["lon"] * 10) / 10

    # Classify: dark = unmatched (matching_score < 1 or NaN) AND fishing (fishing_score > 0.5)
    # Actually use same logic as process_sar_monthly: matched = matching_score >= 1
    df["is_matched"] = df["matching_score"].fillna(0) >= 1
    df["is_fishing"] = df["fishing_score"].fillna(0) > 0.5
    df["is_dark_fishing"] = ~df["is_matched"] & df["is_fishing"]

    # Extract date from timestamp
    df["date"] = pd.to_datetime(df["timestamp"].str[:10])

    # Separate into offshore and nearshore
    cell_keys = list(zip(df["cell_ll_lat"], df["cell_ll_lon"]))
    df["is_offshore"] = [k in offshore_set for k in cell_keys]
    df["is_nearshore"] = [k in nearshore_set for k in cell_keys]

    for zone, zone_mask, zone_records in [
        ("offshore", df["is_offshore"], records_offshore),
        ("nearshore", df["is_nearshore"], records_nearshore),
    ]:
        zdf = df[zone_mask]
        if len(zdf) == 0:
            continue
        daily = zdf.groupby("date").agg(
            n_detections=("lat", "count"),
            n_dark_fishing=("is_dark_fishing", "sum"),
            n_scenes=("scene_id", "nunique"),
        ).reset_index()
        zone_records.extend(daily.to_dict("records"))

    if (i + 1) % 20 == 0:
        print(f"  Processed {i+1}/{len(det_files)} files, "
              f"{len(records_offshore)} offshore days, "
              f"{len(records_nearshore)} nearshore days "
              f"({time.time()-t0:.0f}s)")

print(f"Done in {time.time()-t0:.0f}s")

# ── Aggregate and save ────────────────────────────────────────────────
for zone, records, out_name in [
    ("offshore", records_offshore, "phl_offshore_daily.parquet"),
    ("nearshore", records_nearshore, "phl_nearshore_daily.parquet"),
]:
    if not records:
        print(f"No {zone} records found!")
        continue
    daily = pd.DataFrame(records)
    # Multiple files can contribute to same day — aggregate
    daily = daily.groupby("date").agg(
        n_detections=("n_detections", "sum"),
        n_dark_fishing=("n_dark_fishing", "sum"),
        n_scenes=("n_scenes", "sum"),  # scenes from different files on same day
    ).reset_index()
    daily["dark_rate"] = daily["n_dark_fishing"] / daily["n_scenes"].clip(lower=1)
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date").reset_index(drop=True)

    out = ROOT / "intro" / out_name
    daily.to_parquet(out, index=False)
    print(f"\n{zone.upper()}: {len(daily)} days, {daily['n_dark_fishing'].sum():.0f} dark detections")
    print(f"  Date range: {daily['date'].min()} to {daily['date'].max()}")
    print(f"  Saved to {out}")
