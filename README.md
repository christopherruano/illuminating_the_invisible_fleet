# Illuminating the Invisible Fleet: Satellite Measurement of Dark Fishing and Its Economic Consequences

**Christopher Esteban Gomes Ruaño**
A Harvard College Senior Thesis
Department of Economics, March 2026

> **[Read the full thesis (PDF)](final_draft/main.pdf)**

## Overview

This repository contains the code and pipeline for constructing a global index of illegal, unreported, and unregulated (IUU) fishing — the **Dark Fishing Index (DFI)** — and estimating its economic consequences. The core insight is that satellite sensors detect *all* vessel presence (including those without cooperative tracking), while AIS/VMS systems only observe *compliant* vessels. The gap between the two reveals suspected IUU activity.

The DFI covers **275 Exclusive Economic Zones** at **monthly frequency** from **2017–2025**, built from three independent satellite sources:

| Sensor | What it sees | Resolution |
|--------|-------------|------------|
| **VIIRS** (nighttime lights) | Vessel lights at night | 15 arcsec → 0.1° grid |
| **SAR** (synthetic aperture radar) | Metallic objects day/night, any weather | Native detections → 0.1° grid |
| **Sentinel-2** (optical) | Daytime vessel signatures | H3 level-7 → 0.1° grid |

## Key Findings

1. **Displacement**: Dark fishing surges force legal fishing effort off productive grounds and into waters with two-thirds the biological productivity, implying one-third lower catch per hour. The effect spans more than 400,000 cells across 191 EEZs, survives formal pre-trend, permutation, and placebo tests, and propagates across neighboring cells before fully offsetting the initial attraction.

2. **Welfare and markets**: A one-standard-deviation increase in dark fishing exposure is associated with 53% lower catch and 44% lower fishing revenue for species targeted by illegal harvest. In countries with directly measured dockside prices, the same exposure is associated with 18% higher prices consistent with local scarcity. Extrapolating implies annual global catch losses of roughly 6 million tonnes and revenue shortfalls on the order of $4 billion, with developing-country fisheries bearing approximately 80% of the burden.

3. **Enforcement and institutions**: Institutional quality, not enforcement spending, predicts lower dark fishing rates. No form of enforcement spending reduces the damage each event inflicts — the sole exception is R&D investment in monitoring and analytical infrastructure, which predicts dark-fishing reductions independent of governance, consistent with measurement being the binding constraint.

4. **Policy simulation**: An LLM-based agent model (SHADOW — *Simulation of Hidden Activity and Displacement in Ocean Waters*) achieves 83% directional accuracy in predicting dark fishing responses to policy changes in blind out-of-sample evaluations, performing best where policymaker intuition is most likely to mislead.

## Repository Structure

```
├── src/                        # Core data pipeline
│   ├── process_viirs_monthly.py    # VIIRS GeoTIFF → 0.1° grid parquet
│   ├── process_sar_monthly.py      # SAR detections → 0.1° grid parquet
│   ├── process_optical_monthly.py  # Sentinel-2 H3 → 0.1° grid parquet
│   ├── process_chl_monthly.py      # Chlorophyll-a from CMEMS
│   ├── process_sst_monthly.py      # Sea surface temperature from CMEMS
│   ├── process_npp_monthly.py      # Net primary productivity
│   ├── process_ship_density.py     # Ship density rasters → parquet
│   ├── build_cell_indices.py       # Combine sensors → DFI per cell-month
│   ├── fetch_ais_*.py              # AIS data from BigQuery/GFW
│   ├── fetch_comtrade_fish.py      # UN Comtrade trade data
│   ├── fetch_sau_prices.py         # Sea Around Us ex-vessel prices
│   ├── orchestrate.py              # BigQuery SQL pipeline driver
│   └── rebuild_viirs_qf1.py        # QF=1 high-confidence filter
│
├── sql/                        # BigQuery SQL templates
│   ├── 01_ais_effort.sql           # AIS fishing effort (GFW public data)
│   ├── 02_vms_effort.sql           # VMS aggregation to EEZ-month
│   ├── 03_dark_effort.sql          # Combined dark detections to EEZ-month
│   ├── 04_panel_eez_month.sql      # Final IUU panel construction
│   └── 05_qa_checks.sql            # Validation queries
│
├── index_redux/                # Index construction and downstream analysis
│   ├── v2_core.py                  # EEZ-level DFI panel builder
│   ├── price_channel.py            # Price/catch/revenue regressions
│   ├── displacement.py             # Cell-level displacement analysis
│   ├── enforcement.py              # Enforcement IV regressions
│   └── section*_redux.py           # Section-specific figure generators
│
├── analysis/                   # Statistical analysis scripts
│   ├── causal_identification_v2.py # Distributed lag IRF, permutation tests
│   ├── displacement_pretrends_robustness.py
│   ├── enforcement_iv_final.py     # Enforcement instrumental variables
│   ├── offshore_100km_v2.py        # Offshore filtering robustness
│   └── ...                         # (~95 analysis scripts)
│
├── intro/                      # Case study analysis and figures
│   ├── explore_argentina_sensors.py
│   ├── explore_philippines_*.py
│   ├── explore_chile_peru_*.py
│   └── test_cny_*.py              # Chinese New Year identification tests
│
├── experiments/                # Agent-based model (ABM)
│   └── spatial_incursion_tests/    # Spatial incursion simulation
│       ├── centaur_fasrc.py        # FASRC cluster runner
│       ├── behavioral_calibration.py
│       └── ...                     # (~47 simulation scripts)
│
├── extensions/                 # Extended analyses
│   └── *.py                        # Species distributions, stock health, etc.
│
├── figures/                    # Figure generation scripts
│   └── v2_*.py                     # Publication-quality figures
│
├── final_draft/
│   └── main.pdf                    # Compiled thesis
│
└── config.yaml                 # BigQuery project/dataset configuration
```

## Data Pipeline

The pipeline has two stages:

### Stage 1: Local Satellite Processing (Python)

Each satellite source is processed from raw data to standardized 0.1° grid-cell monthly parquets:

```bash
# VIIRS nighttime lights
python3 src/process_viirs_monthly.py --skip-existing --cleanup

# SAR radar detections
python3 src/process_sar_monthly.py --skip-existing --cleanup

# Sentinel-2 optical detections
python3 src/process_optical_monthly.py --skip-existing --cleanup

# Environmental covariates
python3 src/process_chl_monthly.py --skip-existing --cleanup
python3 src/process_sst_monthly.py --skip-existing --cleanup
python3 src/process_npp_monthly.py --skip-existing --cleanup
```

The three-state data model distinguishes:
- **Row with detections** → activity detected
- **Row with zero detections** → observed true zero
- **Row absent** → unobserved (NULL)

### Stage 2: BigQuery SQL Panel Construction

```bash
python3 -m src.orchestrate --config config.yaml
```

Executes templated SQL to join satellite detections with AIS/VMS cooperative tracking data, producing the final EEZ-month panel with the IUU index.

### Index Construction

```bash
# Build cell-level DFI (Bayesian smoothing → z-scores → sensor fusion)
python3 src/build_cell_indices.py

# Aggregate to EEZ-month panels
python3 -m index_redux.v2_core
```

## Data Sources

| Source | Provider | Access |
|--------|----------|--------|
| VIIRS boat detections | [Earth Observation Group](https://eogdata.mines.edu/) | Account required |
| SAR detections | [Global Fishing Watch](https://globalfishingwatch.org/) | Public via BigQuery |
| Sentinel-2 optical | [Global Fishing Watch](https://globalfishingwatch.org/) | Public via BigQuery |
| AIS fishing effort | [Global Fishing Watch](https://globalfishingwatch.org/) | Public via BigQuery |
| VMS records | National fisheries agencies (10 countries) | On request |
| Chlorophyll-a / SST | [Copernicus Marine (CMEMS)](https://marine.copernicus.eu/) | Free account |
| Net primary productivity | [USF / CMEMS](https://coastwatch.pfeg.noaa.gov/erddap/) | Public |
| Trade prices | [UN Comtrade](https://comtradeplus.un.org/) | API key required |
| Ex-vessel prices | [Sea Around Us](https://www.seaaroundus.org/) | Public |
| EEZ boundaries | [Flanders Marine Institute](https://www.marineregions.org/) | Public (v12) |

**Raw data files are not included in this repository due to size (~50 GB total). Data is available on request — contact cruano555@gmail.com.**

## Installation

```bash
# Clone the repository
git clone https://github.com/christopherruano/illuminating_the_invisible_fleet.git
cd illuminating_the_invisible_fleet

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure credentials (see .env.example)
cp .env.example .env
# Edit .env with your credentials
```

### Requirements

- Python 3.10+
- Google Cloud BigQuery access (for AIS/satellite queries)
- CMEMS account (for oceanographic data)
- ~50 GB disk space for raw data

## Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```
EOG_USER=           # Earth Observation Group (VIIRS downloads)
EOG_PASS=
COMTRADE_API_KEY=   # UN Comtrade API
```

BigQuery configuration is in `config.yaml`.

## Citation

```bibtex
@thesis{ruano2026darkfishing,
  author  = {Rua{\~n}o, Christopher},
  title   = {Illuminating the Invisible Fleet: Satellite Measurement
             of Dark Fishing and Its Economic Consequences},
  school  = {Harvard University},
  year    = {2026},
  type    = {Senior Thesis},
  department = {Department of Economics}
}
```

## License

This code is provided for academic and research purposes. If you use this code or methodology in your work, please cite the thesis above.
