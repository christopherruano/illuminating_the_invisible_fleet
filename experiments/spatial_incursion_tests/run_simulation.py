#!/usr/bin/env python3
"""Spatial displacement simulation with legal + illegal fishermen incursion in an EEZ.

This tool runs without external APIs by default via a prompt-shaped heuristic policy,
but supports an OpenAI-backed mode if desired in later iterations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import matplotlib.pyplot as plt
except Exception:  # optional dependency
    plt = None


Coord = Tuple[int, int]


HEURISTIC_SYSTEM_PROMPT = (
    "You are a fishing captain in a spatial fishery model. "
    "Maximize long-run expected profit while accounting for travel costs, effort costs, "
    "and competition pressure. Return compact JSON only."
)

HEURISTIC_USER_PROMPT_TEMPLATE = (
    "Day={day}; role={role}; position={position}; days_at_sea={days_at_sea}; "
    "max_days_at_sea={max_days_at_sea}; effort={effort}; prices={prices}; "
    "candidate_cells={candidate_cells}; observed_illegal_cells={illegal_cells}; "
    "objective=maximize expected profit net costs and avoid high conflict cells when justified."
)

# --- Neutral LLM prompts: no mention of illegal/competition/avoidance ---

LLM_SYSTEM_PROMPT = (
    "You are a fishing captain operating in a grid-based fishery. "
    "Each day you choose which adjacent cell to fish in (or stay). "
    "Your catch is split equally among all vessels in the same cell. "
    "You pay a fixed daily cost, travel cost per step from dock, and effort cost. "
    "You must return to dock before exceeding your maximum days at sea. "
    "Your goal: maximize cumulative profit over the season. "
    "Respond with JSON only: {\"target_row\": int, \"target_col\": int, \"rationale\": str}"
)


class LLMClient:
    """Thin wrapper around OpenAI chat completions with caching and retry."""

    def __init__(self, config: dict):
        try:
            import openai
        except ImportError:
            raise ImportError(
                "openai package required for LLM policy mode. "
                "Install with: pip install openai>=1.0.0"
            )
        import os
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            # Try loading from .env file
            env_path = Path(__file__).resolve().parents[2] / ".env"
            if env_path.exists():
                for line in env_path.read_text().splitlines():
                    line = line.strip()
                    if line.startswith("OPENAI_API_KEY=") and not line.startswith("#"):
                        api_key = line.split("=", 1)[1].strip().strip("\"'")
                        break
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY not found. Set it as an environment variable "
                "or add it to the project .env file."
            )
        self.client = openai.OpenAI(api_key=api_key)
        self.model = config.get("llm_model", "gpt-4o-mini")
        self.max_retries = config.get("llm_max_retries", 2)
        self.temperature = config.get("temperature", 0.6)
        self.cache_enabled = config.get("llm_cache_enabled", True)
        self._cache: Dict[str, str] = {}
        self.total_tokens_in = 0
        self.total_tokens_out = 0
        self.total_calls = 0
        self.cache_hits = 0

    def complete(self, system_prompt: str, user_prompt: str, obs_hash: str) -> Tuple[str, bool, int, int]:
        """Call the LLM or return cached response.

        Returns (response_text, cache_hit, tokens_in, tokens_out).
        On exhausted retries, returns ("FALLBACK", False, 0, 0).
        """
        if self.cache_enabled and obs_hash in self._cache:
            self.cache_hits += 1
            return self._cache[obs_hash], True, 0, 0

        self.total_calls += 1
        for attempt in range(1 + self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=100,
                    temperature=self.temperature,
                )
                text = resp.choices[0].message.content or ""
                tokens_in = resp.usage.prompt_tokens if resp.usage else 0
                tokens_out = resp.usage.completion_tokens if resp.usage else 0
                self.total_tokens_in += tokens_in
                self.total_tokens_out += tokens_out
                if self.cache_enabled:
                    self._cache[obs_hash] = text
                return text, False, tokens_in, tokens_out
            except Exception:
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2 ** attempt))  # exponential backoff
                    continue
                return "FALLBACK", False, 0, 0

    def estimated_cost(self, n_calls: int) -> float:
        """Rough USD cost estimate for gpt-4o-mini."""
        avg_in = 350
        avg_out = 40
        # gpt-4o-mini pricing: $0.15/1M input, $0.60/1M output
        return n_calls * (avg_in * 0.15 / 1e6 + avg_out * 0.60 / 1e6)


@dataclass
class Fisher:
    fisher_id: int
    role: str  # legal | illegal
    position: Coord
    effort: int
    risk_tolerance: float
    days_at_sea: int = 0
    cash: float = 0.0
    active: bool = True
    mode: str = "fishing"  # "fishing" or "transit"
    transit_target: Coord | None = None


@dataclass
class Patrol:
    position: Coord
    detection_range: int   # Manhattan distance for detecting illegal vessels
    fine_amount: float     # $ penalty per detection
    speed: int             # cells per day


class Simulation:
    def __init__(self, config: dict, outdir: Path, day_callback=None):
        self.config = config
        self.outdir = outdir
        self.day_callback = day_callback
        self.rng = random.Random(config["seed"])
        self.rows = config["grid_rows"]
        self.cols = config["grid_cols"]
        self.origin = (0, 0)
        self.depletion: Dict[Coord, float] = {(r, c): 0.0 for r in range(self.rows) for c in range(self.cols)}
        self.illegal_sightings: Dict[Coord, int] = {(r, c): 0 for r in range(self.rows) for c in range(self.cols)}

        # Detect config mode: legacy two-species vs new single-species productivity
        self.use_legacy_species = "species" in config and "productivity_source" not in config
        self.transit_speed = config.get("transit_speed", 1)
        self.detection_range = config.get("detection_range", 999)

        # Initialize productivity map (new mode) or skip (legacy)
        self.productivity: Dict[Coord, float] = {}
        if not self.use_legacy_species:
            self._init_productivity()

        self.fishers: List[Fisher] = []
        self._init_fishers()

        # Fuel price path and endogenous fish market (new mode only)
        if not self.use_legacy_species:
            self.fuel_base = config.get("fuel_base_price", config["travel_cost_per_step"])
            self.fuel_mean_reversion = config.get("fuel_mean_reversion", 0.05)
            self.fuel_volatility = config.get("fuel_volatility", 3.0)
            self.fuel_share_fixed = config.get("fuel_share_fixed", 0.3)
            self.fuel_share_effort = config.get("fuel_share_effort", 0.2)
            fuel_rng = random.Random(config["seed"] + 7)
            self.fuel_path = self._generate_fuel_path(fuel_rng, config["season_days"])
            self.demand_reference = config.get("demand_reference", None)
            self.demand_elasticity = config.get("demand_elasticity", -2.0)
            self.market_smoothing = config.get("market_smoothing", 0.3)
            self.price_floor = config.get("price_floor", 400)
            self.price_ceiling = config.get("price_ceiling", 3000)
            self.base_fish_price = config.get("price_per_ton", 1200)
            self.supply_ma = None
            self.current_fish_price = self.base_fish_price
            self.daily_landings_history = []

        # Enforcement patrol agent (new mode only)
        if not self.use_legacy_species and self.config.get("patrol_enabled", False):
            self.patrol = Patrol(
                position=self.origin,
                detection_range=config.get("patrol_detection_range", 3),
                fine_amount=config.get("patrol_fine", 5000),
                speed=config.get("patrol_speed", 2),
            )
        else:
            self.patrol = None

        # Daily counters for new metrics (reset each day in run())
        self.daily_imitation_count = 0
        self.daily_patrol_fines = 0

        self.policy = config.get("policy", "heuristic")
        self.llm_client = None
        if self.policy == "llm":
            self.llm_client = LLMClient(config)
            n_agents = config["legal_fishers"] + config["illegal_fishers"]
            n_calls = config["season_days"] * n_agents
            est = self.llm_client.estimated_cost(n_calls)
            print(f"LLM policy: ~{n_calls} API calls, estimated cost ~${est:.2f}")

        self.agent_events_path = outdir / "agent_events.jsonl"
        self.llm_events_path = outdir / "llm_events.jsonl"
        self.metrics_path = outdir / "metrics.csv"

        self.agent_events_fh = self.agent_events_path.open("w", encoding="utf-8")
        self.llm_events_fh = self.llm_events_path.open("w", encoding="utf-8")
        self.metrics_fh = self.metrics_path.open("w", newline="", encoding="utf-8")
        self.metrics_writer = csv.DictWriter(
            self.metrics_fh,
            fieldnames=[
                "day",
                "legal_total_catch_tons",
                "illegal_total_catch_tons",
                "legal_mean_profit",
                "illegal_mean_profit",
                "mean_distance_from_dock_legal",
                "mean_distance_from_dock_illegal",
                "legal_displacement_index",
                "legal_dist_from_illegal_centroid",
                "cell_overlap_rate",
                "active_legal",
                "active_illegal",
                "fuel_price",
                "fish_price",
                "mean_depletion",
                "max_depletion",
                "unique_cells_legal",
                "patrol_fines",
                "imitation_count",
            ],
        )
        self.metrics_writer.writeheader()

    def _init_fishers(self) -> None:
        for i in range(self.config["legal_fishers"]):
            effort = i % 3
            self.fishers.append(
                Fisher(
                    fisher_id=i,
                    role="legal",
                    position=self.origin,
                    effort=effort,
                    risk_tolerance=self.config["risk_tolerance_legal"][i],
                )
            )
            if not self.use_legacy_species:
                f = self.fishers[-1]
                f.agent_rng = random.Random(self.config["seed"] * 1000 + f.fisher_id)
                f.catch_memory = {}        # Dict[Coord, float] — EMA of past catches per cell
                f.stickiness_cell = None   # last cell fished in
                # Stagger dock-return cycles: each fisher resets to its stagger value,
                # giving permanently different cycle lengths (no resync after first trip)
                # Cap at 3 to avoid excessively short trips for high-index fishers
                f.dock_stagger = i % 4
                f.days_at_sea = i % 4

        # Illegal fleet entry point: configurable, default = far corner
        illegal_entry = self.config.get("illegal_entry_point", None)
        if illegal_entry:
            illegal_origin = (illegal_entry[0], illegal_entry[1])
        else:
            illegal_origin = (self.rows - 1, self.cols - 1)

        for i in range(self.config["illegal_fishers"]):
            effort = 2 if i % 2 == 0 else 1
            self.fishers.append(
                Fisher(
                    fisher_id=100 + i,
                    role="illegal",
                    position=illegal_origin,
                    effort=effort,
                    risk_tolerance=self.config["risk_tolerance_illegal"][i],
                    active=False,
                )
            )
            if not self.use_legacy_species:
                f = self.fishers[-1]
                f.agent_rng = random.Random(self.config["seed"] * 1000 + f.fisher_id)
                f.catch_memory = {}
                f.stickiness_cell = None

    def _init_productivity(self) -> None:
        """Initialize spatial productivity field from config.

        Synthetic mode: Gaussian hotspots placed with seeded RNG.
        CHL mode: Load real CHL data from a parquet file.
        Both produce self.productivity[cell] in [0, 1].
        """
        source = self.config.get("productivity_source", "synthetic")

        if source == "chl":
            self._init_productivity_chl()
        else:
            self._init_productivity_synthetic()

    def _init_productivity_synthetic(self) -> None:
        """Generate spatially autocorrelated productivity with Gaussian hotspots.

        Supports explicit hotspot placement via config["productivity_centers"]
        (list of [row, col, intensity]) or random placement with directional bias
        via config["productivity_hotspot_bias"]: "offshore" (default), "coastal", "uniform".
        """
        sigma = self.config.get("productivity_kernel_sigma", 2.5)
        background = self.config.get("productivity_background", 0.05)

        # Explicit centers override random placement
        explicit = self.config.get("productivity_centers", None)
        if explicit:
            centers = [(c[0], c[1], c[2]) for c in explicit]
        else:
            n_hotspots = self.config.get("productivity_hotspots", 3)
            bias = self.config.get("productivity_hotspot_bias", "offshore")
            hotspot_rng = random.Random(self.config["seed"] + 42)
            centers = []
            for _ in range(n_hotspots):
                if bias == "coastal":
                    r = hotspot_rng.randint(0, max(1, self.rows // 3))
                    c = hotspot_rng.randint(0, self.cols - 1)
                elif bias == "uniform":
                    r = hotspot_rng.randint(0, self.rows - 1)
                    c = hotspot_rng.randint(0, self.cols - 1)
                else:  # offshore (default, backward-compatible)
                    r = hotspot_rng.randint(max(2, self.rows // 3), self.rows - 1)
                    c = hotspot_rng.randint(max(2, self.cols // 3), self.cols - 1)
                intensity = hotspot_rng.uniform(0.6, 1.0)
                centers.append((r, c, intensity))

        # Compute raw productivity as sum of Gaussian kernels + background
        raw: Dict[Coord, float] = {}
        for r in range(self.rows):
            for c in range(self.cols):
                val = background
                for cr, cc, intensity in centers:
                    dist_sq = (r - cr) ** 2 + (c - cc) ** 2
                    val += intensity * math.exp(-dist_sq / (2 * sigma ** 2))
                raw[(r, c)] = val

        # Normalize to [0, 1]
        max_val = max(raw.values())
        min_val = min(raw.values())
        rng = max_val - min_val if max_val > min_val else 1.0
        for cell in raw:
            self.productivity[cell] = (raw[cell] - min_val) / rng

    def _init_productivity_chl(self) -> None:
        """Load real CHL data and map onto the simulation grid."""
        import pyarrow.parquet as pq

        chl_file = self.config.get("chl_file")
        if not chl_file:
            print("  WARNING: chl_file not specified, falling back to synthetic")
            self._init_productivity_synthetic()
            return

        chl_path = Path(chl_file)
        if not chl_path.exists():
            print(f"  WARNING: {chl_file} not found, falling back to synthetic")
            self._init_productivity_synthetic()
            return

        lat_min = self.config.get("chl_lat_min", -20.0)
        lon_min = self.config.get("chl_lon_min", -80.0)

        table = pq.read_table(chl_path)
        df_cols = table.column_names
        # Expect i_lat, i_lon, chl_mean columns
        lat_col = "i_lat" if "i_lat" in df_cols else "lat"
        lon_col = "i_lon" if "i_lon" in df_cols else "lon"
        chl_col = "chl_mean" if "chl_mean" in df_cols else "chl"

        lats = table.column(lat_col).to_pylist()
        lons = table.column(lon_col).to_pylist()
        chls = table.column(chl_col).to_pylist()

        # Filter to the NxN patch starting at (lat_min, lon_min) with 0.1° cells
        cell_size = 0.1
        chl_grid: Dict[Tuple[int, int], List[float]] = {}
        for lat, lon, chl in zip(lats, lons, chls):
            if chl is None or chl <= 0:
                continue
            # Map real coordinates to grid row/col
            grid_r = int((lat - lat_min) / cell_size)
            grid_c = int((lon - lon_min) / cell_size)
            if 0 <= grid_r < self.rows and 0 <= grid_c < self.cols:
                chl_grid.setdefault((grid_r, grid_c), []).append(chl)

        # Average CHL per cell, fill missing with small value
        raw: Dict[Coord, float] = {}
        for r in range(self.rows):
            for c in range(self.cols):
                vals = chl_grid.get((r, c), [])
                raw[(r, c)] = sum(vals) / len(vals) if vals else 0.01

        # Normalize to [0, 1]
        max_val = max(raw.values())
        min_val = min(raw.values())
        rng = max_val - min_val if max_val > min_val else 1.0
        for cell in raw:
            self.productivity[cell] = (raw[cell] - min_val) / rng

    def _distance(self, a: Coord, b: Coord) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _neighbors(self, pos: Coord) -> List[Coord]:
        r, c = pos
        options = [(r, c), (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        return [(rr, cc) for rr, cc in options if 0 <= rr < self.rows and 0 <= cc < self.cols]

    def _reachable_cells(self, pos: Coord, radius: int) -> List[Coord]:
        """All cells within Manhattan distance `radius` of `pos`."""
        cells = []
        for r in range(max(0, pos[0] - radius), min(self.rows, pos[0] + radius + 1)):
            for c in range(max(0, pos[1] - radius), min(self.cols, pos[1] + radius + 1)):
                if abs(r - pos[0]) + abs(c - pos[1]) <= radius:
                    cells.append((r, c))
        return cells

    def _species_biomass(self, cell: Coord) -> Dict[str, float]:
        """Legacy two-species biomass model (backward-compatible)."""
        dist = self._distance(self.origin, cell)
        dep = self.depletion[cell]
        h_cfg = self.config["species"]["herring"]
        c_cfg = self.config["species"]["cod"]

        herring_base = h_cfg["base_biomass"] * max(0.2, 1.2 - 0.18 * dist)
        cod_base = c_cfg["base_biomass"] * max(0.0, (dist - 1) * 0.35)

        noise_h = self.rng.uniform(0.85, 1.15)
        noise_c = self.rng.uniform(0.85, 1.15)

        herring = max(0.0, herring_base * noise_h * (1.0 - dep))
        cod = max(0.0, cod_base * noise_c * (1.0 - dep))
        return {"herring": herring, "cod": cod}

    def _cell_biomass(self, cell: Coord, day: int = 0) -> float:
        """Single-species biomass driven by productivity map, with optional seasonal variation."""
        base = self.config.get("base_biomass", 200)
        prod = self.productivity.get(cell, 0.0)
        dep = self.depletion[cell]
        noise = self.rng.uniform(0.85, 1.15)
        # Seasonal variation (peaks around day 91 "summer", troughs around day 274 "winter")
        amplitude = self.config.get("seasonal_amplitude", 0.0)
        if amplitude > 0 and day > 0:
            seasonal = 1.0 + amplitude * math.sin(2 * math.pi * day / 365)
        else:
            seasonal = 1.0
        return max(0.0, base * prod * (1.0 - dep) * noise * seasonal)

    def _generate_fuel_path(self, rng: random.Random, n_days: int) -> list:
        """Ornstein-Uhlenbeck fuel price path, pre-generated for reproducibility."""
        mu = self.fuel_base
        theta = self.fuel_mean_reversion
        sigma = self.fuel_volatility
        path = [mu]
        for _ in range(n_days):
            price = path[-1] + theta * (mu - path[-1]) + sigma * rng.gauss(0, 1)
            path.append(max(5.0, price))
        return path

    def _fuel_price(self, day: int) -> float:
        """Current fuel price for the given day."""
        if self.use_legacy_species:
            return self.config["travel_cost_per_step"]
        return self.fuel_path[min(day, len(self.fuel_path) - 1)]

    def _effective_costs(self, day: int) -> tuple:
        """Returns (eff_fixed, eff_travel, eff_effort_dict) incorporating fuel price.

        Fuel affects costs with different fuel shares:
        - travel_cost_per_step: 100% fuel
        - fixed_daily_cost: fuel_share_fixed (default 30%)
        - effort_operating_cost: fuel_share_effort (default 20%)
        """
        if self.use_legacy_species:
            return (
                self.config["fixed_daily_cost"],
                self.config["travel_cost_per_step"],
                self.config["effort_operating_cost"],
            )
        fuel = self._fuel_price(day)
        ratio = fuel / self.fuel_base
        eff_fixed = self.config["fixed_daily_cost"] * (1 - self.fuel_share_fixed + self.fuel_share_fixed * ratio)
        eff_travel = fuel  # 100% fuel
        eff_effort = {}
        for k, v in self.config["effort_operating_cost"].items():
            eff_effort[k] = v * (1 - self.fuel_share_effort + self.fuel_share_effort * ratio)
        return eff_fixed, eff_travel, eff_effort

    def _fish_price(self) -> float:
        """Current endogenous fish price."""
        if self.use_legacy_species:
            return self.config.get("price_per_ton", 1200)
        return self.current_fish_price

    def _update_market(self, total_landings: float, day: int) -> None:
        """Update supply moving average and endogenous fish price after daily harvest.

        Auto-calibrates demand_reference from mean pre-incursion catch (days 20 to incursion-1).
        Uses isoelastic inverse demand: price = base * (Q_ref / supply_ma)^(1/|elasticity|).
        """
        if self.use_legacy_species:
            return
        self.daily_landings_history.append(total_landings)

        # Auto-calibrate demand_reference from pre-incursion catch
        if self.demand_reference is None:
            incursion = self.config["incursion_day"]
            if day >= incursion - 1 and day >= 20:
                # Calibrate from days 20 through incursion-1
                pre_catch = self.daily_landings_history[19:incursion - 1]
                if pre_catch:
                    self.demand_reference = statistics.mean(pre_catch)
                else:
                    self.demand_reference = max(1.0, total_landings)
            elif day < 20:
                # Still in warmup — price stays at base
                return
            else:
                # Between day 20 and incursion: use running mean so far
                self.demand_reference = statistics.mean(self.daily_landings_history[19:])

        # Initialize supply_ma on first real update
        if self.supply_ma is None:
            self.supply_ma = self.demand_reference

        alpha = self.market_smoothing
        self.supply_ma = alpha * total_landings + (1 - alpha) * self.supply_ma

        elasticity = abs(self.demand_elasticity)
        if elasticity > 0 and self.supply_ma > 0:
            raw_price = self.base_fish_price * (self.demand_reference / max(1.0, self.supply_ma)) ** (1.0 / elasticity)
        else:
            raw_price = self.base_fish_price
        self.current_fish_price = max(self.price_floor, min(self.price_ceiling, raw_price))

    def _visible_illegal(self, fisher: Fisher) -> Dict[Coord, int]:
        """Illegal vessel positions visible to this fisher.

        Legal fishers: see illegal vessels within detection_range.
        Illegal fishers: see nothing (no AIS access).
        """
        if fisher.role == "illegal":
            return {}
        visible: Dict[Coord, int] = {}
        for f in self.fishers:
            if f.active and f.role == "illegal":
                if self._distance(fisher.position, f.position) <= self.detection_range:
                    visible[f.position] = visible.get(f.position, 0) + 1
        return visible

    def _visible_legal(self, fisher: Fisher) -> Dict[Coord, int]:
        """Legal vessel positions visible to this fisher.

        Legal fishers: see ALL legal positions (AIS = perfect info).
        Illegal fishers: see legal positions within detection_range only.
        """
        visible: Dict[Coord, int] = {}
        for f in self.fishers:
            if f.active and f.role == "legal" and f.fisher_id != fisher.fisher_id:
                if fisher.role == "legal" or self._distance(fisher.position, f.position) <= self.detection_range:
                    visible[f.position] = visible.get(f.position, 0) + 1
        return visible

    def _illegal_pressure_kernel(self, cell: Coord, visible_illegal: Dict[Coord, int], radius: int = 2) -> float:
        """Sum illegal sightings within Manhattan radius, with distance decay.

        Now uses per-fisher visible_illegal instead of global sightings.
        """
        pressure = 0.0
        for (r, c), count in visible_illegal.items():
            if count > 0:
                d = self._distance(cell, (r, c))
                if d <= radius:
                    pressure += count * (1.0 - d / (radius + 1))
        return pressure

    def _candidate_features(self, fisher: Fisher, cell: Coord,
                             visible_illegal: Dict[Coord, int] | None = None,
                             day: int = 0) -> dict:
        dist = self._distance(fisher.position, cell)

        if self.use_legacy_species:
            biomass = self._species_biomass(cell)
            expected = 0.0
            for s, b in biomass.items():
                q = self.config["species"][s]["q"]
                p = self.config["species"][s]["price_per_ton"]
                expected += q * max(1, fisher.effort) * b * p
            expected -= self.config["fixed_daily_cost"] + dist * self.config["travel_cost_per_step"]
            sightings = visible_illegal if visible_illegal is not None else self.illegal_sightings
            illegal_pressure = self._illegal_pressure_kernel(cell, sightings)
            return {
                "cell": [cell[0], cell[1]],
                "distance": dist,
                "expected_profit_proxy": int(expected),
                "illegal_pressure": round(illegal_pressure, 2),
                "herring_tons": int(round(biomass["herring"])),
                "cod_tons": int(round(biomass["cod"])),
            }

        # New single-species mode with endogenous prices
        biomass = self._cell_biomass(cell, day)
        q = self.config.get("catchability", 0.03)
        price = self._fish_price()
        eff_fixed, eff_travel, _ = self._effective_costs(day)
        expected = q * max(1, fisher.effort) * biomass * price
        expected -= eff_fixed + dist * eff_travel
        sightings = visible_illegal if visible_illegal is not None else {}
        illegal_pressure = self._illegal_pressure_kernel(cell, sightings)
        prod = self.productivity.get(cell, 0.0)
        return {
            "cell": [cell[0], cell[1]],
            "distance": dist,
            "expected_profit_proxy": int(expected),
            "illegal_pressure": round(illegal_pressure, 2),
            "fish_tons": int(round(biomass)),
            "productivity": round(prod, 3),
        }

    def _move_toward_dock(self, fisher: Fisher) -> Coord:
        """Move toward dock (origin). Uses transit_speed in new mode."""
        steps = self.transit_speed if not self.use_legacy_species else 1
        pos = fisher.position
        for _ in range(steps):
            candidates = self._neighbors(pos)
            pos = min(candidates, key=lambda c: self._distance(c, self.origin))
            if pos == self.origin:
                break
        return pos

    def _vessel_counts(self, exclude_id: int) -> Dict[Coord, int]:
        """Count active fishers per cell, excluding one fisher by ID."""
        counts: Dict[Coord, int] = {}
        for f in self.fishers:
            if f.active and f.fisher_id != exclude_id:
                counts[f.position] = counts.get(f.position, 0) + 1
        return counts

    def _choose_action(self, day: int, fisher: Fisher) -> Tuple[Coord, str]:
        """Returns (target_cell, mode) where mode is 'fishing' or 'transit'."""
        # Legal fishers must sail home one step at a time when time is running out.
        # Illegal/foreign fishers never need to return.
        if fisher.role == "legal":
            max_days = self.config["max_days_at_sea"][str(fisher.effort)]
            dist_home = self._distance(fisher.position, self.origin)
            # Account for transit speed: days needed = ceil(dist / speed)
            speed = self.transit_speed if not self.use_legacy_species else 1
            days_to_dock = math.ceil(dist_home / speed) if dist_home > 0 else 0
            if dist_home > 0 and days_to_dock >= max_days - fisher.days_at_sea:
                return self._move_toward_dock(fisher), "transit"

        if self.policy == "llm":
            return self._choose_action_llm(day, fisher)
        return self._choose_action_heuristic(day, fisher)

    def _choose_action_heuristic(self, day: int, fisher: Fisher) -> Tuple[Coord, str]:
        # Per-fisher visibility (asymmetric information)
        visible_illegal = self._visible_illegal(fisher)

        # Explore-Exploit-Imitate (EEI): legal fishers may copy the best peer's location
        if not self.use_legacy_species and fisher.role == "legal":
            p_imitate = self.config.get("imitation_rate", 0.0)
            if p_imitate > 0 and fisher.agent_rng.random() < p_imitate:
                best_peer = None
                best_cash = fisher.cash
                for f in self.fishers:
                    if f.active and f.role == "legal" and f.fisher_id != fisher.fisher_id:
                        if f.cash > best_cash:
                            best_peer = f
                            best_cash = f.cash
                if best_peer and best_peer.stickiness_cell:
                    # Move toward that peer's last known fishing cell
                    target = best_peer.stickiness_cell
                    candidates = self._neighbors(fisher.position)
                    chosen = min(candidates, key=lambda c: self._distance(c, target))
                    self.daily_imitation_count += 1
                    return chosen, "fishing"

        # Evaluate adjacent cells for immediate fishing
        candidates = self._neighbors(fisher.position)
        features = [self._candidate_features(fisher, c, visible_illegal, day) for c in candidates]

        # Build observation for logging
        if self.use_legacy_species:
            prices = {k: v["price_per_ton"] for k, v in self.config["species"].items()}
        else:
            prices = {"fish": round(self._fish_price(), 1)}

        obs = {
            "day": day,
            "role": fisher.role,
            "position": list(fisher.position),
            "days_at_sea": fisher.days_at_sea,
            "max_days_at_sea": self.config["max_days_at_sea"][str(fisher.effort)],
            "effort": fisher.effort,
            "prices": prices,
            "candidate_cells": features,
            "observed_illegal_cells": [[k[0], k[1], v] for k, v in visible_illegal.items() if v > 0],
        }
        obs_text = json.dumps(obs, sort_keys=True)
        obs_hash = hashlib.sha256(obs_text.encode("utf-8")).hexdigest()

        user_prompt = HEURISTIC_USER_PROMPT_TEMPLATE.format(
            day=day,
            role=fisher.role,
            position=obs["position"],
            days_at_sea=obs["days_at_sea"],
            max_days_at_sea=obs["max_days_at_sea"],
            effort=fisher.effort,
            prices=obs["prices"],
            candidate_cells=[f["cell"] for f in features],
            illegal_cells=obs["observed_illegal_cells"],
        )

        start = time.time()

        # Score adjacent cells for fishing
        # Pre-compute visible legal fleet for crowding penalty (new mode, legal only)
        if not self.use_legacy_species and fisher.role == "legal":
            visible_legal = self._visible_legal(fisher)
        else:
            visible_legal = {}

        best_fish_cell = fisher.position
        best_fish_score = -10**18
        for feat, cell in zip(features, candidates):
            profit = feat["expected_profit_proxy"]
            competition = feat["illegal_pressure"] if fisher.role == "legal" else 0
            risk_adjust = fisher.risk_tolerance * 120
            score = profit - competition * self.config["competition_penalty"] * (200 - risk_adjust)
            if self.use_legacy_species and fisher.role == "illegal":
                score += feat.get("cod_tons", 0) * 2 + feat["distance"] * 5
            elif not self.use_legacy_species and fisher.role == "illegal":
                score += feat.get("fish_tons", 0) * 0.5 + feat["distance"] * 5
                # Patrol deterrence: illegal fishers avoid cells near patrol
                if self.patrol:
                    patrol_dist = self._distance(cell, self.patrol.position)
                    if patrol_dist <= self.patrol.detection_range + 1:
                        score -= self.patrol.fine_amount * 0.5
            elif not self.use_legacy_species and fisher.role == "legal":
                # (a) Memory bonus: "I've done well here before"
                mem = fisher.catch_memory.get(cell, 0.0)
                score += mem * 60

                # (b) Stickiness: inertia for current cell
                if cell == fisher.position:
                    score += 350

                # (c) Per-agent exploration noise
                score += fisher.agent_rng.gauss(0, 120)

                # (d) Crowding penalty: visible legal vessels at cell
                legal_here = visible_legal.get(cell, 0)
                score -= legal_here * 300
            if score > best_fish_score:
                best_fish_score = score
                best_fish_cell = cell

        # Transit decision: consider distant cells if transit_speed > 1
        chosen_cell = best_fish_cell
        chosen_mode = "fishing"

        if self.transit_speed > 1 and not self.use_legacy_species:
            # Scan all reachable cells within a broader radius for better opportunities
            scan_radius = min(self.transit_speed * 3, max(self.rows, self.cols))
            distant_cells = self._reachable_cells(fisher.position, scan_radius)
            best_transit_cell = None
            best_transit_score = -10**18

            q = self.config.get("catchability", 0.03)
            price = self._fish_price()
            eff_fixed, eff_travel, _ = self._effective_costs(day)

            for cell in distant_cells:
                dist_from_here = self._distance(fisher.position, cell)
                if dist_from_here <= 1:
                    continue  # Already evaluated as fishing candidate
                # Estimate days to transit (ceiling of distance / transit_speed)
                transit_days = math.ceil(dist_from_here / self.transit_speed)
                # Opportunity cost: transit days with no catch but still paying costs
                transit_cost = transit_days * eff_fixed
                # Expected daily profit once fishing there
                biomass_est = self._cell_biomass(cell, day)
                dist_from_dock = self._distance(self.origin, cell)
                daily_revenue = q * max(1, fisher.effort) * biomass_est * price
                daily_cost = eff_fixed + dist_from_dock * eff_travel
                daily_profit = daily_revenue - daily_cost
                # Score: future value minus transit cost, discounted by time
                # Assume fisher will fish for ~10 days at destination before reassessing
                fishing_horizon = 10
                score = daily_profit * fishing_horizon - transit_cost
                # Penalize illegal pressure at destination
                illegal_p = self._illegal_pressure_kernel(cell, visible_illegal)
                if fisher.role == "legal":
                    risk_adjust = fisher.risk_tolerance * 120
                    score -= illegal_p * self.config["competition_penalty"] * (200 - risk_adjust) * fishing_horizon / 10
                # Per-agent noise for transit scoring (legal only)
                if not self.use_legacy_species and fisher.role == "legal":
                    score += fisher.agent_rng.gauss(0, 120)
                if score > best_transit_score:
                    best_transit_score = score
                    best_transit_cell = cell

            # Compare best transit to best immediate fishing
            # Transit is worth it if the distant cell's projected value beats staying
            if best_transit_cell and best_transit_score > best_fish_score * 10:
                # Move toward transit target by transit_speed steps
                chosen_mode = "transit"
                # Pathfind: move transit_speed steps toward target
                pos = fisher.position
                for _ in range(self.transit_speed):
                    step_candidates = self._neighbors(pos)
                    pos = min(step_candidates, key=lambda c: self._distance(c, best_transit_cell))
                    if pos == best_transit_cell:
                        break
                chosen_cell = pos
                fisher.transit_target = best_transit_cell

        latency_ms = int((time.time() - start) * 1000)
        response_json = {
            "target_row": int(chosen_cell[0]),
            "target_col": int(chosen_cell[1]),
            "mode": chosen_mode,
            "rationale": "utility-maximizing move",
        }

        llm_event = {
            "day": day,
            "agent_id": fisher.fisher_id,
            "role": fisher.role,
            "system_prompt": HEURISTIC_SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "observation_hash": obs_hash,
            "cache_hit": 0,
            "tokens_in": len(user_prompt.split()),
            "tokens_out": 8,
            "latency_ms": latency_ms,
            "fallback_used": 0,
            "model": "prompt_shaped_heuristic_v1",
            "response": response_json,
        }
        self.llm_events_fh.write(json.dumps(llm_event) + "\n")
        return chosen_cell, chosen_mode

    def _build_llm_user_prompt(self, day: int, fisher: Fisher,
                               features: List[dict],
                               vessel_counts: Dict[Coord, int],
                               visible_illegal: Dict[Coord, int] | None = None) -> str:
        """Build a neutral user prompt for the LLM — no mention of illegal/competition."""
        if self.use_legacy_species:
            prices = {k: v["price_per_ton"] for k, v in self.config["species"].items()}
        else:
            prices = {"fish": round(self._fish_price(), 1)}
        max_days = self.config["max_days_at_sea"][str(fisher.effort)]
        dist_home = self._distance(self.origin, fisher.position)
        role_label = "foreign" if fisher.role == "illegal" else "local"

        lines = [
            f"Day {day} of {self.config['season_days']}. You are a {role_label} fishing captain.",
            f"Position: row={fisher.position[0]}, col={fisher.position[1]}.",
            f"Days at sea: {fisher.days_at_sea}/{max_days}. Distance to dock: {dist_home}.",
            f"Effort level: {fisher.effort}. Cash: ${fisher.cash:.0f}.",
        ]
        if not self.use_legacy_species:
            eff_fixed, eff_travel, eff_effort = self._effective_costs(day)
            lines.append(f"Daily costs: fixed=${eff_fixed:.0f}, travel=${eff_travel:.0f}/step from dock, effort=${eff_effort[str(fisher.effort)]:.0f}.")
            lines.append(f"Fuel price: ${self._fuel_price(day):.1f}/step (base: ${self.fuel_base:.0f}).")
        else:
            lines.append(f"Daily costs: fixed=${self.config['fixed_daily_cost']}, travel=${self.config['travel_cost_per_step']}/step from dock, effort=${self.config['effort_operating_cost'][str(fisher.effort)]}.")
        lines.append(f"Prices: {json.dumps(prices)} ($/ton).")

        if self.transit_speed > 1 and not self.use_legacy_species:
            lines.append(f"Transit speed: {self.transit_speed} cells/day (no fishing while transiting).")
            lines.append("")
            lines.append("You can FISH (move 0-1 cells and catch) or TRANSIT (move up to "
                         f"{self.transit_speed} cells toward a distant target, no catch that day).")

        lines.append("")
        lines.append("Candidate cells for fishing (adjacent cells):")

        for feat in features:
            cell = tuple(feat["cell"])
            nearby = vessel_counts.get(cell, 0)
            if self.use_legacy_species:
                lines.append(
                    f"  ({feat['cell'][0]},{feat['cell'][1]}): "
                    f"herring={feat['herring_tons']}t, cod={feat['cod_tons']}t, "
                    f"travel={feat['distance']} steps, "
                    f"vessels_nearby={nearby}"
                )
            else:
                lines.append(
                    f"  ({feat['cell'][0]},{feat['cell'][1]}): "
                    f"fish={feat['fish_tons']}t, productivity={feat['productivity']}, "
                    f"travel={feat['distance']} steps, "
                    f"vessels_nearby={nearby}"
                )

        # Foreign vessel sightings — only what this fisher can see
        sightings_dict = visible_illegal if visible_illegal is not None else self.illegal_sightings
        sightings = [(k, v) for k, v in sightings_dict.items() if v > 0]
        if sightings:
            lines.append("")
            lines.append("Foreign vessel sightings in the area:")
            for (r, c), count in sightings:
                lines.append(f"  ({r},{c}): {count} foreign vessel(s)")

        lines.append("")
        if self.transit_speed > 1 and not self.use_legacy_species:
            lines.append(
                "Remember: catch is split equally among all vessels in the same cell. "
                "Choose where to go. Respond with JSON: "
                '{\"target_row\": int, \"target_col\": int, \"mode\": \"fish\" or \"transit\", \"rationale\": \"brief reason\"}'
            )
        else:
            lines.append(
                "Remember: catch is split equally among all vessels in the same cell. "
                "Choose where to fish. Respond with JSON: "
                '{\"target_row\": int, \"target_col\": int, \"rationale\": \"brief reason\"}'
            )
        return "\n".join(lines)

    def _parse_llm_response(self, text: str, valid_cells: List[Coord]) -> dict | None:
        """Parse LLM JSON response, stripping markdown fences. Returns None on failure."""
        cleaned = text.strip()
        # Strip markdown code fences
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            # Remove first and last lines if they are fences
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
        if "target_row" not in parsed or "target_col" not in parsed:
            return None
        target = (int(parsed["target_row"]), int(parsed["target_col"]))
        if target not in valid_cells:
            return None
        parsed["target_row"] = target[0]
        parsed["target_col"] = target[1]
        if "rationale" not in parsed:
            parsed["rationale"] = ""
        return parsed

    def _choose_action_llm(self, day: int, fisher: Fisher) -> Tuple[Coord, str]:
        visible_illegal = self._visible_illegal(fisher)
        candidates = self._neighbors(fisher.position)
        features = [self._candidate_features(fisher, c, visible_illegal, day) for c in candidates]
        vessel_counts = self._vessel_counts(fisher.fisher_id)

        obs = {
            "day": day,
            "role": fisher.role,
            "position": list(fisher.position),
            "days_at_sea": fisher.days_at_sea,
            "effort": fisher.effort,
            "candidate_cells": features,
            "vessel_counts": {f"{k[0]},{k[1]}": v for k, v in vessel_counts.items()},
            "illegal_sightings": [[k[0], k[1], v] for k, v in visible_illegal.items() if v > 0],
        }
        obs_text = json.dumps(obs, sort_keys=True)
        obs_hash = hashlib.sha256(obs_text.encode("utf-8")).hexdigest()

        user_prompt = self._build_llm_user_prompt(day, fisher, features, vessel_counts, visible_illegal)

        start = time.time()
        response_text, cache_hit, tokens_in, tokens_out = self.llm_client.complete(
            LLM_SYSTEM_PROMPT, user_prompt, obs_hash
        )
        latency_ms = int((time.time() - start) * 1000)

        fallback_used = 0
        mode = "fishing"
        if response_text == "FALLBACK":
            fallback_used = 1
            best_cell = self._heuristic_fallback(fisher, features, candidates)
            response_json = {"target_row": best_cell[0], "target_col": best_cell[1], "mode": "fish", "rationale": "heuristic-fallback"}
        else:
            # Allow LLM to target cells reachable by transit, not just adjacent
            if self.transit_speed > 1 and not self.use_legacy_species:
                valid_cells = self._reachable_cells(fisher.position, self.transit_speed)
            else:
                valid_cells = candidates
            parsed = self._parse_llm_response(response_text, valid_cells)
            if parsed is None:
                fallback_used = 1
                best_cell = self._heuristic_fallback(fisher, features, candidates)
                response_json = {"target_row": best_cell[0], "target_col": best_cell[1], "mode": "fish", "rationale": "parse-fallback"}
            else:
                best_cell = (parsed["target_row"], parsed["target_col"])
                response_json = parsed
                # Detect transit mode from LLM response or distance
                llm_mode = parsed.get("mode", "fish")
                if llm_mode == "transit" or self._distance(fisher.position, best_cell) > 1:
                    mode = "transit"

        llm_event = {
            "day": day,
            "agent_id": fisher.fisher_id,
            "role": fisher.role,
            "system_prompt": LLM_SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "observation_hash": obs_hash,
            "cache_hit": int(cache_hit),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_ms": latency_ms,
            "fallback_used": fallback_used,
            "model": self.llm_client.model,
            "raw_response": response_text if response_text != "FALLBACK" else None,
            "response": response_json,
        }
        self.llm_events_fh.write(json.dumps(llm_event) + "\n")
        return best_cell, mode

    def _heuristic_fallback(self, fisher: Fisher, features: List[dict],
                            candidates: List[Coord]) -> Coord:
        """Minimal heuristic used as fallback when LLM fails."""
        best_cell = fisher.position
        best_score = -10**18
        for feat, cell in zip(features, candidates):
            score = feat["expected_profit_proxy"]
            if score > best_score:
                best_score = score
                best_cell = cell
        return best_cell

    def _patrol_step(self, day: int) -> List[int]:
        """Move patrol toward nearest visible illegal vessel. Returns list of fined fisher IDs."""
        if self.patrol is None:
            return []
        # Move toward nearest illegal vessel (if any visible)
        best_target = None
        best_dist = 999
        for f in self.fishers:
            if f.active and f.role == "illegal":
                d = self._distance(self.patrol.position, f.position)
                if d < best_dist:
                    best_dist = d
                    best_target = f.position
        # Move patrol toward target (or random walk if no illegals visible)
        pos = self.patrol.position
        for _ in range(self.patrol.speed):
            candidates = self._neighbors(pos)
            if best_target:
                pos = min(candidates, key=lambda c: self._distance(c, best_target))
            else:
                pos = self.rng.choice(candidates)
            if best_target and pos == best_target:
                break
        self.patrol.position = pos
        # Detect and fine illegal vessels within range
        fined = []
        for f in self.fishers:
            if f.active and f.role == "illegal":
                if self._distance(self.patrol.position, f.position) <= self.patrol.detection_range:
                    f.cash -= self.patrol.fine_amount
                    fined.append(f.fisher_id)
                    # Detected vessel flees to far corner
                    f.position = (self.rows - 1, self.cols - 1)
                    f.mode = "transit"
        return fined

    def _build_viz_state(self, day: int, metrics: dict) -> dict:
        """Snapshot current state for live visualization (no RNG side effects)."""
        grid = []
        if self.use_legacy_species:
            for r in range(self.rows):
                for c in range(self.cols):
                    dist = self._distance(self.origin, (r, c))
                    dep = self.depletion[(r, c)]
                    h = self.config["species"]["herring"]["base_biomass"] * max(0.2, 1.2 - 0.18 * dist) * (1.0 - dep)
                    cod = self.config["species"]["cod"]["base_biomass"] * max(0.0, (dist - 1) * 0.35) * (1.0 - dep)
                    grid.append([r, c, {"herring": round(h, 1), "cod": round(cod, 1), "depletion": round(dep, 3)}])
        else:
            base = self.config.get("base_biomass", 200)
            # Seasonal factor for display (deterministic, no noise)
            amplitude = self.config.get("seasonal_amplitude", 0.0)
            seasonal = 1.0
            if amplitude > 0 and day > 0:
                seasonal = 1.0 + amplitude * math.sin(2 * math.pi * day / 365)
            for r in range(self.rows):
                for c in range(self.cols):
                    dep = self.depletion[(r, c)]
                    prod = self.productivity.get((r, c), 0.0)
                    biomass = base * prod * (1.0 - dep) * seasonal
                    grid.append([r, c, {
                        "productivity": round(prod, 3),
                        "biomass": round(biomass, 1),
                        "depletion": round(dep, 3),
                    }])

        fishers = [
            {"id": f.fisher_id, "role": f.role, "row": f.position[0], "col": f.position[1],
             "cash": round(f.cash, 0), "effort": f.effort, "active": f.active,
             "mode": f.mode,
             "transit_target": list(f.transit_target) if f.transit_target else None}
            for f in self.fishers
        ]
        state = {"day": day, "grid": grid, "fishers": fishers, "metrics": metrics,
                 "use_legacy_species": self.use_legacy_species}
        if not self.use_legacy_species:
            state["fuel_price"] = round(self._fuel_price(day), 1)
            state["fish_price"] = round(self._fish_price(), 1)
            state["base_fuel"] = self.fuel_base
            state["base_fish_price"] = self.base_fish_price
        # Patrol agent position for dashboard
        if self.patrol:
            state["patrol"] = {"row": self.patrol.position[0], "col": self.patrol.position[1],
                               "detection_range": self.patrol.detection_range}
        return state

    def _harvest(self, fisher: Fisher, cell: Coord, day: int = 0) -> Tuple[float, Dict[str, float]]:
        if self.use_legacy_species:
            biomass = self._species_biomass(cell)
            catches = {}
            total = 0.0
            for s, b in biomass.items():
                q = self.config["species"][s]["q"]
                effort_factor = fisher.effort
                catch = max(0.0, q * effort_factor * b)
                catches[s] = catch
                total += catch
            return total, catches

        # New single-species mode
        biomass = self._cell_biomass(cell, day)
        q = self.config.get("catchability", 0.03)
        catch = max(0.0, q * max(1, fisher.effort) * biomass)
        return catch, {"fish": catch}

    def run(self) -> None:
        legal_positions_history = []
        total_days = self.config["season_days"]
        run_start = time.time()
        for day in range(1, total_days + 1):
            if day == self.config["incursion_day"]:
                for f in self.fishers:
                    if f.role == "illegal":
                        f.active = True
                print(f"  ** Incursion triggered on day {day} **")

            # Build illegal sightings from current positions BEFORE action selection,
            # so legal fishers can observe where illegal fishers are right now.
            # (Still maintained for legacy mode; new mode uses per-fisher _visible_illegal)
            self.illegal_sightings = {(r, c): 0 for r in range(self.rows) for c in range(self.cols)}
            for f in self.fishers:
                if f.active and f.role == "illegal":
                    self.illegal_sightings[f.position] += 1

            # Reset daily counters for new metrics
            self.daily_imitation_count = 0

            active_fishers = [f for f in self.fishers if f.active]
            targets: Dict[int, Tuple[Coord, str]] = {}
            if self.policy == "llm":
                import sys
                print(f"  Day {day}/{total_days}: ", end="", flush=True)
            for fisher in active_fishers:
                targets[fisher.fisher_id] = self._choose_action(day, fisher)
                if self.policy == "llm":
                    import sys
                    sys.stdout.write(".")
                    sys.stdout.flush()

            # Compute effective costs for this day (fuel-adjusted in new mode)
            eff_fixed, eff_travel, eff_effort = self._effective_costs(day)

            cell_occupancy: Dict[Coord, List[Fisher]] = {}
            for fisher in active_fishers:
                target_cell, mode = targets[fisher.fisher_id]
                fisher.position = target_cell
                fisher.mode = mode
                if mode == "fishing":
                    fisher.transit_target = None
                fisher.days_at_sea += 1
                cell_occupancy.setdefault(fisher.position, []).append(fisher)

            legal_catch_day = 0.0
            illegal_catch_day = 0.0
            legal_profits = []
            illegal_profits = []
            legal_dists = []
            illegal_dists = []
            legal_positions = []
            illegal_positions = []

            for cell, fishers_here in cell_occupancy.items():
                # Only fishers in "fishing" mode harvest; transit fishers just pay costs
                fishing_here = [f for f in fishers_here if f.mode == "fishing"]
                share = 1.0 / len(fishing_here) if fishing_here else 1.0

                for fisher in fishers_here:
                    if fisher.mode == "transit":
                        # Transit: no catch, just pay fixed + travel costs
                        total_catch = 0.0
                        by_species = {"fish": 0.0} if not self.use_legacy_species else {"herring": 0.0, "cod": 0.0}
                        revenue = 0.0
                    else:
                        total_catch, by_species = self._harvest(fisher, cell, day)
                        total_catch *= share
                        by_species = {k: v * share for k, v in by_species.items()}
                        if self.use_legacy_species:
                            revenue = sum(
                                by_species[s] * self.config["species"][s]["price_per_ton"]
                                for s in by_species
                            )
                        else:
                            revenue = by_species.get("fish", 0.0) * self._fish_price()

                    travel_cost = eff_travel * self._distance(self.origin, cell)
                    effort_cost = eff_effort[str(fisher.effort)]
                    profit = revenue - eff_fixed - travel_cost - effort_cost
                    fisher.cash += profit

                    # Update catch memory (new mode, fishing only)
                    if not self.use_legacy_species and fisher.mode == "fishing":
                        alpha = 0.3
                        prev = fisher.catch_memory.get(cell, 0.0)
                        if total_catch > 0:
                            fisher.catch_memory[cell] = alpha * total_catch + (1 - alpha) * prev
                        else:
                            fisher.catch_memory[cell] = prev * 0.9  # decay zero-catch visits
                        fisher.stickiness_cell = cell

                    if fisher.role == "legal":
                        legal_catch_day += total_catch
                        legal_profits.append(profit)
                        legal_dists.append(self._distance(self.origin, fisher.position))
                        legal_positions.append(fisher.position)
                    else:
                        illegal_catch_day += total_catch
                        illegal_profits.append(profit)
                        illegal_dists.append(self._distance(self.origin, fisher.position))
                        illegal_positions.append(fisher.position)
                        self.illegal_sightings[cell] += 1

                    # depletion (only from actual catch)
                    if total_catch > 0:
                        self.depletion[cell] = min(0.92, self.depletion[cell] + self.config["cell_depletion_rate"] * total_catch / 12.0)

                    # Legal fishers reset days_at_sea when they arrive at dock.
                    if fisher.role == "legal" and fisher.position == self.origin:
                        if not self.use_legacy_species:
                            # Reset to stagger value → permanently different cycle lengths
                            fisher.days_at_sea = fisher.dock_stagger
                            fisher.stickiness_cell = None
                        else:
                            fisher.days_at_sea = 0

                    if fisher.cash < -25000:
                        fisher.active = False

                    event = {
                        "day": day,
                        "agent_id": fisher.fisher_id,
                        "role": fisher.role,
                        "position": [cell[0], cell[1]],
                        "effort": fisher.effort,
                        "mode": fisher.mode,
                        "catch_total_tons": round(total_catch, 3),
                        "catch_by_species_tons": {k: round(v, 3) for k, v in by_species.items()},
                        "profit": round(profit, 2),
                        "cash": round(fisher.cash, 2),
                        "days_at_sea": fisher.days_at_sea,
                        "active": int(fisher.active),
                    }
                    self.agent_events_fh.write(json.dumps(event) + "\n")

            # Logistic biomass regeneration (new mode only)
            if not self.use_legacy_species:
                r_growth = self.config.get("regrowth_rate", 0.0)
                if r_growth > 0:
                    for cell in self.depletion:
                        dep = self.depletion[cell]
                        if dep > 0:
                            # Logistic recovery: fastest at intermediate depletion
                            self.depletion[cell] = max(0.0, dep - r_growth * dep * (1 - dep))

            # Enforcement patrol step (new mode only)
            fined_ids = self._patrol_step(day)
            self.daily_patrol_fines = len(fined_ids)

            # Update endogenous fish market with total landings
            self._update_market(legal_catch_day + illegal_catch_day, day)

            legal_mean_profit = statistics.mean(legal_profits) if legal_profits else 0.0
            illegal_mean_profit = statistics.mean(illegal_profits) if illegal_profits else 0.0
            legal_mean_dist = statistics.mean(legal_dists) if legal_dists else 0.0
            illegal_mean_dist = statistics.mean(illegal_dists) if illegal_dists else 0.0
            legal_positions_history.append(legal_mean_dist)
            pre_incursion_baseline = statistics.mean(legal_positions_history[: max(1, min(len(legal_positions_history), self.config["incursion_day"] - 1))])
            displacement_index = legal_mean_dist - pre_incursion_baseline

            # Distance from illegal centroid: how far are legal fishers from illegal fleet center?
            if illegal_positions:
                illegal_centroid_r = statistics.mean(p[0] for p in illegal_positions)
                illegal_centroid_c = statistics.mean(p[1] for p in illegal_positions)
                legal_dist_from_illegal = statistics.mean(
                    abs(p[0] - illegal_centroid_r) + abs(p[1] - illegal_centroid_c)
                    for p in legal_positions
                ) if legal_positions else 0.0
                # Cell overlap: fraction of legal fishers sharing a cell with an illegal fisher
                illegal_cells_set = set(illegal_positions)
                overlap_count = sum(1 for p in legal_positions if p in illegal_cells_set)
                cell_overlap_rate = overlap_count / len(legal_positions) if legal_positions else 0.0
            else:
                legal_dist_from_illegal = 0.0
                cell_overlap_rate = 0.0

            # New emergent-phenomena metrics
            dep_values = list(self.depletion.values())
            mean_depletion = statistics.mean(dep_values)
            max_depletion = max(dep_values)
            unique_cells_legal = len(set(legal_positions))

            self.metrics_writer.writerow(
                {
                    "day": day,
                    "legal_total_catch_tons": round(legal_catch_day, 3),
                    "illegal_total_catch_tons": round(illegal_catch_day, 3),
                    "legal_mean_profit": round(legal_mean_profit, 2),
                    "illegal_mean_profit": round(illegal_mean_profit, 2),
                    "mean_distance_from_dock_legal": round(legal_mean_dist, 3),
                    "mean_distance_from_dock_illegal": round(illegal_mean_dist, 3),
                    "legal_displacement_index": round(displacement_index, 3),
                    "legal_dist_from_illegal_centroid": round(legal_dist_from_illegal, 3),
                    "cell_overlap_rate": round(cell_overlap_rate, 3),
                    "active_legal": sum(1 for f in self.fishers if f.role == "legal" and f.active),
                    "active_illegal": sum(1 for f in self.fishers if f.role == "illegal" and f.active),
                    "fuel_price": round(self._fuel_price(day), 2),
                    "fish_price": round(self._fish_price(), 2),
                    "mean_depletion": round(mean_depletion, 5),
                    "max_depletion": round(max_depletion, 4),
                    "unique_cells_legal": unique_cells_legal,
                    "patrol_fines": self.daily_patrol_fines,
                    "imitation_count": self.daily_imitation_count,
                }
            )

            # Progress reporting — every day in LLM mode, every 10 days in heuristic
            elapsed = time.time() - run_start
            should_print = (self.policy == "llm") or (day % 10 == 0) or (day == total_days)
            if should_print:
                pct = day / total_days * 100
                rate = elapsed / day
                eta = rate * (total_days - day)
                eta_min = eta / 60
                cache_info = ""
                if self.policy == "llm" and self.llm_client:
                    hits = self.llm_client.cache_hits
                    calls = self.llm_client.total_calls
                    cache_info = f" | API={calls}, cache={hits}"
                summary = (
                    f" ({pct:.0f}%) {elapsed:.0f}s elapsed, "
                    f"ETA {eta_min:.1f}min | "
                    f"profit=${legal_mean_profit:.0f}{cache_info}"
                )
                if self.policy == "llm":
                    # Finish the dot line started above
                    print(summary, flush=True)
                else:
                    print(
                        f"  Day {day}/{total_days}{summary}",
                        flush=True,
                    )

            if self.day_callback:
                active_legal = sum(1 for f in self.fishers if f.role == "legal" and f.active)
                active_illegal = sum(1 for f in self.fishers if f.role == "illegal" and f.active)
                in_transit = sum(1 for f in self.fishers if f.active and f.mode == "transit")
                viz_metrics = {
                    "legal_mean_profit": round(legal_mean_profit, 2),
                    "illegal_mean_profit": round(illegal_mean_profit, 2),
                    "legal_total_catch": round(legal_catch_day, 3),
                    "illegal_total_catch": round(illegal_catch_day, 3),
                    "displacement_index": round(displacement_index, 3),
                    "cell_overlap_rate": round(cell_overlap_rate, 3),
                    "legal_dist_from_illegal": round(legal_dist_from_illegal, 3),
                    "active_legal": active_legal,
                    "active_illegal": active_illegal,
                    "in_transit": in_transit,
                    "fuel_price": round(self._fuel_price(day), 1),
                    "fish_price": round(self._fish_price(), 1),
                    "mean_depletion": round(mean_depletion, 4),
                    "patrol_fines": self.daily_patrol_fines,
                }
                self.day_callback(self._build_viz_state(day, viz_metrics))

        self._write_metadata()
        self.metrics_fh.flush()  # flush CSV before reading back for plots
        self._plot_if_available()
        self.close()

    def _write_metadata(self) -> None:
        if self.policy == "llm" and self.llm_client:
            prompts = {
                "llm_system": LLM_SYSTEM_PROMPT,
                "llm_user": "(dynamic per observation — see llm_events.jsonl)",
            }
            llm_summary = {
                "model": self.llm_client.model,
                "total_api_calls": self.llm_client.total_calls,
                "cache_hits": self.llm_client.cache_hits,
                "total_tokens_in": self.llm_client.total_tokens_in,
                "total_tokens_out": self.llm_client.total_tokens_out,
                "estimated_cost_usd": round(
                    self.llm_client.total_tokens_in * 0.15 / 1e6
                    + self.llm_client.total_tokens_out * 0.60 / 1e6, 4
                ),
            }
        else:
            prompts = {
                "heuristic_system": HEURISTIC_SYSTEM_PROMPT,
                "heuristic_user_template": HEURISTIC_USER_PROMPT_TEMPLATE,
            }
            llm_summary = None

        metadata = {
            "created_at_utc": datetime.utcnow().isoformat() + "Z",
            "config": self.config,
            "policy": self.policy,
            "prompts": prompts,
            "llm_summary": llm_summary,
            "notes": [
                "No regulator in this version.",
                "Incursion behavior is modeled by illegal agents activated at incursion_day.",
                f"Policy: {self.policy}.",
            ],
        }
        (self.outdir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def _plot_if_available(self) -> None:
        if not self.config.get("plot", True) or plt is None:
            return
        rows = []
        with self.metrics_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                rows.append(row)

        days = [int(r["day"]) for r in rows]
        legal_profit = [float(r["legal_mean_profit"]) for r in rows]
        illegal_profit = [float(r["illegal_mean_profit"]) for r in rows]
        legal_dist = [float(r["mean_distance_from_dock_legal"]) for r in rows]
        illegal_dist = [float(r["mean_distance_from_dock_illegal"]) for r in rows]

        # Rolling average helper
        def _rolling_mean(series, window=7):
            out = []
            for i in range(len(series)):
                start = max(0, i - window + 1)
                out.append(sum(series[start:i+1]) / (i - start + 1))
            return out

        plt.figure(figsize=(9, 4.5))
        plt.plot(days, legal_profit, alpha=0.25, color="tab:blue")
        plt.plot(days, illegal_profit, alpha=0.25, color="tab:orange")
        plt.plot(days, _rolling_mean(legal_profit), color="tab:blue", linewidth=2, label="Legal profit (7d avg)")
        plt.plot(days, _rolling_mean(illegal_profit), color="tab:orange", linewidth=2, label="Illegal profit (7d avg)")
        plt.axvline(self.config["incursion_day"], color="red", linestyle="--", label="Incursion")
        plt.legend()
        plt.title("Daily Mean Profit")
        plt.xlabel("Day")
        plt.ylabel("USD/day")
        plt.tight_layout()
        plt.savefig(self.outdir / "profit_timeseries.png", dpi=160)
        plt.close()

        plt.figure(figsize=(9, 4.5))
        plt.plot(days, legal_dist, label="Legal avg distance")
        plt.plot(days, illegal_dist, label="Illegal avg distance")
        plt.axvline(self.config["incursion_day"], color="red", linestyle="--", label="Incursion")
        plt.legend()
        plt.title("Spatial Displacement Signal")
        plt.xlabel("Day")
        plt.ylabel("Manhattan distance from dock")
        plt.tight_layout()
        plt.savefig(self.outdir / "distance_timeseries.png", dpi=160)
        plt.close()

        # Distance from illegal centroid (avoidance metric)
        dist_from_illegal = [float(r["legal_dist_from_illegal_centroid"]) for r in rows]
        overlap = [float(r["cell_overlap_rate"]) for r in rows]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        ax1.plot(days, dist_from_illegal, color="steelblue", label="Legal distance from illegal centroid")
        ax1.axvline(self.config["incursion_day"], color="red", linestyle="--", label="Incursion")
        ax1.set_ylabel("Manhattan distance")
        ax1.set_title("Avoidance: Legal Fleet Distance from Illegal Centroid")
        ax1.legend()
        ax2.plot(days, overlap, color="coral", label="Cell overlap rate")
        ax2.axvline(self.config["incursion_day"], color="red", linestyle="--", label="Incursion")
        ax2.set_ylabel("Fraction co-located")
        ax2.set_xlabel("Day")
        ax2.set_title("Spatial Mixing: Legal-Illegal Cell Overlap")
        ax2.legend()
        fig.tight_layout()
        fig.savefig(self.outdir / "avoidance_timeseries.png", dpi=160)
        plt.close(fig)

        # Fuel and fish price time series (new mode only)
        if "fuel_price" in rows[0]:
            fuel_prices = [float(r["fuel_price"]) for r in rows]
            fish_prices = [float(r["fish_price"]) for r in rows]

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
            ax1.plot(days, fuel_prices, color="darkorange", label="Fuel price ($/step)")
            ax1.axhline(self.config.get("fuel_base_price", self.config["travel_cost_per_step"]),
                        color="gray", linestyle=":", label="Base fuel price")
            ax1.axvline(self.config["incursion_day"], color="red", linestyle="--", label="Incursion")
            ax1.set_ylabel("$/step")
            ax1.set_title("Fuel Price (Ornstein-Uhlenbeck)")
            ax1.legend()

            ax2.plot(days, fish_prices, color="teal", label="Fish price ($/ton)")
            ax2.axhline(self.config.get("price_per_ton", 1200),
                        color="gray", linestyle=":", label="Base fish price")
            ax2.axvline(self.config["incursion_day"], color="red", linestyle="--", label="Incursion")
            ax2.set_ylabel("$/ton")
            ax2.set_xlabel("Day")
            ax2.set_title("Endogenous Fish Price")
            ax2.legend()

            fig.tight_layout()
            fig.savefig(self.outdir / "price_timeseries.png", dpi=160)
            plt.close(fig)

        # Fishery health: depletion + fish price (new mode only)
        if "mean_depletion" in rows[0]:
            mean_dep = [float(r["mean_depletion"]) for r in rows]
            max_dep = [float(r["max_depletion"]) for r in rows]
            fish_prices = [float(r["fish_price"]) for r in rows]

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
            ax1.plot(days, mean_dep, color="teal", label="Mean depletion")
            ax1.plot(days, max_dep, color="coral", alpha=0.7, label="Max cell depletion")
            ax1.axvline(self.config["incursion_day"], color="red", linestyle="--", label="Incursion")
            ax1.set_ylabel("Depletion (0 = pristine, 1 = collapsed)")
            ax1.set_title("Fishery Health: Biomass Depletion")
            ax1.legend()
            ax1.set_ylim(bottom=0)

            ax2.plot(days, fish_prices, color="teal", label="Fish price ($/ton)")
            ax2.axhline(self.config.get("price_per_ton", 1200),
                        color="gray", linestyle=":", label="Base price")
            ax2.axvline(self.config["incursion_day"], color="red", linestyle="--", label="Incursion")
            ax2.set_ylabel("$/ton")
            ax2.set_xlabel("Day")
            ax2.set_title("Endogenous Fish Price")
            ax2.legend()

            fig.tight_layout()
            fig.savefig(self.outdir / "fishery_health.png", dpi=160)
            plt.close(fig)

    def close(self) -> None:
        self.agent_events_fh.close()
        self.llm_events_fh.close()
        self.metrics_fh.close()


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run legal-vs-illegal fisher incursion simulation")
    parser.add_argument("--config", type=Path, default=Path("experiments/spatial_incursion_tests/configs/default_config.json"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    outdir = args.output or Path("experiments/spatial_incursion_tests/runs") / f"run_{ts}_seed{cfg['seed']}_mode{cfg['mode']}"
    outdir.mkdir(parents=True, exist_ok=True)

    sim = Simulation(cfg, outdir)
    sim.run()
    print(f"Run complete. Artifacts in: {outdir}")


if __name__ == "__main__":
    main()
