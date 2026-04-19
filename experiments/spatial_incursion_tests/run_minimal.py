#!/usr/bin/env python3
"""Minimal spatial displacement ABM with policy sandbox extensions.

Can a model with <10 parameters reproduce the three displacement signatures
(partitioning, overlap, retreat) observed across Chile, Guinea, Philippines?

Model:
  - Grid with spatial productivity (Gaussian hotspots)
  - Two fleets: legal (dock-bound, must return) vs illegal (unconstrained)
  - Myopic greedy cell choice OR LLM agent
  - Harvest with depletion + logistic regeneration
  - Catch shared equally among co-located vessels
  - No memory, no noise, no fuel dynamics, no endogenous prices

Parameters (13 core + policy extensions):
  Grid:        grid_rows, grid_cols, productivity spec
  Economics:   base_biomass, catchability, price, fixed_cost, travel_cost
  Biology:     depletion_rate, regrowth_rate
  Fleets:      n_legal, n_illegal, max_days_at_sea
  Timing:      incursion_day, total_days, seed

Policy levers (all optional, backward-compatible):
  MPA:         mpa_cells | (mpa_strategy + mpa_fraction), mpa_compliance
  Enforcement: n_patrols, patrol_strategy, patrol_detection_radius/prob, patrol_penalty
  PSMA:        illegal_ports, psma_closed_ports — dock constraints for illegal fleet
  Fuel:        illegal_travel_cost — separate travel cost for illegal fleet (subsidy lever)
  Information: info_detection_prob — probability that legal fleet can see illegal vessels
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

Coord = Tuple[int, int]


@dataclass
class Fisher:
    fisher_id: int
    role: str          # "legal" | "illegal"
    position: Coord
    days_at_sea: int = 0
    cash: float = 0.0
    active: bool = True
    persona: str = ""  # per-agent persona (for heterogeneous treatments)
    ejected_until: int = 0  # day when ejected vessel can re-enter (enforcement penalty)
    hold: float = 0.0      # accumulated unsold catch (for PSMA port mechanics)
    # Social media communication network (Karagatan Patrol model)
    network_neighbors: List[int] = field(default_factory=list)   # fisher_ids of network peers
    beliefs: Dict[Tuple[int, int], float] = field(default_factory=dict)  # cell -> danger score [0,1]
    last_report_day: int = -999  # day of most recent report sent


@dataclass
class PatrolBoat:
    boat_id: int
    position: Coord
    detection_radius: int = 1   # Manhattan distance for detection
    detection_prob: float = 0.5
    detections: int = 0         # cumulative detection count


class MinimalSim:
    """Minimal spatial displacement simulation."""

    def __init__(self, config: dict, outdir: Path):
        self.config = config
        self.outdir = outdir
        self.rng = random.Random(config["seed"])

        self.rows = config["grid_rows"]
        self.cols = config["grid_cols"]
        dock_cfg = config.get("dock", [0, 0])
        self.dock: Coord = (dock_cfg[0], dock_cfg[1])

        # Economics (all constant)
        self.biomass_base = config["base_biomass"]
        self.q = config["catchability"]
        self.price = config["price"]
        self.fixed_cost = config["fixed_cost"]
        self.travel_cost = config["travel_cost"]
        self.max_days = config["max_days_at_sea"]

        # Biology
        self.dep_rate = config["depletion_rate"]
        self.regrowth = config["regrowth_rate"]

        # State
        self.depletion: Dict[Coord, float] = {
            (r, c): 0.0 for r in range(self.rows) for c in range(self.cols)
        }
        self.productivity: Dict[Coord, float] = {}
        self._init_productivity()

        # MPA (Marine Protected Areas) — backward-compatible
        self.mpa_cells: set = set()
        self.mpa_compliance = config.get("mpa_compliance", {"legal": 1.0, "illegal": 0.0})
        self._init_mpa()

        # Enforcement patrol boats — backward-compatible
        self.patrols: List[PatrolBoat] = []
        self.patrol_strategy = config.get("patrol_strategy", "random")
        self.patrol_penalty = config.get("patrol_penalty", "eject")  # eject | fine | both
        self.patrol_eject_days = config.get("patrol_eject_days", 10)
        self.patrol_fine = config.get("patrol_fine", 5000.0)
        self.patrol_rng = random.Random(config["seed"] + 8888)
        self._init_patrols()

        # PSMA port state measures — backward-compatible
        # illegal_ports: list of [r, c] positions where illegal fleet can offload
        # psma_closed_ports: list of port indices that are closed (PSMA implementation)
        # illegal_max_hold: max catch an illegal vessel can carry before needing to offload
        raw_ports = config.get("illegal_ports", [])
        self.illegal_ports: List[Coord] = [(p[0], p[1]) for p in raw_ports]
        closed = set(config.get("psma_closed_ports", []))
        self.open_illegal_ports: List[Coord] = [
            p for i, p in enumerate(self.illegal_ports) if i not in closed
        ]
        self.illegal_max_hold = config.get("illegal_max_hold", 0.0)  # 0 = no hold limit (original behavior)
        self.psma_active = bool(self.illegal_ports) and self.illegal_max_hold > 0
        if self.psma_active:
            n_total = len(self.illegal_ports)
            n_open = len(self.open_illegal_ports)
            print(f"  PSMA: {n_total} ports, {n_open} open, {n_total - n_open} closed. "
                  f"Hold capacity: {self.illegal_max_hold:.0f}t")

        # Fuel subsidy lever: separate travel cost for illegal fleet
        self.illegal_travel_cost = config.get("illegal_travel_cost", self.travel_cost)

        # Information lever: probability legal fleet detects illegal vessels
        self.info_detection_prob = config.get("info_detection_prob", 0.0)  # 0 = fully dark (original)

        # Logit choice temperature (McFadden 1974 Random Utility Model).
        # Fishers evaluate cells with imperfect biomass information:
        #   U_ij = V_j + epsilon_ij, epsilon ~ Gumbel(0, tau)
        # tau = 0: deterministic greedy (original, causes herding).
        # tau > 0: probabilistic choice, fleet naturally spreads (IFD-like).
        # Default 500 calibrated so $8000 vs $7500 cell ≈ 55:45 choice odds.
        self.choice_temperature = config.get("choice_temperature", 500.0)

        # Evaluation scope: "local" = neighbors only (default), "global" = whole grid
        # Global restores pre-fix behavior (phase-locking); used in ablation experiments.
        self.evaluation_scope = config.get("evaluation_scope", "local")

        # Social media communication network (Karagatan Patrol model)
        # Models organic information sharing where fishers report illegal vessel sightings.
        self.network_type = config.get("network_type", "none")  # none|random|small_world|scale_free|broadcast
        self.network_degree = config.get("network_degree", 4)   # mean connections per fisher
        self.share_probability = config.get("share_probability", 0.8)  # prob of reporting when co-located
        self.belief_decay = config.get("belief_decay", 0.85)    # daily multiplicative decay (half-life ~4.3 days)
        self.communication_delay = config.get("communication_delay", 1)  # days before reports propagate
        self.danger_penalty_weight = config.get("danger_penalty_weight", 2000.0)  # penalty in profit units
        self.report_cooldown = config.get("report_cooldown", 3)  # min days between reports
        self.pending_reports: List[Tuple] = []  # (day_generated, reporter_id, cell)
        # Separate RNG for network construction and communication (preserves main RNG state)
        self.network_rng = random.Random(config["seed"] + 6666)

        # Fleets
        illegal_entry = config.get("illegal_entry", [self.rows - 1, self.cols - 1])
        self.illegal_origin: Coord = (illegal_entry[0], illegal_entry[1])

        self.fishers: List[Fisher] = []
        agent_personas = config.get("agent_personas", [])
        for i in range(config["n_legal"]):
            persona_i = agent_personas[i] if i < len(agent_personas) else ""
            self.fishers.append(Fisher(
                fisher_id=i, role="legal", position=self.dock,
                persona=persona_i,
            ))
        for i in range(config["n_illegal"]):
            self.fishers.append(Fisher(
                fisher_id=100 + i, role="illegal",
                position=self.illegal_origin, active=False,
            ))

        # Build communication network among legal fishers
        if self.network_type != "none":
            self._init_network()

        # LLM client (optional)
        self.use_llm = config.get("policy", "greedy") == "llm"
        self.llm_frequency = config.get("llm_frequency", 1)  # call LLM every N days
        self.llm_client = None
        self.llm_call_count = 0
        if self.use_llm:
            self.llm_client = self._init_llm(config)

        # Per-agent tracking (distributional welfare analysis)
        self.track_agents = config.get("track_agents", False)
        self.agent_history_path = outdir / "agent_history.csv" if self.track_agents else None
        self.agent_fh = None
        self.agent_writer = None
        # Depletion snapshots for IRL (only when tracking agents)
        self.depletion_history: Dict[int, Dict[Coord, float]] = {}
        if self.track_agents:
            self.agent_fh = self.agent_history_path.open("w", newline="")
            self.agent_writer = csv.DictWriter(self.agent_fh, fieldnames=[
                "day", "fisher_id", "role", "row", "col", "cash", "daily_profit",
                "daily_catch", "dist_from_dock",
            ])
            self.agent_writer.writeheader()

        # Metrics output
        self.metrics_path = outdir / "metrics.csv"
        self.metrics_fh = self.metrics_path.open("w", newline="")
        mpa_fields = ["mpa_biomass", "mpa_violations"] if self.mpa_cells else []
        enforce_fields = ["patrol_detections"] if self.patrols else []
        network_fields = ["reports_generated", "beliefs_active"] if self.network_type != "none" else []
        self.metrics_writer = csv.DictWriter(self.metrics_fh, fieldnames=[
            "day", "legal_catch", "illegal_catch", "legal_profit", "illegal_profit",
            "legal_dist", "illegal_dist", "legal_cells", "overlap_rate",
            "mean_depletion", "max_depletion", "active_legal", "active_illegal",
        ] + mpa_fields + enforce_fields + network_fields)
        self.metrics_writer.writeheader()

    # --- Productivity ---

    def _init_productivity(self) -> None:
        sigma = self.config.get("productivity_sigma", 3.0)
        background = self.config.get("productivity_background", 0.05)
        centers = self.config.get("productivity_centers", [])
        if not centers:
            # Default: 3 hotspots biased offshore
            hrng = random.Random(self.config["seed"] + 42)
            for _ in range(3):
                r = hrng.randint(max(2, self.rows // 3), self.rows - 1)
                c = hrng.randint(max(2, self.cols // 3), self.cols - 1)
                centers.append([r, c, hrng.uniform(0.6, 1.0)])

        raw: Dict[Coord, float] = {}
        for r in range(self.rows):
            for c in range(self.cols):
                val = background
                for cr, cc, intensity in centers:
                    dist_sq = (r - cr) ** 2 + (c - cc) ** 2
                    val += intensity * math.exp(-dist_sq / (2 * sigma ** 2))
                raw[(r, c)] = val

        max_v, min_v = max(raw.values()), min(raw.values())
        span = max_v - min_v if max_v > min_v else 1.0
        for cell in raw:
            self.productivity[cell] = (raw[cell] - min_v) / span

    # --- MPA placement ---

    def _init_mpa(self) -> None:
        """Initialize Marine Protected Area cells from config.

        Supported configurations:
          mpa_cells: [[r, c], ...]  — explicit cell list
          mpa_strategy + mpa_fraction — auto-placement:
            "random"       — uniform random selection
            "productivity" — protect highest-productivity cells (fish refugia)
            "boundary"     — protect cells nearest illegal entry (EEZ boundary)
            "coastal"      — protect cells nearest dock (artisanal fishing grounds)

        Dock and illegal_entry are never designated MPA (fleets need to spawn).
        """
        explicit = self.config.get("mpa_cells", [])
        if explicit:
            self.mpa_cells = {(r, c) for r, c in explicit}
            return

        strategy = self.config.get("mpa_strategy", "none")
        if strategy == "none":
            return

        fraction = self.config.get("mpa_fraction", 0.1)
        all_cells = [(r, c) for r in range(self.rows) for c in range(self.cols)]
        # Never block dock or illegal entry point
        reserved = {self.dock, (self.config.get("illegal_entry", [self.rows - 1, self.cols - 1])[0],
                                self.config.get("illegal_entry", [self.rows - 1, self.cols - 1])[1])}
        candidates = [c for c in all_cells if c not in reserved]
        n_mpa = max(1, int(len(candidates) * fraction))

        if strategy == "random":
            mpa_rng = random.Random(self.config["seed"] + 7777)
            self.mpa_cells = set(mpa_rng.sample(candidates, min(n_mpa, len(candidates))))

        elif strategy == "productivity":
            # Protect the most productive cells — creates biomass reservoir
            ranked = sorted(candidates, key=lambda c: self.productivity[c], reverse=True)
            self.mpa_cells = set(ranked[:n_mpa])

        elif strategy == "boundary":
            # Protect cells nearest the illegal fleet entry point
            entry = (self.config.get("illegal_entry", [self.rows - 1, self.cols - 1])[0],
                     self.config.get("illegal_entry", [self.rows - 1, self.cols - 1])[1])
            ranked = sorted(candidates, key=lambda c: self._dist(c, entry))
            self.mpa_cells = set(ranked[:n_mpa])

        elif strategy == "coastal":
            # Protect cells nearest dock (artisanal fishing grounds)
            ranked = sorted(candidates, key=lambda c: self._dist(c, self.dock))
            self.mpa_cells = set(ranked[:n_mpa])

        else:
            raise ValueError(f"Unknown mpa_strategy: {strategy}")

        if self.mpa_cells:
            print(f"  MPA: {len(self.mpa_cells)} cells ({strategy}, {fraction:.0%} of grid)")

    def _is_mpa_blocked(self, cell: Coord, role: str) -> bool:
        """Check if a cell is MPA-blocked for a given fleet role.

        Legal fleet respects MPAs with probability = mpa_compliance["legal"] (default 1.0).
        Illegal fleet ignores MPAs with probability = 1 - mpa_compliance["illegal"] (default 0.0).
        For deterministic runs, compliance >= 0.5 means blocked.
        """
        if cell not in self.mpa_cells:
            return False
        compliance = self.mpa_compliance.get(role, 1.0 if role == "legal" else 0.0)
        return compliance >= 0.5  # deterministic threshold for simplicity

    # --- Social media communication network ---

    def _init_network(self) -> None:
        """Build communication network among legal fishers.

        Network types (all implemented with self.network_rng, no external dependencies):
          random      — Erdos-Renyi: connect each pair with p = degree / (n-1)
          small_world — Watts-Strogatz: ring lattice + rewiring (p=0.3)
          scale_free  — Barabasi-Albert: preferential attachment
          broadcast   — fully connected (Facebook group: every fisher sees every report)
        """
        legal_ids = [f.fisher_id for f in self.fishers if f.role == "legal"]
        n = len(legal_ids)
        if n < 2:
            return

        # Map fisher_id -> Fisher object for fast lookup
        id_to_fisher = {f.fisher_id: f for f in self.fishers if f.role == "legal"}

        # Build adjacency as set of edges, then assign to fisher.network_neighbors
        edges: set = set()

        if self.network_type == "broadcast":
            # Fully connected: every legal fisher connected to every other
            for i in range(n):
                for j in range(i + 1, n):
                    edges.add((legal_ids[i], legal_ids[j]))

        elif self.network_type == "random":
            # Erdos-Renyi: each pair connected with p = degree / (n-1)
            p = min(1.0, self.network_degree / max(1, n - 1))
            for i in range(n):
                for j in range(i + 1, n):
                    if self.network_rng.random() < p:
                        edges.add((legal_ids[i], legal_ids[j]))

        elif self.network_type == "small_world":
            # Watts-Strogatz: ring lattice with k nearest neighbors, rewire with p=0.3
            k = max(2, self.network_degree)  # must be even for ring lattice
            if k % 2 == 1:
                k += 1
            k = min(k, n - 1)
            half_k = k // 2
            # Build ring lattice
            for i in range(n):
                for offset in range(1, half_k + 1):
                    j = (i + offset) % n
                    a, b = legal_ids[min(i, j)], legal_ids[max(i, j)]
                    edges.add((a, b))
            # Rewire with probability 0.3
            rewire_p = 0.3
            edges_list = list(edges)
            for a, b in edges_list:
                if self.network_rng.random() < rewire_p:
                    edges.discard((a, b))
                    # Pick new random target for a
                    candidates = [fid for fid in legal_ids if fid != a and (min(a, fid), max(a, fid)) not in edges]
                    if candidates:
                        new_b = self.network_rng.choice(candidates)
                        edges.add((min(a, new_b), max(a, new_b)))

        elif self.network_type == "scale_free":
            # Barabasi-Albert: start with m0 connected nodes, add nodes with m edges each
            m = max(1, self.network_degree // 2)
            m0 = min(m + 1, n)
            # Initial complete subgraph of m0 nodes
            for i in range(m0):
                for j in range(i + 1, m0):
                    edges.add((legal_ids[i], legal_ids[j]))
            # Degree tracker for preferential attachment
            degree = {fid: 0 for fid in legal_ids}
            for a, b in edges:
                degree[a] += 1
                degree[b] += 1
            # Add remaining nodes
            for i in range(m0, n):
                new_node = legal_ids[i]
                existing = legal_ids[:i]
                total_degree = sum(degree[fid] for fid in existing)
                targets = set()
                attempts = 0
                while len(targets) < min(m, len(existing)) and attempts < 100:
                    # Preferential attachment: probability proportional to degree
                    if total_degree > 0:
                        r = self.network_rng.random() * total_degree
                        cumulative = 0
                        chosen = existing[0]
                        for fid in existing:
                            cumulative += degree[fid]
                            if cumulative >= r:
                                chosen = fid
                                break
                    else:
                        chosen = self.network_rng.choice(existing)
                    targets.add(chosen)
                    attempts += 1
                for target in targets:
                    edge = (min(new_node, target), max(new_node, target))
                    edges.add(edge)
                    degree[new_node] = degree.get(new_node, 0) + 1
                    degree[target] += 1

        # Assign neighbors to each fisher
        for a, b in edges:
            id_to_fisher[a].network_neighbors.append(b)
            id_to_fisher[b].network_neighbors.append(a)

        total_edges = len(edges)
        mean_deg = sum(len(f.network_neighbors) for f in self.fishers if f.role == "legal") / max(1, n)
        print(f"  Network: {self.network_type}, {total_edges} edges, mean degree {mean_deg:.1f}")

    def _communication_phase(self, day: int) -> Tuple[int, int]:
        """Social media information sharing among legal fishers.

        Three phases each day:
          1. Generate reports: legal fishers NEAR illegal vessels report sightings
             (within Manhattan distance 1 — fishers can see adjacent cells)
          2. Propagate: deliver pending reports older than communication_delay to network neighbors
          3. Decay: all belief scores decay multiplicatively; prune negligible entries

        Returns (reports_generated, total_active_beliefs) for metrics.
        """
        # Map fisher_id -> Fisher for fast lookup
        id_to_fisher = {f.fisher_id: f for f in self.fishers}

        # Build set of cells occupied by active illegal vessels
        illegal_cells: set = set()
        for f in self.fishers:
            if f.role == "illegal" and f.active:
                illegal_cells.add(f.position)

        # Phase 1: Generate reports
        # A legal fisher reports if any illegal vessel is in their cell OR an adjacent cell.
        # This is more realistic than strict co-location: fishers can visually spot
        # nearby vessels, especially industrial DWF ships visible from a few km.
        reports_today = 0
        for f in self.fishers:
            if f.role != "legal" or not f.active:
                continue
            # Check own cell + neighbors for illegal vessels
            spotted_cell = None
            if f.position in illegal_cells:
                spotted_cell = f.position
            else:
                for neighbor in self._neighbors(f.position):
                    if neighbor in illegal_cells:
                        spotted_cell = neighbor
                        break
            if spotted_cell is None:
                continue
            if day - f.last_report_day < self.report_cooldown:
                continue
            if self.network_rng.random() >= self.share_probability:
                continue
            # Fisher generates a report about the spotted cell
            self.pending_reports.append((day, f.fisher_id, spotted_cell))
            f.last_report_day = day
            reports_today += 1

        # Phase 2: Propagate reports older than communication_delay
        still_pending = []
        for report_day, reporter_id, cell in self.pending_reports:
            if day - report_day < self.communication_delay:
                still_pending.append((report_day, reporter_id, cell))
                continue
            # Deliver to all network neighbors of the reporter
            reporter = id_to_fisher.get(reporter_id)
            if reporter is None:
                continue
            for neighbor_id in reporter.network_neighbors:
                neighbor = id_to_fisher.get(neighbor_id)
                if neighbor is not None and neighbor.role == "legal":
                    # Set danger to max of existing and 1.0 (fresh report)
                    neighbor.beliefs[cell] = max(neighbor.beliefs.get(cell, 0.0), 1.0)
        self.pending_reports = still_pending

        # Phase 3: Decay all beliefs and prune negligible entries
        total_beliefs = 0
        for f in self.fishers:
            if f.role != "legal" or not f.beliefs:
                continue
            to_prune = []
            for cell, danger in f.beliefs.items():
                new_val = danger * self.belief_decay
                if new_val < 0.01:
                    to_prune.append(cell)
                else:
                    f.beliefs[cell] = new_val
            for cell in to_prune:
                del f.beliefs[cell]
            total_beliefs += len(f.beliefs)

        return reports_today, total_beliefs

    # --- Enforcement patrols ---

    def _init_patrols(self) -> None:
        n_patrols = self.config.get("n_patrols", 0)
        if n_patrols == 0:
            return
        radius = self.config.get("patrol_detection_radius", 1)
        prob = self.config.get("patrol_detection_prob", 0.5)
        # Start patrols at dock (coast guard base)
        for i in range(n_patrols):
            self.patrols.append(PatrolBoat(
                boat_id=i, position=self.dock,
                detection_radius=radius, detection_prob=prob,
            ))
        print(f"  Enforcement: {n_patrols} patrol boats ({self.patrol_strategy}, "
              f"radius={radius}, p_detect={prob})")

    def _move_patrols(self, day: int, illegal_positions: List[Coord]) -> None:
        """Move each patrol boat according to its strategy.

        Strategies:
          random   — uniform random walk (baseline: minimal intelligence)
          mpa      — patrol around MPA cells (protect reserves)
          hotspot  — move toward highest-productivity cells (protect fishing grounds)
          adaptive — move toward last known illegal detection locations
        """
        for patrol in self.patrols:
            neighbors = self._neighbors(patrol.position)

            if self.patrol_strategy == "random":
                patrol.position = self.patrol_rng.choice(neighbors)

            elif self.patrol_strategy == "mpa":
                if self.mpa_cells:
                    # Move toward nearest MPA cell
                    nearest_mpa = min(self.mpa_cells, key=lambda c: self._dist(patrol.position, c))
                    patrol.position = min(neighbors, key=lambda c: self._dist(c, nearest_mpa))
                else:
                    patrol.position = self.patrol_rng.choice(neighbors)

            elif self.patrol_strategy == "hotspot":
                # Move toward highest-productivity cell
                best = max(neighbors, key=lambda c: self.productivity[c])
                patrol.position = best

            elif self.patrol_strategy == "adaptive":
                if illegal_positions:
                    # Move toward nearest known illegal position (from previous day)
                    nearest = min(illegal_positions, key=lambda c: self._dist(patrol.position, c))
                    patrol.position = min(neighbors, key=lambda c: self._dist(c, nearest))
                else:
                    patrol.position = self.patrol_rng.choice(neighbors)

    def _enforce(self, day: int) -> int:
        """Check each illegal vessel against each patrol boat.

        Returns number of detections this day.
        """
        if not self.patrols:
            return 0
        detections = 0
        for f in self.fishers:
            if f.role != "illegal" or not f.active:
                continue
            if f.ejected_until > day:
                continue  # already serving ejection penalty
            for patrol in self.patrols:
                dist = self._dist(f.position, patrol.position)
                if dist <= patrol.detection_radius:
                    if self.patrol_rng.random() < patrol.detection_prob:
                        # Detection! Apply penalty.
                        patrol.detections += 1
                        detections += 1
                        if self.patrol_penalty in ("eject", "both"):
                            f.ejected_until = day + self.patrol_eject_days
                            f.position = self.illegal_origin
                            f.active = False  # temporarily removed
                        if self.patrol_penalty in ("fine", "both"):
                            f.cash -= self.patrol_fine
                        break  # one detection per vessel per day

        # Reactivate ejected vessels whose penalty expired
        for f in self.fishers:
            if f.role == "illegal" and not f.active and f.ejected_until <= day and day >= self.config["incursion_day"]:
                f.active = True
                f.position = self.illegal_origin

        return detections

    # --- Core mechanics ---

    def _dist(self, a: Coord, b: Coord) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _neighbors(self, pos: Coord) -> List[Coord]:
        r, c = pos
        out = [(r, c), (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        return [(rr, cc) for rr, cc in out if 0 <= rr < self.rows and 0 <= cc < self.cols]

    def _biomass(self, cell: Coord) -> float:
        return max(0.0, self.biomass_base * self.productivity[cell] * (1 - self.depletion[cell]))

    def _expected_profit(self, cell: Coord, n_vessels: int, role: str = "legal") -> float:
        """Expected daily profit in cell with n_vessels total (including self).

        Key structural asymmetry: legal fishers pay distance penalty (dock-bound),
        illegal fishers pay less (subsidized travel) or none (unconstrained).
        """
        catch = self.q * self._biomass(cell) / max(1, n_vessels)
        revenue = catch * self.price
        if role == "illegal":
            if self.psma_active and self.open_illegal_ports:
                # With PSMA: illegal fleet pays travel cost to nearest open port
                nearest_port_dist = min(self._dist(cell, p) for p in self.open_illegal_ports)
                cost = self.fixed_cost + nearest_port_dist * self.illegal_travel_cost
            else:
                cost = self.fixed_cost  # no dock constraint → no distance penalty
        else:
            cost = self.fixed_cost + self._dist(self.dock, cell) * self.travel_cost
        return revenue - cost

    # --- Decision: greedy ---

    def _choose_random_walk(self, fisher: Fisher) -> Coord:
        """Random walk policy: uniform random neighbor choice (null model)."""
        home = self.dock if fisher.role == "legal" else self.illegal_origin
        remaining = self.max_days - fisher.days_at_sea if fisher.role == "legal" else 999
        neighbors = self._neighbors(fisher.position)
        valid = []
        for cell in neighbors:
            if self._is_mpa_blocked(cell, fisher.role):
                continue
            dist_back = self._dist(cell, home)
            if fisher.role == "legal" and 1 + dist_back > remaining:
                continue
            valid.append(cell)
        return self.rng.choice(valid) if valid else fisher.position

    def _choose_greedy(
        self,
        fisher: Fisher,
        vessel_counts: Dict[Coord, int],
        legal_counts: Dict[Coord, int],
    ) -> Coord:
        """Choose among candidate cells via Random Utility Model.

        Key structural assumptions:
          - Legal fishers can't see dark vessels (information asymmetry)
          - Illegal fishers ignore artisanal fleet in crowding evaluation
          - Evaluation scope: "local" (neighbors) or "global" (whole grid, for ablation)

        Choice model (McFadden 1974):
          U_ij = V_j + ε_ij,  ε ~ Gumbel(0, τ)
        Local evaluation (default) produces emergent IFD through local adjustment.
        Global evaluation restores pre-fix behavior (phase-locking) for ablation testing.
        """
        home = self.dock if fisher.role == "legal" else self.illegal_origin
        remaining = self.max_days - fisher.days_at_sea if fisher.role == "legal" else 999

        # Evaluation scope: local (neighbors) or global (whole grid)
        if self.evaluation_scope == "global":
            candidates = [(r, c) for r in range(self.rows) for c in range(self.cols)]
        else:
            candidates = self._neighbors(fisher.position)

        best_cell = fisher.position
        best_score = -1e18
        for cell in candidates:
            # MPA compliance: skip protected cells for compliant fleet
            if self._is_mpa_blocked(cell, fisher.role):
                continue
            dist_back = self._dist(cell, home)
            if fisher.role == "legal" and 1 + dist_back > remaining:
                continue  # can't reach and return in time
            # Fleet-specific crowding evaluation:
            # Legal fishers: see only legal vessels (dark vessels invisible)
            # Illegal fishers: count only illegal vessels (ignore artisanal fleet)
            #   Rationale: industrial DWF vessels don't compete with small-scale
            #   artisanal fishers for cell-level space — scale difference means
            #   they target the same grounds without avoiding each other.
            #   Both fleets still SHARE biomass in the harvest phase, creating
            #   the depletion-mediated competition the thesis documents.
            if fisher.role == "legal":
                legal_n = legal_counts.get(cell, 0) + 1
                if self.info_detection_prob > 0:
                    # Information intervention: legal fleet can see some illegal vessels
                    illegal_n = vessel_counts.get(cell, 0) - legal_counts.get(cell, 0)
                    visible_illegal = int(illegal_n * self.info_detection_prob)
                    n = legal_n + visible_illegal
                else:
                    n = legal_n
            else:
                # Illegal fleet: evaluate crowding among own fleet only
                illegal_here = vessel_counts.get(cell, 0) - legal_counts.get(cell, 0)
                n = illegal_here + 1
            score = self._expected_profit(cell, n, role=fisher.role)
            # Illegal vessels discount cells near patrol boats (risk-adjusted profit)
            if fisher.role == "illegal" and self.patrols:
                min_patrol_dist = min(self._dist(cell, p.position) for p in self.patrols)
                if min_patrol_dist <= max(p.detection_radius for p in self.patrols):
                    # Within detection range: discount by expected fine
                    avg_prob = statistics.mean(p.detection_prob for p in self.patrols)
                    score -= avg_prob * self.patrol_fine * 0.1  # amortized daily risk
            # Social media beliefs: penalize cells with reported illegal activity
            if fisher.role == "legal" and fisher.beliefs:
                danger = fisher.beliefs.get(cell, 0.0)
                if danger > 0:
                    score -= danger * self.danger_penalty_weight
            # Gumbel noise: imperfect biomass information (bounded rationality)
            if self.choice_temperature > 0:
                u = max(1e-10, self.rng.random())
                score += -math.log(-math.log(u)) * self.choice_temperature
            if score > best_score:
                best_score = score
                best_cell = cell

        return best_cell

    # --- Decision: LLM ---

    def _init_llm(self, config: dict):
        try:
            import openai, os
        except ImportError:
            raise ImportError("pip install openai>=1.0.0")
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            env_path = Path(__file__).resolve().parents[2] / ".env"
            if env_path.exists():
                for line in env_path.read_text().splitlines():
                    if line.strip().startswith("OPENAI_API_KEY="):
                        api_key = line.split("=", 1)[1].strip().strip("\"'")
        return openai.OpenAI(api_key=api_key)

    def _choose_llm(
        self,
        fisher: Fisher,
        vessel_counts: Dict[Coord, int],
        legal_counts: Dict[Coord, int],
        day: int,
    ) -> Coord:
        """Ask LLM to decide where to fish.

        Gives the LLM strategic context: current position, top-5 reachable cells
        ranked by expected profit, and the catch formula. LLM picks from neighbors
        (1-step move), but can reason about longer-term navigation.
        """
        neighbors = self._neighbors(fisher.position)
        # Filter neighbors by MPA compliance for legal fleet
        open_neighbors = [c for c in neighbors if not self._is_mpa_blocked(c, fisher.role)]
        if not open_neighbors:
            open_neighbors = neighbors  # fallback: stuck agent can't avoid all MPAs
        remaining = self.max_days - fisher.days_at_sea

        # Top 5 reachable cells (strategic context — where SHOULD you head?)
        scored = []
        for cell in self.depletion:
            if self._is_mpa_blocked(cell, fisher.role):
                continue
            dt = self._dist(fisher.position, cell)
            db = self._dist(cell, self.dock)
            if dt + db > remaining:
                continue
            n = legal_counts.get(cell, 0) + (1 if cell == fisher.position else 0)
            profit = self._expected_profit(cell, max(1, n), role="legal")
            scored.append((cell, self._biomass(cell), n, dt, profit))
        scored.sort(key=lambda x: -x[4])
        top5 = scored[:5]

        top5_str = "\n".join(
            f"  ({c[0]},{c[1]}): biomass={b:.0f}t, legal_vessels={n}, steps_away={d}, expected_profit=${p:.0f}"
            for c, b, n, d, p in top5
        )

        # Neighbor details (immediate options — only open cells)
        nbr_str = "\n".join(
            f"  ({c[0]},{c[1]}): biomass={self._biomass(c):.0f}t, legal_vessels={legal_counts.get(c,0)}"
            for c in open_neighbors
        )

        # MPA context for LLM
        mpa_note = ""
        if self.mpa_cells:
            nearby_mpa = [c for c in neighbors if c in self.mpa_cells]
            mpa_note = (
                f"\nMARINE PROTECTED AREAS: {len(self.mpa_cells)} cells are designated MPA (no-fishing zones).\n"
                f"As a legal captain, you CANNOT fish in MPA cells."
            )
            if nearby_mpa:
                mpa_note += f"\nMPA cells adjacent to you: {', '.join(f'({r},{c})' for r, c in nearby_mpa)}"
            mpa_note += "\n"

        # Social media network: include shared beliefs about dangerous cells
        network_note = ""
        if fisher.beliefs and self.network_type != "none":
            # Sort beliefs by danger score descending, show top 8
            sorted_beliefs = sorted(fisher.beliefs.items(), key=lambda x: -x[1])[:8]
            if sorted_beliefs:
                belief_lines = [
                    f"  ({c[0]},{c[1]}): danger={d:.2f}"
                    for c, d in sorted_beliefs
                ]
                network_note = (
                    f"\nSOCIAL MEDIA REPORTS: Other fishers in your network report "
                    f"foreign vessel activity at these cells (danger 0-1, higher = more recent):\n"
                    + "\n".join(belief_lines) + "\n"
                    "These reports may be outdated. Use your judgment.\n"
                )

        prompt = (
            f"Day {day}/{self.config['total_days']}. You captain a LEGAL fishing vessel.\n"
            f"Position: ({fisher.position[0]},{fisher.position[1]}). Dock: ({self.dock[0]},{self.dock[1]}).\n"
            f"Days at sea: {fisher.days_at_sea}/{self.max_days} (must return to dock before limit).\n"
            f"Cash: ${fisher.cash:.0f}. Fish price: ${self.price}/ton.\n"
            f"Daily cost: ${self.fixed_cost} + ${self.travel_cost} per cell from dock.\n"
            f"Catch formula: {self.q} × biomass ÷ (vessels_in_cell). Shared equally.\n"
            f"NOTE: You can only see other LEGAL vessels. There may be unseen vessels depleting stocks.\n"
            f"{mpa_note}{network_note}\n"
            f"Best reachable cells (by expected profit):\n{top5_str}\n\n"
            f"Your immediate options (1-step moves):\n{nbr_str}\n\n"
            f"Pick ONE neighbor cell to move to. Respond with ONLY: {{\"row\": R, \"col\": C}}"
        )

        # Build system prompt — per-agent persona overrides config-level persona
        persona = fisher.persona if fisher.persona else self.config.get("persona", "")
        base_system = (
            "You are a fishing captain maximizing long-term profit. "
            "Consider: biomass levels (are stocks declining?), crowding, "
            "travel costs, and your trip time limit. Respond with JSON only."
        )
        if persona:
            system_msg = f"{persona}\n\n{base_system}"
        else:
            system_msg = base_system

        try:
            resp = self.llm_client.chat.completions.create(
                model=self.config.get("llm_model", "gpt-4o-mini"),
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=30,
                temperature=self.config.get("llm_temperature", 0.3),
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = "\n".join(text.split("\n")[1:-1])
            parsed = json.loads(text)
            target = (int(parsed["row"]), int(parsed["col"]))
            if target in open_neighbors:
                return target
        except Exception:
            pass
        # Fallback to greedy
        return self._choose_greedy(fisher, vessel_counts, legal_counts)

    # --- Simulation loop ---

    def run(self) -> None:
        total_days = self.config["total_days"]
        incursion_day = self.config["incursion_day"]
        t0 = time.time()

        for day in range(1, total_days + 1):
            # Activate illegal fleet at incursion
            if day == incursion_day:
                for f in self.fishers:
                    if f.role == "illegal":
                        f.active = True
                print(f"  ** Incursion day {day} **")

            # Snapshot depletion state for IRL reconstruction
            if self.track_agents:
                self.depletion_history[day] = dict(self.depletion)

            # Sequential decisions: shuffle order, update counts after each fisher.
            # This naturally spreads the fleet (IFD) without adding parameters.
            vessel_counts: Dict[Coord, int] = {}
            legal_counts: Dict[Coord, int] = {}
            for f in self.fishers:
                if f.active:
                    vessel_counts[f.position] = vessel_counts.get(f.position, 0) + 1
                    if f.role == "legal":
                        legal_counts[f.position] = legal_counts.get(f.position, 0) + 1

            active = [f for f in self.fishers if f.active]
            self.rng.shuffle(active)

            # Policy selection
            use_random_walk = self.config.get("policy") == "random_walk"

            for f in active:
                # Legal fleet: must return to dock in time
                if f.role == "legal":
                    dist_home = self._dist(f.position, self.dock)
                    if dist_home > 0 and dist_home >= self.max_days - f.days_at_sea:
                        # Heading home — prefer non-MPA route, but dock-return overrides MPA
                        home_options = self._neighbors(f.position)
                        target = min(
                            home_options,
                            key=lambda c: self._dist(c, self.dock),
                        )
                    elif use_random_walk:
                        target = self._choose_random_walk(f)
                    elif self.use_llm and day % self.llm_frequency == 0:
                        target = self._choose_llm(f, vessel_counts, legal_counts, day)
                        self.llm_call_count += 1
                    else:
                        target = self._choose_greedy(f, vessel_counts, legal_counts)
                else:
                    # Illegal fleet: greedy, but must offload at port if PSMA active
                    if self.psma_active and self.open_illegal_ports and f.hold >= self.illegal_max_hold:
                        # Hold full — navigate to nearest open port
                        nearest_port = min(self.open_illegal_ports,
                                           key=lambda p: self._dist(f.position, p))
                        if f.position == nearest_port:
                            # At port: offload catch, convert to cash
                            f.cash += f.hold * self.price
                            f.hold = 0.0
                            target = f.position  # stay to offload
                        else:
                            target = min(self._neighbors(f.position),
                                         key=lambda c: self._dist(c, nearest_port))
                    elif self.psma_active and not self.open_illegal_ports and f.hold >= self.illegal_max_hold:
                        # All ports closed — illegal fleet CANNOT offload, must leave
                        # Navigate back to entry point (represents leaving the EEZ)
                        target = min(self._neighbors(f.position),
                                     key=lambda c: self._dist(c, self.illegal_origin))
                    elif use_random_walk:
                        target = self._choose_random_walk(f)
                    else:
                        target = self._choose_greedy(f, vessel_counts, legal_counts)

                # Update counts: remove from old, add to new
                old = f.position
                vessel_counts[old] = vessel_counts.get(old, 1) - 1
                if vessel_counts[old] <= 0:
                    del vessel_counts[old]
                if f.role == "legal":
                    legal_counts[old] = legal_counts.get(old, 1) - 1
                    if legal_counts[old] <= 0:
                        del legal_counts[old]
                f.position = target
                f.days_at_sea += 1
                vessel_counts[target] = vessel_counts.get(target, 0) + 1
                if f.role == "legal":
                    legal_counts[target] = legal_counts.get(target, 0) + 1

            # Enforcement: move patrols, then detect/penalize illegal vessels
            day_detections = 0
            if self.patrols and day >= incursion_day:
                prev_illegal_pos = [f.position for f in self.fishers
                                    if f.role == "illegal" and f.active]
                self._move_patrols(day, prev_illegal_pos)
                day_detections = self._enforce(day)

            # Social media communication phase
            day_reports, day_beliefs = 0, 0
            if self.network_type != "none":
                day_reports, day_beliefs = self._communication_phase(day)

            # Build cell→fishers map for harvest
            cell_fishers: Dict[Coord, List[Fisher]] = {}
            for f in [f for f in self.fishers if f.active]:
                cell_fishers.setdefault(f.position, []).append(f)

            # Harvest phase
            legal_catch = 0.0
            illegal_catch = 0.0
            legal_profits = []
            illegal_profits = []
            legal_positions = []
            illegal_positions = []

            for cell, fishers_here in cell_fishers.items():
                n = len(fishers_here)
                for f in fishers_here:
                    catch = self.q * self._biomass(cell) / n
                    revenue = catch * self.price

                    if f.role == "legal":
                        cost = self.fixed_cost + self._dist(self.dock, cell) * self.travel_cost
                        profit = revenue - cost
                        f.cash += profit
                        legal_catch += catch
                        legal_profits.append(profit)
                        legal_positions.append(f.position)
                    else:
                        # Illegal fleet cost uses illegal_travel_cost (fuel subsidy lever)
                        if self.psma_active and self.open_illegal_ports:
                            nearest_port_dist = min(self._dist(cell, p)
                                                    for p in self.open_illegal_ports)
                            cost = self.fixed_cost + nearest_port_dist * self.illegal_travel_cost
                        else:
                            cost = self.fixed_cost
                        # PSMA: accumulate catch in hold, don't convert to cash immediately
                        if self.psma_active:
                            f.hold += catch
                            profit = -cost  # daily cost still applies
                        else:
                            profit = revenue - cost
                        f.cash += profit
                        illegal_catch += catch
                        illegal_profits.append(profit)
                        illegal_positions.append(f.position)

                    # Per-agent tracking
                    if self.agent_writer:
                        self.agent_writer.writerow({
                            "day": day,
                            "fisher_id": f.fisher_id,
                            "role": f.role,
                            "row": f.position[0],
                            "col": f.position[1],
                            "cash": round(f.cash, 1),
                            "daily_profit": round(profit, 1),
                            "daily_catch": round(catch, 3),
                            "dist_from_dock": self._dist(self.dock, f.position),
                        })

                    # Depletion
                    if catch > 0:
                        self.depletion[cell] = min(
                            0.92, self.depletion[cell] + self.dep_rate * catch / 12.0
                        )

                    # Dock reset
                    if f.role == "legal" and f.position == self.dock:
                        f.days_at_sea = 0

            # Logistic regeneration
            for cell in self.depletion:
                d = self.depletion[cell]
                if d > 0:
                    self.depletion[cell] = max(0.0, d - self.regrowth * d * (1 - d))

            # Metrics
            dep_vals = list(self.depletion.values())
            legal_cells = set(legal_positions)
            illegal_cells = set(illegal_positions)
            overlap = sum(1 for p in legal_positions if p in illegal_cells) / max(1, len(legal_positions))

            row = {
                "day": day,
                "legal_catch": round(legal_catch, 3),
                "illegal_catch": round(illegal_catch, 3),
                "legal_profit": round(statistics.mean(legal_profits), 2) if legal_profits else 0,
                "illegal_profit": round(statistics.mean(illegal_profits), 2) if illegal_profits else 0,
                "legal_dist": round(statistics.mean(self._dist(self.dock, p) for p in legal_positions), 2) if legal_positions else 0,
                "illegal_dist": round(statistics.mean(self._dist(self.dock, p) for p in illegal_positions), 2) if illegal_positions else 0,
                "legal_cells": len(legal_cells),
                "overlap_rate": round(overlap, 3),
                "mean_depletion": round(statistics.mean(dep_vals), 5),
                "max_depletion": round(max(dep_vals), 4),
                "active_legal": sum(1 for f in self.fishers if f.role == "legal" and f.active),
                "active_illegal": sum(1 for f in self.fishers if f.role == "illegal" and f.active),
            }
            if self.mpa_cells:
                mpa_biomass_vals = [self._biomass(c) for c in self.mpa_cells]
                mpa_violations = sum(1 for p in illegal_positions if p in self.mpa_cells)
                row["mpa_biomass"] = round(statistics.mean(mpa_biomass_vals), 2) if mpa_biomass_vals else 0
                row["mpa_violations"] = mpa_violations
            if self.patrols:
                row["patrol_detections"] = day_detections
            if self.network_type != "none":
                row["reports_generated"] = day_reports
                row["beliefs_active"] = day_beliefs
            self.metrics_writer.writerow(row)

            self.metrics_fh.flush()

            if day % 50 == 0 or day == total_days:
                elapsed = time.time() - t0
                lp = statistics.mean(legal_profits) if legal_profits else 0
                print(f"  Day {day}/{total_days} ({elapsed:.1f}s) profit=${lp:.0f}")

        self.metrics_fh.close()
        if self.agent_fh:
            self.agent_fh.close()
        self._plot()
        if self.llm_call_count > 0:
            print(f"  LLM calls: {self.llm_call_count}")
        print(f"  Done. Output: {self.outdir}")

    # --- Plotting ---

    def _plot(self) -> None:
        if plt is None:
            return
        with self.metrics_path.open() as f:
            rows = list(csv.DictReader(f))

        days = [int(r["day"]) for r in rows]
        inc = self.config["incursion_day"]

        def rolling(series, w=7):
            out = []
            for i in range(len(series)):
                s = max(0, i - w + 1)
                out.append(sum(series[s:i+1]) / (i - s + 1))
            return out

        # 4-panel figure
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

        # Profit
        lp = [float(r["legal_profit"]) for r in rows]
        ip = [float(r["illegal_profit"]) for r in rows]
        axes[0, 0].plot(days, rolling(lp), color="tab:blue", lw=2, label="Legal")
        axes[0, 0].plot(days, rolling(ip), color="tab:red", lw=2, label="Illegal")
        axes[0, 0].axvline(inc, color="red", ls="--", alpha=0.7)
        axes[0, 0].set_ylabel("$/day")
        axes[0, 0].set_title("Mean Daily Profit (7d avg)")
        axes[0, 0].legend()

        # Distance from dock
        ld = [float(r["legal_dist"]) for r in rows]
        ild = [float(r["illegal_dist"]) for r in rows]
        axes[0, 1].plot(days, ld, color="tab:blue", lw=1.5, label="Legal")
        axes[0, 1].plot(days, ild, color="tab:red", lw=1.5, label="Illegal")
        axes[0, 1].axvline(inc, color="red", ls="--", alpha=0.7)
        axes[0, 1].set_ylabel("Manhattan dist")
        axes[0, 1].set_title("Mean Distance from Dock")
        axes[0, 1].legend()

        # Depletion (+ MPA biomass if available)
        md = [float(r["mean_depletion"]) for r in rows]
        xd = [float(r["max_depletion"]) for r in rows]
        axes[1, 0].plot(days, md, color="teal", lw=1.5, label="Mean depletion")
        axes[1, 0].plot(days, xd, color="coral", lw=1.5, label="Max depletion")
        axes[1, 0].axvline(inc, color="red", ls="--", alpha=0.7)
        axes[1, 0].set_ylabel("Depletion")
        axes[1, 0].set_title("Fishery Health")
        if "mpa_biomass" in rows[0]:
            ax_mpa = axes[1, 0].twinx()
            mpa_b = [float(r["mpa_biomass"]) for r in rows]
            ax_mpa.plot(days, mpa_b, color="green", lw=1.5, ls="--", alpha=0.7, label="MPA biomass")
            ax_mpa.set_ylabel("MPA biomass (t)", color="green")
            ax_mpa.tick_params(axis="y", labelcolor="green")
        axes[1, 0].legend(loc="upper left")
        axes[1, 0].set_xlabel("Day")

        # Overlap
        ov = [float(r["overlap_rate"]) for r in rows]
        lc = [int(r["legal_cells"]) for r in rows]
        ax_ov = axes[1, 1]
        ax_ov.plot(days, [o * 100 for o in ov], color="coral", lw=1.5, label="Overlap %")
        ax_ov.axvline(inc, color="red", ls="--", alpha=0.7)
        ax_ov.set_ylabel("Overlap %")
        ax_ov.set_title("Spatial Mixing + Fleet Spread")
        ax_lc = ax_ov.twinx()
        ax_lc.plot(days, lc, color="steelblue", lw=1, alpha=0.6, label="Legal cells")
        ax_lc.set_ylabel("Unique cells (legal)")
        ax_ov.set_xlabel("Day")

        fig.suptitle(self.config.get("_label", "Minimal ABM"), fontsize=15, fontweight="bold")
        fig.tight_layout()
        fig.savefig(self.outdir / "minimal_results.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Minimal spatial displacement ABM")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    outdir = args.output or Path("experiments/spatial_incursion_tests/runs") / f"minimal_{cfg.get('_label', 'run')}"
    outdir.mkdir(parents=True, exist_ok=True)

    sim = MinimalSim(cfg, outdir)
    sim.run()


if __name__ == "__main__":
    main()
