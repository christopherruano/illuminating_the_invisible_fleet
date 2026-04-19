#!/usr/bin/env python3
"""Live web dashboard for the fishery ABM simulation.

Serves an HTML visualization and streams simulation state via Server-Sent Events.
No extra dependencies beyond the standard library + what run_simulation.py needs.

Usage:
    python3 experiments/spatial_incursion_tests/live_viz.py \
        --config experiments/spatial_incursion_tests/configs/calibrated_config.json

    Then open http://localhost:8080 in your browser.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from datetime import datetime
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

# Ensure we can import from the same directory
sys.path.insert(0, str(Path(__file__).parent))
from run_simulation import Simulation, load_config

# --- Shared state between simulation thread and HTTP handler ---
all_states: list[dict] = []
state_lock = threading.Lock()
new_state_event = threading.Event()
sim_complete = False
sim_config_info: dict = {}

DASHBOARD_PATH = Path(__file__).with_name("live_dashboard.html")


class VizHandler(BaseHTTPRequestHandler):
    """Serves the dashboard HTML and streams simulation state via SSE."""

    def log_message(self, format, *args):
        pass  # Suppress per-request log spam

    def do_GET(self):
        if self.path == "/":
            self._serve_html()
        elif self.path.startswith("/events"):
            self._serve_sse()
        else:
            self.send_response(404)
            self.end_headers()

    def _serve_html(self):
        content = DASHBOARD_PATH.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _serve_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        # Send config as first event
        self._sse_event("config", sim_config_info)

        # Stream all states (replay buffer + live)
        idx = 0
        while True:
            with state_lock:
                available = len(all_states)
                done = sim_complete

            # Send any new states
            while idx < available:
                self._sse_data(all_states[idx])
                idx += 1

            if done and idx >= available:
                self._sse_event("done", {})
                break

            # Wait for new state or timeout (heartbeat)
            new_state_event.wait(timeout=2)
            new_state_event.clear()

            # Heartbeat to keep connection alive
            try:
                self.wfile.write(b": heartbeat\n\n")
                self.wfile.flush()
            except BrokenPipeError:
                break

    def _sse_data(self, data: dict):
        try:
            self.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()
        except BrokenPipeError:
            pass

    def _sse_event(self, event: str, data: dict):
        try:
            self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()
        except BrokenPipeError:
            pass


def run_simulation_thread(config: dict, outdir: Path):
    """Run the simulation in a background thread, pushing state via callback."""
    global sim_complete

    # Force non-interactive backend for thread safety
    try:
        import matplotlib
        matplotlib.use("agg")
    except Exception:
        pass

    def on_day(state: dict):
        with state_lock:
            all_states.append(state)
        new_state_event.set()

    sim = Simulation(config, outdir, day_callback=on_day)
    sim.run()
    sim_complete = True
    new_state_event.set()
    print("Simulation finished.")


def main():
    global sim_config_info

    parser = argparse.ArgumentParser(description="Live dashboard for fishery ABM simulation")
    parser.add_argument("--config", type=Path, required=True, help="Path to simulation config JSON")
    parser.add_argument("--port", type=int, default=8080, help="HTTP server port (default: 8080)")
    parser.add_argument("--output", type=Path, default=None, help="Output directory for simulation artifacts")
    args = parser.parse_args()

    config = load_config(args.config)
    sim_config_info = {
        "grid_rows": config["grid_rows"],
        "grid_cols": config["grid_cols"],
        "season_days": config["season_days"],
        "incursion_day": config["incursion_day"],
        "legal_fishers": config["legal_fishers"],
        "illegal_fishers": config["illegal_fishers"],
        "policy": config.get("policy", "heuristic"),
    }

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    outdir = args.output or Path("experiments/spatial_incursion_tests/runs") / f"live_{ts}"
    outdir.mkdir(parents=True, exist_ok=True)

    # Start simulation in background
    sim_thread = threading.Thread(
        target=run_simulation_thread, args=(config, outdir), daemon=True
    )
    sim_thread.start()

    # Start HTTP server
    server = HTTPServer(("", args.port), VizHandler)
    print(f"\n  Dashboard: http://localhost:{args.port}")
    print(f"  Simulation output: {outdir}")
    print(f"  Policy: {config.get('policy', 'heuristic')}")
    print(f"  Press Ctrl+C to stop.\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
