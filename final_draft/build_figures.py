#!/usr/bin/env python3
"""
Master figure builder for the thesis.

Single source of truth: maps every figure in the paper to its generating script.
Run with no arguments to list all figures, or pass figure numbers/names to regenerate.

Usage:
    python3 final_draft/build_figures.py                  # list all figures
    python3 final_draft/build_figures.py 8                # regenerate figure 8
    python3 final_draft/build_figures.py 6 7 8            # regenerate figures 6-8
    python3 final_draft/build_figures.py destination       # search by keyword
    python3 final_draft/build_figures.py section4          # regenerate all section 4 figures
    python3 final_draft/build_figures.py all               # regenerate everything
    python3 final_draft/build_figures.py appendix          # regenerate all appendix figures
"""
import os, sys, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ═══════════════════════════════════════════════════════════════════════
# FIGURE REGISTRY
#
# Each entry: (figure_number, section, output_path, script, description)
#
# output_path is relative to ROOT.
# script is relative to ROOT (what you run with python3).
#
# RULE: if you want to change a figure, edit the script listed here.
#       Do NOT run other scripts that write to the same filename.
# ═══════════════════════════════════════════════════════════════════════

FIGURES = [
    # ── Section 1: Introduction ───────────────────────────────────────
    (1, "section1", "index_redux/figures/s2r_fig7_global_dfi_v2_full_period.png",
     "index_redux/make_full_period_dfi_map.py",
     "Global DFI map (full survey period)"),

    # ── Section 3: Case Studies ───────────────────────────────────────
    (2, "section3", "figures/argentina_vessel_tracking.png",
     "figures/make_argentina_vessel_tracking.py",
     "Argentina: vessel tracking (three sensors)"),

    (3, "section3", "intro/fig_holiday_test_bars.png",
     "intro/make_holiday_test_bars.py",
     "Philippines: holiday test bars"),

    (4, "section3", "intro/fig_chile_northern_two_panel.png",
     "intro/make_chile_northern_two_panel.py",
     "Chile: northern two-panel map"),

    (5, "section3", "intro/fig_chile_two_calendars.png",
     "intro/make_chile_two_calendars.py",
     "Chile: two calendars (AIS vs dark fleet)"),

    # ── Section 4: Displacement ───────────────────────────────────────
    (6, "section4", "figures/displacement_lag_profile.png",
     "figures/make_displacement_lag_profile_v2.py",
     "IRF + dose-response (hardcoded coefficients from Table 1)"),

    (7, "section4", "figures/within_eez_distance_decay.png",
     "analysis/make_section4_production.py",
     "Distance decay with CHL overlay (also generates figs 7b, 8)"),

    ("7b", "section4", "figures/within_eez_lag_evolution.png",
     "analysis/make_section4_production.py",
     "Temporal evolution by distance bin (generated with fig 7)"),

    (8, "section4", "figures/destination_quality_profile.png",
     "analysis/make_section4_production.py",
     "CHL targeting + revealed preference (generated with fig 7)"),

    # ── Section 5: Welfare ────────────────────────────────────────────
    (9, "section5", "index_redux/figures/s5_welfare_waterfall.png",
     "index_redux/make_welfare_waterfall.py",
     "The Fisherman's Dollar (waterfall)"),

    # ── Section 6: Enforcement ────────────────────────────────────────
    (10, "section6", "enforcement/figures/watering_concrete_coefplot.png",
     "analysis/enforcement_watering_concrete_robustness.py",
     "Institutions vs spending coefficient plot"),

    (11, "section6", "enforcement/figures/iv_two_panel.png",
     "analysis/fig_iv_two_panel.py",
     "Legal origin IV (first stage + reduced form)"),

    # ── Section 7: ABM ────────────────────────────────────────────────
    (12, "section7", "figures/abm_mechanics/fig_geo_grid_world.png",
     "experiments/spatial_incursion_tests/make_geo_abm_figures.py",
     "ABM grid world (also generates fig 13)"),

    (13, "section7", "figures/abm_mechanics/fig_real_vs_simulated.png",
     "experiments/spatial_incursion_tests/make_geo_abm_figures.py",
     "Real vs simulated fishing (generated with fig 12)"),

    (14, "section7", "figures/abm_validation/behavioral_calibration_heatmap.png",
     "experiments/spatial_incursion_tests/make_calibration_figure.py",
     "Behavioral calibration battery"),

    (15, "section7", "figures/abm_mechanics/fig_c_spread_buffers.png",
     "experiments/spatial_incursion_tests/make_abm_mechanics_figures.py",
     "Spatial spread as displacement proxy"),

    # ── Appendix ──────────────────────────────────────────────────────
    ("A1", "appendix", "figures/s2_fig3_bayesian_smoothing_202201.png",
     "make_section2_figures.py",
     "Bayesian smoothing demonstration"),

    ("A2", "appendix", "figures/s2_fig5_s2_residualization_malacca_202201.png",
     "make_section2_figures.py",
     "S2 residualization (Malacca Strait)"),

    ("A3", "appendix", "figures/s2_external_validation.png",
     None,  # NO SCRIPT FOUND — likely manual or from notebook
     "DFI vs IUU Fishing Index (external validation)"),

    ("A4", "appendix", "index_redux/figures/displacement_irf_deseasonalized.png",
     "analysis/displacement_pretrends_robustness.py",
     "Distributed lag IRF under four seasonality specs"),

    ("A5", "appendix", "index_redux/figures/displacement_threshold_robustness.png",
     "index_redux/displacement.py",
     "Dose-response threshold robustness"),

    ("A6", "appendix", "figures/s3_fig4_gridsearch_heatmap.png",
     "make_section3_figures.py",
     "Displacement grid search heatmap"),

    ("A7", "appendix", "intro/fig_philippines_ais_dark_all.png",
     None,  # NO SCRIPT FOUND — likely manual or from notebook
     "Philippines AIS + dark fishing overview"),
]


def list_figures():
    print(f"\n{'Fig':>4}  {'Section':<10}  {'Script':<55}  Description")
    print("─" * 130)
    for fig_num, section, output, script, desc in FIGURES:
        script_str = script or "⚠ NO SCRIPT"
        exists = "✓" if os.path.exists(os.path.join(ROOT, output)) else "✗"
        print(f" {str(fig_num):>3}  {section:<10}  {script_str:<55}  {exists} {desc}")
    print()


def run_script(script_path):
    """Run a figure-generating script from ROOT."""
    full_path = os.path.join(ROOT, script_path)
    if not os.path.exists(full_path):
        print(f"  ERROR: {script_path} not found")
        return False
    print(f"\n{'═' * 70}")
    print(f"  Running: python3 {script_path}")
    print(f"{'═' * 70}\n")
    result = subprocess.run(
        [sys.executable, full_path],
        cwd=ROOT,
        capture_output=False,
    )
    return result.returncode == 0


def main():
    if len(sys.argv) < 2:
        list_figures()
        print("Pass figure numbers, section names, keywords, or 'all' to regenerate.")
        return

    targets = sys.argv[1:]

    # Collect which scripts to run (deduplicated, in order)
    scripts_to_run = []
    matched_figs = []

    for target in targets:
        target_lower = target.lower()

        for fig_num, section, output, script, desc in FIGURES:
            match = False

            # Match by figure number
            if target_lower == str(fig_num).lower():
                match = True
            # Match by section
            elif target_lower in section.lower():
                match = True
            # Match by keyword in description or output path
            elif target_lower in desc.lower() or target_lower in output.lower():
                match = True
            # Match "all"
            elif target_lower == "all":
                match = True

            if match and script and script not in scripts_to_run:
                scripts_to_run.append(script)
                matched_figs.append((fig_num, desc))

    if not scripts_to_run:
        print(f"No matching figures found for: {' '.join(targets)}")
        list_figures()
        return

    print(f"\nWill regenerate {len(matched_figs)} figure(s) via {len(scripts_to_run)} script(s):")
    for fig_num, desc in matched_figs:
        print(f"  Fig {fig_num}: {desc}")
    print()

    for script in scripts_to_run:
        ok = run_script(script)
        if not ok:
            print(f"\n  FAILED: {script}")


if __name__ == "__main__":
    main()
