"""
Frequency-only optimiser for 16A heater acid shot scheduling.

Shot parameters (volume, strength, temperature) are fixed at 2025 means.
Only the cycle schedule (days_on/days_off) is optimised.

Development chain:
linear_models_optimisation.py
    - defines helpers and plotting functions
linear_models_frequency_optimisation.py 
    - schedule only, shot params fixed at 2025 means, but uses same method as above
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
OPT_PATH = PROJECT_ROOT / "optimisation"
PLOT_DIR = OPT_PATH / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(SRC_PATH), str(OPT_PATH)):
    if p not in sys.path:
        sys.path.insert(0, p)


MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# optimisation

def optimise_frequency(
    shot_params: dict, plant_context: dict, scheduling_limits: dict,
    days_per_year: int
) -> dict:
    """Optimise cycle schedule (days_off, days_on) for fixed shot parameters."""
    bounds_list = [
        scheduling_limits["days_offline"],
        scheduling_limits["days_online"],
    ]
    x0 = [np.mean(b) for b in bounds_list]

    def objective(x):
        days_off, days_on = x
        return -htc_cycle(
            plant_context, shot_params, days_off, days_on,
            scheduling_limits, days_per_year
        )["annual_avg_htc"]

    def flow_bounds_constraint(x):
        days_off, days_on = x
        throughput = htc_cycle(
            plant_context, shot_params, days_off, days_on,
            scheduling_limits, days_per_year
        )["total_throughput"]
        return [
            throughput - scheduling_limits["annual_flow_kl"][0],
            scheduling_limits["annual_flow_kl"][1] - throughput,
        ]

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds_list,
        constraints={"type": "ineq", "fun": flow_bounds_constraint},
        options={"maxiter": 1000, "ftol": 1e-9},
    )

    days_off, days_on = result.x
    final = htc_cycle(
        plant_context, shot_params, days_off, days_on,
        scheduling_limits, days_per_year, verbose=True
    )
    return {**final, "success": result.success}

# outputs

def print_results(res: dict, shot_params: dict, scheduling_limits: dict, df_actual: pd.DataFrame | None = None):
    print(f"\nFixed Shot Parameters (2025 averages):")
    print(f"    Shot Volume:        {shot_params['vol']:.2f} kL")
    print(f"    Acid Strength:      {shot_params['strength']:.4f} t/kL")
    print(f"    Shot Temperature:   {shot_params['temp']:.1f} DEGC")

    print(f"\nOptimised Schedule:")
    print(f"    Days Offline:       {res['days_off']:.2f} days")
    print(f"    Target range:       {scheduling_limits['days_offline'][0]:.0f} - {scheduling_limits['days_offline'][1]:.0f} days")
    print(f"    Days Online:        {res['days_on']:.2f} days")
    print(f"    Target range:       {scheduling_limits['days_online'][0]:.0f} - {scheduling_limits['days_online'][1]:.0f} days")

    print(f"\nHTC Outputs:")
    print(f"    Initial (Clean) HTC:            {res['start_htc']:.1f}  W/m^2K")
    print(f"    Avg decay rate:                 {res['avg_slope_rate']:.3f}  W/m^2K/day")
    print(f"    Final HTC (end of run):         {res['final_htc']:.1f}  W/m^2K")
    print(f"    Annual avg HTC (full year):     {res['annual_avg_htc']:.1f}  W/m^2K")
    print(f"    Annual avg HTC (online only):   {res['annual_avg_htc_online']:.1f}  W/m^2K")

    if df_actual is not None:
        actual_avg_htc = float(df_actual["htc"].fillna(0.0).mean())
        print(f"    Actual avg HTC (16A history):    {actual_avg_htc:.1f}  W/m^2K")

    print(f"\nFlow Metrics:")
    print(f"    Online hours:   {res['online_hours']:.0f}  hours/year")
    print(f"    Processed:      {res['total_throughput']:,.0f}  kL/year")
    print(f"    Min target:     >= {scheduling_limits['annual_flow_kl'][0]:,.0f}  kL/year")
    print(f"    Max target:     <= {scheduling_limits['annual_flow_kl'][1]:,.0f}  kL/year")


# main

if __name__ == "__main__":
    
    HEATER_UNIT   = "16A"
    IS_ONLINE     = "on"
    DAYS_PER_YEAR = 365
    OPTIMISATION_TYPE= "Annual Average HTC Optimisation - Frequency Only"
    OPTIMISATION_ID= "linear_frequency"

    try:
        import alumina_optimisation.data_structs as site_data
        site_data.load_global_data_structs()
    except ImportError as e:
        print(f"CRITICAL: Could not find 'src/alumina_optimisation'. Ensure path is correct. {e}")
        sys.exit(1)

    from linear_models_optimisation import(
        _mean,
        _load_16a_raw, 
        htc_cycle, 
        plot_year_htc, 
        print_plant_ranges
    )

    # heater data - flow is average of east/west pumps
    raw_hf  = site_data.HEATER_FRAME_DF
    hf_unit = raw_hf[(raw_hf["heater_id"] == HEATER_UNIT) & (raw_hf["heater_regime_state"] == IS_ONLINE)].copy()
    hf_unit["_flow"] = (hf_unit["plant_u2_east_pump_flow_kl_hr"] + hf_unit["plant_u2_west_pump_flow_kl_hr"]) / 2

    # acid shot data - filter to 2025
    asf_unit = site_data.ACID_SHOT_DF.copy()
    asf_unit = asf_unit.sort_values("shot_start_time")
    asf_unit["shot_start_time"] = pd.to_datetime(asf_unit["shot_start_time"])
    asf_2025 = asf_unit[asf_unit["shot_start_time"] >= "2025-01-01"]

    hf_unit["time"] = pd.to_datetime(hf_unit["time"])
    hf_2025 = hf_unit[hf_unit["time"] >= "2025-01-01"]

    # Raw 16A data for actual HTC overlay (same source as actual_conditions.py)
    from linear_models_actual_conditions import _load_16a_raw
    df_16a = _load_16a_raw()

    plant_averages = {
        "avg_flow":     _mean(hf_2025["_flow"]),
        "avg_solids":   _mean(hf_2025["plant_avg_liquor_solids_g_l"])-5,
        "start_temp":   _mean(hf_2025["outlet_temp_c"])+10,
        "maxht_dose":   _mean(hf_2025["plant_avg_maxht_dose"])+0.5,
        "silica_ratio": _mean(hf_2025["plant_avg_liquor_silica_to_caustic_ratio"])+0.04,
    }

    # shot params fixed at 2025 means - only schedule is optimised
    avg_shot_params = {
        "vol":      _mean(asf_2025["shot_volume_kl"])+20,
        "strength": _mean(asf_2025["start_strength_t_per_kl"])-0.04,
        "temp":     _mean(asf_2025["mean_acid_shot_temp_c"]),
    }

    SCHEDULING_LIMITS = {
    "days_online": (7, 16),
    "days_offline": (14, 60),
    "annual_flow_kl": (1300 * 8760 * 0.25, 1730 * 8760 * 0.25),
    }

    print(f"\n--- Optimising Acid Shot Frequency for {HEATER_UNIT} (Linear Model) ---")
    print(f"    Shot parameters fixed at 2025 averages - only schedule is optimised.")
    opt_strategy = optimise_frequency(
        avg_shot_params, plant_averages, SCHEDULING_LIMITS, DAYS_PER_YEAR
    )

    # Results
    if opt_strategy["success"]:
        print_results(opt_strategy, avg_shot_params, SCHEDULING_LIMITS)
        #print_plant_ranges(SCHEDULING_LIMITS, plant_averages, hf_2025, asf_2025)
        plot_year_htc(opt_strategy, HEATER_UNIT, df_raw=df_16a, optimisation_type=OPTIMISATION_TYPE, optimisation_id=OPTIMISATION_ID)
    else:
        print("Optimisation failed to converge. Please review your scheduling limits.")
        #print_plant_ranges(SCHEDULING_LIMITS, plant_averages, hf_2025, asf_2025)