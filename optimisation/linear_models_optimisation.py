"""
linear model module for 16A heater performance optimisation.

Is able to change shot volume, acid strength, temperature and cycle schedule together.

All cycles are assumed identical so no day-by-day simulation is needed:
    avg_htc_online = start_htc - total_decay / 2
    annual_avg_htc = avg_htc_online * days_on / (days_on + days_off)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# path setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

PARAMETER_FILE = (
    PROJECT_ROOT / "dataanalysis" / "empirical_model_development" / 
    "16A_optimization_parameter_bundle.json"
)

PLOT_DIR = PROJECT_ROOT / "optimisation" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = PROJECT_ROOT / "data" / "processed"

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# data

def _load_16a_raw() -> pd.DataFrame:
    """Load heater_frames_by_heater.json and return a merged DataFrame for 16A."""
    path = DATA_DIR / "heater_frames_by_heater.json"
    with open(path) as f:
        data = json.load(f)

    payload = data[HEATER_UNIT]
    heater_records = pd.DataFrame(payload["heater_records"])
    shared_daily_context = pd.DataFrame(payload["shared_daily_context"])

    heater_records["date"] = pd.to_datetime(heater_records["date"])
    shared_daily_context["date"] = pd.to_datetime(shared_daily_context["date"])

    df = heater_records.merge(shared_daily_context, on="date", how="left")

    # Restrict to 2025 onwards - flow instrumentation unreliable before this
    df = df[df["date"].dt.year >= 2025].copy()

    df["_flow"] = (
        df["plant_u2_east_pump_flow_kl_hr"] + df["plant_u2_west_pump_flow_kl_hr"]
    ) / 2
    df["month"] = df["date"].dt.month

    return df


# helpers

def _mean(series: pd.Series) -> float:
    """Calculates mean of a series, handling nulls and empty sets."""
    clean = series.dropna()
    return float(clean.mean()) if not clean.empty else 0.0

def _minmax(series: pd.Series) -> tuple[float, float]:
    """Calculates min/max of a series for optimiser bounds."""
    clean = series.dropna()
    return (float(clean.min()), float(clean.max())) if not clean.empty else (0.0, 0.0)

def _pct_range(series: pd.Series, lo: float = 10, hi: float = 90) -> tuple[float, float]:
    """Returns (lo, hi) percentile bounds, trimming outliers from optimiser bounds."""
    clean = series.dropna()
    if clean.empty:
        return (0.0, 0.0)
    return (float(np.percentile(clean, lo)), float(np.percentile(clean, hi)))

def load_model_coefficients():
    """Centrally loads coefficients from the JSON parameter bundle."""
    if not PARAMETER_FILE.exists():
        raise FileNotFoundError(f"Model parameters missing at: {PARAMETER_FILE}")
    
    with open(PARAMETER_FILE, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    def extract_coeffs(model_name):
        return {
            p["parameter_name"]: float(p["coefficient"])
            for p in bundle["models"][model_name]["parameters"]
        }

    return extract_coeffs("start_model"), extract_coeffs("avg_slope_model")

START_COEFFS, DECAY_COEFFS = load_model_coefficients()

# modelling

def run_linear_model(coefficients: dict, inputs: dict) -> float:
    """Evaluates linear regression: y = const + sum(coeff * input)."""
    prediction = coefficients.get("const", 0.0)
    for name, coeff in coefficients.items():
        if name == "const":
            continue
        if name not in inputs:
            warnings.warn(f"Missing model input: {name}. Using 0.0.")
        prediction += coeff * inputs.get(name, 0.0)
    return prediction

def get_starting_htc(
    plant_context: dict, shot_vol: float, acid_strength: float, shot_temp: float, verbose: bool = False
) -> float:
    """Predicts HTC at start of online period (start_model)."""
    inputs = {
        "combined_pump_flow_per_train": plant_context["avg_flow"],
        "plant_avg_liquor_solids_g_l": plant_context["avg_solids"],
        "shot_volume_kl": shot_vol,
        "acid_shot_concentration_t_per_kl": acid_strength,
        "outlet_temp_start_value": plant_context["start_temp"],
        "mean_acid_shot_temp_c_lookback": shot_temp,
    }
    result = run_linear_model(START_COEFFS, inputs)

    if verbose:
        print()
        print(f"  [START MODEL] Output: {result:.4f} W/m^2K")
        for k, v in inputs.items():
            coeff = START_COEFFS.get(k, 0.0)
            print(f"    {k:<45} value={v:.4f}  coeff={coeff:.6f}  contribution={coeff * v:.4f}")
        print(f"    {'const':<45} coeff={START_COEFFS.get('const', 0.0):.6f}  contribution={START_COEFFS.get('const', 0.0):.4f}")

    return result

def get_total_run_decay(
    plant_context: dict, days_online: float,
    verbose: bool = False
) -> float:
    """Returns total absolute HTC reduction (W/m^2K) over the online period.

    avg_slope_model returns avg slope (<=0, W/m^2K/day); total decay = |slope| * days_online.
    """
    inputs = {
        "maxht_dose": plant_context["maxht_dose"],
        "combined_pump_flow_per_train": plant_context["avg_flow"],
        "plant_avg_liquor_solids_g_l": plant_context["avg_solids"],
        "outlet_temp_start_value": plant_context["start_temp"],
        "plant_avg_liquor_to_silica_ratio": plant_context["silica_ratio"],
    }
    raw = run_linear_model(DECAY_COEFFS, inputs)

    if verbose:
        print()
        print(f"  [DECAY MODEL] Avg slope output: {raw:.4f} W/m^2K/day")
        for k, v in inputs.items():
            coeff = DECAY_COEFFS.get(k, 0.0)
            print(f"    {k:<45} value={v:.4f}  coeff={coeff:.6f}  contribution={coeff * v:.4f}")
        print(f"    {'const':<45} coeff={DECAY_COEFFS.get('const', 0.0):.6f}  contribution={DECAY_COEFFS.get('const', 0.0):.4f}")

    avg_slope   = min(raw, 0.0)
    total_decay = abs(avg_slope) * days_online
    if verbose:
        print(f"  [INFO] Total decay over {days_online} days: {total_decay:.4f} W/m^2K")
    return total_decay

# objective function and optimisation

def htc_cycle(
    plant_context: dict, shot_params: dict, days_off: float, days_on: float,
    scheduling_limits: dict, days_per_year: int = 365, verbose: bool = False
) -> dict:
    """Computes annual HTC profile. avg_htc_online = start_htc - total_decay/2;
    annual_avg_htc = avg_htc_online * days_on/(days_on + days_off).
    """
    shot_vol      = shot_params["vol"]
    acid_strength = shot_params["strength"]
    shot_temp     = shot_params["temp"]

    off_period = max(1.0, float(days_off))
    on_period  = float(np.clip(days_on, scheduling_limits["days_online"][0], scheduling_limits["days_online"][1]))
    cycle_length = on_period + off_period

    initial_htc = get_starting_htc(plant_context, shot_vol, acid_strength, shot_temp, verbose=verbose)
    total_decay = get_total_run_decay(plant_context, on_period, verbose=verbose)

    online_fraction   = on_period / cycle_length
    avg_slope_rate = total_decay / on_period if on_period > 0 else 0.0
    avg_htc_online = max(0.0, initial_htc - total_decay / 2)
    annual_avg_htc = avg_htc_online * online_fraction

    annual_throughput = plant_context["avg_flow"] * 24.0 * online_fraction * days_per_year
    online_hours      = online_fraction * days_per_year * 24

    on_plot  = max(1, round(on_period))
    off_plot = max(1, round(off_period))
    cycle_len = on_plot + off_plot  # rounded for plotting (left as float for SLSQP)
    t = np.arange(1, on_plot + 1)

    cycle_htc         = np.concatenate([np.maximum(initial_htc - avg_slope_rate * t, 0.0), np.zeros(off_plot)])
    cycle_online_flag = np.concatenate([np.ones(on_plot, dtype=bool), np.zeros(off_plot, dtype=bool)])
    cycle_day_in      = np.concatenate([np.arange(1, on_plot + 1), np.zeros(off_plot, dtype=int)])
    repeats           = int(np.ceil(days_per_year / cycle_len))
    n_days            = days_per_year
    day_arr           = np.arange(1, n_days + 1)
    cycle_arr         = ((day_arr - 1) // cycle_len) + 1
    data = pd.DataFrame({
        "day":         day_arr,
        "htc":         np.tile(cycle_htc, repeats)[:n_days],
        "online":      np.tile(cycle_online_flag, repeats)[:n_days],
        "cycle":       cycle_arr,
        "day_in_cycle": np.tile(cycle_day_in, repeats)[:n_days],
    })
    
    return {
        "data":                  data,
        "shot_vol":              shot_vol,
        "acid_strength":         acid_strength,
        "shot_temp":             shot_temp,
        "start_htc":             initial_htc,
        "final_htc":             max(0.0, initial_htc - avg_slope_rate * on_period),
        "avg_slope_rate":        avg_slope_rate,
        "annual_avg_htc":        annual_avg_htc,
        "avg_htc_online":        avg_htc_online,
        "annual_avg_htc_online": avg_htc_online,
        "online_hours":          online_hours,
        "total_throughput":      annual_throughput,
        "days_on":               on_period,
        "days_off":              off_period,
        "n_cycles":              int(cycle_arr[-1]),
        "online_days":           int(data["online"].sum()),
    }

def optimise_htc(
    bounds: dict, plant_context: dict, scheduling_limits: dict,
    days_per_year: int
) -> dict:
    """Optimise shot params and cycle schedule for max annual HTC."""
    labels      = ["vol", "strength", "temp", "days_off", "days_on"]
    bounds_list = [bounds[l] for l in labels]
    x0 = [np.mean(b) for b in bounds_list]

    def objective(x):
        shot_vol, acid_strength, shot_temp, days_off, days_on = x
        shot_params = {"vol": shot_vol, "strength": acid_strength, "temp": shot_temp}
        return -htc_cycle(
            plant_context, shot_params, days_off, days_on,
            scheduling_limits, days_per_year
        )["annual_avg_htc"]

    def flow_bounds_constraint(x):
        shot_vol, acid_strength, shot_temp, days_off, days_on = x
        shot_params = {"vol": shot_vol, "strength": acid_strength, "temp": shot_temp}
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

    vol, strength, temp, days_off, days_on = result.x
    shot_params = {"vol": vol, "strength": strength, "temp": temp}
    final = htc_cycle(
        plant_context, shot_params, days_off, days_on,
        scheduling_limits, days_per_year, verbose=True
    )
    return {**final, "success": result.success}

# visualisation and reporting

def plot_year_htc(res: dict, unit_id: str, df_raw: pd.DataFrame | None = None, optimisation_type: str = "", optimisation_id: str = ""):
    """Generates and saves a matplotlib plot of the annual HTC profile."""
    df        = res["data"]
    online_df = df[df["online"]].copy()

    fig, ax = plt.subplots(figsize=(15, 6))
    ax.set_facecolor("white")
    ax.grid(axis="y", color="lightgrey", linewidth=0.5)

    for _, grp in df.groupby("cycle"):
        off = grp[~grp["online"]]
        if len(off):
            ax.axvspan(off["day"].iloc[0], off["day"].iloc[-1], alpha=0.2, color="gray")

    if df_raw is not None:
        df_plot = df_raw.copy()
        df_plot["_doy"] = df_plot["date"].dt.day_of_year
        df_plot["_htc"] = df_plot["htc"].fillna(0.0)
        df_plot.loc[df_plot["heater_regime_state"] != "on", "_htc"] = 0.0
        ax.plot(df_plot["_doy"], df_plot["_htc"],
                color="Lightblue", lw=1.5, zorder=1, label="Actual HTC (16A)")

    ax.plot(df["day"], df["htc"], lw=1.5, color="steelblue", label="HTC (optimised)")
    ax.axhline(res["annual_avg_htc"], color="orange", ls="--", lw=1.5,
               label=f"Annual avg HTC ({res['annual_avg_htc']:.0f} W/m^2K)")

    startups = online_df[online_df["day_in_cycle"] == 1]
    ax.scatter(startups["day"], startups["htc"], s=45, zorder=5, color="green", label="Cycle start")

    last_online = (online_df
                   .groupby("cycle")
                   .apply(lambda g: g.loc[g["day_in_cycle"].idxmax()])
                   .reset_index(drop=True))
    ax.scatter(last_online["day"], last_online["htc"], s=45, zorder=5, color="red", label="Cycle end")

    ax.set_ylabel("HTC (W/m^2K)", fontsize=14)
    ax.set_xlabel("Date (2025)", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_title(
        f"{unit_id} Annual avg HTC {optimisation_type}\n"
        f"{round(res['days_on'])}d on / {round(res['days_off'])}d off  "
        f"|  {res['n_cycles']} cycles  |  {res['online_days']} online days",
        fontsize=16
    )
    ax.legend(loc="lower right", fontsize=12)
    ax.text(0.01, 0.98, "Grey bands \n= offline", transform=ax.transAxes,
            fontsize=12, color="gray", va="top")
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, 365)

    year_months = pd.date_range("2025-01-01", periods=365, freq="D").month.values
    month_starts = {m: int(np.argmax(year_months == m)) + 1 for m in range(1, 13)}
    ax.set_xticks(list(month_starts.values()))
    ax.set_xticklabels([MONTH_NAMES[m - 1] for m in month_starts])

    fig.tight_layout()
    save_path = PLOT_DIR / f"htc_annual_profile_{optimisation_id}_{unit_id}.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Plot saved to: {save_path}")

def print_results(
    res: dict, variable_limits: dict, plant_context: dict,
    scheduling_limits: dict, df_actual: pd.DataFrame | None = None
):
    """Prints a structured summary of the optimised strategy."""
    print(f"\nOutputs:")
    print(f"    Shot Volume:        {res['shot_vol']:.2f} kL")
    print(f"    Target range:       {variable_limits['vol'][0]:.2f} - {variable_limits['vol'][1]:.2f} kL")
    print(f"    Acid Strength:      {res['acid_strength']:.4f} t/kL")
    print(f"    Target range:       {variable_limits['strength'][0]:.4f} - {variable_limits['strength'][1]:.4f} t/kL")
    print(f"    Shot Temp:          {res['shot_temp']:.1f} DEGC")
    print(f"    Target range:       {variable_limits['temp'][0]:.1f} - {variable_limits['temp'][1]:.1f} DEGC")
    print(f"    Days Offline:       {res['days_off']:.2f} days  (optimised)")
    print(f"    Target range:       {variable_limits['days_off'][0]:.0f} - {variable_limits['days_off'][1]:.0f} days")
    print(f"    Days Online:        {res['days_on']:.2f} days  (optimised)")
    print(f"    Target range:       {variable_limits['days_on'][0]:.0f} - {variable_limits['days_on'][1]:.0f} days")

    print(f"\nHTC Outputs:")
    print(f"    Initial (Clean) HTC:            {res['start_htc']:.1f}  W/m^2K")
    print(f"    Avg decay rate:                 {res['avg_slope_rate']:.3f}  W/m^2K/day")
    print(f"    Final HTC (end of run):         {res['final_htc']:.1f}  W/m^2K")
    print(f"    Annual avg HTC (full year):     {res['annual_avg_htc']:.1f}  W/m^2K")
    print(f"    Annual avg HTC (online only):   {res['avg_htc_online']:.1f}  W/m^2K")
    
    if df_actual is not None:
        actual_avg_htc = float(df_actual["htc"].fillna(0.0).mean())
        print(f"    Actual avg HTC (16A history):    {actual_avg_htc:.1f}  W/m^2K")
        online_htc = df_actual.loc[df_actual["heater_regime_state"] == "on", "htc"].dropna()
        actual_avg_htc_online = float(online_htc.mean()) if not online_htc.empty else 0.0
        print(f"    Actual avg HTC (16A, online only): {actual_avg_htc_online:.1f}  W/m^2K")

    print(f"\nFlow Metrics:")
    print(f"    Online hours:   {res['online_hours']:.0f}  hours/year")
    print(f"    Processed:      {res['total_throughput']:,.0f}  kL/year")
    print(f"    Min target:     >= {scheduling_limits['annual_flow_kl'][0]:,.0f}  kL/year")
    print(f"    Max target:     <= {scheduling_limits['annual_flow_kl'][1]:,.0f}  kL/year")

def print_plant_ranges(
    variable_limits: dict, plant_context: dict,
    hf_unit: pd.DataFrame, asf_unit: pd.DataFrame,
    hf_unit_all_states: pd.DataFrame | None = None,
):
    """Prints optimiser variable bounds and plant data ranges for diagnostics."""
    print("\nOptimiser Variable Bounds (constraints used):")
    print(f"    Shot Volume:    {variable_limits['vol'][0]:.2f} - {variable_limits['vol'][1]:.2f} kL")
    print(f"    Acid Strength:  {variable_limits['strength'][0]:.4f} - {variable_limits['strength'][1]:.4f} t/kL")
    print(f"    Shot Temp:      {variable_limits['temp'][0]:.1f} - {variable_limits['temp'][1]:.1f} DEGC")
    print(f"    Days Offline:   {variable_limits['days_off'][0]:.0f} - {variable_limits['days_off'][1]:.0f} days  (optimised)")
    print(f"    Days Online:    {variable_limits['days_on'][0]:.0f} - {variable_limits['days_on'][1]:.0f} days  (optimised)")

    print("\nPlant Value Used vs Data Range (min / value input / max):")
    flow_min, flow_max = _minmax(hf_unit["_flow"])
    solids_min, solids_max = _minmax(hf_unit["plant_avg_liquor_solids_g_l"])
    temp_min, temp_max = _minmax(hf_unit["outlet_temp_c"])
    maxht_min, maxht_max = _minmax(hf_unit["plant_avg_maxht_dose"])
    silica_min, silica_max = _minmax(hf_unit["plant_avg_liquor_silica_to_caustic_ratio"])
    vol_min, vol_max = _minmax(asf_unit["shot_volume_kl"])
    strength_min, strength_max = _minmax(asf_unit["start_strength_t_per_kl"])
    shot_temp_min, shot_temp_max = _minmax(asf_unit["mean_acid_shot_temp_c"])
    vol_avg = _mean(asf_unit["shot_volume_kl"])
    strength_avg = _mean(asf_unit["start_strength_t_per_kl"])
    shot_temp_avg = _mean(asf_unit["mean_acid_shot_temp_c"])

    print(f"    Flow rate (kL/h):       {flow_min:.2f} / {plant_context['avg_flow']:.2f} / {flow_max:.2f}")
    print(f"    Liquor Solids (g/L):    {solids_min:.3f} / {plant_context['avg_solids']:.3f} / {solids_max:.3f}")
    print(f"    Outlet Temp (DEGC):     {temp_min:.3f} / {plant_context['start_temp']:.3f} / {temp_max:.3f}")
    print(f"    MaxHT Dose (g/L):       {maxht_min:.1f} / {plant_context['maxht_dose']:.1f} / {maxht_max:.1f}")
    print(f"    Silica:Caustic (g/g):   {silica_min:.2f} / {plant_context['silica_ratio']:.2f} / {silica_max:.2f}")
    print(f"    Shot Volume (kL):       {vol_min:.2f} / {vol_avg:.2f} / {vol_max:.2f}")
    print(f"    Acid Strength (t/kL):   {strength_min:.4f} / {strength_avg:.4f} / {strength_max:.4f}")
    print(f"    Shot Temp (DEGC):       {shot_temp_min:.1f} / {shot_temp_avg:.1f} / {shot_temp_max:.1f}")

    # Actual cycle stats from raw data
    time_col = "time" if "time" in hf_unit.columns else "date"
    sorted_dates = pd.to_datetime(hf_unit[time_col]).sort_values().reset_index(drop=True)
    run_id = (sorted_dates.diff().dt.days.fillna(1) > 1).cumsum()
    run_lengths = run_id.groupby(run_id).size()
    actual_mean_online = run_lengths.mean()
    actual_total_online = len(sorted_dates)
    actual_total_flow = float((hf_unit["_flow"] * 24).sum())

    if hf_unit_all_states is not None:
        time_col_all = "time" if "time" in hf_unit_all_states.columns else "date"
        all_dates = pd.to_datetime(hf_unit_all_states[time_col_all]).sort_values().reset_index(drop=True)
        all_states = hf_unit_all_states.set_index(
            pd.to_datetime(hf_unit_all_states[time_col_all])
        )["heater_regime_state"].reindex(all_dates.values)
        offline_mask = all_states != "on"
        off_run_id = (offline_mask != offline_mask.shift()).cumsum()[offline_mask]
        off_run_lengths = off_run_id.groupby(off_run_id).size()
        actual_mean_offline = off_run_lengths.mean() if not off_run_lengths.empty else float("nan")
        offline_label = "days"
    else:
        actual_mean_offline = float("nan")
        offline_label = "days (unavailable — pass hf_unit_all_states)"

    print(f"\nActual Data Summary (for comparison):")
    print(f"    Mean days online (per run): {actual_mean_online:.1f} days")
    print(f"    Mean days offline (per run):{actual_mean_offline:.1f} {offline_label}")
    print(f"    Total online days:          {actual_total_online} days")
    print(f"    Total flow (online only):   {actual_total_flow:,.0f} kL")

# main

if __name__ == "__main__":

    # Information
    HEATER_UNIT = "16A"
    IS_ONLINE = "on"
    DAYS_PER_YEAR = 365
    OPTIMISATION_TYPE= "Annual Average HTC Joint Optimisation"
    OPTIMISATION_ID= "linear"

    # Site Data
    try:
        import alumina_optimisation.data_structs as site_data
        site_data.load_global_data_structs()
    except ImportError as e:
        print(f"CRITICAL: Could not find 'src/alumina_optimisation'. Ensure path is correct. {e}")
        sys.exit(1)

    # Process Heater Data - including flow approximation
    raw_hf = site_data.HEATER_FRAME_DF
    hf_unit_full = raw_hf[raw_hf["heater_id"] == HEATER_UNIT].copy()
    hf_unit = hf_unit_full[hf_unit_full["heater_regime_state"] == IS_ONLINE].copy()
    hf_unit["_flow"] = (hf_unit["plant_u2_east_pump_flow_kl_hr"] + hf_unit["plant_u2_west_pump_flow_kl_hr"])/2
    
    # Process Shot Data & Calculate 'Days Between' (calc_days_between)
    asf_unit = site_data.ACID_SHOT_DF.copy()
    asf_unit = asf_unit.sort_values("shot_start_time")
    asf_unit["shot_start_time"] = pd.to_datetime(asf_unit["shot_start_time"])
    asf_unit["calc_days_between"] = asf_unit["shot_start_time"].diff().dt.total_seconds() / 86_400.0

    # Define fixed and bounds
    hf_unit["time"] = pd.to_datetime(hf_unit["time"])
    hf_unit_full["time"] = pd.to_datetime(hf_unit_full["time"])
    hf_2025 = hf_unit[hf_unit["time"] >= "2025-01-01"]
    hf_2025_all_states = hf_unit_full[hf_unit_full["time"] >= "2025-01-01"]

    # Raw 16A data for actual HTC overlay
    df_16a = _load_16a_raw()

    asf_2025 = asf_unit[asf_unit["shot_start_time"] >= "2025-01-01"]

    plant_averages = {
        "avg_flow": _mean(hf_2025["_flow"]),
        "avg_solids": _mean(hf_2025["plant_avg_liquor_solids_g_l"]),
        "start_temp": _mean(hf_2025["outlet_temp_c"]),
        "maxht_dose": _mean(hf_2025["plant_avg_maxht_dose"]),
        "silica_ratio": _mean(hf_2025["plant_avg_liquor_silica_to_caustic_ratio"]),
    }

    SCHEDULING_LIMITS = {
    "days_online": (7, 20),
    "days_offline": (14, 60),
    "annual_flow_kl": (1300 * 8760 * 0.25, 1730 * 8760 * 0.25),
    }

    variable_limits = {
        "vol":      _pct_range(asf_2025["shot_volume_kl"]),
        "strength": _pct_range(asf_2025["start_strength_t_per_kl"]),
        "temp":     _pct_range(asf_2025["mean_acid_shot_temp_c"]),
        "days_off": SCHEDULING_LIMITS["days_offline"],
        "days_on":  SCHEDULING_LIMITS["days_online"],
    }

    # Execute Optimisation
    print(f"\n--- Optimising Strategy for {HEATER_UNIT} ---")
    opt_strategy = optimise_htc(variable_limits, plant_averages, SCHEDULING_LIMITS, DAYS_PER_YEAR)

    # Results
    if opt_strategy["success"]:
        print_results(opt_strategy, variable_limits, plant_averages, SCHEDULING_LIMITS, df_actual=df_16a)
        print_plant_ranges(variable_limits, plant_averages, hf_2025, asf_2025, hf_unit_all_states=hf_2025_all_states)
        plot_year_htc(opt_strategy, HEATER_UNIT, df_raw=df_16a, optimisation_type=OPTIMISATION_TYPE, optimisation_id=OPTIMISATION_ID)
    else:
        print("Optimisation failed to converge. Please review your variable bounds.")
        print("\n--- Convergence Diagnostic ---")
        #print_plant_ranges(variable_limits, plant_averages, hf_2025, asf_2025)