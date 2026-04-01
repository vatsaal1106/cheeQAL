"""
Heater Performance Optimiser (Nonlinear Mechanistic Cycle Model - v5)
Optimises acid shot schedules using nonlinear mechanistic equations from
restart_mechanistic_nonlinear_v5.

Key Logic:
    - Start HTC:     Predicted by start_model from shot parameters and plant context.
                     Transform: log1p_pos  =>  y = exp(y_t) - 1
    - Max HTC:       Predicted by max_htc_model from shot parameters and plant context.
                     Transform: log1p_pos  =>  y = exp(y_t) - 1
    - Decay Rate:    Predicted average daily HTC change (W/m^2K/day) by avg_slope_model.
                     Transform: signed_log1p  =>  y = sign(y_t) * (exp(|y_t|) - 1)
                     Forced decay-only (<= 0).
    - Days Online:   A direct decision variable, bounded by scheduling limits.
    - Objective:     annual_avg_htc = avg_htc_online * days_on / (days_on + days_off)
                     where avg_htc_online = max_htc + avg_slope_rate * days_on / 2
    - All cycles assumed identical; no day-by-day simulation required.
    - days_off used as proxy for days_since_last_acid_shot in start_model and max_htc_model.
    - days_on  used as proxy for days_since_last_acid_shot in avg_slope_model.

Model source: dataanalysis/nonlinear_model_development/restart_mechanistic_nonlinear_v5/
  - start_model_equation.txt     (R^2 = 0.535 on 16A train)
  - max_htc_model_equation.txt   (R^2 = 0.942 on 16A train)
  - avg_slope_model_equation.txt (R^2 = 0.750 on 16A train, target = avg_decay_slope_target)
"""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# --- PATH SETUP ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

PLOT_DIR = PROJECT_ROOT / "optimisation" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# 16A affine calibration from the trained v5 bundle.
CALIBRATION_16A = {
    "start_model": {"a0": -145.6837646396598, "a1": 1.134588149567684},
    "max_htc_model": {"a0": -24.647865309846317, "a1": 1.019784170692662},
    "avg_slope_model": {"a0": -3.67231829081863, "a1": 1.0098861636532355},
}

# --- HARDCODED COEFFICIENTS (from restart_mechanistic_nonlinear_v5 equation files) ---

# start_model: predicts actual_start_value (HTC at the start of the online period)
# Transform: log1p_pos  =>  y = exp(y_t) - 1
# Basis terms:
#   temp_k                   = outlet_temp_start_value + 273.15
#   flow                     = combined_pump_flow_per_train
#   solids                   = plant_avg_liquor_solids_g_l
#   acid_strength            = acid_shot_concentration_t_per_kl * shot_volume_kl
#   acid_temp                = mean_acid_shot_temp_c_lookback
#   exp_days                 = exp(-days_since_last_acid_shot / 30)  [proxy: days_off]
#   log_days                 = log1p(days_since_last_acid_shot)       [proxy: days_off]
#   flow_x_solids            = flow * solids
#   acid_strength_x_exp_days = acid_strength * exp_days
START_COEFFS: dict[str, float] = {
    "const":                     3.5107146510,
    "temp_k":                    0.0077730645,
    "flow":                      0.0000023515,
    "solids":                    0.0001320677,
    "acid_strength":            -0.0005630874,
    "acid_temp":                 0.0060928095,
    "exp_days":                 -0.0000266903,
    "log_days":                  0.0004419077,
    "flow_x_solids":             0.0000001227,
    "acid_strength_x_exp_days":  0.0003935926,
}

# max_htc_model: predicts htc_max_value (peak HTC during the online period)
# Transform: log1p_pos  =>  y = exp(y_t) - 1
# Basis terms:
#   flow          = combined_pump_flow_per_train
#   solids        = plant_avg_liquor_solids_g_l
#   acid_strength = acid_shot_concentration_t_per_kl * shot_volume_kl
#   dose          = maxht_dose
#   exp_days      = exp(-days_since_last_acid_shot / 30)  [proxy: days_off]
MAX_HTC_COEFFS: dict[str, float] = {
    "const":          8.2284795965,
    "flow":           0.0004583362,
    "solids":        -0.0002824579,
    "acid_strength": -0.0004150240,
    "dose":          -0.2427869155,
    "exp_days":       2.9029611261,
}

# avg_slope_model: predicts avg_decay_slope_target (W/m^2K/day, always <= 0, decay-only)
# Transform: signed_log1p  =>  y = sign(y_t) * (exp(|y_t|) - 1)
# Basis terms:
#   dose          = maxht_dose
#   log_dose      = log1p(dose)
#   flow          = combined_pump_flow_per_train
#   solids        = plant_avg_liquor_solids_g_l
#   silica_ratio  = plant_avg_liquor_to_silica_ratio
#   log_days      = mean(log1p(d)) over d = 1..elapsed_days
#   exp_days      = mean(exp(-d / 30)) over d = 1..elapsed_days
#   shot_dur      = mean_shot_duration_h_lookback
#   dose_x_silica = dose * silica_ratio
#   flow_x_solids = flow * solids
AVG_SLOPE_COEFFS: dict[str, float] = {
    "const":         10.5240287417,
    "dose":           0.0260656665,
    "log_dose":       0.0016425994,
    "flow":          -0.0265672357,
    "solids":        -0.0132203469,
    "silica_ratio":   0.0019605058,
    "log_days":      -0.0051992414,
    "exp_days":       0.0014074606,
    "shot_dur":       0.0176216781,
    "dose_x_silica":  0.1202113513,
    "flow_x_solids":  0.0000125018,
}

# y_t clipping bounds: 1st–99th percentile of transformed training targets on 16A.
# Matches MechanisticEquationModel.predict() clipping in run_mechanistic_nonlinear_v5.py.
START_Y_T_CLIP:     tuple[float, float] = (6.7971, 7.2660)
MAX_HTC_Y_T_CLIP:   tuple[float, float] = (6.8073, 7.3463)
AVG_SLOPE_Y_T_CLIP: tuple[float, float] = (-3.7684, 3.0381)
DECAY_ELAPSED_DAYS_RANGE: tuple[float, float] = (12.0, 27.0)
DECAY_FLOW_FLOOR: float = 100.0
DECAY_FLOW_FALLBACK: float = 682.3280352707658
DECAY_SOLIDS_CAP: float = 458.95

# --- HELPERS ---

def _mean(series: pd.Series) -> float:
    clean = series.dropna()
    return float(clean.mean()) if not clean.empty else 0.0

def _minmax(series: pd.Series) -> tuple[float, float]:
    clean = series.dropna()
    return (float(clean.min()), float(clean.max())) if not clean.empty else (0.0, 0.0)

def _pct_range(series: pd.Series, lo: float = 10, hi: float = 90) -> tuple[float, float]:
    clean = series.dropna()
    if clean.empty:
        return (0.0, 0.0)
    return (float(np.percentile(clean, lo)), float(np.percentile(clean, hi)))


def _mean_profile_over_run(days: float, fn) -> float:
    n_days = max(1, int(round(days)))
    run_days = np.arange(1, n_days + 1, dtype=float)
    return float(np.mean(fn(run_days)))

# --- MODELLING ---

def _inverse_transform(y_t: float, transform: str) -> float:
    if transform == "log1p_pos":
        return math.exp(y_t) - 1.0
    if transform == "signed_log1p":
        return math.copysign(math.exp(abs(y_t)) - 1.0, y_t)
    return y_t


def _apply_affine_calibration(value: float, calibration: dict[str, float]) -> float:
    return calibration["a0"] + calibration["a1"] * value


def run_nonlinear_model(
    coefficients: dict, inputs: dict, transform: str,
    y_t_clip: tuple[float, float] | None = None,
) -> float:
    """Evaluates transformed linear regression: y = inverse_transform(clip(const + sum(coeff * input))).
    y_t_clip applies the same 1st-99th pct clamp used in MechanisticEquationModel.predict()."""
    y_t = coefficients.get("const", 0.0)
    for name, coeff in coefficients.items():
        if name == "const":
            continue
        if name not in inputs:
            warnings.warn(f"Missing model input: '{name}'. Using 0.0.")
        y_t += coeff * inputs.get(name, 0.0)
    if y_t_clip is not None:
        y_t = max(y_t_clip[0], min(y_t_clip[1], y_t))
    return _inverse_transform(y_t, transform)


def get_starting_htc(
    plant_context: dict, shot_vol: float, acid_conc: float, shot_temp: float,
    days_off: float, verbose: bool = False
) -> float:
    """Predicts HTC at start of online period (start_model). days_off is proxy for days_since_last_acid_shot."""
    days_off_clip = max(0.0, days_off)
    exp_days      = math.exp(-days_off_clip / 30.0)
    acid_strength = acid_conc * shot_vol

    inputs = {
        "temp_k":                    plant_context["start_temp"] + 273.15,
        "flow":                      plant_context["avg_flow"],
        "solids":                    plant_context["avg_solids"],
        "acid_strength":             acid_strength,
        "acid_temp":                 shot_temp,
        "exp_days":                  exp_days,
        "log_days":                  math.log1p(days_off_clip),
        "flow_x_solids":             plant_context["avg_flow"] * plant_context["avg_solids"],
        "acid_strength_x_exp_days":  acid_strength * exp_days,
    }
    base_result = run_nonlinear_model(START_COEFFS, inputs, "log1p_pos", y_t_clip=START_Y_T_CLIP)
    result = max(0.0, _apply_affine_calibration(base_result, CALIBRATION_16A["start_model"]))

    if verbose:
        y_t = START_COEFFS["const"] + sum(START_COEFFS.get(k, 0.0) * v for k, v in inputs.items())
        print()
        print(f"  [START MODEL] Base: {base_result:.4f} W/m^2K  |  Calibrated: {result:.4f} W/m^2K")
        print(f"    y_t = {y_t:.6f}  =>  exp(y_t)-1 = {base_result:.4f}")
        for k, v in inputs.items():
            coeff = START_COEFFS.get(k, 0.0)
            print(f"    {k:<40} value={v:.4f}  coeff={coeff:.10f}  contribution={coeff * v:.6f}")
        print(f"    {'const':<40} coeff={START_COEFFS['const']:.10f}  contribution={START_COEFFS['const']:.4f}")

    return result


def get_max_htc(
    plant_context: dict, shot_vol: float, acid_conc: float,
    start_htc: float, days_off: float, verbose: bool = False
) -> float:
    """Predicts peak HTC after acid shot (max_htc_model). days_off is proxy for days_since_last_acid_shot."""
    days_off_clip = max(0.0, days_off)
    exp_days      = math.exp(-days_off_clip / 30.0)
    acid_strength = acid_conc * shot_vol

    inputs = {
        "flow":          plant_context["avg_flow"],
        "solids":        plant_context["avg_solids"],
        "acid_strength": acid_strength,
        "dose":          plant_context["maxht_dose"],
        "exp_days":      exp_days,
    }
    base_result = run_nonlinear_model(MAX_HTC_COEFFS, inputs, "log1p_pos", y_t_clip=MAX_HTC_Y_T_CLIP)
    calibrated_result = max(0.0, _apply_affine_calibration(base_result, CALIBRATION_16A["max_htc_model"]))
    result = max(start_htc, calibrated_result)

    if verbose:
        y_t = MAX_HTC_COEFFS["const"] + sum(MAX_HTC_COEFFS.get(k, 0.0) * v for k, v in inputs.items())
        print()
        print(f"  [MAX HTC MODEL] Base: {base_result:.4f} W/m^2K  |  Calibrated/floored: {result:.4f} W/m^2K")
        print(f"    y_t = {y_t:.6f}  =>  exp(y_t)-1 = {base_result:.4f}")
        for k, v in inputs.items():
            coeff = MAX_HTC_COEFFS.get(k, 0.0)
            print(f"    {k:<40} value={v:.4f}  coeff={coeff:.10f}  contribution={coeff * v:.6f}")
        print(f"    {'const':<40} coeff={MAX_HTC_COEFFS['const']:.10f}  contribution={MAX_HTC_COEFFS['const']:.4f}")

    return result


def get_avg_decay_rate(
    plant_context: dict, days_on: float, shot_duration_hours: float,
    verbose: bool = False
) -> float:
    """Predicts average daily HTC decay (W/m^2K/day, always <= 0).
    The decay model is trained on regime-average decay using annual/run-average
    process values and run-averaged day exposure across the 16A regime window."""
    days_on_clip = float(np.clip(max(0.0, days_on), *DECAY_ELAPSED_DAYS_RANGE))
    dose         = plant_context["maxht_dose"]
    flow_raw     = plant_context["avg_flow"]
    solids_raw   = plant_context["avg_solids"]
    silica       = plant_context["silica_ratio"]
    flow         = flow_raw if flow_raw >= DECAY_FLOW_FLOOR else DECAY_FLOW_FALLBACK
    solids       = min(solids_raw, DECAY_SOLIDS_CAP)

    inputs = {
        "dose":          dose,
        "log_dose":      math.log1p(max(0.0, dose)),
        "flow":          flow,
        "solids":        solids,
        "silica_ratio":  silica,
        "log_days":      _mean_profile_over_run(days_on_clip, np.log1p),
        "exp_days":      _mean_profile_over_run(days_on_clip, lambda d: np.exp(-d / 30.0)),
        "shot_dur":      shot_duration_hours,
        "dose_x_silica": dose * silica,
        "flow_x_solids": flow * solids,
    }

    y_t = AVG_SLOPE_COEFFS["const"] + sum(
        AVG_SLOPE_COEFFS.get(k, 0.0) * v for k, v in inputs.items()
    )
    y_t = max(AVG_SLOPE_Y_T_CLIP[0], y_t)

    # Decay-only mechanistic rule:
    # - If y_t <= 0, use signed-log inverse (negative decay)
    # - If y_t > 0, interpret as out-of-domain for decay and map to -y_t
    #   (keeps non-zero decay instead of flattening at 0)
    if y_t > 0:
        base_result = -y_t
    else:
        base_result = _inverse_transform(y_t, "signed_log1p")
    result = min(0.0, _apply_affine_calibration(base_result, CALIBRATION_16A["avg_slope_model"]))

    if verbose:
        print()
        print(f"  [AVG SLOPE MODEL] Base: {base_result:.4f} W/m^2K/day  |  Calibrated: {result:.4f} W/m^2K/day")
        if y_t > 0:
            print(f"    y_t = {y_t:.6f}  =>  out-of-domain mapped to decay = {-y_t:.4f}")
        else:
            print(f"    y_t = {y_t:.6f}  =>  sign(y_t)*(exp(|y_t|)-1) = {base_result:.4f}")
        for k, v in inputs.items():
            coeff = AVG_SLOPE_COEFFS.get(k, 0.0)
            print(f"    {k:<40} value={v:.4f}  coeff={coeff:.10f}  contribution={coeff * v:.6f}")
        print(f"    {'const':<40} coeff={AVG_SLOPE_COEFFS['const']:.10f}  contribution={AVG_SLOPE_COEFFS['const']:.4f}")

    return result


# --- OBJECTIVE FUNCTION & OPTIMISATION ---

def htc_cycle(
    plant_context: dict, shot_vol: float, acid_strength: float, shot_temp: float,
    shot_duration: float, days_off: float, days_on: float,
    scheduling_limits: dict, days_per_year: int = 365, verbose: bool = False
) -> dict:
    """Computes annual HTC profile. start_htc = start_model(..., days_off); max_htc = max_htc_model(..., days_off);
    avg_htc_online = max(0, max_htc + avg_slope_rate * days_on/2); annual_avg_htc = avg_htc_online * days_on/(days_on + days_off).
    """
    off_period   = float(np.clip(days_off, scheduling_limits["days_offline"][0], scheduling_limits["days_offline"][1]))
    on_period    = float(np.clip(days_on,  scheduling_limits["days_online"][0],  scheduling_limits["days_online"][1]))
    cycle_length = on_period + off_period

    start_htc  = get_starting_htc(plant_context, shot_vol, acid_strength, shot_temp, off_period, verbose=verbose)
    max_htc    = get_max_htc(plant_context, shot_vol, acid_strength, start_htc, off_period, verbose=verbose)
    avg_slope  = get_avg_decay_rate(plant_context, on_period, shot_duration, verbose=verbose)

    final_htc      = max(0.0, max_htc + avg_slope * on_period)
    avg_htc_online = max(0.0, max_htc + avg_slope * on_period / 2.0)
    annual_avg_htc = avg_htc_online * on_period / cycle_length

    online_fraction   = on_period / cycle_length
    annual_throughput = plant_context["avg_flow"] * 24.0 * online_fraction * days_per_year
    online_hours      = online_fraction * days_per_year * 24

    # Build year profile for plotting
    on_plot   = max(1, round(on_period))
    off_plot  = max(1, round(off_period))
    cycle_len = on_plot + off_plot
    t         = np.arange(1, on_plot + 1)

    cycle_htc         = np.concatenate([np.maximum(max_htc + avg_slope * t, 0.0), np.zeros(off_plot)])
    cycle_online_flag = np.concatenate([np.ones(on_plot, dtype=bool), np.zeros(off_plot, dtype=bool)])
    cycle_day_in      = np.concatenate([np.arange(1, on_plot + 1), np.zeros(off_plot, dtype=int)])

    repeats   = int(np.ceil(days_per_year / cycle_len))
    n_days    = days_per_year
    day_arr   = np.arange(1, n_days + 1)
    cycle_arr = ((day_arr - 1) // cycle_len) + 1

    data = pd.DataFrame({
        "day":          day_arr,
        "htc":          np.tile(cycle_htc, repeats)[:n_days],
        "online":       np.tile(cycle_online_flag, repeats)[:n_days],
        "cycle":        cycle_arr,
        "day_in_cycle": np.tile(cycle_day_in, repeats)[:n_days],
    })

    return {
        "data":                  data,
        "shot_vol":              shot_vol,
        "acid_strength":         acid_strength,
        "shot_temp":             shot_temp,
        "shot_duration":         shot_duration,
        "start_htc":             start_htc,
        "max_htc":               max_htc,
        "final_htc":             final_htc,
        "avg_slope_rate":        avg_slope,
        "annual_avg_htc":        annual_avg_htc,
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
    labels      = ["vol", "strength", "temp", "duration", "days_off", "days_on"]
    bounds_list = [bounds[l] for l in labels]
    x0          = [np.mean(b) for b in bounds_list]

    def objective(x):
        shot_vol, acid_strength, shot_temp, shot_duration, days_off, days_on = x
        return -htc_cycle(
            plant_context, shot_vol, acid_strength, shot_temp, shot_duration, days_off, days_on,
            scheduling_limits, days_per_year
        )["annual_avg_htc"]

    def flow_bounds_constraint(x):
        shot_vol, acid_strength, shot_temp, shot_duration, days_off, days_on = x
        throughput = htc_cycle(
            plant_context, shot_vol, acid_strength, shot_temp, shot_duration, days_off, days_on,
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

    shot_vol, acid_strength, shot_temp, shot_duration, days_off, days_on = result.x
    final = htc_cycle(
        plant_context, shot_vol, acid_strength, shot_temp, shot_duration, days_off, days_on,
        scheduling_limits, days_per_year, verbose=True
    )
    return {**final, "success": result.success}


# --- VISUALISATION & REPORTING ---

def plot_htc_over_year(res: dict, unit_id: str):
    """Generates and saves a matplotlib plot of the annual HTC profile."""
    df        = res["data"]
    htc_floor = res["final_htc"]
    online_df = df[df["online"]].copy()

    fig, ax = plt.subplots(figsize=(15, 6))
    ax.set_facecolor("white")
    ax.grid(axis="y", color="lightgrey", linewidth=0.5)

    for _, grp in df.groupby("cycle"):
        off = grp[~grp["online"]]
        if len(off):
            ax.axvspan(off["day"].iloc[0], off["day"].iloc[-1], alpha=0.12, color="gray")

    ax.plot(df["day"], df["htc"], lw=1.5, color="steelblue", label="HTC", alpha=0.9)
    ax.axhline(htc_floor, color="tomato", ls="--", lw=1.5,
               label=f"HTC floor ({htc_floor:.0f} W/m^2K) [Final]")

    startups = online_df[online_df["day_in_cycle"] == 1]
    ax.scatter(startups["day"], startups["htc"],
               s=50, zorder=5, color="green", label="Startup (max HTC)")

    last_online = (
        online_df
        .groupby("cycle")
        .apply(lambda g: g.loc[g["day_in_cycle"].idxmax()])
        .reset_index(drop=True)
    )
    ax.scatter(last_online["day"], last_online["htc"],
               s=50, zorder=5, color="red", label="Shutdown")

    ax.set_ylabel("HTC (W/m^2K)")
    ax.set_title(
        f"Annual HTC  |  {round(res['days_on'])}d on / {round(res['days_off'])}d off  "
        f"|  {res['n_cycles']} cycles  |  {res['online_days']} online days"
    )
    ax.legend(loc="lower right", fontsize=9)
    ax.text(0.01, 0.05, "Grey = offline\n(assumed acid shot)", transform=ax.transAxes,
            fontsize=9, color="gray", va="bottom")
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, 365)

    fig.tight_layout()
    save_path = PLOT_DIR / f"htc_annual_profile_nonlinear_{unit_id}.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Plot saved to: {save_path}")


def print_optimisation_results(
    res: dict, variable_limits: dict, scheduling_limits: dict
):
    """Prints a structured summary of the optimised strategy."""
    print(f"\nOutputs:")
    print(f"    Shot Volume:        {res['shot_vol']:.2f} kL")
    print(f"    Target range:       {variable_limits['vol'][0]:.2f} - {variable_limits['vol'][1]:.2f} kL")
    print(f"    Acid Strength:      {res['acid_strength']:.4f} t/kL")
    print(f"    Target range:       {variable_limits['strength'][0]:.4f} - {variable_limits['strength'][1]:.4f} t/kL")
    print(f"    Shot Temp:          {res['shot_temp']:.1f} DEGC")
    print(f"    Target range:       {variable_limits['temp'][0]:.1f} - {variable_limits['temp'][1]:.1f} DEGC")
    print(f"    Shot Duration:      {res['shot_duration']:.1f} h")
    print(f"    Target range:       {variable_limits['duration'][0]:.1f} - {variable_limits['duration'][1]:.1f} h")
    print(f"    Days Offline:       {res['days_off']:.2f} days  (optimised)")
    print(f"    Target range:       {variable_limits['days_off'][0]:.0f} - {variable_limits['days_off'][1]:.0f} days")
    print(f"    Days Online:        {res['days_on']:.2f} days  (optimised)")
    print(f"    Target range:       {variable_limits['days_on'][0]:.0f} - {variable_limits['days_on'][1]:.0f} days")

    print(f"\nHTC Outputs:")
    print(f"    Start HTC (online period start):  {res['start_htc']:.1f}  W/m^2K")
    print(f"    Max HTC (post-shot peak):         {res['max_htc']:.1f}  W/m^2K")
    print(f"    Avg decay rate:                   {res['avg_slope_rate']:.3f}  W/m^2K/day")
    print(f"    Total run decay:                  {abs(res['avg_slope_rate']) * res['days_on']:.1f}  W/m^2K")
    print(f"    Final HTC (end of run):           {res['final_htc']:.1f}  W/m^2K")
    print(f"    Annual avg HTC (full year):       {res['annual_avg_htc']:.1f}  W/m^2K")
    print(f"    Annual avg HTC (online only):     {res['annual_avg_htc_online']:.1f}  W/m^2K")

    print(f"\nFlow Metrics:")
    print(f"    Online hours:   {res['online_hours']}  hours/year")
    print(f"    Processed:      {res['total_throughput']:,.0f}  kL/year")
    print(f"    Min target:     >= {scheduling_limits['annual_flow_kl'][0]:,.0f}  kL/year")
    print(f"    Max target:     <= {scheduling_limits['annual_flow_kl'][1]:,.0f}  kL/year")


def print_plant_ranges(
    variable_limits: dict, plant_context: dict,
    hf_unit: pd.DataFrame, asf_unit: pd.DataFrame
):
    """Prints optimiser variable bounds and plant data ranges for diagnostics."""
    print("\nOptimiser Variable Bounds (constraints used):")
    print(f"    Shot Volume:    {variable_limits['vol'][0]:.2f} - {variable_limits['vol'][1]:.2f} kL")
    print(f"    Acid Strength:  {variable_limits['strength'][0]:.4f} - {variable_limits['strength'][1]:.4f} t/kL")
    print(f"    Shot Temp:      {variable_limits['temp'][0]:.1f} - {variable_limits['temp'][1]:.1f} DEGC")
    print(f"    Shot Duration:  {variable_limits['duration'][0]:.1f} - {variable_limits['duration'][1]:.1f} h")
    print(f"    Days Offline:   {variable_limits['days_off'][0]:.0f} - {variable_limits['days_off'][1]:.0f} days  (optimised)")
    print(f"    Days Online:    {variable_limits['days_on'][0]:.0f} - {variable_limits['days_on'][1]:.0f} days  (optimised)")

    print("\nPlant Value Used vs Data Range (min / value input / max):")
    flow_min, flow_max           = _minmax(hf_unit["_flow"])
    solids_min, solids_max       = _minmax(hf_unit["plant_avg_liquor_solids_g_l"])
    temp_min, temp_max           = _minmax(hf_unit["outlet_temp_c"])
    maxht_min, maxht_max         = _minmax(hf_unit["plant_avg_maxht_dose"])
    silica_min, silica_max       = _minmax(hf_unit["plant_avg_liquor_silica_to_caustic_ratio"])
    vol_min, vol_max             = _minmax(asf_unit["shot_volume_kl"])
    strength_min, strength_max   = _minmax(asf_unit["start_strength_t_per_kl"])
    shot_temp_min, shot_temp_max = _minmax(asf_unit["mean_acid_shot_temp_c"])
    duration_min, duration_max   = _minmax(asf_unit["shot_duration_h"])
    vol_avg       = _mean(asf_unit["shot_volume_kl"])
    strength_avg  = _mean(asf_unit["start_strength_t_per_kl"])
    shot_temp_avg = _mean(asf_unit["mean_acid_shot_temp_c"])
    duration_avg  = _mean(asf_unit["shot_duration_h"])

    print(f"    Flow rate (kL/h):       {flow_min:.2f} / {plant_context['avg_flow']:.2f} / {flow_max:.2f}")
    print(f"    Liquor Solids (g/L):    {solids_min:.3f} / {plant_context['avg_solids']:.3f} / {solids_max:.3f}")
    print(f"    Outlet Temp (DEGC):     {temp_min:.3f} / {plant_context['start_temp']:.3f} / {temp_max:.3f}")
    print(f"    MaxHT Dose (g/L):       {maxht_min:.1f} / {plant_context['maxht_dose']:.1f} / {maxht_max:.1f}")
    print(f"    Silica:Caustic (g/g):   {silica_min:.2f} / {plant_context['silica_ratio']:.2f} / {silica_max:.2f}")
    print(f"    Shot Volume (kL):       {vol_min:.2f} / {vol_avg:.2f} / {vol_max:.2f}")
    print(f"    Acid Strength (t/kL):   {strength_min:.4f} / {strength_avg:.4f} / {strength_max:.4f}")
    print(f"    Shot Temp (DEGC):       {shot_temp_min:.1f} / {shot_temp_avg:.1f} / {shot_temp_max:.1f}")
    print(f"    Shot Duration (h):      {duration_min:.1f} / {duration_avg:.1f} / {duration_max:.1f}")


# --- MAIN EXECUTION ---

if __name__ == "__main__":

    # 1. Information
    HEATER_UNIT   = "16A"
    IS_ONLINE     = "on"
    DAYS_PER_YEAR = 365

    # 2. Site Data
    try:
        import alumina_optimisation.data_structs as site_data
        site_data.load_global_data_structs()
    except ImportError as e:
        print(f"CRITICAL: Could not find 'src/alumina_optimisation'. Ensure path is correct. {e}")
        sys.exit(1)

    # Process Heater Data
    raw_hf  = site_data.HEATER_FRAME_DF
    hf_unit = raw_hf[
        (raw_hf["heater_id"] == HEATER_UNIT) & (raw_hf["heater_regime_state"] == IS_ONLINE)
    ].copy()
    hf_unit["_flow"] = (
        hf_unit["plant_u2_east_pump_flow_kl_hr"] + hf_unit["plant_u2_west_pump_flow_kl_hr"]
    ) / 2

    # Process Shot Data
    asf_unit = site_data.ACID_SHOT_DF.copy()
    asf_unit = asf_unit.sort_values("shot_start_time")
    asf_unit["shot_start_time"]   = pd.to_datetime(asf_unit["shot_start_time"])
    asf_unit["calc_days_between"] = asf_unit["shot_start_time"].diff().dt.total_seconds() / 86_400.0

    # 3. Define fixed plant context and optimiser bounds
    hf_unit["time"] = pd.to_datetime(hf_unit["time"])
    hf_2025 = hf_unit[hf_unit["time"] >= "2025-01-01"]

    plant_averages = {
        "avg_flow":     _mean(hf_2025["_flow"]),
        "avg_solids":   _mean(hf_2025["plant_avg_liquor_solids_g_l"]),
        "start_temp":   _mean(hf_2025["outlet_temp_c"]),
        "maxht_dose":   _mean(hf_2025["plant_avg_maxht_dose"]),
        "silica_ratio": _mean(hf_2025["plant_avg_liquor_silica_to_caustic_ratio"]),
    }

    SCHEDULING_LIMITS = {
        "days_online":   (14, 30),
        "days_offline":  (5, 30),
        "annual_flow_kl": (
            plant_averages["avg_flow"] * 8760 * 0.5,
            plant_averages["avg_flow"] * 8760 * 2,
        ),
    }

    variable_limits = {
        "vol":      _pct_range(asf_unit["shot_volume_kl"]),
        "strength": _pct_range(asf_unit["start_strength_t_per_kl"]),
        "temp":     _pct_range(asf_unit["mean_acid_shot_temp_c"]),
        "duration": _pct_range(asf_unit["shot_duration_h"]),
        "days_off": SCHEDULING_LIMITS["days_offline"],
        "days_on":  SCHEDULING_LIMITS["days_online"],
    }

    # 4. Execute Optimisation
    print(f"\n--- Optimising Strategy for {HEATER_UNIT} (Nonlinear Mechanistic v5) ---")
    opt_strategy = optimise_htc(variable_limits, plant_averages, SCHEDULING_LIMITS, DAYS_PER_YEAR)

    # 5. Results
    if opt_strategy["success"]:
        print_optimisation_results(opt_strategy, variable_limits, SCHEDULING_LIMITS)
        print_plant_ranges(variable_limits, plant_averages, hf_2025, asf_unit)
        plot_htc_over_year(opt_strategy, HEATER_UNIT)
    else:
        print("Optimisation failed to converge. Please review your variable bounds.")
        print("\n--- Convergence Diagnostic ---")
        print_plant_ranges(variable_limits, plant_averages, hf_2025, asf_unit)
