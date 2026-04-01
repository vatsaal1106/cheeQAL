"""
Sensitivity analysis for annual average HTC.

Determines which input variable has the most influence on annual_avg_htc by
performing a one-at-a-time (OAT) sweep across the observed range of every
variable - decision variables, scheduling, plant conditions, and acid shot
conditions.

For each variable we record:
  - delta_htc  : htc(max) - htc(min) across its observed range
  - elasticity : (d_htc / htc_baseline) / (d_var / var_baseline)  - % HTC
                 change per % variable change, evaluated at baseline via
                 finite difference

Output
------
  - Console table ranked by |delta_htc|
  - Tornado chart  ->  plots/sensitivity_tornado_16A.png
  - Sweep curves   ->  plots/sensitivity_curves_16A.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# path setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

PLOT_DIR = PROJECT_ROOT / "optimisation" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# reuse core helpers from the joint optimiser
from linear_models_optimisation import (
    _mean, _minmax, _pct_range,
    htc_cycle,
    START_COEFFS, DECAY_COEFFS,
    MONTH_NAMES,
)

# constants
HEATER_UNIT    = "16A"
IS_ONLINE      = "on"
DAYS_PER_YEAR  = 365
N_SWEEP        = 200   # points per variable sweep

SCHEDULING_LIMITS = {
    "days_online":  (7, 20),
    "days_offline": (14, 60),
    "annual_flow_kl": (1300 * 8760 * 0.25, 1730 * 8760 * 0.25),
}


# calc

def _annual_htc(
    plant_context: dict, shot_params: dict,
    days_off: float, days_on: float,
) -> float:
    """Return annual_avg_htc, clipped to >=0."""
    res = htc_cycle(
        plant_context, shot_params, days_off, days_on,
        SCHEDULING_LIMITS, DAYS_PER_YEAR,
    )
    return float(res["annual_avg_htc"])


# sensitivity sweep

def run_sensitivity(
    baseline_plant: dict,
    baseline_shot: dict,
    baseline_days_off: float,
    baseline_days_on: float,
    variable_ranges: dict,
) -> pd.DataFrame:
    """OAT sensitivity: vary one variable at a time across its range.

    Parameters
    ----------
    baseline_plant    : dict with avg_flow, avg_solids, start_temp, maxht_dose,
                        silica_ratio
    baseline_shot     : dict with vol, strength, temp, duration
    baseline_days_off : float
    baseline_days_on  : float
    variable_ranges   : {var_label: (min, max, category, display_name)}

    Returns
    -------
    DataFrame with one row per variable, columns:
        variable, category, display_name,
        val_min, val_max, val_baseline,
        htc_at_min, htc_at_max,
        delta_htc,          # htc_at_max - htc_at_min  (signed)
        abs_delta_htc,
        elasticity          # % HTC / % var at baseline
    """
    baseline_htc = _annual_htc(
        baseline_plant, baseline_shot, baseline_days_off, baseline_days_on,
    )

    rows = []
    for var, (lo, hi, category, display_name) in variable_ranges.items():

        def _htc_for(val: float) -> float:
            pc  = dict(baseline_plant)
            sp  = dict(baseline_shot)
            doff = baseline_days_off
            don  = baseline_days_on

            if var == "avg_flow":      pc["avg_flow"]    = val
            elif var == "avg_solids":  pc["avg_solids"]  = val
            elif var == "start_temp":  pc["start_temp"]  = val
            elif var == "maxht_dose":  pc["maxht_dose"]  = val
            elif var == "silica_ratio":pc["silica_ratio"]= val
            elif var == "shot_vol":    sp["vol"]         = val
            elif var == "acid_strength":sp["strength"]   = val
            elif var == "shot_temp":   sp["temp"]        = val
            elif var == "days_off":    doff               = val
            elif var == "days_on":     don                = val
            else:
                raise ValueError(f"Unknown variable: {var}")

            return _annual_htc(pc, sp, doff, don)

        htc_lo = _htc_for(lo)
        htc_hi = _htc_for(hi)

        # local elasticity via finite difference at baseline
        if var == "avg_flow":      base_val = baseline_plant["avg_flow"]
        elif var == "avg_solids":  base_val = baseline_plant["avg_solids"]
        elif var == "start_temp":  base_val = baseline_plant["start_temp"]
        elif var == "maxht_dose":  base_val = baseline_plant["maxht_dose"]
        elif var == "silica_ratio":base_val = baseline_plant["silica_ratio"]
        elif var == "shot_vol":    base_val = baseline_shot["vol"]
        elif var == "acid_strength":base_val = baseline_shot["strength"]
        elif var == "shot_temp":   base_val = baseline_shot["temp"]
        elif var == "days_off":    base_val = baseline_days_off
        elif var == "days_on":     base_val = baseline_days_on

        h = max(abs(base_val) * 1e-4, 1e-6)
        dhtc_dvar = (_htc_for(base_val + h) - _htc_for(base_val - h)) / (2 * h)
        elasticity = (dhtc_dvar * base_val / baseline_htc) if baseline_htc != 0 else 0.0

        rows.append({
            "variable":      var,
            "category":      category,
            "display_name":  display_name,
            "val_min":       lo,
            "val_max":       hi,
            "val_baseline":  base_val,
            "htc_at_min":    htc_lo,
            "htc_at_max":    htc_hi,
            "delta_htc":     htc_hi - htc_lo,
            "abs_delta_htc": abs(htc_hi - htc_lo),
            "elasticity":    elasticity,
        })

    df = pd.DataFrame(rows).sort_values("abs_delta_htc", ascending=False)
    return df.reset_index(drop=True)


def sweep_curves(
    baseline_plant: dict,
    baseline_shot: dict,
    baseline_days_off: float,
    baseline_days_on: float,
    variable_ranges: dict,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {var: (x_values, htc_values)} sweeps for plotting."""
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for var, (lo, hi, *_) in variable_ranges.items():
        xs = np.linspace(lo, hi, N_SWEEP)
        htcs = []
        for val in xs:
            pc  = dict(baseline_plant)
            sp  = dict(baseline_shot)
            doff = baseline_days_off
            don  = baseline_days_on
            if var == "avg_flow":       pc["avg_flow"]     = val
            elif var == "avg_solids":   pc["avg_solids"]   = val
            elif var == "start_temp":   pc["start_temp"]   = val
            elif var == "maxht_dose":   pc["maxht_dose"]   = val
            elif var == "silica_ratio": pc["silica_ratio"] = val
            elif var == "shot_vol":     sp["vol"]          = val
            elif var == "acid_strength":sp["strength"]     = val
            elif var == "shot_temp":    sp["temp"]         = val
            elif var == "days_off":     doff               = val
            elif var == "days_on":      don                = val
            htcs.append(_annual_htc(pc, sp, doff, don))
        curves[var] = (xs, np.array(htcs))
    return curves


# plots

CATEGORY_COLOURS = {
    "Plant condition":  "#2196F3AB",
    "Acid shot":        "#4CAF50AB",
    "Scheduling":       "#575757AB",
}


def plot_tornado(df: pd.DataFrame, baseline_htc: float):
    """Horizontal bar chart sorted by absolute impact."""
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_facecolor("white")
    ax.grid(axis="x", color="lightgrey", linewidth=0.5, zorder=0)

    # sort ascending so most-impactful is at the top
    df_plot = df.sort_values("abs_delta_htc", ascending=True)
    y_pos   = np.arange(len(df_plot))
    colours = [CATEGORY_COLOURS[c] for c in df_plot["category"]]

    bars = ax.barh(
        y_pos, df_plot["delta_htc"],
        color=colours, edgecolor="white", height=0.65, zorder=3,
    )

    # label each bar with the absolute delta
    for bar, delta in zip(bars, df_plot["delta_htc"]):
        x_label = bar.get_width() + (1 if delta >= 0 else -1)
        ax.text(
            bar.get_x() + bar.get_width() + (3 if delta >= 0 else -3),
            bar.get_y() + bar.get_height() / 2,
            f"{delta:+.1f}",
            va="center", ha="left" if delta >= 0 else "right",
            fontsize=10,
        )

    ax.axvline(0, color="black", linewidth=1, zorder=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["display_name"], fontsize=12)
    ax.set_xlabel("Change in Annual Avg HTC  (W/m^2K)\n"
                  "when variable swept from min -> max of observed range, all others held at baseline", fontsize=12)
    ax.set_title(
        f"Sensitivity of Annual Average HTC - 16A\n"
        f"Baseline HTC = {baseline_htc:.1f} W/m^2K (model at average actual conditions)",
        fontsize=14,
    )

    legend_patches = [
        mpatches.Patch(color=c, label=cat)
        for cat, c in CATEGORY_COLOURS.items()
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=11)
    fig.tight_layout(pad=1.2)
    ax.margins(x=0.15)
    path = PLOT_DIR / "sensitivity_tornado_16A.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Tornado chart saved to: {path}")


def plot_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    variable_ranges: dict,
    baselines: dict,
    baseline_htc: float,
):
    """Grid of individual sensitivity curves."""
    n_vars = len(curves)
    ncols  = 3
    nrows  = int(np.ceil(n_vars / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes_flat = axes.flatten() if n_vars > 1 else [axes]

    for ax, (var, (xs, htcs)) in zip(axes_flat, curves.items()):
        lo, hi, category, display_name = variable_ranges[var]
        colour = CATEGORY_COLOURS[category]

        ax.plot(xs, htcs, color=colour, lw=2)
        ax.axhline(baseline_htc, color="gray", ls="--", lw=1, label=f"Baseline {baseline_htc:.1f}")
        ax.axvline(baselines[var], color="black", ls=":", lw=1, label=f"Baseline value")

        ax.set_title(display_name, fontsize=11)
        ax.set_xlabel(_units(var), fontsize=9)
        ax.set_ylabel("Annual avg HTC (W/m²K)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(color="lightgrey", linewidth=0.5)
        ax.set_facecolor("white")

    # hide spare axes
    for ax in axes_flat[n_vars:]:
        ax.set_visible(False)

    fig.suptitle("Annual Avg HTC Sensitivity Curves - 16A", fontsize=14, y=0.995)
    fig.tight_layout(pad=1.2)
    path = PLOT_DIR / "sensitivity_curves_16A.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"Sensitivity curves saved to: {path}")


def _units(var: str) -> str:
    return {
        "avg_flow":      "Flow rate (kL/h)",
        "avg_solids":    "Liquor solids (g/L)",
        "start_temp":    "Outlet temp (deg C)",
        "maxht_dose":    "MaxHT dose (g/L)",
        "silica_ratio":  "Silica:caustic ratio (g/g)",
        "shot_vol":      "Shot volume (kL)",
        "acid_strength": "Acid strength (t/kL)",
        "shot_temp":     "Shot temp (deg C)",
        "days_off":      "Days offline",
        "days_on":       "Days online",
    }.get(var, var)


# main

if __name__ == "__main__":

    # load site data
    try:
        import alumina_optimisation.data_structs as site_data
        site_data.load_global_data_structs()
    except ImportError as e:
        print(f"CRITICAL: Could not find 'src/alumina_optimisation'. {e}")
        sys.exit(1)

    raw_hf  = site_data.HEATER_FRAME_DF
    hf_unit = raw_hf[
        (raw_hf["heater_id"] == HEATER_UNIT) &
        (raw_hf["heater_regime_state"] == IS_ONLINE)
    ].copy()
    hf_unit["_flow"] = (
        hf_unit["plant_u2_east_pump_flow_kl_hr"] +
        hf_unit["plant_u2_west_pump_flow_kl_hr"]
    ) / 2
    hf_unit["time"] = pd.to_datetime(hf_unit["time"])
    hf_2025 = hf_unit[hf_unit["time"] >= "2025-01-01"]

    hf_unit_full = raw_hf[raw_hf["heater_id"] == HEATER_UNIT].copy()
    hf_unit_full["time"] = pd.to_datetime(hf_unit_full["time"])
    hf_2025_all_states = hf_unit_full[hf_unit_full["time"] >= "2025-01-01"]

    asf_unit = site_data.ACID_SHOT_DF.copy()
    asf_unit["shot_start_time"] = pd.to_datetime(asf_unit["shot_start_time"])
    asf_2025 = asf_unit[asf_unit["shot_start_time"] >= "2025-01-01"]

    # baseline values (2025 means, same as optimiser)
    baseline_plant = {
        "avg_flow":    _mean(hf_2025["_flow"]),
        "avg_solids":  _mean(hf_2025["plant_avg_liquor_solids_g_l"]),
        "start_temp":  _mean(hf_2025["outlet_temp_c"]),
        "maxht_dose":  _mean(hf_2025["plant_avg_maxht_dose"]),
        "silica_ratio":_mean(hf_2025["plant_avg_liquor_silica_to_caustic_ratio"]),
    }
    baseline_shot = {
        "vol":      _mean(asf_2025["shot_volume_kl"]),
        "strength": _mean(asf_2025["start_strength_t_per_kl"]),
        "temp":     _mean(asf_2025["mean_acid_shot_temp_c"]),
        "duration": _mean(asf_2025["shot_duration_h"]),
    }
    # actual 2025 average days online/offline from data
    sorted_dates = hf_2025["time"].sort_values().reset_index(drop=True)
    run_id = (sorted_dates.diff().dt.days.fillna(1) > 1).cumsum()
    baseline_days_on = float(run_id.groupby(run_id).size().mean())

    all_dates = hf_2025_all_states["time"].sort_values().reset_index(drop=True)
    all_states_s = hf_2025_all_states.set_index("time")["heater_regime_state"].reindex(all_dates.values)
    offline_mask = all_states_s != "on"
    off_run_id = (offline_mask != offline_mask.shift()).cumsum()[offline_mask]
    baseline_days_off = float(off_run_id.groupby(off_run_id).size().mean())

    baseline_htc = _annual_htc(
        baseline_plant, baseline_shot, baseline_days_off, baseline_days_on,
    )
    print(f"\nBaseline annual avg HTC: {baseline_htc:.1f} W/m²K")
    print(f"  Plant: {baseline_plant}")
    print(f"  Shot:  {baseline_shot}")
    print(f"  Days on/off: {baseline_days_on:.1f} / {baseline_days_off:.1f}  (2025 actual averages)")

    # variable ranges
    # (min, max, category, display_name)
    # Plant conditions: full observed 2025 min/max
    # Shot / decision variables: full observed 2025 min/max
    # Scheduling: scheduling limits

    flow_min,    flow_max    = _minmax(hf_2025["_flow"])
    solids_min,  solids_max  = _minmax(hf_2025["plant_avg_liquor_solids_g_l"])
    temp_min,    temp_max    = _minmax(hf_2025["outlet_temp_c"])
    maxht_min,   maxht_max   = _minmax(hf_2025["plant_avg_maxht_dose"])
    silica_min,  silica_max  = _minmax(hf_2025["plant_avg_liquor_silica_to_caustic_ratio"])

    vol_min,      vol_max      = _pct_range(asf_2025["shot_volume_kl"])
    strength_min, strength_max = _pct_range(asf_2025["start_strength_t_per_kl"])
    shot_temp_min,shot_temp_max= _pct_range(asf_2025["mean_acid_shot_temp_c"])

    variable_ranges: dict[str, tuple] = {
        # Plant conditions
        "avg_flow":     (flow_min,    flow_max,    "Plant condition", "Flow rate"),
        "avg_solids":   (solids_min,  solids_max,  "Plant condition", "Liquor solids"),
        "start_temp":   (temp_min,    temp_max,    "Plant condition", "Outlet temp"),
        "maxht_dose":   (maxht_min,   maxht_max,   "Plant condition", "MaxHT dose"),
        "silica_ratio": (silica_min,  silica_max,  "Plant condition", "Silica:caustic ratio"),
        # Acid shot (decision variables)
        "shot_vol":     (vol_min,     vol_max,     "Acid shot",       "Shot volume"),
        "acid_strength":(strength_min,strength_max,"Acid shot",       "Acid strength"),
        "shot_temp":    (shot_temp_min,shot_temp_max,"Acid shot",      "Shot temp"),
        # Scheduling (decision variables)
        "days_off":     (*SCHEDULING_LIMITS["days_offline"],  "Scheduling", "Days offline"),
        "days_on":      (*SCHEDULING_LIMITS["days_online"],   "Scheduling", "Days online"),
    }

    # run analysis
    print("\nRunning sensitivity analysis...")
    df_sens = run_sensitivity(
        baseline_plant, baseline_shot,
        baseline_days_off, baseline_days_on,
        variable_ranges,
    )

    curves = sweep_curves(
        baseline_plant, baseline_shot,
        baseline_days_off, baseline_days_on,
        variable_ranges,
    )

    # print results
    print(f"\n{'-'*90}")
    print(f"{'Rank':<5} {'Variable':<22} {'Category':<18} {'Range (min->max)':<28} "
          f"{'DHTC (W/m^2K)':<15} {'Elasticity':>10}")
    print(f"{'-'*90}")
    for rank, row in df_sens.iterrows():
        rng = f"{row['val_min']:.3g} -> {row['val_max']:.3g}"
        print(
            f"{rank+1:<5} {row['display_name']:<22} {row['category']:<18} "
            f"{rng:<28} {row['delta_htc']:>+12.1f}   {row['elasticity']:>+10.3f}"
        )
    print(f"{'-'*90}")
    print("DHTC = HTC at variable max  minus  HTC at variable min (all others at baseline)")
    print("Elasticity = (% change in HTC) / (% change in variable) at baseline\n")

    # plots
    baselines_flat = {
        "avg_flow":      baseline_plant["avg_flow"],
        "avg_solids":    baseline_plant["avg_solids"],
        "start_temp":    baseline_plant["start_temp"],
        "maxht_dose":    baseline_plant["maxht_dose"],
        "silica_ratio":  baseline_plant["silica_ratio"],
        "shot_vol":      baseline_shot["vol"],
        "acid_strength": baseline_shot["strength"],
        "shot_temp":     baseline_shot["temp"],
        "days_off":      baseline_days_off,
        "days_on":       baseline_days_on,
    }

    plot_tornado(df_sens, baseline_htc)
    plot_curves(curves, variable_ranges, baselines_flat, baseline_htc)

    print("\nDone.")
