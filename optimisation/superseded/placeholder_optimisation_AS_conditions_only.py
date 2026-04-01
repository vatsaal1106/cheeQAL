"""
HTC maximisation function for D2 Heater Representative Model

Models:
    Max HTC_(t)   = A0 + A1*flow + A2*liquor_solids + A3*shot_vol + A4*outlet_temp
    Decay HTC_(t) = B0 + B1*ht_dose + B2*flow + B3*liquor_solids + B4*outlet_temp

Decision variables (optimised):
    shot_vol, htc_floor

Fixed to data averages (with min 3-day offline constraint):
    flow, liquor_solids, outlet_temp, ht_dose, si_c, days_off

@author: N-Hearn
Created 26/03/2026
"""

from pathlib import Path as _Path
import sys

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# -- Constants & Coefficients --
HEATER_ID    = '16A'
ON_STATE     = 'on'
DAYS_IN_YEAR = 365

# Max HTC model coefficients (A0..A4)
A0, A1, A2, A3, A4 = 3500, 0.0058, 0.3031, -25.1680, 17.3767

# Decay HTC model coefficients (B0..B4)
B0, B1, B2, B3, B4 = -92.8344, 14.1641, -0.0122, -0.0320, -0.5877

# Strategy bounds
STRATEGY_BOUNDS = {
    "htc_floor":  (500, 2000),
    "total_flow": (10000, 500000),
}

# -- Data Helpers --

def _mean(series: pd.Series) -> float:
    return float(series.dropna().mean())

def _minmax(series: pd.Series) -> tuple:
    clean = series.dropna()
    return (float(clean.min()), float(clean.max()))

def build_bounds_and_fixed(hf: pd.DataFrame, asf: pd.DataFrame):

    fixed = {
        "flow":          _mean(hf['_flow']),
        "liquor_solids": _mean(hf['plant_avg_liquor_solids_g_l']),
        "outlet_temp":   _mean(hf['outlet_temp_c']),
        "ht_dose":       _mean(hf['plant_avg_maxht_dose']),
        "si_c":          _mean(hf['plant_avg_liquor_silica_to_caustic_ratio']),
        "days_off":      3.0
    }

    bounds = {
        "shot_vol":   _minmax(asf['shot_volume_kl']),
        "htc_floor":  STRATEGY_BOUNDS["htc_floor"],
        "total_flow": STRATEGY_BOUNDS["total_flow"]
    }

    return bounds, fixed

# -- HTC Models --

def get_max_htc(flow, solids, shot_vol, temp):
    return A0 + A1*flow + A2*solids + A3*shot_vol + A4*temp

def get_decay_rate(temp, ht_dose, solids, flow):
    rate = B0 + B1*ht_dose + B2*flow + B3*solids + B4*temp
    return min(rate, -0.01)

# -- Simulation --

def simulate_year(flow, solids, shot_vol, temp, ht_dose, days_off, htc_floor, fouling_factor=2):

    htc0  = get_max_htc(flow, solids, shot_vol, temp)
    decay = get_decay_rate(temp, ht_dose, solids, flow)

    if decay > 0:
        decay = -0.1 * fouling_factor # Force a visible decay if model fails

    # Inline days_on calculation
    d_on_cont = (htc_floor - htc0) / decay
    d_on_cont = max(1.0, min(d_on_cont, float(DAYS_IN_YEAR)))

    days_on  = max(1, int(np.floor(d_on_cont)))
    days_off = int(round(days_off))

    # Build cycle
    t_on = np.arange(days_on)
    htc_on = np.maximum(htc0 + decay * t_on, 0)

    df_on = pd.DataFrame({
        "t_cycle": t_on,
        "htc": htc_on,
        "online": True
    })

    df_off = pd.DataFrame({
        "t_cycle": np.arange(days_off),
        "htc": np.zeros(days_off),
        "online": False
    })

    df_cycle = pd.concat([df_on, df_off], ignore_index=True)
    cycle_len = len(df_cycle)

    # Repeat cycles
    n_cycles = int(np.ceil(DAYS_IN_YEAR / cycle_len))

    df_year = pd.concat(
        [df_cycle.assign(cycle=i+1) for i in range(n_cycles)],
        ignore_index=True
    )

    df_year = df_year.iloc[:DAYS_IN_YEAR].copy()
    df_year["day"] = np.arange(1, len(df_year) + 1)

    # Metrics
    online_mask = df_year["online"].values

    avg_htc_annual = df_year["htc"].mean()
    avg_htc_online = df_year.loc[online_mask, "htc"].mean() if online_mask.any() else 0.0

    online_days  = int(online_mask.sum())
    offline_days = int(len(df_year) - online_days)
    acid_shots   = df_year["cycle"].nunique()

    online_hours = online_days * 24
    total_flow_processed = flow * online_hours

    df_year["cum_avg_htc"] = df_year["htc"].expanding().mean()

    return {
        "df": df_year,
        "days_on": days_on,
        "days_off": days_off,
        "n_cycles": acid_shots,
        "online_days": online_days,
        "offline_days": offline_days,
        "acid_shots": acid_shots,
        "online_hours": online_hours,
        "total_flow_processed": total_flow_processed,
        "HTC_max": htc0,
        "decay_rate": decay,
        "avg_HTC_annual": avg_htc_annual,
        "avg_HTC_online_only": avg_htc_online,
    }

# -- Optimisation --

def optimise_htc(bounds, fixed):

    def objective(x):
        shot_vol, htc_floor = x
        sim = simulate_year(
            fixed["flow"], fixed["liquor_solids"], shot_vol,
            fixed["outlet_temp"], fixed["ht_dose"],
            fixed["days_off"], htc_floor
        )
        return -sim["avg_HTC_annual"]

    def constraint_min_flow(x):
        shot_vol, htc_floor = x
        sim = simulate_year(
            fixed["flow"], fixed["liquor_solids"], shot_vol,
            fixed["outlet_temp"], fixed["ht_dose"],
            fixed["days_off"], htc_floor
        )
        return sim["total_flow_processed"] - bounds["total_flow"][0]
    
    def constraint_max_flow(x):
        shot_vol, htc_floor = x
        sim = simulate_year(
            fixed["flow"], fixed["liquor_solids"], shot_vol,
            fixed["outlet_temp"], fixed["ht_dose"],
            fixed["days_off"], htc_floor
        )
        return bounds["total_flow"][1] - sim["total_flow_processed"]    

    result = minimize(
        objective,
        x0=[np.mean(bounds["shot_vol"]), np.mean(bounds["htc_floor"])],
        method="SLSQP",
        bounds=[bounds["shot_vol"], bounds["htc_floor"]],
        constraints=[
            {"type": "ineq", "fun": constraint_min_flow},
            {"type": "ineq", "fun": constraint_max_flow},],
        options={"ftol": 1e-8, "maxiter": 100000},
    )

    opt_sv, opt_hf = result.x

    sim = simulate_year(
        fixed["flow"], fixed["liquor_solids"], opt_sv,
        fixed["outlet_temp"], fixed["ht_dose"],
        fixed["days_off"], opt_hf
    )

    return {
        "flow": fixed["flow"],
        "si_solids": fixed["liquor_solids"],
        "temp": fixed["outlet_temp"],
        "ht_dose": fixed["ht_dose"],
        "si_c": fixed["si_c"],

        "shot_vol": opt_sv,
        "htc_floor": opt_hf,

        **sim,

        "converged": result.success,
        "year_df": sim["df"],
    }

# -- Plotting --

def plot_annual_profile(res):
    df = res["year_df"].copy()
    df["day_in_cycle"] = df.groupby("cycle").cumcount() + 1
    online_df = df[df["online"]].copy()
    htc_floor = res["htc_floor"]

    # HTC profile + cumulative average over the year
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax = axes[0]

    # Shade offline periods
    for _, grp in df.groupby("cycle"):
        off = grp[~grp["online"]]
        if len(off):
            ax.axvspan(off["day"].iloc[0], off["day"].iloc[-1],
                       alpha=0.12, color="gray")

    # HTC line
    ax.plot(df["day"], df["htc"],
            lw=1.5, color="steelblue", label="HTC", alpha=0.9)

    # HTC floor
    ax.axhline(htc_floor, color="tomato", ls="--", lw=1.5,
               label=f"HTC floor ({htc_floor:.0f} W/m²K)")

    # Startup markers
    startups = online_df[online_df["day_in_cycle"] == 1]
    ax.scatter(startups["day"], startups["htc"],
               s=50, zorder=5, color="green", label="Startup")

    # Shutdown markers (last online day of each cycle)
    last_online = (online_df
                   .groupby("cycle")
                   .apply(lambda g: g.loc[g["day_in_cycle"].idxmax()])
                   .reset_index(drop=True))
    ax.scatter(last_online["day"], last_online["htc"],
               s=50, zorder=5, color="red", label="Shutdown")

    ax.set_ylabel("HTC (W/m²K)")
    ax.set_title(
        f"Annual HTC Profile  |  {res['days_on']} days on / {res['days_off']} days off  "
        f"|  {res['n_cycles']} cycles  |  {res['online_days']} online days"
    )
    ax.legend(loc="lower right", fontsize=9)
    ax.text(0.01, 0.05, f"Grey = offline\n(assumed acid shot)", transform=ax.transAxes,
            fontsize=9, color="gray", va="bottom")
    ax.set_ylim(bottom=0)

    # Cumulative average HTC
    ax2 = axes[1]
    ax2.plot(df["day"], df["cum_avg_htc"],
             lw=2.5, color="darkorange", label="Cumulative avg HTC (entire year)")

    ax2.axhline(res["avg_HTC_annual"], color="darkorange", ls=":", lw=1.5, alpha=0.8,
                label=f"Annual avg ({res['avg_HTC_annual']:.0f} W/m²K)")
    ax2.axhline(res["avg_HTC_online_only"], color="steelblue", ls=":", lw=1.5, alpha=0.8,
                label=f"Online-only avg ({res['avg_HTC_online_only']:.0f} W/m²K)")

    ax2.set_xlabel("Day of year")
    ax2.set_ylabel("Cumulative avg HTC (W/m²K)")
    ax2.set_title("Cumulative Average HTC Over Year (including offline periods as 0)")
    ax2.legend(loc="upper right", fontsize=9)
    ax2.set_ylim(bottom=0)
    ax.set_xlim(xmin=0, xmax=365)

    plt.tight_layout()
    plt.show()

# -- Main --

if __name__ == '__main__':

    _PROJECT_ROOT = _Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_PROJECT_ROOT / 'src'))

    import alumina_optimisation.data_structs as dstruct

    sns.set_theme(style="whitegrid")

    df_raw = dstruct.HEATER_FRAME_DF
    hf = df_raw[
        (df_raw['heater_id'] == HEATER_ID) &
        (df_raw['heater_regime_state'] == ON_STATE)
    ].copy()

    hf['_flow'] = hf['plant_u2_east_pump_flow_kl_hr'] + hf['plant_u2_west_pump_flow_kl_hr']
    asf = dstruct.ACID_SHOT_DF.copy()

    print(hf['plant_avg_liquor_silica_to_caustic_ratio'].head())
    print(hf['plant_avg_liquor_solids_g_l'].head())
    
    bounds, fixed = build_bounds_and_fixed(hf, asf)

    print("Optimising HTC over 365-day year...\n")
    res = optimise_htc(bounds, fixed)
    print(f"Converged: {res['converged']}")
    
    print(f"\nOutputs:")
    print(f"    Shot Volume: {res['shot_vol']:.2f} kL")
    print(f"    Target range: {bounds['shot_vol'][0]:.0f} - {bounds['shot_vol'][1]:.0f}  kL/hr")
    print(f"    HTC Floor:   {res['htc_floor']:.1f} W/m²K")
    print(f"    Target range:   {STRATEGY_BOUNDS['htc_floor'][0]:.0f} - {STRATEGY_BOUNDS['htc_floor'][1]:.0f}  W/m²K")

    print(f"\nHTC Outputs:")
    print(f"    Max HTC:        {res['HTC_max']:.1f}  W/m²K")
    print(f"    Decay rate:     {res['decay_rate']:.3f} W/m²K/day")
    print(f"    Annual avg HTC (full year):     {res['avg_HTC_annual']:.1f}  W/m²K")
    print(f"    Annual avg HTC (online only):   {res['avg_HTC_online_only']:.1f}  W/m²K")
        
    print(f"\nFlow Metrics:")
    print(f"    Online hours:   {res['online_hours']}  hours/year")
    print(f"    Processed:      {res['total_flow_processed']:.0f}  kL/year")
    print(f"    Target range:   {STRATEGY_BOUNDS['total_flow'][0]:.0f} - {STRATEGY_BOUNDS['total_flow'][1]:.0f}  kL/year")

    print(f"\nFixed Conditions (for reference):")
    print(f"    Flow rate:          {fixed['flow']:.2f}  kL/h")
    print(f"    Liquor Solids:      {fixed['liquor_solids']:.3f} g/L")
    print(f"    Outlet Temp:        {fixed['outlet_temp']:.3f} °C")
    print(f"    MaxHT Dose:         {fixed['ht_dose']:.1f}  g/L")
    print(f"    Silica:Caustic:     {fixed['si_c']:.2f}  g/g")
    print(f"    Days Off:           {fixed['days_off']:.1f}  days")
    plot_annual_profile(res)