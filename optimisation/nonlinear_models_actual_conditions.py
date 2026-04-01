"""
Heater Performance Optimiser — Monthly Actual Plant Conditions (v5 Mechanistic)

Approach
--------
1. Load the 16A-specific heater data from heater_frames_by_heater.json,
   merging heater_records (HTC, regime state) with shared_daily_context
   (flow, liquor solids, MaxHT dose, silica ratio).

2. Compute monthly median plant conditions (Jan–Dec) from all 16A online
   periods.  These 12 condition snapshots represent how the plant operates
   differently across the year.

3. Optimise acid shot parameters and scheduling (days_on, days_off) by
   simulating a full calendar year as a DataFrame:
     - Each day in the year is assigned its calendar month (1–12).
     - Cycles repeat from Jan 1: days_on online, then days_off offline.
     - Decay is linear within each online period, as per the model design:
         HTC(t) = max_htc + Σ slope_month(d)   for d = 1..t
       where slope_month(d) is the avg_slope model output evaluated with
       that day's month's plant conditions and the planned days_on.
     - At the start of each new online period the start and max HTC are
       re-predicted from the conditions of the startup month.

4. Annual avg HTC (including offline zeros) and annual throughput are
   computed directly from the year DataFrame and used as the objective /
   constraint for scipy.optimize.minimize.

Model functions are imported from nonlinear_models_optimisation.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import linregress

# --- PATH SETUP ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH     = PROJECT_ROOT / "src"
OPT_PATH     = PROJECT_ROOT / "optimisation"
DATA_DIR     = PROJECT_ROOT / "data" / "processed"
PLOT_DIR     = PROJECT_ROOT / "optimisation" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(SRC_PATH), str(OPT_PATH)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nonlinear_models_optimisation import (  # noqa: E402
    _pct_range,
    get_starting_htc,
    get_max_htc,
    get_avg_decay_rate,
)

# ===========================================================================
# CONFIGURATION
# ===========================================================================

HEATER_UNIT   = "16A"
IS_ONLINE     = "on"
DAYS_PER_YEAR = 365

# Percentile cap for liquor solids — removes obvious instrument outliers
SOLIDS_CAP_PERCENTILE = 95

# Hard scheduling limits — wider range to allow broader optimisation search
SCHEDULING_LIMITS_FIXED = {
    "days_online":  (7,  90),
    "days_offline": (3,  60),
}

# How many days into each run period to average for monthly condition profiles
RUN_START_WINDOW_DAYS = 1

# Reference calendar year for assigning months to day numbers (leap-year-safe)
REFERENCE_YEAR = 2025

# ===========================================================================
# DATA LOADING — heater_frames_by_heater.json (16A only)
# ===========================================================================

def _load_16a_raw() -> pd.DataFrame:
    """
    Load heater_frames_by_heater.json and return a merged DataFrame for 16A
    with heater regime state, HTC, outlet temp, and all plant condition columns.
    """
    path = DATA_DIR / "heater_frames_by_heater.json"
    with open(path) as f:
        data = json.load(f)

    payload = data[HEATER_UNIT]
    hr  = pd.DataFrame(payload["heater_records"])
    sdc = pd.DataFrame(payload["shared_daily_context"])

    hr["date"]  = pd.to_datetime(hr["date"])
    sdc["date"] = pd.to_datetime(sdc["date"])

    df = hr.merge(sdc, on="date", how="left")
    df["_flow"] = (
        df["plant_u2_east_pump_flow_kl_hr"] + df["plant_u2_west_pump_flow_kl_hr"]
    ) / 2
    df["month"] = df["date"].dt.month

    return df


def build_monthly_conditions(df: pd.DataFrame) -> dict[int, dict]:
    """
    Compute monthly median plant conditions from the first RUN_START_WINDOW_DAYS
    days of each 16A online period.  Using run-start conditions ensures the
    plant context matches what the start/max HTC models expect at startup.

    Returns
    -------
    dict mapping month (1–12) → plant context dict with keys:
        avg_flow, avg_solids, start_temp, maxht_dose, silica_ratio
    """
    df_on = df[df["heater_regime_state"] == IS_ONLINE].copy()

    # Remove obvious solids instrument outliers
    cap = float(np.percentile(df_on["plant_avg_liquor_solids_g_l"].dropna(), SOLIDS_CAP_PERCENTILE))
    df_on = df_on[
        df_on["plant_avg_liquor_solids_g_l"].isna() |
        (df_on["plant_avg_liquor_solids_g_l"] <= cap)
    ]

    # Retain only the first RUN_START_WINDOW_DAYS rows of each online period
    df_on = (
        df_on.sort_values(["heater_regime_id", "date"])
             .groupby("heater_regime_id", group_keys=False)
             .head(RUN_START_WINDOW_DAYS)
    )

    # Median per calendar month
    grouped = df_on.groupby("month")

    def med(col: str) -> pd.Series:
        return grouped[col].median()

    flow_med   = med("_flow")
    solids_med = med("plant_avg_liquor_solids_g_l")
    temp_med   = med("outlet_temp_c")
    dose_med   = med("plant_avg_maxht_dose")
    silica_med = med("plant_avg_liquor_silica_to_caustic_ratio")

    # Assemble into a DataFrame indexed by month, then fill any missing months
    profile = pd.DataFrame({
        "avg_flow":     flow_med,
        "avg_solids":   solids_med,
        "start_temp":   temp_med,
        "maxht_dose":   dose_med,
        "silica_ratio": silica_med,
    }, index=range(1, 13))

    # Fill NaN months by interpolating (cyclic: wrap Dec → Jan)
    profile = profile.interpolate(method="linear", limit_direction="both")

    # For flow: only 2025 periods have values; if some months remain NaN
    # after interpolation, substitute the annual median of available flow data.
    if profile["avg_flow"].isna().any():
        fallback = float(df_on["_flow"].dropna().median())
        profile["avg_flow"] = profile["avg_flow"].fillna(fallback)

    # Return as plain dict {month: context_dict}
    return {
        int(m): {
            "avg_flow":     float(row["avg_flow"]),
            "avg_solids":   float(row["avg_solids"]),
            "start_temp":   float(row["start_temp"]),
            "maxht_dose":   float(row["maxht_dose"]),
            "silica_ratio": float(row["silica_ratio"]),
        }
        for m, row in profile.iterrows()
    }


# ===========================================================================
# OBSERVED DECAY RATES — per historical online period (diagnostic)
# ===========================================================================

def fit_period_decay_rates(df: pd.DataFrame, monthly_conditions: dict) -> pd.DataFrame:
    """
    Linear-regression decay rate per historical online period.
    Also records the model-predicted avg_slope for that period's mean conditions.
    """
    df_on = df[df["heater_regime_state"] == IS_ONLINE].copy()
    cap   = float(np.percentile(df_on["plant_avg_liquor_solids_g_l"].dropna(), SOLIDS_CAP_PERCENTILE))

    records = []
    for regime_id, grp in df_on.groupby("heater_regime_id"):
        grp = grp.sort_values("date")
        grp_good = grp[grp["htc"] > 100]
        if len(grp_good) < 5:
            continue

        x = grp_good["days_online"].values.astype(float)
        y = grp_good["htc"].values.astype(float)
        slope, _, r_val, _, _ = linregress(x, y)

        grp_c  = grp[grp["plant_avg_liquor_solids_g_l"].fillna(0) <= cap]
        month  = int(grp["month"].mode().iloc[0])
        conds  = monthly_conditions[month]
        days_on = float(grp["days_online"].max())

        try:
            model_slope = get_avg_decay_rate(conds, days_on=days_on, shot_duration_hours=3.0)
        except Exception:
            model_slope = np.nan

        records.append({
            "regime_id":      int(regime_id),
            "start":          grp["date"].min().date(),
            "days_on":        round(days_on, 1),
            "month":          month,
            "observed_slope": round(slope, 2),
            "model_slope":    round(model_slope, 2) if not np.isnan(model_slope) else np.nan,
            "r2":             round(r_val ** 2, 3),
            "mean_flow":      round(float(grp["_flow"].dropna().median()), 1) if grp["_flow"].notna().any() else np.nan,
            "mean_solids":    round(float(grp_c["plant_avg_liquor_solids_g_l"].dropna().median()), 1),
            "mean_silica":    round(float(grp_c["plant_avg_liquor_silica_to_caustic_ratio"].dropna().median()), 4),
        })

    return pd.DataFrame(records)


# ===========================================================================
# YEAR SIMULATION — DataFrame-based, linear decay, monthly conditions
# ===========================================================================

# Month index for each calendar day of the reference year
_YEAR_MONTHS: np.ndarray = (
    pd.date_range(f"{REFERENCE_YEAR}-01-01", periods=DAYS_PER_YEAR, freq="D").month.values
)



def simulate_year(
    monthly_conditions: dict,
    shot_vol: float,
    acid_strength: float,
    shot_temp: float,
    shot_duration: float,
    days_off: float,
    days_on: float,
    scheduling_limits: dict,
) -> pd.DataFrame:
    """
    Simulate a full calendar year of on/off cycles using monthly plant conditions.

    The year starts on Jan 1.  Cycles repeat: days_on online → days_off offline.
    Integer day counts are used for the cycle pattern.

    Decay is linear:
        HTC(t) = max_htc + Σ_{d=1}^{t} slope_{month(d)}
    where slope_{month(d)} is the avg_slope model output for that day's
    calendar month and the planned days_on period length.

    At the start of each new online period, start_htc and max_htc are
    re-predicted using that startup day's calendar month conditions.

    Returns
    -------
    pd.DataFrame with columns:
        day, month, cycle, online, day_in_cycle, htc, flow
    """
    on  = int(max(1, round(np.clip(days_on,  *scheduling_limits["days_online"]))))
    off = int(max(1, round(np.clip(days_off, *scheduling_limits["days_offline"]))))
    cycle_len = on + off

    # Build cycle pattern over the year
    n = DAYS_PER_YEAR
    cycle_template = np.array([True] * on + [False] * off, dtype=bool)
    online_pattern = np.tile(cycle_template, int(np.ceil(n / cycle_len)))[:n]
    day_in_cycle   = np.tile(np.arange(1, cycle_len + 1), int(np.ceil(n / cycle_len)))[:n]
    cycle_ids      = (np.arange(n) // cycle_len) + 1

    # Simulate HTC — decay rate is fixed at cycle startup (linear, constant within run)
    htc_arr  = np.zeros(n)
    flow_day = np.zeros(n)
    max_htc    = 0.0
    cycle_slope = 0.0        # avg daily decay rate, fixed for the duration of each run
    cumulative_slope = 0.0
    was_online = False

    for i in range(n):
        m = int(_YEAR_MONTHS[i])
        f = float(monthly_conditions[m]["avg_flow"])

        if online_pattern[i]:
            if not was_online:
                # Cycle startup: compute start/max HTC and fix the decay rate from
                # startup-month conditions.  Rate stays constant for the entire run
                # (linear decay assumption — no intra-run monthly variation).
                conds       = monthly_conditions[m]
                start_htc   = get_starting_htc(conds, shot_vol, acid_strength, shot_temp, float(off))
                max_htc     = get_max_htc(conds, shot_vol, acid_strength, start_htc, float(off))
                cycle_slope = get_avg_decay_rate(conds, days_on=float(on),
                                                 shot_duration_hours=shot_duration)
                cumulative_slope = 0.0

            cumulative_slope += cycle_slope
            htc_arr[i]  = max(0.0, max_htc + cumulative_slope)
            flow_day[i] = f
            was_online  = True
        else:
            htc_arr[i]  = 0.0
            flow_day[i] = 0.0
            was_online  = False

    df = pd.DataFrame({
        "day":          np.arange(1, n + 1),
        "month":        _YEAR_MONTHS,
        "cycle":        cycle_ids,
        "online":       online_pattern,
        "day_in_cycle": day_in_cycle,
        "htc":          htc_arr,
        "flow_kl_h":    flow_day,
    })

    return df


def year_metrics(df: pd.DataFrame) -> dict:
    """Compute annual HTC and throughput metrics from the year simulation DataFrame."""
    online_df = df[df["online"]]
    n = len(df)

    annual_avg_htc    = float(df["htc"].sum() / n)                 # incl. offline zeros
    avg_htc_online    = float(online_df["htc"].mean()) if len(online_df) else 0.0
    online_days       = int(online_df["online"].sum())
    n_cycles          = int(df["cycle"].max())
    annual_throughput = float((online_df["flow_kl_h"] * 24).sum())  # kL/year
    start_htc_vals    = (
        df[df["day_in_cycle"] == 1]["htc"].values if (df["day_in_cycle"] == 1).any() else np.array([0.0])
    )
    final_htc_vals    = (
        df[df["online"]].groupby("cycle")["htc"].last().values
        if len(online_df) else np.array([0.0])
    )

    return {
        "annual_avg_htc":    annual_avg_htc,
        "avg_htc_online":    avg_htc_online,
        "online_days":       online_days,
        "n_cycles":          n_cycles,
        "annual_throughput": annual_throughput,
        "avg_start_htc":     float(start_htc_vals.mean()),
        "avg_final_htc":     float(final_htc_vals.mean()),
    }


# ===========================================================================
# OPTIMISATION
# ===========================================================================

def optimise_htc_monthly(
    variable_limits: dict,
    monthly_conditions: dict,
    scheduling_limits: dict,
) -> dict:
    """
    Maximise annual avg HTC by optimising acid shot params and scheduling,
    using the monthly-conditions year simulation.

    Decision variables: vol, strength, temp, duration, days_off, days_on
    """
    labels      = ["vol", "strength", "temp", "duration", "days_off", "days_on"]
    bounds_list = [variable_limits[l] for l in labels]
    x0          = [np.mean(b) for b in bounds_list]

    def objective(x):
        sv, ac, st, sd, doff, don = x
        df = simulate_year(monthly_conditions, sv, ac, st, sd, doff, don, scheduling_limits)
        return -float(df["htc"].mean())

    def flow_constraint(x):
        sv, ac, st, sd, doff, don = x
        df   = simulate_year(monthly_conditions, sv, ac, st, sd, doff, don, scheduling_limits)
        tp   = float((df[df["online"]]["flow_kl_h"] * 24).sum())
        lo   = scheduling_limits["annual_flow_kl"][0]
        hi   = scheduling_limits["annual_flow_kl"][1]
        return [tp - lo, hi - tp]

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds_list,
        constraints={"type": "ineq", "fun": flow_constraint},
        options={"maxiter": 1000, "ftol": 1e-9},
    )

    sv, ac, st, sd, doff, don = result.x
    year_df = simulate_year(monthly_conditions, sv, ac, st, sd, doff, don, scheduling_limits)
    metrics = year_metrics(year_df)

    return {
        "success":       result.success,
        "year_df":       year_df,
        "shot_vol":      sv,
        "acid_strength": ac,
        "shot_temp":     st,
        "shot_duration": sd,
        "days_off":      doff,
        "days_on":       don,
        **metrics,
    }


# ===========================================================================
# REPORTING
# ===========================================================================

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]


def print_monthly_conditions(monthly_conditions: dict) -> None:
    print("\nMonthly Median Plant Conditions (16A, online periods):")
    print(f"  {'Month':>5}  {'Flow (kL/h)':>12}  {'Solids (g/L)':>13}  "
          f"{'Temp (°C)':>10}  {'MaxHT (g/L)':>12}  {'Si:Ca':>7}")
    for m in range(1, 13):
        c = monthly_conditions[m]
        print(f"  {MONTH_NAMES[m-1]:>5}  {c['avg_flow']:>12.1f}  {c['avg_solids']:>13.1f}  "
              f"{c['start_temp']:>10.2f}  {c['maxht_dose']:>12.2f}  {c['silica_ratio']:>7.4f}")


def print_decay_rates(decay_df: pd.DataFrame) -> None:
    if decay_df.empty:
        return
    print("\nHistorical Decay Rates per Online Period (observed vs model-predicted):")
    print(f"  {'ID':>4}  {'Start':>12}  {'Mo':>3}  {'Days':>5}  "
          f"{'Obs slope':>10}  {'Mdl slope':>10}  {'R²':>5}  {'Solids':>7}  {'Si:Ca':>6}")
    for _, r in decay_df.iterrows():
        ms = f"{r['model_slope']:>10.2f}" if pd.notna(r["model_slope"]) else f"{'N/A':>10}"
        print(f"  {int(r['regime_id']):>4}  {str(r['start']):>12}  "
              f"{MONTH_NAMES[int(r['month'])-1]:>3}  {r['days_on']:>5.1f}  "
              f"{r['observed_slope']:>10.2f}  {ms}  {r['r2']:>5.3f}  "
              f"{r['mean_solids']:>7.1f}  {r['mean_silica']:>6.4f}")

    obs = decay_df["observed_slope"].dropna()
    mdl = decay_df["model_slope"].dropna()
    print(f"\n  Median observed slope:      {obs.median():>8.2f} W/m²K/day")
    print(f"  Median model-pred slope:    {mdl.median():>8.2f} W/m²K/day")


def print_results(res: dict, variable_limits: dict, scheduling_limits: dict) -> None:
    print("\nOptimised Shot Parameters:")
    print(f"    Shot Volume:        {res['shot_vol']:.2f} kL"
          f"   (range {variable_limits['vol'][0]:.2f}–{variable_limits['vol'][1]:.2f})")
    print(f"    Acid Strength:      {res['acid_strength']:.4f} t/kL"
          f"   (range {variable_limits['strength'][0]:.4f}–{variable_limits['strength'][1]:.4f})")
    print(f"    Shot Temp:          {res['shot_temp']:.1f} °C"
          f"   (range {variable_limits['temp'][0]:.1f}–{variable_limits['temp'][1]:.1f})")
    print(f"    Shot Duration:      {res['shot_duration']:.2f} h"
          f"   (range {variable_limits['duration'][0]:.2f}–{variable_limits['duration'][1]:.2f})")
    print(f"    Days Offline:       {res['days_off']:.1f} days"
          f"   (range {scheduling_limits['days_offline'][0]}–{scheduling_limits['days_offline'][1]})")
    print(f"    Days Online:        {res['days_on']:.1f} days"
          f"   (range {scheduling_limits['days_online'][0]}–{scheduling_limits['days_online'][1]})")

    print("\nAnnual HTC Outcomes:")
    print(f"    Annual avg HTC (incl. offline):  {res['annual_avg_htc']:.1f}  W/m²K")
    print(f"    Annual avg HTC (online only):    {res['avg_htc_online']:.1f}  W/m²K")
    print(f"    Avg startup HTC (post-acid):     {res['avg_start_htc']:.1f}  W/m²K")
    print(f"    Avg end-of-run HTC:              {res['avg_final_htc']:.1f}  W/m²K")
    print(f"    Online days / year:              {res['online_days']}")
    print(f"    Number of cycles:                {res['n_cycles']}")

    print("\nFlow / Throughput:")
    print(f"    Annual throughput:   {res['annual_throughput']:>12,.0f}  kL/year")
    print(f"    Min target:          {scheduling_limits['annual_flow_kl'][0]:>12,.0f}  kL/year")
    print(f"    Max target:          {scheduling_limits['annual_flow_kl'][1]:>12,.0f}  kL/year")


# ===========================================================================
# PLOTTING
# ===========================================================================

def plot_monthly_conditions(monthly_conditions: dict, decay_df: pd.DataFrame) -> None:
    months = list(range(1, 13))
    labels = MONTH_NAMES

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle(
        f"Monthly Plant Conditions — {HEATER_UNIT} Online Periods\n"
        "(Median across all historical online records for each calendar month)",
        fontsize=12,
    )
    axes = axes.flatten()

    specs = [
        ("avg_flow",     "Flow (kL/h)",         "steelblue"),
        ("avg_solids",   "Liquor Solids (g/L)",  "darkorange"),
        ("start_temp",   "Outlet Temp (°C)",     "firebrick"),
        ("maxht_dose",   "MaxHT Dose (g/L)",     "purple"),
        ("silica_ratio", "Si:Caustic Ratio",     "teal"),
    ]
    for ax, (key, ylabel, color) in zip(axes, specs):
        vals = [monthly_conditions[m][key] for m in months]
        ax.bar(labels, vals, color=color, alpha=0.75, edgecolor="white")
        ax.set_title(ylabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(axis="x", labelsize=7, rotation=45)
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_facecolor("white")

    # Panel 6: observed vs model decay rate scatter
    ax = axes[5]
    if not decay_df.empty:
        valid = decay_df.dropna(subset=["observed_slope", "model_slope"])
        sc = ax.scatter(
            valid["model_slope"], valid["observed_slope"],
            c=valid["month"], cmap="tab20", alpha=0.8, s=55, zorder=3
        )
        lim_lo = min(valid["model_slope"].min(), valid["observed_slope"].min()) - 5
        lim_hi = max(valid["model_slope"].max(), valid["observed_slope"].max()) + 5
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", lw=1, label="1:1")
        ax.set_xlabel("Model-predicted slope (W/m²K/day)", fontsize=8)
        ax.set_ylabel("Observed slope (W/m²K/day)", fontsize=8)
        ax.set_title("Decay rate: observed vs model-predicted", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(color="lightgrey", linewidth=0.5)
        ax.set_facecolor("white")
        plt.colorbar(sc, ax=ax, label="Month", ticks=range(1, 13))
    else:
        ax.axis("off")

    fig.tight_layout()
    path = PLOT_DIR / f"monthly_conditions_{HEATER_UNIT}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Monthly conditions plot saved to: {path}")


def plot_year_htc(res: dict, monthly_conditions: dict) -> None:
    df = res["year_df"]

    fig, axes = plt.subplots(2, 1, figsize=(15, 9), gridspec_kw={"height_ratios": [3, 1]})

    # ---- Top: HTC trace ----
    ax = axes[0]
    ax.set_facecolor("white")
    ax.grid(axis="y", color="lightgrey", linewidth=0.5)

    # Shade offline periods
    for _, grp in df.groupby("cycle"):
        off = grp[~grp["online"]]
        if len(off):
            ax.axvspan(off["day"].iloc[0], off["day"].iloc[-1], alpha=0.12, color="gray")

    # Monthly background shading
    month_colors = plt.cm.Pastel1(np.linspace(0, 1, 12))
    prev_m, start_d = int(df["month"].iloc[0]), 1
    for i, row in df.iterrows():
        m = int(row["month"])
        if m != prev_m or i == len(df) - 1:
            ax.axvspan(start_d, row["day"], alpha=0.07,
                       color=month_colors[prev_m - 1], zorder=0)
            start_d = row["day"]
            prev_m  = m

    ax.plot(df["day"], df["htc"], lw=1.5, color="steelblue", alpha=0.9, label="HTC")

    # Mark cycle startups and shutdowns
    online_df  = df[df["online"]]
    startups   = df[df["day_in_cycle"] == 1]
    shutdowns  = online_df.groupby("cycle").tail(1)

    ax.scatter(startups["day"],  startups["htc"],  s=45, zorder=5, color="green", label="Cycle start (max HTC)")
    ax.scatter(shutdowns["day"], shutdowns["htc"], s=45, zorder=5, color="red",   label="Cycle end (shutdown)")

    ax.set_ylabel("HTC (W/m²K)")
    ax.set_title(
        f"Annual HTC — {HEATER_UNIT}  |  "
        f"{round(res['days_on'])}d on / {round(res['days_off'])}d off  |  "
        f"{res['n_cycles']} cycles  |  {res['online_days']} online days\n"
        f"Linear decay with monthly plant conditions  |  "
        f"Annual avg HTC = {res['annual_avg_htc']:.0f} W/m²K"
    )
    ax.legend(loc="lower right", fontsize=9)
    ax.text(0.01, 0.04, "Grey bands = offline", transform=ax.transAxes,
            fontsize=8, color="gray", va="bottom")
    ax.set_ylim(bottom=0)
    ax.set_xlim(0, 365)

    # Month labels on x-axis
    month_starts = df.groupby("month")["day"].min()
    ax.set_xticks(month_starts.values)
    ax.set_xticklabels([MONTH_NAMES[m - 1] for m in month_starts.index], fontsize=8)

    # ---- Bottom: monthly slope rates ----
    ax2 = axes[1]
    ax2.set_facecolor("white")
    on_days = max(1, int(round(res["days_on"])))
    dur     = res["shot_duration"]
    slopes  = [get_avg_decay_rate(monthly_conditions[m], days_on=float(on_days),
                                  shot_duration_hours=dur) for m in range(1, 13)]
    colors  = ["tomato" if s < 0 else "steelblue" for s in slopes]
    ax2.bar(MONTH_NAMES, slopes, color=colors, edgecolor="white", alpha=0.8)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Avg slope\n(W/m²K/day)", fontsize=8)
    ax2.set_title("Monthly avg_slope model output (daily linear decay rate per month)", fontsize=9)
    ax2.grid(axis="y", color="lightgrey", linewidth=0.5)
    ax2.tick_params(axis="x", labelsize=8)

    fig.tight_layout()
    path = PLOT_DIR / f"htc_annual_monthly_conditions_{HEATER_UNIT}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Annual HTC plot saved to: {path}")


# ===========================================================================
# MAIN
# ===========================================================================

if __name__ == "__main__":

    # 1. Load 16A data from heater_frames_by_heater.json
    print(f"Loading 16A data from heater_frames_by_heater.json...")
    df_16a = _load_16a_raw()
    n_on   = (df_16a["heater_regime_state"] == IS_ONLINE).sum()
    print(f"  {len(df_16a)} total daily records  |  {n_on} online")

    # 2. Monthly conditions
    monthly_conditions = build_monthly_conditions(df_16a)
    print_monthly_conditions(monthly_conditions)

    # 3. Observed decay rates per period (diagnostic)
    decay_df = fit_period_decay_rates(df_16a, monthly_conditions)
    print_decay_rates(decay_df)

    # 4. Plot monthly conditions + decay rate diagnostics
    plot_monthly_conditions(monthly_conditions, decay_df)

    # 5. Load acid shot data for variable bounds
    try:
        import alumina_optimisation.data_structs as site_data
        site_data.load_global_data_structs()
        asf = site_data.ACID_SHOT_DF.copy()
        asf["shot_start_time"] = pd.to_datetime(asf["shot_start_time"])
    except ImportError as e:
        print(f"CRITICAL: Could not load acid shot data. {e}")
        sys.exit(1)

    variable_limits = {
        "vol":      _pct_range(asf["shot_volume_kl"]),
        "strength": _pct_range(asf["start_strength_t_per_kl"]),
        "temp":     _pct_range(asf["mean_acid_shot_temp_c"]),
        "duration": _pct_range(asf["shot_duration_h"], lo=25, hi=75),
        "days_off": SCHEDULING_LIMITS_FIXED["days_offline"],
        "days_on":  SCHEDULING_LIMITS_FIXED["days_online"],
    }

    # Flow bounds from annual mean of monthly flow values
    annual_mean_flow = float(np.mean([c["avg_flow"] for c in monthly_conditions.values()]))
    SCHEDULING_LIMITS = {
        **SCHEDULING_LIMITS_FIXED,
        "annual_flow_kl": (
            annual_mean_flow * 8760 * 0.5,
            annual_mean_flow * 8760 * 2.0,
        ),
    }

    # 6. Run optimisation
    print(f"\n--- Optimising for {HEATER_UNIT} "
          f"(Monthly Plant Conditions, Linear Decay per Month) ---")
    res = optimise_htc_monthly(variable_limits, monthly_conditions, SCHEDULING_LIMITS)

    # 7. Results
    if res["success"]:
        print_results(res, variable_limits, SCHEDULING_LIMITS)
        plot_year_htc(res, monthly_conditions)
    else:
        print("Optimisation failed to converge.")
        print("  Try widening SCHEDULING_LIMITS_FIXED bounds.")
        print_results(res, variable_limits, SCHEDULING_LIMITS)
