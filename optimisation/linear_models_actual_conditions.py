"""
Plant conditions optimiser for 16A heater acid shot scheduling.

Provides two approaches built on linear_models_optimisation.py:

1.  Average-conditions optimisation (primary):
    Computes a single set of mean plant conditions across all online periods,
    then jointly optimises shot parameters + days_on + days_off (5 variables).
    This reflects the expected run-average environment and is the recommended
    output for operational targets.

2.  Monthly-conditions optimisation (diagnostic):
    Replaces the single fixed context with monthly median conditions so that
    days_on can vary by calendar month (16 variables total).

Development chain:
linear_models_optimisation.py
    - steady state annually
linear_frequency_optimisation.py   
    - schedule only, steady state annually, no condition variation
linear_models_actual_conditions.py 
    - variable plant conditions, allowed to changesame conditions as joint 
      optimisation, per-period.
                                         
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, NonlinearConstraint
from scipy.stats import linregress

# path setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
OPT_PATH = PROJECT_ROOT / "optimisation"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
PLOT_DIR = PROJECT_ROOT / "optimisation" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(SRC_PATH), str(OPT_PATH)):
    if p not in sys.path:
        sys.path.insert(0, p)

# configuration

HEATER_UNIT = "16A"
IS_ONLINE = "on"
DAYS_PER_YEAR = 365

# Hard scheduling limits
SCHEDULING_LIMITS_FIXED = {
    "days_online": (7, 20),
    "days_offline": (14, 60),
    "annual_flow_kl": (1300 * 8760 * 0.25, 1730 * 8760 * 0.25),
}

# Minimum end-of-run HTC across all cycles
MIN_FINAL_HTC = 200

# Reference year for mapping day-of-year -> calendar month (leap-year-safe)
REFERENCE_YEAR = 2025


# data loading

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

    # Restrict to 2025 only
    df = df[df["date"].dt.year == 2025].copy()

    df["_flow"] = (
        df["plant_u2_east_pump_flow_kl_hr"] + df["plant_u2_west_pump_flow_kl_hr"]
    ) / 2
    df["month"] = df["date"].dt.month

    return df


# monthly conditions

def build_monthly_conditions(df: pd.DataFrame) -> dict[int, dict]:
    """
    Compute monthly mean plant conditions from the first RUN_START_WINDOW_DAYS
    days of each 16A online period. Using run-start conditions matches the context
    the start HTC model expects at startup.

    Returns a dict mapping month (1-12) -> plant context dict with keys:
        avg_flow, avg_solids, start_temp, maxht_dose, silica_ratio
    """
    df_on = df[df["heater_regime_state"] == IS_ONLINE].copy()

    grouped = df_on.groupby("month")

    def _monthly_mean(col: str) -> pd.Series:
        return grouped[col].mean()

    profile = pd.DataFrame({
        "avg_flow":     _monthly_mean("_flow"),
        "avg_solids":   _monthly_mean("plant_avg_liquor_solids_g_l"),
        "start_temp":   _monthly_mean("outlet_temp_c"),
        "maxht_dose":   _monthly_mean("plant_avg_maxht_dose"),
        "silica_ratio": _monthly_mean("plant_avg_liquor_silica_to_caustic_ratio"),
    }, index=range(1, 13))

    profile = profile.interpolate(method="linear", limit_direction="both")

    if profile["avg_flow"].isna().any():
        fallback = float(df_on["_flow"].dropna().mean())
        profile["avg_flow"] = profile["avg_flow"].fillna(fallback)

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


def build_average_conditions(df: pd.DataFrame) -> dict:
    """
    Compute a single set of mean plant conditions across all 16A online periods.

    This represents the expected environment over an average run and is used by
    the average-conditions optimiser (5 decision variables).
    """
    df_on = df[df["heater_regime_state"] == IS_ONLINE]
    return {
        "avg_flow":     float(df_on["_flow"].mean()),
        "avg_solids":   float(df_on["plant_avg_liquor_solids_g_l"].mean()),
        "start_temp":   float(df_on["outlet_temp_c"].mean()),
        "maxht_dose":   float(df_on["plant_avg_maxht_dose"].mean()),
        "silica_ratio": float(df_on["plant_avg_liquor_silica_to_caustic_ratio"].mean()),
    }


# year simulation - day-by-day, per-month days_on, linear decay

# Calendar month index for each day of the reference year
_YEAR_MONTHS: np.ndarray = (
    pd.date_range(f"{REFERENCE_YEAR}-01-01", periods=DAYS_PER_YEAR, freq="D").month.values
)


def _average_conditions_over_period(
    monthly_conditions: dict, start_day: int, online_days: int
) -> dict:
    """
    Compute the average plant conditions over an online period starting at
    start_day (0-based index into the reference year) and lasting online_days days.
    Each day contributes equally, weighted by whichever calendar month it falls in.
    """
    end_day = min(start_day + online_days, DAYS_PER_YEAR)
    months_in_period = _YEAR_MONTHS[start_day:end_day]
    if len(months_in_period) == 0:
        return monthly_conditions[int(_YEAR_MONTHS[start_day % DAYS_PER_YEAR])]

    keys = ["avg_flow", "avg_solids", "start_temp", "maxht_dose", "silica_ratio"]
    totals = {k: 0.0 for k in keys}
    for m in months_in_period:
        c = monthly_conditions[int(m)]
        for k in keys:
            totals[k] += c[k]
    n = len(months_in_period)
    return {k: totals[k] / n for k in keys}


def simulate_year(
    monthly_conditions: dict,
    shot_vol: float,
    acid_strength: float,
    shot_temp: float,
    days_off: float,
    days_on_by_month: dict,
    scheduling_limits: dict,
) -> pd.DataFrame:
    """
    Simulate a full calendar year of on/off cycles using monthly plant conditions
    and per-month online durations.

    When a new online period starts on a day in month M, it runs for
    days_on_by_month[M] days (clipped to scheduling_limits["days_online"]),
    followed by days_off offline days.

    At cycle startup, start_htc and linear decay rate are predicted from that
    month's conditions and held constant for the full run:
        HTC(t) = max(0, start_htc - cycle_slope * t)   t = 1..days_on[M]

    Returns a DataFrame with columns:
        day, month, cycle, online, day_in_cycle, htc, flow_kl_h
    """
    on_lo, on_hi = scheduling_limits["days_online"]
    offline_days = int(max(1, round(np.clip(days_off, *scheduling_limits["days_offline"]))))

    rows = []
    day = 0
    cycle_num = 0

    while day < DAYS_PER_YEAR:
        cycle_num += 1
        start_month = int(_YEAR_MONTHS[day])
        online_days = int(max(1, round(np.clip(days_on_by_month[start_month], on_lo, on_hi))))

        conds = _average_conditions_over_period(monthly_conditions, day, online_days)
        start_htc = get_starting_htc(conds, shot_vol, acid_strength, shot_temp)
        total_decay = get_total_run_decay(conds, float(online_days))
        cycle_slope = total_decay / online_days if online_days > 0 else 0.0

        for t in range(1, online_days + 1):
            if day >= DAYS_PER_YEAR:
                break
            m = int(_YEAR_MONTHS[day])
            rows.append({
                "day":          day + 1,
                "month":        m,
                "cycle":        cycle_num,
                "online":       True,
                "day_in_cycle": t,
                "htc":          max(0.0, start_htc - cycle_slope * t),
                "flow_kl_h":    float(monthly_conditions[m]["avg_flow"]),
            })
            day += 1

        for t in range(offline_days):
            if day >= DAYS_PER_YEAR:
                break
            m = int(_YEAR_MONTHS[day])
            rows.append({
                "day":          day + 1,
                "month":        m,
                "cycle":        cycle_num,
                "online":       False,
                "day_in_cycle": online_days + t + 1,
                "htc":          0.0,
                "flow_kl_h":    0.0,
            })
            day += 1

    return pd.DataFrame(rows)


def year_metrics(df: pd.DataFrame) -> dict:
    """Compute annual HTC and throughput metrics from a year simulation DataFrame."""
    online_df = df[df["online"]]
    n_days = len(df)

    annual_avg_htc = float(df["htc"].sum() / n_days)
    avg_htc_online = float(online_df["htc"].mean()) if len(online_df) else 0.0
    online_days = int(online_df["online"].sum())
    n_cycles = int(df["cycle"].max())
    annual_throughput = float((online_df["flow_kl_h"] * 24).sum())
    start_htc_vals = (
        df[df["day_in_cycle"] == 1]["htc"].values
        if (df["day_in_cycle"] == 1).any() else np.array([0.0])
    )
    final_htc_vals = (
        online_df.groupby("cycle")["htc"].last().values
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
        "min_final_htc":     float(final_htc_vals.min()),
    }


# fast simulation - per-period days_on (optimisation inner loop - no DataFrame overhead)

def _simulate_fast_by_period(
    monthly_conditions: dict,
    shot_vol: float,
    acid_strength: float,
    shot_temp: float,
    days_off_raw: float,
    days_on_by_period: list,
    scheduling_limits: dict,
) -> tuple[float, float, float]:
    """
    Vectorized simulation returning (annual_avg_htc, annual_throughput, min_final_htc).

    days_on_by_period[i] sets the online duration for the i-th cycle (0-indexed).
    If more cycles occur than values provided, the last value is repeated.
    Plant conditions still come from monthly means via _average_conditions_over_period.
    """
    on_lo, on_hi = scheduling_limits["days_online"]
    offline_days = int(max(1, round(np.clip(days_off_raw, *scheduling_limits["days_offline"]))))
    n_periods = len(days_on_by_period)

    htc_arr = np.zeros(DAYS_PER_YEAR)
    flow_arr = np.zeros(DAYS_PER_YEAR)

    day = 0
    cycle_idx = 0
    min_final = np.inf

    while day < DAYS_PER_YEAR:
        period_val = days_on_by_period[min(cycle_idx, n_periods - 1)]
        online_days = int(max(1, round(np.clip(period_val, on_lo, on_hi))))

        conds = _average_conditions_over_period(monthly_conditions, day, online_days)
        start_htc = get_starting_htc(conds, shot_vol, acid_strength, shot_temp)
        total_decay = get_total_run_decay(conds, float(online_days))
        decay_slope = total_decay / online_days if online_days > 0 else 0.0
        flow = conds["avg_flow"]

        end_on = min(day + online_days, DAYS_PER_YEAR)
        actual_on = end_on - day
        t = np.arange(1, actual_on + 1, dtype=np.float64)
        htc_vals = np.maximum(0.0, start_htc - decay_slope * t)
        htc_arr[day:end_on] = htc_vals
        flow_arr[day:end_on] = flow
        if actual_on > 0:
            min_final = min(min_final, float(htc_vals[-1]))
        day = end_on

        day = min(day + offline_days, DAYS_PER_YEAR)
        cycle_idx += 1

    annual_avg_htc = float(htc_arr.mean())
    annual_throughput = float((flow_arr * 24.0).sum())
    min_final_htc = float(min_final) if min_final != np.inf else 0.0

    return annual_avg_htc, annual_throughput, min_final_htc


def simulate_year_by_period(
    monthly_conditions: dict,
    shot_vol: float,
    acid_strength: float,
    shot_temp: float,
    days_off: float,
    days_on_by_period: list,
    scheduling_limits: dict,
) -> pd.DataFrame:
    """
    Simulate a full calendar year where each on-period (cycle) has its own
    days_on value from days_on_by_period[i] (0-indexed by cycle number).

    Returns a DataFrame with columns:
        day, month, cycle, online, day_in_cycle, htc, flow_kl_h
    """
    on_lo, on_hi = scheduling_limits["days_online"]
    offline_days = int(max(1, round(np.clip(days_off, *scheduling_limits["days_offline"]))))
    n_periods = len(days_on_by_period)

    rows = []
    day = 0
    cycle_num = 0

    while day < DAYS_PER_YEAR:
        cycle_num += 1
        period_val = days_on_by_period[min(cycle_num - 1, n_periods - 1)]
        online_days = int(max(1, round(np.clip(period_val, on_lo, on_hi))))

        conds = _average_conditions_over_period(monthly_conditions, day, online_days)
        start_htc = get_starting_htc(conds, shot_vol, acid_strength, shot_temp)
        total_decay = get_total_run_decay(conds, float(online_days))
        cycle_slope = total_decay / online_days if online_days > 0 else 0.0

        for t in range(1, online_days + 1):
            if day >= DAYS_PER_YEAR:
                break
            m = int(_YEAR_MONTHS[day])
            rows.append({
                "day":          day + 1,
                "month":        m,
                "cycle":        cycle_num,
                "online":       True,
                "day_in_cycle": t,
                "htc":          max(0.0, start_htc - cycle_slope * t),
                "flow_kl_h":    float(monthly_conditions[m]["avg_flow"]),
            })
            day += 1

        for t in range(offline_days):
            if day >= DAYS_PER_YEAR:
                break
            m = int(_YEAR_MONTHS[day])
            rows.append({
                "day":          day + 1,
                "month":        m,
                "cycle":        cycle_num,
                "online":       False,
                "day_in_cycle": online_days + t + 1,
                "htc":          0.0,
                "flow_kl_h":    0.0,
            })
            day += 1

    return pd.DataFrame(rows)


# fast simulation - per-month days_on (optimisation inner loop - no DataFrame overhead)

def _simulate_fast(
    monthly_conditions: dict,
    shot_vol: float,
    acid_strength: float,
    shot_temp: float,
    days_off_raw: float,
    days_on_by_month: dict,
    scheduling_limits: dict,
) -> tuple[float, float, float]:
    """
    Vectorized simulation returning (annual_avg_htc, annual_throughput, min_final_htc).

    Pre-computes per-month model outputs (only 12 unique conditions) before the day
    loop to avoid redundant model calls. HTC within each online phase is vectorized.
    """
    on_lo, on_hi = scheduling_limits["days_online"]
    offline_days = int(max(1, round(np.clip(days_off_raw, *scheduling_limits["days_offline"]))))

    htc_arr = np.zeros(DAYS_PER_YEAR)
    flow_arr = np.zeros(DAYS_PER_YEAR)

    day = 0
    min_final = np.inf

    while day < DAYS_PER_YEAR:
        m = int(_YEAR_MONTHS[day])
        online_days = int(max(1, round(np.clip(days_on_by_month[m], on_lo, on_hi))))

        conds = _average_conditions_over_period(monthly_conditions, day, online_days)
        start_htc = get_starting_htc(conds, shot_vol, acid_strength, shot_temp)
        total_decay = get_total_run_decay(conds, float(online_days))
        decay_slope = total_decay / online_days if online_days > 0 else 0.0
        flow = conds["avg_flow"]

        end_on = min(day + online_days, DAYS_PER_YEAR)
        actual_on = end_on - day
        t = np.arange(1, actual_on + 1, dtype=np.float64)
        htc_vals = np.maximum(0.0, start_htc - decay_slope * t)
        htc_arr[day:end_on] = htc_vals
        flow_arr[day:end_on] = flow
        if actual_on > 0:
            min_final = min(min_final, float(htc_vals[-1]))
        day = end_on

        # Offline days: HTC stays zero (already initialised to zero by np.zeros)
        day = min(day + offline_days, DAYS_PER_YEAR)

    annual_avg_htc = float(htc_arr.mean())
    annual_throughput = float((flow_arr * 24.0).sum())
    min_final_htc = float(min_final) if min_final != np.inf else 0.0

    return annual_avg_htc, annual_throughput, min_final_htc


# average-conditions simulation (single fixed context)

def simulate_year_avg(
    conditions: dict,
    shot_vol: float,
    acid_strength: float,
    shot_temp: float,
    days_off: float,
    days_on: float,
    scheduling_limits: dict,
) -> pd.DataFrame:
    """
    Simulate a full calendar year using a single set of average plant conditions
    and a fixed online duration for every cycle.

    HTC(t) = max(0, start_htc - cycle_slope * t)   t = 1..online_days

    Returns a DataFrame with columns:
        day, month, cycle, online, day_in_cycle, htc, flow_kl_h
    """
    on_lo, on_hi = scheduling_limits["days_online"]
    offline_days = int(max(1, round(np.clip(days_off, *scheduling_limits["days_offline"]))))
    online_days = int(max(1, round(np.clip(days_on, on_lo, on_hi))))

    start_htc = get_starting_htc(conditions, shot_vol, acid_strength, shot_temp)
    total_decay = get_total_run_decay(conditions, float(online_days))
    cycle_slope = total_decay / online_days if online_days > 0 else 0.0
    flow = conditions["avg_flow"]

    rows = []
    day = 0
    cycle_num = 0

    while day < DAYS_PER_YEAR:
        cycle_num += 1
        for t in range(1, online_days + 1):
            if day >= DAYS_PER_YEAR:
                break
            rows.append({
                "day":          day + 1,
                "month":        int(_YEAR_MONTHS[day]),
                "cycle":        cycle_num,
                "online":       True,
                "day_in_cycle": t,
                "htc":          max(0.0, start_htc - cycle_slope * t),
                "flow_kl_h":    flow,
            })
            day += 1
        for t in range(offline_days):
            if day >= DAYS_PER_YEAR:
                break
            rows.append({
                "day":          day + 1,
                "month":        int(_YEAR_MONTHS[day]),
                "cycle":        cycle_num,
                "online":       False,
                "day_in_cycle": online_days + t + 1,
                "htc":          0.0,
                "flow_kl_h":    0.0,
            })
            day += 1

    return pd.DataFrame(rows)


def _simulate_fast_avg(
    conditions: dict,
    shot_vol: float,
    acid_strength: float,
    shot_temp: float,
    days_off_raw: float,
    days_on_raw: float,
    scheduling_limits: dict,
) -> tuple[float, float, float]:
    """
    Vectorized simulation with a single set of average conditions.
    Returns (annual_avg_htc, annual_throughput, min_final_htc).
    """
    on_lo, on_hi = scheduling_limits["days_online"]
    offline_days = int(max(1, round(np.clip(days_off_raw, *scheduling_limits["days_offline"]))))
    online_days = int(max(1, round(np.clip(days_on_raw, on_lo, on_hi))))

    start_htc = get_starting_htc(conditions, shot_vol, acid_strength, shot_temp)
    total_decay = get_total_run_decay(conditions, float(online_days))
    decay_slope = total_decay / online_days if online_days > 0 else 0.0
    flow = conditions["avg_flow"]

    htc_arr = np.zeros(DAYS_PER_YEAR)
    flow_arr = np.zeros(DAYS_PER_YEAR)
    day = 0
    min_final = np.inf

    while day < DAYS_PER_YEAR:
        end_on = min(day + online_days, DAYS_PER_YEAR)
        actual_on = end_on - day
        t = np.arange(1, actual_on + 1, dtype=np.float64)
        htc_vals = np.maximum(0.0, start_htc - decay_slope * t)
        htc_arr[day:end_on] = htc_vals
        flow_arr[day:end_on] = flow
        if actual_on > 0:
            min_final = min(min_final, float(htc_vals[-1]))
        day = end_on
        day = min(day + offline_days, DAYS_PER_YEAR)

    annual_avg_htc = float(htc_arr.mean())
    annual_throughput = float((flow_arr * 24.0).sum())
    min_final_htc = float(min_final) if min_final != np.inf else 0.0

    return annual_avg_htc, annual_throughput, min_final_htc


# optimisation

def optimise_htc_avg(
    variable_limits: dict,
    conditions: dict,
    scheduling_limits: dict,
) -> dict:
    """
    Maximise annual avg HTC using a single set of average plant conditions.

    Decision variables (5 total):
        [0] shot_vol, [1] acid_strength, [2] shot_temp, [3] days_off, [4] days_on
    """
    bounds_list = [
        variable_limits["vol"],
        variable_limits["strength"],
        variable_limits["temp"],
        scheduling_limits["days_offline"],
        scheduling_limits["days_online"],
    ]
    lo_flow, hi_flow = scheduling_limits["annual_flow_kl"]

    _sim_cache: dict[bytes, tuple[float, float, float]] = {}

    def _evaluate(x) -> tuple[float, float, float]:
        key = x.tobytes()
        if key not in _sim_cache:
            if len(_sim_cache) > 2000:
                _sim_cache.clear()
            _sim_cache[key] = _simulate_fast_avg(
                conditions, x[0], x[1], x[2], x[3], x[4], scheduling_limits,
            )
        return _sim_cache[key]

    constraints = [
        NonlinearConstraint(lambda x: _evaluate(x)[1], lo_flow, hi_flow),
        NonlinearConstraint(lambda x: _evaluate(x)[2], MIN_FINAL_HTC, np.inf),
    ]

    print("  Running global search (differential_evolution)...", flush=True)
    result = differential_evolution(
        lambda x: -_evaluate(x)[0],
        bounds=bounds_list,
        constraints=constraints,
        maxiter=150,
        tol=1e-4,
        seed=42,
        popsize=6,
        polish=False,
        init="latinhypercube",
    )

    shot_vol, acid_strength, shot_temp, days_off, days_on = result.x
    year_df = simulate_year_avg(
        conditions, shot_vol, acid_strength, shot_temp,
        days_off, days_on, scheduling_limits,
    )
    metrics = year_metrics(year_df)

    flow_val = float((year_df[year_df["online"]]["flow_kl_h"] * 24).sum())
    flow_ok = lo_flow <= flow_val <= hi_flow
    htc_ok = metrics["min_final_htc"] >= MIN_FINAL_HTC

    return {
        "success":       flow_ok and htc_ok,
        "data":          year_df,
        "year_df":       year_df,
        "shot_vol":      shot_vol,
        "acid_strength": acid_strength,
        "shot_temp":     shot_temp,
        "days_off":      days_off,
        "days_on":       days_on,
        **metrics,
    }


def optimise_htc_by_period(
    variable_limits: dict,
    monthly_conditions: dict,
    scheduling_limits: dict,
) -> dict:
    """
    Maximise annual avg HTC by optimising acid shot parameters, days_off, and
    per-cycle online durations (one days_on value per on-period in the year).

    N_MAX_PERIODS = floor(365 / (min_on + min_off)) is the maximum number of
    cycles possible; each gets its own days_on decision variable.

    Decision variables (5 + N_MAX_PERIODS total):
        [0] shot_vol, [1] acid_strength, [2] shot_temp, [3] days_off,
        [4..4+N-1] days_on for periods 1..N
    """
    on_lo, on_hi = scheduling_limits["days_online"]
    off_lo, _ = scheduling_limits["days_offline"]
    n_periods = int(DAYS_PER_YEAR // (on_lo + off_lo))

    bounds_list = [
        variable_limits["vol"],
        variable_limits["strength"],
        variable_limits["temp"],
        scheduling_limits["days_offline"],
    ] + [scheduling_limits["days_online"]] * n_periods

    lo_flow, hi_flow = scheduling_limits["annual_flow_kl"]

    def _unpack(x) -> tuple:
        shot_vol, acid_strength, shot_temp, days_off = x[0], x[1], x[2], x[3]
        days_on_by_period = list(x[4:4 + n_periods])
        return shot_vol, acid_strength, shot_temp, days_off, days_on_by_period

    _sim_cache: dict[bytes, tuple[float, float, float]] = {}

    def _evaluate(x) -> tuple[float, float, float]:
        key = x.tobytes()
        if key not in _sim_cache:
            if len(_sim_cache) > 2000:
                _sim_cache.clear()
            shot_vol, acid_strength, shot_temp, days_off, days_on_by_period = _unpack(x)
            _sim_cache[key] = _simulate_fast_by_period(
                monthly_conditions, shot_vol, acid_strength, shot_temp,
                days_off, days_on_by_period, scheduling_limits,
            )
        return _sim_cache[key]

    constraints = [
        NonlinearConstraint(lambda x: _evaluate(x)[1], lo_flow, hi_flow),
        NonlinearConstraint(lambda x: _evaluate(x)[2], MIN_FINAL_HTC, np.inf),
    ]

    print(f"  Running global search (differential_evolution, {4 + n_periods} vars)...", flush=True)
    result = differential_evolution(
        lambda x: -_evaluate(x)[0],
        bounds=bounds_list,
        constraints=constraints,
        maxiter=150,
        tol=1e-4,
        seed=42,
        popsize=6,
        polish=False,
        init="latinhypercube",
    )

    shot_vol, acid_strength, shot_temp, days_off, days_on_by_period = _unpack(result.x)
    year_df = simulate_year_by_period(
        monthly_conditions, shot_vol, acid_strength, shot_temp,
        days_off, days_on_by_period, scheduling_limits,
    )
    metrics = year_metrics(year_df)

    flow_val = float((year_df[year_df["online"]]["flow_kl_h"] * 24).sum())
    flow_ok = lo_flow <= flow_val <= hi_flow
    htc_ok = metrics["min_final_htc"] >= MIN_FINAL_HTC

    actual_n_cycles = int(year_df["cycle"].max())
    used_days_on = [
        float(np.clip(days_on_by_period[min(i, n_periods - 1)], on_lo, on_hi))
        for i in range(actual_n_cycles)
    ]

    return {
        "success":            flow_ok and htc_ok,
        "data":               year_df,
        "year_df":            year_df,
        "shot_vol":           shot_vol,
        "acid_strength":      acid_strength,
        "shot_temp":          shot_temp,
        "days_off":           days_off,
        "days_on":            float(np.mean(used_days_on)),
        "days_on_by_period":  days_on_by_period,
        **metrics,
    }


def optimise_htc_monthly(
    variable_limits: dict,
    monthly_conditions: dict,
    scheduling_limits: dict,
) -> dict:
    """
    Maximise annual avg HTC (including offline zeros) by optimising acid shot
    parameters, days_off, and per-month online durations.

    Decision variables (16 total):
        [0] shot_vol, [1] acid_strength, [2] shot_temp, [3] days_off,
        [4..15] days_on for months Jan-Dec

    Uses differential_evolution for global search across the full bounds space.
    """
    on_bounds = scheduling_limits["days_online"]

    bounds_list = [
        variable_limits["vol"],
        variable_limits["strength"],
        variable_limits["temp"],
        scheduling_limits["days_offline"],
    ] + [on_bounds] * 12

    lo_flow, hi_flow = scheduling_limits["annual_flow_kl"]

    def _unpack(x) -> tuple:
        shot_vol, acid_strength, shot_temp, days_off = x[0], x[1], x[2], x[3]
        days_on_by_month = {m: x[3 + m] for m in range(1, 13)}
        return shot_vol, acid_strength, shot_temp, days_off, days_on_by_month

    # Cache results to avoid re-running the simulation when scipy calls objective
    # and constraint functions separately for the same x vector.
    _sim_cache: dict[bytes, tuple[float, float, float]] = {}

    def _evaluate(x) -> tuple[float, float, float]:
        key = x.tobytes()
        if key not in _sim_cache:
            if len(_sim_cache) > 2000:
                _sim_cache.clear()
            shot_vol, acid_strength, shot_temp, days_off, days_on_by_month = _unpack(x)
            _sim_cache[key] = _simulate_fast(
                monthly_conditions, shot_vol, acid_strength, shot_temp,
                days_off, days_on_by_month, scheduling_limits,
            )
        return _sim_cache[key]

    def objective(x):
        return -_evaluate(x)[0]  # maximise annual avg HTC

    def _flow_val(x):
        return _evaluate(x)[1]

    def _final_htc_val(x):
        return _evaluate(x)[2]

    constraints = [
        NonlinearConstraint(_flow_val, lo_flow, hi_flow),
        NonlinearConstraint(_final_htc_val, MIN_FINAL_HTC, np.inf),
    ]

    print("  Running global search (differential_evolution)...", flush=True)
    result = differential_evolution(
        objective,
        bounds=bounds_list,
        constraints=constraints,
        maxiter=150,
        tol=1e-4,
        seed=42,
        popsize=6,
        polish=False,
        init="latinhypercube",
    )

    shot_vol, acid_strength, shot_temp, days_off, days_on_by_month = _unpack(result.x)
    year_df = simulate_year(
        monthly_conditions, shot_vol, acid_strength, shot_temp,
        days_off, days_on_by_month, scheduling_limits,
    )
    metrics = year_metrics(year_df)

    flow_val = float((year_df[year_df["online"]]["flow_kl_h"] * 24).sum())
    flow_ok = lo_flow <= flow_val <= hi_flow
    htc_ok = metrics["min_final_htc"] >= MIN_FINAL_HTC
    is_success = flow_ok and htc_ok

    avg_days_on = float(np.mean([
        np.clip(days_on_by_month[m], *scheduling_limits["days_online"])
        for m in range(1, 13)
    ]))

    return {
        "success":          is_success,
        "data":             year_df,
        "year_df":          year_df,
        "shot_vol":         shot_vol,
        "acid_strength":    acid_strength,
        "shot_temp":        shot_temp,
        "days_off":         days_off,
        "days_on":          avg_days_on,
        "days_on_by_month": days_on_by_month,
        **metrics,
    }


# reporting

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def print_monthly_conditions(monthly_conditions: dict) -> None:
    print(f"\nMonthly Mean Plant Conditions ({HEATER_UNIT}, online periods):")
    print(f"  {'Month':>5}  {'Flow (kL/h)':>12}  {'Solids (g/L)':>13}  "
          f"{'Temp (C)':>10}  {'MaxHT (g/L)':>12}  {'Si:Ca':>7}")
    for m in range(1, 13):
        c = monthly_conditions[m]
        print(f"  {MONTH_NAMES[m-1]:>5}  {c['avg_flow']:>12.1f}  {c['avg_solids']:>13.1f}  "
              f"{c['start_temp']:>10.2f}  {c['maxht_dose']:>12.2f}  {c['silica_ratio']:>7.4f}")


def print_decay_rates(decay_df: pd.DataFrame) -> None:
    if decay_df.empty:
        return
    print("\nHistorical Decay Rates per Online Period (observed vs model-predicted):")
    print(f"  {'ID':>4}  {'Start':>12}  {'Mo':>3}  {'Days':>5}  "
          f"{'Obs slope':>10}  {'Mdl slope':>10}  {'R^2':>5}  {'Solids':>7}  {'Si:Ca':>6}")
    for _, r in decay_df.iterrows():
        ms = f"{r['model_slope']:>10.2f}" if pd.notna(r["model_slope"]) else f"{'N/A':>10}"
        print(
            f"  {int(r['regime_id']):>4}  {str(r['start']):>12}  "
            f"{MONTH_NAMES[int(r['month'])-1]:>3}  {r['days_on']:>5.1f}  "
            f"{r['observed_slope']:>10.2f}  {ms}  {r['r2']:>5.3f}  "
            f"{r['mean_solids']:>7.1f}  {r['mean_silica']:>6.4f}"
        )
    obs = decay_df["observed_slope"].dropna()
    mdl = decay_df["model_slope"].dropna()
    print(f"\n  Mean observed slope:    {obs.mean():>8.2f} W/m^2K/day")
    print(f"  Mean model-pred slope:  {mdl.mean():>8.2f} W/m^2K/day")


def print_results(res: dict, variable_limits: dict, scheduling_limits: dict, df_actual: pd.DataFrame | None = None) -> None:
    on_lo, on_hi = scheduling_limits["days_online"]
    print("\nOptimised Shot Parameters:")
    print(f"    Shot Volume:        {res['shot_vol']:.2f} kL"
          f"   (range {variable_limits['vol'][0]:.2f}-{variable_limits['vol'][1]:.2f})")
    print(f"    Acid Strength:      {res['acid_strength']:.4f} t/kL"
          f"   (range {variable_limits['strength'][0]:.4f}-{variable_limits['strength'][1]:.4f})")
    print(f"    Shot Temp:          {res['shot_temp']:.1f} C"
          f"   (range {variable_limits['temp'][0]:.1f}-{variable_limits['temp'][1]:.1f})")
    print(f"    Days Offline:       {res['days_off']:.1f} days"
          f"   (range {scheduling_limits['days_offline'][0]}-{scheduling_limits['days_offline'][1]})")

    print(f"\nOptimised Days Online per Month  (range {on_lo}-{on_hi}):")
    days_on_by_month = res["days_on_by_month"]
    print(f"  {'Month':>5}  {'Days Online':>11}")
    for m in range(1, 13):
        print(f"  {MONTH_NAMES[m-1]:>5}  {days_on_by_month[m]:>11.1f}")
    avg_on = np.mean(list(days_on_by_month.values()))
    print(f"  {'Avg':>5}  {avg_on:>11.1f}")

    print("\nAnnual HTC Outcomes:")
    print(f"    Annual avg HTC (incl. offline):  {res['annual_avg_htc']:.1f}  W/m^2K")
    print(f"    Annual avg HTC (online only):    {res['avg_htc_online']:.1f}  W/m^2K")
    print(f"    Avg startup HTC (post-acid):     {res['avg_start_htc']:.1f}  W/m^2K")
    print(f"    Avg end-of-run HTC:              {res['avg_final_htc']:.1f}  W/m^2K")
    print(f"    Min end-of-run HTC (any cycle):  {res['min_final_htc']:.1f}  W/m^2K")
    
    if df_actual is not None:
        actual_avg_htc = float(df_actual["htc"].fillna(0.0).mean())
        print(f"    Actual avg HTC (16A history):    {actual_avg_htc:.1f}  W/m^2K")
    print(f"    Online days / year:              {res['online_days']}")
    print(f"    Number of cycles:                {res['n_cycles']}")

    print("\nFlow / Throughput:")
    print(f"    Annual throughput:   {res['annual_throughput']:>12,.0f}  kL/year")
    print(f"    Min target:          {scheduling_limits['annual_flow_kl'][0]:>12,.0f}  kL/year")
    print(f"    Max target:          {scheduling_limits['annual_flow_kl'][1]:>12,.0f}  kL/year")


def print_results_by_period(res: dict, variable_limits: dict, scheduling_limits: dict, df_actual: pd.DataFrame | None = None) -> None:
    on_lo, on_hi = scheduling_limits["days_online"]
    print("\nOptimised Shot Parameters:")
    print(f"    Shot Volume:        {res['shot_vol']:.2f} kL"
          f"   (range {variable_limits['vol'][0]:.2f}-{variable_limits['vol'][1]:.2f})")
    print(f"    Acid Strength:      {res['acid_strength']:.4f} t/kL"
          f"   (range {variable_limits['strength'][0]:.4f}-{variable_limits['strength'][1]:.4f})")
    print(f"    Shot Temp:          {res['shot_temp']:.1f} C"
          f"   (range {variable_limits['temp'][0]:.1f}-{variable_limits['temp'][1]:.1f})")
    print(f"    Days Offline:       {res['days_off']:.1f} days"
          f"   (range {scheduling_limits['days_offline'][0]}-{scheduling_limits['days_offline'][1]})")

    n_cycles = res["n_cycles"]
    days_on_by_period = res["days_on_by_period"]
    n_periods = len(days_on_by_period)
    print(f"\nOptimised Days Online per On-Period  (range {on_lo}-{on_hi}, {n_cycles} cycles occurred):")
    print(f"  {'Period':>7}  {'Days Online':>11}")
    for i in range(n_cycles):
        val = float(np.clip(days_on_by_period[min(i, n_periods - 1)], on_lo, on_hi))
        print(f"  {i + 1:>7}  {val:>11.1f}")
    print(f"  {'Avg':>7}  {res['days_on']:>11.1f}")

    print("\nAnnual HTC Outcomes:")
    print(f"    Annual avg HTC (incl. offline):  {res['annual_avg_htc']:.1f}  W/m^2K")
    print(f"    Annual avg HTC (online only):    {res['avg_htc_online']:.1f}  W/m^2K")
    print(f"    Avg startup HTC (post-acid):     {res['avg_start_htc']:.1f}  W/m^2K")
    print(f"    Avg end-of-run HTC:              {res['avg_final_htc']:.1f}  W/m^2K")
    print(f"    Min end-of-run HTC (any cycle):  {res['min_final_htc']:.1f}  W/m^2K")

    if df_actual is not None:
        actual_avg_htc = float(df_actual["htc"].fillna(0.0).mean())
        print(f"    Actual avg HTC (16A history):    {actual_avg_htc:.1f}  W/m^2K")
    print(f"    Online days / year:              {res['online_days']}")
    print(f"    Number of cycles:                {res['n_cycles']}")

    print("\nFlow / Throughput:")
    print(f"    Annual throughput:   {res['annual_throughput']:>12,.0f}  kL/year")
    print(f"    Min target:          {scheduling_limits['annual_flow_kl'][0]:>12,.0f}  kL/year")
    print(f"    Max target:          {scheduling_limits['annual_flow_kl'][1]:>12,.0f}  kL/year")


# plotting

def plot_monthly_conditions(monthly_conditions: dict) -> None:
    months = list(range(1, 13))
    labels = MONTH_NAMES

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"Monthly Plant Conditions",
        fontsize=16,
    )
    axes = axes.flatten()

    specs = [
        # ("avg_flow",     "Flow (kL/h)",        "steelblue"),
        ("avg_solids",   "Liquor Solids (g/L)", "#2196F3AB"),
        # ("start_temp",   "Outlet Temp (C)",     "firebrick"),
        # ("maxht_dose",   "MaxHT Dose (g/L)",    "purple"),
        ("silica_ratio", "Si:Caustic Ratio",    "#2196F3AB"),
    ]
    x = list(range(len(months)))
    for ax, (key, ylabel, colour) in zip(axes, specs):
        vals = [monthly_conditions[m][key] for m in months]
        ax.plot(x, vals, color=colour, linewidth=2, marker="o", markersize=5, markeredgewidth=1.5, markeredgecolor=colour)
        ax.fill_between(x, vals, alpha=0.08, color=colour)
        ax.set_title(ylabel, fontsize=14, pad=6)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=12, rotation=45, ha="right")
        y_min, y_max = min(vals), max(vals)
        padding = (y_max - y_min) * 0.15 if y_max != y_min else abs(y_max) * 0.1 or 1
        ax.set_ylim(y_min - padding, y_max + padding)
        ax.grid(axis="y", color="lightgrey", linewidth=0.5, linestyle="--")
        ax.grid(axis="x", color="lightgrey", linewidth=0.3, linestyle=":")
        ax.set_facecolor("white")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.tight_layout()
    save_path = PLOT_DIR / f"monthly_plant_conditions.png"
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Monthly Condition Plot saved to: {save_path}")


# main

if __name__ == "__main__":

    from linear_models_optimisation import (
        _pct_range,
        get_starting_htc,
        get_total_run_decay,
        plot_year_htc,
    )

    df_16a = _load_16a_raw()

    monthly_conditions = build_monthly_conditions(df_16a)

    plot_monthly_conditions(monthly_conditions)

    try:
        import alumina_optimisation.data_structs as site_data
        site_data.load_global_data_structs()
        asf = site_data.ACID_SHOT_DF.copy()
        asf["shot_start_time"] = pd.to_datetime(asf["shot_start_time"])
        asf = asf[asf["shot_start_time"] >= "2025-01-01"]
    except ImportError as e:
        print(f"CRITICAL: Could not load acid shot data. {e}")
        sys.exit(1)

    variable_limits = {
        "vol":      _pct_range(asf["shot_volume_kl"]),
        "strength": _pct_range(asf["start_strength_t_per_kl"]),
        "temp":     _pct_range(asf["mean_acid_shot_temp_c"]),
    }

    print(f"\n--- Optimising for {HEATER_UNIT} "
          f"(Per-Period Scheduling, Linear Decay) ---")
    print(f"    Plant conditions are averaged over each on-period's calendar span.")
    print(f"    Days-online varies by on-period (cycle number)")
    res = optimise_htc_by_period(variable_limits, monthly_conditions, SCHEDULING_LIMITS_FIXED)

    if res["success"]:
        print_results_by_period(res, variable_limits, SCHEDULING_LIMITS_FIXED, df_actual=df_16a)
        plot_year_htc(res, HEATER_UNIT, df_raw=df_16a,
                      optimisation_type="Optimisation - Per-Period Actual Conditions",
                      optimisation_id="linear_actual_conditions")
    else:
        print("Optimisation failed to converge.")
        print("  Try widening SCHEDULING_LIMITS_FIXED bounds.")
        print_results_by_period(res, variable_limits, SCHEDULING_LIMITS_FIXED, df_actual=df_16a)
