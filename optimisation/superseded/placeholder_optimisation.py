"""
HTC maximisation function for D2 Heater Representative Model

Models:
    Max HTC_(j,t)   = B0_j + B1*Flow + B2*ShotConc + B3*SiSolids + eps
    Decay HTC_(j,t) = B0_j + B1*Temp + B2*MaxHTDose + B3*SilicaConc + B4*Flow + eps

@author: N-Hearn w/ help from good ol' Claude
Created 23/03/2026
"""

# Imports
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Define constants and parameters
# Max HTC model parameters
B0_max = 1300   # Heater-specific intercept
B1_max = 15    # Flow rate coefficient
B2_max = 80    # Shot concentration coeff
B3_max = -120   # Silica solids coefficient

# Decay HTC model parameters
B0_decay = -30
B1_decay = 0.08
B2_decay = -0.15
B3_decay = 0.05
B4_decay = -0.10


# General variables
DAYS_IN_YEAR = 365

# Bounds for decision variables
BOUNDS = {
    "flow":      (5.0, 25.0),   # m3/h ?
    "shot_conc": (0.1, 1.5),    # mg/L ?
    "si_solids": (0.01, 0.5),   # mg/L ?
    "temp":      (40.0, 80.0),  # DEGC
    "ht_dose":   (1.0, 10.0),   # mg/L ?
    "si_conc":   (5.0, 80.0),   # mg/L ?
    "days_on":   (5, 180),      # days per cycle online - will be limited by min HTC constraint
    "days_off":   (3, 10),       # days per cycle offline - must allow 2 additional days for isolation and startup and 4 hrs for shot
    "htc_floor":  (200, 1200),    # W/m2K minimum HTC to trigger shutdown/acid shot
    "total_flow": (1000, 300000),  # m3 per year - total volume processed annually
}

# Model Functions


def max_htc(flow, shot_conc, si_solids):
    """Initial HTC immediately after clean or heater replacement (W/m2K)."""
    return (B0_max
            + B1_max * flow
            + B2_max * shot_conc
            + B3_max * si_solids)


def decay_rate(temp, ht_dose, si_conc, flow):
    """
    Daily HTC decay rate (W/m2K per day).
    Negative - HTC falls
    """
    decay_rate = (B0_decay
                  + B1_decay * temp
                  + B2_decay * ht_dose
                  + B3_decay * si_conc
                  + B4_decay * flow)
    return min(decay_rate, 0)  # Ensure decay is not positive


def htc_at_time(t_days, flow, shot_conc, si_solids, temp, ht_dose, si_conc):
    """
    HTC at t_days elapsed since startup.
    t_days = 0, HTC_max (first day online, no decay yet)
    t_days = 1, HTC_max + 1 day of decay
    """
    htc0 = max_htc(flow, shot_conc, si_solids)
    decay = decay_rate(temp, ht_dose, si_conc, flow)
    return htc0 + decay * t_days


def days_until_floor(flow, shot_conc, si_solids, temp, ht_dose, si_conc, htc_floor):
    """
    Number of full online days before HTC would fall to or below htc_floor.
    HTC(t) = htc0 + decay * t so, t_floor = (htc_floor - htc0) / decay
    """
    htc0  = max_htc(flow, shot_conc, si_solids)
    decay = decay_rate(temp, ht_dose, si_conc, flow)
  
    t_floor = (htc_floor - htc0) / decay  # positive because decay < 0

    return max(1, int(np.floor(t_floor)))
 
 
def avg_htc_annual(flow, shot_conc, si_solids, temp, ht_dose, si_conc,
                   days_off, htc_floor):
    """
    Annual average HTC (entire 365-day year, offline periods = 0),
    calculated as the mean of the simulated daily HTC values.
    """
    df = simulate_year(flow, shot_conc, si_solids, temp, ht_dose, si_conc,
                       days_off, htc_floor)
    return df["htc"].mean()

# Year Simulation


def simulate_year(flow, shot_conc, si_solids, temp, ht_dose, si_conc,
                  days_off, htc_floor):
    """
    Simulate daily HTC over a 365-day year using repeating on/off cycles.
 
    Each cycle:
      - Heater runs online until HTC decays to htc_floor (acid shot triggered).
      - Heater is offline for days_off days (isolation + acid shot + startup).
      - On next startup HTC resets to HTC_max.
 
    Returns a DataFrame with columns:
        day, cycle, day_in_cycle, online, htc, htc_max
    """
    days_off = int(round(days_off))
    days_on  = days_until_floor(flow, shot_conc, si_solids,
                                temp, ht_dose, si_conc, htc_floor)
 
    records = []
    day     = 0
    cycle   = 0
 
    while day < DAYS_IN_YEAR:
        cycle += 1
 
        # Online phase: run until HTC floor is reached
        days_online_actual = 0
        for d in range(days_on):
            if day >= DAYS_IN_YEAR:
                break
            htc = max(htc_at_time(d, flow, shot_conc, si_solids,
                                  temp, ht_dose, si_conc), 0)
            records.append({
                "day":          day + 1,
                "cycle":        cycle,
                "day_in_cycle": d + 1,
                "online":       True,
                "htc":          htc,
                "htc_max":      max_htc(flow, shot_conc, si_solids),
            })
            day += 1
            days_online_actual += 1
 
        # Offline phase:
        for d in range(days_off):
            if day >= DAYS_IN_YEAR:
                break
            records.append({
                "day":          day + 1,
                "cycle":        cycle,
                "day_in_cycle": days_online_actual + d + 1,
                "online":       False,
                "htc":          0,
                "htc_max":      max_htc(flow, shot_conc, si_solids),
            })
            day += 1
 
    df = pd.DataFrame(records)
 
    # Cumulative average HTC over the entire year (offline days counted as 0)
    df["cum_avg_htc"] = df["htc"].expanding().mean()
 
    return df

# Optimisation function


def optimise_htc():
    """
    Jointly optimise operating conditions, offline duration, and HTC floor to
    maximise average HTC across the entire year.
 
    Decision variables:
        x = [flow, shot_conc, si_solids, temp, ht_dose, si_conc,
             days_off, htc_floor]
    """
 
    def objective(x):
        flow, shot_conc, si_solids, temp, ht_dose, si_conc, days_off, htc_floor = x
        return -avg_htc_annual(flow, shot_conc, si_solids,
                               temp, ht_dose, si_conc, days_off, htc_floor)
 
    def constraint_cycle_fits(x):
        """At least one full cycle must fit in the year."""
        flow, shot_conc, si_solids, temp, ht_dose, si_conc, days_off, htc_floor = x
        days_on = days_until_floor(flow, shot_conc, si_solids,
                                   temp, ht_dose, si_conc, htc_floor)
        return DAYS_IN_YEAR - (days_on + int(round(days_off)))
 
    def constraint_total_flow(x):
        """Total flow processed annually must be within bounds."""
        flow, shot_conc, si_solids, temp, ht_dose, si_conc, days_off, htc_floor = x
        min_flow, max_flow = BOUNDS["total_flow"]
 
        days_on  = days_until_floor(flow, shot_conc, si_solids,
                                    temp, ht_dose, si_conc, htc_floor)
        days_off_int     = int(round(days_off))
        cycle_length     = days_on + days_off_int
        complete_cycles  = DAYS_IN_YEAR // cycle_length
        remaining_days   = DAYS_IN_YEAR %  cycle_length
        online_days_year = complete_cycles * days_on
        if remaining_days >= days_on:
            online_days_year += days_on
        else:
            online_days_year += remaining_days
 
        total_flow_processed = flow * online_days_year * 24
        return min(total_flow_processed - min_flow,
                   max_flow - total_flow_processed)
 
    constraints = [
        {"type": "ineq", "fun": constraint_cycle_fits},
        {"type": "ineq", "fun": constraint_total_flow},
    ]
 
    bounds_list = [
        BOUNDS["flow"],
        BOUNDS["shot_conc"],
        BOUNDS["si_solids"],
        BOUNDS["temp"],
        BOUNDS["ht_dose"],
        BOUNDS["si_conc"],
        BOUNDS["days_off"],
        BOUNDS["htc_floor"],
    ]
 
    x0 = [np.mean(b) for b in bounds_list]
 
    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds_list,
        constraints=constraints,
        options={"ftol": 1e-8, "maxiter": 10000},
    )
 
    (flow_opt, shot_opt, si_sol_opt, temp_opt,
     dose_opt, si_conc_opt, days_off_opt, htc_floor_opt) = result.x
 
    days_off_opt   = int(round(days_off_opt))
    htc_floor_opt  = float(htc_floor_opt)
    days_on_opt    = days_until_floor(flow_opt, shot_opt, si_sol_opt,
                                      temp_opt, dose_opt, si_conc_opt,
                                      htc_floor_opt)
 
    htc0_opt   = max_htc(flow_opt, shot_opt, si_sol_opt)
    decay_opt  = decay_rate(temp_opt, dose_opt, si_conc_opt, flow_opt)
 
    df_year = simulate_year(flow_opt, shot_opt, si_sol_opt, temp_opt,
                            dose_opt, si_conc_opt, days_off_opt, htc_floor_opt)
 
    n_cycles      = df_year["cycle"].max()
    online_days   = int(df_year["online"].sum())
    offline_days  = int((~df_year["online"]).sum())
    online_hours  = online_days * 24
    total_flow_processed = flow_opt * online_hours
 
    avg_htc_annual_sim  = df_year["htc"].mean()
    avg_htc_online_only = df_year.loc[df_year["online"], "htc"].mean()
    acid_shots          = df_year.loc[~df_year["online"], "cycle"].nunique()
 
    return {
        # Operating conditions
        "flow":        flow_opt,
        "shot_conc":   shot_opt,
        "si_solids":   si_sol_opt,
        "temp":        temp_opt,
        "ht_dose":     dose_opt,
        "si_conc":     si_conc_opt,
        # Operation strategy
        "days_on":     days_on_opt,
        "days_off":    days_off_opt,
        "htc_floor":   htc_floor_opt,
        "n_cycles":    n_cycles,
        "online_days": online_days,
        "offline_days":offline_days,
        "acid_shots":  acid_shots,
        # Flow outputs
        "online_hours":          online_hours,
        "total_flow_processed":  total_flow_processed,
        # HTC outputs
        "HTC_max":              htc0_opt,
        "decay_rate":           decay_opt,
        "avg_HTC_annual":       avg_htc_annual_sim,
        "avg_HTC_online_only":  avg_htc_online_only,
        "converged":            result.success,
        "year_df":              df_year,
    }


# Run optimisation
print("Optimising HTC over 365-day year...\n")
res = optimise_htc()
print(f"Converged: {res['converged']}")
 
print("Optimal Operating Conditions:")
print(f"    Flow rate:      {res['flow']:.2f}  m³/h")
print(f"    Shot conc:      {res['shot_conc']:.3f} kg/m³")
print(f"    Silica solids:  {res['si_solids']:.3f} g/L")
print(f"    Temperature:    {res['temp']:.1f}  °C")
print(f"    Max HT dose:    {res['ht_dose']:.2f}  kWh/m³")
print(f"    Silica conc:    {res['si_conc']:.1f}  mg/L")
print(f"\nOptimal Operation Strategy:")
print(f"    HTC floor (acid shot trigger): {res['htc_floor']:.1f}  W/m²K")
print(f"    Days online:    {res['days_on']}  days/cycle")
print(f"    Days offline:   {res['days_off']}  days/cycle")
print(f"    Cycles/year:    {res['n_cycles']}")
print(f"    Total online:   {res['online_days']}  days")
print(f"    Total offline:  {res['offline_days']}  days")
print(f"    Acid shots:     {res['acid_shots']}")
print(f"\nFlow Metrics:")
print(f"    Online hours:   {res['online_hours']}  hours/year")
print(f"    Processed:      {res['total_flow_processed']:.0f}  m³/year")
print(f"    Target range:   {BOUNDS['total_flow'][0]:.0f} - {BOUNDS['total_flow'][1]:.0f}  m³/year")
print(f"\nHTC Outputs:")
print(f"    Max HTC:        {res['HTC_max']:.1f}  W/m²K")
print(f"    Decay rate:     {res['decay_rate']:.3f} W/m²K/day")
print(f"    Annual avg HTC (full year):     {res['avg_HTC_annual']:.1f}  W/m²K")
print(f"    Annual avg HTC (online only):   {res['avg_HTC_online_only']:.1f}  W/m²K")

# Plots

df         = res["year_df"]
online_df  = df[df["online"]]
htc_floor  = res["htc_floor"]
 
sns.set_theme(style="whitegrid", palette="Set2")

# %% Plot 1: HTC profile + cumulative average over the year
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
ax = axes[0]

# Shade offline periods
for _, grp in df.groupby("cycle"):
    off = grp[~grp["online"]]
    if len(off):
        ax.axvspan(off["day"].iloc[0], off["day"].iloc[-1],
                   alpha=0.12, color="gray")

ax.plot(df["day"], df["htc"],
        lw=1.5, color="steelblue", label="HTC", alpha=0.9)

ax.axhline(htc_floor, color="tomato", ls="--", lw=1.5,
           label=f"HTC floor ({htc_floor:.0f} W/m²K)")

# Mark cycle start (day_in_cycle == 1)
startups = online_df[online_df["day_in_cycle"] == 1]
ax.scatter(startups["day"], startups["htc"],
           s=50, zorder=5, label="Startup")
 
# Mark last online day of each cycle
last_online = (online_df
               .groupby("cycle")
               .apply(lambda g: g.loc[g["day_in_cycle"].idxmax()])
               .reset_index(drop=True))
ax.scatter(last_online["day"], last_online["htc"],
           s=50, zorder=5, label="Shutdown")
 
ax.set_ylabel("HTC (W/m²K)")
ax.set_title(
    f"Annual HTC Profile  |  {res['days_on']} days on / {res['days_off']} days off  "
    f"|  {res['n_cycles']} cycles  |  {res['online_days']} online days"
)
ax.legend(loc="lower right", fontsize=9)
ax.text(0.01, 0.05, f"Grey = offline\n(assumed acid shot)", transform=ax.transAxes,
        fontsize=9, color="gray", va="bottom")
ax.set_ylim(bottom=0)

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


# %% Plot 2: single cycle profile
t_single   = np.arange(0, res["days_on"])
htc_single = htc_at_time(t_single,
                         res["flow"], res["shot_conc"], res["si_solids"],
                         res["temp"], res["ht_dose"], res["si_conc"])
 
fig, ax = plt.subplots(figsize=(9, 5))
 
ax.plot(t_single, htc_single, lw=2.5, color="steelblue",
        label="HTC during online run")
ax.axhline(htc_floor, color="tomato", ls="--", lw=1.5,
           label=f"HTC floor ({htc_floor:.0f} W/m²K)")
ax.axhline(np.mean(htc_single), color="steelblue", ls=":", lw=1.5,
           label=f"Cycle avg HTC ({np.mean(htc_single):.0f} W/m²K)")
ax.axvspan(res["days_on"], res["days_on"] + res["days_off"],
           alpha=0.12, color="gray",
           label=f"Offline ({res['days_off']} days)")
 
ax.set_xlim(0, res["days_on"] + res["days_off"])
ax.set_xlabel("Day in cycle")
ax.set_ylabel("HTC (W/m²K)")
ax.set_title(
    f"Single Cycle Profile  |  {res['days_on']} days on, acid shot, then "
    f"{res['days_off']} days off")
ax.legend()
plt.tight_layout()
plt.show()
