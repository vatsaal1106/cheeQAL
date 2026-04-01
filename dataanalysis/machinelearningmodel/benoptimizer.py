"""
Acid-shot strategy optimiser — XGBoost-driven HTC decay model

Trained on HP Train A heaters (16A / 17A / 18A / 19A).

Decision variables
    htc_floor  (W/m²K) : acid-shot trigger – heater offline when HTC ≤ floor
    days_off   (days)  : offline duration per acid-shot cycle

Objective : maximise annual-average HTC (full 365-day year, offline periods = 0)

Key design choices
    - Trajectories come from XGBoost *fitted values* on historical regimes,
      so they represent real observed decay shapes.
    - htc_floor upper bound is capped at the 25th-percentile of trajectory
      starting values, guaranteeing ≥25 % of trajectories are always eligible
      during simulation (prevents the degenerate all-offline solution).
    - Cycle-profile plot uses the mean of *eligible* trajectories (those
      starting above the optimal floor), so the plot always shows a meaningful
      decay curve.
"""

import sys
import pathlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import differential_evolution

# ── project root ─────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'dataanalysis'))

from bensmodel import fit_xgb_scope, HEATER_GROUPS

# ── constants ─────────────────────────────────────────────────────────────────
SCOPE_NAME   = 'hp_train_a'
DAYS_IN_YEAR = 365
SEED_HTC_MIN = 50.0          # discard regime trajectories whose start HTC ≤ this
FLOOR_CAP_PCT = 25           # htc_floor upper bound = this percentile of seed starts
MIN_TRAJ_LEN  = 3            # discard trajectories shorter than this

OUT_DIR = ROOT / 'data' / 'processed'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Train XGBoost ──────────────────────────────────────────────────────────
print(f'Training XGBoost model (scope: {SCOPE_NAME})...')
scope_result = fit_xgb_scope(HEATER_GROUPS[SCOPE_NAME], SCOPE_NAME)
model = scope_result['model']
print(f'  Overall model MAE = {scope_result["overall_mae"]:.4f}')

# ── 2. Extract regime trajectories from fitted values ─────────────────────────
def _extract_trajectories(scope_result, htc_min=SEED_HTC_MIN, min_len=MIN_TRAJ_LEN):
    """
    Build a list of 1-D numpy arrays, one per heater-regime.
    Each array is the XGBoost-fitted HTC sequence for that regime,
    ordered by date.  Regimes whose starting HTC is below htc_min
    or that are too short are discarded.
    """
    trajs = []
    for hid, hdata in scope_result['heaters'].items():
        fitted  = hdata['fitted']    # datetime-indexed pd.Series
        regimes = hdata['regimes']   # datetime-indexed pd.Series
        for rid in sorted(regimes.dropna().unique()):
            regime_idx = regimes[regimes == rid].index
            sub = fitted[fitted.index.isin(regime_idx)].sort_index()
            if len(sub) < min_len:
                continue
            vals = np.maximum(sub.values, 0.0)
            if vals[0] > htc_min:
                trajs.append(vals)
    return trajs


TRAJECTORIES = _extract_trajectories(scope_result)
n_traj = len(TRAJECTORIES)
day1   = np.array([t[0] for t in TRAJECTORIES])
print(f'  Regime trajectories: n={n_traj},  '
      f'mean start HTC = {day1.mean():.1f}  '
      f'(range {day1.min():.0f}–{day1.max():.0f}) W/m²K')

# ── 3. Set optimiser bounds ───────────────────────────────────────────────────
htc_floor_lower  = 200.0
htc_floor_upper  = float(np.percentile(day1, FLOOR_CAP_PCT))
n_eligible_check = int(np.sum(day1 > htc_floor_upper))

print(f'  htc_floor bounds: [{htc_floor_lower:.0f}, {htc_floor_upper:.0f}] W/m²K  '
      f'({FLOOR_CAP_PCT}th-pct cap; {n_eligible_check}/{n_traj} trajectories '
      f'start above the cap)')

BOUNDS_OPT = [
    (htc_floor_lower, htc_floor_upper),  # htc_floor
    (3, 14),                             # days_off
]

RNG = np.random.default_rng(42)

# ── 4. Year simulation ────────────────────────────────────────────────────────
def simulate_year(htc_floor: float, days_off: int) -> pd.DataFrame:
    """
    Simulate a 365-day year using stochastic draws from the trajectory library.

    Each cycle:
      1. Draw a random trajectory whose day-1 HTC > htc_floor.
      2. Run online until HTC ≤ htc_floor (or trajectory ends).
      3. Go offline for days_off days.

    Returns DataFrame with columns:
        day, cycle, day_in_cycle, online, htc, cum_avg_htc
    """
    days_off = int(round(days_off))
    eligible = [i for i, t in enumerate(TRAJECTORIES) if t[0] > htc_floor]
    if not eligible:
        return pd.DataFrame({
            'day':          range(1, DAYS_IN_YEAR + 1),
            'cycle':        0,
            'day_in_cycle': 0,
            'online':       False,
            'htc':          0.0,
        })

    records = []
    day = 0
    cycle = 0

    while day < DAYS_IN_YEAR:
        cycle += 1
        traj = TRAJECTORIES[RNG.choice(eligible)]

        # Online phase
        d_online = 0
        for d, htc_val in enumerate(traj):
            if day >= DAYS_IN_YEAR:
                break
            if d > 0 and htc_val <= htc_floor:
                break
            records.append({
                'day':          day + 1,
                'cycle':        cycle,
                'day_in_cycle': d + 1,
                'online':       True,
                'htc':          float(htc_val),
            })
            day      += 1
            d_online += 1

        # Offline phase
        for d in range(days_off):
            if day >= DAYS_IN_YEAR:
                break
            records.append({
                'day':          day + 1,
                'cycle':        cycle,
                'day_in_cycle': d_online + d + 1,
                'online':       False,
                'htc':          0.0,
            })
            day += 1

    df = pd.DataFrame(records)
    df['cum_avg_htc'] = df['htc'].expanding().mean()
    return df


# ── 5. Optimiser ──────────────────────────────────────────────────────────────
def objective(x):
    htc_floor, days_off = x
    df = simulate_year(htc_floor, days_off)
    if df.empty or df['htc'].sum() == 0:
        return 0.0
    return -df['htc'].mean()


print('Running differential_evolution optimiser...')
result = differential_evolution(
    objective,
    bounds=BOUNDS_OPT,
    seed=42,
    maxiter=1000,
    tol=1e-6,
    workers=1,
    polish=True,
    disp=False,
)

htc_floor_opt = float(result.x[0])
days_off_opt  = int(round(result.x[1]))

print(f'Converged: {result.success}')

df_year      = simulate_year(htc_floor_opt, days_off_opt)
n_cycles     = int(df_year['cycle'].max())
online_days  = int(df_year['online'].sum())
offline_days = int((~df_year['online']).sum())
avg_ann      = float(df_year['htc'].mean())
online_mask  = df_year['online']
avg_online   = float(df_year.loc[online_mask, 'htc'].mean()) if online_mask.any() else 0.0

print(f'\nOptimal Strategy (XGBoost model — {SCOPE_NAME}):')
print(f'    HTC floor (acid shot trigger):  {htc_floor_opt:.1f}  W/m²K')
print(f'    Days offline per shot:          {days_off_opt}  days')
print(f'    Cycles/year:   {n_cycles}')
print(f'    Online days:   {online_days}')
print(f'    Offline days:  {offline_days}')
print(f'    Annual avg HTC (full year):     {avg_ann:.1f}  W/m²K')
print(f'    Annual avg HTC (online only):   {avg_online:.1f}  W/m²K')

# ── 6. Plots ──────────────────────────────────────────────────────────────────
sns.set_theme(style='whitegrid', palette='Set2')
online_df = df_year[df_year['online']]

# ── Plot 1: annual HTC profile + cumulative average ───────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
ax = axes[0]

for _, grp in df_year.groupby('cycle'):
    off = grp[~grp['online']]
    if len(off):
        ax.axvspan(off['day'].iloc[0], off['day'].iloc[-1],
                   alpha=0.12, color='gray')

ax.plot(df_year['day'], df_year['htc'],
        lw=1.5, color='steelblue', label='HTC', alpha=0.9)
ax.axhline(htc_floor_opt, color='tomato', ls='--', lw=1.5,
           label=f'HTC floor ({htc_floor_opt:.0f} W/m²K)')

startups = online_df[online_df['day_in_cycle'] == 1]
ax.scatter(startups['day'], startups['htc'], s=50, zorder=5, label='Startup')

last_online = online_df.loc[
    online_df.groupby('cycle')['day_in_cycle'].idxmax()
].reset_index(drop=True)
ax.scatter(last_online['day'], last_online['htc'], s=50, zorder=5, label='Shutdown')

ax.set_ylabel('HTC (W/m²K)')
ax.set_title(
    f'Annual HTC Profile  |  {n_cycles} cycles  |  {online_days} online / '
    f'{offline_days} offline days'
)
ax.legend(loc='upper right', fontsize=9)
ax.text(0.01, 0.05, 'Grey = offline (acid shot)', transform=ax.transAxes,
        fontsize=9, color='gray', va='bottom')
ax.set_ylim(bottom=0)

ax2 = axes[1]
ax2.plot(df_year['day'], df_year['cum_avg_htc'],
         lw=2.5, color='darkorange', label='Cumulative avg HTC (entire year)')
ax2.axhline(avg_ann, color='darkorange', ls=':', lw=1.5, alpha=0.8,
            label=f'Annual avg ({avg_ann:.0f} W/m²K)')
ax2.axhline(avg_online, color='steelblue', ls=':', lw=1.5, alpha=0.8,
            label=f'Online-only avg ({avg_online:.0f} W/m²K)')

ax2.set_xlabel('Day of year')
ax2.set_ylabel('Cumulative avg HTC (W/m²K)')
ax2.set_title('Cumulative Average HTC Over Year (offline periods = 0)')
ax2.legend(loc='upper right', fontsize=9)
ax2.set_ylim(bottom=0)
ax.set_xlim(xmin=0, xmax=365)

plt.tight_layout()
p1 = OUT_DIR / 'optimiser_annual_profile_xgb.png'
plt.savefig(p1, dpi=150, bbox_inches='tight')
print(f'Saved -> {p1}')
plt.show()

# ── Plot 2: representative cycle profile ──────────────────────────────────────
# Use the mean of trajectories that start above the optimal floor, trimmed to
# the days before that mean trajectory hits the floor.
eligible_trajs = [t for t in TRAJECTORIES if t[0] > htc_floor_opt]

if not eligible_trajs:
    print('WARNING: no eligible trajectories for cycle profile — skipping Plot 2.')
else:
    # Pad trajectories to the same length for averaging
    max_len = max(len(t) for t in eligible_trajs)
    padded  = np.array([
        np.pad(t, (0, max_len - len(t)), mode='edge')
        for t in eligible_trajs
    ])
    mean_elig = padded.mean(axis=0)   # mean across eligible trajectories

    # Find how many days the mean trajectory stays above the floor
    above_floor = np.where(mean_elig <= htc_floor_opt)[0]
    if len(above_floor) == 0:
        days_online_rep = len(mean_elig)
    else:
        days_online_rep = int(above_floor[0])

    days_online_rep = max(days_online_rep, 1)   # at least 1 day
    rep_days = np.arange(1, days_online_rep + 1)
    rep_htc  = mean_elig[:days_online_rep]
    rep_avg  = float(rep_htc.mean())

    off_start = days_online_rep + 1
    off_end   = days_online_rep + days_off_opt

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(rep_days, rep_htc, lw=2.5, color='steelblue',
            label=f'XGBoost mean trajectory ({len(eligible_trajs)} eligible seeds)')
    ax.axhline(htc_floor_opt, color='tomato', ls='--', lw=1.5,
               label=f'HTC floor ({htc_floor_opt:.0f} W/m²K) — acid shot trigger')
    ax.axhline(rep_avg, color='steelblue', ls=':', lw=1.5,
               label=f'Cycle avg HTC ({rep_avg:.0f} W/m²K)')
    ax.axvspan(off_start, off_end, alpha=0.12, color='gray',
               label=f'Offline — acid shot ({days_off_opt} days)')
    ax.set_xlim(0, off_end + 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Day in cycle')
    ax.set_ylabel('HTC (W/m²K)')
    ax.set_title(
        f'Representative Cycle Profile  |  XGBoost mean trajectory'
        f'  |  {days_online_rep} days online  then  {days_off_opt} days offline'
    )
    ax.legend()
    plt.tight_layout()
    p2 = OUT_DIR / 'optimiser_cycle_profile_xgb.png'
    plt.savefig(p2, dpi=150, bbox_inches='tight')
    print(f'Saved -> {p2}')
    plt.show()

# ── Plot 3: all trajectories ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))

# Find the longest trajectory length for the x-axis
max_traj_len = max(len(t) for t in TRAJECTORIES)

for traj in TRAJECTORIES:
    ax.plot(np.arange(1, len(traj) + 1), traj,
            lw=0.8, alpha=0.35, color='steelblue')

# Overall mean (all trajectories, padded to max length for averaging)
padded_all = np.array([
    np.pad(t, (0, max_traj_len - len(t)), mode='edge')
    for t in TRAJECTORIES
])
mean_all = padded_all.mean(axis=0)
ax.plot(np.arange(1, max_traj_len + 1), mean_all,
        lw=2.5, color='darkorange', label='Mean trajectory (all seeds)')
ax.axhline(htc_floor_opt, color='tomato', ls='--', lw=1.5,
           label=f'Optimal HTC floor ({htc_floor_opt:.0f} W/m²K)')

ax.set_xlabel('Day of trajectory')
ax.set_ylabel('HTC (W/m²K)')
ax.set_title(f'All {len(TRAJECTORIES)} XGBoost decay trajectories  (scope: {SCOPE_NAME})')
ax.legend()
plt.tight_layout()
p3 = OUT_DIR / 'optimiser_trajectories_xgb.png'
plt.savefig(p3, dpi=150, bbox_inches='tight')
print(f'Saved -> {p3}')
plt.show()
