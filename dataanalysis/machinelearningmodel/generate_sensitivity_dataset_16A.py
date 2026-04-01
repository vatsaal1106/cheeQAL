"""
Disturbance / Sensitivity dataset for Heater 16A.

Uses the Train A XGBoost model (trained on all 9 heaters 11A–19A) to build
three complementary datasets for heater 16A:

1. **sensitivity_16A_historical.csv**
   One row per day in the 16A operating history (2020–2025).

2. **sensitivity_16A_sweep.csv**
   Systematic perturbation of each model input feature (sensitivity sweep).

3. **sensitivity_16A_2026_disturbance.csv**
   Forward simulation of all of 2026 under four acid-shot disturbance
   scenarios.  Each scenario specifies how often acid shots occur;
   at each event the HTC is reset to a sampled post-acid-shot start value
   and the regime counter advances, after which the model predicts the
   natural decay trajectory until the next event.

   Scenarios:
     baseline      – no acid shots (free decay from 2025-12-31 state)
     low_freq      – acid shot every 30 days
     nominal       – acid shot every 20 days  (matches historical mean)
     high_freq     – acid shot every 12 days

   Columns per row:
     date, scenario, acid_shot_event (bool), regime_id,
     lag_1/2/3/7, roll_mean_3/7/14, day_of_week, day_of_year,
     days_elapsed, heater_id_code,
     htc_predicted, htc_daily_gradient_predicted,
     + plant-wide context medians from historical record.

Outputs:  dataanalysis/machinelearningmodel/outputs/sensitivity_16A/
"""

import sys
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
ML_DIR = pathlib.Path(__file__).resolve().parent
OUTPUT_DIR = ML_DIR / 'outputs' / 'sensitivity_16A'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'dataanalysis'))

import alumina_optimisation.data_structs as dstruct

from bensmodel import (
    LAG_DAYS,
    ROLLING_WINDOWS,
    fit_xgb_scope,
    _prep_heater,
)

# ── Constants ────────────────────────────────────────────────────
HEATER_ID = '16A'

TRAIN_A_HEATERS = [f'{n}A' for n in range(11, 20)]   # 11A–19A

# Number of perturbation levels per feature in the sensitivity sweep
N_SWEEP_LEVELS = 10

# Percentile bounds for the sensitivity sweep
SWEEP_LOW_PCT  = 10
SWEEP_HIGH_PCT = 90

# XGBoost model feature names (must match _build_features output)
MODEL_FEATURE_COLS = (
    [f'lag_{d}' for d in LAG_DAYS]
    + [f'roll_mean_{w}' for w in ROLLING_WINDOWS]
    + ['day_of_week', 'day_of_year', 'days_elapsed', 'regime_id', 'heater_id']
)

# Process context columns to pull from the full heater frame (best-effort)
PROCESS_CONTEXT_COLS = [
    'outlet_temp_c',
    'days_online',
    'train_context_avg_htc',
    'train_context_avg_outlet_temp_c',
    'train_a_acid_shot_count',
    'train_a_acid_shot_volume_kl',
    'plant_u2_east_pump_flow_kl_hr',
    'plant_u2_west_pump_flow_kl_hr',
    'plant_avg_liquor_solids_g_l',
    'plant_avg_liquor_caustic_ratio',
    'plant_avg_liquor_caustic_conc_g_l',
    'plant_avg_maxht_dose',
    'plant_avg_liquor_ac_g_l',
    'plant_avg_liquor_silica_to_caustic_ratio',
    'plant_avg_steam_600kpa_mono_tph',
    'plant_avg_steam_600kpa_tri_tph',
    'plant_avg_steam_600kpa_a_evap_tph',
    'plant_avg_steam_600kpa_b_evap_tph',
    'plant_avg_u2_600_valve_opening',
    'plant_acid_shot_count',
    'plant_acid_shot_volume_kl',
    'plant_acid_scale_removed_t',
    'plant_acid_scaling_rate_t_per_d',
    'plant_context_avg_htc',
    'plant_context_avg_outlet_temp_c',
]

# Regime metric columns to join from heater_regime_metrics (per-day, via start/stop)
REGIME_METRIC_COLS = [
    'htc_start_value',
    'htc_mean_value',
    'htc_max_value',
    'regime_elapsed_days',      # renamed from elapsed_days to avoid clash
    'outlet_temp_mean_value',
    'htc_linear_decay_rate_per_day',
]


# ─────────────────────────────────────────────────────────────────
def _load_full_heater_frame(heater_id: str) -> pd.DataFrame:
    """
    Return the full merged heater frame row for the given heater from the
    global HEATER_FRAME_DF (which includes plant-wide context columns).
    """
    df = dstruct.HEATER_FRAME_DF.copy()
    df = df[df['heater_id'] == heater_id].copy()
    df['date'] = pd.to_datetime(df['date'])
    return df.sort_values('date').reset_index(drop=True)


def _join_process_context(
    feat_df: pd.DataFrame,
    full_frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Left-join available process context columns from *full_frame* onto
    *feat_df* (which is indexed by date).
    """
    avail = [c for c in PROCESS_CONTEXT_COLS if c in full_frame.columns]
    ctx = full_frame[['date'] + avail].copy().set_index('date')
    return feat_df.join(ctx, how='left')


def _daily_gradient(series: pd.Series) -> pd.Series:
    """Finite-difference daily gradient (HTC units per day)."""
    return series.diff(1)


def _build_acid_daily(heater_id: str) -> tuple[pd.DataFrame, pd.Series]:
    """
    Aggregate acid shot data to daily level for the heater's train.
    Returns (acid_daily_df indexed by date, acid_shot_times series).
    """
    train_letter = heater_id[-1].upper()
    acid_train = dstruct.ACID_SHOT_DF.copy()
    acid_train['shot_start_time'] = pd.to_datetime(acid_train['shot_start_time'])
    acid_train = acid_train[acid_train['train'] == train_letter]
    acid_shot_times = (
        acid_train['shot_start_time'].dropna().sort_values().reset_index(drop=True)
    )
    acid_daily = (
        acid_train
        .assign(date=lambda d: d['shot_start_time'].dt.normalize())
        .groupby('date', as_index=False)
        .agg(
            mean_start_strength_t_per_kl=('start_strength_t_per_kl', 'mean'),
            mean_finish_strength_t_per_kl=('finish_strength_t_per_kl', 'mean'),
            mean_acid_shot_temp_c=('mean_acid_shot_temp_c', 'mean'),
            mean_shot_duration_h=('shot_duration_h', 'mean'),
            mean_acid_mixing_time_h=('acid_mixing_time_h', 'mean'),
        )
        .set_index('date')
    )
    return acid_daily, acid_shot_times


def _join_acid_context(
    feat_df: pd.DataFrame,
    acid_daily: pd.DataFrame,
    acid_shot_times: pd.Series,
) -> pd.DataFrame:
    """
    Join daily acid quality stats and days_since_last_acid_shot onto feat_df
    (which is indexed by date).
    """
    feat_df = feat_df.join(acid_daily, how='left')

    if not acid_shot_times.empty:
        # merge_asof needs a column, not just an index
        tmp = feat_df.reset_index().rename(columns={'index': 'date'})
        tmp = pd.merge_asof(
            tmp.sort_values('date'),
            acid_shot_times.to_frame(name='last_acid_shot_time'),
            left_on='date',
            right_on='last_acid_shot_time',
            direction='backward',
        )
        tmp['days_since_last_acid_shot'] = (
            (tmp['date'] - tmp['last_acid_shot_time']).dt.total_seconds() / 86400.0
        )
        tmp = tmp.drop(columns='last_acid_shot_time').set_index('date')
        feat_df = tmp
    else:
        feat_df['days_since_last_acid_shot'] = np.nan

    return feat_df


def _join_regime_metrics(
    feat_df: pd.DataFrame,
    heater_id: str,
) -> pd.DataFrame:
    """
    Join per-regime metrics from heater_regime_metrics onto per-day rows
    using start_time / stop_time intervals.
    Adds: htc_start_value, htc_mean_value, htc_max_value,
          regime_elapsed_days, outlet_temp_mean_value,
          htc_linear_decay_rate_per_day.
    """
    regime_bundle = dstruct.ANALYSIS.get('heater_regime_decay', {})
    regime_metrics = pd.DataFrame(regime_bundle.get('heater_regime_metrics', []))
    if regime_metrics.empty:
        for col in REGIME_METRIC_COLS:
            feat_df[col] = np.nan
        return feat_df

    rm = regime_metrics[
        (regime_metrics['heater_id'] == heater_id) &
        (regime_metrics['is_on'] == True)
    ].copy()
    rm['start_time'] = pd.to_datetime(rm['start_time'])
    rm['stop_time']  = pd.to_datetime(rm['stop_time'])

    feat_df = feat_df.copy()
    for col in REGIME_METRIC_COLS:
        feat_df[col] = np.nan

    for _, row in rm.iterrows():
        mask = (feat_df.index >= row['start_time']) & (feat_df.index <= row['stop_time'])
        feat_df.loc[mask, 'htc_start_value']              = row.get('htc_start_value')
        feat_df.loc[mask, 'htc_mean_value']               = row.get('htc_mean_value')
        feat_df.loc[mask, 'htc_max_value']                = row.get('htc_max_value')
        feat_df.loc[mask, 'regime_elapsed_days']          = row.get('elapsed_days')
        feat_df.loc[mask, 'outlet_temp_mean_value']       = row.get('outlet_temp_mean_value')
        feat_df.loc[mask, 'htc_linear_decay_rate_per_day'] = row.get('htc_linear_decay_rate_per_day')

    return feat_df


def _join_regime_slopes(
    feat_df: pd.DataFrame,
    regime_bd: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join regime-level linear slopes onto per-day rows by matching each day
    to its regime (start_time / stop_time interval).
    """
    feat_df = feat_df.copy()
    feat_df['htc_regime_linear_slope_actual'] = np.nan
    feat_df['htc_regime_pred_slope'] = np.nan

    for _, row in regime_bd.iterrows():
        mask = (feat_df.index >= row['start_time']) & (feat_df.index <= row['stop_time'])
        feat_df.loc[mask, 'htc_regime_linear_slope_actual'] = row['actual_avg_slope_per_day']
        feat_df.loc[mask, 'htc_regime_pred_slope']          = row['pred_avg_slope_per_day']

    return feat_df


# ─────────────────────────────────────────────────────────────────
def build_historical_dataset(train_result: dict) -> pd.DataFrame:
    """
    Assemble the historical dataset for 16A:
    model input features + process context + HTC outputs + gradient metrics.
    """
    print(f"\nBuilding historical dataset for {HEATER_ID} ...")

    h           = train_result['heaters'][HEATER_ID]
    htc_series  = h['series']       # daily actual HTC (pd.Series indexed by date)
    fitted      = h['fitted']        # daily predicted HTC
    regime_bd   = h['regime_breakdown']

    # Feature matrix (includes 'htc' as the 0th column)
    raw_df      = dstruct.get_heater_frame_df(HEATER_ID)
    heater_code = train_result['heater_id_map'][HEATER_ID]
    _, _, feat_df = _prep_heater(raw_df, heater_code)

    # Add HTC actual / predicted / error
    feat_df['htc_actual']    = htc_series.reindex(feat_df.index)
    feat_df['htc_predicted'] = fitted.reindex(feat_df.index)
    feat_df['prediction_error'] = feat_df['htc_predicted'] - feat_df['htc_actual']

    # Daily gradient (finite difference)
    feat_df['htc_daily_gradient_actual']    = _daily_gradient(feat_df['htc_actual'])
    feat_df['htc_daily_gradient_predicted'] = _daily_gradient(feat_df['htc_predicted'])

    # Regime-level linear slopes (from XGBoost regime breakdown)
    feat_df = _join_regime_slopes(feat_df, regime_bd)

    # Regime-level metrics from heater_regime_metrics bundle
    # (htc_start_value, htc_mean_value, htc_max_value, elapsed_days,
    #  outlet_temp_mean_value, htc_linear_decay_rate_per_day)
    feat_df = _join_regime_metrics(feat_df, HEATER_ID)

    # Merge process context from full frame
    full_frame = _load_full_heater_frame(HEATER_ID)
    feat_df = _join_process_context(feat_df, full_frame)

    # Acid shot quality + days_since_last_acid_shot
    acid_daily, acid_shot_times = _build_acid_daily(HEATER_ID)
    feat_df = _join_acid_context(feat_df, acid_daily, acid_shot_times)

    # Rename the internal 'htc' column (model target label used during training)
    feat_df = feat_df.rename(columns={'htc': 'htc_model_input_actual'})

    # Put date as a proper column
    feat_df = feat_df.reset_index().rename(columns={'index': 'date'})
    # heater_id may already exist from process context merge; overwrite/move to front
    feat_df['heater_id'] = HEATER_ID
    cols = ['heater_id'] + [c for c in feat_df.columns if c != 'heater_id']
    feat_df = feat_df[cols]

    n = len(feat_df)
    n_null_act = feat_df['htc_actual'].isna().sum()
    n_null_pred = feat_df['htc_predicted'].isna().sum()
    print(f"  {n} rows | htc_actual nulls: {n_null_act} | htc_predicted nulls: {n_null_pred}")
    print(f"  Columns: {list(feat_df.columns)}")

    return feat_df


# ─────────────────────────────────────────────────────────────────
def build_sensitivity_sweep(train_result: dict) -> pd.DataFrame:
    """
    Systematic feature perturbation sweep.

    For each XGBoost model input feature:
      - Hold all other features at their 16A median.
      - Sweep the target feature across N levels from its 10th to 90th percentile.
      - Record the predicted HTC and local sensitivity ∂HTC_pred/∂feature
        (finite-difference between adjacent levels).
    """
    print(f"\nBuilding sensitivity sweep for {HEATER_ID} ...")

    model    = train_result['model']
    h        = train_result['heaters'][HEATER_ID]

    raw_df      = dstruct.get_heater_frame_df(HEATER_ID)
    heater_code = train_result['heater_id_map'][HEATER_ID]
    _, _, feat_df = _prep_heater(raw_df, heater_code)

    X = feat_df.drop(columns='htc')

    # Feature columns actually used by the model (in training order)
    feature_cols = list(X.columns)

    # Median operating point (reference baseline)
    median_row = X.median()

    records = []
    for feat in feature_cols:
        # Skip integer-encoded categorical features (can't meaningfully sweep)
        if feat in ('day_of_week', 'heater_id', 'regime_id'):
            continue

        lo  = float(np.percentile(X[feat].dropna(), SWEEP_LOW_PCT))
        hi  = float(np.percentile(X[feat].dropna(), SWEEP_HIGH_PCT))
        levels = np.linspace(lo, hi, N_SWEEP_LEVELS)

        # Build N rows with all features at median except this one
        sweep_X = pd.DataFrame(
            np.tile(median_row.values, (N_SWEEP_LEVELS, 1)),
            columns=feature_cols,
        )
        sweep_X[feat] = levels

        preds = model.predict(sweep_X).astype(float)

        # Local sensitivity: dHTC/dX via central finite diff (forward diff at edges)
        dX  = np.gradient(levels)
        dHTC = np.gradient(preds)
        sensitivity = np.where(np.abs(dX) > 1e-12, dHTC / dX, np.nan)

        for i, (lv, pred, sens) in enumerate(zip(levels, preds, sensitivity)):
            records.append({
                'sweep_feature':       feat,
                'sweep_level':         i + 1,
                'feature_value':       lv,
                'baseline_median':     float(median_row[feat]),
                'delta_from_baseline': lv - float(median_row[feat]),
                'htc_predicted':       pred,
                'sensitivity_dHTC_dX': float(sens),
            })

    df = pd.DataFrame(records)
    n_feats = df['sweep_feature'].nunique()
    print(f"  {n_feats} features swept × {N_SWEEP_LEVELS} levels = {len(df)} rows")
    return df


# ─────────────────────────────────────────────────────────────────
# 2026 disturbance / scenario simulation
# ─────────────────────────────────────────────────────────────────

# Disturbance scenarios: (label, acid_shot_interval_days)
_DISTURBANCE_SCENARIOS = [
    ('baseline',   None),   # no acid shots
    ('low_freq',   30),
    ('nominal',    20),
    ('high_freq',  12),
]

# Simulation window
_SIM_START = pd.Timestamp('2026-01-01')
_SIM_END   = pd.Timestamp('2026-12-31')


def build_2026_disturbance_dataset(train_result: dict) -> pd.DataFrame:
    """
    Simulate 16A HTC through all of 2026 under multiple acid-shot scenarios.

    At each acid-shot event:
      - The HTC history is injected with a sampled post-acid-shot start value
        (drawn from the historical 16A start-HTC distribution).
      - The regime_id counter increments.
      - The model then forecasts the decay from that new start value.

    All other features (day_of_week, day_of_year, days_elapsed) advance
    naturally.  Plant-wide context columns are held at their 2025 medians.
    """
    print(f"\nBuilding 2026 disturbance simulation for {HEATER_ID} ...")

    model       = train_result['model']
    heater_code = train_result['heater_id_map'][HEATER_ID]

    # ── Seed state from end of 2025 ──────────────────────────────
    h           = train_result['heaters'][HEATER_ID]
    htc_history = h['series'].copy()        # full historical HTC up to 2025-12-31
    last_regime = int(h['regimes'].iloc[-1])
    days_elapsed_base = len(htc_history)    # 0-indexed day count continues

    # Historical distribution of regime start HTC (for reset sampling)
    regime_bd = h['regime_breakdown']
    start_htc_values = regime_bd['actual_start_htc'].dropna().values
    rng = np.random.default_rng(seed=42)

    # Plant-context medians from 2025 (fill constant for all forecast rows)
    full_frame = _load_full_heater_frame(HEATER_ID)
    context_medians = (
        full_frame[PROCESS_CONTEXT_COLS]
        .median(numeric_only=True)
        .to_dict()
    )
    # Acid quality medians (from historical acid data)
    acid_daily, acid_shot_times = _build_acid_daily(HEATER_ID)
    acid_medians = acid_daily.median(numeric_only=True).to_dict()

    sim_dates = pd.date_range(_SIM_START, _SIM_END, freq='D')

    all_rows = []

    for scenario_label, interval in _DISTURBANCE_SCENARIOS:
        print(f"  Scenario: {scenario_label!r}  "
              f"(interval = {'none' if interval is None else f'{interval}d'})")

        # Working copy of the HTC history (seeded from real data)
        history = htc_history.copy()
        regime_id = last_regime
        days_since_shot = 0      # track days into current regime
        is_acid_scheduled = interval is not None

        for step, date in enumerate(sim_dates):
            elapsed = days_elapsed_base + step

            # ── Acid shot event? ─────────────────────────────────
            acid_shot_today = (
                is_acid_scheduled and
                (step == 0 or days_since_shot >= interval)
            )
            if acid_shot_today:
                # Reset HTC: inject sampled start value into history
                reset_htc = float(rng.choice(start_htc_values))
                history = pd.concat([
                    history,
                    pd.Series([reset_htc], index=[date]),
                ])
                regime_id += 1
                days_since_shot = 0
            else:
                # Build feature row and predict next HTC
                row = {}
                for d in [1, 2, 3, 7]:
                    row[f'lag_{d}'] = (
                        float(history.iloc[-d]) if d <= len(history)
                        else float(history.iloc[0])
                    )
                for w in [3, 7, 14]:
                    row[f'roll_mean_{w}'] = (
                        float(history.iloc[-w:].mean()) if w <= len(history)
                        else float(history.mean())
                    )
                row['day_of_week']  = date.dayofweek
                row['day_of_year']  = date.dayofyear
                row['days_elapsed'] = elapsed
                row['regime_id']    = regime_id
                row['heater_id']    = heater_code

                pred = float(model.predict(pd.DataFrame([row]))[0])
                history = pd.concat([
                    history,
                    pd.Series([pred], index=[date]),
                ])
                days_since_shot += 1

            # ── Reconstruct feature values for the record ────────
            rec_row = {}
            for d in [1, 2, 3, 7]:
                rec_row[f'lag_{d}'] = (
                    float(history.iloc[-d - 1]) if (d + 1) <= len(history)
                    else float(history.iloc[0])
                )
            for w in [3, 7, 14]:
                end = -1 if not acid_shot_today else -2
                sl = history.iloc[end - w: end]
                rec_row[f'roll_mean_{w}'] = float(sl.mean()) if len(sl) > 0 else np.nan

            rec_row['day_of_week']  = date.dayofweek
            rec_row['day_of_year']  = date.dayofyear
            rec_row['days_elapsed'] = elapsed
            rec_row['regime_id']    = regime_id
            rec_row['heater_id_code'] = heater_code

            htc_today = float(history.iloc[-1])
            htc_prev  = float(history.iloc[-2]) if len(history) >= 2 else np.nan

            record = {
                'heater_id':   HEATER_ID,
                'date':        date,
                'scenario':    scenario_label,
                'acid_shot_event': acid_shot_today,
                **rec_row,
                'htc_predicted':              htc_today,
                'htc_daily_gradient_predicted': htc_today - htc_prev,
                **context_medians,
                **acid_medians,
            }
            all_rows.append(record)

    df = pd.DataFrame(all_rows)
    n_scenarios = df['scenario'].nunique()
    print(f"  {n_scenarios} scenarios × {len(sim_dates)} days = {len(df)} rows")
    return df


# ─────────────────────────────────────────────────────────────────
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Train the model ──────────────────────────────────────────
    print(f"Training Train A XGBoost model on: {TRAIN_A_HEATERS}")
    train_result = fit_xgb_scope(TRAIN_A_HEATERS, scope_label='train_A')
    print(f"  Overall R² = {train_result['overall_r2']:.4f}  "
          f"(MAE={train_result['overall_mae']:.1f}, RMSE={train_result['overall_rmse']:.1f})")

    # ── Build datasets ───────────────────────────────────────────
    hist_df  = build_historical_dataset(train_result)
    sweep_df = build_sensitivity_sweep(train_result)
    dist_df  = build_2026_disturbance_dataset(train_result)

    # ── Save ─────────────────────────────────────────────────────
    hist_path  = OUTPUT_DIR / 'sensitivity_16A_historical.csv'
    sweep_path = OUTPUT_DIR / 'sensitivity_16A_sweep.csv'
    dist_path  = OUTPUT_DIR / 'sensitivity_16A_2026_disturbance.csv'

    hist_df.to_csv(hist_path, index=False)
    print(f"\nSaved historical dataset      → {hist_path}")
    print(f"  Shape: {hist_df.shape}")

    sweep_df.to_csv(sweep_path, index=False)
    print(f"Saved sensitivity sweep       → {sweep_path}")
    print(f"  Shape: {sweep_df.shape}")

    dist_df.to_csv(dist_path, index=False)
    print(f"Saved 2026 disturbance dataset → {dist_path}")
    print(f"  Shape: {dist_df.shape}")

    # ── Quick stats ───────────────────────────────────────────────
    print("\n── Sensitivity sweep summary (mean |sensitivity| per feature) ──")
    sweep_summary = (
        sweep_df.groupby('sweep_feature')['sensitivity_dHTC_dX']
        .apply(lambda s: s.abs().mean())
        .rename('mean_abs_sensitivity')
        .sort_values(ascending=False)
    )
    print(sweep_summary.round(4).to_string())

    print("\n── 2026 disturbance simulation summary ──────────────────")
    print(
        dist_df.groupby('scenario')[['htc_predicted', 'acid_shot_event']]
        .agg({'htc_predicted': ['mean', 'min', 'max'], 'acid_shot_event': 'sum'})
        .round(1)
        .to_string()
    )

    print("\nDone.")


if __name__ == '__main__':
    main()
