# XGBoost modelling of HTC across multiple heater scopes:
#   - HP Train A  (heaters 16A, 17A, 18A, 19A)
#   - All HP      (heaters 16A–19D)
#   - All         (heaters 11A–19D, LP + HP)
#
# One global XGBoost model is trained per scope on all heaters in that scope.
# Per-heater fitted values and forward forecasts are broken out for evaluation.

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / 'src'))

import alumina_optimisation.data_structs as dstruct
from alumina_optimisation.paths import DATA_PROCESSED_DIR

# ============================================================================
# CONFIGURATION
# ============================================================================

# Lag days used as features
LAG_DAYS = [1, 2, 3, 7]

# Rolling window sizes (days) for rolling-mean features
ROLLING_WINDOWS = [3, 7, 14]

# Days to forecast beyond the end of each heater's series
FORECAST_DAYS = 30

# XGBoost hyperparameters
XGB_PARAMS = dict(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=2,
    random_state=42,
    n_jobs=-1,
)

# Named scope definitions (heaters without data are skipped automatically)
_HP_HEATERS  = [f'{n}{t}' for n in range(16, 20) for t in 'ABCD']
_ALL_HEATERS = [f'{n}{t}' for n in range(11, 20) for t in 'ABCD']

HEATER_GROUPS = {
    'hp_train_a': [f'{n}A' for n in range(16, 20)],  # 16A 17A 18A 19A
    'hp':         _HP_HEATERS,                         # 16A–19D
    'all':        _ALL_HEATERS,                        # 11A–19D
}

# Scopes to run
SCOPES_TO_RUN = ['hp_train_a', 'hp', 'all']


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================


def _build_features(series: pd.Series,
                    regime_series: pd.Series | None = None,
                    heater_id_code: int = 0) -> pd.DataFrame:
    """
    Build a feature matrix from a daily HTC series.

    Features
    --------
    lag_{d}         : HTC value d days ago
    roll_mean_{w}   : rolling mean over the past w days (shifted by 1 to avoid leakage)
    day_of_week     : 0-6
    day_of_year     : 1-366
    days_elapsed    : 0, 1, 2 ... (within-heater linear trend)
    regime_id       : operating regime label
    heater_id       : integer-encoded heater identifier
    """
    df = pd.DataFrame({'htc': series})
    for d in LAG_DAYS:
        df[f'lag_{d}'] = df['htc'].shift(d)
    for w in ROLLING_WINDOWS:
        df[f'roll_mean_{w}'] = df['htc'].shift(1).rolling(w, min_periods=1).mean()
    df['day_of_week'] = series.index.dayofweek
    df['day_of_year'] = series.index.dayofyear
    df['days_elapsed'] = np.arange(len(series))
    if regime_series is not None:
        df['regime_id'] = regime_series.values
    df['heater_id'] = heater_id_code
    return df.dropna()


def _prep_heater(raw_df: pd.DataFrame,
                 heater_id_code: int,
                 htc_col: str = 'htc',
                 time_col: str = 'time',
                 regime_col: str = 'heater_regime_id',
                 ) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Align to daily index, interpolate gaps, build feature matrix."""
    df = raw_df.copy()
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values(time_col).reset_index(drop=True)
    df[htc_col] = pd.to_numeric(df[htc_col], errors='coerce')
    df = df.set_index(time_col)
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq='D')
    htc     = df[htc_col].reindex(full_idx).interpolate('linear')
    regimes = df[regime_col].reindex(full_idx).ffill().bfill()
    feat_df = _build_features(htc, regime_series=regimes, heater_id_code=heater_id_code)
    return htc, regimes, feat_df


# ============================================================================
# RECURSIVE FORECAST HELPER
# ============================================================================


def _forecast_heater(model: XGBRegressor,
                     htc: pd.Series,
                     regimes: pd.Series,
                     heater_id_code: int,
                     forecast_days: int = FORECAST_DAYS) -> pd.Series:
    """Recursive forecast for one heater starting the day after its last observation."""
    history      = htc.copy()
    last_regime  = regimes.iloc[-1]
    fc_dates     = pd.date_range(htc.index[-1] + pd.Timedelta(days=1),
                                 periods=forecast_days, freq='D')
    elapsed_base = len(htc)
    fc_values    = []

    for step, fc_date in enumerate(fc_dates):
        row = {}
        for d in LAG_DAYS:
            row[f'lag_{d}'] = history.iloc[-d] if d <= len(history) else history.iloc[0]
        for w in ROLLING_WINDOWS:
            row[f'roll_mean_{w}'] = (history.iloc[-w:].mean()
                                    if w <= len(history) else history.mean())
        row['day_of_week']  = fc_date.dayofweek
        row['day_of_year']  = fc_date.dayofyear
        row['days_elapsed'] = elapsed_base + step
        row['regime_id']    = last_regime
        row['heater_id']    = heater_id_code
        pred = float(model.predict(pd.DataFrame([row]))[0])
        fc_values.append(pred)
        history = pd.concat([history, pd.Series([pred], index=[fc_date])])

    return pd.Series(fc_values, index=fc_dates, name='forecast')


def _safe_r2(y_true: pd.Series | np.ndarray,
             y_pred: pd.Series | np.ndarray) -> float:
    """Return R^2 when defined, else NaN."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    if mask.sum() < 2:
        return np.nan
    if np.isclose(np.nanvar(y_true_arr[mask]), 0.0):
        return np.nan
    return float(r2_score(y_true_arr[mask], y_pred_arr[mask]))


def _regime_breakdown(series: pd.Series,
                      fitted: pd.Series,
                      regimes: pd.Series) -> pd.DataFrame:
    """Per-regime summary used for empirical-style diagnostics."""
    rows = []
    regime_ids = sorted(pd.Series(regimes.dropna().unique()).tolist())
    for rid in regime_ids:
        mask = regimes[regimes == rid].index
        obs = series.reindex(mask).dropna()
        fit = fitted.reindex(mask).dropna()
        common_idx = obs.index.intersection(fit.index)
        obs = obs.reindex(common_idx).dropna()
        fit = fit.reindex(common_idx).dropna()
        if len(common_idx) == 0:
            continue

        start_time = common_idx[0]
        stop_time = common_idx[-1]
        actual_start = float(obs.iloc[0])
        pred_start = float(fit.iloc[0])
        actual_end = float(obs.iloc[-1])
        pred_end = float(fit.iloc[-1])
        elapsed_days = max((stop_time - start_time).days, 0)
        actual_avg_slope = ((actual_end - actual_start) / elapsed_days
                            if elapsed_days > 0 else np.nan)
        pred_avg_slope = ((pred_end - pred_start) / elapsed_days
                          if elapsed_days > 0 else np.nan)

        rows.append({
            'regime_id': rid,
            'start_time': start_time,
            'stop_time': stop_time,
            'n_obs': int(len(common_idx)),
            'elapsed_days': int(elapsed_days),
            'actual_start_htc': actual_start,
            'pred_start_htc': pred_start,
            'start_error': pred_start - actual_start,
            'actual_end_htc': actual_end,
            'pred_end_htc': pred_end,
            'end_error': pred_end - actual_end,
            'actual_avg_slope_per_day': actual_avg_slope,
            'pred_avg_slope_per_day': pred_avg_slope,
            'avg_slope_error': (pred_avg_slope - actual_avg_slope
                                if np.isfinite(actual_avg_slope) and np.isfinite(pred_avg_slope)
                                else np.nan),
            'daily_mae': mean_absolute_error(obs, fit),
            'daily_rmse': mean_squared_error(obs, fit) ** 0.5,
            'daily_r2': _safe_r2(obs, fit),
        })

    return pd.DataFrame(rows)


# ============================================================================
# GLOBAL MODEL FIT (MULTI-HEATER SCOPE)
# ============================================================================


def fit_xgb_scope(heater_ids: list[str],
                  scope_label: str,
                  forecast_days: int = FORECAST_DAYS) -> dict:
    """
    Train one XGBoost model on all heaters in *heater_ids*, then evaluate
    in-sample fit and generate a forward forecast per heater.

    Returns
    -------
    dict with keys
        scope_label       : str
        heater_ids        : list of heater_ids actually used
        model             : fitted XGBRegressor
        heater_id_map     : {heater_id_str: int_code}
        heaters           : {heater_id: {series, regimes, fitted, forecast,
                                         regime_metrics, mae, rmse}}
        overall_mae       : float
        overall_rmse      : float
        feature_importance: pd.Series
    """
    # -- load -----------------------------------------------------------------
    raw_frames = {}
    for hid in heater_ids:
        df = dstruct.get_heater_frame_df(hid)
        if df.empty:
            print(f"  [{scope_label}] No data for {hid} — skipping.")
        else:
            raw_frames[hid] = df

    if not raw_frames:
        raise RuntimeError(f"Scope '{scope_label}': no heater data found.")

    available_ids = sorted(raw_frames.keys())
    heater_id_map = {hid: i for i, hid in enumerate(available_ids)}
    print(f"  [{scope_label}] Heaters with data: {available_ids}")

    # -- prep -----------------------------------------------------------------
    heater_data = {}
    for hid in available_ids:
        htc, regimes, feat_df = _prep_heater(raw_frames[hid], heater_id_map[hid])
        if feat_df.empty:
            print(f"  [{scope_label}] {hid}: no valid feature rows after NaN drop — skipping.")
            continue
        heater_data[hid] = {'htc': htc, 'regimes': regimes, 'feat_df': feat_df}

    if not heater_data:
        raise RuntimeError(f"Scope '{scope_label}': all heaters produced empty feature matrices.")

    # -- train ----------------------------------------------------------------
    all_feat = pd.concat([d['feat_df'] for d in heater_data.values()])
    X_all = all_feat.drop(columns='htc')
    y_all = all_feat['htc']
    print(f"  [{scope_label}] Training XGBoost on {len(X_all)} samples "
          f"from {len(available_ids)} heaters ...")
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X_all, y_all, verbose=False)
    print(f"  [{scope_label}] Done.")

    fi = pd.Series(model.feature_importances_, index=X_all.columns,
                   name=scope_label).sort_values(ascending=False)

    # -- per-heater evaluation ------------------------------------------------
    heater_results = {}
    all_y_parts, all_fitted_parts = [], []

    for hid, data in heater_data.items():
        feat_df = data['feat_df']
        if feat_df.empty:
            continue
        X_h     = feat_df.drop(columns='htc')
        y_h     = feat_df['htc']
        fitted_h = pd.Series(model.predict(X_h), index=feat_df.index, name='fitted')

        regimes = data['regimes']
        regime_metrics = {}
        for rid in sorted(regimes.dropna().unique()):
            mask = feat_df.index.isin(regimes[regimes == rid].index)
            if mask.sum() == 0:
                continue
            regime_metrics[rid] = {
                'mae':  mean_absolute_error(y_h[mask], fitted_h[mask]),
                'rmse': mean_squared_error(y_h[mask], fitted_h[mask]) ** 0.5,
                'n':    int(mask.sum()),
            }

        forecast_h = _forecast_heater(model, data['htc'], data['regimes'],
                                      heater_id_map[hid], forecast_days)

        heater_results[hid] = {
            'series':         data['htc'],
            'regimes':        regimes,
            'fitted':         fitted_h,
            'forecast':       forecast_h,
            'regime_metrics': regime_metrics,
            'regime_breakdown': _regime_breakdown(data['htc'], fitted_h, regimes),
            'mae':            mean_absolute_error(y_h, fitted_h),
            'rmse':           mean_squared_error(y_h, fitted_h) ** 0.5,
            'r2':             _safe_r2(y_h, fitted_h),
        }
        all_y_parts.append(y_h)
        all_fitted_parts.append(fitted_h)

    overall_mae  = mean_absolute_error(pd.concat(all_y_parts),
                                       pd.concat(all_fitted_parts))
    overall_rmse = mean_squared_error(pd.concat(all_y_parts),
                                      pd.concat(all_fitted_parts)) ** 0.5

    return {
        'scope_label':        scope_label,
        'heater_ids':         list(heater_data.keys()),   # only heaters with valid data
        'model':              model,
        'heater_id_map':      heater_id_map,
        'heaters':            heater_results,
        'overall_mae':        overall_mae,
        'overall_rmse':       overall_rmse,
        'overall_r2':         _safe_r2(pd.concat(all_y_parts), pd.concat(all_fitted_parts)),
        'feature_importance': fi,
    }


def apply_xgb_model_to_heaters(model: XGBRegressor,
                               source_heater_id: str,
                               target_heater_ids: list[str],
                               scope_label: str,
                               forecast_days: int = FORECAST_DAYS) -> dict:
    """
    Apply an already-trained XGBoost model to new heaters.

    The heater_id feature is held at the source heater encoding so that
    a single-heater model can be transferred directly to other heaters.
    """
    raw_frames = {}
    for hid in target_heater_ids:
        df = dstruct.get_heater_frame_df(hid)
        if df.empty:
            print(f"  [{scope_label}] No data for {hid} - skipping.")
        else:
            raw_frames[hid] = df

    if not raw_frames:
        raise RuntimeError(f"Scope '{scope_label}': no target heater data found.")

    source_heater_code = 0
    heater_results = {}
    all_y_parts, all_fitted_parts = [], []

    for hid, raw_df in sorted(raw_frames.items()):
        htc, regimes, feat_df = _prep_heater(raw_df, source_heater_code)
        if feat_df.empty:
            print(f"  [{scope_label}] {hid}: no valid feature rows after NaN drop - skipping.")
            continue
        X_h = feat_df.drop(columns='htc')
        y_h = feat_df['htc']
        fitted_h = pd.Series(model.predict(X_h), index=feat_df.index, name='fitted')
        forecast_h = _forecast_heater(model, htc, regimes, source_heater_code, forecast_days)

        regime_metrics = {}
        for rid in sorted(regimes.dropna().unique()):
            mask = feat_df.index.isin(regimes[regimes == rid].index)
            if mask.sum() == 0:
                continue
            regime_metrics[rid] = {
                'mae': mean_absolute_error(y_h[mask], fitted_h[mask]),
                'rmse': mean_squared_error(y_h[mask], fitted_h[mask]) ** 0.5,
                'n': int(mask.sum()),
            }

        heater_results[hid] = {
            'series': htc,
            'regimes': regimes,
            'fitted': fitted_h,
            'forecast': forecast_h,
            'regime_metrics': regime_metrics,
            'regime_breakdown': _regime_breakdown(htc, fitted_h, regimes),
            'mae': mean_absolute_error(y_h, fitted_h),
            'rmse': mean_squared_error(y_h, fitted_h) ** 0.5,
            'r2': _safe_r2(y_h, fitted_h),
        }
        all_y_parts.append(y_h)
        all_fitted_parts.append(fitted_h)

    if not heater_results:
        raise RuntimeError(f"Scope '{scope_label}': all target heaters produced empty feature matrices.")

    return {
        'scope_label': scope_label,
        'source_heater_id': source_heater_id,
        'heater_ids': list(heater_results.keys()),
        'model': model,
        'heater_id_map': {source_heater_id: source_heater_code},
        'heaters': heater_results,
        'overall_mae': mean_absolute_error(pd.concat(all_y_parts), pd.concat(all_fitted_parts)),
        'overall_rmse': mean_squared_error(pd.concat(all_y_parts), pd.concat(all_fitted_parts)) ** 0.5,
        'overall_r2': _safe_r2(pd.concat(all_y_parts), pd.concat(all_fitted_parts)),
    }


# ============================================================================
# PLOTTING
# ============================================================================


def plot_scope_per_heater(scope_result: dict,
                          save_path: Path | None = None) -> plt.Figure:
    """
    Grid of subplots – one per heater.
    Each subplot: raw obs (solid blue) + XGBoost fit (dashed red) + forecast (orange).
    """
    label      = scope_result['scope_label']
    heater_ids = scope_result['heater_ids']
    n     = len(heater_ids)
    ncols = min(n, 4)
    nrows = -(-n // ncols)

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7 * ncols, 4 * nrows),
                             squeeze=False)
    fig.suptitle(f'XGBoost – Scope: {label}  '
                 f'(overall MAE={scope_result["overall_mae"]:.4f})',
                 fontsize=13, fontweight='bold')

    for idx, hid in enumerate(heater_ids):
        r, c = divmod(idx, ncols)
        ax   = axes[r][c]
        h    = scope_result['heaters'][hid]

        ax.plot(h['series'].index,  h['series'].values,
                color='steelblue', linewidth=1.0, alpha=0.6, label='Observed')
        ax.plot(h['fitted'].index,  h['fitted'].values,
                color='crimson',   linewidth=1.5, linestyle='--', label='XGBoost fit')
        ax.plot(h['forecast'].index, h['forecast'].values,
                color='darkorange', linewidth=1.3, linestyle='--',
                label=f'{FORECAST_DAYS}d forecast')
        ax.axvline(h['series'].index[-1], color='grey', linewidth=0.8, linestyle=':')

        ax.set_title(f'{hid}  MAE={h["mae"]:.4f}  RMSE={h["rmse"]:.4f}', fontsize=9)
        ax.set_xlabel('Date')
        ax.set_ylabel('HTC')
        ax.legend(fontsize=7)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')
        ax.grid(alpha=0.3)

    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved -> {save_path}")
    return fig


def plot_scope_regimes(scope_result: dict,
                       heater_id: str,
                       save_path: Path | None = None) -> plt.Figure:
    """Per-regime subplot grid for one heater within a scope result."""
    label   = scope_result['scope_label']
    h       = scope_result['heaters'][heater_id]
    htc     = h['series']
    fitted  = h['fitted']
    regimes = h['regimes']
    metrics = h['regime_metrics']
    forecast = h['forecast']

    regime_ids = sorted(metrics.keys())
    n     = len(regime_ids)
    ncols = min(n, 3)
    nrows = -(-n // ncols)

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(8 * ncols, 4 * nrows),
                             squeeze=False)
    fig.suptitle(f'XGBoost Regimes – {heater_id}  '
                 f'(scope: {label}  MAE={h["mae"]:.4f})',
                 fontsize=12, fontweight='bold')

    last_rid = regime_ids[-1]
    for idx, rid in enumerate(regime_ids):
        r, c = divmod(idx, ncols)
        ax   = axes[r][c]
        mask = regimes[regimes == rid].index
        obs  = htc.reindex(mask).dropna()
        fit  = fitted.reindex(mask).dropna()

        ax.plot(obs.index, obs.values,
                color='steelblue', linewidth=1.0, alpha=0.6, label='Observed')
        ax.plot(fit.index, fit.values,
                color='crimson',   linewidth=1.5, linestyle='--', label='XGBoost fit')
        if rid == last_rid:
            ax.plot(forecast.index, forecast.values,
                    color='darkorange', linewidth=1.3, linestyle='--',
                    label=f'{FORECAST_DAYS}d forecast')
            ax.axvline(obs.index[-1], color='grey', linewidth=0.8, linestyle=':')

        m = metrics[rid]
        ax.set_title(f'R{rid}  n={m["n"]}d  MAE={m["mae"]:.4f}', fontsize=8)
        ax.set_xlabel('Date')
        ax.set_ylabel('HTC')
        ax.legend(fontsize=7)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        fig.autofmt_xdate(rotation=30)
        ax.grid(alpha=0.3)

    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved -> {save_path}")
    return fig


def plot_feature_importance(scope_result: dict,
                            save_path: Path | None = None) -> plt.Figure:
    """Horizontal bar chart of global feature importances for a scope."""
    label = scope_result['scope_label']
    fi    = scope_result['feature_importance']

    fig, ax = plt.subplots(figsize=(7, 4))
    fi.plot(kind='barh', ax=ax, color='steelblue', edgecolor='white')
    ax.set_title(f'Feature Importance – Scope: {label}', fontweight='bold')
    ax.set_xlabel('Importance')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved -> {save_path}")
    return fig


def plot_empirical_style_heater_comparison(scope_result: dict,
                                           heater_id: str,
                                           save_path: Path | None = None,
                                           plot_start_date: str | None = None) -> plt.Figure:
    """
    Plot actual HTC plus regime-by-regime fitted decay curves in the same spirit
    as the linear empirical comparison figure.
    """
    h = scope_result['heaters'][heater_id]
    series = h['series']
    fitted = h['fitted']
    regime_df = h['regime_breakdown'].copy()
    if plot_start_date is not None:
        cutoff = pd.Timestamp(plot_start_date)
        series = series.loc[series.index >= cutoff]
        fitted = fitted.loc[fitted.index >= cutoff]
        regime_df = regime_df.loc[pd.to_datetime(regime_df['stop_time']) >= cutoff].copy()

    fig, ax = plt.subplots(figsize=(16, 8))
    ax.plot(series.index, series.values, color='tab:blue', alpha=0.7, linewidth=1.5,
            label=f'HTC_{heater_id} (cleaned)')

    if not regime_df.empty:
        ax.scatter(pd.to_datetime(regime_df['start_time']),
                   regime_df['actual_start_htc'],
                   color='tab:red', s=60, zorder=5, label='Actual start HTC')
        ax.scatter(pd.to_datetime(regime_df['start_time']),
                   regime_df['pred_start_htc'],
                   color='tab:orange', marker='x', s=70, zorder=5,
                   label='Predicted start HTC')

        for plot_idx, (_, row) in enumerate(regime_df.iterrows()):
            rid = row['regime_id']
            regime_mask = h['regimes'][h['regimes'] == rid].index
            curve = fitted.reindex(regime_mask).dropna()
            if plot_start_date is not None:
                curve = curve.loc[curve.index >= pd.Timestamp(plot_start_date)]
            if curve.empty:
                continue
            ax.plot(curve.index, curve.values,
                    color='tab:green', linestyle='--', linewidth=1.5, alpha=0.85,
                    label='Predicted XGBoost decay' if plot_idx == 0 else '')

    if not h['forecast'].empty:
        ax.plot(h['forecast'].index, h['forecast'].values,
                color='darkorange', linestyle=':', linewidth=1.4,
                label=f'{FORECAST_DAYS}d forecast')
        ax.axvline(series.index.max(), color='grey', linewidth=0.8, linestyle=':')

    ax.set_xlabel('Date')
    ax.set_ylabel('HTC')
    ax.set_title(
        f'Heater {heater_id}: actual HTC with predicted starts and XGBoost decay curves\n'
        f'Daily R^2 = {h["r2"]:.3f}, MAE = {h["mae"]:.3f}, RMSE = {h["rmse"]:.3f}'
    )
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved -> {save_path}")
    return fig


def plot_empirical_style_panel(scope_result: dict,
                               save_path: Path | None = None,
                               plot_start_date: str | None = None) -> plt.Figure:
    """Empirical-style comparison panel across multiple heaters."""
    heater_ids = scope_result['heater_ids']
    fig, axes = plt.subplots(len(heater_ids), 1, figsize=(16, 5 * len(heater_ids)), squeeze=False)

    for ax, hid in zip(axes.flatten(), heater_ids):
        h = scope_result['heaters'][hid]
        series = h['series']
        fitted = h['fitted']
        regime_df = h['regime_breakdown'].copy()
        if plot_start_date is not None:
            cutoff = pd.Timestamp(plot_start_date)
            series = series.loc[series.index >= cutoff]
            fitted = fitted.loc[fitted.index >= cutoff]
            regime_df = regime_df.loc[pd.to_datetime(regime_df['stop_time']) >= cutoff].copy()

        ax.plot(series.index, series.values, color='tab:blue', alpha=0.7, linewidth=1.2)
        if not regime_df.empty:
            ax.scatter(pd.to_datetime(regime_df['start_time']), regime_df['actual_start_htc'],
                       color='tab:red', s=35, label='Actual start HTC')
            ax.scatter(pd.to_datetime(regime_df['start_time']), regime_df['pred_start_htc'],
                       color='tab:orange', marker='x', s=45, label='Predicted start HTC')
            for plot_idx, (_, row) in enumerate(regime_df.iterrows()):
                rid = row['regime_id']
                curve = fitted.reindex(h['regimes'][h['regimes'] == rid].index).dropna()
                if plot_start_date is not None:
                    curve = curve.loc[curve.index >= pd.Timestamp(plot_start_date)]
                if curve.empty:
                    continue
                ax.plot(curve.index, curve.values, color='tab:green', linestyle='--',
                        linewidth=1.2, alpha=0.85,
                        label='Predicted XGBoost decay' if plot_idx == 0 else '')

        ax.set_title(f'Heater {hid}  R^2={h["r2"]:.3f}  MAE={h["mae"]:.3f}  RMSE={h["rmse"]:.3f}')
        ax.set_ylabel('HTC')
        ax.grid(alpha=0.3)
        ax.legend(loc='upper left')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')

    axes[-1][0].set_xlabel('Date')
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved -> {save_path}")
    return fig


def plot_scope_comparison(scope_results: list[dict],
                          save_path: Path | None = None) -> plt.Figure:
    """Grouped bar chart comparing overall MAE and RMSE across scopes."""
    labels = [r['scope_label'] for r in scope_results]
    maes   = [r['overall_mae']  for r in scope_results]
    rmses  = [r['overall_rmse'] for r in scope_results]
    x = np.arange(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w/2, maes,  w, label='MAE',  color='steelblue', edgecolor='white')
    ax.bar(x + w/2, rmses, w, label='RMSE', color='crimson',   edgecolor='white', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Error (HTC units)')
    ax.set_title('XGBoost scope comparison', fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved -> {save_path}")
    return fig


# ============================================================================
# SUMMARY TABLES
# ============================================================================


def scope_heater_summary(scope_result: dict) -> pd.DataFrame:
    """Per-heater MAE / RMSE table for one scope."""
    rows = [
        {'heater_id': hid,
         'scope':     scope_result['scope_label'],
         'n_regimes': len(h['regime_metrics']),
         'MAE':       round(h['mae'],  4),
         'RMSE':      round(h['rmse'], 4),
         'R2':        round(h['r2'], 4)}
        for hid, h in sorted(scope_result['heaters'].items())
    ]
    return pd.DataFrame(rows)


def scope_comparison_table(scope_results: list[dict]) -> pd.DataFrame:
    """One row per scope showing overall MAE and RMSE."""
    rows = [
        {'scope':        r['scope_label'],
         'n_heaters':    len(r['heater_ids']),
         'overall_MAE':  round(r['overall_mae'],  4),
         'overall_RMSE': round(r['overall_rmse'], 4),
         'overall_R2':   round(r['overall_r2'], 4)}
        for r in scope_results
    ]
    return pd.DataFrame(rows)


def heater_statistical_breakdown(scope_result: dict,
                                 heater_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return overall and per-regime performance tables for one heater.
    """
    h = scope_result['heaters'][heater_id]
    regime_df = h['regime_breakdown'].copy()

    overall_df = pd.DataFrame([{
        'heater_id': heater_id,
        'scope': scope_result['scope_label'],
        'n_daily_obs': int(len(h['fitted'])),
        'n_regimes': int(len(regime_df)),
        'daily_mae': h['mae'],
        'daily_rmse': h['rmse'],
        'daily_r2': h['r2'],
        'start_mae': regime_df['start_error'].abs().mean() if not regime_df.empty else np.nan,
        'start_rmse': (np.square(regime_df['start_error']).mean() ** 0.5
                       if not regime_df.empty else np.nan),
        'start_r2': _safe_r2(regime_df['actual_start_htc'], regime_df['pred_start_htc'])
                    if not regime_df.empty else np.nan,
        'avg_slope_mae': regime_df['avg_slope_error'].abs().mean()
                         if not regime_df.empty else np.nan,
        'avg_slope_rmse': (np.square(regime_df['avg_slope_error']).mean() ** 0.5
                           if not regime_df.empty else np.nan),
        'avg_slope_r2': _safe_r2(regime_df['actual_avg_slope_per_day'],
                                 regime_df['pred_avg_slope_per_day'])
                        if not regime_df.empty else np.nan,
    }])
    return overall_df, regime_df


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    all_scope_results = []

    for scope_name in SCOPES_TO_RUN:
        heater_ids = HEATER_GROUPS[scope_name]
        print(f"\n{'='*60}")
        print(f"  Scope: {scope_name}  ({len(heater_ids)} heaters requested)")
        print(f"{'='*60}")

        result = fit_xgb_scope(heater_ids, scope_name)
        all_scope_results.append(result)

        print(f"\n  Overall  MAE={result['overall_mae']:.4f}  "
              f"RMSE={result['overall_rmse']:.4f}")
        print("\n  Per-heater summary:")
        print(scope_heater_summary(result).to_string(index=False))

        # Per-heater overview
        plot_scope_per_heater(
            result,
            save_path=DATA_PROCESSED_DIR / f'xgb_{scope_name}_per_heater.png',
        )

        # Per-regime detail for heater 16A in each scope (reference heater)
        if '16A' in result['heaters']:
            plot_scope_regimes(
                result, '16A',
                save_path=DATA_PROCESSED_DIR / f'xgb_{scope_name}_16A_regimes.png',
            )

        # Feature importance
        plot_feature_importance(
            result,
            save_path=DATA_PROCESSED_DIR / f'xgb_{scope_name}_feature_importance.png',
        )

    # Cross-scope comparison
    print(f"\n{'='*60}")
    print("  Cross-scope comparison")
    print(f"{'='*60}")
    print(scope_comparison_table(all_scope_results).to_string(index=False))

    plot_scope_comparison(
        all_scope_results,
        save_path=DATA_PROCESSED_DIR / 'xgb_scope_comparison.png',
    )

    plt.show()
