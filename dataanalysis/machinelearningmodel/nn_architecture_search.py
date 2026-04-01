"""
Neural-network architecture sweep for heater 16A.

Model 1: Predict htc_max_value       (daily on-regime rows, 15 input features)
Model 2: Predict htc_linear_decay_rate_per_day  (per-regime rows, 16 input features)

For each model the script:
 1. Sweeps over (n_layers, n_neurons) combinations.
 2. Records train R², test R² (5-fold CV mean), and test MAE at each point.
 3. Selects the smallest architecture whose test R² is within 1 % of the best.
 4. Trains the selected architecture on 16A data.
 5. Evaluates transferability by predicting on every other heater (11–19).
 6. Saves all plots + CSV summaries into  dataanalysis/correlation matrix outputs/.
"""

import sys
import pathlib
import warnings
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error

warnings.filterwarnings('ignore', category=UserWarning)

# ── paths ────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

OUTPUT_DIR = ROOT / 'dataanalysis' / 'correlation matrix outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HEATER_ID = '16A'
ALL_HEATERS = [f'{n}{t}' for n in range(11, 20) for t in 'ABCD']
RANDOM_STATE = 42

# ── architecture grid ────────────────────────────────────────────
MAX_LAYERS = 3
NEURONS_PER_LAYER = [4, 8, 16, 32]


# ==================================================================
#  Data preparation  (mirrors correlationmatrix.py exactly)
# ==================================================================

def _prepare_data(dstruct):
    """Return (model1_X, model1_y, model2_X, model2_y,
              heater_frame_df, acid_train, acid_shot_times, regime_bundle)."""

    regime_bundle = dstruct.ANALYSIS.get('heater_regime_decay', {})

    # --- heater daily frame ---
    df16 = dstruct.HEATER_FRAME_DF[
        dstruct.HEATER_FRAME_DF['heater_id'] == HEATER_ID
    ].copy()
    df16['time'] = pd.to_datetime(df16['time'])
    on_df = df16[df16['heater_regime_state'] == 'on'].copy()

    # per-regime htc_max_value
    regime_max = pd.DataFrame(regime_bundle.get('heater_regime_metrics', []))
    regime_max = regime_max[regime_max['heater_id'] == HEATER_ID][
        ['heater_regime_id', 'htc_max_value']
    ]
    on_df = on_df.merge(regime_max, on='heater_regime_id', how='left')

    # acid shot data for this heater's train
    train_letter = HEATER_ID[-1].upper()
    acid_train = dstruct.ACID_SHOT_DF.copy()
    acid_train['shot_start_time'] = pd.to_datetime(acid_train['shot_start_time'])
    acid_train = acid_train[acid_train['train'] == train_letter]
    acid_shot_times = acid_train['shot_start_time'].dropna().sort_values().reset_index(drop=True)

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
    )
    on_df['date'] = on_df['time'].dt.normalize()
    on_df = on_df.merge(acid_daily, on='date', how='left')

    if not acid_shot_times.empty:
        on_df = (
            pd.merge_asof(
                on_df.sort_values('time'),
                acid_shot_times.to_frame(name='last_acid_shot_time'),
                left_on='time', right_on='last_acid_shot_time',
                direction='backward',
            ).sort_index()
        )
        on_df['days_since_last_acid_shot'] = (
            (on_df['time'] - on_df['last_acid_shot_time']).dt.total_seconds() / 86400.0
        )
    else:
        on_df['days_since_last_acid_shot'] = np.nan

    # --- Model 1 features ---
    m1_features = [
        'htc', 'outlet_temp_c', 'days_online',
        'plant_u2_east_pump_flow_kl_hr', 'plant_u2_west_pump_flow_kl_hr',
        'plant_avg_liquor_solids_g_l', 'plant_avg_liquor_caustic_ratio',
        'plant_avg_liquor_caustic_conc_g_l',
        f'train_{HEATER_ID[-1].lower()}_acid_shot_count',
        f'train_{HEATER_ID[-1].lower()}_acid_shot_volume_kl',
        'mean_start_strength_t_per_kl', 'mean_acid_shot_temp_c',
        'mean_shot_duration_h', 'mean_acid_mixing_time_h',
        'days_since_last_acid_shot',
    ]
    m1_target = 'htc_max_value'
    m1_cols = [c for c in m1_features if c in on_df.columns]
    m1_data = on_df[m1_cols + [m1_target]].copy()
    m1_data = m1_data.dropna(axis=1, how='all')
    m1_data = m1_data.loc[:, m1_data.std() > 0]
    m1_data = m1_data.fillna(m1_data.median(numeric_only=True)).dropna(axis=1)
    m1_y = m1_data.pop(m1_target) if m1_target in m1_data.columns else None
    m1_X = m1_data

    # --- Model 2 features (per-regime) ---
    regime_df = pd.DataFrame(regime_bundle.get('heater_regime_metrics', []))
    regime_df = regime_df[
        (regime_df['heater_id'] == HEATER_ID) & (regime_df['is_on'] == True)
    ].copy().reset_index(drop=True)
    regime_df['start_time'] = pd.to_datetime(regime_df['start_time'])
    regime_df['stop_time'] = pd.to_datetime(regime_df['stop_time'])

    plant_cols = [
        'plant_avg_liquor_solids_g_l', 'plant_avg_liquor_caustic_ratio',
        'plant_avg_liquor_caustic_conc_g_l', 'plant_avg_maxht_dose',
        'plant_u2_east_pump_flow_kl_hr', 'plant_u2_west_pump_flow_kl_hr',
        'plant_acid_shot_count', 'plant_acid_shot_volume_kl',
    ]
    avail_plant = [c for c in plant_cols if c in df16.columns]

    regime_rows = []
    for _, reg in regime_df.iterrows():
        window = df16[
            (df16['time'] >= reg['start_time']) & (df16['time'] <= reg['stop_time'])
        ]
        plant_means = window[avail_plant].mean().to_dict() if not window.empty else {}
        acid_window = acid_train[
            (acid_train['shot_start_time'] >= reg['start_time']) &
            (acid_train['shot_start_time'] <= reg['stop_time'])
        ]
        acid_means = (
            acid_window[['start_strength_t_per_kl', 'finish_strength_t_per_kl',
                         'shot_duration_h', 'acid_mixing_time_h']].mean().to_dict()
            if not acid_window.empty else {}
        )
        if not acid_shot_times.empty:
            prior = acid_shot_times[acid_shot_times <= reg['start_time']]
            dsla = (reg['start_time'] - prior.iloc[-1]).total_seconds() / 86400.0 \
                if not prior.empty else np.nan
        else:
            dsla = np.nan

        row = {
            'htc_start_value': reg.get('htc_start_value'),
            'htc_mean_value': reg.get('htc_mean_value'),
            'htc_max_value': reg.get('htc_max_value'),
            'elapsed_days': reg.get('elapsed_days'),
            'outlet_temp_mean_value': reg.get('outlet_temp_mean_value'),
            'htc_linear_decay_rate_per_day': reg.get('htc_linear_decay_rate_per_day'),
            'days_since_last_acid_shot': dsla,
        }
        row.update(plant_means)
        row.update({
            'mean_start_strength_t_per_kl': acid_means.get('start_strength_t_per_kl'),
            'mean_shot_duration_h': acid_means.get('shot_duration_h'),
        })
        regime_rows.append(row)

    m2_data = pd.DataFrame(regime_rows)
    m2_data = m2_data.dropna(axis=1, how='all')
    m2_data = m2_data.loc[:, m2_data.std() > 0]
    m2_data = m2_data.fillna(m2_data.median(numeric_only=True)).dropna(axis=1)

    m2_target = 'htc_linear_decay_rate_per_day'
    m2_y = m2_data.pop(m2_target) if m2_target in m2_data.columns else None
    m2_X = m2_data

    return (m1_X, m1_y, m2_X, m2_y,
            dstruct.HEATER_FRAME_DF, acid_train, acid_shot_times, regime_bundle)


# ==================================================================
#  Architecture sweep
# ==================================================================

def _build_architectures():
    """Generate (hidden_layer_sizes, label) tuples sorted by complexity."""
    archs = []
    for n_layers in range(1, MAX_LAYERS + 1):
        for n_neurons in NEURONS_PER_LAYER:
            hidden = tuple([n_neurons] * n_layers)
            label = 'x'.join(str(n_neurons) for _ in range(n_layers))
            archs.append((hidden, label))
    # sort by total parameter proxy: sum of neurons
    archs.sort(key=lambda a: sum(a[0]))
    return archs


def _sweep_architectures(X, y, model_name):
    """Run 5-fold CV for every architecture. Returns results DataFrame."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    archs = _build_architectures()
    cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(X_scaled))
    results = []

    print(f"\n{'='*70}")
    print(f"Architecture sweep — {model_name}")
    print(f"{'='*70}")
    print(f"  Samples: {X_scaled.shape[0]},  Features: {X_scaled.shape[1]}")
    print(f"  Architectures to test: {len(archs)}")
    print(f"  {'Architecture':<18} {'Layers':>6} {'Neurons':>7} {'Train R²':>10} "
          f"{'Test R²':>10} {'Test MAE':>10}")
    print(f"  {'-'*67}")

    MLP_KWARGS = dict(
        activation='relu', solver='adam', max_iter=800,
        early_stopping=True, validation_fraction=0.15,
        random_state=RANDOM_STATE, n_iter_no_change=15,
    )

    for hidden, label in archs:
        # Single manual CV loop: compute both R² and MAE per fold
        fold_r2, fold_mae = [], []
        for train_idx, test_idx in folds:
            m = MLPRegressor(hidden_layer_sizes=hidden, **MLP_KWARGS)
            m.fit(X_scaled[train_idx], y.values[train_idx])
            pred = m.predict(X_scaled[test_idx])
            fold_r2.append(r2_score(y.values[test_idx], pred))
            fold_mae.append(mean_absolute_error(y.values[test_idx], pred))

        # train R² on full data
        mlp_full = MLPRegressor(hidden_layer_sizes=hidden, **MLP_KWARGS)
        mlp_full.fit(X_scaled, y)
        train_r2 = r2_score(y, mlp_full.predict(X_scaled))

        row = {
            'architecture': label,
            'n_layers': len(hidden),
            'neurons_per_layer': hidden[0],
            'total_neurons': sum(hidden),
            'train_r2': train_r2,
            'test_r2_mean': np.mean(fold_r2),
            'test_r2_std': np.std(fold_r2),
            'test_mae_mean': np.mean(fold_mae),
            'test_mae_std': np.std(fold_mae),
            'overfit_gap': train_r2 - np.mean(fold_r2),
        }
        results.append(row)
        print(f"  {label:<18} {row['n_layers']:>6} {hidden[0]:>7} "
              f"{train_r2:>10.4f} {row['test_r2_mean']:>10.4f} "
              f"{row['test_mae_mean']:>10.4f}")

    df = pd.DataFrame(results)
    return df


def _select_best(sweep_df):
    """Pick smallest architecture whose test R² is within 1% of the best."""
    best_r2 = sweep_df['test_r2_mean'].max()
    threshold = best_r2 - 0.01
    candidates = sweep_df[sweep_df['test_r2_mean'] >= threshold]
    chosen = candidates.sort_values('total_neurons').iloc[0]
    return chosen


# ==================================================================
#  Plotting
# ==================================================================

def _plot_sweep(sweep_df, model_name, target_col):
    """Heatmap of test R² over (layers, neurons) and overfit gap chart."""

    # --- Heatmap ---
    pivot = sweep_df.pivot_table(
        index='neurons_per_layer', columns='n_layers',
        values='test_r2_mean', aggfunc='first'
    )
    fig_heat, ax = plt.subplots(figsize=(8, 5))
    import seaborn as sns
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='YlGn',
                linewidths=0.5, linecolor='white', ax=ax)
    ax.set_xlabel('Number of layers', fontweight='bold')
    ax.set_ylabel('Neurons per layer', fontweight='bold')
    ax.set_title(f'{model_name}\nTest R² by Architecture (3-fold CV)',
                 fontweight='bold')
    fig_heat.tight_layout()

    # --- Train vs Test R² line ---
    fig_line, ax2 = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(sweep_df))
    ax2.plot(x_pos, sweep_df['train_r2'].values, 'o-', label='Train R²',
             color='#d73027', linewidth=1.5, markersize=4)
    ax2.plot(x_pos, sweep_df['test_r2_mean'].values, 's-', label='Test R² (CV mean)',
             color='#4575b4', linewidth=1.5, markersize=4)
    ax2.fill_between(
        x_pos,
        sweep_df['test_r2_mean'].values - sweep_df['test_r2_std'].values,
        sweep_df['test_r2_mean'].values + sweep_df['test_r2_std'].values,
        alpha=0.2, color='#4575b4',
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(sweep_df['architecture'].values, rotation=55, ha='right', fontsize=7)
    ax2.set_ylabel('R²', fontweight='bold')
    ax2.set_xlabel('Architecture (neurons x layers)', fontweight='bold')
    ax2.set_title(f'{model_name}\nTrain vs Test R² — Overfitting Diagnostic',
                  fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    fig_line.tight_layout()

    return fig_heat, fig_line


# ==================================================================
#  Transferability
# ==================================================================

def _build_heater_daily_data(heater_id, heater_frame_df, acid_train_all,
                              acid_shot_times_all, regime_bundle, feature_cols):
    """Build Model-1-style feature matrix for any single heater."""
    dfh = heater_frame_df[heater_frame_df['heater_id'] == heater_id].copy()
    dfh['time'] = pd.to_datetime(dfh['time'])
    on_df = dfh[dfh['heater_regime_state'] == 'on'].copy()
    if on_df.empty:
        return None, None

    # htc_max_value from regime data
    regime_max = pd.DataFrame(regime_bundle.get('heater_regime_metrics', []))
    regime_max = regime_max[regime_max['heater_id'] == heater_id][
        ['heater_regime_id', 'htc_max_value']
    ]
    on_df = on_df.merge(regime_max, on='heater_regime_id', how='left')

    # acid daily for this heater's train
    train_letter = heater_id[-1].upper()
    at = acid_train_all[acid_train_all['train'] == train_letter]
    ast = at['shot_start_time'].dropna().sort_values().reset_index(drop=True)
    acid_daily = (
        at.assign(date=lambda d: d['shot_start_time'].dt.normalize())
        .groupby('date', as_index=False)
        .agg(
            mean_start_strength_t_per_kl=('start_strength_t_per_kl', 'mean'),
            mean_finish_strength_t_per_kl=('finish_strength_t_per_kl', 'mean'),
            mean_acid_shot_temp_c=('mean_acid_shot_temp_c', 'mean'),
            mean_shot_duration_h=('shot_duration_h', 'mean'),
            mean_acid_mixing_time_h=('acid_mixing_time_h', 'mean'),
        )
    )
    on_df['date'] = on_df['time'].dt.normalize()
    on_df = on_df.merge(acid_daily, on='date', how='left')

    if not ast.empty:
        on_df = (
            pd.merge_asof(
                on_df.sort_values('time'),
                ast.to_frame(name='last_acid_shot_time'),
                left_on='time', right_on='last_acid_shot_time',
                direction='backward',
            ).sort_index()
        )
        on_df['days_since_last_acid_shot'] = (
            (on_df['time'] - on_df['last_acid_shot_time']).dt.total_seconds() / 86400.0
        )
    else:
        on_df['days_since_last_acid_shot'] = np.nan

    # train-specific acid columns: map to the generic column names used by 16A
    train_lower = train_letter.lower()
    source_count = f'train_{train_lower}_acid_shot_count'
    source_vol = f'train_{train_lower}_acid_shot_volume_kl'
    target_count = f'train_{HEATER_ID[-1].lower()}_acid_shot_count'
    target_vol = f'train_{HEATER_ID[-1].lower()}_acid_shot_volume_kl'
    if source_count in on_df.columns and target_count not in on_df.columns:
        on_df[target_count] = on_df[source_count]
    if source_vol in on_df.columns and target_vol not in on_df.columns:
        on_df[target_vol] = on_df[source_vol]

    available = [c for c in feature_cols if c in on_df.columns]
    target = 'htc_max_value'
    if target not in on_df.columns:
        return None, None

    data = on_df[available + [target]].copy()
    data = data.dropna(axis=1, how='all')
    data = data.fillna(data.median(numeric_only=True)).dropna(axis=1)

    y = data.pop(target) if target in data.columns else None
    # ensure same feature ordering; fill any missing columns with 0
    X = pd.DataFrame(0, index=data.index, columns=feature_cols)
    for c in feature_cols:
        if c in data.columns:
            X[c] = data[c].values
    return X, y


def _build_heater_regime_data(heater_id, heater_frame_df, acid_train_all,
                               acid_shot_times_all, regime_bundle, feature_cols):
    """Build Model-2-style feature matrix for any single heater."""
    dfh = heater_frame_df[heater_frame_df['heater_id'] == heater_id].copy()
    dfh['time'] = pd.to_datetime(dfh['time'])

    regime_df = pd.DataFrame(regime_bundle.get('heater_regime_metrics', []))
    regime_df = regime_df[
        (regime_df['heater_id'] == heater_id) & (regime_df['is_on'] == True)
    ].copy().reset_index(drop=True)
    if regime_df.empty:
        return None, None
    regime_df['start_time'] = pd.to_datetime(regime_df['start_time'])
    regime_df['stop_time'] = pd.to_datetime(regime_df['stop_time'])

    train_letter = heater_id[-1].upper()
    at = acid_train_all[acid_train_all['train'] == train_letter]
    ast = at['shot_start_time'].dropna().sort_values().reset_index(drop=True)

    plant_cols = [
        'plant_avg_liquor_solids_g_l', 'plant_avg_liquor_caustic_ratio',
        'plant_avg_liquor_caustic_conc_g_l', 'plant_avg_maxht_dose',
        'plant_u2_east_pump_flow_kl_hr', 'plant_u2_west_pump_flow_kl_hr',
        'plant_acid_shot_count', 'plant_acid_shot_volume_kl',
    ]
    avail_plant = [c for c in plant_cols if c in dfh.columns]

    rows = []
    for _, reg in regime_df.iterrows():
        window = dfh[(dfh['time'] >= reg['start_time']) & (dfh['time'] <= reg['stop_time'])]
        pm = window[avail_plant].mean().to_dict() if not window.empty else {}
        aw = at[(at['shot_start_time'] >= reg['start_time']) &
                (at['shot_start_time'] <= reg['stop_time'])]
        am = (aw[['start_strength_t_per_kl', 'finish_strength_t_per_kl',
                   'shot_duration_h', 'acid_mixing_time_h']].mean().to_dict()
              if not aw.empty else {})
        if not ast.empty:
            prior = ast[ast <= reg['start_time']]
            dsla = (reg['start_time'] - prior.iloc[-1]).total_seconds() / 86400.0 \
                if not prior.empty else np.nan
        else:
            dsla = np.nan
        row = {
            'htc_start_value': reg.get('htc_start_value'),
            'htc_mean_value': reg.get('htc_mean_value'),
            'htc_max_value': reg.get('htc_max_value'),
            'elapsed_days': reg.get('elapsed_days'),
            'outlet_temp_mean_value': reg.get('outlet_temp_mean_value'),
            'htc_linear_decay_rate_per_day': reg.get('htc_linear_decay_rate_per_day'),
            'days_since_last_acid_shot': dsla,
        }
        row.update(pm)
        row.update({
            'mean_start_strength_t_per_kl': am.get('start_strength_t_per_kl'),
            'mean_shot_duration_h': am.get('shot_duration_h'),
        })
        rows.append(row)

    data = pd.DataFrame(rows)
    data = data.dropna(axis=1, how='all')
    data = data.fillna(data.median(numeric_only=True)).dropna(axis=1)

    target = 'htc_linear_decay_rate_per_day'
    y = data.pop(target) if target in data.columns else None
    X = pd.DataFrame(0, index=data.index, columns=feature_cols)
    for c in feature_cols:
        if c in data.columns:
            X[c] = data[c].values
    return X, y


def _evaluate_transferability(model_name, target_col, best_arch, scaler, mlp,
                              feature_cols, heater_frame_df, acid_train_all,
                              acid_shot_times_all, regime_bundle,
                              builder_fn):
    """Predict on every heater and report R² / MAE."""
    print(f"\n{'='*70}")
    print(f"Transferability — {model_name}")
    print(f"{'='*70}")

    rows = []
    for hid in sorted(set(heater_frame_df['heater_id'].unique())):
        X_h, y_h = builder_fn(
            hid, heater_frame_df, acid_train_all, acid_shot_times_all,
            regime_bundle, feature_cols,
        )
        if X_h is None or y_h is None or len(y_h) < 5:
            continue
        X_h_scaled = scaler.transform(X_h)
        y_pred = mlp.predict(X_h_scaled)
        r2 = r2_score(y_h, y_pred)
        mae = mean_absolute_error(y_h, y_pred)
        is_train = (hid == HEATER_ID)
        rows.append({
            'heater_id': hid,
            'n_samples': len(y_h),
            'r2': r2,
            'mae': mae,
            'set': 'train (16A)' if is_train else 'transfer',
        })
        flag = '  ← training heater' if is_train else ''
        print(f"  {hid:<6}  n={len(y_h):>5}  R²={r2:>8.4f}  MAE={mae:>10.4f}{flag}")

    return pd.DataFrame(rows)


def _plot_transferability(transfer_df, model_name, target_col):
    """Bar chart of R² by heater, coloured by train/transfer."""
    if transfer_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(12, 5))
    colours = ['#d73027' if s == 'train (16A)' else '#4575b4'
               for s in transfer_df['set']]
    ax.bar(transfer_df['heater_id'], transfer_df['r2'], color=colours,
           edgecolor='white', linewidth=0.5)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_ylabel('R²', fontweight='bold')
    ax.set_xlabel('Heater', fontweight='bold')
    ax.set_title(f'{model_name}\nTransferability: R² on All Heaters '
                 f'(trained on {HEATER_ID})', fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=7)
    ax.grid(axis='y', alpha=0.3)
    # legend
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor='#d73027', label='Training heater (16A)'),
        Patch(facecolor='#4575b4', label='Transfer (unseen heater)'),
    ], fontsize=9)
    fig.tight_layout()
    return fig


# ==================================================================
#  Main
# ==================================================================

if __name__ == '__main__':
    import alumina_optimisation.data_structs as dstruct

    if dstruct.HEATER_FRAME_DF.empty:
        sys.exit("ERROR: No data loaded. Run 'python main.py' first.")

    # prepare acid_train_all for transferability (all trains)
    acid_train_all = dstruct.ACID_SHOT_DF.copy()
    acid_train_all['shot_start_time'] = pd.to_datetime(acid_train_all['shot_start_time'])
    acid_shot_times_all = acid_train_all['shot_start_time'].dropna().sort_values().reset_index(drop=True)

    m1_X, m1_y, m2_X, m2_y, hf_df, _, _, regime_bundle = _prepare_data(dstruct)

    # ============================================================
    #  MODEL 1 — htc_max_value
    # ============================================================
    print("\n" + "█" * 70)
    print("  MODEL 1: Predicting htc_max_value")
    print("█" * 70)

    sweep1 = _sweep_architectures(m1_X, m1_y, 'Model 1 — htc_max_value')
    best1 = _select_best(sweep1)
    print(f"\n  → Selected architecture: {best1['architecture']} "
          f"(test R² = {best1['test_r2_mean']:.4f}, "
          f"overfit gap = {best1['overfit_gap']:.4f})")

    # train final model
    scaler1 = StandardScaler().fit(m1_X)
    mlp1 = MLPRegressor(
        hidden_layer_sizes=tuple([int(best1['neurons_per_layer'])] * int(best1['n_layers'])),
        activation='relu', solver='adam', max_iter=800,
        early_stopping=True, validation_fraction=0.15,
        random_state=RANDOM_STATE, n_iter_no_change=15,
    )
    mlp1.fit(scaler1.transform(m1_X), m1_y)

    # plots
    fig1_heat, fig1_line = _plot_sweep(sweep1, 'Model 1 — htc_max_value', 'htc_max_value')
    transfer1 = _evaluate_transferability(
        'Model 1 — htc_max_value', 'htc_max_value',
        best1, scaler1, mlp1, list(m1_X.columns),
        hf_df, acid_train_all, acid_shot_times_all, regime_bundle,
        _build_heater_daily_data,
    )
    fig1_transfer = _plot_transferability(transfer1, 'Model 1 — htc_max_value', 'htc_max_value')

    # save
    sweep1.to_csv(OUTPUT_DIR / 'model1_maxhtc_architecture_sweep.csv', index=False)
    transfer1.to_csv(OUTPUT_DIR / 'model1_maxhtc_transferability.csv', index=False)
    fig1_heat.savefig(OUTPUT_DIR / 'model1_maxhtc_sweep_heatmap.png', dpi=150, bbox_inches='tight')
    fig1_line.savefig(OUTPUT_DIR / 'model1_maxhtc_train_vs_test.png', dpi=150, bbox_inches='tight')
    if fig1_transfer:
        fig1_transfer.savefig(OUTPUT_DIR / 'model1_maxhtc_transferability.png', dpi=150, bbox_inches='tight')
    print(f"\n  Model 1 outputs saved to: {OUTPUT_DIR}")

    # ============================================================
    #  MODEL 2 — htc_linear_decay_rate_per_day
    # ============================================================
    print("\n" + "█" * 70)
    print("  MODEL 2: Predicting htc_linear_decay_rate_per_day")
    print("█" * 70)

    sweep2 = _sweep_architectures(m2_X, m2_y, 'Model 2 — htc_linear_decay_rate_per_day')
    best2 = _select_best(sweep2)
    print(f"\n  → Selected architecture: {best2['architecture']} "
          f"(test R² = {best2['test_r2_mean']:.4f}, "
          f"overfit gap = {best2['overfit_gap']:.4f})")

    # train final model
    scaler2 = StandardScaler().fit(m2_X)
    mlp2 = MLPRegressor(
        hidden_layer_sizes=tuple([int(best2['neurons_per_layer'])] * int(best2['n_layers'])),
        activation='relu', solver='adam', max_iter=800,
        early_stopping=True, validation_fraction=0.15,
        random_state=RANDOM_STATE, n_iter_no_change=15,
    )
    mlp2.fit(scaler2.transform(m2_X), m2_y)

    # plots
    fig2_heat, fig2_line = _plot_sweep(sweep2, 'Model 2 — htc_linear_decay_rate_per_day',
                                       'htc_linear_decay_rate_per_day')
    transfer2 = _evaluate_transferability(
        'Model 2 — htc_linear_decay_rate_per_day', 'htc_linear_decay_rate_per_day',
        best2, scaler2, mlp2, list(m2_X.columns),
        hf_df, acid_train_all, acid_shot_times_all, regime_bundle,
        _build_heater_regime_data,
    )
    fig2_transfer = _plot_transferability(
        transfer2, 'Model 2 — htc_linear_decay_rate_per_day',
        'htc_linear_decay_rate_per_day',
    )

    # save
    sweep2.to_csv(OUTPUT_DIR / 'model2_decay_architecture_sweep.csv', index=False)
    transfer2.to_csv(OUTPUT_DIR / 'model2_decay_transferability.csv', index=False)
    fig2_heat.savefig(OUTPUT_DIR / 'model2_decay_sweep_heatmap.png', dpi=150, bbox_inches='tight')
    fig2_line.savefig(OUTPUT_DIR / 'model2_decay_train_vs_test.png', dpi=150, bbox_inches='tight')
    if fig2_transfer:
        fig2_transfer.savefig(OUTPUT_DIR / 'model2_decay_transferability.png', dpi=150, bbox_inches='tight')
    print(f"\n  Model 2 outputs saved to: {OUTPUT_DIR}")

    # ============================================================
    #  Summary
    # ============================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for name, best, sweep in [
        ('Model 1 (htc_max_value)', best1, sweep1),
        ('Model 2 (htc_linear_decay_rate_per_day)', best2, sweep2),
    ]:
        print(f"\n  {name}:")
        print(f"    Best test R²:           {sweep['test_r2_mean'].max():.4f}")
        print(f"    Selected architecture:   {best['architecture']}")
        print(f"    Selected test R²:        {best['test_r2_mean']:.4f}")
        print(f"    Selected train R²:       {best['train_r2']:.4f}")
        print(f"    Overfit gap:             {best['overfit_gap']:.4f}")

    plt.show()
