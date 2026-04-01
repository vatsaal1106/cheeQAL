
# Correlation Matrix Analysis — Heater 16A
# Matrix 1: Factors impacting htc_max_value (daily on-regime timeseries)
# Matrix 2: Factors impacting htc_linear_decay_rate_per_day (per-regime metrics)

import sys
from pathlib import Path as _Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def _run_correlation_matrix(data, target_col, title):
    """Compute Pearson correlation matrix, plot heatmap and sorted bar chart."""
    print(f"\n{'='*70}")
    print(title)
    print(f"{'='*70}")
    print(f"Feature matrix: {data.shape[0]} rows x {data.shape[1]} columns")
    print(f"Columns: {list(data.columns)}")

    corr = data.corr(method='pearson')

    # --- heatmap ---
    fig_heat, ax_heat = plt.subplots(figsize=(max(10, len(data.columns) * 0.7),
                                               max(8, len(data.columns) * 0.6)))
    mask = np.zeros_like(corr, dtype=bool)
    mask[np.triu_indices_from(mask, k=1)] = True  # upper triangle
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        vmin=-1, vmax=1,
        linewidths=0.5,
        linecolor='white',
        ax=ax_heat,
        annot_kws={'size': 7},
    )
    ax_heat.set_title(f'{title} — Correlation Matrix', fontweight='bold', pad=14)
    ax_heat.tick_params(axis='x', rotation=45, labelsize=8)
    ax_heat.tick_params(axis='y', rotation=0, labelsize=8)
    fig_heat.tight_layout()

    # --- bar chart: correlations of every other variable with the target ---
    if target_col in corr.columns:
        target_corr = (
            corr[target_col]
            .drop(labels=target_col)
            .sort_values(key=lambda s: s.abs(), ascending=False)
        )
        colours = ['#d73027' if v > 0 else '#4575b4' for v in target_corr]
        fig_bar, ax_bar = plt.subplots(figsize=(9, max(4, len(target_corr) * 0.45)))
        bars = ax_bar.barh(target_corr.index[::-1], target_corr.values[::-1],
                           color=colours[::-1], edgecolor='white', linewidth=0.5)
        ax_bar.axvline(0, color='black', linewidth=0.8)
        ax_bar.set_xlabel(f'Pearson r with {target_col}', fontweight='bold')
        ax_bar.set_title(f'{title}\nCorrelation with {target_col}', fontweight='bold')
        ax_bar.set_xlim(-1.1, 1.1)
        ax_bar.grid(axis='x', alpha=0.3)
        fig_bar.tight_layout()

        print(f"\nCorrelations with '{target_col}' (sorted by |r|):")
        print(target_corr.to_string())
    else:
        print(f"  Warning: target column '{target_col}' not in data — bar chart skipped.")
        fig_bar = None

    return fig_heat, fig_bar



if __name__ == '__main__':
    _PROJECT_ROOT = _Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_PROJECT_ROOT / 'src'))

    _OUTPUT_DIR = _Path(__file__).resolve().parent / 'correlation matrix outputs'
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    import alumina_optimisation.data_structs as dstruct

    HEATER_ID = '16A'

    if dstruct.HEATER_FRAME_DF.empty:
        sys.exit("ERROR: No data loaded. Run 'python main.py' first to generate cleaned_data.json.")

    _regime_bundle = dstruct.ANALYSIS.get('heater_regime_decay', {})

    # ==============================================================
    # PCA 1 — Factors impacting MaxHT dose  (daily on-regime rows)
    # ==============================================================
    print("\nLoading heater 16A daily frame...")
    df16 = dstruct.HEATER_FRAME_DF[dstruct.HEATER_FRAME_DF['heater_id'] == HEATER_ID].copy()
    df16['time'] = pd.to_datetime(df16['time'])

    # Keep only active (on) regime days
    on_df = df16[df16['heater_regime_state'] == 'on'].copy()
    print(f"  {len(on_df)} on-regime rows out of {len(df16)} total")

    # Join per-regime htc_max_value from regime data onto daily rows
    _regime_max = pd.DataFrame(_regime_bundle.get('heater_regime_metrics', []))
    _regime_max = _regime_max[_regime_max['heater_id'] == HEATER_ID][
        ['heater_regime_id', 'htc_max_value']
    ]
    on_df = on_df.merge(_regime_max, on='heater_regime_id', how='left')

    # Pre-process per-shot acid history for this heater's train (reused in PCA2)
    _train_letter = HEATER_ID[-1].upper()
    _acid_train = dstruct.ACID_SHOT_DF.copy()
    _acid_train['shot_start_time'] = pd.to_datetime(_acid_train['shot_start_time'])
    _acid_train = _acid_train[_acid_train['train'] == _train_letter]
    _acid_shot_times = _acid_train['shot_start_time'].dropna().sort_values().reset_index(drop=True)
    # Aggregate per-day: mean concentration, duration, mixing time
    _acid_daily = (
        _acid_train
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
    on_df = on_df.merge(_acid_daily, on='date', how='left')
    if not _acid_shot_times.empty:
        _acid_shot_frame = _acid_shot_times.to_frame(name='last_acid_shot_time')
        on_df = (
            pd.merge_asof(
                on_df.sort_values('time'),
                _acid_shot_frame,
                left_on='time',
                right_on='last_acid_shot_time',
                direction='backward',
            )
            .sort_index()
        )
        on_df['days_since_last_acid_shot'] = (
            (on_df['time'] - on_df['last_acid_shot_time']).dt.total_seconds() / 86400.0
        )
    else:
        on_df['days_since_last_acid_shot'] = np.nan

    PCA1_FEATURES = [
        'htc',
        'htc_max_value',
        'outlet_temp_c',
        'days_online',
        'plant_u2_east_pump_flow_kl_hr',
        'plant_u2_west_pump_flow_kl_hr',
        'plant_avg_liquor_solids_g_l',
        'plant_avg_liquor_caustic_ratio',
        'plant_avg_liquor_caustic_conc_g_l',
        # Acid shot train-specific aggregates (heater's own train)
        f'train_{HEATER_ID[-1].lower()}_acid_shot_count',
        f'train_{HEATER_ID[-1].lower()}_acid_shot_volume_kl',
        # Per-shot acid properties merged from acid shot history
        'mean_start_strength_t_per_kl',
        'mean_acid_shot_temp_c',
        'mean_shot_duration_h',
        'mean_acid_mixing_time_h',
        'days_since_last_acid_shot',
    ]
    pca1_cols = [c for c in PCA1_FEATURES if c in on_df.columns]
    missing1 = [c for c in PCA1_FEATURES if c not in on_df.columns]
    if missing1:
        print(f"  PCA1 — missing columns skipped: {missing1}")

    pca1_data = on_df[pca1_cols].copy()
    pca1_data = pca1_data.dropna(axis=1, how='all')
    pca1_data = pca1_data.loc[:, pca1_data.std() > 0]
    pca1_data = pca1_data.fillna(pca1_data.median(numeric_only=True)).dropna(axis=1)

    pca1_data = pca1_data.reset_index(drop=True)

    _figs1 = _run_correlation_matrix(
        pca1_data,
        target_col='htc_max_value',
        title=f'Correlation 1 — Factors Impacting MaxHTC (Heater {HEATER_ID})',
    )
    _figs1[0].savefig(_OUTPUT_DIR / f'{HEATER_ID}_corr1_maxhtc_heatmap.png', dpi=150, bbox_inches='tight')
    if _figs1[1] is not None:
        _figs1[1].savefig(_OUTPUT_DIR / f'{HEATER_ID}_corr1_maxhtc_bar.png', dpi=150, bbox_inches='tight')
    print(f"  Saved Correlation 1 plots to: {_OUTPUT_DIR}")

    # ==============================================================
    # PCA 2 — Factors impacting HTC decay rate  (per on-regime)
    # ==============================================================
    print("\nLoading regime metrics...")
    regime_records = _regime_bundle.get('heater_regime_metrics', [])
    regime_df = pd.DataFrame(regime_records)
    regime_df = regime_df[
        (regime_df['heater_id'] == HEATER_ID) & (regime_df['is_on'] == True)
    ].copy().reset_index(drop=True)
    regime_df['start_time'] = pd.to_datetime(regime_df['start_time'])
    regime_df['stop_time'] = pd.to_datetime(regime_df['stop_time'])
    print(f"  {len(regime_df)} on-regime records for {HEATER_ID}")

    plant_cols = [
        'plant_avg_liquor_solids_g_l',
        'plant_avg_liquor_caustic_ratio',
        'plant_avg_liquor_caustic_conc_g_l',
        'plant_avg_maxht_dose',
        'plant_u2_east_pump_flow_kl_hr',
        'plant_u2_west_pump_flow_kl_hr',
        'plant_acid_shot_count',
        'plant_acid_shot_volume_kl',
    ]
    avail_plant = [c for c in plant_cols if c in df16.columns]

    regime_rows = []
    for _, reg in regime_df.iterrows():
        window = df16[
            (df16['time'] >= reg['start_time']) &
            (df16['time'] <= reg['stop_time'])
        ]
        plant_means = window[avail_plant].mean().to_dict() if not window.empty else {}
        # Aggregate per-shot acid properties over the regime window
        acid_window = _acid_train[
            (_acid_train['shot_start_time'] >= reg['start_time']) &
            (_acid_train['shot_start_time'] <= reg['stop_time'])
        ]
        acid_means = (
            acid_window[['start_strength_t_per_kl', 'finish_strength_t_per_kl',
                         'shot_duration_h', 'acid_mixing_time_h']].mean().to_dict()
            if not acid_window.empty else {}
        )
        if not _acid_shot_times.empty:
            prior_shots = _acid_shot_times[_acid_shot_times <= reg['start_time']]
            days_since_last_acid_shot = (
                (reg['start_time'] - prior_shots.iloc[-1]).total_seconds() / 86400.0
                if not prior_shots.empty else np.nan
            )
        else:
            days_since_last_acid_shot = np.nan
        row = {
            'htc_start_value':               reg.get('htc_start_value'),
            'htc_mean_value':                reg.get('htc_mean_value'),
            'htc_max_value':                 reg.get('htc_max_value'),
            'elapsed_days':                  reg.get('elapsed_days'),
            'outlet_temp_mean_value':        reg.get('outlet_temp_mean_value'),
            'htc_linear_decay_rate_per_day': reg.get('htc_linear_decay_rate_per_day'),
            'days_since_last_acid_shot':     days_since_last_acid_shot,
        }
        row.update(plant_means)
        row.update({
            'mean_start_strength_t_per_kl':  acid_means.get('start_strength_t_per_kl'),
            'mean_shot_duration_h':          acid_means.get('shot_duration_h'),
        })
        regime_rows.append(row)

    pca2_data = pd.DataFrame(regime_rows)
    pca2_data = pca2_data.dropna(axis=1, how='all')
    pca2_data = pca2_data.loc[:, pca2_data.std() > 0]
    pca2_data = pca2_data.fillna(pca2_data.median(numeric_only=True)).dropna(axis=1)

    _figs2 = _run_correlation_matrix(
        pca2_data,
        target_col='htc_linear_decay_rate_per_day',
        title=f'Correlation 2 — Factors Impacting HTC Decay Rate (Heater {HEATER_ID})',
    )
    _figs2[0].savefig(_OUTPUT_DIR / f'{HEATER_ID}_corr2_htc_decay_heatmap.png', dpi=150, bbox_inches='tight')
    if _figs2[1] is not None:
        _figs2[1].savefig(_OUTPUT_DIR / f'{HEATER_ID}_corr2_htc_decay_bar.png', dpi=150, bbox_inches='tight')
    print(f"  Saved Correlation 2 plots to: {_OUTPUT_DIR}")

    plt.show()
