
# PCA Analysis — Heater 16A
# PCA 1: Factors impacting plant_avg_maxht_dose (daily on-regime timeseries)
# PCA 2: Factors impacting htc_linear_decay_rate_per_day (per-regime metrics)

import sys
from pathlib import Path as _Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _run_pca(data, title, colour_series=None, colour_label='Regime'):
    """Fit PCA, produce scree plot and biplot, print loadings."""
    var_labels = [f"V{i+1}: {col}" for i, col in enumerate(data.columns)]
    emph_vars = {'htc_max_value', 'htc_linear_decay_rate_per_day'}

    X = StandardScaler().fit_transform(data)
    model = PCA()
    scores = model.fit_transform(X)
    ev = model.explained_variance_ratio_
    loadings = model.components_[:2].T

    print(f"\n{'='*70}")
    print(title)
    print(f"{'='*70}")
    print(f"Feature matrix: {data.shape[0]} rows x {data.shape[1]} columns")
    print(f"Columns: {list(data.columns)}")
    print(f"Explained variance ratio: {np.round(ev, 4)}")
    print(f"Cumulative: {np.round(np.cumsum(ev), 4)}")

    # scree plot
    fig_scree, ax_scree = plt.subplots(figsize=(9, 4))
    ax_scree.bar(np.arange(len(ev)), ev, color='steelblue')
    ax_scree.plot(np.arange(len(ev)), np.cumsum(ev), 'o--', color='darkorange',
                  label='Cumulative')
    ax_scree.set_xlabel('PC', fontweight='bold')
    ax_scree.set_ylabel('Explained variance ratio', fontweight='bold')
    ax_scree.set_title(f'{title} — Scree Plot', fontweight='bold')
    ax_scree.legend(fontsize=9)
    ax_scree.grid(alpha=0.3)
    fig_scree.tight_layout()

    # biplot (variables only)
    fig_bi, ax_bi = plt.subplots(figsize=(11, 8))
    cmap = plt.colormaps.get_cmap('tab20')
    var_colours = [cmap(i % cmap.N) for i in range(len(data.columns))]

    score_scale = max(np.abs(scores[:, :2]).max(), 1)
    load_scale = max(np.abs(loadings).max(), 1e-9)
    sf = score_scale / load_scale * 0.6
    x_label_pos = []
    y_label_pos = []
    for i, col in enumerate(data.columns):
        is_emph = col in emph_vars
        lw = 3.0 if is_emph else 1.6
        txt_weight = 'heavy' if is_emph else 'bold'
        x_end = loadings[i, 0] * sf
        y_end = loadings[i, 1] * sf
        x_txt = x_end * 1.12
        y_txt = y_end * 1.12
        ax_bi.plot(
            [0, x_end],
            [0, y_end],
            color=var_colours[i],
            alpha=0.9,
            linewidth=lw,
        )
        ax_bi.text(x_txt, y_txt,
                   f'V{i+1}', color=var_colours[i], fontsize=8, fontweight=txt_weight,
                   ha='center', va='center')
        x_label_pos.append(x_txt)
        y_label_pos.append(y_txt)

    max_extent = max(
        1.0,
        float(np.max(np.abs(np.concatenate([np.array(x_label_pos), np.array(y_label_pos)]))))
    )
    axis_limit = max_extent * 1.12
    ax_bi.set_xlim(-axis_limit, axis_limit)
    ax_bi.set_ylim(-axis_limit, axis_limit)

    ax_bi.axhline(0, color='k', linewidth=0.4, alpha=0.4)
    ax_bi.axvline(0, color='k', linewidth=0.4, alpha=0.4)
    ax_bi.set_xlabel(f'PC1 ({ev[0]:.1%})', fontweight='bold')
    ax_bi.set_ylabel(f'PC2 ({ev[1]:.1%})', fontweight='bold')
    ax_bi.set_title(title, fontweight='bold')
    ax_bi.grid(alpha=0.3)

    var_legend_handles = [
        Line2D(
            [0], [0],
            color=var_colours[i],
            lw=(3.0 if data.columns[i] in emph_vars else 1.8),
            label=lbl,
        )
        for i, lbl in enumerate(var_labels)
    ]
    ax_bi.legend(
        handles=var_legend_handles,
        title='Variables',
        fontsize=7,
        framealpha=0.9,
        loc='center left',
        bbox_to_anchor=(1.02, 0.5)
    )
    fig_bi.tight_layout()

    load_df = pd.DataFrame(loadings, index=data.columns, columns=['PC1', 'PC2'])
    load_df['PC1_abs'] = load_df['PC1'].abs()
    print("\nVariable loadings (sorted by |PC1|):")
    print(load_df.sort_values('PC1_abs', ascending=False)[['PC1', 'PC2']].to_string())

    return fig_scree, fig_bi



if __name__ == '__main__':
    _PROJECT_ROOT = _Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_PROJECT_ROOT / 'src'))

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
        'plant_avg_steam_600kpa_mono_tph',
        'plant_avg_steam_600kpa_tri_tph',
        'plant_avg_u2_600_valve_opening',
        'plant_avg_maxht_dose',
        # Acid shot plant-wide aggregates
        'plant_acid_shot_count',
        'plant_acid_shot_volume_kl',
        'plant_acid_scale_removed_t',
        'plant_acid_scaling_rate_t_per_d',
        # Acid shot train-specific aggregates (heater's own train)
        f'train_{HEATER_ID[-1].lower()}_acid_shot_count',
        f'train_{HEATER_ID[-1].lower()}_acid_shot_volume_kl',
        # Per-shot acid properties merged from acid shot history
        'mean_start_strength_t_per_kl',
        'mean_finish_strength_t_per_kl',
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

    regime_colour1 = None
    if 'heater_regime_id' in on_df.columns:
        regime_colour1 = on_df.loc[pca1_data.index, 'heater_regime_id'].reset_index(drop=True)
        pca1_data = pca1_data.reset_index(drop=True)

    _run_pca(
        pca1_data,
        title=f'PCA 1 — Factors Impacting MaxHTC (Heater {HEATER_ID})',
        colour_series=regime_colour1,
        colour_label='Regime',
    )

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
        'plant_avg_steam_600kpa_mono_tph',
        'plant_avg_steam_600kpa_tri_tph',
        'plant_acid_shot_count',
        'plant_acid_shot_volume_kl',
        'plant_acid_scale_removed_t',
        'plant_acid_scaling_rate_t_per_d',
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
            'mean_finish_strength_t_per_kl': acid_means.get('finish_strength_t_per_kl'),
            'mean_shot_duration_h':          acid_means.get('shot_duration_h'),
            'mean_acid_mixing_time_h':       acid_means.get('acid_mixing_time_h'),
        })
        regime_rows.append(row)

    pca2_data = pd.DataFrame(regime_rows)
    pca2_data = pca2_data.dropna(axis=1, how='all')
    pca2_data = pca2_data.loc[:, pca2_data.std() > 0]
    pca2_data = pca2_data.fillna(pca2_data.median(numeric_only=True)).dropna(axis=1)

    regime_colour2 = regime_df['heater_regime_id'].reset_index(drop=True) \
        if 'heater_regime_id' in regime_df.columns else None

    _run_pca(
        pca2_data,
        title=f'PCA 2 — Factors Impacting HTC Decay Rate (Heater {HEATER_ID})',
        colour_series=regime_colour2,
        colour_label='Regime',
    )

    plt.show()
