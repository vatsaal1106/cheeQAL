# Time series analysis for acid shot events
# Standalone frequency/volume analysis + impact correlation with HTC data
#
# Acid shot data comes from 'Shot History' or 'Ops Summary' sheets in the
# Acid Shot History workbook.  Shot labels (e.g. AH1, BL2, KEVAP) identify
# which heat exchanger was cleaned.

import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Mapping from cleaned JSON snake_case columns to pipeline PascalCase names
_JSON_TO_PIPELINE_COLS = {
    'shot_start_time': 'ShotStartTime',
    'shot_finish_time': 'ShotFinishTime',
    'shot': 'Shot',
    'dol': 'DOL',
    'shot_volume_kl': 'ShotVolume_kL',
    'acid_mixing_time_h': 'AcidMixingTime_h',
    'shot_duration_h': 'ShotDuration_h',
    'start_strength_t_per_kl': 'StartStrength_pct',
    'finish_strength_t_per_kl': 'FinishStrength_pct',
    'mean_acid_shot_temp_c': 'MeanAcidTemp_C',
    'max_acid_temp_c': 'MaxAcidTemp_C',
    'scale_removed_t': 'ScaleRemoved_t',
    'scaling_rate_t_per_d': 'ScalingRate_td',
}


# ============================================================================
# DATA LOADING
# ============================================================================

# Columns to keep from the Shot History sheet (header row 15, data from row 17+)
_SHOT_HISTORY_HEADER_ROW = 14  # 0-indexed
_SHOT_HISTORY_DATA_START = 16  # 0-indexed

_SHOT_HISTORY_COLS = {
    0: 'DilutionFillStart',
    1: 'ShotStartTime',
    2: 'ShotFinishTime',
    5: 'Crew',
    6: 'AcidStation',
    7: 'Shot',
    8: 'HeatersWithTubeLeaks',
    10: 'SpikedShot',
    12: 'ShotVolume_kL',
    13: 'DOL',
    14: 'WaterDirection',
    15: 'AcidStartDirection',
    16: 'AcidEndDirection',
    17: 'AcidMixingTime_h',
    18: 'ShotDuration_h',
    19: 'StartStrength_pct',
    20: 'FinishStrength_pct',
    23: 'MeanAcidTemp_C',
    24: 'MaxAcidTemp_C',
    25: 'AveFlow_kLh',
    28: 'ScaleRemoved_t',
    29: 'ScalingRate_td',
    30: 'TimeSinceLastShot_h',
}

# Columns to keep from the Ops Summary sheet (header row 2, data from row 5+)
_OPS_SUMMARY_COLS = {
    0: 'ShotStartTime',
    1: 'AcidStation',
    2: 'Shot',
    3: 'Crew',
    5: 'SpikedShot',
    6: 'ShotVolume_kL',
    7: 'InhibitorTankLevelChange',
    8: 'WaterDirection',
    9: 'AcidStartDirection',
    10: 'StartStrength_pct',
    11: 'FinishStrength_pct',
    12: 'MaxAcidTemp_C',
    13: 'AveFlow_kLh',
    14: 'ScaleRemoved_t',
    15: 'ScalingRate_td',
    16: 'TimeSinceLastShot_h',
    18: 'AcidMixingTime_h',
    19: 'ShotDuration_h',
}


def _classify_lp_hp(acid_df, shot_col='Shot'):
    """Return a Series labelling each row as 'LP', 'HP', or 'Other'."""
    def _label(val):
        s = str(val).strip().upper()
        if re.search(r'H\d', s):
            return 'HP'
        if re.search(r'L\d', s):
            return 'LP'
        return 'Other'
    return acid_df[shot_col].map(_label)


def plot_acid_shot_overview(acid_df, time_col='ShotStartTime', shot_col='Shot'):
    """
    5-panel vertically stacked figure: Shot Volume, Acid Mixing Time,
    Shot Duration, Scale Removed, Scaling Rate — grouped by LP / HP.
    """
    df = acid_df.copy()
    df['_group'] = _classify_lp_hp(df, shot_col)
    df = df[df['_group'].isin(['LP', 'HP'])]

    metrics = [
        ('ShotVolume_kL', 'Shot Volume (kL)'),
        ('AcidMixingTime_h', 'Acid Mixing Time (h)'),
        ('ShotDuration_h', 'Shot Duration (h)'),
        ('ScaleRemoved_t', 'Scale Removed (t)'),
        ('ScalingRate_td', 'Scaling Rate (t/d)'),
    ]
    metrics = [(col, label) for col, label in metrics if col in df.columns]

    fig, axes = plt.subplots(len(metrics), 1,
                             figsize=(14, 3 * len(metrics)), sharex=True)
    if len(metrics) == 1:
        axes = [axes]

    colors = {'HP': 'steelblue', 'LP': 'darkorange'}
    markers = {'HP': 'o', 'LP': 'x'}

    for ax, (col, label) in zip(axes, metrics):
        for group in ['HP', 'LP']:
            mask = df['_group'] == group
            subset = df.loc[mask].dropna(subset=[col]).sort_values(time_col)
            ax.plot(subset[time_col], subset[col],
                    marker=markers[group], markersize=4, linewidth=0.8,
                    alpha=0.7, label=group, color=colors[group])
        ax.set_ylabel(label)
        ax.set_title(f'{label} vs Time')
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel('Time')
    fig.tight_layout()
    return fig


def load_acid_shot_data(filepath, sheet='Ops Summary'):
    """
    Load acid shot event data from the Acid Shot History workbook.

    Parameters
    ----------
    filepath : str or Path
        Path to the .xlsm workbook.
    sheet : str
        Which sheet to read: 'Ops Summary' (cleaner) or 'Shot History' (full).

    Returns
    -------
    pd.DataFrame
        Cleaned event DataFrame sorted by ShotStartTime, with columns:
        ShotStartTime, Shot (heater label), ShotVolume_kL, ShotDuration_h,
        ScaleRemoved_t, ScalingRate_td, etc.
    """
    filepath = Path(filepath)

    if sheet == 'Ops Summary':
        col_map = _OPS_SUMMARY_COLS
        header_row = 1   # 0-indexed
        data_start = 4   # 0-indexed (row 5 is first numeric data row)
    else:
        col_map = _SHOT_HISTORY_COLS
        header_row = _SHOT_HISTORY_HEADER_ROW
        data_start = _SHOT_HISTORY_DATA_START

    raw = pd.read_excel(filepath, sheet_name=sheet, header=None)

    # Select only the columns we care about
    usecols = sorted(col_map.keys())
    usecols = [c for c in usecols if c < raw.shape[1]]
    df = raw.iloc[data_start:, usecols].copy()
    df.columns = [col_map[c] for c in usecols]
    df = df.reset_index(drop=True)

    # Parse datetime columns (handles both Python datetimes and Excel serial numbers)
    # Only match actual timestamp columns, not 'TimeSinceLastShot_h' etc.
    time_cols = [c for c in df.columns
                 if c.endswith('Time') or c.endswith('Start') or c.endswith('Finish')
                 or c == 'ShotStartTime' or c == 'ShotFinishTime'
                 or c == 'DilutionFillStart']
    _EXCEL_EPOCH = pd.Timestamp('1899-12-30')
    for col in time_cols:
        converted = []
        for v in df[col]:
            try:
                num = float(v)
                # Excel serial number: days since 1899-12-30
                if 1 < num < 200000:
                    converted.append(_EXCEL_EPOCH + pd.Timedelta(days=num))
                else:
                    converted.append(pd.NaT)
            except (TypeError, ValueError):
                converted.append(pd.to_datetime(v, errors='coerce'))
        df[col] = pd.to_datetime(converted, errors='coerce')

    # Parse numeric columns
    numeric_cols = [c for c in df.columns
                    if any(s in c for s in ('Volume', 'Duration', 'Removed',
                                            'Rate', 'Strength', 'Temp',
                                            'Flow', 'TimeSince', 'DOL',
                                            'Crew', 'Station', 'Level',
                                            'Inhibitor', 'Mixing'))]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows without a valid shot start time
    if 'ShotStartTime' in df.columns:
        df = df.dropna(subset=['ShotStartTime'])
        df = df.sort_values('ShotStartTime').reset_index(drop=True)

    return df


# ============================================================================
# STANDALONE ACID SHOT ANALYSIS
# ============================================================================

def acid_shot_frequency_analysis(acid_df, time_col='ShotStartTime',
                                  shot_col='Shot'):
    """
    Analyse frequency of acid shots per heater over time.

    Parameters
    ----------
    acid_df : pd.DataFrame
        Acid shot event data.
    time_col : str
        Datetime column for shot start.
    shot_col : str
        Column identifying which heater was shot.

    Returns
    -------
    dict
        'shots_per_heater': Series of counts,
        'shots_per_month': DataFrame of monthly counts,
        'figures': list of Figure objects.
    """
    figures = []

    # Shots per heater
    shots_per_heater = acid_df[shot_col].value_counts().sort_index()
    print("Shots per heater:")
    print(shots_per_heater.to_string())
    print()

    # Shots per month
    df = acid_df.copy()
    df['YearMonth'] = df[time_col].dt.to_period('M')
    shots_per_month = df.groupby('YearMonth').size()
    shots_per_month.index = shots_per_month.index.astype(str)

    # Combined figure with subplots
    n_panels = 3 if 'TimeSinceLastShot_h' in acid_df.columns else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4))
    fig.suptitle('Acid Shot Frequency Analysis', fontsize=14)

    shots_per_heater.plot.bar(ax=axes[0], color='steelblue')
    axes[0].set_title('Total Shots per Heater')
    axes[0].set_xlabel('Heater')
    axes[0].set_ylabel('Count')
    axes[0].grid(alpha=0.3, axis='y')
    axes[0].tick_params(axis='x', labelsize=7)

    shots_per_month.plot(ax=axes[1], kind='bar', color='darkorange')
    axes[1].set_title('Shots per Month')
    axes[1].set_xlabel('Month')
    axes[1].set_ylabel('Count')
    axes[1].grid(alpha=0.3, axis='y')
    axes[1].tick_params(axis='x', rotation=45, labelsize=6)

    if 'TimeSinceLastShot_h' in acid_df.columns:
        time_between = acid_df['TimeSinceLastShot_h'].dropna()
        axes[2].hist(time_between, bins=30, color='seagreen', edgecolor='black')
        axes[2].set_title('Time Between Shots')
        axes[2].set_xlabel('Hours since last shot')
        axes[2].set_ylabel('Frequency')
        axes[2].grid(alpha=0.3)

    fig.tight_layout()
    figures.append(fig)

    return {
        'shots_per_heater': shots_per_heater,
        'shots_per_month': shots_per_month,
        'figures': figures,
    }


def acid_shot_volume_analysis(acid_df, time_col='ShotStartTime',
                               volume_col='ShotVolume_kL',
                               scale_col='ScaleRemoved_t'):
    """
    Analyse acid shot volume and scale-removal trends.

    Parameters
    ----------
    acid_df : pd.DataFrame
        Acid shot event data.
    time_col : str
        Datetime column.
    volume_col : str
        Column with shot volume in kL.
    scale_col : str
        Column with scale removed in tonnes.

    Returns
    -------
    dict
        'volume_stats': descriptive statistics,
        'figures': list of Figure objects.
    """
    figures = []

    vol = acid_df[[time_col, volume_col, scale_col]].dropna(subset=[time_col])

    # Volume over time
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    if volume_col in vol.columns:
        axes[0].scatter(vol[time_col], vol[volume_col], s=15, alpha=0.6)
        axes[0].set_ylabel('Shot Volume (kL)')
        axes[0].set_title('Acid Shot Volume Over Time')
        axes[0].grid(alpha=0.3)
        # Rolling mean
        vol_sorted = vol.sort_values(time_col)
        if len(vol_sorted) > 10:
            rolling_vol = vol_sorted[volume_col].rolling(10, min_periods=1).mean()
            axes[0].plot(vol_sorted[time_col], rolling_vol, color='red',
                         linewidth=1.5, label='10-shot rolling mean')
            axes[0].legend()

    if scale_col in vol.columns:
        axes[1].scatter(vol[time_col], vol[scale_col], s=15, alpha=0.6,
                        color='darkorange')
        axes[1].set_ylabel('Scale Removed (t)')
        axes[1].set_title('Scale Removed Over Time')
        axes[1].set_xlabel('Time')
        axes[1].grid(alpha=0.3)
        if len(vol.dropna(subset=[scale_col])) > 10:
            vol_sorted2 = vol.dropna(subset=[scale_col]).sort_values(time_col)
            rolling_scale = vol_sorted2[scale_col].rolling(10, min_periods=1).mean()
            axes[1].plot(vol_sorted2[time_col], rolling_scale, color='red',
                         linewidth=1.5, label='10-shot rolling mean')
            axes[1].legend()

    fig.tight_layout()
    figures.append(fig)

    # Descriptive stats
    stats_cols = [c for c in [volume_col, scale_col, 'ShotDuration_h',
                              'ScalingRate_td'] if c in acid_df.columns]
    volume_stats = acid_df[stats_cols].describe() if stats_cols else pd.DataFrame()
    print("Volume / scale statistics:")
    print(volume_stats.to_string())
    print()

    return {'volume_stats': volume_stats, 'figures': figures}


# ============================================================================
# IMPACT ANALYSIS (ACID SHOT <-> HTC)
# ============================================================================

def merge_acid_htc(acid_df, htc_df, acid_time_col='ShotStartTime',
                   htc_time_col='Time', tolerance='2h'):
    """
    Merge acid shot events with HTC data using nearest-time matching.

    Parameters
    ----------
    acid_df : pd.DataFrame
        Acid shot event data.
    htc_df : pd.DataFrame
        HTC time series data (Time + HTC columns).
    acid_time_col : str
        Datetime column in acid_df.
    htc_time_col : str
        Datetime column in htc_df.
    tolerance : str
        Maximum time difference for merge (pd.Timedelta-compatible).

    Returns
    -------
    pd.DataFrame
        Merged DataFrame.
    """
    acid = acid_df.sort_values(acid_time_col).copy()
    htc = htc_df.sort_values(htc_time_col).copy()

    acid[acid_time_col] = pd.to_datetime(acid[acid_time_col])
    htc[htc_time_col] = pd.to_datetime(htc[htc_time_col])

    merged = pd.merge_asof(acid, htc, left_on=acid_time_col,
                           right_on=htc_time_col,
                           tolerance=pd.Timedelta(tolerance),
                           direction='nearest')
    return merged


def before_after_analysis(htc_df, event_times, htc_cols=None,
                          time_col='Time', window_hours=24):
    """
    Compute HTC statistics in a window before and after each acid shot.

    Parameters
    ----------
    htc_df : pd.DataFrame
        HTC time series data.
    event_times : list-like of datetime
        Acid shot start times.
    htc_cols : list of str, optional
        HTC columns to analyse. If None, all columns starting with 'HTC_'.
    time_col : str
        Datetime column in htc_df.
    window_hours : int
        Number of hours before and after the event to consider.

    Returns
    -------
    pd.DataFrame
        One row per event, with before_mean, after_mean, change, pct_change
        for each HTC column.
    """
    if htc_cols is None:
        htc_cols = [c for c in htc_df.columns if c.startswith('HTC_')]
    if not htc_cols:
        htc_cols = [c for c in htc_df.columns if c != time_col
                    and pd.api.types.is_numeric_dtype(htc_df[c])]

    htc = htc_df.copy()
    htc[time_col] = pd.to_datetime(htc[time_col])
    window = pd.Timedelta(hours=window_hours)

    records = []
    for t in pd.to_datetime(event_times):
        before = htc[(htc[time_col] >= t - window) & (htc[time_col] < t)]
        after = htc[(htc[time_col] > t) & (htc[time_col] <= t + window)]

        row = {'event_time': t}
        for col in htc_cols:
            b_mean = before[col].mean() if len(before) > 0 else np.nan
            a_mean = after[col].mean() if len(after) > 0 else np.nan
            change = a_mean - b_mean
            pct = (change / b_mean * 100) if b_mean and not np.isnan(b_mean) else np.nan
            row[f'{col}_before'] = b_mean
            row[f'{col}_after'] = a_mean
            row[f'{col}_change'] = change
            row[f'{col}_pct_change'] = pct
        records.append(row)

    return pd.DataFrame(records)


def plot_acid_impact(htc_df, htc_col, event_times, time_col='Time',
                     window_hours=24, max_events=20, ax=None):
    """
    Superimposed plot of HTC trajectories aligned to acid shot time.

    Each trajectory is shifted so that time 0 = acid shot event.

    Parameters
    ----------
    htc_df : pd.DataFrame
        HTC time series data.
    htc_col : str
        HTC column to plot.
    event_times : list-like of datetime
        Acid shot event times.
    time_col : str
        Datetime column.
    window_hours : int
        Hours before/after to show.
    max_events : int
        Max number of events to overlay (for readability).
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(12, 5))
    else:
        fig = ax.figure

    htc = htc_df.copy()
    htc[time_col] = pd.to_datetime(htc[time_col])
    window = pd.Timedelta(hours=window_hours)
    events = pd.to_datetime(event_times)[:max_events]

    trajectories = []
    for t in events:
        mask = (htc[time_col] >= t - window) & (htc[time_col] <= t + window)
        segment = htc.loc[mask, [time_col, htc_col]].copy()
        if segment.empty:
            continue
        segment['relative_hours'] = (
            (segment[time_col] - t).dt.total_seconds() / 3600
        )
        ax.plot(segment['relative_hours'], segment[htc_col],
                alpha=0.3, linewidth=0.7, color='steelblue')
        trajectories.append(segment)

    ax.axvline(0, color='red', linestyle='--', linewidth=1.2, label='Acid shot')
    ax.set_xlabel('Hours relative to acid shot')
    ax.set_ylabel(htc_col)
    ax.set_title(f'{htc_col} – Trajectories around acid shots (n={len(trajectories)})')
    ax.legend()
    ax.grid(alpha=0.3)

    if created:
        fig.tight_layout()
    return fig


# ============================================================================
# FULL PIPELINE
# ============================================================================

def full_acid_shot_pipeline(acid_filepath=None, htc_df=None, htc_filepath=None,
                            sheet='Ops Summary', save_dir=None,
                            acid_df=None):
    """
    End-to-end acid shot time series analysis pipeline.

    Parameters
    ----------
    acid_filepath : str or Path, optional
        Path to the Acid Shot History workbook (.xlsm).
        Ignored if *acid_df* is provided.
    htc_df : pd.DataFrame, optional
        Pre-loaded HTC data. If None and htc_filepath provided, loaded
        via datacleaning.read_data().
    htc_filepath : str or Path, optional
        Path to the HTC data Excel file (used if htc_df is None).
    sheet : str
        Sheet to load from the acid shot workbook.
    save_dir : str or Path, optional
        Directory to save outputs.
    acid_df : pd.DataFrame, optional
        Pre-loaded acid shot DataFrame (e.g. from data_structs.ACID_SHOT_DF).
        If provided, *acid_filepath* is ignored.

    Returns
    -------
    dict
        'acid_df': loaded acid shot DataFrame,
        'frequency': frequency analysis results,
        'volume': volume analysis results,
        'impact': before/after impact analysis DataFrame (if HTC data provided),
        'figures': list of all Figure objects.
    """
    print("=" * 80)
    print("STARTING ACID SHOT TSA PIPELINE")
    print("=" * 80 + "\n")

    # Step 1: Load acid shot data
    print("STEP 1: LOAD ACID SHOT DATA")
    print("-" * 80)
    if acid_df is None:
        acid_df = load_acid_shot_data(acid_filepath, sheet=sheet)
    else:
        # Rename snake_case columns from cleaned JSON to pipeline PascalCase
        acid_df = acid_df.rename(columns=_JSON_TO_PIPELINE_COLS).copy()
        for tc in ('ShotStartTime', 'ShotFinishTime'):
            if tc in acid_df.columns:
                acid_df[tc] = pd.to_datetime(acid_df[tc], errors='coerce')
    print(f"Loaded {len(acid_df)} acid shot events.")
    print(f"Date range: {acid_df['ShotStartTime'].min()} to {acid_df['ShotStartTime'].max()}")
    print(f"Heaters: {sorted(acid_df['Shot'].dropna().unique())}\n")

    all_figures = []

    # Step 2: Frequency analysis
    print("STEP 2: FREQUENCY ANALYSIS")
    print("-" * 80)
    freq_results = acid_shot_frequency_analysis(acid_df)
    all_figures.extend(freq_results['figures'])

    # Step 3: LP/HP overview (5-panel figure)
    print("STEP 3: ACID SHOT OVERVIEW (LP vs HP)")
    print("-" * 80)
    fig_overview = plot_acid_shot_overview(acid_df)
    all_figures.append(fig_overview)
    # Volume stats only (no extra figure — overview already covers it)
    stats_cols = [c for c in ['ShotVolume_kL', 'ScaleRemoved_t',
                              'ShotDuration_h', 'ScalingRate_td']
                  if c in acid_df.columns]
    vol_results = {'volume_stats': acid_df[stats_cols].describe() if stats_cols else pd.DataFrame(),
                   'figures': []}

    # Step 4: Impact analysis (if HTC data available)
    impact_df = None
    if htc_df is None and htc_filepath is not None:
        try:
            from dataanalysis.datacleaning import read_data
        except ModuleNotFoundError:
            from datacleaning import read_data
        htc_df = read_data(str(htc_filepath))

    if htc_df is not None:
        print("STEP 4: IMPACT ANALYSIS (ACID SHOT vs HTC)")
        print("-" * 80)

        htc_cols = [c for c in htc_df.columns if c.startswith('HTC_')
                    or c != 'Time' and pd.api.types.is_numeric_dtype(htc_df[c])]
        if not htc_cols:
            htc_cols = htc_df.select_dtypes(include='number').columns.tolist()

        # Before/after analysis
        event_times = acid_df['ShotStartTime'].dropna()
        impact_df = before_after_analysis(htc_df, event_times,
                                          htc_cols=htc_cols[:10])
        print(f"Analysed {len(impact_df)} events across {min(len(htc_cols), 10)} HTC columns.")

        # Mean change summary
        change_cols = [c for c in impact_df.columns if c.endswith('_change')]
        if change_cols:
            mean_changes = impact_df[change_cols].mean()
            print("\nMean HTC change after acid shot:")
            print(mean_changes.to_string())
            print()

        # Grouped LP/HP trajectory plots
        _LP = [f"HTC_{h}{t}" for h in range(11, 16) for t in ("A", "B", "C", "D")]
        _HP = [f"HTC_{h}{t}" for h in range(16, 20) for t in ("A", "B", "C", "D")]
        lp_cols = [c for c in htc_cols if c in _LP]
        hp_cols = [c for c in htc_cols if c in _HP]

        fig_impact, (ax_lp, ax_hp) = plt.subplots(1, 2, figsize=(16, 5))
        fig_impact.suptitle('HTC Trajectories Around Acid Shots \u2013 LP and HP', fontsize=14)

        if lp_cols:
            plot_acid_impact(htc_df, lp_cols[0], event_times, ax=ax_lp)
            ax_lp.set_title(f'LP ({lp_cols[0].replace("HTC_", "")})')
        if hp_cols:
            plot_acid_impact(htc_df, hp_cols[0], event_times, ax=ax_hp)
            ax_hp.set_title(f'HP ({hp_cols[0].replace("HTC_", "")})')

        fig_impact.tight_layout()
        all_figures.append(fig_impact)

    # Save outputs
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        acid_df.to_csv(save_dir / 'acid_shot_events.csv', index=False)
        if impact_df is not None:
            impact_df.to_csv(save_dir / 'acid_shot_impact.csv', index=False)
        for i, fig in enumerate(all_figures):
            fig.savefig(save_dir / f'acid_shot_{i}.png', dpi=150)
        print(f"\nSaved outputs to {save_dir}")

    print("\n" + "=" * 80)
    print("ACID SHOT PIPELINE COMPLETE")
    print("=" * 80)

    return {
        'acid_df': acid_df,
        'frequency': freq_results,
        'volume': vol_results,
        'impact': impact_df,
        'figures': all_figures,
    }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == '__main__':
    import sys
    from pathlib import Path as _Path

    _PROJECT_ROOT = _Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_PROJECT_ROOT / 'src'))

    import alumina_optimisation.data_structs as dstruct
    from alumina_optimisation.paths import DATA_PROCESSED_DIR

    # Load from cleaned JSON bundle via data_structs
    htc_df = dstruct.HEATER_DF.copy()
    htc_df['Time'] = pd.to_datetime(htc_df['Time'])
    acid_df = dstruct.ACID_SHOT_DF.copy()
    print(f"\nLoaded {len(htc_df)} heater rows, {len(acid_df)} acid shot events from bundle")

    results = full_acid_shot_pipeline(
        acid_df=acid_df,
        htc_df=htc_df,
        save_dir=DATA_PROCESSED_DIR,
    )
    plt.show()