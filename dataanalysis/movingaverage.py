# Moving average analysis for liquor solids, MaxHT, and general heat exchanger data
# Provides SMA, EMA, and WMA smoothing for trend identification

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================================
# CORE MOVING AVERAGE FUNCTIONS
# ============================================================================

def simple_moving_average(series, window):
    """
    Simple Moving Average using a rolling window.

    Parameters
    ----------
    series : pd.Series
        Input time series.
    window : int
        Rolling window size (number of data points).

    Returns
    -------
    pd.Series
        Smoothed series (NaN where window is incomplete).
    """
    return series.rolling(window=window, min_periods=1).mean()


def exponential_moving_average(series, span):
    """
    Exponential Moving Average (EMA) with a given span.

    Parameters
    ----------
    series : pd.Series
        Input time series.
    span : int
        Span for the exponential window (controls decay).

    Returns
    -------
    pd.Series
        EMA-smoothed series.
    """
    return series.ewm(span=span, adjust=False).mean()


def weighted_moving_average(series, window):
    """
    Weighted Moving Average with linearly increasing weights.

    Parameters
    ----------
    series : pd.Series
        Input time series.
    window : int
        Window size.

    Returns
    -------
    pd.Series
        WMA-smoothed series.
    """
    weights = np.arange(1, window + 1, dtype=float)
    return series.rolling(window=window, min_periods=1).apply(
        lambda x: np.dot(x, weights[-len(x):]) / weights[-len(x):].sum(),
        raw=True
    )


# ============================================================================
# MULTI-COLUMN COMPUTATION
# ============================================================================

_MA_FUNCS = {
    'sma': simple_moving_average,
    'ema': exponential_moving_average,
    'wma': weighted_moving_average,
}


def compute_moving_averages(df, columns=None, windows=(6, 12, 24, 48),
                            time_col='Time', ma_types=('sma',)):
    """
    Apply moving-average smoothing across multiple columns and window sizes.

    Parameters
    ----------
    df : pd.DataFrame
        Input data with a time column and numeric columns.
    columns : list of str, optional
        Columns to smooth. If None, all numeric columns are used.
    windows : tuple of int
        Window sizes to apply.
    time_col : str
        Name of the datetime column (preserved unchanged).
    ma_types : tuple of str
        Types of MA to compute. Options: 'sma', 'ema', 'wma'.

    Returns
    -------
    pd.DataFrame
        Copy of the original DataFrame with additional MA columns.
        New columns named ``{col}_{TYPE}_{window}``,
        e.g. ``HTC_11A_SMA_24``.
    """
    if columns is None:
        columns = df.select_dtypes(include='number').columns.tolist()

    new_cols = {}
    for col in columns:
        if col == time_col:
            continue
        for ma_type in ma_types:
            func = _MA_FUNCS[ma_type.lower()]
            for w in windows:
                new_col = f'{col}_{ma_type.upper()}_{w}'
                new_cols[new_col] = func(df[col], w)
    result = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return result


# ============================================================================
# HEATER GROUPING (LP = 11-15, HP = 16-19)
# ============================================================================

_LP_HEATERS = [f"{h}{t}" for h in range(11, 16) for t in ("A", "B", "C", "D")]
_HP_HEATERS = [f"{h}{t}" for h in range(16, 20) for t in ("A", "B", "C", "D")]


def _group_columns(columns, prefix="HTC_"):
    """Split columns into LP and HP groups based on heater number."""
    lp = [c for c in columns if any(c == f"{prefix}{h}" for h in _LP_HEATERS)]
    hp = [c for c in columns if any(c == f"{prefix}{h}" for h in _HP_HEATERS)]
    return lp, hp


# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_moving_average(df, col, windows=(6, 12, 24), time_col='Time',
                        ma_types=('sma',), ax=None):
    """
    Plot original series overlaid with moving-average lines.

    Parameters
    ----------
    df : pd.DataFrame
        Data containing the original column.
    col : str
        Column name to plot.
    windows : tuple of int
        Window sizes.
    time_col : str
        Datetime column.
    ma_types : tuple of str
        MA types to include.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Created if None.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(12, 4))
    else:
        fig = ax.figure

    time = df[time_col] if time_col in df.columns else df.index

    ax.plot(time, df[col], alpha=0.5, linewidth=0.9, color='steelblue', label='Original')

    for ma_type in ma_types:
        func = _MA_FUNCS[ma_type.lower()]
        for w in windows:
            smoothed = func(df[col], w)
            ax.plot(time, smoothed, linewidth=1.4, linestyle='--',
                    label=f'{ma_type.upper()} {w}d')

    ax.set_title(f'{col} – Moving Averages')
    ax.set_xlabel('Time')
    ax.set_ylabel(col)
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=0.3)

    if created:
        fig.tight_layout()
    return fig


def plot_moving_average_grid(df, columns, windows=(6, 12, 24),
                              time_col='Time', ma_types=('sma',),
                              ncols=2):
    """
    Grid of moving-average comparison plots for multiple columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list of str
        Columns to plot.
    windows : tuple of int
        Window sizes.
    time_col : str
        Datetime column.
    ma_types : tuple of str
        MA types.
    ncols : int
        Grid columns.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    nrows = max(1, -(-len(columns) // ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 3.5 * nrows))
    axes = np.atleast_2d(axes)

    for idx, col in enumerate(columns):
        r, c = divmod(idx, ncols)
        plot_moving_average(df, col, windows=windows, time_col=time_col,
                            ma_types=ma_types, ax=axes[r, c])

    for idx in range(len(columns), nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].set_visible(False)

    fig.tight_layout()
    return fig



def plot_moving_average_grouped(df, columns, window=24, time_col='Time',
                                ma_type='sma', prefix='HTC_'):
    """
    Two side-by-side plots showing LP (11-15) and HP (16-19) moving averages.

    Each subplot overlays all heater traces (raw + MA) for that pressure group.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list of str
        HTC columns.
    window : int
        Window size for the MA.
    time_col : str
        Datetime column.
    ma_type : str
        'sma', 'ema', or 'wma'.
    prefix : str
        Column prefix to strip for labels.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    lp_cols, hp_cols = _group_columns(columns, prefix=prefix)
    func = _MA_FUNCS[ma_type.lower()]
    time = df[time_col] if time_col in df.columns else df.index

    fig, (ax_lp, ax_hp) = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle(f'HTC Moving Averages ({ma_type.upper()}, window={window}) \u2013 LP and HP HEXs',
                 fontsize=14)

    for col in lp_cols:
        label = col.replace(prefix, '')
        smoothed = func(df[col], window)
        ax_lp.plot(time, smoothed, linewidth=0.9, alpha=0.8, label=label)
    ax_lp.set_title('Range 11-15 (LP)')
    ax_lp.set_xlabel('Time')
    ax_lp.set_ylabel('HTC')
    ax_lp.legend(fontsize=7, ncol=4, loc='upper right')
    ax_lp.grid(alpha=0.3)

    for col in hp_cols:
        label = col.replace(prefix, '')
        smoothed = func(df[col], window)
        ax_hp.plot(time, smoothed, linewidth=0.9, alpha=0.8, label=label)
    ax_hp.set_title('Range 16-19 (HP)')
    ax_hp.set_xlabel('Time')
    ax_hp.set_ylabel('HTC')
    ax_hp.legend(fontsize=7, ncol=4, loc='upper right')
    ax_hp.grid(alpha=0.3)

    fig.tight_layout()
    return fig

def full_moving_average_pipeline(df, columns=None,
                                  windows=(6, 12, 24, 48),
                                  time_col='Time',
                                  ma_types=('sma', 'ema'),
                                  save_dir=None):
    """
    End-to-end moving-average analysis pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list of str, optional
        Columns to smooth. If None, all numeric columns.
    windows : tuple of int
        Window sizes.
    time_col : str
        Datetime column.
    ma_types : tuple of str
        Moving average types ('sma', 'ema', 'wma').
    save_dir : str or Path, optional
        Directory to save outputs.

    Returns
    -------
    dict
        'ma_df': DataFrame with appended MA columns,
        'figures': list of Figure objects.
    """
    print("=" * 80)
    print("STARTING MOVING AVERAGE PIPELINE")
    print("=" * 80 + "\n")

    if columns is None:
        columns = df.select_dtypes(include='number').columns.tolist()
        columns = [c for c in columns if c != time_col]

    print(f"Columns: {columns}")
    print(f"Windows: {windows}")
    print(f"MA types: {ma_types}\n")

    ma_df = compute_moving_averages(df, columns=columns, windows=windows,
                                    time_col=time_col, ma_types=ma_types)
    print(f"Result shape: {ma_df.shape}\n")

    figures = []
    if columns:
        for col in columns:
            fig = plot_moving_average(df, col, windows=windows,
                                      time_col=time_col, ma_types=ma_types)
            figures.append(fig)

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        ma_df.to_csv(save_dir / 'moving_averages.csv', index=False)
        print(f"Saved MA data to {save_dir / 'moving_averages.csv'}")
        for i, fig in enumerate(figures):
            p = save_dir / f'moving_average_grid_{i}.png'
            fig.savefig(p, dpi=150)
            print(f"Saved plot to {p}")

    print("\n" + "=" * 80)
    print("MOVING AVERAGE PIPELINE COMPLETE")
    print("=" * 80)

    return {'ma_df': ma_df, 'figures': figures}


def load_and_analyze(filepath, sheet_name=None, columns=None,
                     windows=(6, 12, 24, 48), time_col='Time',
                     ma_types=('sma', 'ema'), save_dir=None):
    """
    Convenience loader: read an Excel file and run the full MA pipeline.

    Parameters
    ----------
    filepath : str or Path
        Path to the Excel file.
    sheet_name : str, optional
        Sheet to load.
    columns : list of str, optional
        Columns to smooth.
    windows : tuple of int
        Window sizes.
    time_col : str
        Datetime column.
    ma_types : tuple of str
        MA types.
    save_dir : str or Path, optional
        Directory to save outputs.

    Returns
    -------
    dict
        Pipeline results.
    """
    try:
        from dataanalysis.datacleaning import read_data
    except ModuleNotFoundError:
        from datacleaning import read_data
    df = read_data(str(filepath))
    return full_moving_average_pipeline(df, columns=columns, windows=windows,
                                        time_col=time_col, ma_types=ma_types,
                                        save_dir=save_dir)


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

    # Load heater 16A daily frame and rename htc → HTC_16A for pipeline compatibility
    df16 = dstruct.get_heater_frame_df('16A').copy()
    df16 = df16.rename(columns={'time': 'Time', 'htc': 'HTC_16A'})
    df16['Time'] = pd.to_datetime(df16['Time'])
    df16 = df16[['Time', 'HTC_16A']].dropna(subset=['HTC_16A'])

    print(f"\nLoaded {len(df16)} rows for heater 16A")

    print("\n>>> Moving averages on heater 16A HTC")
    results = full_moving_average_pipeline(df16, columns=['HTC_16A'], time_col='Time',
                                           windows=(12, 48),
                                           ma_types=('sma',),
                                           save_dir=DATA_PROCESSED_DIR)
    plt.show()