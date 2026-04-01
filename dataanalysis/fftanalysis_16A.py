# Stationarity testing for heat exchanger time series
# ADF test, KPSS test, seasonal decomposition, and iterative differencing
# Results returned as tables; differenced DataFrames preserve original structure

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import seasonal_decompose


# ============================================================================
# INDIVIDUAL STATIONARITY TESTS
# ============================================================================

def adf_test(series, name=None):
    """
    Augmented Dickey-Fuller test for unit root (non-stationarity).

    H0: Series has a unit root (non-stationary).
    Reject H0 (stationary) when p < 0.05.

    Parameters
    ----------
    series : pd.Series
        Numeric time series (NaNs dropped automatically).
    name : str, optional
        Label for reporting.

    Returns
    -------
    dict
        Keys: name, statistic, p_value, lags, n_obs, critical_values, conclusion.
    """
    s = series.dropna()
    if len(s) < 3:
        return {
            'name': name or series.name or 'series',
            'statistic': float('nan'),
            'p_value': float('nan'),
            'lags': 0,
            'n_obs': len(s),
            'critical_values': {},
            'conclusion': 'Insufficient data',
        }
    result = adfuller(s, autolag='AIC')
    conclusion = 'Stationary' if result[1] < 0.05 else 'Non-stationary'
    return {
        'name': name or series.name or 'series',
        'statistic': result[0],
        'p_value': result[1],
        'lags': result[2],
        'n_obs': result[3],
        'critical_values': result[4],
        'conclusion': conclusion,
    }


def kpss_test(series, name=None, regression='c'):
    """
    KPSS test for stationarity.

    H0: Series is stationary.
    Reject H0 (non-stationary) when p < 0.05.

    Parameters
    ----------
    series : pd.Series
        Numeric time series.
    name : str, optional
        Label for reporting.
    regression : str
        'c' for level stationarity, 'ct' for trend stationarity.

    Returns
    -------
    dict
        Keys: name, statistic, p_value, lags, critical_values, conclusion.
    """
    s = series.dropna()
    if len(s) < 3:
        return {
            'name': name or series.name or 'series',
            'statistic': float('nan'),
            'p_value': float('nan'),
            'lags': 0,
            'critical_values': {},
            'conclusion': 'Insufficient data',
        }
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        stat, p, lags, crit = kpss(s, regression=regression, nlags='auto')
    conclusion = 'Stationary' if p > 0.05 else 'Non-stationary'
    return {
        'name': name or series.name or 'series',
        'statistic': stat,
        'p_value': p,
        'lags': lags,
        'critical_values': crit,
        'conclusion': conclusion,
    }


def combined_test(series, name=None):
    """
    Run both ADF and KPSS tests, with an overall conclusion.

    Overall stationary only if **both** tests agree.

    Parameters
    ----------
    series : pd.Series
        Numeric time series.
    name : str, optional
        Label for reporting.

    Returns
    -------
    dict
        Keys: adf, kpss, overall_conclusion.
    """
    adf = adf_test(series, name=name)
    kp = kpss_test(series, name=name)

    if adf['conclusion'] == 'Stationary' and kp['conclusion'] == 'Stationary':
        overall = 'Stationary'
    elif adf['conclusion'] == 'Non-stationary' and kp['conclusion'] == 'Non-stationary':
        overall = 'Non-stationary'
    else:
        overall = 'Inconclusive'

    return {'adf': adf, 'kpss': kp, 'overall_conclusion': overall}


# ============================================================================
# SEASONAL DECOMPOSITION
# ============================================================================

def decompose_series(series, period=None, model='additive'):
    """
    Seasonal decomposition of a time series.

    Parameters
    ----------
    series : pd.Series
        Numeric time series (must be regularly spaced or have a frequency).
    period : int, optional
        Seasonal period in number of observations. If None, attempts to
        detect the dominant period via FFT.
    model : str
        'additive' or 'multiplicative'.

    Returns
    -------
    statsmodels DecomposeResult
    """
    s = series.dropna()
    if period is None:
        period = _detect_period(s)
    return seasonal_decompose(s, model=model, period=period)


def _detect_period(series, min_period=2):
    """Estimate the dominant period of a series using FFT."""
    values = series.values.astype(float)
    values = values - values.mean()
    n = len(values)
    if n < 2 * min_period:
        return min_period

    fft_vals = np.abs(np.fft.rfft(values))
    fft_vals[0] = 0  # ignore DC
    # Only consider periods between min_period and n//2
    freqs = np.fft.rfftfreq(n)
    valid = freqs > 0
    fft_vals = fft_vals[valid]
    freqs = freqs[valid]
    periods = 1.0 / freqs

    mask = (periods >= min_period) & (periods <= n // 2)
    if not mask.any():
        return min_period

    best_idx = np.argmax(fft_vals[mask])
    detected = int(round(periods[mask][best_idx]))
    return max(detected, min_period)


def plot_decomposition(decomposition, title=None, save_path=None):
    """
    Plot the four components of a seasonal decomposition.

    Parameters
    ----------
    decomposition : statsmodels DecomposeResult
        Result from decompose_series().
    title : str, optional
        Overall title.
    save_path : str or Path, optional
        If provided, save the figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    components = [
        ('Observed', decomposition.observed),
        ('Trend', decomposition.trend),
        ('Seasonal', decomposition.seasonal),
        ('Residual', decomposition.resid),
    ]
    for ax, (label, data) in zip(axes, components):
        ax.plot(data, linewidth=0.8)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)

    if title:
        axes[0].set_title(title)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig


# ============================================================================
# DIFFERENCING & STATIONARITY ACHIEVEMENT
# ============================================================================

def difference_series(series, order=1):
    """
    Apply differencing to a series.

    Parameters
    ----------
    series : pd.Series
        Input series.
    order : int
        Number of times to difference.

    Returns
    -------
    pd.Series
        Differenced series (first *order* values become NaN).
    """
    result = pd.to_numeric(series, errors='coerce').copy()
    for _ in range(order):
        result = result.diff()
    return result


def make_stationary(series, max_diff_order=3, name=None):
    """
    Iteratively difference a series until it is stationary (ADF + KPSS).

    Parameters
    ----------
    series : pd.Series
        Input series.
    max_diff_order : int
        Maximum differencing order to attempt.
    name : str, optional
        Label for reporting.

    Returns
    -------
    dict
        Keys: stationary_series, diff_order, test_results (list of dicts per order).
    """
    name = name or series.name or 'series'
    current = series.dropna()
    test_results = []

    for d in range(0, max_diff_order + 1):
        if d > 0:
            current = current.diff().dropna()

        res = combined_test(current, name=f'{name}_d{d}')
        res['diff_order'] = d
        test_results.append(res)

        if res['overall_conclusion'] == 'Stationary':
            return {
                'stationary_series': current,
                'diff_order': d,
                'test_results': test_results,
            }

    # If we never achieved clear stationarity, return the best attempt
    return {
        'stationary_series': current,
        'diff_order': max_diff_order,
        'test_results': test_results,
    }


# ============================================================================
# MULTI-COLUMN TESTING
# ============================================================================

def test_all_columns(df, columns=None, time_col='Time'):
    """
    Test stationarity of multiple columns and return a summary table.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list of str, optional
        Columns to test. If None, all numeric columns.
    time_col : str
        Datetime column (excluded from tests).

    Returns
    -------
    pd.DataFrame
        Summary with columns: Column, ADF_Statistic, ADF_PValue,
        ADF_Conclusion, KPSS_Statistic, KPSS_PValue, KPSS_Conclusion,
        Overall_Conclusion.
    """
    if columns is None:
        columns = df.select_dtypes(include='number').columns.tolist()
    columns = [c for c in columns if c != time_col]

    rows = []
    for col in columns:
        res = combined_test(df[col], name=col)
        rows.append({
            'Column': col,
            'ADF_Statistic': res['adf']['statistic'],
            'ADF_PValue': res['adf']['p_value'],
            'ADF_Conclusion': res['adf']['conclusion'],
            'KPSS_Statistic': res['kpss']['statistic'],
            'KPSS_PValue': res['kpss']['p_value'],
            'KPSS_Conclusion': res['kpss']['conclusion'],
            'Overall_Conclusion': res['overall_conclusion'],
        })
    return pd.DataFrame(rows)


def make_all_stationary(df, columns=None, time_col='Time', max_diff_order=3):
    """
    Difference all non-stationary columns until stationary.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list of str, optional
        Columns to process.
    time_col : str
        Datetime column (preserved unchanged).
    max_diff_order : int
        Max differencing order.

    Returns
    -------
    stationary_df : pd.DataFrame
        DataFrame with differenced columns replacing originals.
        Same column names and Time index as the input.
    results_table : pd.DataFrame
        Summary table of stationarity test results (before and after).
    diff_orders : dict
        Mapping column_name -> differencing order applied.
    """
    if columns is None:
        columns = df.select_dtypes(include='number').columns.tolist()
    columns = [c for c in columns if c != time_col]

    stationary_df = df.copy()
    before_rows = []
    after_rows = []
    diff_orders = {}

    for col in columns:
        # Test before
        before = combined_test(df[col], name=col)
        before_rows.append({
            'Column': col,
            'Stage': 'Before',
            'ADF_Statistic': before['adf']['statistic'],
            'ADF_PValue': before['adf']['p_value'],
            'ADF_Conclusion': before['adf']['conclusion'],
            'KPSS_Statistic': before['kpss']['statistic'],
            'KPSS_PValue': before['kpss']['p_value'],
            'KPSS_Conclusion': before['kpss']['conclusion'],
            'Overall': before['overall_conclusion'],
        })

        if before['overall_conclusion'] == 'Stationary':
            diff_orders[col] = 0
            after_rows.append({**before_rows[-1], 'Stage': 'After', 'Diff_Order': 0})
            continue

        # Make stationary
        result = make_stationary(df[col], max_diff_order=max_diff_order, name=col)
        diff_orders[col] = result['diff_order']

        # Replace column with differenced version
        diffed = difference_series(df[col], order=result['diff_order'])
        stationary_df[col] = diffed

        # Test after
        after = combined_test(diffed.dropna(), name=col)
        after_rows.append({
            'Column': col,
            'Stage': 'After',
            'Diff_Order': result['diff_order'],
            'ADF_Statistic': after['adf']['statistic'],
            'ADF_PValue': after['adf']['p_value'],
            'ADF_Conclusion': after['adf']['conclusion'],
            'KPSS_Statistic': after['kpss']['statistic'],
            'KPSS_PValue': after['kpss']['p_value'],
            'KPSS_Conclusion': after['kpss']['conclusion'],
            'Overall': after['overall_conclusion'],
        })

    results_table = pd.DataFrame(before_rows + after_rows)
    return stationary_df, results_table, diff_orders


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
# PLOTTING
# ============================================================================

def plot_stationarity_results(df, stationary_df, diff_orders,
                               columns=None, time_col='Time',
                               save_dir=None):
    """
    Plot original vs differenced series for columns that needed differencing.

    Parameters
    ----------
    df : pd.DataFrame
        Original data.
    stationary_df : pd.DataFrame
        Differenced data.
    diff_orders : dict
        Column -> differencing order.
    columns : list of str, optional
        Columns to plot.
    time_col : str
        Datetime column.
    save_dir : str or Path, optional
        Directory to save plots.

    Returns
    -------
    list of matplotlib.figure.Figure
    """
    if columns is None:
        columns = [c for c, d in diff_orders.items() if d > 0]
    if not columns:
        print("All columns were already stationary — nothing to plot.")
        return []

    time = df[time_col] if time_col in df.columns else df.index
    figures = []

    for col in columns:
        d = diff_orders.get(col, 0)
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

        axes[0].plot(time, df[col], linewidth=0.8)
        axes[0].set_title(f'{col} — Original')
        axes[0].set_ylabel('Value')
        axes[0].grid(alpha=0.3)

        axes[1].plot(time, stationary_df[col], linewidth=0.8, color='C1')
        axes[1].set_title(f'{col} — After differencing (d={d})')
        axes[1].set_xlabel('Time')
        axes[1].set_ylabel('Value')
        axes[1].grid(alpha=0.3)

        fig.tight_layout()
        figures.append(fig)

        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_dir / f'stationarity_{col}.png', dpi=150)

    return figures


def plot_stationarity_grouped(df, stationary_df, diff_orders,
                              columns=None, time_col='Time',
                              prefix='HTC_'):
    """
    Grouped LP / HP before-and-after stationarity plots (4 subplots total).

    Top row: original series overlaid per group.
    Bottom row: differenced series overlaid per group.

    Parameters
    ----------
    df : pd.DataFrame
        Original data.
    stationary_df : pd.DataFrame
        Differenced data.
    diff_orders : dict
        Column -> differencing order.
    columns : list of str, optional
        Columns to plot.
    time_col : str
        Datetime column.
    prefix : str
        Column prefix to strip for labels.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    if columns is None:
        columns = list(diff_orders.keys())
    lp_cols, hp_cols = _group_columns(columns, prefix=prefix)
    time = df[time_col] if time_col in df.columns else df.index

    fig, axes = plt.subplots(2, 2, figsize=(16, 8))
    fig.suptitle('Stationarity: Original vs Differenced \u2013 LP and HP HEXs',
                 fontsize=14)

    for col in lp_cols:
        label = col.replace(prefix, '')
        axes[0, 0].plot(time, df[col], linewidth=0.7, alpha=0.7, label=label)
        axes[1, 0].plot(time, stationary_df[col], linewidth=0.7, alpha=0.7, label=label)
    axes[0, 0].set_title('Original \u2013 Range 11-15 (LP)')
    axes[0, 0].set_ylabel('HTC')
    axes[0, 0].legend(fontsize=6, ncol=4, loc='upper right')
    axes[0, 0].grid(alpha=0.3)
    axes[1, 0].set_title('After Differencing \u2013 Range 11-15 (LP)')
    axes[1, 0].set_xlabel('Time')
    axes[1, 0].set_ylabel('HTC (differenced)')
    axes[1, 0].legend(fontsize=6, ncol=4, loc='upper right')
    axes[1, 0].grid(alpha=0.3)

    for col in hp_cols:
        label = col.replace(prefix, '')
        axes[0, 1].plot(time, df[col], linewidth=0.7, alpha=0.7, label=label)
        axes[1, 1].plot(time, stationary_df[col], linewidth=0.7, alpha=0.7, label=label)
    axes[0, 1].set_title('Original \u2013 Range 16-19 (HP)')
    axes[0, 1].set_ylabel('HTC')
    axes[0, 1].legend(fontsize=6, ncol=4, loc='upper right')
    axes[0, 1].grid(alpha=0.3)
    axes[1, 1].set_title('After Differencing \u2013 Range 16-19 (HP)')
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel('HTC (differenced)')
    axes[1, 1].legend(fontsize=6, ncol=4, loc='upper right')
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    return fig


def plot_decomposition_grouped(decompositions, prefix='HTC_'):
    """
    Two side-by-side seasonal decomposition summaries (trend component only)
    for LP and HP groups.

    Parameters
    ----------
    decompositions : dict
        Column -> DecomposeResult.
    prefix : str
        Column prefix to strip for labels.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    lp_cols, hp_cols = _group_columns(list(decompositions.keys()), prefix=prefix)

    fig, axes = plt.subplots(2, 2, figsize=(16, 8))
    fig.suptitle('Seasonal Decomposition \u2013 LP and HP HEXs', fontsize=14)

    for col in lp_cols:
        if col not in decompositions:
            continue
        dec = decompositions[col]
        label = col.replace(prefix, '')
        axes[0, 0].plot(dec.trend.dropna(), linewidth=0.7, alpha=0.7, label=label)
        axes[1, 0].plot(dec.seasonal, linewidth=0.5, alpha=0.5, label=label)
    axes[0, 0].set_title('Trend \u2013 Range 11-15 (LP)')
    axes[0, 0].set_ylabel('Trend')
    axes[0, 0].legend(fontsize=6, ncol=4)
    axes[0, 0].grid(alpha=0.3)
    axes[1, 0].set_title('Seasonal \u2013 Range 11-15 (LP)')
    axes[1, 0].set_ylabel('Seasonal')
    axes[1, 0].grid(alpha=0.3)

    for col in hp_cols:
        if col not in decompositions:
            continue
        dec = decompositions[col]
        label = col.replace(prefix, '')
        axes[0, 1].plot(dec.trend.dropna(), linewidth=0.7, alpha=0.7, label=label)
        axes[1, 1].plot(dec.seasonal, linewidth=0.5, alpha=0.5, label=label)
    axes[0, 1].set_title('Trend \u2013 Range 16-19 (HP)')
    axes[0, 1].set_ylabel('Trend')
    axes[0, 1].legend(fontsize=6, ncol=4)
    axes[0, 1].grid(alpha=0.3)
    axes[1, 1].set_title('Seasonal \u2013 Range 16-19 (HP)')
    axes[1, 1].set_ylabel('Seasonal')
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    return fig


# ============================================================================
# FULL PIPELINE
# ============================================================================

def full_stationarity_pipeline(df, columns=None, time_col='Time',
                                max_diff_order=3, decompose=True,
                                period=None, save_dir=None):
    """
    Complete stationarity analysis pipeline.

    Steps:
    1. Test all columns for stationarity (ADF + KPSS).
    2. Optionally decompose each column (trend/seasonal/residual).
    3. Difference non-stationary columns iteratively.
    4. Re-test and report results.
    5. Plot original vs differenced series.
    6. Optionally save results and plots.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list of str, optional
        Columns to test/difference.
    time_col : str
        Datetime column.
    max_diff_order : int
        Maximum differencing order.
    decompose : bool
        Whether to run seasonal decomposition.
    period : int, optional
        Seasonal period for decomposition.
    save_dir : str or Path, optional
        Directory to save outputs.

    Returns
    -------
    dict
        'initial_tests': DataFrame of initial test results,
        'stationary_df': DataFrame with differenced columns,
        'results_table': Before/after test summary,
        'diff_orders': column -> order mapping,
        'decompositions': dict of DecomposeResult objects per column,
        'figures': list of Figure objects.
    """
    print("=" * 80)
    print("STARTING STATIONARITY TESTING PIPELINE")
    print("=" * 80 + "\n")

    if columns is None:
        columns = df.select_dtypes(include='number').columns.tolist()
        columns = [c for c in columns if c != time_col]

    # Step 1: Initial tests
    print("STEP 1: INITIAL STATIONARITY TESTS")
    print("-" * 80)
    initial_tests = test_all_columns(df, columns=columns, time_col=time_col)
    print(initial_tests.to_string(index=False))
    print()

    # Step 2: Seasonal decomposition
    decompositions = {}
    decomp_figs = []
    if decompose:
        print("STEP 2: SEASONAL DECOMPOSITION")
        print("-" * 80)
        for col in columns:
            s = df[col].dropna()
            if len(s) < 4:
                continue
            try:
                dec = decompose_series(s, period=period)
                decompositions[col] = dec
            except Exception as e:
                print(f"  Decomposition failed for {col}: {e}")
        print(f"  Decomposed {len(decompositions)} columns.\n")

        # Single grouped figure instead of per-column figures
        if decompositions:
            fig_decomp = plot_decomposition_grouped(decompositions)
            decomp_figs.append(fig_decomp)
            if save_dir is not None:
                p = Path(save_dir)
                p.mkdir(parents=True, exist_ok=True)
                fig_decomp.savefig(p / 'decomposition_grouped.png', dpi=150)

    # Step 3: Make stationary
    print("STEP 3: DIFFERENCING NON-STATIONARY COLUMNS")
    print("-" * 80)
    stationary_df, results_table, diff_orders = make_all_stationary(
        df, columns=columns, time_col=time_col,
        max_diff_order=max_diff_order
    )
    print(f"Differencing orders: {diff_orders}\n")

    # Step 4: Results
    print("STEP 4: BEFORE / AFTER RESULTS")
    print("-" * 80)
    print(results_table.to_string(index=False))
    print()

    # Step 5: Plot – grouped LP/HP overlay
    print("STEP 5: PLOTTING")
    print("-" * 80)
    stat_figs = []
    fig_grouped = plot_stationarity_grouped(
        df, stationary_df, diff_orders, columns=columns,
        time_col=time_col
    )
    stat_figs.append(fig_grouped)
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        fig_grouped.savefig(Path(save_dir) / 'stationarity_grouped.png', dpi=150)

    all_figs = decomp_figs + stat_figs

    # Save results table
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        results_table.to_csv(save_dir / 'stationarity_results.csv', index=False)
        initial_tests.to_csv(save_dir / 'stationarity_initial_tests.csv', index=False)
        stationary_df.to_csv(save_dir / 'stationary_data.csv', index=False)
        print(f"\nSaved results to {save_dir}")

    print("\n" + "=" * 80)
    print("STATIONARITY PIPELINE COMPLETE")
    print("=" * 80)

    return {
        'initial_tests': initial_tests,
        'stationary_df': stationary_df,
        'results_table': results_table,
        'diff_orders': diff_orders,
        'decompositions': decompositions,
        'figures': all_figs,
    }


def load_and_analyze(filepath, sheet_name=None, columns=None,
                     time_col='Time', max_diff_order=3, save_dir=None):
    """
    Convenience loader: read an Excel file and run the stationarity pipeline.

    Parameters
    ----------
    filepath : str or Path
        Path to the Excel file.
    sheet_name : str, optional
        Sheet to load.
    columns : list of str, optional
        Columns to test.
    time_col : str
        Datetime column.
    max_diff_order : int
        Max differencing order.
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
    return full_stationarity_pipeline(df, columns=columns, time_col=time_col,
                                       max_diff_order=max_diff_order,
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

    print("\n>>> Stationarity testing on heater 16A HTC")
    results = full_stationarity_pipeline(df16, columns=['HTC_16A'], time_col='Time',
                                          save_dir=DATA_PROCESSED_DIR)
    plt.show()


# FFT analysis for heat exchanger time series data
# Identifies dominant periodic patterns (e.g., cyclic fouling, cleaning schedules)
# Non-stationary columns are differenced before FFT to remove trends


# ============================================================================
# CORE FFT FUNCTIONS
# ============================================================================

def compute_fft(series, sampling_rate_hours=None, time_index=None):
    """
    Compute the single-sided FFT of a time series.

    Parameters
    ----------
    series : pd.Series or np.ndarray
        The signal to analyse. NaNs are forward-filled then back-filled.
    sampling_rate_hours : float, optional
        Sampling interval in hours. If None, inferred from *time_index*.
    time_index : pd.DatetimeIndex or pd.Series of datetime, optional
        Timestamps corresponding to *series*. Used to infer sampling rate
        when *sampling_rate_hours* is not provided.

    Returns
    -------
    freqs : np.ndarray
        Frequency axis in cycles-per-day (positive side only).
    amplitudes : np.ndarray
        Single-sided amplitude spectrum.
    phases : np.ndarray
        Phase angles in radians.
    sampling_rate_hours : float
        The sampling interval that was used (hours).
    """
    # Clean input
    s = pd.Series(series).dropna()
    if len(s) < 4:
        raise ValueError("Need at least 4 non-NaN data points for FFT.")

    s = s.ffill().bfill()
    values = s.values.astype(float)

    # Determine sampling rate
    if sampling_rate_hours is None:
        if time_index is not None:
            time_index = pd.to_datetime(time_index)
            dt = np.median(np.diff(time_index.values)) / np.timedelta64(1, 'h')
        else:
            dt = 24.0  # default: assume daily (24-hour) intervals
        sampling_rate_hours = float(dt)

    n = len(values)
    fft_vals = np.fft.rfft(values - values.mean())  # remove DC offset
    freqs_cph = np.fft.rfftfreq(n, d=sampling_rate_hours)  # cycles per hour
    freqs_cpd = freqs_cph * 24.0  # convert to cycles per day
    amplitudes = (2.0 / n) * np.abs(fft_vals)
    phases = np.angle(fft_vals)

    # Drop DC component (index 0)
    return freqs_cpd[1:], amplitudes[1:], phases[1:], sampling_rate_hours


def identify_dominant_frequencies(freqs, amplitudes, n_top=5):
    """
    Return the top-N dominant frequencies as a summary DataFrame.

    Parameters
    ----------
    freqs : np.ndarray
        Frequency axis (cycles per hour).
    amplitudes : np.ndarray
        Amplitude spectrum.
    n_top : int
        Number of dominant frequencies to return.

    Returns
    -------
    pd.DataFrame
        Columns: Frequency_cpd, Period_days, Period_hours, Amplitude, Relative_Power
    """
    n_top = min(n_top, len(freqs))
    idx = np.argsort(amplitudes)[::-1][:n_top]
    total_power = np.sum(amplitudes ** 2)

    records = []
    for i in idx:
        freq = freqs[i]
        period_days = 1.0 / freq if freq > 0 else np.inf
        records.append({
            'Frequency_cpd': freq,
            'Period_days': period_days,
            'Period_hours': period_days * 24.0,
            'Amplitude': amplitudes[i],
            'Relative_Power': (amplitudes[i] ** 2) / total_power if total_power > 0 else 0,
        })

    return pd.DataFrame(records)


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

def plot_fft_spectrum(freqs, amplitudes, title=None, top_n=5, ax=None):
    """
    Plot the single-sided amplitude spectrum and annotate top-N peaks.

    Parameters
    ----------
    freqs : np.ndarray
        Frequency axis (cycles per hour).
    amplitudes : np.ndarray
        Amplitude spectrum.
    title : str, optional
        Plot title.
    top_n : int
        Number of peaks to annotate.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. Created if None.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(10, 4))
    else:
        fig = ax.figure

    ax.stem(freqs, amplitudes, linefmt='C0-', markerfmt='C0o', basefmt='k-')
    ax.set_xlabel('Frequency (cycles/day)')
    ax.set_ylabel('Amplitude')
    ax.set_title(title or 'FFT Amplitude Spectrum')
    ax.grid(alpha=0.3)

    # Annotate top peaks
    top_n = min(top_n, len(freqs))
    top_idx = np.argsort(amplitudes)[::-1][:top_n]
    for i in top_idx:
        period_days = 1.0 / freqs[i] if freqs[i] > 0 else np.inf
        label = f'{period_days:.1f}d'
        ax.annotate(label, (freqs[i], amplitudes[i]),
                    textcoords='offset points', xytext=(5, 8),
                    fontsize=8, color='red')

    if created:
        fig.tight_layout()
    return fig


def plot_fft_grid(results_dict, ncols=3, top_n=3):
    """
    Grid of FFT spectrum plots for multiple columns.

    Parameters
    ----------
    results_dict : dict
        Mapping column_name -> dict with keys 'freqs', 'amplitudes'.
    ncols : int
        Number of grid columns.
    top_n : int
        Peaks to annotate per subplot.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    names = list(results_dict.keys())
    nrows = max(1, -(-len(names) // ncols))  # ceiling division
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows))
    axes = np.atleast_2d(axes)

    for idx, name in enumerate(names):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        res = results_dict[name]
        plot_fft_spectrum(res['freqs'], res['amplitudes'],
                          title=name, top_n=top_n, ax=ax)

    # Hide unused axes
    for idx in range(len(names), nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].set_visible(False)

    fig.tight_layout()
    return fig


def plot_fft_grouped(results_dict, prefix="HTC_"):
    """
    Two side-by-side plots: LP heaters (11-15) and HP heaters (16-19).

    All traces in each group are overlaid on the same axes.

    Parameters
    ----------
    results_dict : dict
        Mapping column_name -> dict with 'freqs', 'amplitudes'.
    prefix : str
        Column prefix to strip for legend labels.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    _lp_cols, hp_cols = _group_columns(list(results_dict.keys()), prefix=prefix)

    fig, ax_hp = plt.subplots(1, 1, figsize=(9, 5))

    for col in hp_cols:
        if col not in results_dict:
            continue
        res = results_dict[col]
        label = col.replace(prefix, '')
        ax_hp.plot(res['freqs'], res['amplitudes'], linewidth=0.9,
                   alpha=0.8, label=label)
    ax_hp.set_title('Fourier Spectrum – HTC (Heater 16A)')
    ax_hp.set_xlabel('Frequency (cycles/day)')
    ax_hp.set_ylabel('Amplitude')
    ax_hp.legend(fontsize=7, ncol=4, loc='upper right')
    ax_hp.grid(alpha=0.3)

    fig.tight_layout()
    return fig


# ============================================================================
# MULTI-COLUMN ANALYSIS
# ============================================================================

def fft_analysis_columns(df, columns=None, time_col='Time'):
    """
    Run FFT analysis on multiple DataFrame columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input data with a time column and numeric signal columns.
    columns : list of str, optional
        Columns to analyse. If None, all numeric columns are used.
    time_col : str
        Name of the datetime column.

    Returns
    -------
    dict
        Mapping column_name -> {'freqs', 'amplitudes', 'phases',
        'sampling_rate_hours', 'dominant_freqs' (DataFrame)}.
    """
    if columns is None:
        columns = df.select_dtypes(include='number').columns.tolist()

    time_index = pd.to_datetime(df[time_col]) if time_col in df.columns else None
    results = {}

    for col in columns:
        if col == time_col:
            continue
        series = df[col].dropna()
        if len(series) < 4:
            continue
        freqs, amps, phases, dt = compute_fft(series, time_index=time_index)
        dom = identify_dominant_frequencies(freqs, amps)
        results[col] = {
            'freqs': freqs,
            'amplitudes': amps,
            'phases': phases,
            'sampling_rate_hours': dt,
            'dominant_freqs': dom,
        }

    return results


# ============================================================================
# FULL PIPELINE
# ============================================================================

def full_fft_pipeline(df, columns=None, time_col='Time', top_n=5,
                      save_dir=None, max_diff_order=3):
    """
    End-to-end FFT analysis pipeline with stationarity pre-check.

    For each column the pipeline runs ADF + KPSS tests first.  If a column
    is **non-stationary**, it is differenced (up to *max_diff_order* times)
    and the FFT is computed on the differenced series instead.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.
    columns : list of str, optional
        Columns to analyse.
    time_col : str
        Datetime column name.
    top_n : int
        Number of dominant frequencies to report per column.
    save_dir : str or Path, optional
        If provided, save plots and CSV summary here.
    max_diff_order : int
        Maximum differencing order for non-stationary columns.

    Returns
    -------
    dict
        'results': per-column FFT results dict,
        'summary': combined dominant-frequencies DataFrame,
        'figures': list of Figure objects,
        'stationarity': initial stationarity test table,
        'diff_orders': column -> differencing order applied.
    """
    print("=" * 80)
    print("STARTING FFT ANALYSIS PIPELINE (with stationarity pre-check)")
    print("=" * 80 + "\n")

    if columns is None:
        columns = df.select_dtypes(include='number').columns.tolist()
        columns = [c for c in columns if c != time_col]

    # ------------------------------------------------------------------
    # Step 1: Stationarity check & differencing
    # ------------------------------------------------------------------
    print("STEP 1: STATIONARITY TESTS")
    print("-" * 80)
    stationarity_table = test_all_columns(df, columns=columns, time_col=time_col)
    print(stationarity_table.to_string(index=False))
    print()

    fft_df = df.copy()
    diff_orders = {}

    for col in columns:
        row = stationarity_table[stationarity_table['Column'] == col]
        if row.empty:
            diff_orders[col] = 0
            continue
        overall = row['Overall_Conclusion'].values[0]
        if overall == 'Stationary':
            diff_orders[col] = 0
            continue

        # Iteratively difference until stationary
        result = make_stationary(df[col], max_diff_order=max_diff_order, name=col)
        diff_orders[col] = result['diff_order']
        fft_df[col] = difference_series(df[col], order=result['diff_order'])

    diffed = {c: d for c, d in diff_orders.items() if d > 0}
    print(f"Differenced {len(diffed)} / {len(columns)} columns: {diffed}")
    print()

    # ------------------------------------------------------------------
    # Step 2: FFT on the (possibly differenced) data
    # ------------------------------------------------------------------
    print("STEP 2: FFT ANALYSIS")
    print("-" * 80)
    results = fft_analysis_columns(fft_df, columns=columns, time_col=time_col)
    print(f"Analysed {len(results)} columns.\n")

    # Build combined summary table
    summary_rows = []
    for col, res in results.items():
        dom = res['dominant_freqs'].head(top_n).copy()
        dom.insert(0, 'Column', col)
        summary_rows.append(dom)
    summary = pd.concat(summary_rows, ignore_index=True) if summary_rows else pd.DataFrame()
    print("Dominant frequencies summary:")
    print(summary.to_string(index=False))
    print()

    # Figures – grouped LP/HP overlay instead of individual grids
    figures = []
    if results:
        fig_grouped = plot_fft_grouped(results)
        figures.append(fig_grouped)

    # Save
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        if not summary.empty:
            summary.to_csv(save_dir / 'fft_dominant_frequencies.csv', index=False)
            print(f"Saved summary to {save_dir / 'fft_dominant_frequencies.csv'}")
        for i, fig in enumerate(figures):
            p = save_dir / f'fft_spectra_{i}.png'
            fig.savefig(p, dpi=150)
            print(f"Saved plot to {p}")

    # Save stationarity results
    if save_dir is not None:
        stationarity_table.to_csv(save_dir / 'fft_stationarity_check.csv', index=False)
        print(f"Saved stationarity check to {save_dir / 'fft_stationarity_check.csv'}")

    print("\n" + "=" * 80)
    print("FFT ANALYSIS COMPLETE")
    print("=" * 80)

    return {
        'results': results,
        'summary': summary,
        'figures': figures,
        'stationarity': stationarity_table,
        'diff_orders': diff_orders,
    }


def load_and_analyze(filepath, sheet_name=None, columns=None,
                     time_col='Time', save_dir=None):
    """
    Convenience loader: read an Excel file and run the full FFT pipeline.

    Parameters
    ----------
    filepath : str or Path
        Path to the Excel file.
    sheet_name : str, optional
        Sheet to load. If None, uses the first sheet.
    columns : list of str, optional
        Columns to analyse.
    time_col : str
        Datetime column name.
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
    return full_fft_pipeline(df, columns=columns, time_col=time_col,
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

    print("\n>>> FFT on heater 16A HTC (non-stationary will be differenced first)")
    results = full_fft_pipeline(df16, columns=['HTC_16A'], time_col='Time',
                                save_dir=DATA_PROCESSED_DIR,
                                max_diff_order=3)
    plt.show()