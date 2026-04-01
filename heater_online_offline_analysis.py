"""
Calculate average online and offline times for LP and HP heaters.

Uses HTC (Heat Transfer Coefficient) values where:
- 0 = heater offline
- > 0 = heater online

Identifies consecutive sequences and counts duration.
"""

import pandas as pd
import numpy as np
from pathlib import Path


def load_processed_data():
    """Load the cleaned processed data."""
    data_path = Path("data/processed/heater_wide_records.json")
    return pd.read_json(data_path, orient='records')


def get_heater_pressure_group(heater_num: int) -> str:
    """Classify heater as LP or HP based on heater number."""
    return "LP" if heater_num <= 15 else "HP"


def extract_runs(series):
    """
    Extract runs of consecutive non-zero and zero values.
    
    Returns:
    --------
    online_lengths : list
        Lengths of consecutive non-zero sequences
    offline_lengths : list
        Lengths of consecutive zero sequences
    """
    # Remove NaN values
    valid_series = series.dropna()
    
    if len(valid_series) == 0:
        return [], []
    
    online_lengths = []
    offline_lengths = []
    
    current_run_length = 1
    current_is_online = valid_series.iloc[0] > 0
    
    for i in range(1, len(valid_series)):
        value = valid_series.iloc[i]
        is_online = value > 0
        
        if is_online == current_is_online:
            # Continue current run
            current_run_length += 1
        else:
            # End current run and start new one
            if current_is_online:
                online_lengths.append(current_run_length)
            else:
                offline_lengths.append(current_run_length)
            
            current_is_online = is_online
            current_run_length = 1
    
    # Add final run
    if current_is_online:
        online_lengths.append(current_run_length)
    else:
        offline_lengths.append(current_run_length)
    
    return online_lengths, offline_lengths


def analyze_heater_group(df, heater_numbers, group_name):
    """
    Analyze online/offline times for a group of heaters.
    
    Parameters
    ----------
    df : pd.DataFrame
        The heater data
    heater_numbers : list
        List of heater numbers (e.g., [11, 12, 13, 14, 15] for LP)
    group_name : str
        Name of the group (LP or HP)
    """
    all_online_lengths = []
    all_offline_lengths = []
    
    # Iterate through all heaters in the group
    for heater_num in heater_numbers:
        for train in ['A', 'B', 'C', 'D']:
            htc_col = f'HTC_{heater_num}{train}'
            
            if htc_col in df.columns:
                online_lengths, offline_lengths = extract_runs(df[htc_col])
                all_online_lengths.extend(online_lengths)
                all_offline_lengths.extend(offline_lengths)
    
    # Calculate statistics
    avg_online = np.mean(all_online_lengths) if all_online_lengths else 0
    avg_offline = np.mean(all_offline_lengths) if all_offline_lengths else 0
    
    total_online_entries = sum(all_online_lengths)
    total_offline_entries = sum(all_offline_lengths)
    
    num_online_runs = len(all_online_lengths)
    num_offline_runs = len(all_offline_lengths)
    
    print(f"\n{'='*60}")
    print(f"{group_name} Heaters Analysis")
    print(f"{'='*60}")
    print(f"Heater numbers: {heater_numbers}")
    print(f"\nOnline (HTC > 0):")
    print(f"  - Number of online periods: {num_online_runs}")
    print(f"  - Total online entries: {total_online_entries}")
    print(f"  - Average online duration (entries): {avg_online:.2f}")
    print(f"\nOffline (HTC = 0):")
    print(f"  - Number of offline periods: {num_offline_runs}")
    print(f"  - Total offline entries: {total_offline_entries}")
    print(f"  - Average offline duration (entries): {avg_offline:.2f}")
    print(f"\nOnline Runs: {all_online_lengths[:10]}{'...' if len(all_online_lengths) > 10 else ''}")
    print(f"Offline Runs: {all_offline_lengths[:10]}{'...' if len(all_offline_lengths) > 10 else ''}")
    
    return {
        'group': group_name,
        'heaters': heater_numbers,
        'avg_online': avg_online,
        'avg_offline': avg_offline,
        'num_online_runs': num_online_runs,
        'num_offline_runs': num_offline_runs,
        'total_online_entries': total_online_entries,
        'total_offline_entries': total_offline_entries
    }


def main():
    """Main analysis function."""
    print("Loading heater data...")
    df = load_processed_data()
    
    # Convert HTC columns to numeric if needed
    htc_cols = [col for col in df.columns if col.startswith('HTC_')]
    for col in htc_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    print(f"Loaded {len(df)} records with {len(htc_cols)} HTC columns")
    
    # Analyze LP heaters (11-15)
    lp_results = analyze_heater_group(
        df, 
        list(range(11, 16)), 
        "Low Pressure (LP)"
    )
    
    # Analyze HP heaters (16-19)
    hp_results = analyze_heater_group(
        df,
        list(range(16, 20)),
        "High Pressure (HP)"
    )
    
    # Summary comparison
    print(f"\n{'='*60}")
    print("SUMMARY COMPARISON")
    print(f"{'='*60}")
    print(f"{'Metric':<40} {'LP':<15} {'HP':<15}")
    print(f"{'-'*70}")
    print(f"{'Avg Online Duration (entries)':<40} {lp_results['avg_online']:<15.2f} {hp_results['avg_online']:<15.2f}")
    print(f"{'Avg Offline Duration (entries)':<40} {lp_results['avg_offline']:<15.2f} {hp_results['avg_offline']:<15.2f}")
    print(f"{'Number of Online Periods':<40} {lp_results['num_online_runs']:<15} {hp_results['num_online_runs']:<15}")
    print(f"{'Number of Offline Periods':<40} {lp_results['num_offline_runs']:<15} {hp_results['num_offline_runs']:<15}")
    print(f"{'Total Online Entries':<40} {lp_results['total_online_entries']:<15} {hp_results['total_online_entries']:<15}")
    print(f"{'Total Offline Entries':<40} {lp_results['total_offline_entries']:<15} {hp_results['total_offline_entries']:<15}")


if __name__ == "__main__":
    main()
