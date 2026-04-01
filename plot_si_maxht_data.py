"""
Plot Si Solids and MaxHT raw data
Creates a plot for each variable across time
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Load data
df = pd.read_excel('rawdata/Si Solids and MaxHT VALUES.xlsx', sheet_name=0, header=None)

# Parse the data structure:
# Each variable (data column) may have timestamps in a preceding column
# Variables are in columns: 3, 7, 8, 9, 10
# Timestamps are in columns: 0/2 for col 3, 6 for cols 7-10

data_dict = {}

# Column 3: DELD12:AN.Si/C (Liquor Silica/C ratio)
if df.iloc[0, 3] is not pd.NaT:
    dates_col3 = pd.to_datetime(df.iloc[2:, 2], errors='coerce')
    # Fill NaT with previous valid dates
    dates_col3 = dates_col3.ffill()
    values_col3 = pd.to_numeric(df.iloc[2:, 3], errors='coerce')
    mask = ~(dates_col3.isna() | values_col3.isna())
    if mask.sum() > 0:
        data_dict['Si/C Ratio (DELD12:AN.Si/C)'] = pd.Series(
            values_col3[mask].values, 
            index=dates_col3[mask]
        ).sort_index()

# Columns 7-10: Use timestamps from column 6
dates_col6 = pd.to_datetime(df.iloc[2:, 6], errors='coerce')
dates_col6 = dates_col6.ffill()

# Column 7: DELD12:AN.Sol (Liquor Solids g/L)
values_col7 = pd.to_numeric(df.iloc[2:, 7], errors='coerce')
mask = ~(dates_col6.isna() | values_col7.isna())
if mask.sum() > 0:
    data_dict['Liquor Solids (DELD12:AN.Sol)'] = pd.Series(
        values_col7[mask].values,
        index=dates_col6[mask]
    ).sort_index()

# Column 8: DZMaxHTPp2:DTPV (MaxHT dose)
values_col8 = pd.to_numeric(df.iloc[2:, 8], errors='coerce')
mask = ~(dates_col6.isna() | values_col8.isna())
if mask.sum() > 0:
    data_dict['MaxHT Dose (DZMaxHTPp2:DTPV)'] = pd.Series(
        values_col8[mask].values,
        index=dates_col6[mask]
    ).sort_index()

# Column 9: DELD12:AN.C (Liquor Caustic conc. g/L)
values_col9 = pd.to_numeric(df.iloc[2:, 9], errors='coerce')
mask = ~(dates_col6.isna() | values_col9.isna())
if mask.sum() > 0:
    data_dict['Liquor Caustic Conc. (DELD12:AN.C)'] = pd.Series(
        values_col9[mask].values,
        index=dates_col6[mask]
    ).sort_index()

# Column 10: DELD12:AN.C/S (Liquor Caustic to Soda Ratio)
values_col10 = pd.to_numeric(df.iloc[2:, 10], errors='coerce')
mask = ~(dates_col6.isna() | values_col10.isna())
if mask.sum() > 0:
    data_dict['Caustic to Soda Ratio (DELD12:AN.C/S)'] = pd.Series(
        values_col10[mask].values,
        index=dates_col6[mask]
    ).sort_index()

print("Data Summary:")
print(f"Variables found: {len(data_dict)}")
for var_name, series in data_dict.items():
    print(f"\n{var_name}:")
    print(f"  Date range: {series.index.min()} to {series.index.max()}")
    print(f"  Data points: {len(series)}")
    print(f"  Range: {series.min():.2f} to {series.max():.2f}")

# Create plots directory if it doesn't exist
plots_dir = Path('plots')
plots_dir.mkdir(exist_ok=True)

# Create a plot for each variable
for var_name, series in data_dict.items():
    try:
        plt.figure(figsize=(14, 6))
        plt.plot(series.index, series.values, linewidth=1, alpha=0.8, color='steelblue')
        plt.title(f'{var_name} Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Value', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # Save plot with sanitized filename
        safe_filename = var_name.replace(':', '_').replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
        filepath = plots_dir / f'si_maxht_{safe_filename}.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\nSaved: {filepath}")
        
    except Exception as e:
        print(f"Error plotting {var_name}: {e}")

print("\n✓ All plots saved to plots/ directory")
