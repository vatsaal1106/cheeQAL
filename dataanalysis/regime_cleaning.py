import pandas as pd
import numpy as np
from pathlib import Path
import json

def get_iqr_bounds(series):
    """Get IQR bounds for a series."""
    if series.dropna().empty:
        return -np.inf, np.inf
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return lower_bound, upper_bound

# Load raw HTC data
fp = Path('rawdata') / 'HTC Data VALUES (1).xlsx'
htc_df = pd.read_excel(fp, sheet_name='HTC', header=None)
days_online_df = pd.read_excel(fp, sheet_name='Days Online', header=None)

# Assume dates in column 0, headers in row 1, data from row 3
dates = pd.to_datetime(htc_df.iloc[3:, 0], errors='coerce')
headers = htc_df.iloc[1, 1:]
htc_data = htc_df.iloc[3:, 1:]
htc_data.columns = headers
htc_data.index = dates

dates_days = pd.to_datetime(days_online_df.iloc[3:, 0], errors='coerce')
days_online_data = days_online_df.iloc[3:, 1:]
days_online_data.columns = headers
days_online_data.index = dates_days

print('HTC data shape:', htc_data.shape)
print('Headers sample:', list(headers[:5]))
print('Dates sample:', htc_data.index[:5].tolist())
print('HTC data sample:', htc_data.iloc[0, :5].tolist())
print('Days online sample:', days_online_data.iloc[0, :5].tolist())

# Compute IQR bounds for operational data only
bounds = {}
for heater in htc_data.columns:
    operational_values = htc_data[heater][days_online_data[heater] == 1].dropna()
    bounds[heater] = get_iqr_bounds(operational_values)

# Initialize cleaned data
cleaned_data = []

for idx, row in htc_data.iterrows():
    if pd.isna(idx):
        continue
    time_str = idx.strftime('%Y-%m-%dT%H:%M:%S')
    entry = {'Time': time_str}
    
    for heater in htc_data.columns:
        htc_value = row[heater]
        operational = days_online_data.loc[idx, heater] == 1
        
        if operational:
            lower, upper = bounds[heater]
            if pd.notna(htc_value) and lower <= htc_value <= upper:
                entry[f'HTC_{heater}'] = htc_value
            else:
                entry[f'HTC_{heater}'] = np.nan
        else:
            entry[f'HTC_{heater}'] = 0  # Set to 0 for off periods
    
    cleaned_data.append(entry)

# Save to JSON
output_path = Path('data') / 'processed' / 'cleaned_htc_outlet_11_19_regimes.json'
with open(output_path, 'w') as f:
    json.dump(cleaned_data, f, indent=2)

print(f"Cleaned data with separate regimes saved to {output_path}")