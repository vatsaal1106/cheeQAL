import pandas as pd
import matplotlib.pyplot as plt

# Load the raw HTC data
df = pd.read_excel('data/raw/HTC Data VALUES.xlsx', sheet_name='HTC', header=None)

# Set column names to short forms from row 2
def shorten_col(col):
    if isinstance(col, str) and '|' in col:
        parts = col.split('\\')
        if len(parts) >= 3:
            train = parts[-2]
            heater = parts[-1].split('|')[0]
            return heater + train
    return col

df.columns = [shorten_col(col) for col in df.iloc[2]]

# Drop the first three rows (metadata)
df = df.iloc[3:].reset_index(drop=True)

# Rename Date column
df.rename(columns={'Date': 'Time'}, inplace=True)

# Convert HTC columns to numeric
htc_cols = [col for col in df.columns if col != 'Time' and isinstance(col, str) and col[-1] in 'ABCD' and col[:-1].isdigit()]
df[htc_cols] = df[htc_cols].apply(pd.to_numeric, errors='coerce')

# Convert Time to datetime
df['Time'] = pd.to_datetime(df['Time'], errors='coerce')

# Drop rows with invalid Time
df = df.dropna(subset=['Time'])

# Define trains and pressure types
trains = ['A', 'B', 'C', 'D']
pressures = ['high', 'low']
heater_ranges = {'high': [11, 12, 13, 14], 'low': [15, 16, 17, 18, 19]}

# Create subplots: 4 rows (trains), 2 columns (pressures)
fig, axes = plt.subplots(4, 2, figsize=(12, 16))

for i, train in enumerate(trains):
    for j, pressure in enumerate(pressures):
        ax = axes[i, j]
        heaters = heater_ranges[pressure]
        for h in heaters:
            col = f'{h}{train}'
            if col in df.columns:
                # Plot only non-NaN values
                temp_df = df[['Time', col]].dropna()
                if not temp_df.empty:
                    ax.plot(temp_df['Time'], temp_df[col], label=f'Heater {h}')
        ax.set_title(f'Train {train} - {pressure.capitalize()} Pressure Raw HTC')
        ax.set_xlabel('Time')
        ax.set_ylabel('HTC')
        ax.legend()
        ax.grid(True)

plt.tight_layout()
plt.savefig('dataanalysis/report_plots/raw_htc_plots.png', dpi=300, bbox_inches='tight')
plt.show()