import json
import pandas as pd
import matplotlib.pyplot as plt

# Load the cleaned HTC data (which includes outlet temps)
with open('data/processed/cleaned_htc_outlet_11_19.json', 'r') as f:
    data = json.load(f)

df = pd.DataFrame(data)
df['Time'] = pd.to_datetime(df['Time'])

# Do not fill NaN; plot will show gaps for cleaned/removed values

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
            col = f'OUTLET_TEMP_{h}{train}'
            if col in df.columns and not df[col].isna().all():
                ax.plot(df['Time'], df[col], label=f'Heater {h}')
        ax.set_title(f'Train {train} - {pressure.capitalize()} Pressure Outlet Temperature')
        ax.set_xlabel('Time')
        ax.set_ylabel('Outlet Temperature (°C)')
        ax.legend()
        ax.grid(True)

plt.tight_layout()
plt.savefig('dataanalysis/report_plots/temp_plots.png', dpi=300, bbox_inches='tight')
plt.show()