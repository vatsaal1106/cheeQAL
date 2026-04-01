import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

fp = Path('rawdata') / 'HTC Data VALUES (1).xlsx'

# Read with row 2 as headers
raw = pd.read_excel(fp, sheet_name='Outlet Temperature', header=2)

if 'Date' not in raw.columns:
    raise SystemExit('Cannot find Date column in Outlet Temperature sheet headers.')

raw['Date'] = pd.to_datetime(raw['Date'], errors='coerce')
raw = raw.sort_values('Date')
raw = raw.set_index('Date')

# Replace invalid values with 0 and keep numeric
raw = raw.apply(pd.to_numeric, errors='coerce').fillna(0)

train_heaters = {
    'A': {
        'High Pressure': ['16A', '17A', '18A', '19A'],
        'Low Pressure': ['11A', '12A', '13A', '14A', '15A'],
    },
    'B': {
        'High Pressure': ['16B', '17B', '18B', '19B'],
        'Low Pressure': ['11B', '12B', '13B', '14B', '15B'],
    },
    'C': {
        'High Pressure': ['16C', '17C', '18C', '19C'],
        'Low Pressure': ['11C', '12C', '13C', '14C', '15C'],
    },
    'D': {
        'High Pressure': ['16D', '17D', '18D', '19D'],
        'Low Pressure': [],
    },
}

fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(14, 14), sharex=True)
pressure_columns = ['Low Pressure', 'High Pressure']

for i, train in enumerate(['A', 'B', 'C', 'D']):
    for j, pressure in enumerate(pressure_columns):
        ax = axes[i, j]
        heater_ids = train_heaters[train][pressure]

        if not heater_ids:
            ax.text(0.5, 0.5, 'No Low Pressure heaters in Train D', ha='center', va='center', fontsize=12)
            ax.set_axis_off()
            continue

        available = [h for h in heater_ids if h in raw.columns]
        missing = [h for h in heater_ids if h not in raw.columns]

        for heater in available:
            ax.plot(raw.index, raw[heater], label=heater, linewidth=1)

        for h in missing:
            ax.plot([], [], label=f'{h} missing', linestyle='--')

        ax.set_title(f'Train {train} - {pressure}')
        ax.set_ylabel('Temperature')
        ax.grid(alpha=0.35)
        ax.legend(loc='upper right', fontsize=8)

for ax in axes[-1, :]:
    ax.set_xlabel('Date')

fig.tight_layout(h_pad=2.0)
out = Path('plots') / 'temp_train_pressure_grid.png'
fig.savefig(out, dpi=200)
print(f'Plot saved to {out.resolve()}')
plt.close(fig)
