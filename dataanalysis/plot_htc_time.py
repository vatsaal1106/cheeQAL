import json
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load the cleaned HTC data
data_path = os.path.join('..', 'data', 'processed', 'cleaned_htc_outlet_11_19_regimes.json')
with open(data_path, 'r') as f:
    data = json.load(f)

# Convert to DataFrame
df = pd.DataFrame(data)

# Parse Time column
df['Time'] = pd.to_datetime(df['Time'])

# Define trains and pressure types
trains = ['A', 'B', 'C', 'D']
pressures = ['high', 'low']

# Define heater ranges
high_pressure_range = range(11, 15)  # 11-14
low_pressure_range = range(15, 20)   # 15-19

# Create subplots: 4 rows (trains), 2 columns (pressures)
fig, axes = plt.subplots(4, 2, figsize=(15, 20), sharex=True)

for i, train in enumerate(trains):
    for j, pressure in enumerate(pressures):
        ax = axes[i, j]
        
        if pressure == 'high':
            heater_range = high_pressure_range
        else:
            heater_range = low_pressure_range
        
        heaters = [f'HTC_{num}{train}' for num in heater_range]
        
        plotted = False
        for heater in heaters:
            if heater in df.columns:
                # Drop NaN values for plotting
                temp_df = df[['Time', heater]].dropna()
                if not temp_df.empty:
                    ax.plot(temp_df['Time'], temp_df[heater], label=heater.replace('HTC_', 'Heater '))
                    plotted = True
        
        if train == 'D' and pressure == 'low':
            ax.text(0.5, 0.5, 'No low pressure heaters\nfor Train D', 
                    transform=ax.transAxes, ha='center', va='center', fontsize=12)
        elif plotted:
            ax.legend(loc='best')
        
        ax.set_title(f'Train {train} - {pressure.capitalize()} Pressure Heaters')
        ax.set_ylabel('HTC')
        ax.grid(True, alpha=0.3)

# Set common x-label
fig.text(0.5, 0.04, 'Time', ha='center', va='center', fontsize=12)

# Format x-axis dates
import matplotlib.dates as mdates
for ax in axes.flat:
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

# Adjust layout
plt.tight_layout(rect=[0, 0.05, 1, 0.95])

# Add main title
fig.suptitle('Heat Transfer Coefficient (HTC) vs Time for Alumina Plant Heaters (11-19)\nWith Separate IQR Cleaning for Operational and Off Regimes', fontsize=14, y=0.98)

# Save the plot
output_path = os.path.join('plots', 'htc_time_plots_regimes.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Plot saved to {output_path}")

# Also save as PDF for report
output_path_pdf = os.path.join('plots', 'htc_time_plots_regimes.pdf')
plt.savefig(output_path_pdf, bbox_inches='tight')
print(f"Plot saved to {output_path_pdf}")

plt.show()