import pandas as pd
from pathlib import Path

fp = Path('rawdata') / 'HTC Data VALUES (1).xlsx'
htc_df = pd.read_excel(fp, sheet_name='HTC', header=None)
print('HTC shape:', htc_df.shape)
print('Row 0 (potential dates):', htc_df.iloc[0, :5].tolist())
print('Row 1 (potential headers):', htc_df.iloc[1, :5].tolist())
print('Row 2 (potential units):', htc_df.iloc[2, :5].tolist())
print('Row 3 (first data):', htc_df.iloc[3, :5].tolist())
print('Column 0:', htc_df.iloc[:5, 0].tolist())

days_df = pd.read_excel(fp, sheet_name='Days Online', header=None)
print('\nDays Online shape:', days_df.shape)
print('Row 0:', days_df.iloc[0, :5].tolist())
print('Row 1:', days_df.iloc[1, :5].tolist())
print('Row 2:', days_df.iloc[2, :5].tolist())
print('Row 3:', days_df.iloc[3, :5].tolist())
print('Column 0:', days_df.iloc[:5, 0].tolist())