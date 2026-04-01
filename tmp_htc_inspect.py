import pandas as pd
from pathlib import Path
fp=Path('rawdata')/'HTC Data VALUES (1).xlsx'
print(fp.exists(), fp)
xl=pd.ExcelFile(fp)
print('sheets', xl.sheet_names)
htc=pd.read_excel(fp, sheet_name='HTC', header=None)
print('HTC shape', htc.shape)
print(htc.iloc[:40,:25])
print('\n--- Days Online')
do=pd.read_excel(fp, sheet_name='Days Online', header=None)
print(do.iloc[:40,:25])
print('\n--- Outlet Temperature')
ot=pd.read_excel(fp, sheet_name='Outlet Temperature', header=None)
print(ot.iloc[:40,:25])
