import pandas as pd
from pathlib import Path
fp=Path('rawdata')/'HTC Data VALUES (1).xlsx'
htc=pd.read_excel(fp,sheet_name='HTC',header=None)
print('shape', htc.shape)
# show first 20 rows across first 25 cols
for i in range(0,20):
    row=htc.iloc[i,:25].tolist()
    print(i,row)
# show column names from row 1 maybe
print('\nRow 1 as label sample:')
print(htc.iloc[1,:25].tolist())
print('\nRow 2 as id sample:')
print(htc.iloc[2,:25].tolist())
PY
