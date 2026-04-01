import pandas as pd
from pathlib import Path
fp=Path('rawdata')/'HTC Data VALUES (1).xlsx'
print('file', fp.exists(), fp)
xl=pd.ExcelFile(fp)
print('sheets', xl.sheet_names)
for s in xl.sheet_names:
    df=pd.read_excel(fp, sheet_name=s, header=None)
    print('\n===', s, df.shape)
    print(df.iloc[:15,:15])
