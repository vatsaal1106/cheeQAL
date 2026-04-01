import pandas as pd
from pathlib import Path
fp=Path('rawdata')/'HTC Data VALUES (1).xlsx'
df=pd.read_excel(fp,sheet_name='HTC',header=None)
labels=df.iloc[2].tolist()
paths=df.iloc[1].tolist()
print('cols',len(labels))
for i,(p,l) in enumerate(zip(paths,labels)):
    if i<80:
        print(i,repr(p),repr(l))
