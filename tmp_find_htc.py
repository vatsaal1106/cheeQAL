import pandas as pd
fn='c:/Users/errey/OneDrive/2026/CHEE7111/Project A/QAL-A/rawdata/Acid Shot History_2022_backup (2).xlsm'
xl=pd.ExcelFile(fn)
print('sheet_count', len(xl.sheet_names))
for s in xl.sheet_names:
    df=pd.read_excel(fn,sheet_name=s,header=None,dtype=str)
    found=False
    for i,row in df.iterrows():
        for j,v in enumerate(row):
            if isinstance(v,str) and ('HTC' in v.upper() or 'DATA VALUES' in v.upper() or 'HTC DATA' in v.upper()):
                print(f"{s}: {i},{j} -> {v}")
                found=True
    if not found:
        print(f"{s}: none")
