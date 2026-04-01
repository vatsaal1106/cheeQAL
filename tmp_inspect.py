import pandas as pd
fn='c:/Users/errey/OneDrive/2026/CHEE7111/Project A/QAL-A/rawdata/Acid Shot History_2022_backup (2).xlsm'
sheets=['Unit 1 LP','Unit 1 HP','Unit 2 LP','Unit 2 HP','Unit 3 LP','Unit 3 HP']
print('exists', True)
for s in sheets:
    df=pd.read_excel(fn,sheet_name=s,header=None)
    print('\n===',s,'shape',df.shape)
    print(df.iloc[:15,:15])
