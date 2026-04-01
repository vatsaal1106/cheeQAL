import pandas as pd
fn='c:/Users/errey/OneDrive/2026/CHEE7111/Project A/QAL-A/rawdata/Acid Shot History_2022_backup (2).xlsm'
sheets=['Unit 1 LP','Unit 1 HP','Unit 2 LP','Unit 2 HP','Unit 3 LP','Unit 3 HP']
for s in sheets:
    df=pd.read_excel(fn,sheet_name=s,header=None)
    print('\n===',s,'shape',df.shape)
    # print first 35 rows of first 6 cols
    for i in range(0,35):
        row=df.iloc[i,0:10].tolist()
        print(i, row)
