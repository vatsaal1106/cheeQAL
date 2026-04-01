import pandas as pd
fn='c:/Users/errey/OneDrive/2026/CHEE7111/Project A/QAL-A/rawdata/Acid Shot History_2022_backup (2).xlsm'
for s in ['Unit 1 LP','Unit 1 HP','Unit 2 LP','Unit 2 HP','Unit 3 LP','Unit 3 HP']:
    df=pd.read_excel(fn,sheet_name=s,header=None)
    print('\n===',s,'shape',df.shape)
    # show first rows with column indexes
    print('   ', [i for i in range(0, min(15, df.shape[1]))])
    for i in range(0, 15):
        row=df.iloc[i,:15].tolist()
        print(f"{i:02d}", row)
