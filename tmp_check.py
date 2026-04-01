import pandas as pd
fn='c:/Users/errey/OneDrive/2026/CHEE7111/Project A/QAL-A/rawdata/Acid Shot History_2022_backup (2).xlsm'
for s in ['New Evap','Old Evap','Lab results','Shot History','Unit 1 LP','Unit 1 HP']:
    try:
        df=pd.read_excel(fn,sheet_name=s,header=None)
        print(s, df.shape)
        print(df.head(8))
    except Exception as e:
        print(s, 'ERROR', type(e), e)
