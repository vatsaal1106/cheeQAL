import pandas as pd

df = pd.read_excel('rawdata/Si Solids and MaxHT VALUES.xlsx', sheet_name=0, header=None)
print("Shape:", df.shape)
print("\nColumns breakdown:")
for i in range(df.shape[1]):
    print(f"Col {i}:")
    print(f"  Header: {df.iloc[0,i]}")
    print(f"  Date: {df.iloc[1,i]}")
    print(f"  Values sample: {df.iloc[2:5,i].tolist()}")
