from dataanalysis.datacleaning import read_htc_sheets
fn='c:/Users/errey/OneDrive/2026/CHEE7111/Project A/QAL-A/rawdata/Acid Shot History_2022_backup (2).xlsm'
data=read_htc_sheets(fn)
print('LP')
for t, bs in data['LP'].items():
    print(' Train',t)
    for b in bs:
        print('  Block', b['name'])
        print('   props', [r['property'] for r in b['rows']][:15])
print('HP')
for t, bs in data['HP'].items():
    print(' Train',t)
    for b in bs:
        print('  Block', b['name'])
        print('   props', [r['property'] for r in b['rows']][:15])
