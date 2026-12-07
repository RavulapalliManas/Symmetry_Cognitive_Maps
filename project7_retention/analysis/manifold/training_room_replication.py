"""Score the held-width comparisons without discarding silent or poorly performing poses."""
from pathlib import Path
import sys
import pandas as pd
p=Path(sys.argv[1]);rows=[]
for width in (250,500,1000):
    x=pd.read_csv(p/f'training_room_gain_h{width}.csv.gz')
    assert len(x)==10080 and not x.duplicated(['seed','condition','pose']).any()
    x['correct']=(x.pB_A<.5)&(x.pB_B>.5)
    x['close']=x[['error_A','error_B']].max(axis=1)<.05*x.native_gap
    x['condition']=x.condition.str.replace(r'sham\d+','random',regex=True)
    for seed,g in x.groupby('seed'):
        counts=g.groupby('condition')[['correct','close']].mean()
        metrics={f'{k}_{v}':counts.loc[k,v] for k in counts.index for v in counts.columns}
        rows.append(dict(width=width,seed=seed,passed=metrics['amplified_correct']>=.95 and metrics['amplified_close']>=.90
                         and metrics['amplified_close']-metrics['random_close']>=.30,**metrics))
d=pd.DataFrame(rows)
d.to_csv(p/'training_room_replication.csv',index=False)
print(d[['width','seed','passed','early_correct','amplified_correct','amplified_close','initial_pattern_correct','random_correct']].round(3).to_string(index=False))
