"""Reconstruct sparse-exchange readouts and draw the summary from per-pose source rows."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

p,figpath=map(Path,sys.argv[1:])
raw=pd.concat([pd.read_csv(f) for f in sorted(p.glob('units_*.csv.gz'))])
assert len(raw)==63360 and not raw.duplicated(['run','pose','direction','count','method']).any()
raw['switch']=raw.relative_distance<=.05
raw['archive']=raw.run.str[:2]
raw['method']=raw.method.str.replace(r'random\d','random',regex=True)
s=raw.groupby(['archive','run','method','count'])[['energy','spatial','initial_target','switch']].mean().reset_index()
assert (s[s.method=='full'].switch==1).all() and (s[s.method=='none'].switch==0).all()
s.to_csv(p/'unit_exchange.csv',index=False)
curve=pd.read_csv(p/'unit_concentration.csv').query("stage=='movement'")
subset=curve[curve.units==25].set_index('run').sort_index()
rank=s[(s.method=='ranked')&(s['count']==25)].set_index('run').sort_index()
assert np.allclose(subset.room,rank.energy) and np.allclose(subset.spatial,rank.spatial)
fate=pd.concat([pd.read_csv(f) for f in sorted(p.glob('unit_fates_*.csv.gz'))])
matched=raw[(raw.method=='ranked')&(raw['count']==25)].merge(fate[fate.method=='ranked'],on=['run','direction','pose'],validate='one_to_one')
assert len(matched)==3168 and abs(matched.relative_distance-matched.target_dist).max()<.0001
hits=fate[['source_dist','target_dist','naive_dist']].values<=.05
fate['fate']=np.select([hits.sum(1)>1,hits[:,0],hits[:,1],hits[:,2]],['multiple','source','target','cue_naive'],default='unresolved')
freq=fate.groupby(['run','method']).fate.value_counts(normalize=True).unstack(fill_value=0)
freq.to_csv(p/'unit_fates.csv')
fig,axes=plt.subplots(1,3,figsize=(12.2,3.8),layout='constrained')
ax=axes[0]
for _,g in curve.groupby('run'):
    ax.plot(g.units,g.room*100,color='#315d95',alpha=.5,lw=1)
    ax.plot(g.units,g.spatial*100,color='#bb682d',alpha=.5,lw=1)
ax.set(xlim=(1,100),ylim=(0,102),xlabel='Top room-selective units (of 500)',ylabel='Held-out activity variance (%)',title='Room and position signals')
ax.text(55,83,'Room difference',color='#315d95');ax.text(54,17,'Position within room',color='#a85925')
for ax,(archive,title) in zip(axes[1:],[('m7','Original archive · 5 networks'),('r3','Second archive · 6 networks')]):
    for run,g in s[s.archive==archive].groupby('run'):
        g=g[g['count']==25].set_index('method')
        v=[g.loc['random','switch'],g.loc['ranked','switch'],freq.loc[(run,'projection_matched'),'target'],g.loc['dense_equal_norm','switch']]
        ax.plot(range(4),np.array(v)*100,'o-',ms=4,color='#426f73',alpha=.65,lw=1)
    ax.set(xticks=range(4),xticklabels=['Random\n25','Top\n25','Dense, same\nprojection','Dense, same\nlength'],ylim=(-4,104),title=title,ylabel='Reached opposite room state (%)')
for ax in axes: ax.spines[['right','top']].set_visible(False)
fig.savefig(figpath,dpi=175)
