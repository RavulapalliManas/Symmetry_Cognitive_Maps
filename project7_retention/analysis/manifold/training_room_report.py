"""Validate paired interventions and summarize checkpoint-specific results."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
p,fig=map(Path,sys.argv[1:])
curve=pd.read_csv(p/'training_room_scores.csv')
assert len(curve)==480 and not curve.duplicated(['run','step','stage']).any()
raw=pd.read_csv(p/'training_room_handoff.csv.gz')
comp=pd.read_csv(p/'training_room_components.csv.gz')
norm=pd.read_csv(p/'training_room_matched.csv.gz')
gain=pd.read_csv(p/'training_room_gain.csv.gz')
for z,n,keys in [(raw,5760,['receiver','condition']),(comp,5760,['floor','span','polarity']),(norm,5760,['floor','span','polarity']),(gain,9360,['condition'])]:
    assert len(z)==n and not z.duplicated(['seed','pose']+keys).any()
    z['both_correct']=(z.pB_A<.5)&(z.pB_B>.5)
    z['both_close']=z[['error_A','error_B']].max(axis=1)<.05*z.native_gap
def check_fresh(factor,condition):
    a=factor[(factor[['floor','span','polarity']]==0).all(axis=1)].sort_values(['seed','pose'])
    b=gain[gain.condition==condition].sort_values(['seed','pose'])
    assert np.allclose(a[['pB_A','pB_B']],b[['pB_A','pB_B']],atol=2e-4)
check_fresh(comp,'early');check_fresh(norm,'amplified')
g=gain.copy()
g['condition']=g.condition.str.replace(r'sham\d+','random',regex=True)
table=g.groupby(['seed','condition'])[['both_correct','both_close','gain']].mean().reset_index()
table.to_csv(p/'training_room_gain_summary.csv',index=False)
colors=['#435e7e','#aa5433']
fig1,panels=plt.subplots(2,2,figsize=(9.8,7.1),layout='constrained')
axes=panels.ravel()
for w,label in enumerate(['Prediction','Prediction + room report']):
    ax=axes[0]
    for j,(seed,group) in enumerate(curve[(curve.stage=='turn16')&(curve.weight==w)].groupby('seed')):
        ax.plot(group.step,group.gap,lw=1.1,alpha=.77,color=colors[w],label=label if not j else None)
ax.set(xscale='symlog',yscale='log',xlabel='Training update',ylabel='RMS separation after 36 inputs',title='Memory across training')
ax.legend(frameon=False,fontsize=8)
ax=axes[1]
window=pd.read_csv(p/'training_room_swap.csv').query("donor=='native'")
for step,color in [(0,'#738090'),(19356,'#b56a30'),(80000,'#1c7b72')]:
    g=window[window.step==step]
    for _,d in g.groupby('seed'):
        ax.plot(d.delay,d.gap,color=color,alpha=.22,lw=1)
    m=g.groupby('delay').gap.mean()
    ax.plot(m.index,m.values,color=color,lw=2,label=f'{step:,} updates')
ax.set(yscale='log',xlabel='Inputs after last cue',ylabel='RMS separation',title='Cue response through the delay')
ax.legend(frameon=False,fontsize=8)
ax=axes[2]
names=['early','midpoint_only','amplified','random']
for seed,group in table.groupby('seed'):
    ax.plot(range(4),100*group.set_index('condition').loc[names,'both_correct'],marker='o',lw=1,alpha=.7)
ax.set(xticks=range(4),xticklabels=['Raw\nearly','Midpoint\nonly','Early ×\ngain','Random\npolarity'],ylabel='Both rooms identified (%)',ylim=(-4,104),title='Early cue in the final network')
rep=pd.read_csv(p/'training_room_replication.csv')
ax=axes[3]
for j,width in enumerate((250,500,1000)):
    d=rep[rep.width==width].sort_values('seed')
    for k,(_,r) in enumerate(d.iterrows()):
        xx=j+(k-2)*.037
        ax.plot([xx-.01,xx+.01],[100*r.amplified_correct,100*r.amplified_close],color='.6',lw=.8)
        ax.scatter(xx-.01,100*r.amplified_correct,color='#345d91',s=22)
        ax.scatter(xx+.01,100*r.amplified_close,edgecolor='#b5572c',facecolor='none',s=26)
ax.scatter([],[],color='#345d91',s=22,label='Both reports correct')
ax.scatter([],[],facecolor='none',edgecolor='#b5572c',s=26,label='Both states recovered')
ax.legend(frameon=False,loc='center',fontsize=8)
ax.set(xticks=[0,1,2],xticklabels=['250','500','1,000'],xlim=(-.3,2.3),ylim=(-5,105),
       xlabel='Network width (units)',ylabel='Matched pose pairs (%)',title='Amplified handoff across widths')
for ax in axes:ax.spines[['top','right']].set_visible(False)
fig1.savefig(fig,dpi=180)
