"""Reconstruct trajectory readouts, including full-dimensional entry times into each reference state."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

walk,m7,r3,out,figdir=map(Path,sys.argv[1:])
rows=[]
for f in sorted(walk.glob('*.npz')):
    z=np.load(f)
    for m in ('walk','stay','turn'):
        gap=z[m+'_gap'];v=z[m+'_speed'];cos=z[m+'_cos'];end=z[m+'_direct'][-1]
        for i in range(gap.shape[1]):
            rows.append(dict(run=f.stem,mode=m,walk=i,final_gap=gap[-1,i]/gap[0,i],
                             late_distance=v[10:,:,i].sum(0).mean()/gap[0,i],late_cos=cos[10:,i].mean(),
                             path_over_chord=(v[:,:,i].sum(0)/end[:,i]).mean(),
                             gap_rebound=(np.diff(gap[:,i])>.01*gap[0,i]).any()))
rows=pd.DataFrame(rows);rows.to_csv(out/'trajectory_motion.csv',index=False)
rows=[]
for folder in [m7,r3]:
    for f in sorted(folder.glob('*.npz')):
        z=np.load(f);d=z['dist']; plane=z['plane']
        assert np.allclose(np.linalg.norm(plane,axis=-1),d[...,0],atol=1e-5)
        raw=pd.read_csv(out/('unit_fates_m7.csv.gz' if folder==m7 else 'unit_fates_r3.csv.gz'))
        raw=raw[raw.run==f.stem].set_index(['direction','pose','method'])
        for direction in (0,1):
            for i,pose in enumerate(z['poses']):
                for k,method in enumerate(['ranked','projection_matched']):
                    dist=d[direction,i,:,k]
                    ref=raw.loc[(direction,pose,method)]
                    assert np.allclose(dist[-1],ref[['source_dist','target_dist','naive_dist']].to_numpy(float),atol=1e-5)
                    hits=dist<=.05;final=hits[-1]
                    fate=['source','target','cue_naive'][final.argmax()] if final.sum()==1 else ('multiple' if final.any() else 'unresolved')
                    entry=np.nan; stable_nearest=np.nan; visited=False
                    if final.sum()==1:
                        inside=hits[:,final.argmax()]
                        outside=np.flatnonzero(~inside)
                        entry=int(outside[-1]+1) if len(outside) else 0
                        visited=hits[:entry,~final].any()
                        last_other=np.flatnonzero(dist.argmin(1)!=final.argmax())
                        stable_nearest=int(last_other[-1]+1) if len(last_other) else 0
                    rows.append(dict(run=f.stem,direction=direction,pose=pose,method=method,fate=fate,entry=entry,stable_nearest=stable_nearest,initial_nearest=int(dist[0].argmin()),earlier_other=visited,
                                     start_off_plane=plane[direction,i,0,k,2],off_plane4=plane[direction,i,4,k,2]))
fork=pd.DataFrame(rows);fork.to_csv(out/'trajectory_destinations.csv',index=False)
# Example chosen to illustrate a cue-naive endpoint; this panel is not a frequency estimate.
z=np.load(m7/'m7_h500_w1_s20.npz');good=(z['dist'][...,-1,0,2]<.05)&(z['dist'][...,-1,1,1]<.05)
direction,i=np.argwhere(good)[0]
fig,axes=plt.subplots(1,3,figsize=(12.7,4.1),layout='constrained')
for j in (0,1):
    w=np.load(walk/f'm7_h500_w{j}_s20.npz'); ix=0
    x=w['walk_pc'][:,:,ix,:2]
    ax=axes[j]
    for side,color in enumerate(('#337ab5','#cf7230')):
        h=x[:,side]; ax.plot(*h.T,color=color,lw=1.5,alpha=.88)
        ax.scatter(*h.T,s=9,color=color)
        ax.scatter(*h[0],s=62,facecolors='none',edgecolors=color)
        ax.scatter(*h[-1],s=50,color=color,marker='X')
    for t in (0,3,6,10):
        ax.plot(*x[t].T,ls=':',color='.55',lw=.8)
    ax.set_title(('Prediction only','With room report')[j]);ax.set(xlabel='PC 1',ylabel='PC 2',aspect='equal')
ax=axes[2]
for k,(name,color) in enumerate([('25-unit edit','#67439d'),('Projection-matched edit','#157b71')]):
    tr=z['plane'][direction,i,:,k]; ax.plot(*tr[:,:2].T,lw=1.7,label=name,color=color)
    for t in (0,2,8,32):
        ax.scatter(*tr[t,:2],s=12,color=color)
n=z['neutral'][direction,i,-1]
ax.scatter([0,1,n[0]],[0,0,n[1]],c=['#337ab5','#cf7230','#568057'],s=48,marker='X')
ax.set_title('Two edits at the same pose');ax.set(xlabel='Along source to target',ylabel='Toward cue-naive activity');ax.legend(fontsize=8,frameon=False)
for ax in axes:ax.spines[['top','right']].set_visible(False)
fig.suptitle('Individual trajectories in recurrent population activity',fontsize=15)
fig.savefig(figdir/'hidden_trajectories.png',dpi=180)
