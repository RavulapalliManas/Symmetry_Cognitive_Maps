"""Score native forecasts and enumerate legal sensory histories in both world tables."""
import csv,sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist,cdist
from scipy.stats import spearmanr
from compass_transfer import bank,K

def support(mode,source,key):
    _,_,_,_,_,path,actions=bank(mode,key)
    own=np.load(K/f'tables_{mode}.npz')
    ref=np.load(K/f'tables_{source}.npz')
    # A reference pose must match every observed channel, action and both queried outcomes.
    nh=ref['states'][:,2];nxt=ref['nxt']; obs=ref['obs']
    lookup={v.tobytes():i for i,v in enumerate(np.unique(np.vstack((own['obs'],obs)),axis=0))}
    vo=np.array([lookup[v.tobytes()] for v in own['obs']])
    vr=np.array([lookup[v.tobytes()] for v in obs])
    flags=[]
    for off in [0,2]:
        valid=[]
        for tr,ac in zip(path.T,actions.T):
            ids=np.arange(len(nh))
            for i,(p,a) in enumerate(zip(tr,ac)):
                ids=ids[(vr[ids]==vo[p])&(nh[ids]==(own['states'][p,2]+off)%4)]
                if i+1<len(tr):ids=nxt[a,ids]
                if not len(ids):break
            hist=bool(len(ids))
            for turn in (0,1):
                ids=ids[vr[nxt[turn,ids]]==vo[own['nxt'][turn,tr[-1]]]]
            valid.append((hist,bool(len(ids))))
        flags.append(np.array(valid).reshape(288,4,2))
    return np.array(flags)

def qscore(pred,truth,keep):
    delta=(truth[0]-truth[1])[keep].astype(float)
    if not len(delta) or np.square(delta).sum()==0:return np.nan
    p=(pred[0]-pred[1])[keep].astype(float)
    return np.sum(p*delta)/np.sum(delta**2)

def geometry(h,xyz,room):
    delta=h[1]-h[0];p2=(delta[:,0]*delta[:,1]).sum(-1).mean()
    mask=(xyz[:,:2].sum(1)%2)==1; err=0
    for test in (mask,~mask):
        resid=delta[test]-delta[~test].mean(0)
        err+=(resid[:,0]*resid[:,1]).sum(-1).mean()/2
    edges=(cdist(xyz[:,:2],xyz[:,:2],'cityblock')==1)&(room[:,None]==room)&(xyz[:,2,None]==xyz[:,2])
    i,j=np.where(np.triu(edges));e=h[:,i]-h[:,j]
    scale=(e[:,:,0]*e[:,:,1]).sum(-1).mean()
    rho=[]
    for r in (0,1):
        for hd in range(4):
            ids=(room==r)&(xyz[:,2]==hd)
            for k in (0,1):rho.append(spearmanr(pdist(h[0,ids,k]),pdist(h[1,ids,1-k])).statistic)
    return np.sqrt(p2/scale),1-err/p2,np.mean(rho)

if __name__=='__main__':
    key=int(sys.argv[1]);base=Path('compass_transfer_'+str(key));rows=[]
    modes=('translation','rotation')
    flags={(m,s):support(m,s,key) for m in modes for s in modes}
    for m in modes:assert flags[m,m][0].all()
    for f in sorted(base.glob('*.npz')):
        group,seed,t,mode=f.stem.split('_');m=group if group in modes else 'translation'
        with np.load(f) as d:
            p,y=d['pred'],d['truth']; g=geometry(d['states'].astype(float),d['xyz'],d['room'])
            fl=flags[mode,m]; natural=fl[0,:,:,1]; shifted=fl[1,:,:,1]
            for condition,sel in [('all',np.ones_like(natural)),('both_supported',natural&shifted),('shift_unsupported',~shifted)]:
                v=qscore(p[0],y,sel);s=qscore(p[1,::-1],y,sel)
                if sel.any() and np.isfinite(v):assert abs(v+qscore(p[0,::-1],y,sel))<1e-10
                rows.append(dict(group=group,seed=seed,epoch=t,world=mode,subset=condition,n=sel.sum(),native=v,
                                 relabeled=s,loss=v-s,supported=shifted.mean(),history_supported=fl[1,:,:,0].mean(),
                                 gap_edges=g[0],constant_fraction=g[1],shape=g[2],sha=str(d['sha'])))
    with open(base.name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
