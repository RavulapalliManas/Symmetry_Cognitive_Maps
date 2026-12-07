"""Quantify geometry of identical-content input orders and their interaction with room history."""
import argparse
import csv
from pathlib import Path

import numpy as np
import rh
from scipy.spatial.distance import pdist, cdist
from scipy.stats import spearmanr


def dotfold(x):
    return (x[..., 0, :] * x[..., 1, :]).sum(-1)


def root(x):
    return np.sign(x)*np.sqrt(abs(x))


def heldfit(x, y, parity):
    err = norm = 0.
    betas = []
    for mask in (0,1):
        train, test = parity==mask, parity==1-mask
        beta = x[train] @ y[train] / (x[train] @ x[train])
        betas.append(beta)
        err += ((y[test]-beta*x[test])**2).sum()
        norm += (y[test]**2).sum()
    return 1-err/norm if norm>0 else np.nan, np.mean(betas)


def kernels(w, poses, xyz):
    a=[]; b=[]; blocks=[]; prev=[]; shuffled=[]
    rng=np.random.default_rng(20261125)
    for h in range(4):
        ids=np.flatnonzero(xyz[:,2]==h)
        i,j=np.triu_indices(len(ids),1)
        parity=xyz[ids,:2].sum(1)%2
        ix=parity[i]==parity[j]
        i,j=i[ix],j[ix]
        a.extend(ids[i]); b.extend(ids[j]); blocks.extend(parity[i])
        for destinations, collection in ((ids,prev),(rng.permutation(ids),shuffled)):
            p=poses[destinations]
            # Before the terminal common heading, turning right visited its left neighbor.
            rv,lv=w.view[w.nxt[0,p]].astype(float),w.view[w.nxt[1,p]].astype(float)
            collection.extend(((rv[i]-rv[j])**2-(lv[i]-lv[j])**2).sum(-1))
    prev=np.array(prev); blocks=np.array(blocks)
    np.testing.assert_allclose(heldfit(prev,3*prev,blocks),[1,3])
    assert heldfit(np.array(shuffled),3*prev,blocks)[0] < .2
    return np.array(a),np.array(b),blocks,prev,np.array(shuffled)


def main(folder):
    w=rh.W()
    outs=[]; sensory=[]; motion=[]
    rawdir=folder.parent/(folder.name+'_measures')
    rawdir.mkdir(exist_ok=True)
    for file in sorted(folder.glob('*.npz')):
        _,width,weight,seed,step=file.stem.split('_')
        keys=dict(width=int(width[1:]),weight=int(weight[1:]),seed=int(seed[1:]),step=int(step))
        with np.load(file) as f:
            xyz,poses=f['xyz'],f['poses']
            ix,jx,blocks,x,shuf=kernels(w,poses,xyz)
            same=xyz[:,2,None]==xyz[None,:,2]
            ei,ej=np.where(np.triu(same&(cdist(xyz[:,:2],xyz[:,:2],'cityblock')==1)))
            def get(key): return f[key+'_h'].astype(float)
            raw={}
            for delay in (4,16,20,32):
                r,l=get('right'+str(delay)),get('left'+str(delay))
                e=(dotfold(r[:,ei]-r[:,ej]).mean()+dotfold(l[:,ei]-l[:,ej]).mean())/2
                assert e>0
                forecasts=[f[name+str(delay)+'_forecast'].astype(float) for name in ('right','left')]
                model_err=[f[name+str(delay)+'_mse'].mean() for name in ('right','left')]
                # Copying the shared last image as the forecast of the upcoming right turn.
                copy_error=np.square(f['views']-f['goals']).mean()
                pairdelta=dotfold(r[:,ix]-r[:,jx])-dotfold(l[:,ix]-l[:,jx])
                raw['pair_delta'+str(delay)]=pairdelta
                for room,y in enumerate(pairdelta):
                    held,beta=heldfit(x,y,blocks)
                    sham,_=heldfit(shuf,y,blocks)
                    sensory.append(dict(**keys,delay=delay,room=room,cv_gain=held,beta=beta,shuffle_gain=sham))
                d=r-l; di=d[1]-d[0]
                # Center each heading. A coherent shift of the entire room then scores zero.
                dc=di.copy(); disp=d.copy()
                for h in range(4):
                    ids=xyz[:,2]==h
                    dc[ids]-=di[ids].mean(0)
                    disp[:,ids]-=d[:,ids].mean(1,keepdims=True)
                power=dotfold(d).mean()
                dom=dotfold(di).mean()
                shape=np.mean([spearmanr(pdist(r[q,xyz[:,2]==h,k]),pdist(l[q,xyz[:,2]==h,1-k])).statistic
                               for h in range(4) for q in range(2) for k in range(2)])
                pred_delta=forecasts[0]-forecasts[1]
                outs.append(dict(**keys,delay=delay,edge=np.sqrt(e),order_edges=root(power/e),
                                 context_order_edges=root(dom/e),context_warp_edges=root(dotfold(dc).mean()/e),
                                 place_order_edges=root(dotfold(disp).mean()/e),shape=shape,
                                 pred_rms=root(dotfold(pred_delta).mean()/147),
                                 mse_right=model_err[0],mse_left=model_err[1],copy_mse=copy_error))
                raw['order_pose'+str(delay)]=dotfold(d)/e
                raw['interaction_pose'+str(delay)]=dotfold(di)/e
                if delay>16: continue
                stay,v,hd=(get(name+str(delay)) for name in ('stay','vision','heading'))
                effects=dict(vision=v-stay,heading=hd-stay,both=r-stay,interaction=r-v-hd+stay)
                for name,ev in effects.items():
                    dv=ev[1]-ev[0]
                    motion.append(dict(**keys,delay=delay,channel=name,effect_edges=root(dotfold(ev).mean()/e),
                                       context_effect_edges=root(dotfold(dv).mean()/e)))
            np.savez_compressed(rawdir/file.name,**raw,ix=ix,jx=jx,fold=blocks,feature=x,shuffled=shuf)
    for name,rows in (('order',outs),('sensory',sensory),('factorial',motion)):
        with open(folder.name+'_'+name+'.csv','w') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder)
