"""Matched-source oracle plant for layout-specific goal transfer."""
from itertools import product
from pathlib import Path
import json
import argparse
import numpy as np
from scipy.linalg import solve
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist

SIDE=18
XY=np.array(list(product(range(1,19),repeat=2)))
PLANS={'doorway':np.arange(8,12),'end_detour':np.r_[1:3,17:19]}
WIDTH=4.


def distance(rows):
    adj=cdist(XY,XY,metric='cityblock')==1
    closed=np.flatnonzero(~np.isin(XY[144:162,1],rows))
    a,b=closed+144,closed+162
    adj[a,b]=False
    adj[b,a]=False
    d=shortest_path(adj.astype(float),unweighted=True)
    assert np.isfinite(d).all()
    return d


def score(X,Y,source,cal):
    fit=source
    tgt=np.arange(162,324)
    z=X[fit]
    mu=X[fit].mean(0)
    Gram=(z-mu)@(z-mu).T
    lam=.0001*np.trace(Gram)/len(fit)
    weights=solve(Gram+lam*np.eye(len(fit)),Y[fit]-Y[fit].mean(0),assume_a='pos')
    pred=(X-mu)@(z-mu).T@weights+Y[fit].mean(0)
    return pred[cal],pred[tgt]


def run():
    d0=distance(np.arange(1,19))
    phi0=np.exp(-d0[:,:162]/WIDTH)
    rng=np.random.default_rng(158184365)
    cells=rng.permutation(162)
    fit,cal=cells[:120],cells[120:]
    pairs=np.array([(i,j) for i,j in np.ndindex(162,162) if i<j and abs(XY[i,1]-XY[j,1])>=5 and XY[i,0]>=5 and XY[j,0]>=5])
    i,j=pairs[rng.choice(len(pairs),24,replace=False)].T
    v0=.55*phi0[:,i]+.45*phi0[:,j]
    rows=[]
    for layout,opening in PLANS.items():
        d=distance(opening)
        np.testing.assert_array_equal(d[:162,:162],d0[:162,:162])
        np.testing.assert_array_equal(d[144:162,162:180].diagonal(),1+2*abs(XY[144:162,1,None]-opening).min(1))
        phi=np.exp(-d[:,:162]/WIDTH)
        v1=.55*phi[:,i]+.45*phi[:,j]
        np.testing.assert_array_equal(v1[:162],v0[:162])
        wall_src,wall=score(phi,v1,fit,cal)
        open_src,opening=score(phi0,v1,fit,cal)
        np.testing.assert_allclose(wall_src,open_src,atol=1e-13,rtol=0)
        t0,t1=v0[162:],v1[162:]
        sq=lambda a,b: ((a-b)**2).mean(0)
        norm=np.var(v1,axis=0)
        better=(((sq(wall,t0)-sq(wall,t1))-(sq(opening,t0)-sq(opening,t1)))/norm).mean()
        assert better>.25
        def contrast(pred):
            numer=0.
            denom=0.
            informative=0
            for base, truth, out in zip(t0.T,t1.T,pred.T,strict=True):
                basis=np.column_stack((np.ones(len(base)),base))
                q,_=np.linalg.qr(basis)
                delta=truth-q@(q.T@truth)
                predicted=out-q@(q.T@out)
                scale=np.dot(delta,delta)
                if scale>1e-7*np.square(truth-truth.mean()).sum():
                    numer+=np.dot(predicted,delta)
                    denom+=scale
                    informative+=1
            return numer/denom,informative
        for label,pred in (('wall oracle',wall),('open oracle',opening),('mean-only control',np.broadcast_to(v1[fit].mean(0),t1.shape)),('global suppression',np.zeros_like(wall))):
            row=dict(layout=layout,model=label,source=float(np.mean(sq(wall_src,v1[cal])/norm)) if 'oracle' in label else None,
                     wall=float(np.mean(sq(pred,t1)/norm)),shared=float(np.mean(sq(pred,t0)/norm)),
                     wall_preference=float(np.mean((sq(pred,t0)-sq(pred,t1))/norm)),
                     residual_gain=float(contrast(pred)[0]),informative_goals=contrast(pred)[1])
            rows.append(row)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    opts=p.parse_args()
    result=run()
    opts.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
