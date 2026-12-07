"""Section 154: inductive nonlinear coordinates and local displacement tests."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import cdist, pdist

from correspondence_replication import SEEDS
from correspondence_score import transfer
from correspondence_train import WORLDS
from goal_transfer_checkpoint import fit_from_grams
from pca_copy import PENALTIES, center, cosine_weights

METHODS = ("full", "PCA", "diffusion", "Isomap", "RBF")
ARMS = ("shared", "reflected", "sensory", "reservoir")
K = 8
DIM = 12


def neighborhood(x, queries, k):
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    nb = np.argsort(d, axis=1, kind="stable")[:, :k]
    ds = np.take_along_axis(d, nb, axis=1)
    q = cdist(queries, x)
    nq = np.argsort(q, axis=1, kind="stable")[:, :k]
    dq = np.take_along_axis(q, nq, axis=1)
    return nb, ds, nq, dq


def nonlinear(x, queries, method, k=K):
    nb, ds, nq, dq = neighborhood(x, queries, k)
    ii = np.arange(len(x))[:, None]
    if method == "diffusion":
        r = np.maximum(ds[:, -1], 1e-12)
        rq = np.maximum(dq[:, -1], 1e-12)
        w = np.zeros((len(x), len(x)))
        w[ii, nb] = np.exp(-ds**2 / (r[:, None]*r[nb]))
        w = np.maximum(w, w.T)
        n = connected_components(w)[0]
        if n > 1:
            return None, n, "disconnected"
        degree = w.sum(1)
        inv = degree**-.5
        sym = .5*(w*inv[:, None]*inv[None, :] + np.eye(len(x)))
        ev, vec = eigh(sym, subset_by_index=(len(x)-DIM-1, len(x)-1))
        ev, vec = ev[-2::-1], vec[:, -2::-1]
        if np.min(np.abs(2*ev-1)) < 1e-4:
            return None, n, "nystrom_near_zero"
        psi = vec*inv[:, None]
        weight = np.exp(-dq**2/(rq[:, None]*r[nq]))
        scaled = weight.sum(1, keepdims=True)
        if scaled.min() < 1e-14:
            return None, n, "insufficient_query_weight"
        ext = np.sum(weight[:, :, None]*psi[nq], axis=1)/scaled/(2*ev-1)
        return (psi*ev**8,ext*ev**8),n,"ok"

    w = np.full((len(x), len(x)), np.inf)
    w[ii, nb] = np.maximum(ds, 1e-12)
    w = np.minimum(w, w.T)
    g = csr_matrix(np.where(np.isfinite(w), w, 0))
    n = connected_components(g)[0]
    if n > 1:
        return None,n,"disconnected"
    dist = shortest_path(g, method="D")
    squared = dist**2
    gram = -.5*center(center(squared), axis=1)
    ev, vec = eigh(gram, subset_by_index=(len(x)-DIM, len(x)-1))
    if ev[0] <= 1e-11 * ev[-1]:
        return None,n,"rank_deficit"
    to_query = np.min(dq[:, :, None]+dist[nq], axis=1)**2
    cross = -.5*(to_query-to_query.mean(1,keepdims=True)-squared.mean(0)+squared.mean())
    rot = np.sqrt(ev[::-1])
    return (vec[:, ::-1]*rot,(cross@vec[:, ::-1])/rot),n,"ok"


def kernels(x, q, name):
    if name == "RBF":
        sigma=np.median(pdist(x))
        k=lambda a,b: np.exp(-cdist(a,b,"sqeuclidean")/(2*sigma**2))
        return (k(x,x),k(q,x)),1,"ok"
    if name == "PCA":
        _,_,basis=np.linalg.svd(center(x),full_matrices=False)
        projection=basis[:DIM].T
        t,c=(x-x.mean(0))@projection,(q-x.mean(0))@projection
        return (t@t.T,c@t.T),1,"ok"
    if name == "full":
        return (x@x.T,q@x.T),1,"ok"
    embedding,n,status=nonlinear(x,q,name)
    if embedding is None:
        return None,n,status
    t,c=embedding
    return (t@t.T,c@t.T),n,status


def geometry_edges(a,e,spec,phase,axis):
    xy=spec["xy"]
    ids=spec["ids"]
    step = np.eye(2,dtype=int)[axis]
    starts,ends=np.where((xy[None,:,:]-xy[:,None,:] == step).all(2))
    sa, se = a[ids[:,0]],e[ids[:,0]]
    ta, te = a[ids[:,phase]],e[ids[:,phase]]
    da,de = sa[ends]-sa[starts],se[ends]-se[starts]
    qa,qe = ta[ends]-ta[starts],te[ends]-te[starts]
    c1=cosine_weights(da,qe,axis=1)
    c2=cosine_weights(de,qa,axis=1)
    l1=np.concatenate([np.linalg.norm(da,axis=1),np.linalg.norm(de,axis=1)])
    l2=np.concatenate([np.linalg.norm(qe,axis=1),np.linalg.norm(qa,axis=1)])
    spread = float(np.corrcoef(l1,l2)[0,1]) if min(l1.std(),l2.std())>1e-13 else None
    return float((c1+c2).mean()/2), spread, float(np.mean((l1-l2)**2)),len(da)


def known_answers():
    rng=np.random.default_rng(178354)
    pos=np.indices((9,9)).reshape(2,-1).T
    zz=pos/4.-1
    sheet=np.c_[zz,.4*np.sin(np.pi*zz),.2*zz[:,0]*zz[:,1]]
    ix=rng.permutation(len(pos))
    train, query = ix[:55], ix[55:]
    mirror = np.ravel_multi_index(np.array([8-pos[query,0],pos[query,1]]),(9,9))
    pred_points=np.r_[sheet[query],sheet[query],sheet[mirror]]
    found={}
    for method in METHODS:
        pair,n,status=kernels(sheet[train],pred_points,method)
        assert pair is not None,(method,n,status)
        y=fit_from_grams(*pair,sheet[train,:1],rel=.001).reshape(3,-1)
        np.testing.assert_allclose(y[0],y[1],atol=1e-12,rtol=0)
        cov=np.corrcoef(y[0],zz[query,0])[0,1]
        wrong=np.corrcoef(y[2],zz[query,0])[0,1]
        assert cov>.55 and wrong<-.55,(method,cov,wrong)
        found[method]=[float(cov),float(wrong)]
    xx=np.zeros((162,2))
    ids=np.arange(162).reshape(81,2)
    xym=zz.copy()
    xym[:,0]*=-1
    xx[ids[:,0]]=zz
    xx[ids[:,1]]=xym
    plant={"ids":ids,"xy":pos}
    for axis,expected in ((0,-1),(1,1)):
        r,_,err,_=geometry_edges(xx,xx,plant,1,axis)
        np.testing.assert_allclose([r,err],[expected,0.],atol=1e-10)
    return found


def readout_folds(spec, proposal):
    y=spec["goal"]
    var=y.var(0)
    stack=[]
    for (split,cut),pair in zip(zip(spec["splits"],spec["cuts"],strict=True),proposal,strict=True):
        fit,c,_=np.split(split,cut)
        p=np.stack([fit_from_grams(*pair,y[fit],rel=value) for value in PENALTIES])
        cost=(np.square(p[:,:len(c),:24]-y[c,:24])/var[:24]).mean((1,2))
        stack.append((p,fit,c,cost))
    best=int(np.stack([z[3] for z in stack]).mean(0).argmin())
    preds, coeff=[],[]
    for p,tr,cal,_ in stack:
        p=p[best]
        preds.append(p[len(cal):].reshape((*spec["ids"].shape,-1)))
        m=y[tr].mean(0)
        z,v=p[:len(cal)]-m, y[cal]-m
        coeff.append(np.stack([(z**2).mean(0),(z*v).mean(0),(v**2).mean(0)])/var)
    return {"pred":np.array(preds),"loss":np.array(coeff),"penalty":best}


def score_one(states,spec,world,seed,arm):
    _,b,c,d,_=states
    ids=spec["ids"]
    proposals={k:[] for k in METHODS}
    support=[]
    keep=[]
    for f,(s,cut) in enumerate(zip(spec["splits"],spec["cuts"],strict=True)):
        train,cal,_=np.split(s,cut)
        x=b[ids[train,0]]
        query=np.concatenate([c[ids[cal,0]],d[ids.ravel()]])
        _,ds,_,dq=neighborhood(x,query,K)
        rel=dq[len(cal):,0].reshape(ids.shape)/max(np.median(ds[:,0]),1e-14)
        complete=True
        for method in METHODS:
            pair,n,status=kernels(x,query,method)
            complete&=(pair is not None)
            proposals[method].append(pair)
            support.append(dict(world=world,arm=arm,seed=seed,fold=f,method=method,
                                components=n,status=status,source_support=np.median(rel[:,0]),
                                odd_support=np.median(rel[:,1::2])))
        if complete:
            keep.append(f)
    for row in support:
        row["common"]=row["fold"] in keep
    if not keep:
        return [],support
    reduced={**spec,"splits":spec["splits"][keep],"cuts":spec["cuts"][keep]}
    pred={k:readout_folds(reduced,[p[i] for i in keep]) for k,p in proposals.items()}
    rows=transfer(world,seed,1000,reduced,pred,pooled=True)
    for row in rows:
        row["method"]=row["arm"]
        row["arm"]=arm
        row["repeat"]=keep[row["repeat"]]
        row["n_folds"]=len(keep)
    return rows,support


def summaries(scores,support):
    d=scores[scores["eval"]&scores.phase.mod(2).eq(1)]
    case=d.groupby(["world","arm","seed","method"])[
        ["shape","target","target_raw","source","source_shape"]].mean()
    by_seed=case.unstack("method")
    folds=support[support.method.eq("full")].groupby(["world","arm","seed"]).common.sum()
    result=[]
    for (world,arm),x in by_seed.groupby(level=[0,1]):
        for method in METHODS[1:]:
            z=x["shape"][method]-x["shape"]["full"]
            gaps=(x["source"][method]-x["source"]["full"]).abs()
            worst=x["source"][[method,"full"]].max().max()
            complete = (len(x)==8 and np.isfinite(gaps).all() and folds.loc[(world,arm)].min()>=8)
            passed=bool(complete and gaps.mean()<=.08 and gaps.max()<=.12 and worst<=.75)
            result.append(dict(world=world,arm=arm,method=method,
                               min_folds=int(folds.loc[(world,arm)].min()),joint_seeds=len(x),
                               median_shape_gain=z.median(),worst_shape_gain=z.min(),
                               median_normalized_error=x["target"][method].median(),
                               median_raw=x["target_raw"][method].median(),
                               median_source_shape=x["source_shape"][method].median(),
                               calibration_gate=passed,mean_source_gap=gaps.mean(),max_source_gap=gaps.max(),
                               passes_retention=bool(passed and z.median()>=-.025 and z.min()>=-.05)))
    return case,pd.DataFrame(result)


def run(args):
    checks=known_answers()
    args.out.mkdir(exist_ok=True)
    (args.out/"known_answers.json").write_text(json.dumps(checks,indent=2))
    all_rows,support,axes=[],[],[]
    for world in WORLDS:
        spec=dict(np.load(args.replication/f"{world}_design.npz"))
        for seed in SEEDS:
            for arm in ARMS:
                suffix=arm if arm=="reservoir" else "1000_"+arm
                data=np.load(args.replication/f"{world}_{seed}_{suffix}.npz")["arrays"]
                assert np.isfinite(data).all()
                rows,report=score_one(data,spec,world,seed,arm)
                all_rows.extend(rows)
                support.extend(report)
                for phase in range(1,spec["ids"].shape[1]):
                    for ax in (0,1):
                        co,le,mse,n=geometry_edges(data[0],data[4],spec,phase,ax)
                        axes.append(dict(world=world,arm=arm,seed=seed,phase=phase,axis=("x","y")[ax],
                                         cosine=co,length_corr=le,length_mse=mse,n_edges=n))
            print(world,seed,"complete",flush=True)
    d=pd.DataFrame(all_rows)
    n=pd.DataFrame(support)
    assert not d.duplicated(["world","arm","seed","method","phase","repeat","goal"]).any()
    assert np.isfinite(d[["shape","target_raw","source_raw","source_shape"]]).all().all()
    c,v=summaries(d,n)
    d.to_csv(args.out/"readout_cases.csv",index=False)
    n.to_csv(args.out/"source_graph_support.csv",index=False)
    pd.DataFrame(axes).to_csv(args.out/"local_geometry.csv",index=False)
    c.to_csv(args.out/"endpoints.csv")
    v.to_csv(args.out/"method_comparisons.csv",index=False)
    print(v.to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("replication",type=Path)
    p.add_argument("out",type=Path)
    run(p.parse_args())
