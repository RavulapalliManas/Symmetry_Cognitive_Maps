"""Sequential inference of a single unannounced change on frozen feature maps."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import softmax
from scipy.spatial.distance import cdist

from flexibility import load_banks
from goal_transfer_checkpoint import XY, exact_inputs
from wall_goal_features import SOURCE, TARGET

NOISE = .07
HAZARD = .06
READOUTS = np.arange(7,32,4)
BUDGETS = (0,4,8,16)
SCALES = (.10,.16,.24)
KEYS = {"development":162110307,"confirmation":162110509}
ROLES = ("trained","open","reservoir")
DESIGNS = ("doorway_159","doorway_158","end_detour_158")
N_TASK = 24
ARMS = ("plus","minus","none","corrupt")


def mm(a,b):
    return np.einsum("ij,jk->ik",a,b)


def make_design(distance, phase):
    rng = np.random.default_rng(KEYS[phase])
    parity = XY[:,1] % 2 == int(phase == "development")
    allowed = parity & (XY[:,0]>=2) & (XY[:,0]<=17)
    before, support, held_out = np.split(rng.permutation(len(XY)), [48,136])
    triples, pairs = [], []
    side = np.tile(np.repeat([0,1],4),3)
    onset = np.repeat([7,11,15],8)
    previous = set()
    patches = set()
    change = np.zeros((len(XY),N_TASK))
    for j in range(N_TASK):
        while True:
            triple = tuple(sorted(rng.choice(np.flatnonzero(allowed),3,replace=False)))
            if triple not in previous:
                previous.add(triple)
                triples.append(triple)
                break
        which = (SOURCE,TARGET)[side[j]]
        core = which[np.abs(XY[which,0]-9.5)>1]
        pool = core[allowed[core]]
        while True:
            pair = tuple(sorted(rng.choice(pool,2,replace=False)))
            if pair in patches or np.linalg.norm(XY[pair[0]]-XY[pair[1]])<5:
                continue
            patches.add(pair)
            pairs.append(pair)
            break
        bump = np.exp(-cdist(XY[which],XY[list(pair)],"sqeuclidean")/(2*2.5**2))
        d = (bump[:,0]-bump[:,1])*rng.choice([-1,1])
        change[which,j] = .20*d/np.sqrt(np.mean(d**2))
    y = np.exp(-.10*distance[:,triples]).mean(axis=2)
    tapes = np.stack([rng.permutation(support)[:31] for _ in range(8)])
    return dict(old=y,delta=change,onset=onset,side=side,old_sites=before,support=support,
                test=np.sort(held_out),support_tapes=tapes,old_noise=rng.normal(0,NOISE,(48,N_TASK)),
                stream_noise=rng.normal(0,NOISE,(8,31,N_TASK)),
                corruption_sign=rng.choice([-1,1],(8,N_TASK)),
                centers=np.asarray(triples),patch_centers=np.asarray(pairs))


def validate_splits(a,b):
    for name in ("centers","patch_centers"):
        assert not set(a[name].ravel()) & set(b[name].ravel())
    for d in (a,b):
        a0,a1,a2 = (set(d[i]) for i in ("old_sites","support","test"))
        assert len(a0)==48 and len(a1)==88 and len(a2)==188
        assert not a0&a1 and not a0&a2 and not a1&a2
        assert len(a0|a1|a2)==len(XY)
        assert all(len(set(t))==31 and set(t)<=a1 for t in d["support_tapes"])
        for s,t in product([0,1],[7,11,15]):
            assert np.count_nonzero((d["side"]==s)&(d["onset"]==t))==4
        h = np.column_stack([np.where(d["side"][i]==0,XY[:,0]<=9,XY[:,0]>9)
                             for i in range(N_TASK)])
        np.testing.assert_array_equal(d["delta"][~h],0)
        np.testing.assert_allclose((d["delta"]**2).mean(0),.02,atol=1e-12)


def rbf(ref,b,d):
    square = cdist(ref,ref,"sqeuclidean")
    scale = np.median(square[np.triu_indices(len(ref),1)])
    assert scale>0
    return (np.exp(-cdist(x,b,"sqeuclidean")/(2*scale)) for x in (b,d))


def block(a,b,d):
    mu = a.mean(0)
    a,b,d = (x-mu for x in (a,b,d))
    scale = np.mean(np.sum(a**2,axis=1))
    assert scale>0
    return mm(b,b.T)/scale, mm(d,b.T)/scale


def kernels(banks,vision):
    ans = {}
    for role,(a,b,_,d) in banks.items():
        _,_,V = np.linalg.svd(a[SOURCE]-a[SOURCE].mean(0),full_matrices=False)
        z = [block(*(mm(x,V[i:j].T) for x in (a,b,d))) for i,j in ((0,12),(16,40),(40,64))]
        ans[role,"top12"] = z[0]
        for k,idx in (("with_band",1),("with_higher_band",2)):
            ans[role,k] = tuple((v+w)*.5 for v,w in zip(z[0],z[idx],strict=True))
        if role != "open":
            ans[role,"rbf"] = tuple(rbf(a,b,d))
    for label,x in (("vision",vision),("coordinate",XY.astype(float))):
        ans[label,label] = tuple(rbf(x,x,x))
    ans["diagonal","diagonal"] = np.eye(len(XY)),np.eye(len(XY))
    return ans


def old_posterior(d,visual_cov):
    before = d["old_sites"]
    noise = NOISE**2*np.eye(len(before))
    old = visual_cov[:,before]
    l = cholesky(visual_cov[np.ix_(before,before)]+noise,lower=True)
    y = d["old"][before]+d["old_noise"]
    mean = .40+mm(old,cho_solve((l,True),y-.40))
    cov = visual_cov-mm(old,cho_solve((l,True),old.T))
    np.testing.assert_allclose(cov,cov.T,atol=1e-11)
    return mean,cov


def make_stream(d,rep):
    ids = d["support_tapes"][rep]
    time = np.arange(len(ids))[:,None]
    post = time>=d["onset"]
    old = d["old"][ids]+d["stream_noise"][rep]
    patch = d["delta"][ids]*post
    outlier = (time==d["onset"])*.30*d["corruption_sign"][rep]
    values = np.stack([old+patch,old-patch,old,old+outlier],axis=1)
    assert np.array_equal(values[:,0][~post],values[:,2][~post])
    assert np.array_equal(values[:,1][~post],values[:,2][~post])
    assert np.count_nonzero(values[:,3]!=values[:,2])==N_TASK
    return ids,values.reshape(len(ids),-1)


def infer(old,query,residual,ms,mq,ns=READOUTS, keep=False):
    """Exact finite mixture. Prefix Cholesky factors only use observations so far."""
    size, cases = residual.shape
    mask = np.arange(size)[None,:]>=np.arange(size+1)[:,None]
    cov = old[None,:,:]+ms[None,:,:]*mask[:,:,None]*mask[:,None,:]
    root = np.linalg.cholesky(cov)
    white = np.stack([solve_triangular(L,residual,lower=True) for L in root])
    log_ell = np.cumsum(-.5*white**2-np.log(root.diagonal(axis1=1,axis2=2))[:,:,None],axis=1)
    log_h = np.log(HAZARD)
    log_survive = np.log1p(-HAZARD)
    answer = {}
    for n in ns:
        h = np.r_[np.arange(n),size]
        prior = np.r_[log_h+np.arange(n)*log_survive,n*log_survive]
        p = softmax(log_ell[h,n-1]+prior[:,None],axis=0)
        np.testing.assert_allclose(p.sum(0),1,atol=1e-12)
        pred = np.empty((n+1,len(query),cases))
        for j,i in enumerate(h):
            beta = solve_triangular(root[i,:n,:n].T,white[i,:n],lower=False)
            kc = query[:,:n] + mq[:,:n]*mask[i,:n]
            pred[j]=mm(kc,beta)
        avg = np.einsum("ijk,ik->jk",pred,p)
        answer[int(n)] = (1-p[-1],avg,pred if keep else None,p if keep else None)
    return answer


def case_scores(d,tape,mean,cov,ids,values,base,scale,*,independent=False,secondary=False,keep=False):
    test = d["test"]
    K,Q = base
    const = 0. if independent else .10
    change = scale**2*(K[np.ix_(ids,ids)]+const)
    cross = scale**2*(Q[np.ix_(test,ids)]+const)
    cs = cov[np.ix_(ids,ids)] + NOISE**2*np.eye(len(ids))
    cq = cov[np.ix_(test,ids)]
    errors = values-np.tile(mean[ids],(1,len(ARMS)))
    outputs = infer(cs,cq,errors,change,cross,keep=secondary or keep)
    m = mean[test]
    y = d["old"][test]
    patch = d["delta"][test]
    energy = np.mean(patch**2,axis=0)
    states = np.stack([entry[0].reshape(4,N_TASK) for entry in outputs.values()])
    rows,raw = [],{}
    for n,(p,avg,hypoths,scores) in outputs.items():
        if keep:
            raw[f"posterior_n{n}"]=p
            raw[f"prediction_n{n}"]=avg+np.tile(m,(1,4))
        predictions = {"blind":m[:,None,:]+avg.reshape(len(test),4,N_TASK)}
        if secondary:
            onset = np.where(d["onset"]<n,d["onset"],n)
            using = np.empty((len(test),4,N_TASK))
            for j in range(N_TASK):
                chosen = onset[j]
                using[:,0,j]=hypoths[chosen,:,j]
                using[:,1,j]=hypoths[chosen,:,j+N_TASK]
                using[:,2,j]=hypoths[-1,:,j+2*N_TASK]
                using[:,3,j]=hypoths[-1,:,j+3*N_TASK]
            predictions["oracle_onset"]=m[:,None,:]+using
            predictions["always_adjust"]=m[:,None,:]+hypoths[0].reshape(len(test),4,N_TASK)
            predictions["frozen_old"]=np.broadcast_to(m[:,None,:],(len(test),4,N_TASK))
        for label,z in predictions.items():
            signed = (z[:,0]-z[:,1])*.5
            change_error = np.square(signed-patch)
            even_error = np.square((z[:,0]+z[:,1])*.5-y)
            direct = (np.square(z[:,0]-y-patch)+np.square(z[:,1]-y+patch))*.5
            np.testing.assert_allclose(direct,change_error+even_error,atol=1e-12)
            mean_error = change_error.mean(0)/energy
            total = (change_error+even_error).mean(0)/energy
            null = np.mean((z[:,2]-y)**2,axis=0)/energy
            outlier = np.mean((z[:,3]-y)**2,axis=0)/energy
            for j in range(N_TASK):
                k = n-d["onset"][j]
                if k not in BUDGETS:
                    continue
                if k==0 and label in ("blind","always_adjust","frozen_old","oracle_onset"):
                    assert abs(mean_error[j]-1)<1e-12
                    np.testing.assert_allclose(states[np.flatnonzero(READOUTS==n)[0],:,j],
                                               states[np.flatnonzero(READOUTS==n)[0],2,j],atol=1e-12)
                other = (XY[test,0]<=9) if d["side"][j] else (XY[test,0]>9)
                q = states[:,:,j]
                rows.append((tape,j,d["side"][j],d["onset"][j],n,k,label,
                             mean_error[j],total[j],null[j],outlier[j],
                             change_error[~other,j].mean()/np.square(patch[~other,j]).mean(),
                             change_error[other,j].mean()/energy[j],
                             *q[np.flatnonzero(READOUTS==n)[0]],*q.ravel()))
    return rows,raw


def plant():
    t = 19
    cases = np.zeros((t,3))
    cases[8:,1] = .5
    cases[:,2] = cases[:,1]
    cases[14:,2] = -4.
    old = .05**2*np.eye(t)
    identity = np.full((t,t),.15**2)
    test = np.zeros((2,t))
    delta = np.full((2,t),.15**2)
    ans = infer(old,test,cases,identity,delta,ns=[8,13,19],keep=True)
    assert ans[13][0][1]>.999 and ans[13][0][0]<.25
    assert np.array_equal(ans[13][0][1:2],ans[13][0][2:3])
    assert ans[13][3][:13,1].argmax()==8
    assert np.all(ans[8][1]==0)
    return {"known_change_p":float(ans[13][0][1]),"null_p":float(ans[13][0][0]),
            "prefix_future_isolation_exact":True,"known_onset_idx":8}


CORE = ["tape","task","side","onset","n","budget","readout","change","total","null","outlier",
        "changed_half","other_half",*(f"p_{s}" for s in ARMS)]
TRACE = [f"p_{n}_{a}" for n in READOUTS for a in ARMS]


def run_cohort(repo,folder,design,cohort,seeds,stage,selection):
    vision=exact_inputs("s1")[0].mean(1).astype(float)
    vv, *_=rbf(vision,vision,vision)
    old_mean,old_cov=old_posterior(design,.18**2*vv+.08**2)
    rows = []
    for seed in seeds:
        variants = kernels(load_banks(repo,cohort,seed),vision)
        for role,name in variants:
            levels = SCALES if selection is None else (selection[role,name],)
            for sd,tape in product(levels,range(8)):
                ids,y = make_stream(design,tape)
                controls = stage=="confirmation" and name=="with_band"
                save = stage=="confirmation" and name=="with_band" and role=="trained" and tape==0 and seed==seeds[0]
                result,raw = case_scores(design,tape,old_mean,old_cov,ids,y,variants[role,name],sd,
                                         independent=role=="diagonal",secondary=controls,keep=save)
                rows.extend((seed,role,name,sd,*r) for r in result)
                if save:
                    np.savez_compressed(folder/f"{cohort}_examples.npz",**raw)
        print(stage,cohort,seed,"complete",flush=True)
    table=pd.DataFrame(rows,columns=["seed","role","method","scale",*CORE,*TRACE])
    assert np.isfinite(table.select_dtypes(include="number")).all().all()
    assert not table.duplicated(["seed","role","method","scale","tape","task","budget","readout"]).any()
    table.to_csv(folder/f"{cohort}_{stage}.csv.gz",index=False,float_format="%.12g")
    return table


def experiment(repo,out,stage):
    out.mkdir(parents=True,exist_ok=True)
    (out/"plants.json").write_text(json.dumps(plant(),indent=2)+"\n")
    known = repo/"outputs/environment_memory/wall_goal_transfer/banks"
    ds = {}
    for layout in ("doorway","end_detour"):
        dist=np.load(known/f"{layout}_design.npz")["distance"]
        ds[layout]={p:make_design(dist,p) for p in KEYS}
        validate_splits(*ds[layout].values())
        for p,x in ds[layout].items():
            np.savez_compressed(out/f"{layout}_{p}_design.npz",**x)
    if stage == "development":
        t=run_cohort(repo,out,ds["doorway"][stage],"doorway_159",list(range(1101,1105)),stage,None)
        q=t[t.budget==8].copy()
        q["objective"]=(q.total+q.null)*.5
        pick=q.groupby(["role","method","scale"]).objective.mean().reset_index().sort_values(
            ["role","method","objective","scale"]).drop_duplicates(["role","method"])
        thresholds=[]
        for r in pick.itertuples():
            z=q[(q.role==r.role)&(q.method==r.method)&(q.scale==r.scale)]
            maxima=z[[f"p_{n}_none" for n in READOUTS]].max(1)
            thresholds.append(np.quantile(maxima,.9,method="higher"))
        pick["threshold"]=thresholds
        pick.to_csv(out/"locked_selection.csv",index=False)
    else:
        t = pd.read_csv(out/"locked_selection.csv")
        selection={(r.role,r.method):r.scale for r in t.itertuples()}
        for cohort,start in zip(DESIGNS,(1105,1001,1001),strict=True):
            run_cohort(repo,out,ds[cohort.rsplit("_",1)[0]][stage],cohort,list(range(start,start+8)),
                       stage,selection)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repository",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("stage",choices=tuple(KEYS))
    a=p.parse_args()
    experiment(a.repository,a.out,a.stage)
