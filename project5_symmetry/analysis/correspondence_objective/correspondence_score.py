"""Source-only transfer, nonlinear geometry, and independent known-answer audits."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

from checkpoint_diffusion import diffusion, known_answers
from correspondence_train import ARMS, N, Predictor, SEEDS, STAGES, WIDTH, WORLDS, correspondence
from goal_transfer_checkpoint import PARAMS, XY, bank, exact_inputs, features, reservoir_matrices
from pca_copy import PENALTIES, center, cosine_weights, gain_for_loss, pc_scores, raw_predictions, rms

GEOMETRY = ("full", "PCA", "diffusion12", "Isomap")
RESERVOIR_SEEDS = tuple(i+1000 for i in SEEDS)
KEYS = (151_701_811,151_701_837,151_701_851,151_701_877,151_701_901)


def design(world):
    ids, xy, mirror, _ = correspondence(world)
    rng = np.random.default_rng(151_683_227+int(world[1]))
    dist = cdist(xy,xy,"sqeuclidean")
    bumps = np.exp(-dist/(2*2.8**2))
    offered = np.column_stack(np.where(np.triu(dist>=16,1)))
    pairs, goals = [], []
    for i,j in offered[rng.permutation(len(offered))]:
        w = rng.uniform(.35,.65)
        y = w*bumps[i]+(1-w)*bumps[j]
        if np.corrcoef(y,y[mirror])[0,1] <= .70:
            goals.append(y)
            pairs.append((i,j))
            if len(goals) == 48:
                break
    assert len(goals) == 48 and len(set(pairs)) == 48
    cuts = (int(.65*len(ids)), int(.825*len(ids)))
    split = np.stack([rng.permutation(len(ids)) for _ in range(4)])
    return dict(ids=ids, xy=xy, mirror=mirror, cuts=cuts, splits=split,
                goal=np.array(goals).T, pairs=np.array(pairs))


def isomap(x, k=12):
    d = squareform(pdist(x))
    np.fill_diagonal(d,np.inf)
    knn = np.argsort(d,axis=1,kind="stable")[:,:k]
    rows = np.repeat(np.arange(len(x)), k)
    edges = np.full_like(d, np.inf)
    edges[rows, knn.ravel()] = np.maximum(d[rows, knn.ravel()], 1e-12)
    edges = np.minimum(edges, edges.T)
    finite = np.isfinite(edges)
    graph = csr_matrix(np.where(finite, edges, 0.))
    components, groups = connected_components(graph)
    if components > 1:
        return None,components,int(np.bincount(groups).max()),np.nan
    path = shortest_path(graph,method="D",directed=True)
    gram = -.5 * center(center(path**2),axis=1)
    ev, vec = eigh(gram)
    deficit = float(-ev[ev<0].sum()/np.abs(ev).sum())
    top = ev[-12:][::-1]
    if top[-1] <= 1e-11*top[0]:
        return None,components,len(x),deficit
    return vec[:,-12:][:,::-1]*np.sqrt(top),components,len(x),deficit


def rank(a,b):
    return float(spearmanr(a,b).statistic)


def physical_rank(x, xy):
    return rank(pdist(x),pdist(xy))


def twin_measures(x, ids, xy, mirror, phase):
    s,t = x[ids[:,0]],x[ids[:,phase]]
    d = cdist(s,t)
    row = np.arange(len(s))
    distinct = mirror != row
    ranks = (rankdata(d,axis=1)-1)/(len(s)-1)
    true = ranks[row,row][distinct].mean()
    false = ranks[row,mirror][distinct].mean()
    a,b = np.where(np.triu(cdist(xy,xy)==1,1))
    ds, dt = s[b]-s[a], t[b]-t[a]
    wrong = t[mirror[b]]-t[mirror[a]]
    return dict(true_twin_rank=float(true),mirror_twin_rank=float(false),
                twin_preference=float(false-true),within_physical=physical_rank(t,xy),
                tangent=float(cosine_weights(ds,dt,axis=1).mean()),
                tangent_mirror=float(cosine_weights(ds,wrong,axis=1).mean()),
                twin_median_gap=float(np.median(d[row,mirror]-d[row,row])))


def plants():
    rng = np.random.default_rng(852603)
    pos = (XY-9.5)/9
    x,y=pos.T
    sheet=np.c_[x,y,.45*np.sin(np.pi*x),.4*x*y,.25*y**2]
    sheet+=rng.normal(0,.012,sheet.shape)
    tile=((XY-1)//3)@np.array([6,1])
    patch=np.empty(N,dtype=int)
    for dst,src in enumerate(rng.permutation(36)):
        patch[tile==dst]=np.flatnonzero(tile==src)
    tests = {"diffusion":known_answers()}
    tests["Isomap"] = {}
    for name, p in (("sheet",sheet),("patch",sheet[patch]),("shuffle",sheet[rng.permutation(N)])):
        z,c,n,m = isomap(p)
        tests["Isomap"][name] = dict(rank=physical_rank(z,XY) if z is not None else None,
                                      components=c,largest=n,negative_mass=m)
    r=tests["Isomap"]
    tests["Isomap"]["physical_gate"] = (
        r["sheet"]["rank"] is not None and r["sheet"]["rank"] >= .65 and
        all(r[key]["rank"] is not None and r[key]["rank"] <= .30 for key in ("patch","shuffle"))
    )
    tests["twin_gates"]={}
    for world in WORLDS:
        ids,xy,mirror,_=correspondence(world)
        features0 = np.zeros((N,4))
        scaled = xy / 10.
        sheet = np.c_[scaled,.36*np.sin(np.pi*scaled)]
        features0[ids] = sheet[:,None,:]
        mis = features0.copy()
        mis[ids[:,1::2]]=sheet[mirror,None,:]
        for method in GEOMETRY:
            reducer = dict(full=lambda a:a,PCA=lambda a:pc_scores(a)[0],
                           diffusion12=lambda a:diffusion(a,12)[0],Isomap=lambda a:isomap(a)[0])[method]
            a,b = reducer(features0), reducer(mis)
            if a is None or b is None:
                tests["twin_gates"][f"{world}_{method}"]=False
                continue
            read_a=twin_measures(a,ids,xy,mirror,1)
            read_b=twin_measures(b,ids,xy,mirror,1)
            tests["twin_gates"][f"{world}_{method}"]=(
                read_a["true_twin_rank"] < .02 and read_b["mirror_twin_rank"] < .02
                and read_a["twin_preference"] > .25 and read_b["twin_preference"] < -.25)
            if method=="full":
                assert abs(read_a["tangent"]-1.) < 2e-12
                assert abs(read_b["tangent_mirror"]-1.) < 2e-12
    assert all(tests["twin_gates"][f"{w}_full"] for w in WORLDS)
    return tests


@torch.inference_mode()
def model_features(model, run_bank):
    x,pos=run_bank
    h=model.states(torch.from_numpy(x))[20:].numpy().reshape(-1,WIDTH)
    lab=pos[20:].ravel()
    counts=np.bincount(lab,minlength=N)
    out=np.zeros((N,WIDTH),dtype=np.float64)
    np.add.at(out, lab,h)
    assert counts.min()>0
    return out/counts[:,None]


def reservoir(width, seed, recipe, banks, which):
    rec,u,_=reservoir_matrices(width,seed)
    rho,leak,scale=recipe
    weights=(rec*rho,u,leak,scale)
    return [features(*banks[i],width,weights=weights,mode="reservoir") for i in which]


def fit(feat, spec, goal_slice=slice(None)):
    return raw_predictions(*feat,spec["ids"],spec["goal"][:,goal_slice],
                           spec["splits"],spec["cuts"])


def choose_recipe(banks,spec):
    dev=[]
    for recipe in PARAMS:
        for seed in (1948,1949):
            b,c=reservoir(WIDTH,seed,recipe,banks,[1,2])
            raw=fit((b,c,c),spec,slice(24))
            sq,cross,null=raw["loss"].swapaxes(0,1)
            dev.append(dict(recipe=recipe,seed=seed,error=float(np.mean(sq-2*cross+null))))
    best=min(PARAMS,key=lambda p:np.mean([r["error"] for r in dev if r["recipe"]==p]))
    return best,dev


def geometry(world, seed, arm, step, a, e, spec):
    bank_rows, goal_rows = [],[]
    ids,xy,mirror,goals = [spec[x] for x in ("ids","xy","mirror","goal")]
    z = center(goals)
    y=np.empty((N,goals.shape[1]))
    y[ids]=z[:,None,:]
    first={}
    for bi, f in enumerate((a,e)):
        pc = pc_scores(f)[0]
        embeddings = {"full":(f,1,N,np.nan),"PCA":(pc,1,N,np.nan),"Isomap":isomap(f)}
        for k in (8,12,20):
            embeddings[f"diffusion{k}"]=(*diffusion(f,k),np.nan)
        for name,(g,components,largest,neg) in embeddings.items():
            info=dict(world=world,seed=seed,arm=arm,step=step,bank=bi,method=name,
                      components=components,largest=largest,negative_mass=neg,
                      defined=g is not None)
            if g is None:
                bank_rows.append(dict(**info, phase=-1,reliability=np.nan))
                continue
            dg=pdist(g)
            if bi==0:
                first[name]=dg
            stability=rank(first[name],dg) if bi==1 and name in first else np.nan
            for phase in range(1,ids.shape[1]):
                m=twin_measures(g,ids,xy,mirror,phase)
                ss=squareform(dg)
                np.fill_diagonal(ss,np.inf)
                cols=np.argsort(ss,axis=1)[:,:12]
                copy=np.zeros(N,dtype=int)
                copy[ids]=np.arange(ids.shape[1])
                cross=(copy[cols]!=copy[:,None]).mean()
                bank_rows.append(dict(**info,phase=phase,reliability=stability,
                                      cross_neighbor_fraction=float(cross),**m))
            if bi or name not in GEOMETRY:
                continue
            f0=center(g)
            if name=="full":
                projection=((f0.T@y)**2).sum(0)/((y**2).sum(0)*(f0**2).sum())
                sg=center(g[ids[:,0]])
                src=((sg.T@z)**2).sum(0)/((z**2).sum(0)*(sg**2).sum())
            else:
                q=np.linalg.svd(f0,full_matrices=False)[0][:,:12]
                projection=((q.T@y)**2).sum(0)/(y**2).sum(0)
                qs=np.linalg.svd(center(g[ids[:,0]]),full_matrices=False)[0][:,:12]
                src=((qs.T@z)**2).sum(0)/(z**2).sum(0)
            load0=center(g[ids[:,0]]).T@z
            for phase in range(1,ids.shape[1]):
                t=center(g[ids[:,phase]])
                signed=cosine_weights(load0,t.T@z)
                wrong=cosine_weights(load0,t.T@z[mirror])
                for j in range(goals.shape[1]):
                    goal_rows.append(dict(world=world,seed=seed,arm=arm,step=step,
                        method=name,phase=phase,goal=j,projection=projection[j],
                        source_projection=src[j],signed=signed[j],mirror_signed=wrong[j]))
    return bank_rows,goal_rows


def transfer(world, seed, step, spec, models, *, pooled=False):
    goals,mirror,splits,cuts,ids = [spec[name] for name in ("goal","mirror","splits","cuts","ids")]
    losses=np.stack([v["loss"] for v in models.values()])
    if pooled:
        coef = losses[:,:,:,24:].mean(axis=(1,3))
        common_scalar = (coef[:,0]-2*coef[:,1]+coef[:,2]).max()
        common = np.full((len(splits),goals.shape[1]),common_scalar)
        eligible = (common<=.70)&(common<=coef[:,2].min())
    else:
        best=losses[:,:,0]-2*losses[:,:,1]+losses[:,:,2]
        common=best.max(0)
        eligible=(common<=.70)&(common<=losses[:,:,2].min(0))
    variance=goals.var(0)
    rows=[]
    for arm,res in models.items():
        if pooled:
            sq, cross, null = res["loss"][:,:,24:].mean(axis=(0,2))
            value = gain_for_loss(sq, cross, null, common_scalar)
            gain = np.full_like(common,value)
            if eligible.any():
                np.testing.assert_allclose(sq*value**2-2*cross*value+null,
                                           common_scalar,atol=2e-9)
        else:
            gain=gain_for_loss(*res["loss"].swapaxes(0,1),common)
            penalty=res["loss"][:,0]*gain**2-2*res["loss"][:,1]*gain+res["loss"][:,2]
            np.testing.assert_allclose(penalty[eligible],common[eligible],atol=2e-9)
        for si,split in enumerate(splits):
            tr,_,te=np.split(split,cuts[si] if pooled else cuts)
            y=goals[te]
            mirrored=goals[mirror[te]]
            raw=res["pred"][si,te]
            mean=goals[tr].mean(0)
            p=mean+gain[si]*(raw-mean)
            source=rms(p[:,0],y,variance)
            source_raw=rms(raw[:,0],y,variance)
            source_shape=cosine_weights(center(raw[:,0]),center(y))
            for ph in range(1,ids.shape[1]):
                shape=cosine_weights(center(raw[:,ph]),center(y))
                shape_mirror=cosine_weights(center(raw[:,ph]),center(mirrored))
                err=rms(p[:,ph],y,variance)
                error_raw=rms(raw[:,ph],y,variance)
                err_mirror=rms(p[:,ph],mirrored,variance)
                null=rms(mean[None],y,variance)
                for j in range(goals.shape[1]):
                    qualifies=eligible[si,j]
                    rows.append(dict(world=world,seed=seed,step=step,arm=arm,repeat=si,
                        goal=j,phase=ph,eval=j>=24,eligible=qualifies,
                        source=source[j] if qualifies else np.nan,source_raw=source_raw[j],
                        source_shape=source_shape[j],target=err[j] if qualifies else np.nan,
                        target_raw=error_raw[j],shape=shape[j],mirror_shape=shape_mirror[j],
                        mirror_error=err_mirror[j] if qualifies else np.nan,
                        gain=gain[si,j],mean_null=null[j],cal_target=common[si,j]))
    return rows


def audit_primal(arrays,spec,readout):
    ids=spec["ids"]; goal=spec["goal"][:,24]
    fit,cal,test=np.split(spec["splits"][0],spec["cuts"])
    b,c,d=arrays[1:4]
    xb=b[ids[fit,0]]
    y=goal[fit]
    t=xb-xb.mean(0)
    reg=PENALTIES[readout["penalty"][0,24]]*(t**2).sum()/len(t)
    w=solve(t.T@t+reg*np.eye(WIDTH),t.T@(y-y.mean()),assume_a="pos")
    v=(d[ids[test].ravel()]-xb.mean(0))@w+y.mean()
    expected=readout["pred"][0,test,:,24].ravel()
    np.testing.assert_allclose(expected,v,rtol=0,atol=2e-8)
    pc=pc_scores(arrays[0])[0]
    _,_,vh=np.linalg.svd(center(arrays[0]),full_matrices=False)
    np.testing.assert_allclose(pdist(pc),pdist(arrays[0]@vh[:12].T),atol=2e-9)
    return float(np.max(np.abs(expected-v)))


def score(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=True)
    inv=plants()
    (args.out/"plants.json").write_text(json.dumps(inv,indent=2))
    assert inv["diffusion"]["12"]["passes"]
    rl, gl, sl, audits, ts=[],[],[],[],[]
    for world in WORLDS:
        spec=design(world)
        views,_=exact_inputs(world)
        banks=[bank(views,k+1000*int(world[1])) for k in KEYS]
        spec["keys"]=np.array(KEYS)+1000*int(world[1])
        np.savez_compressed(args.out/f"{world}_design.npz",**spec)
        recipe,dev=choose_recipe(banks,spec)
        ts.append(dict(world=world,selected=recipe,rows=dev))
        for seed in SEEDS:
            input_checks=[]
            for arm in ARMS:
                path=args.checkpoints/f"{world}_{seed}_{arm}.json"
                meta=json.loads(path.read_text())
                input_checks.append([(x["input_tape"],x["step"]) for x in meta["history"]])
                rl.extend(dict(world=world,seed=seed,arm=arm,**r) for r in meta["history"])
            assert input_checks[0]==input_checks[1]==input_checks[2]
            res=reservoir(WIDTH,seed+1000,recipe,banks,range(5))
            res_preds=fit(res[1:4],spec)
            geom,gp=geometry(world,seed,"reservoir",1000,res[0],res[4],spec)
            gl.extend(geom); sl.extend(gp)
            audits.append(audit_primal(res,spec,res_preds))
            for step in STAGES:
                models={"reservoir":res_preds}
                for arm in ARMS:
                    model=Predictor()
                    checkpoint=torch.load(args.checkpoints/f"{world}_{seed}_{arm}_{step}.pt",
                                          weights_only=True,map_location="cpu")
                    if arm=="sensory":
                        init=checkpoint["initial"]
                    assert checkpoint["initial"]==init
                    model.load_state_dict(checkpoint["model"])
                    arrays=[model_features(model,b) for b in banks]
                    raw=fit(arrays[1:4],spec)
                    models[arm]=raw
                    # At step zero the three codes are exactly the same.
                    if step==0 and arm!="sensory":
                        np.testing.assert_array_equal(raw["pred"],models["sensory"]["pred"])
                    else:
                        geom,gp=geometry(world,seed,arm,step,arrays[0],arrays[4],spec)
                        gl.extend(geom); sl.extend(gp)
                    if step==1000:
                        audits.append(audit_primal(arrays,spec,raw))
                    np.savez_compressed(args.out/f"{world}_{seed}_{step}_{arm}.npz",
                                        arrays=np.stack(arrays),**raw)
                rows=transfer(world,seed,step,spec,models)
                pd.DataFrame(rows).to_csv(args.out/f"{world}_{seed}_{step}_transfer.csv",index=False)
            np.savez_compressed(args.out/f"{world}_{seed}_reservoir.npz",arrays=np.stack(res),**res_preds)
            print(world,seed,recipe,"complete",flush=True)
        feats=[features(*batch,152,mode="input") for batch in banks]
        raw=fit(feats[1:4],spec)
        src=transfer(world,-1,1000,spec,{"input":raw})
        pd.DataFrame(src).to_csv(args.out/f"{world}_input_transfer.csv",index=False)
    pd.DataFrame(rl).to_csv(args.out/"training.csv",index=False)
    pd.DataFrame(gl).to_csv(args.out/"geometry.csv",index=False)
    pd.DataFrame(sl).to_csv(args.out/"goal_geometry.csv",index=False)
    (args.out/"audit.json").write_text(json.dumps({
        "primal_svd_rebuilds":len(audits),"largest_prediction_error":max(audits),
        "reservoir_tuning":ts},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoints",type=Path)
    p.add_argument("out",type=Path)
    score(p.parse_args())
