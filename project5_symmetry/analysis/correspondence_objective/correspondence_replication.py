"""Section 152: fresh-lineage transfer with balanced source folds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import torch

from correspondence_score import audit_primal, geometry, model_features, plants, transfer
from correspondence_train import ARMS, Predictor, STAGES, WIDTH, WORLDS, correspondence
from goal_transfer_checkpoint import bank, exact_inputs, features, fit_from_grams, reservoir_matrices
from pca_copy import PENALTIES

KEYS=(152701811,152701837,152701851,152701877,152701901)
SEEDS=tuple(range(961,969))


def design(world, previous):
    ids, xy, mirror, _ = correspondence(world)
    if not np.array_equal(previous["ids"],ids):
        raise AssertionError("Canonical index differs from section 151")
    excluded=set(map(tuple,previous["pairs"]))
    rng=np.random.default_rng(152683227+int(world[1]))
    d=cdist(xy,xy,"sqeuclidean")
    templates=np.exp(-d/(2*2.8**2))
    offered=np.column_stack(np.where(np.triu(d>=16,1)))
    goals,pairs=[],[]
    for i,j in offered[rng.permutation(len(offered))]:
        if (i,j) in excluded:
            continue
        w=rng.uniform(.35,.65)
        y=w*templates[i]+(1-w)*templates[j]
        if np.corrcoef(y,y[mirror])[0,1] <= .70:
            goals.append(y)
            pairs.append((i,j))
            if len(goals)==48:
                break
    assert len(goals)==48
    # Equal fold sizes need a remainder policy (81 or 162 positions).
    # Split into nearly equal folds rather than remove positions.
    partitions=[np.array_split(rng.permutation(len(ids)),5) for _ in range(2)]
    splits,cuts=[],[]
    for part in partitions:
        for i in range(5):
            val,test=part[i],part[(i+1)%5]
            fit=np.concatenate([part[j] for j in range(5) if j not in (i,(i+1)%5)])
            splits.append(np.concatenate([fit,val,test]))
            cuts.append([len(fit),len(fit)+len(val)])
        for section in (1,2):
            seen=np.concatenate([np.split(s,c)[section] for s,c in zip(splits[-5:],cuts[-5:])])
            np.testing.assert_array_equal(np.sort(seen),np.arange(len(ids)))
    return dict(ids=ids, xy=xy, mirror=mirror, goal=np.array(goals).T, pairs=np.array(pairs),
                cuts=np.array(cuts),splits=np.array(splits))


def fixed_fit(features_bcd, spec):
    b,c,d=features_bcd
    cut, splits, ids, y=[spec[name] for name in ("cuts","splits","ids","goal")]
    vari=y.var(0)
    proposals=[]
    for split,cuts in zip(splits,cut,strict=True):
        fit,val,_=np.split(split,cuts)
        xb=b[ids[fit,0]]
        pred=np.concatenate([c[ids[val,0]],d[ids.ravel()]])
        gram,cross=xb@xb.T,pred@xb.T
        candidate=np.stack([fit_from_grams(gram,cross,y[fit],rel=r) for r in PENALTIES])
        loss=((candidate[:,:len(val),:24]-y[val,:24])**2 / vari[None,None,:24]).mean(axis=(1,2))
        proposals.append((candidate,len(val),loss))
    choice=int(np.mean([p[2] for p in proposals],axis=0).argmin())
    values,results=[],[]
    for (candidate,count,_), split,cuts in zip(proposals,splits,cut,strict=True):
        fit,val,_=np.split(split,cuts)
        p=candidate[choice]
        values.append(p[count:].reshape((*ids.shape,-1)))
        mu=y[fit].mean(0)
        u,v=p[:count]-mu,y[val]-mu
        results.append(np.stack([(u**2).mean(0),(u*v).mean(0),(v**2).mean(0)])/vari)
    return dict(pred=np.array(values),loss=np.array(results),
                penalty=np.full((len(splits),y.shape[1]),choice,dtype=int))


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=True)
    checks=plants()
    assert checks["diffusion"]["12"]["passes"]
    (args.out/"plants.json").write_text(json.dumps(checks,indent=2))
    train_rows, geom_rows, goal_rows, audits = [],[],[],[]
    recipes=json.loads((args.previous/"audit.json").read_text())["reservoir_tuning"]
    for world in WORLDS:
        views,_=exact_inputs(world)
        spec=design(world,np.load(args.previous/f"{world}_design.npz"))
        keys=[[key+10_000*int(world[1])+997*j for j in range(4)][:length]
              for key,length in zip(KEYS,(1,4,4,4,1),strict=True)]
        assert len(set(sum(keys,[])))==14
        bundles=[[bank(views,k) for k in bundle] for bundle in keys]
        np.savez_compressed(args.out/f"{world}_design.npz",**spec,keys=sum(keys,[]))
        rho,leak,scale=next(row["selected"] for row in recipes if row["world"]==world)
        for seed in SEEDS:
            tapes=[]
            for arm in ARMS:
                meta=json.loads((args.checkpoints/f"{world}_{seed}_{arm}.json").read_text())
                tapes.append([(x["input_tape"],x["step"]) for x in meta["history"]])
                train_rows.extend(dict(world=world,seed=seed,arm=arm,**r) for r in meta["history"])
            assert tapes[0]==tapes[1]==tapes[2]
            r,u,_=reservoir_matrices(WIDTH,seed+1000)
            weights=(rho*r,u,leak,scale)
            state=[np.mean([features(*bank,WIDTH,weights=weights,mode="reservoir")
                            for bank in bundle],axis=0) for bundle in bundles]
            res=fixed_fit(state[1:4],spec)
            one={**spec,"cuts":spec["cuts"][0]}
            audits.append(audit_primal(state,one,res))
            g,gp=geometry(world,seed,"reservoir",1000,state[0],state[4],spec)
            geom_rows.extend(g); goal_rows.extend(gp)
            np.savez_compressed(args.out/f"{world}_{seed}_reservoir.npz",arrays=state,**res)
            for step in STAGES:
                models={"reservoir":res}
                for arm in ARMS:
                    ch=torch.load(args.checkpoints/f"{world}_{seed}_{arm}_{step}.pt",
                                  weights_only=True,map_location="cpu")
                    if arm=="sensory":
                        initial=ch["initial"]
                    assert ch["initial"]==initial
                    model=Predictor()
                    model.load_state_dict(ch["model"])
                    state=[np.mean([model_features(model,b) for b in bundle],axis=0)
                           for bundle in bundles]
                    raw=fixed_fit(state[1:4],spec)
                    models[arm]=raw
                    if step==0 and arm!="sensory":
                        np.testing.assert_array_equal(raw["pred"],models["sensory"]["pred"])
                    if step==1000:
                        audits.append(audit_primal(state,one,raw))
                        g,gp=geometry(world,seed,arm,step,state[0],state[4],spec)
                        geom_rows.extend(g); goal_rows.extend(gp)
                    np.savez_compressed(args.out/f"{world}_{seed}_{step}_{arm}.npz",arrays=state,**raw)
                # The transfer scorer accepts near-equal fold sizes, then pools source-only loss.
                rows=transfer(world,seed,step,spec,models,pooled=True)
                pd.DataFrame(rows).to_csv(args.out/f"{world}_{seed}_{step}_transfer.csv",index=False)
            print(world,seed,"complete",flush=True)
    pd.DataFrame(train_rows).to_csv(args.out/"training.csv",index=False)
    pd.DataFrame(geom_rows).to_csv(args.out/"geometry.csv",index=False)
    pd.DataFrame(goal_rows).to_csv(args.out/"goal_geometry.csv",index=False)
    (args.out/"audit.json").write_text(json.dumps({
        "primal_svd_rebuilds":len(audits),"largest_prediction_error":max(audits)},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoints",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("out",type=Path)
    run(p.parse_args())
