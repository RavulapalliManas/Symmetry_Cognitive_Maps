"""Readout and geometry controls for the observed-modality intervention."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import rankdata, spearmanr
import torch

from checkpoint_diffusion import diffusion, known_answers
from correspondence_replication import fixed_fit
from correspondence_score import audit_primal, model_features, twin_measures, transfer
from goal_transfer_checkpoint import PARAMS, bank, exact_inputs, features, reservoir_matrices
from sensory_train import ARMS, MODALITIES, SEEDS, STAGES, WIDTH, SensoryPredictor, correspondence, observations, sensors

KEYS=(155701811,155701837,155701851,155701877,155701901)
FIRST={"visual":"visual_next","aligned":"aligned_view","conflict":"conflict_view"}


def design(world, earlier):
    ids,xy,mirror,_=correspondence(world)
    excluded=set()
    for root in ("scores","replication"):
        prior=np.load(earlier/root/f"{world}_design.npz")
        np.testing.assert_array_equal(prior["ids"],ids)
        excluded.update(map(tuple,prior["pairs"]))
    rng=np.random.default_rng(155683227+int(world[1]))
    d=cdist(xy,xy,"sqeuclidean")
    bump=np.exp(-d/(2*2.8**2))
    proposed=np.column_stack(np.where(np.triu(d>=16,1)))
    pairs=[]
    y=[]
    for i,j in proposed[rng.permutation(len(proposed))]:
        if (i,j) in excluded:
            continue
        w=rng.uniform(.35,.65)
        f=w*bump[i]+(1-w)*bump[j]
        if np.corrcoef(f,f[mirror])[0,1] <=.70:
            pairs.append((i,j))
            y.append(f)
            if len(y)==48:
                break
    assert len(y)==48
    splits,cuts=[],[]
    for _ in range(2):
        folds=np.array_split(rng.permutation(len(xy)),5)
        for i in range(len(folds)):
            c,d=folds[i],folds[(i+1)%5]
            b=np.concatenate([folds[j] for j in range(5) if j not in (i,(i+1)%5)])
            parts=np.concatenate([b,c,d])
            np.testing.assert_array_equal(np.sort(parts),np.arange(len(xy)))
            splits.append(parts)
            cuts.append([len(b),len(b)+len(c)])
        for block in (1,2):
            cells=np.concatenate([np.split(s,c)[block] for s,c in zip(splits[-5:],cuts[-5:],strict=True)])
            np.testing.assert_array_equal(np.sort(cells),np.arange(len(xy)))
    return dict(ids=ids,xy=xy,mirror=mirror,splits=np.array(splits),cuts=np.array(cuts),
                goal=np.array(y).T,pairs=np.array(pairs))


def weights(seed):
    rec,u,_=reservoir_matrices(WIDTH,seed)
    rng=np.random.default_rng(10_000+seed)
    extra = torch.from_numpy(rng.standard_normal((WIDTH,4),dtype=np.float32)/np.sqrt(np.float32(152)))
    return rec,torch.cat([u,extra],axis=1)*np.sqrt(np.float32(152/156))


def run_reservoir(factors,banks,recipe,roles):
    rec,u=factors
    rho,leak,scale=recipe
    return [np.mean([features(*p,WIDTH,weights=(rho*rec,u,leak,scale),mode="reservoir")
                      for p in banks[i]],axis=0) for i in roles]


def tuned(bundles,spec):
    dev=[]
    for seed in (1978,1979):
        factor=weights(seed)
        for p in PARAMS:
            b,c=run_reservoir(factor,bundles,p,(1,2))
            output=fixed_fit((b,c,c),spec)
            sq,cross,null=output["loss"][:,:,:24].mean(axis=(0,2))
            dev.append(dict(draw=seed,recipe=p,source_cal_dev=float(sq-2*cross+null)))
    chosen=min(PARAMS,key=lambda key:np.mean([a["source_cal_dev"] for a in dev if a["recipe"]==key]))
    return chosen,dev


def inspect_geometry(state,spec,stratum,tag):
    out=[]
    ids,xy,mirror=spec["ids"],spec["xy"],spec["mirror"]
    usable_a={}
    for bank_index,raw in enumerate((state[0],state[-1])):
        diff,n,largest=diffusion(raw,12)
        for name,representation in (("native",raw),("diffusion12",diff)):
            meta=dict(**tag,bank=bank_index,method=name,
                      components=1 if name=="native" else n,
                      largest=len(raw) if name=="native" else largest)
            if representation is None:
                out.append(dict(**meta,phase=-1))
                continue
            dis=pdist(representation)
            if not bank_index:
                usable_a[name]=dis
            reliability=(float(spearmanr(usable_a[name],dis).statistic)
                         if bank_index and name in usable_a else np.nan)
            for phase in range(1,ids.shape[1]):
                d=cdist(representation[ids[:,0]],representation[ids[:,phase]])
                choice=(rankdata(d,axis=1)-1)/(len(d)-1)
                rows=np.arange(len(choice))
                exact=choice[rows,rows]
                m=twin_measures(representation,ids,xy,mirror,phase)
                df=dict(**meta,phase=phase,rank_all=exact.mean(),rank_plume=exact[stratum].mean(),
                        rank_background=exact[~stratum].mean(),bank_reliability=reliability,**m)
                out.append(df)
    return out


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out=args.out
    out.mkdir(exist_ok=True)
    world=args.world
    plants=known_answers()
    assert plants["12"]["passes"]
    (out/f"{world}_known_answers.json").write_text(json.dumps(plants,indent=2))
    spec=design(world,args.prior)
    views,_=exact_inputs(world)
    sensor=sensors(world)
    archived=np.load(args.checkpoints/f"{world}_sensor_maps.npz")
    for k in MODALITIES:
        np.testing.assert_array_equal(sensor[k],archived[k])
    keys=[[key+10_000*int(world[1])+997*j for j in range(n)]
          for key,n in zip(KEYS,(1,4,4,4,1),strict=True)]
    assert len(set(sum(keys,[])))==14
    base=[[bank(views,k) for k in group] for group in keys]
    bundles={kind:[[(observations(x,pos,data),pos) for x,pos in subset] for subset in base]
             for kind,data in sensor.items()}
    np.savez_compressed(out/f"{world}_design.npz",**spec,keys=sum(keys,[]))
    rules={}
    for k in MODALITIES:
        recipe,dev=tuned(bundles[k],spec)
        rules[k]={"selected":recipe,"development":dev}
    (out/f"{world}_reservoir_tuning.json").write_text(json.dumps(rules,indent=2))
    geom,train,check=[],[],[]
    stratum=sensor["aligned"][spec["ids"][:,0]].sum(1)>0
    one={**spec,"cuts":spec["cuts"][0]}
    source=np.random.default_rng(155823).normal(size=(len(stratum),5))
    planted=np.empty((len(stratum)*spec["ids"].shape[1],5))
    planted[spec["ids"]]=source[:,None,:]
    check_plant=inspect_geometry([planted,None,None,None,planted],spec,stratum,dict(arm="plant"))
    assert all(r["rank_all"]==0. and r["rank_plume"]==0. and r["rank_background"]==0.
               for r in check_plant if r["method"]=="native")
    bad=planted.copy()
    bad[spec["ids"][:,1::2]]=source[spec["mirror"],None,:]
    check_sham=inspect_geometry([bad,None,None,None,bad],spec,stratum,dict(arm="plant"))
    assert all(r["rank_plume"]>.15 for r in check_sham if r["phase"]%2 and r["method"]=="native")


    def keep(state, name, step, seed):
        p=fixed_fit(state[1:4],spec)
        assert np.isfinite(p["pred"]).all()
        np.savez_compressed(out/f"{world}_{seed}_{name}_{step}.npz",arrays=state,**p)
        if step in (0,1000):
            check.append(audit_primal(state,one,p))
            geom.extend(inspect_geometry(state,spec,stratum,
                dict(world=world,arm=name,seed=seed,step=step)))
        return p

    for seed in SEEDS:
        observations_by_arm={}
        inits={}
        for arm in ARMS:
            record=json.loads((args.checkpoints/f"{world}_{seed}_{arm}.json").read_text())
            train.extend(dict(world=world,seed=seed,arm=arm,**r) for r in record["log"])
            observations_by_arm[arm] = [(r["base_path"],r["observed_path"]) for r in record["log"]]
            inits[arm]=record["init"]
        assert len(set(inits.values()))==1
        assert len({tuple(x[0] for x in seq) for seq in observations_by_arm.values()})==1
        for mode in MODALITIES:
            m=[tuple(x[1] for x in observations_by_arm[a]) for a in ARMS if ARMS[a][0]==mode]
            assert len(set(m))==1
        if (out/f"{world}_{seed}_1000_transfer.csv").exists():
            raise RuntimeError("Existing scores. Use a fresh output directory for an independent rebuild")
        baseline={}
        factor=weights(seed+1000)
        for mode in MODALITIES:
            r=run_reservoir(factor,bundles[mode],rules[mode]["selected"],range(5))
            baseline["reservoir_"+mode]=keep(r,"reservoir_"+mode,1000,seed)
            ch=torch.load(args.checkpoints/f"{world}_{seed}_{FIRST[mode]}_0.pt",
                          weights_only=True,map_location="cpu")
            model=SensoryPredictor().eval()
            model.load_state_dict(ch["model"])
            m=[np.mean([model_features(model,p) for p in sub],axis=0) for sub in bundles[mode]]
            baseline["init_"+mode]=keep(m,"init_"+mode,0,seed)
        for step in STAGES:
            items=baseline.copy()
            for arm,(mode,_,_) in ARMS.items():
                if step==0:
                    items[arm]=items["init_"+mode]
                    continue
                ch=torch.load(args.checkpoints/f"{world}_{seed}_{arm}_{step}.pt",
                              weights_only=True,map_location="cpu")
                assert ch["init"]==inits[arm]
                model=SensoryPredictor().eval()
                model.load_state_dict(ch["model"])
                x=[np.mean([model_features(model,p) for p in sub],axis=0) for sub in bundles[mode]]
                items[arm]=keep(x,arm,step,seed)
            rows=transfer(world,seed,step,spec,items,pooled=True)
            pd.DataFrame(rows).to_csv(out/f"{world}_{seed}_{step}_transfer.csv",index=False)
        print(world,seed,"complete",flush=True)
    for mode in MODALITIES:
        state=[np.mean([features(*p,156,mode="input") for p in sub],axis=0) for sub in bundles[mode]]
        inp={"input_"+mode:fixed_fit(state[1:4],spec)}
        g=inspect_geometry(state,spec,stratum,dict(world=world,arm="input_"+mode,seed=-1,step=0))
        geom.extend(g)
        pd.DataFrame(transfer(world,-1,0,spec,inp,pooled=True)).to_csv(
            out/f"{world}_input_{mode}.csv",index=False)
    pd.DataFrame(geom).to_csv(out/f"{world}_geometry.csv",index=False)
    pd.DataFrame(train).to_csv(out/f"{world}_training.csv",index=False)
    (out/f"{world}_audit.json").write_text(json.dumps(dict(
        primal_rebuilt=len(check),largest_discrepancy=max(check),
        seed_order=list(SEEDS),keys=sum(keys,[])),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("world")
    p.add_argument("prior",type=Path)
    p.add_argument("checkpoints",type=Path)
    p.add_argument("out",type=Path)
    run(p.parse_args())
