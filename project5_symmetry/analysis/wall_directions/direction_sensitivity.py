"""Check goal-location dependence and independent-target-bank spectral effects."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from direction_banks import SETS
from direction_score import BANDS, METHODS, metrics, primal, source_fit
from fresh_wall import SEEDS
from goal_transfer_checkpoint import XY
from pca_copy import PENALTIES
from wall_goal_features import OPEN, SOURCE, TARGET
from wall_goal_score import cols_center, match, readout, three_grams, wall_coefs


def shift(spec, dist):
    new=spec.copy()
    center=spec["centers"]
    new["centers"]=center-54
    np.testing.assert_array_equal(XY[center]-XY[new["centers"]],
                                  np.broadcast_to([3,0],(*center.shape,2)))
    mixing=spec["weights"]
    for key,d in (("wall",dist),("open_field",OPEN)):
        a,b=new["centers"].T
        new[key]=np.exp(-.1*d[:,a])*mixing+np.exp(-.1*d[:,b])*(1-mixing)
        np.testing.assert_allclose(new[key][TARGET],spec[key][TARGET]*np.exp(-.3),atol=2e-15)
    np.testing.assert_array_equal(new["wall"][SOURCE],new["open_field"][SOURCE])
    return new


def groups(banks, variant):
    for role, feat in banks.items():
        for method in METHODS:
            g,_=three_grams(*feat,method)
            yield role,method,readout(g,variant)


def shifted_comparison(banks, original, out):
    near=dict(np.load(banks/"fresh_mixtures.npz"))
    far=shift(near, np.load(original)["distance"])
    np.savez_compressed(out/"shifted_goals.npz",**far)
    tuned=json.loads((banks/"reservoir.json").read_text())["selected"]["fresh_mixtures"]
    rows=[]
    for seed in SEEDS:
        obs=dict(trained=np.load(banks/f"transparent_{seed}.npy"),
                 reservoir=np.load(banks/f"reservoir_{seed}_{tuned}.npy"))
        roles=[]
        for name,s in (("near",near),("far",far)):
            roles.extend((name,s,role,method,est) for role,method,est in groups(obs,s))
        _,ok,gain=match([x[-1] for x in roles])
        for (name,s,role,method,est),g in zip(roles,gain,strict=True):
            truth=s["wall"][:,24:]
            vs=truth[SOURCE].var(0)
            vt=truth[TARGET].var(0)
            d=wall_coefs(s)
            agg=[]
            for raw,_,tr,c,test in est["pool"]:
                mean=truth[SOURCE[tr]].mean(0)
                p=mean+g*(raw[est["ridge"],len(c):,24:]-mean)
                score=metrics(p[TARGET],truth[TARGET],vs,d)
                es=np.square(p[SOURCE[test]]-truth[SOURCE[test]]).mean(0)/vs
                et=np.square(p[TARGET]-truth[TARGET]).mean(0)/vt
                agg.append([es.mean(),score["nmse"].mean(),et.mean(),score["coef"].mean(),score["shape"].mean()])
            es,ns,nt,c,shape=np.mean(agg,axis=0)
            rows.append(dict(seed=seed,shift=name,role=role,method=method,calibrated=ok,
                             source=es,nmse=ns,target_normalized=nt,coef=c,shape=shape))
    pd.DataFrame(rows).to_csv(out/"shifted_scores.csv",index=False)


def bank_stability(banks,out):
    spec=dict(np.load(banks/"fresh_centers.npz"))
    tune=json.loads((banks/"reservoir.json").read_text())["selected"]["fresh_centers"]
    y=spec["wall"][:,24:]
    delta=wall_coefs(spec)
    v=y[SOURCE].var(0)
    rows, power=[],[]
    for seed in SEEDS:
        inp=dict(trained=np.load(banks/f"transparent_{seed}.npy"),
                 reservoir=np.load(banks/f"reservoir_{seed}_{tune}.npy"))
        f,g,_,ok=source_fit(inp,spec)
        assert ok
        for role,(a,b,c,d) in inp.items():
            _,_,r=np.linalg.svd(cols_center(a[SOURCE]),full_matrices=False)
            c0,d0=(cols_center(x)@r.T for x in (c,d))
            for lo,hi in (*BANDS,(12,128)):
                for reg,ids in (("source",SOURCE),("target",TARGET)):
                    cs=cols_center(c0[ids,lo:hi])
                    ds=cols_center(d0[ids,lo:hi])
                    power.append(dict(seed=seed,role=role,region=reg,pc_first=lo+1,pc_last=hi,
                                      signal=float(np.mean(cs*ds)),noise=float(.5*np.mean((cs-ds)**2))))
            fit=f[role,"full"]
            for fold,(_,_,tr,_,_) in enumerate(fit["pool"]):
                idx=SOURCE[tr]
                mean=y[idx].mean(0)
                co=(r@primal(b[idx],y[idx],PENALTIES[fit["ridge"]]))*g[role,"full"]
                for name,query in (("C",c),("D",d)):
                    Z=(query[TARGET]-b[idx].mean(0))@r.T
                    base=mean+Z@co
                    for lo,hi in ((16,40),(12,128)):
                        ablated=base-Z[:,lo:hi]@co[lo:hi]
                        e=metrics(ablated,y[TARGET],v,delta)
                        p=metrics(base,y[TARGET],v,delta)
                        rows.append(dict(seed=seed,role=role,bank=name,fold=fold,pc_first=lo+1,
                            pc_last=hi,nmse=float((e["nmse"]-p["nmse"]).mean()),
                            coef=float((e["coef"]-p["coef"]).mean())))
    pd.DataFrame(rows).to_csv(out/"independent_bank_edits.csv",index=False)
    pd.DataFrame(power).to_csv(out/"cross_bank_power.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("banks",type=Path)
    p.add_argument("original_design",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    shifted_comparison(a.banks,a.original_design,a.out)
    bank_stability(a.banks,a.out)
