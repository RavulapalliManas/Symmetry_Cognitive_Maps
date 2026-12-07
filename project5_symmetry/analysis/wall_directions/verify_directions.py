"""Separate primal fits, numerical gain roots and independently keyed test cells."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from recount_common_methods import METHODS, predictions
from recount_transfer import S, U, partitions, predict


def verify(banks, results, checkpoints):
    names=("fresh_centers","fresh_mixtures","original_fields")
    table=pd.read_csv(results/"scores.csv").query("cohort=='fresh' and comparison=='main'")
    table=table.set_index(["set","seed","role","method","fold","goal"]).sort_index()
    meta=json.loads((banks/"reservoir.json").read_text())
    gates=[]
    largest=0.
    rows=0
    seeds=list(range(1101,1113))
    prior=set()
    for seed in seeds:
        for a in ("open","transparent"):
            f=checkpoints/f"doorway_{a}_{seed}.json"
            m=json.loads(f.read_text())["snapshots"]
            assert [s["step"] for s in m]==[0,50,150,600]
        m=[json.loads((checkpoints/f"doorway_{a}_{seed}.json").read_text()) for a in ("open","transparent")]
        p=json.loads((checkpoints/f"parent_{seed}.json").read_text())["snapshots"][0]["weights"]
        assert p not in prior
        prior.add(p)
        for a,b in zip(m[0]["snapshots"],m[1]["snapshots"],strict=True):
            assert a["action_hash"]==b["action_hash"] and a["initial"]==b["initial"]==p
    for name in names:
        d=dict(np.load(banks/f"{name}.npz"))
        truth=d["wall"]
        delta=[]
        for k,l in zip(d["open_field"][U,24:].T,truth[U,24:].T,strict=True):
            q,_=np.linalg.qr(np.column_stack([np.ones(len(U)),k]))
            delta.append(l-q@(q.T@l))
        delta=np.array(delta).T
        v=truth[S,24:].var(0)
        parts=list(partitions(d["folds"]))
        for k in (1,2):
            for j in (0,5):
                assert np.array_equal(np.sort(np.concatenate([x[k] for x in parts[j:j+5]])),S)
        recipes=[]
        for recipe in range(6):
            dev=[]
            for seed in (4098,4099):
                bc=np.load(banks/f"development_{seed}_{recipe}.npy")
                _, dev_cost=predict([None,*bc],truth,parts,development=True)
                dev.append(dev_cost)
            recipes.append(np.mean(dev))
        choose=int(np.argmin(recipes))
        assert choose==meta["selected"][name]
        for seed in seeds:
            features=dict(trained=np.load(banks/f"transparent_{seed}.npy"),
                          reservoir=np.load(banks/f"reservoir_{seed}_{choose}.npy"))
            fits={}
            off=np.array([truth[tr,24:].mean(0) for tr,_,_ in parts])
            y=np.concatenate([truth[ca,24:]-mu for (_,ca,_),mu in zip(parts,off,strict=True)])
            mass=np.concatenate([np.full(len(ca),1/(10*len(ca))) for _,ca,_ in parts])
            for (role,f),method in product(features.items(),METHODS):
                cal,preds=predictions(f,truth,parts,method)
                u=np.concatenate([z-mu for z,mu in zip(cal,off,strict=True)])
                def loss(u):
                    return lambda gain: float(np.sum(mass*((y-gain*u)**2/v).mean(1)))
                fits[role,method]=(loss(u),preds)
            q=max(loss(1.) for loss,_ in fits.values())
            valid=q<=.70 and q<=min(loss(0.) for loss,_ in fits.values())
            assert valid
            held=[]
            for key,(loss,pred) in fits.items():
                gain=brentq(lambda a:loss(a)-q-1e-13,0,1,xtol=1e-14)
                measured=off[:,None,:]+gain*(pred-off[:,None,:])
                err=(measured-truth[None,:,24:])**2/v
                for i,(_,_,te) in enumerate(parts):
                    val=np.stack([err[i,te].mean(0),err[i,U].mean(0),
                        (measured[i,U]*delta).sum(0)/(delta**2).sum(0)])
                    ref=table.loc[(name,seed,*key,i)].sort_index()[["source","nmse","coef"]].to_numpy().T
                    np.testing.assert_allclose(val,ref,rtol=0,atol=5e-9)
                    largest=max(largest,float(np.max(np.abs(val-ref))))
                    rows+=val.shape[1]
                held.append(np.mean([e[te].mean() for e,(_,_,te) in zip(err,parts,strict=True)]))
            gates.append(dict(set=name,seed=seed,max_source=max(held),gap=max(held)-min(held),
                              passes=bool(max(held)<=.75 and max(held)-min(held)<=.08)))
    assert rows==len(table)
    assert all(x["passes"] for x in gates)
    return dict(rows=rows,max_abs_error=largest,gates=gates,new_parent_hashes=len(prior),
                independent_pca_eigendecomposition=True,dev_reservoir_recipes_verified=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("banks",type=Path);p.add_argument("results",type=Path);p.add_argument("checkpoints",type=Path)
    a=p.parse_args()
    r=verify(a.banks,a.results,a.checkpoints)
    (a.results/"verification.json").write_text(json.dumps(r,indent=2))
    print(r["rows"],"goal-fold rows, maximum error",r["max_abs_error"])
