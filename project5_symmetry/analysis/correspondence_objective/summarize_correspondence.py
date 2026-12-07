"""Seed-level source gates, objective contrasts, and held-out geometric prediction."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from correspondence_score import GEOMETRY


def design_counts(out, repeats):
    expected={"s4":4,"s2":2}
    files=list(out.glob("*_*_*_transfer.csv"))
    assert len(files)==48, len(files)
    rows=[]
    for f in files:
        d=pd.read_csv(f)
        assert len(d)==4*48*repeats*(expected[d.world.iloc[0]]-1)
        assert not d.duplicated(["arm","phase","repeat","goal"]).any()
        duplicates=d.groupby(["phase","repeat","goal"]).eligible.nunique()
        assert duplicates.max()==1
        rows.append(d)
    full=pd.concat(rows,ignore_index=True)
    return full


def paired(f, s):
    a,b=f.to_numpy(),s.to_numpy()
    assert np.isfinite(a).all() and np.isfinite(b).all() and len(a)==8
    d=a-b
    perm=np.array(list(product([1,-1],repeat=len(d))))
    p=(perm@d>=d.sum()-1e-12).mean()
    return {"median":float(np.median(d)),"mean":float(np.mean(d)),
            "range": [float(d.min()),float(d.max())],"positive": int((d>0).sum()),
            "deltas":d.tolist(),"p_one_sided":float(p)}


def source_gates(transfer, min_cases):
    raw=transfer[transfer["eval"]]
    counts=raw[(raw.arm=="shared") & raw.eligible].drop_duplicates(
        ["world","seed","step","repeat","goal"]
    ).groupby(["world","step","seed"]).size()
    source=raw[raw.eligible].groupby(["world","step","seed","arm"]).source.mean().unstack()
    rows=[]
    for (world,step), g in source.groupby(level=[0,1]):
        c=counts.loc[(world,step)]
        for control in ("reflected","sensory","reservoir"):
            delta=(g[control]-g.shared).abs()
            candidate=dict(world=world,step=int(step),control=control,seed_count=int(len(g)),
                           min_cases=int(c.min()),mean_gap=float(delta.mean()),
                           max_gap=float(delta.max()),worst_mean_loss=float(g[[control,"shared"]].max().max()))
            candidate["passed"]=bool(candidate["seed_count"]==8 and candidate["min_cases"]>=min_cases and
                                    candidate["mean_gap"]<=.08 and candidate["max_gap"]<=.12 and
                                    candidate["worst_mean_loss"]<=.75)
            rows.append(candidate)
    return pd.DataFrame(rows)


def effects(all_rows,gates):
    final=all_rows[(all_rows.step==1000) & all_rows["eval"]].copy()
    final["odd"]=final.phase%2==1
    subset=final[final.odd & final.eligible]
    cols=["target","target_raw","source","source_raw","shape","mirror_shape","mirror_error","mean_null"]
    table=subset.groupby(["world","seed","arm"])[cols].mean()
    raw=final[final.odd].groupby(["world","seed","arm"])[["target_raw","shape","source_raw"]].mean()
    effects={}
    for world, z in table.groupby(level=0):
        wide=z.droplevel(0).unstack("arm")
        item={}
        for c in ("reflected","sensory","reservoir"):
            contrast={}
            for name, direction in (("shape",1),("target",-1),("target_raw",-1)):
                contrast[name]=paired(wide[name]["shared"]*direction,wide[name][c]*direction)
            raw_w=raw.loc[world].unstack("arm")
            contrast["unscaled_all"]=paired(-raw_w.target_raw["shared"],-raw_w.target_raw[c])
            contrast["passes_predeclared"]=bool(contrast["shape"]["positive"]>=7 and
                contrast["shape"]["median"]>=.10 and contrast["target"]["median"]>0 and
                gates[(gates.world==world)&(gates.step==1000)&(gates.control==c)].passed.iloc[0])
            item[c]=contrast
        item["reflected_specificity"]=paired(wide["mirror_shape"]["reflected"],wide["shape"]["reflected"])
        item["shared_specificity"]=paired(wide["shape"]["shared"],wide["mirror_shape"]["shared"])
        item["readout_table"]=z.groupby(level="arm")[cols].median().to_dict(orient="index")
        effects[world]=item
    return table, effects


def predict(transfer,geom,plants):
    idx=["world","seed","step","arm","phase","goal"]
    odd=transfer[(transfer.phase%2==1)&(transfer.step==1000)&transfer.eligible]
    obs=odd.groupby(idx,as_index=False)[["shape","source_shape"]].mean()
    available=[name for name in GEOMETRY if name in ["full","PCA"] or
               all(plants["twin_gates"][f"{w}_{name}"] for w in ("s2","s4"))]
    g=geom[geom.method.isin(available)&geom.phase.mod(2).eq(1)&geom.step.eq(1000)]
    p=g.pivot(index=idx,columns="method",values=["projection","source_projection","signed"])
    p.columns=[f"{a}_{b}" for a,b in p.columns]
    both=obs.merge(p.reset_index(),on=idx,how="inner")
    both=both.dropna()
    numeric=both.select_dtypes(include="number").columns.difference(idx)
    both=both.groupby([k for k in idx if k!="phase"],as_index=False)[numeric.tolist()].mean()
    both["quarter"]=both.world.eq("s4").astype(float)
    arms=pd.get_dummies(both.arm,prefix="arm",dtype=float)
    both=pd.concat([both,arms],axis=1)
    control=["quarter","source_shape",*arms.columns,
             *[f"source_projection_{n}" for n in available]]
    rows=[]
    for seed in sorted(both.seed.unique()):
        fit=both[both.seed.ne(seed)&both.goal.lt(24)]
        test=both[both.seed.eq(seed)&both.goal.ge(24)]
        for method in ("baseline",*available):
            x=control if method=="baseline" else control+["projection_"+method]
            model=make_pipeline(StandardScaler(),Ridge(alpha=1.))
            model.fit(fit[x],fit["shape"])
            values=model.predict(test[x])
            for row,v in zip(test.itertuples(),values,strict=True):
                rows.append(dict(world=row.world,seed=seed,arm=row.arm,goal=row.goal,
                                 method=method,truth=row.shape,prediction=float(v)))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--replication",action="store_true")
    args=p.parse_args()
    d=args.out
    a=design_counts(d,10 if args.replication else 4)
    gates=source_gates(a,240 if args.replication else 72)
    table, effect=effects(a,gates)
    plant=json.loads((d/"plants.json").read_text())
    pred=predict(a,pd.read_csv(d/"goal_geometry.csv"),plant)
    gates.to_csv(d/"source_gates.csv",index=False)
    table.to_csv(d/"endpoints.csv")
    pred.to_csv(d/"geom_predictions.csv",index=False)
    (d/"effects.json").write_text(json.dumps(effect,indent=2))
    print(gates.to_string(index=False))
    print(table.groupby(["world","arm"]).median().round(4).to_string())
    print("Full keyed transfer rows", len(a))


if __name__=="__main__":
    main()
