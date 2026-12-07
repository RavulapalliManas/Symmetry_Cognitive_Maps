"""Summarize Section 147 using the frozen Section 146 goals and predictor folds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KEY=["world","seed","goal","family"]
METRICS=["physical_far_a","physical_far_c","half_turn_far_a",
         "physical_neighbor_recall_a","embedding_agreement"]


def median_or_none(x):
    valid=x.dropna()
    return float(valid.median()) if len(valid) else None


def geometry_results(root):
    g=pd.read_csv(root/"geometry.csv")
    assert len(g)==78*4 and not g.duplicated(["world","model","seed","step","k"]).any()
    primary=g[g.k==12]
    info={}
    for k,t in g.groupby("k"):
        stat={}
        for w,rows in t.groupby("world"):
            run=rows[rows.model=="trained"]
            begin=run[run.step==5000].set_index("seed").sort_index()
            end=run[run.step==80000].set_index("seed").sort_index()
            stat[w]={}
            for metric in METRICS:
                d=(end[metric]-begin[metric]).dropna()
                stat[w][metric]={"early":float(begin[metric].median()),
                    "late":float(end[metric].median()),
                    "median_paired_gain":float(d.median()),"positive":int((d>0).sum()),"n":len(d)}
            stat[w]["reservoir_far"]=median_or_none(rows[rows.model=="reservoir2000"].physical_far_a)
            stat[w]["input_far"]=median_or_none(rows[rows.model=="input"].physical_far_a)
        info[str(k)]=stat
    return info,int(((primary.components_a==1)&(primary.components_c==1)).sum())


def transfer_results(root,old):
    modes=pd.read_csv(root/"goal_modes.csv")
    assert not modes.duplicated(KEY+["step"]).any()
    errors=pd.read_csv(old/"trained.csv")
    errors=errors[errors.model=="trained"].merge(modes,on=KEY+["step","model"],
                                                 validate="one_to_one",how="inner")
    a=errors[errors.step==5000].set_index(KEY)
    b=errors[errors.step==80000].set_index(KEY)
    a,b=a.align(b,axis=0,join="inner")
    x=pd.DataFrame({"improvement":a.nmse-b.nmse,"base_alignment":a.alignment,
                    **{k:b[k]-a[k] for k in ("diffusion","pca","shuffle")}}).reset_index()
    rs=[]
    for key,rows in x[x.goal>=20].groupby(["world","seed","family"]):
        assert len(rows)==30
        rs.append(dict(zip(KEY[:2]+["family"],key)) |
                  {k:float(spearmanr(rows[k],rows.improvement).statistic)
                   for k in ("diffusion","pca","shuffle")})
    rs=pd.DataFrame(rs)
    rs.to_csv(root/"goal_rank.csv",index=False)
    core=rs[rs.world.isin(["s2","s4"])]
    rank_summary={fam:{k:{"median":float(r[k].median()),"positive":int((r[k]>0).sum()),"n":len(r)}
                               for k in ("diffusion","pca","shuffle")}
                  for fam,r in core.groupby("family")}
    x=x[x.world.isin(["s2","s4"])].copy()
    x["quarter_arena"]=(x.world=="s4").astype(float)
    x["copy_goal"]=(x.family=="copy_specific").astype(float)
    reservoirs=pd.read_csv(old/"medium.csv")
    for model in ("rbf","input","delay8","reservoir2000"):
        source=reservoirs if model=="reservoir2000" else pd.read_csv(old/"trained.csv")
        vals=source[source.model==model].groupby(["world","goal","family"]).alignment.mean()
        x=x.merge(vals.rename(model).reset_index(),validate="many_to_one",on=["world","goal","family"])
    predictors=["rbf","input","delay8","reservoir2000","quarter_arena","copy_goal","base_alignment"]
    pred=[]
    for seed in sorted(x.seed.unique()):
        fit=x[(x.goal<20)&(x.seed!=seed)]
        test=x[(x.goal>=20)&(x.seed==seed)].copy()
        for model,uses in [("baseline",predictors),*( (tag,predictors+[tag]) for tag in ("diffusion","pca","shuffle"))]:
            reg=make_pipeline(StandardScaler(),Ridge(alpha=1))
            reg.fit(fit[uses],fit.improvement)
            test[f"pred_{model}"]=reg.predict(test[uses])
        pred.append(test)
    pred=pd.concat(pred,ignore_index=True)
    pred.to_csv(root/"held_out_predictions.csv",index=False)
    rmse=[]
    for (w,seed),r in pred.groupby(["world","seed"]):
        rmse.append({"world":w,"seed":int(seed),
                     **{k:float(np.sqrt(np.mean((r["pred_"+k]-r.improvement)**2)))
                        for k in ("baseline","diffusion","pca","shuffle")}})
    rmse=pd.DataFrame(rmse)
    rmse.to_csv(root/"held_out_rmse.csv",index=False)
    metrics={k:{"median_rmse":float(rmse[k].median()),"median_gain":float((rmse.baseline-rmse[k]).median()),
                 "improved":int((rmse[k]<rmse.baseline).sum()),"n":len(rmse)}
             for k in ("baseline","diffusion","pca","shuffle")}
    return rank_summary,metrics


def main(root,old):
    known=json.loads((root/"known_answers.json").read_text())
    gs,count=geometry_results(root)
    rs,ps=transfer_results(root,old)
    result={"known_answers":{k:v["passes"] for k,v in known.items()},
            "connected_both_at_12":count,"geometry":gs,"rank":rs,"held_out_models":ps}
    (root/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"known_answers":result["known_answers"],"connected_both_at_12":count,
                      "primary":gs["12"],"rank":rs,"held_out_models":ps},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("goal_transfer_results",type=Path)
    a=p.parse_args()
    main(a.output,a.goal_transfer_results)
