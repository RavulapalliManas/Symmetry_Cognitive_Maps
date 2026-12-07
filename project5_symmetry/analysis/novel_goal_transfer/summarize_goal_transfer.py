"""Score the predeclared goal- and seed-held-out predictions for ledger section 146."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main(root):
    paths = [root / name for name in ("trained.csv","medium.csv","wide.csv") if (root/name).exists()]
    data = pd.concat([pd.read_csv(path) for path in paths],ignore_index=True)
    assert not data.duplicated(["world","model","seed","step","goal","family","recipe"]).any()
    assert np.isfinite(data[["alignment","sham_alignment","nmse"]]).all().all()
    sample = data.loc[data.model=="trained"].copy()
    sample["split"] = np.where(sample.goal<20,"development","test")
    keys = ["world","seed","goal","family","split"]
    start = sample[sample.step==5000].set_index(keys).sort_index()
    end = sample[sample.step==80000].set_index(keys).sort_index()
    assert start.index.equals(end.index)
    joined = pd.DataFrame({
        "base_alignment": start.alignment,
        "gain": end.alignment-start.alignment,
        "sham_gain": end.sham_alignment-start.sham_alignment,
        "improvement": start.nmse-end.nmse,
        "start_nmse": start.nmse, "end_nmse": end.nmse,
    }).reset_index()
    goal_ids = ["world","goal","family"]
    predeclared = ["rbf","input","delay8","reservoir2000"]
    for model in predeclared:
        rows = data[data.model==model].groupby(goal_ids).alignment.mean().rename(model)
        if rows.empty:
            continue
        joined = joined.merge(rows.reset_index(),on=goal_ids,how="left",validate="many_to_one")
        assert np.isfinite(joined[model]).all()
    within = []
    fresh = joined[joined["split"]=="test"]
    for (w,s,f),rows in fresh.groupby(["world","seed","family"]):
        assert len(rows)==30
        within.append(dict(world=w,seed=int(s),family=f,
                           rho=float(spearmanr(rows.gain,rows.improvement).statistic),
                           sham_rho=float(spearmanr(rows.sham_gain,rows.improvement).statistic),
                           median_improvement=float(rows.improvement.median()),
                           mean_early=float(rows.start_nmse.mean()),
                           mean_late=float(rows.end_nmse.mean())))
    within = pd.DataFrame(within)
    within.to_csv(root/"within_lineage.csv",index=False)
    result = {"input_files":[p.name for p in paths]}
    core = within[within.world.isin(["s2","s4"])]
    result["within_lineage"] = {
        f:{"n":len(t),"rho_median":float(t.rho.median()),"positive":int((t.rho>0).sum()),
           "sham_median":float(t.sham_rho.median()),"beats_sham":int((t.rho>t.sham_rho).sum()),
           "median_improvement":float(t.median_improvement.median())}
        for f,t in core.groupby("family")
    }
    if all(c in joined for c in predeclared):
        frame=joined[joined.world.isin(["s2","s4"])].copy()
        frame["quarter_arena"] = (frame.world=="s4").astype(float)
        frame["copy_goal"] = (frame.family=="copy_specific").astype(float)
        base = predeclared + ["quarter_arena","copy_goal","base_alignment"]
        predictions = []
        for seed in sorted(frame.seed.unique()):
            fit=frame[(frame.seed!=seed)&(frame["split"]=="development")]
            test=frame[(frame.seed==seed)&(frame["split"]=="test")].copy()
            for label,cols in (("baseline",base),("geometry",base+["gain"]),("sham",base+["sham_gain"])):
                m=make_pipeline(StandardScaler(),Ridge(alpha=1))
                m.fit(fit[cols],fit.improvement)
                test[label]=m.predict(test[cols])
            predictions.append(test)
        predicted=pd.concat(predictions,ignore_index=True)
        predicted.to_csv(root/"held_out_predictions.csv",index=False)
        rmse=[]
        for (w,s), part in predicted.groupby(["world","seed"]):
            row={"world":w,"seed":int(s)}
            for label in ("baseline","geometry","sham"):
                row[label]=float(np.sqrt(np.mean((part.improvement-part[label])**2)))
            rmse.append(row)
        table=pd.DataFrame(rmse)
        table.to_csv(root/"held_out_rmse.csv",index=False)
        gain=table.baseline-table.geometry
        sham=table.baseline-table.sham
        result["held_out_prediction"]={"lineages":len(table),"seed_blocks":int(table.seed.nunique()),
             "median_baseline_rmse":float(table.baseline.median()),
             "median_geometry_rmse":float(table.geometry.median()),
             "median_sham_rmse":float(table.sham.median()),
             "median_gain":float(gain.median()),"benefiting":int((gain>0).sum()),
             "median_sham_gain":float(sham.median()),"above_sham":int((gain>sham).sum()),
             "by_family":{name:{
                 label:float(np.sqrt(np.mean((tt.improvement-tt[label])**2)))
                 for label in ("baseline","geometry","sham")
             } for name,tt in predicted.groupby("family")}}
    eval_rows=data[(data.goal>=20)&(~data.model.str.endswith("_dev"))]
    endpoints=eval_rows[(eval_rows.model!="trained")|eval_rows.step.isin([5000,80000])].copy()
    endpoints["label"]=np.where(endpoints.model=="trained",endpoints.model+"_"+endpoints.step.astype(str),endpoints.model)
    # Each observed seed contributes a mean over its 30 predeclared goals.
    model_comparison=(endpoints.groupby(["world","label","seed","family"]).nmse.mean()
                                     .groupby(["world","label","family"]).agg(["median","count"]).reset_index())
    model_comparison.to_csv(root/"model_comparison.csv",index=False)
    result["comparator"]=model_comparison.to_dict(orient="records")
    (root/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="comparator"},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
