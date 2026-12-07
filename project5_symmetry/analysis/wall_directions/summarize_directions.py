"""Recount spectral, translated-goal and matched-history results by seed."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main(results, trajectories):
    e=pd.read_csv(results/"edits.csv").query("cohort=='fresh' and set=='fresh_centers' and role=='trained'")
    by_seed=e.groupby(["seed","edit","pc_first","pc_last","sham"]).nmse.mean()
    bands=by_seed.xs(("remove_from_full",-1),level=("edit","sham"))
    band=(bands.groupby(["pc_first","pc_last"]).agg(["median",lambda z:int((z<0).sum())])
          .rename(columns={"<lambda_0>":"seeds_with_lower_error"}).reset_index())
    tail=by_seed.xs((13,128),level=("pc_first","pc_last")).groupby(["seed","edit"]).median().unstack()
    s=pd.read_csv(results/"spectral.csv").query("cohort=='fresh' and role=='trained' and set=='fresh_centers'")
    mid=(s.query("pc_first==17 or pc_first==25").groupby("seed").source_variance_share.sum())
    q=pd.read_csv(results/"shifted_scores.csv")
    source=q.groupby("seed").source.agg(["min","max"])
    z=q.query("method=='PCA'").pivot(index="seed",columns=["shift","role"],
                      values=["nmse","target_normalized","coef","shape"])
    a=z["target_normalized"].near.trained-z["target_normalized"].near.reservoir
    b=z["target_normalized"].far.trained-z["target_normalized"].far.reservoir
    z=z["coef"]
    qc=pd.read_csv(results/"independent_bank_edits.csv")
    qc=qc.query("role=='trained' and pc_first==17").groupby(["bank","seed"]).nmse.mean().unstack("bank")
    p=pd.read_csv(results/"cross_bank_power.csv").query("role=='trained'")
    power=p.pivot(index=["seed","pc_first","pc_last"],columns="region",values="signal")
    stable=(power.target/power.source).rename("ratio").groupby(["pc_first","pc_last"]).median().reset_index()
    f=pd.read_csv(trajectories/"forecasts.csv")
    immediate=f.query("mode=='teacher' and blocked and t==1").groupby(["seed","arm"]).stop_preference.mean().unstack()
    effect=immediate.transparent-immediate.open
    forecast=f.query("arm=='transparent' and t==8").groupby(["mode","blocked","seed"]).template_correct.mean()
    history=pd.read_csv(trajectories/"same_pose.csv").query("arm=='transparent'")
    h=history.groupby(["seed","t"])[["tail","full"]].mean().unstack("t")
    projection=pd.read_csv(trajectories/"fidelity.csv").groupby(["method","dimension"])[["rho","neighbor_recall"]].median()
    x=dict(bands=band.to_dict("records"),tail={k:float(v) for k,v in tail.median().items()},
           both_bands_source_variance=float(mid.median()),stable_variance=stable.to_dict("records"),
           lower_error_both_target_banks=int((qc<0).all(1).sum()),
           independent_banks_effect=qc.median().to_dict(),
           shift=dict(max_source=float(source["max"].max()),max_gap=float((source["max"]-source["min"]).max()),
                       near=float(a.median()),far=float(b.median()), strict_reversals=int(((a<0)&(b>0)).sum()),
                       near_coef=float((z.near.trained-z.near.reservoir).median()),
                       far_coef=float((z.far.trained-z.far.reservoir).median())),
           memory=dict(omitted_fraction=float((h["tail"][0]/h["full"][0]).median()),
                       one_step_fraction=float((h["full"][1]/h["full"][0]).median())),
           stop_preference_gain=float(effect.median()),stop_gain_positive=int((effect>0).sum()),
           forecast_horizon8=forecast.groupby(["mode","blocked"]).median().rename("accuracy").reset_index().to_dict("records"),
           projection=projection.reset_index().to_dict("records"))
    (results/"mechanism_summary.json").write_text(json.dumps(x,indent=2))
    print(len(band),"PC bands,",x["shift"]["strict_reversals"],"strict shift reversals.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("results",type=Path);p.add_argument("trajectories",type=Path)
    a=p.parse_args()
    main(a.results,a.trajectories)
