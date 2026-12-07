"""Summarize the registered replay endpoints at the independent seed level."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd


def stats(root):
    e=pd.read_csv(root/"scores/episodes.csv")
    wake=pd.read_csv(root/"scores/wake.csv")
    e=e.query("seed>0").copy()
    e["bad_input"]=(~e.anchors)
    e["bad_path"]=e.anchors&((e.jumps>0)|(e.illegal>0)|(~e.inside))
    e["stalls_undamaged"]=e.anchors&(~e.bad_path)&e.stasis
    assert (e.safe.astype(int)+e.bad_input+e.bad_path+e.stalls_undamaged).eq(1).all()
    f=e.groupby(["seed","topology","horizon","mode","decoder"])[
        ["safe","good_cross","exactly_stationary","stasis","bad_input","bad_path","stalls_undamaged",
         "across","crossing_valid","n_cross","illegal","jumps","unit_steps","displace"]].mean().reset_index()
    f.to_csv(root/"scores/seed_rates.csv",index=False)
    decoder=wake.query("bank=='near' and world=='doorway'").groupby(
        ["topology","horizon","decoder"])[["exact","within_one","maze_valid"]].median()
    decoded=(decoder.exact.gt(.60)&decoder.within_one.gt(.85)&decoder.maze_valid.ge(.25)).rename("passes")
    g=decoder.join(decoded).reset_index()
    g.to_csv(root/"scores/decoder_gates.csv",index=False)
    s=f.query("topology=='doorway' and mode=='zero' and decoder=='prototype'")
    cmp=s.pivot(index="seed",columns="horizon",values=["safe","good_cross"])
    v=(cmp.safe[5]-cmp.safe[1]).to_numpy()
    null=np.array(list(product((-1,1),repeat=len(v))))
    p=float(np.mean(null@v>=v.sum()-1e-12))
    train=[]
    for file in sorted((root/"checkpoints").glob("*.json")):
        a=json.loads(file.read_text())
        for row in a["metadata"]:
            for k,m in enumerate(row["horizon_mse"],1):
                train.append(dict(seed=a["seed"],topology=a["topology"],horizon=a["horizon"],
                                  checkpoint=row["step"],step=k,mse=m))
    train=pd.DataFrame(train)
    train.to_csv(root/"scores/training_mse.csv",index=False)
    fractions=e.query("mode=='zero' and horizon==5 and decoder=='prototype'").groupby(
        ["seed","topology"])[["across","crossing_valid"]].mean()
    pair=fractions.across.unstack("topology")
    rate_valid=fractions.crossing_valid.unstack("topology")
    nontrivial=(pair.min(axis=1)>=.03).all()
    fewer_illegal=nontrivial and ((1-rate_valid.doorway/pair.doorway)<
                                  (1-rate_valid.open/pair.open)).sum()>=10
    gate=bool(g[g.decoder.eq("prototype")].passes.all())
    summary=dict(prototype_med_gates=g.to_dict("records"),
          zero_drive_5_minus_1=float(np.median(v)),zero_drive_positive_pairs=int((v>0).sum()),
          exact_p=p,n_seed=len(v), strict_five_mobile=float(cmp.safe[5].median()),
          strict_five_cross=float(cmp.good_cross[5].median()),
          primary=bool(gate and fewer_illegal and v.mean()>0 and np.median(v)>=.05 and (v>0).sum()>=10 and p<=.05 and
                     cmp.safe[5].median()>=.10 and cmp.good_cross[5].median()>=.03),
          hard_decoder_gate=gate, cross_condition_pass=bool(fewer_illegal),episodes_total=e.shape[0])
    (root/"scores/summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


def summarize_secondary(root):
    validation=pd.read_csv(root/"repair/sequence_validation.csv")
    wake=validation.groupby(["topology","horizon"])[
        ["topology_auc","movement_auc","order","median_true_passage","median_true_blocked"]
    ].median().reset_index()
    sequences=pd.read_csv(root/"repair/sequence_evidence.csv")
    soft=sequences.query("horizon==5 and mode=='zero'").groupby(
        ["seed","topology"]).wall_evidence.mean().unstack("topology")
    effect=soft.doorway-soft.open
    expectation=pd.read_csv(root/"expectation/expectations.csv").query("step>=2")
    means=expectation.groupby(["topology","horizon","seed"]).mean(numeric_only=True)
    wall=means.projection_wall.unstack("topology")
    shift=(wall.doorway-wall.open).unstack("horizon")
    record=dict(soft_wake=wake.to_dict("records"),
                soft_zero_h5=soft.median().to_dict(),
                soft_relative_h5=float(effect.median()),
                soft_relative_positive=int(effect.gt(0).sum()),
                conditional_mean_h5=means.loc[("doorway",5)].median().to_dict(),
                conditional_geometry_shift=shift.median().to_dict(),
                geometry_positive=shift.gt(0).sum().to_dict())
    (root/"scores/decision_record.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    root=a.parse_args().root
    stats(root)
    if (root/"repair/sequence_evidence.csv").is_file():
        summarize_secondary(root)
