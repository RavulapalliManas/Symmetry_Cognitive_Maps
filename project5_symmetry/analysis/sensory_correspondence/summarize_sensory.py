"""Reconstruct all fixed seed-level summaries and source-fit gates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sensory_train import ARMS, MODALITIES, SEEDS, STAGES, WORLDS
from summarize_correspondence import paired

CONTRASTS=(
    ("predict_vs_init","visual_next","init_visual"),
    ("predict_vs_reservoir","visual_next","reservoir_visual"),
    ("predict_vs_reconstruct","visual_next","visual_now"),
    ("aligned_cue_input","aligned_view","visual_next"),
    ("conflict_cue_input","conflict_view","visual_next"),
    ("congruence_joint","aligned_joint","conflict_joint"),
    ("congruence_visual_loss","aligned_view","conflict_view"),
    ("aligned_loss_weight","aligned_joint","aligned_view"),
    ("conflict_loss_weight","conflict_joint","conflict_view"),
    ("aligned_temporal","aligned_joint","aligned_now"),
    ("aligned_vs_init","aligned_joint","init_aligned"),
    ("aligned_vs_reservoir","aligned_joint","reservoir_aligned"),
    ("conflict_vs_init","conflict_joint","init_conflict"),
    ("conflict_vs_reservoir","conflict_joint","reservoir_conflict"),
)


def combine(root):
    files=sorted(root.glob("*_*_*_transfer.csv"))
    assert len(files)==len(WORLDS)*len(SEEDS)*len(STAGES)
    out=[]
    for path in files:
        d=pd.read_csv(path)
        w=d.world.iloc[0]
        assert len(d)==(len(ARMS)+2*len(MODALITIES))*480*(int(w[1])-1)
        assert not d.duplicated(["arm","phase","repeat","goal"]).any()
        assert np.isfinite(d[["shape","target_raw","source_raw"]]).all().all()
        out.append(d)
    return pd.concat(out,ignore_index=True)


def contrast(table,pair,arm,ctrl):
    r={}
    for metric,sign in (("shape",1),("target",-1),("target_raw",-1)):
        z=table[metric]
        v=z[arm].notna()&z[ctrl].notna()
        if v.all() and len(z)==8:
            r[metric]=paired(z[arm]*sign,z[ctrl]*sign)
        else:
            r[metric]={"n":int(v.sum()),"median":float((sign*(z[arm]-z[ctrl]))[v].median()) if v.any() else None}
    valid=(table["case_count"][[arm,ctrl]].min(axis=1)==240)
    s=table["source"][[arm,ctrl]]
    d=(s[arm]-s[ctrl]).abs()
    include=d.notna()
    row=dict(contrast=pair,arm=arm,control=ctrl,blocks=int(valid.sum()),
             min_cases=int(table["case_count"][[arm,ctrl]].min().min()),
             mean_gap=float(d[include].mean()) if include.any() else None,
             max_gap=float(d[include].max()) if include.any() else None,
             worst_loss=float(s.max().max()) if include.any() else None)
    passed=bool(valid.all() and len(valid)==8 and include.all() and d.mean()<=.08 and
                d.max()<=.12 and s.max().max()<=.75)
    row["passed"]=passed
    r["source_gate"]=row
    r["effect_gate"]=bool(passed and r["shape"]["median"]>=.05 and r["shape"]["positive"]>=7 and
                          r["target"]["median"]>0)
    return r


def results(transfer,out):
    d=transfer[transfer["eval"]].copy()
    d["odd"]=d.phase.mod(2).eq(1)
    measures=["shape","source_shape","source_raw","target_raw","source","target",
              "mirror_shape","gain","cal_target","mean_null"]
    means=d.groupby(["world","step","seed","arm","odd"])[measures].mean()
    n=(d[d.eligible].drop_duplicates(["world","step","seed","arm","odd","goal","repeat"])
       .groupby(["world","step","seed","arm","odd"]).size())
    means["case_count"]=n.reindex(means.index,fill_value=0)
    means.to_csv(out/"endpoints.csv")
    gates={}
    short=[]
    for world in WORLDS:
        gates[world]={}
        for step in STAGES:
            g=means.xs((world,step,True),level=("world","step","odd")).unstack("arm")
            r={}
            for pair,arm,ctrl in CONTRASTS:
                r[pair]=contrast(g,pair,arm,ctrl)
                short.append(dict(world=world,step=step,**r[pair]["source_gate"]))
            shape=g["shape"]
            advantage_joint=shape.aligned_joint-shape.conflict_joint
            advantage_view=shape.aligned_view-shape.conflict_view
            r["factorial_shape"]=paired(advantage_joint,advantage_view)
            r["factorial_source_gates"]=r["congruence_joint"]["source_gate"]["passed"] and r[
                "congruence_visual_loss"]["source_gate"]["passed"]
            if world=="s4":
                even=means.xs((world,step,False),level=("world","step","odd")).unstack("arm")["shape"]
                r["even_joint_shape"]=paired(even.aligned_joint,even.conflict_joint)
            gates[world][str(step)]=r
    (out/"effects.json").write_text(json.dumps(gates,indent=2,allow_nan=False))
    pd.DataFrame(short).to_csv(out/"source_gates.csv",index=False)
    med=means.groupby(level=["world","step","arm","odd"]).median()
    print(med.xs((1000,True),level=("step","odd"))[
        ["source","target","shape","source_raw","target_raw","case_count"]].round(4).to_string())
    print("Scored case rows",len(transfer))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    results(combine(a.root),a.root)
