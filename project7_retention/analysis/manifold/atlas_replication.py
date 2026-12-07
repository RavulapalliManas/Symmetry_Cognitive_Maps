"""Score the frozen six-checkpoint archive replication, retaining infeasible interventions as failures."""
import sys
from pathlib import Path
import numpy as np
from atlas_summary import movement,write

paths,charts,resets,out=map(Path,sys.argv[1:])
xyz=np.load(paths)["xyz"]
rows=[]
for file in sorted(charts.glob("*.npz")):
    row=movement(file,xyz)[-1]
    data=np.load(resets/file.name)
    invalid=int(data["invalid"].sum()) if "invalid" in data else 0
    r=dict(infeasible_pose_walks=invalid,reset=np.nan,chord=np.nan,sham=np.nan)
    if invalid==0:
        hits=(data["normalized_distance"].argmin(-1)==2).mean(1)
        r.update(reset=hits[4],chord=hits[3],sham=hits[5:].mean())
    example=np.load(file)
    a,b,n=example["charts"][-1]
    scale=np.median(np.linalg.norm(b-a,axis=-1))
    to_room=np.minimum(np.linalg.norm(n-a,axis=-1),np.linalg.norm(n-b,axis=-1))
    row["posthoc_neutral_collisions"]=int((to_room<.01*scale).sum())
    if invalid:
        weight=data["infeasible_weight"][data["invalid"]]
        row["invalid_within_float_tolerance"]=int((np.minimum(abs(weight),abs(weight-1))<1e-6).sum())
    else:
        row["invalid_within_float_tolerance"]=0
    row.update(r)
    row["shape_pass"]=row["rank2"]>=.85 and row["rank2"]-row["rank1"]>=.15
    row["report_pass"]=.4<=row["naive_readout"]<=.6
    row["reset_pass"]=bool(not invalid and r["reset"]>=.9 and r["reset"]>=.3+max(r["chord"],r["sham"]))
    row["joint_pass"]=row["shape_pass"] and row["report_pass"] and row["reset_pass"]
    rows.append(row)
assert len(rows)==6
write(out,rows)
