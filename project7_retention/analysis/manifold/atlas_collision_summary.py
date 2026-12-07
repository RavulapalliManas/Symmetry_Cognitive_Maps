"""Tabulate every collision and both suffix replays from the matched trajectory files."""
import csv
from pathlib import Path
import sys

import numpy as np

source,out=map(Path,sys.argv[1:])
rows=[]
counts=[]
for f in sorted(source.glob("*.npz")):
    data=np.load(f)
    seed=int(f.stem.split("_")[-1][1:])
    for name in ("dist","new_dist"):
        dist=data[name]
        norm=np.median(dist[-1,2])
        number=int((dist[-1,:2].min(0)<.01*norm).sum())
        counts.append(dict(seed=seed,bank="original" if name=="dist" else "fresh",
                           n_walks=dist.shape[-1],collisions=number))
    for vals in data["events"]:
        row=dict(zip(str(data["schema"]).split(),vals.tolist()))
        row["seed"]=seed
        rows.append(row)
assert len(rows)==30 and len(counts)==12
for suffix,table in (("events",rows),("counts",counts)):
    with (out/f"pose_atlas_collision_{suffix}.csv").open("w") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
