"""Test autonomous endpoints for stationarity, convergence and linear stability."""
import csv
from pathlib import Path
import numpy as np
import torch
import rh
from project7_retention.analysis.symmetry_part1 import load_network

def analyze(row,epoch):
    core,_=load_network(Path(row['checkpoint']).parent,epoch)
    core=core.double()
    step,_=rh.fns(core)
    def update(h):return step(torch.zeros(len(h),152,dtype=h.dtype),h)
    file=Path('feedback')/f"{row['run']}_{epoch}.npz"
    with np.load(file) as d:end=torch.tensor(d['endpoints'],dtype=torch.float64)
    rows=[];terminal=[]
    for room in (0,1):
        h=end[room,[0,73,201]]
        with torch.no_grad():
            init=h.clone()
            for _ in range(512):h=update(h)
        terminal.append(h.detach())
        for j,v in enumerate(h):
            f=lambda a:update(a[None])[0]
            resid=(f(v)-v).norm().item()
            rad=float('nan')
            if resid<1e-7:
                J=torch.autograd.functional.jacobian(f,v,vectorize=True)
                rad=np.abs(np.linalg.eigvals(J.detach().numpy())).max()
            rows.append(dict(seed=row['seed'],epoch=epoch,room=room,sample=j,drift=(v-init[j]).norm().item(),
                             residual=resid,radius=rad,within_to_first=(v-h[0]).norm().item()))
    for row in rows:
        j=row["sample"];row["matched_twin_distance"]=(terminal[0][j]-terminal[1][j]).norm().item()
    return rows

if __name__=='__main__':
    torch.set_num_threads(1);rows=[]
    with open('m7_door_width.csv') as f:
        for r in csv.DictReader(f):
            if r['door_lag']=='door_gt50' and int(r['hidden'])==500 and float(r['room_weight'])==1:
                rows.extend(analyze(r,80000))
    with open('feedback_stability.csv','w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
