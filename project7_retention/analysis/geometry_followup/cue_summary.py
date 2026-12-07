"""Reconstruct per-network revision measures from all four prior/cue combinations."""
import argparse
import csv
from pathlib import Path

import numpy as np


def summarize(z,i):
    score=z['logit'][i]   # prior, cue, path
    signed=np.stack([-score[:,0],score[:,1]],axis=1)
    switch=np.stack([signed[0,1],signed[1,0]])
    match=np.stack([signed[0,0],signed[1,1]])
    return dict(switch=(switch>0).mean(),congruent=(match>0).mean(),
                a_to_b=(switch[0]>0).mean(),b_to_a=(switch[1]>0).mean(),
                switch_margin=np.median(switch),match_margin=np.median(match),
                prior_gap=z['old_gap'][i].mean(),cue_gap=z['cue_gap'][i].mean(),
                endpoint_gap=z['congruent_gap'][i].mean())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('checkpoints',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--head-check',action='store_true')
    args=p.parse_args()
    rows=list(csv.DictReader(args.checkpoints.open()))
    rows=[r for r in rows if r['door_lag']=='door_gt50']
    if args.head_check:
        rows=[r for r in rows if float(r['room_weight'])==1]
    assert {x.stem for x in args.directory.glob('*.npz')}=={r['run'] for r in rows}
    writer=None
    with args.output.open('x') as out:
        for r in rows:
            z=np.load(args.directory/(r['run']+'.npz'))
            assert str(z['checkpoint_sha256'])==r['checkpoint_sha256'] and len(set(z['path_id']))==80
            specs=list(zip(z['schedule'],z['method'],z['site']))
            assert len(specs)==len(set(specs))==(20 if args.head_check else 40)
            for i,(schedule,method,site) in enumerate(specs):
                vals=summarize(z,i)
                if float(r['room_weight'])==0:
                    for k in ['switch','congruent','a_to_b','b_to_a','switch_margin','match_margin']:
                        vals[k]=None
                record=dict(run=r['run'],width=r['hidden'],seed=r['seed'],report=r['room_weight'],
                            schedule=schedule,method=method,site=site,**vals)
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
