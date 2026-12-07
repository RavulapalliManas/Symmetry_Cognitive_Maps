"""Long-delay room cue revision. Requires RH/R2/code and the repository on PYTHONPATH."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
import rh

from project7_retention.analysis.symmetry_part1 import load_network
from project7_retention.training import bridge

CUE = 76
DOSES = (1, 2, 4, 8, 16)
LAGS = (0, 1, 4, 16, 40)


def bank(w, key, n=80):
    """First eligible event per trajectory, one trial per independent path."""
    label, silent = w.tab['label'], w.tab['silent']
    recs = []
    for lo in range(0, 16000, 500):
        states, actions = bridge.paths(w.world, 500, 200, (key,), start=lo)
        for j,(ss,aa) in enumerate(zip(states,actions)):
            canonical = np.where(label[ss]==1, w.perm[ss],ss)
            cues = np.flatnonzero((canonical[:-1]==CUE) & (np.arange(200)>=50))
            for t in cues:
                start = t
                while start>0 and label[ss[start-1]]==label[ss[t]] and w.nxt[aa[start-1],w.perm[ss[start-1]]]==w.perm[ss[start]]:
                    start -= 1
                informed = np.flatnonzero(~silent[ss[start:t]])
                if not len(informed):
                    continue
                last = start + informed[-1]
                if t-last-1 < 40 or last-start < 4:
                    continue
                s = canonical[max(start,last-15):t].copy()
                a = aa[max(start,last-15):t].copy()
                assert np.all(label[s]==0) and np.all(w.nxt[a,s]==np.r_[s[1:],CUE])
                assert np.all(w.nxt[a,w.perm[s]]==w.perm[np.r_[s[1:],CUE]])
                recs.append((lo+j, t, t-last-1,s,a))
                break
            if len(recs)==n:
                return recs
    raise RuntimeError(f'Only {len(recs)} eligible paths')


def inputs(w, s, move=False):
    return torch.from_numpy(np.concatenate([w.view[s],w.act(s,np.broadcast_to(move,np.shape(s)))],axis=-1))


def prior(w, records, core, step, seed):
    hsize=core.rnn.cell.hidden_size
    lengths=np.array([len(r[3]) for r in records])
    count=len(records)
    s=np.zeros((count,max(lengths)),int)
    a=np.zeros_like(s)
    for i,(_,_,_,ss,aa) in enumerate(records):
        s[i,:len(ss)]=ss
        a[i,:len(ss)]=aa
    init=torch.rand(count,hsize,generator=torch.Generator().manual_seed(seed+70007))*float(core.rnn.hidden_init_sigma)
    hs=[]
    for side in (0,1):
        poses=s if side==0 else w.perm[s]
        observations=torch.from_numpy(w.view[poses])
        action=torch.from_numpy(w.act(poses,a==2))
        path=core._forward_main_trajectory(observations,action,state=init)
        idx=np.arange(count)
        end=path[idx,lengths-1]
        x=torch.cat([observations[idx,lengths-1],action[idx,lengths-1]],dim=1)
        assert torch.max(torch.abs(step(x,path[idx,lengths-2])-end))<1e-5
        hs.append(end)
    return torch.stack(hs)


def measure(w, records, row, key):
    ck=Path(row['checkpoint'])
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==row['checkpoint_sha256']
    core,cfg=load_network(ck.parent,80000)
    head=torch.load(ck,map_location='cpu',weights_only=False)['room_readout']
    step,_=rh.fns(core)
    h=prior(w,records,core,step,int(row['seed']))
    n=len(records)
    def logits(state):
        z=torch.nn.functional.linear(state,head['weight'],head['bias'])
        return z[...,1]-z[...,0]
    # Order: prior A/cue A, prior A/cue B, prior B/cue A, prior B/cue B.
    state=h[:,None].expand(2,2,n,-1).reshape(4*n,-1).clone()
    poles=np.array([CUE,w.perm[CUE]])
    assert np.array_equal(w.nxt[3,poles],poles)
    quiet=w.nxt[0,poles]
    assert w.perm[quiet[0]]==quiet[1] and np.array_equal(w.view[quiet[0]],w.view[quiet[1]])
    def batch(s):
        return inputs(w,np.tile(np.repeat(s,n),2))
    cue,blind=batch(poles),batch(quiet)
    pre=logits(h).numpy()
    outputs=[]
    for dose in range(1,max(DOSES)+1):
        state=step(cue,state)
        if dose not in DOSES:
            continue
        z=state
        for lag in range(max(LAGS)+1):
            if lag:
                z=step(blind,z)
            if lag not in LAGS:
                continue
            v=z.reshape(2,2,n,-1)
            congruent=v[1,1]-v[0,0]
            size=congruent.norm(dim=-1)
            for old,new in [(0,1),(1,0)]:
                wrong=v[old,new]; target=v[new,new]; former=v[old,old]
                coordinate=((wrong-former)*(target-former)).sum(-1)/size.square().clamp_min(1e-16)
                outputs.append(dict(dose=dose,lag=lag,old=old,new=new,
                    initial_logit=pre[old],wrong_logit=logits(wrong).numpy(),
                    target_logit=logits(target).numpy(),old_logit=logits(former).numpy(),
                    separation=size.numpy(),coordinate=coordinate.numpy(),
                    distance_new=(wrong-target).norm(dim=-1).numpy(),
                    distance_old=(wrong-former).norm(dim=-1).numpy()))
    return outputs


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--key',type=int,default=2026112507)
    parser.add_argument('--width',type=int,default=500)
    args=parser.parse_args()
    torch.set_num_threads(4)
    w=rh.W()
    records=bank(w,args.key)
    with args.checkpoints.open() as f:
        rows=[r for r in csv.DictReader(f) if int(r['hidden'])==args.width and r['door_lag']=='door_gt50']
    assert len(rows)==len({r['run'] for r in rows})==10
    args.output.mkdir(exist_ok=True)
    with torch.inference_mode():
        for r in rows:
            path=args.output/(r['run']+'.npz')
            results=measure(w,records,r,args.key)
            with path.open('xb') as out:
                np.savez_compressed(out,**{k:np.array([t[k] for t in results]) for k in results[0]},
                                    path_id=[t[0] for t in records],time=[t[1] for t in records],
                                    delay=[t[2] for t in records],key=args.key,
                                    checkpoint_sha256=r['checkpoint_sha256'])
