"""Cross-world replay of compass relabeling, at fixed pixels and relative turn queries."""
import csv
import hashlib
import os
from pathlib import Path
import numpy as np
import torch
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
from project7_retention.analysis.causal_geometry import prnn_functions

K=Path.home()/'symm/results/project7/robust_20261124/K/check/K3'
J=Path('/mnt/data/manasvenkatasairavulapalli/symm/scratch/p7_x0/orig/runs_l40s/j3_comp/compartment')
OUT=Path('compass_transfer')
def bank(mode,key):
    d=np.load(K/f'tables_{mode}.npz')
    s,o,nxt,r=(d[k].astype(int) for k in ('states','obs','nxt','room'))
    ids=np.flatnonzero(r<2); end=np.repeat(ids,4)
    rng=np.random.default_rng(key)
    pred={int(p):[(i,a) for a in range(4) for i in np.flatnonzero((nxt[a]==p)&(r==r[p]))] for p in ids}
    state=end.copy();path=[];acts=[]
    for _ in range(16):
        prev=[];act=[]
        for i in state:
            opts=pred[i];w=np.array([[.15,.15,.6,.1][a] for _,a in opts])
            v,a=opts[rng.choice(len(opts),p=w/w.sum())];prev.append(v);act.append(a)
        prev,act=np.array(prev),np.array(act)
        assert np.array_equal(nxt[act,prev],state)
        path.append(prev);acts.append(act);state=prev
    path=np.array(path[::-1]+[end]);acts=np.array(acts[::-1]+[np.ones_like(end)])
    eye=np.eye(4,dtype=np.float32)
    obs=torch.tensor(o[path].astype('f')/255)
    action=lambda states,speed,off:torch.tensor(np.concatenate([speed[...,None],eye[(s[states,2]+off)%4]],-1).astype('f'))
    inputs=[torch.cat([obs,action(path,acts==2,off)],-1) for off in (0,2)]
    qs=[];truth=[]
    for a in (1,0):
        dest=nxt[a,end];truth.append(o[dest].astype('f')/255)
        qs.append(torch.cat([torch.zeros(len(end),147),action(dest,np.zeros_like(end),0)],-1))
    assert not torch.equal(qs[0][:,147:],qs[1][:,147:])
    assert np.array_equal((s[nxt[0,end],2]+2)%4,s[nxt[1,end],2])
    return inputs,qs,np.array(truth).reshape(2,len(ids),4,147),s[ids],r[ids],path,acts

def score(net,bank):
    xs,qs,truth,xyz,room,path,acts=bank
    step,read=prnn_functions(net)
    hs=[];preds=[]
    for i,x in enumerate(xs):
        h=torch.zeros(len(x[0]),500)
        for v in x:h=step(v,h)
        hs.append(h.reshape(len(xyz),4,500).numpy())
        preds.append(torch.stack([read(step(q,h)) for q in qs]).reshape(2,len(xyz),4,147).numpy())
        # Independent native API from complete history, including both forecast queries.
        seq=x[:,:3].transpose(0,1);native=net._forward_main_trajectory(seq[:,:,:147],seq[:,:,147:],state=torch.zeros(3,500))
        assert torch.allclose(native[:,-1],h[:3],atol=6e-5)
        for j,q in enumerate(qs):
            act=torch.cat([seq[:,-1:,147:],q[:3,None,147:].repeat(1,net.k,1)],1)
            native_y=net._rollout_from_anchors(native[:,-1:],act,torch.tensor([0]))
            assert torch.allclose(native_y[:,1,0],torch.tensor(preds[-1][j].reshape(-1,147)[:3]),atol=2e-5)
    return dict(states=np.array(hs).reshape(2,len(xyz),2,2,500).mean(3),pred=np.array(preds),truth=truth,xyz=xyz,room=room)

if __name__=='__main__':
    import sys
    group=sys.argv[1];key=int(sys.argv[2]) if len(sys.argv)>2 else 20261125319
    out=Path(str(OUT)+'_'+str(key));out.mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.set_grad_enabled(False)
    banks={m:bank(m,key) for m in ('translation','rotation')}
    files=[]
    if group=='horizons':
        for k in (5,13,20):
            fs=sorted((Path('../horizon_rooms_20261125/runs')/f'k{k}').glob('*/seed_*/ckpt_80000.pt'))
            assert len(fs)==6
            files.extend((f'k{k}',int(f.parent.name[5:]),80000,f) for f in fs)
    elif group=='m7':
        for r in csv.DictReader(open('m7_door_width.csv')):
            if r['door_lag']=='door_gt50' and int(r['hidden'])==500:
                files.append(('m7w'+str(int(float(r['room_weight']))),int(r['seed']),80000,Path(r['checkpoint'])))
    else:
        for seed in range(20,28):
            for epoch in (0,80000):
                files.append((group,seed,epoch,J/group/f'seed_{seed}'/f'ckpt_{epoch}.pt'))
    for group,seed,epoch,f in files:
        if group.startswith('k'):
            from project7_retention.analysis import retention_l4 as r4
            world,_=r4.heldout_world('rooms_translation')
            net,_,_,_=r4.model_and_inputs(str(f),world)
            net.eval()
        elif group.startswith('m7'):
            from project7_retention.analysis.symmetry_part1 import load_network
            net,_=load_network(f.parent,epoch)
        else:
            ck=torch.load(f,map_location='cpu',weights_only=False);net=model_from_checkpoint(ck,torch.device('cpu'))
        for mode,b in banks.items():
            result=score(net,b)
            np.savez_compressed(out/f'{group}_{seed}_{epoch}_{mode}.npz',**result,sha=hashlib.sha256(f.read_bytes()).hexdigest())
