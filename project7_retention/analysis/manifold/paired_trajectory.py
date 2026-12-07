"""Record paired hidden-state motion during cue withdrawal and three input schedules."""
import csv,sys
from pathlib import Path
import numpy as np
import torch
import rh
from pose_atlas import bank,inputs,REPEATS
from project7_retention.analysis.symmetry_part1 import load_network


def record(step,w,cue,s,a):
    n=s.shape[1]
    h=cue[:,None].expand(2,n,-1).reshape(2*n,-1)
    states=[h.reshape(2,n,-1)]
    for poses,actions in zip(s,a):
        x=inputs(w,poses,actions)
        assert torch.equal(x,inputs(w,w.perm[poses],actions))
        h=step(x.repeat(2,1),h)
        states.append(h.reshape(2,n,-1))
    return torch.stack(states).numpy()


def score(r,w,ref,out):
    core,_=load_network(Path(r['checkpoint']).parent,80000)
    assert rh.sha(Path(r['checkpoint']))==r['checkpoint_sha256']
    step,_=rh.fns(core)
    poses,ss,aa=bank(w)
    ix=np.arange(len(poses))*REPEATS
    s=np.vstack([np.broadcast_to(np.array([79,78,74])[:,None],(3,len(ix)*REPEATS)),ss,np.repeat(poses,REPEATS)])
    a=np.vstack([np.broadcast_to(np.array([0,2,2])[:,None],(3,len(ix)*REPEATS)),aa,np.full(len(ix)*REPEATS,3)])
    cue=torch.zeros(2,500)
    for _ in range(8):
        cue=step(inputs(w,np.array([76,w.perm[76]]),3),cue)
    fit=record(step,w,cue,s[:,ix+7],a[:,ix+7]).reshape(-1,500).astype(float)
    center=fit.mean(0)
    eig,vec=np.linalg.eigh(np.cov(fit,rowvar=False))
    basis=vec[:,-3:][:,::-1].copy()
    saved=dict(center=center,basis=basis,fit_fraction=eig[-3:][::-1]/eig.sum(),s=s[:,ix],a=a[:,ix],xyz=w.world.pose[s[:,ix]],pose=poses)
    sequence_s=s[:,ix]
    sequence_a=a[:,ix]
    for kind in ('walk','stay','turn'):
        ps=sequence_s.copy(); ac=sequence_a.copy()
        if kind!='walk':
            p=70
            for k in range(3,len(ps)):
                ps[k]=p; ac[k]=3 if kind=='stay' else 1
                p=w.nxt[ac[k,0],p]
            ps=ps[:,:1]; ac=ac[:,:1]
        h=record(step,w,cue,ps,ac)
        if kind=='walk':
            raw=np.load(ref/(r['run']+'.npz'))['squared_delta'][:len(h),ix]
            assert np.allclose(((h[:,0]-h[:,1])**2).sum(-1),raw,rtol=.001,atol=1e-7)
        # Check one actual trajectory per schedule against the independent native sequence API.
        p=np.r_[[76]*8,ps[:,0]]; act=np.r_[[3]*7+[0],ac[:,0]]
        for room,seq in enumerate([p,w.perm[p]]):
            native=core._forward_main_trajectory(torch.from_numpy(w.view[seq][None]),torch.from_numpy(w.act(seq,act==2)[None]),state=torch.zeros(1,500))
            assert np.max(abs(native[0,7:].numpy()-h[:,room,0]))<5e-5
        h=h.astype(float)
        delta=h[:,1]-h[:,0]
        gap=np.linalg.norm(delta,axis=-1)
        v=np.diff(h,axis=0)
        speed=np.linalg.norm(v,axis=-1)
        dot=(v[:,0]*v[:,1]).sum(-1)
        denom=speed[:,0]*speed[:,1]
        cos=np.divide(dot,denom,out=np.full_like(dot,np.nan),where=denom>1e-12)
        saved.update({kind+'_pc':((h-center)@basis).astype('f'),kind+'_gap':gap,kind+'_speed':speed,
                      kind+'_cos':cos,kind+'_direct':np.linalg.norm(h-h[0],axis=-1),
                      kind+'_example':h[:,:,0].astype('f')})
    np.savez_compressed(out/(r['run']+'.npz'),**saved)

if __name__=='__main__':
    index,ref,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    w=rh.W()
    with index.open() as f,torch.inference_mode():
        for r in csv.DictReader(f):
            if r['door_lag']=='door_gt50' and int(r['hidden'])==500:
                score(r,w,ref,out)
