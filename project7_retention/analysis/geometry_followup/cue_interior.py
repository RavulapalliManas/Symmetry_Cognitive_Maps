"""Held-out cue revision with a legal retreat into scored room states."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import rh
from cue_revision import bank, prior, inputs, CUE
from project7_retention.training import bridge
from project7_retention.analysis.symmetry_part1 import load_network


def bounded_change(d, contrast, method):
    """Project the old state onto the opposite-report plane inside the paired activation box."""
    delta=d.double()
    v=contrast.double()
    target=delta@v
    direction=target.sign()[:,None]*v
    lo=torch.minimum(delta,torch.zeros_like(delta))
    hi=torch.maximum(delta,torch.zeros_like(delta))
    left=torch.zeros_like(target)
    right=(delta.abs()/v.abs().clamp_min(1e-20)).max(1).values
    for _ in range(54):
        mid=(left+right)/2
        change=torch.clamp(mid[:,None]*direction,min=lo,max=hi)
        below=(change*direction).sum(1)<target.abs()
        left=torch.where(below,mid,left)
        right=torch.where(below,right,mid)
    head=torch.clamp(right[:,None]*direction,min=lo,max=hi)
    null=delta-head
    assert (null@v).abs().max()<1e-6
    change=head if method.startswith('box_head') else null
    if method.endswith('equal'):
        change=change*(torch.minimum(head.norm(dim=1),null.norm(dim=1))/change.norm(dim=1).clamp_min(1e-20))[:,None]
    return change.float()


def edit_states(h, method, weight):
    """Half-sample shared direction. Match the signed scalar to the other natural history."""
    if method=='identity':
        return h
    if method=='opposite':
        return h.flip([0])
    d=h[1]-h[0]
    proj=torch.empty_like(d)
    for parity in (0,1):
        test=torch.arange(len(d))%2==parity
        u=torch.nn.functional.normalize(d[~test].mean(0),dim=0)
        proj[test]=(d[test]@u)[:,None]*u
    contrast=torch.nn.functional.normalize(weight[1]-weight[0],dim=0)
    if method.startswith('box_'):
        proj=bounded_change(d,contrast,method)
        edited=torch.stack((h[0]+proj,h[1]-proj))
        assert (edited>=h.min(0).values-1e-5).all() and (edited<=h.max(0).values+1e-5).all()
        return edited
    if method=='head_only':
        proj=(d@contrast)[:,None]*contrast
    if method in ('axis_null','random_null'):
        proj=proj-(proj@contrast)[:,None]*contrast
        if method=='random_null':
            gen=torch.Generator().manual_seed(1257)
            g=torch.randn(d.shape,generator=gen)
            g=g-(g@contrast)[:,None]*contrast
            proj=torch.nn.functional.normalize(g,dim=-1)*proj.norm(dim=-1,keepdim=True)
    if method=='residual':
        proj=d-proj
    if method=='random':
        gen=torch.Generator().manual_seed(1257)
        g=torch.randn(d.shape,generator=gen)
        # Match the norm of the true shared-axis transfer separately for every trial.
        length=proj.norm(dim=-1,keepdim=True)
        proj=torch.nn.functional.normalize(g,dim=-1)*length
        torch.testing.assert_close(proj.norm(dim=-1),length[:,0])
    return torch.stack((h[0]+proj,h[1]-proj))


def schedules(w):
    cue,quiet=CUE,w.nxt[0,CUE]
    route=[(quiet,0),(78,2),(74,2),(70,3)]
    assert w.nxt[1,quiet]==cue and w.nxt[3,quiet]==quiet
    for (s,a),(t,_) in zip(route,route[1:]):
        assert w.nxt[a,s]==t
    labels=bridge.label_of(w.world,'room')
    assert labels[70]==0 and labels[w.perm[70]]==1
    result={}
    for count in (1,4,8):
        result[f'pulse{count}']=[cue]*count
    for name,exposures in [('early',(0,2,4,16)),('even',(0,5,10,16)),('late',(0,12,14,16))]:
        result[name]=[cue if i in exposures else quiet for i in range(17)]
    answer={}
    for name,poses in result.items():
        moves=[]
        for s,t in zip(poses,poses[1:]+[quiet]):
            a=3 if s==t else (0 if s==cue else 1)
            assert w.nxt[a,s]==t and w.nxt[a,w.perm[s]]==w.perm[t]
            moves.append((s,a))
        for s,a in route:
            assert w.tab['silent'][s] and w.nxt[a,w.perm[s]]==w.perm[w.nxt[a,s]]
        answer[name]=moves+route+[(70,3)]*16
    assert sorted(answer['early'])==sorted(answer['even'])==sorted(answer['late'])
    return answer


def evaluate(w,records,row,routes,head_check=False,bounded=False,with_forecast=False):
    path=Path(row['checkpoint'])
    assert rh.sha(path)==row['checkpoint_sha256']
    c=torch.load(path,map_location='cpu',weights_only=False)
    if row['run'].startswith('r3_'):
        from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
        core=model_from_checkpoint(c,torch.device('cpu')).eval()
        assert c['meta']['mode']=='translation' and c['meta']['arm']=='roomaux'
    else:
        core,_=load_network(path.parent,80000)
    head=c['room_readout']
    step,_=rh.fns(core)
    h=prior(w,records,core,step,int(row['seed']))
    n=len(records)
    for name,route in routes.items():
        methods=('identity','opposite','axis','residual','random') if name=='pulse1' else ('identity',)
        if head_check:
            if name!='pulse1':
                continue
            methods=('identity','opposite','head_only','axis_null','random_null')
        if bounded:
            if name!='pulse1':
                continue
            methods=('identity','opposite','box_head','box_null','box_head_equal','box_null_equal')
        if with_forecast:
            if name not in ('pulse1','pulse8'):
                continue
            methods=('identity',)
            if name=='pulse1' and float(row['room_weight'])>0:
                methods=('identity','head_only','axis_null','random_null','opposite')
        for method in methods:
            initial=edit_states(h,method,head['weight'])
            contrast=head['weight'][1]-head['weight'][0]
            if method in ('axis_null','random_null','box_null','box_null_equal'):
                assert ((initial-h)@contrast).abs().max()<1e-4
            if method in ('head_only','box_head'):
                assert ((initial-h.flip([0]))@contrast).abs().max()<1e-4
            z=initial[:,None].expand(2,2,n,-1).reshape(4*n,-1).clone()
            entry=len(route)-17
            for t in range(-1,len(route)):
                if t>=0:
                    s,a=route[t]
                    poses=np.tile(np.repeat([s,w.perm[s]],n),2)
                    z=step(inputs(w,poses,a==2),z)
                if t not in (-1,entry-4,entry,entry+16):
                    continue
                site={-1:'before',entry-4:'last_cue',entry:'entry',entry+16:'interior16'}[t]
                v=z.reshape(2,2,n,-1)
                # Endpoints are recorded for every prior/cue combination, including congruent.
                logit=torch.nn.functional.linear(z,head['weight'],head['bias']).reshape(2,2,n,2).diff(dim=-1)[...,0]
                extra={}
                if with_forecast:
                    if site!='interior16':
                        continue
                    from cue_forecast import forecast
                    extra['view_score']=forecast(w,core,step,z,inputs,method=='identity')
                yield dict(**extra,schedule=name,method=method,site=site,logit=logit.numpy(),
                           edit_norm=(initial-h).norm(dim=-1).numpy(),
                           natural_norm=(h[0]-h[1]).norm(dim=-1).numpy(),
                           negative_fraction=(initial<0).float().mean(dim=-1).numpy(),
                           old_gap=torch.stack([(v[0,j]-v[1,j]).norm(dim=-1) for j in (0,1)]).numpy(),
                           cue_gap=torch.stack([(v[i,0]-v[i,1]).norm(dim=-1) for i in (0,1)]).numpy(),
                           congruent_gap=(v[0,0]-v[1,1]).norm(dim=-1).numpy())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--key',type=int,default=2026112508)
    p.add_argument('--head-check',action='store_true')
    p.add_argument('--bounded',action='store_true')
    p.add_argument('--forecast',action='store_true')
    p.add_argument('--round3',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4)
    w=rh.W()
    records=bank(w,args.key)
    routes=schedules(w)
    with args.checkpoints.open() as f:
        rows=[r for r in csv.DictReader(f) if r['door_lag']=='door_gt50']
    assert len(rows)==len({r['run'] for r in rows})==(6 if args.round3 else 30)
    args.output.mkdir(exist_ok=True)
    with torch.inference_mode():
        for row in rows:
            if (args.head_check or args.bounded) and float(row['room_weight'])==0:
                continue
            result=list(evaluate(w,records,row,routes,args.head_check,args.bounded,args.forecast))
            with (args.output/(row['run']+'.npz')).open('xb') as out:
                np.savez_compressed(out,**{k:np.array([r[k] for r in result]) for k in result[0]},
                                    path_id=[x[0] for x in records],time=[x[1] for x in records],
                                    delay=[x[2] for x in records],key=args.key,checkpoint_sha256=row['checkpoint_sha256'])
