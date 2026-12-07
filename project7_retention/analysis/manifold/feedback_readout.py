"""Disentangle the state coordinate driving recurrence from the coordinate read by the head."""
from pathlib import Path
import csv
import argparse
import torch
import rh
import numpy as np
from pose_atlas import inputs,bank,REPEATS
from input_history_replay import stimulus
from project7_retention.analysis.symmetry_part1 import load_network

def run(row,w,ps,s,a,feasible=False,sweep=False,matched=False):
    width=int(row['hidden'])
    parent=Path(row['checkpoint']).parent
    head=torch.load(parent/'ckpt_80000.pt',weights_only=False,map_location='cpu')['room_readout']
    core,_=load_network(parent,80000);step,_=rh.fns(core)
    take=(np.arange(len(ps))[:,None]*REPEATS+[2,9]).ravel();target=np.repeat(ps,2)
    h=torch.zeros(2,width)
    for _ in range(8):h=step(inputs(w,np.array([76,w.perm[76]]),3),h)
    h=h.repeat_interleave(len(take),0)
    seq=[(np.full(len(take),i),ac) for i,ac in ((79,0),(78,2),(74,2))]
    for p,ac in seq+list(zip(s[:,take],a[:,take]))+[(target,3)]:h=step(inputs(w,p,ac).repeat(2,1),h)
    z=h.reshape(2,len(ps),2,width);u=torch.empty_like(z[0]);origin=torch.empty_like(u)
    parity=w.world.pose[ps,:2].sum(1)%2
    for p in (0,1):
        for k in (0,1):
            m=z[:,parity!=p,1-k].mean(1)
            u[parity==p,k]=torch.nn.functional.normalize(m[1]-m[0],dim=0);origin[parity==p,k]=m.mean(0)
    u=u.reshape(-1,width).repeat(2,1);origin=origin.reshape(-1,width).repeat(2,1)
    v=torch.nn.functional.normalize(head['weight'][1]-head['weight'][0],dim=0).expand_as(u)
    dot=lambda a,b:(a*b).sum(-1,keepdim=True)
    c=dot(u,v);qu=(u-c*v)/(1-c*c);qv=(v-c*u)/(1-c*c)
    eu=dot(h-origin,u)*qu;ev=dot(h-origin,v)*qv
    null=torch.randn(width,generator=torch.Generator().manual_seed(99)).expand_as(h)
    null=torch.nn.functional.normalize(null-dot(null,u)*qu-dot(null,v)*qv,dim=1)
    assert dot(eu,v).abs().max()<1e-5 and dot(ev,u).abs().max()<1e-5
    assert dot(h-eu-origin,u).abs().max()<1e-4 and dot(h-ev-origin,v).abs().max()<1e-4
    cycle=stimulus(w,target)['right'];records={}
    edits=[('native',0*h),('remove_room',eu),('remove_report',ev),('room_sham',eu.norm(dim=1,keepdim=True)*null),('report_sham',ev.norm(dim=1,keepdim=True)*null)]
    if sweep:
        edits.extend((f'g{i}v{j}',(1-i/4)*eu+(1-j/4)*ev) for i in range(5) for j in range(5))
    for tag,edit in edits:
        state=h-edit
        if feasible and tag!='native':
            want_u=dot(state-origin,u);want_v=dot(state-origin,v)
            for _ in range(1200):
                state=state.clamp(min=0)
                du=want_u-dot(state-origin,u);dv=want_v-dot(state-origin,v)
                if max(du.abs().max(),dv.abs().max())<2e-5:break
                state=state+du*qu+dv*qv
            assert state.min()>=0 and max(du.abs().max(),dv.abs().max())<1e-4
        if matched and tag in ('room_sham','report_sham'):
            # A positive null-space vector permits arbitrary displacement without negative activity.
            pos=null.abs()
            for _ in range(80):
                pos=(pos-dot(pos,u)*qu-dot(pos,v)*qv).clamp(min=0)
            pos=torch.nn.functional.normalize(pos,dim=1)
            size=torch.from_numpy(records[('remove_room' if tag=='room_sham' else 'remove_report')+'_edit'])[:,None]
            state=h+pos*size
            assert state.min()>=0 and max(dot(state-h,u).abs().max(),dot(state-h,v).abs().max())<1e-4
            assert ((state-h).norm(dim=1)-size[:,0]).abs().max()<1e-4
        initial=state.clone()
        records[tag+'_edit']=(h-state).norm(dim=1).numpy()
        records[tag+'_negative']=(state<0).float().mean(1).numpy()
        for t in range(33):
            if t in (0,1,4,16,32):
                out=torch.nn.functional.linear(state,head['weight'],head['bias'])
                records[tag+f'_{t}']=(out[:,1]-out[:,0]).reshape(2,-1).numpy()
            if feasible and t==16:
                ix=[0,len(take)]
                batch=torch.stack([cycle[j%4][:1].expand(2,-1) for j in range(16)],1)
                native=core._forward_main_trajectory(batch[:,:,:147],batch[:,:,147:],state=initial[ix])
                assert (native[:,-1]-state[ix]).abs().max()<8e-5
            if t<32:state=step(cycle[t%4].repeat(2,1),state)
    assert abs(records['native_0']-records['remove_room_0']).max()<1e-4
    dest=Path('feedback_matched' if matched else ('feedback_plane' if sweep else ('feedback_feasible' if feasible else 'feedback_readout')));dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/(row['run']+'.npz'),cosine=c.numpy(),**records)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--feasible',action='store_true');parser.add_argument('--width',type=int,default=500)
    parser.add_argument('--sweep',action='store_true');parser.add_argument('--matched',action='store_true');opt=parser.parse_args()
    w=rh.W();ps,s,a=bank(w,key=20261125471 if opt.sweep else (20261125453 if opt.feasible else 20261125419));torch.set_num_threads(2)
    with torch.inference_mode(),open('m7_door_width.csv') as f:
        for row in csv.DictReader(f):
            if row['door_lag']=='door_gt50' and int(row['hidden'])==opt.width and float(row['room_weight'])==1:run(row,w,ps,s,a,opt.feasible,opt.sweep,opt.matched)
