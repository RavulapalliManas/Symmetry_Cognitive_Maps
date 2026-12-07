"""Full factorial replacement of parameter changes, on fresh held-out endpoints."""
import sys,csv,math
from pathlib import Path
import numpy as np
import torch
from compass_adapt import prepare,rotate,forward,J,model_from_checkpoint

def run(seed):
    net=model_from_checkpoint(torch.load(J/'translation'/f'seed_{seed}'/'ckpt_80000.pt',map_location='cpu',weights_only=False),torch.device('cpu')).eval()
    x,q,y,_,_=prepare(20261125517,1)
    dirs=[torch.load(f'compass_adapt/{seed}_{k}.pt',map_location='cpu',weights_only=True) for k in ('ctrl','aug')]
    D={}
    for mask in range(32):
        bits=[(mask>>i)&1 for i in range(5)]
        ih=torch.cat((dirs[bits[0]]['W_in'][:,:147],dirs[bits[1]]['W_in'][:,147:]),1)
        sd={}
        for key in dirs[0]:
            if key in ('W_in','rnn.cell.weight_ih'):sd[key]=ih
            elif key in ('W','rnn.cell.weight_hh'):sd[key]=dirs[bits[2]][key]
            elif key in ('W_out','outlayer.0.weight'):sd[key]=dirs[bits[4]][key]
            else:
                assert key in ('bias','rnn.cell.bias','rnn.cell.scale')
                sd[key]=dirs[bits[3]][key]
        net.load_state_dict(sd)
        for off in (0,2):
            xx=rotate(x,off);qq=rotate(q,off)
            pred,h=forward(net,xx,qq)
            if mask in (0,31):
                z=xx[:,:4].transpose(0,1)
                hn=net._forward_main_trajectory(z[:,:,:147],z[:,:,147:],state=torch.zeros(4,500))
                assert torch.allclose(hn[:,-1],h[:4],atol=4e-5)
                for j in range(2):
                    act=torch.cat([z[:,-1:,147:],qq[j,:4,None,147:].repeat(1,net.k,1)],1)
                    rollout=net._rollout_from_anchors(hn[:,-1:],act,torch.tensor([0]))
                    assert torch.allclose(rollout[:,1,0],pred[j,:4],atol=2e-5)
            D[f'{mask}_{off}']=(pred-y).square().mean(-1).numpy()
    dest=Path('compass_swaps');dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f'{seed}.npz',**D)
    rows=[]
    for off in (0,2):
        err=np.array([D[f'{m}_{off}'].mean(dtype=float) for m in range(32)])
        gain=err[0]-err[-1];shares=[]
        for i,block in enumerate(('vision','heading_speed','recurrent','bias_scale','readout')):
            val=0.
            for m in range(32):
                if not m&(1<<i):
                    k=m.bit_count()
                    val+=(err[m]-err[m|(1<<i)])/(5*math.comb(4,k))
            shares.append(val)
            rows.append(dict(seed=seed,offset=off,block=block,ctrl=err[0],aug=err[-1],fraction=val/gain,
                             alone=(err[0]-err[1<<i])/gain,removed=(err[31^(1<<i)]-err[31])/gain))
        assert np.isclose(sum(shares),gain)
    return rows
if __name__=='__main__':
    torch.set_grad_enabled(False);torch.set_num_threads(2)
    rows=[]
    for seed in range(20,25):rows.extend(run(seed))
    with open('compass_swaps.csv','w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
