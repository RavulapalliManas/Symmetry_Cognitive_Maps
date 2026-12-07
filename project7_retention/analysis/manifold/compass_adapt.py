"""Matched short fine-tuning on identical views and targets with or without a compass relabel."""
import csv,sys,copy
from pathlib import Path
import numpy as np
import torch
from compass_transfer import bank,J
from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
from project7_retention.analysis.causal_geometry import prnn_functions

def rotate(x,k):
    return torch.cat([x[...,:-4],x[...,-4:].roll(k,-1)],-1)
def prepare(key,parity):
    xs,qs,truth,xyz,rooms,path,acts=bank('translation',key)
    keep=np.repeat(xyz[:,:2].sum(1)%2==parity,4)
    y=torch.from_numpy(truth.reshape(2,-1,147)[:,keep])
    return xs[0][:,keep],torch.stack(qs)[:,keep],y,xyz,rooms
def forward(net,x,q,read=None):
    step,native=prnn_functions(net)
    h=torch.zeros(x.shape[1],500)
    for v in x:h=step(v,h)
    z=step(q.flatten(0,1),h.repeat(2,1))
    return (native if read is None else read)(z).reshape(2,len(h),147),h
def train(net,inp,arm,seed):
    x,q,y,_,_=inp; opt=torch.optim.Adam(net.parameters(),lr=.00015)
    rng=np.random.default_rng(92911+seed)
    for t in range(160):
        ids=rng.integers(x.shape[1],size=32)
        off={'aug':2,'ctrl':0,'quarter':1,'all':1+t%3}[arm]
        xx=torch.cat([x[:,ids],rotate(x[:,ids],off)],1)
        qq=torch.cat([q[:,ids],rotate(q[:,ids],off)],1)
        pred,_=forward(net,xx,qq)
        loss=(pred-y[:,ids].repeat(1,2,1)).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    return net
def run(seed,additional=False):
    torch.manual_seed(seed);torch.set_num_threads(2)
    base=model_from_checkpoint(torch.load(J/'translation'/f'seed_{seed}'/'ckpt_80000.pt',map_location='cpu',weights_only=False),torch.device('cpu')).eval()
    training=prepare(20261125483,0);x,q,y,xyz,rooms=prepare(20261125491,1)
    arms=('quarter','all') if additional else ('ctrl','aug')
    nets={k:train(copy.deepcopy(base),training,k,seed) for k in arms}
    out=Path('compass_group' if additional else 'compass_adapt');out.mkdir(exist_ok=True)
    raw={'truth':y.numpy(),'xyz':xyz,'rooms':rooms}
    with torch.no_grad():
        for k,net in [('base',base),*nets.items()]:
            for off in (0,1,2,3):
                xx=rotate(x,off);qq=rotate(q,off)
                pred,h=forward(net,xx,qq)
                raw[f'{k}_{off}_pred']=pred.numpy()
                raw[f'{k}_{off}_h']=h.reshape(-1,4,500).mean(1).numpy()
                if k in nets and not additional:
                    other=nets['aug' if k=='ctrl' else 'ctrl']
                    raw[f'{k}_{off}_swap']=forward(net,xx,qq,other.outlayer)[0].numpy()
            if k in nets:torch.save(net.state_dict(),out/f'{seed}_{k}.pt')
    np.savez_compressed(out/f'{seed}.npz',**raw)
if __name__=='__main__':
    for seed in map(int,[s for s in sys.argv[1:] if s!="--groups"]):run(seed,"--groups" in sys.argv)
