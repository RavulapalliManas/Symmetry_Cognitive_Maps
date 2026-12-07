"""Reconstruct group transfer across unseen compass conventions using saved forecast tensors."""
from pathlib import Path
import csv
import numpy as np
import torch
from compass_adapt import prepare,rotate,J,model_from_checkpoint

rows=[]
for seed in range(20,25):
    d=np.load(f'compass_group/{seed}.npz');old=np.load(f'compass_adapt/{seed}.npz')
    np.testing.assert_array_equal(d['truth'],old['truth'])
    for arm in ('ctrl','aug','quarter','all'):
        source=old if arm in ('ctrl','aug') else d
        for off in range(4):
            mse=np.mean(np.square(source[f'{arm}_{off}_pred'].astype(float)-source['truth']),axis=-1)
            rows.append(dict(seed=seed,arm=arm,offset=off,mse=mse.mean(),right=mse[0].mean(),left=mse[1].mean()))
            if seed==20:
                x,q,y,_,_=prepare(20261125491,1) if arm=='ctrl' and off==0 else prepared
                prepared=(x,q,y,None,None)
                net=model_from_checkpoint(torch.load(J/'translation'/f'seed_{seed}'/'ckpt_80000.pt',map_location='cpu',weights_only=False),torch.device('cpu')).eval()
                dirname='compass_adapt' if arm in ('ctrl','aug') else 'compass_group'
                net.load_state_dict(torch.load(f'{dirname}/{seed}_{arm}.pt',map_location='cpu',weights_only=True))
                # Independent native history + native rollout of two original forecast queries.
                ix=[0,37,113,238]
                with torch.no_grad():
                    tr=rotate(x[:,ix],off).transpose(0,1)
                    h=net._forward_main_trajectory(tr[:,:,:147],tr[:,:,147:],state=torch.zeros(len(ix),500))
                    for act in range(2):
                        query=rotate(q[act,ix],off)
                        seq=torch.cat([tr[:,-1:,147:],query[:,None,147:].repeat(1,net.k,1)],1)
                        native=net._rollout_from_anchors(h[:,-1:],seq,torch.tensor([0]))[:,1,0]
                        np.testing.assert_allclose(native.numpy(),source[f'{arm}_{off}_pred'][act,ix],atol=3e-5)
with open('compass_groups.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
