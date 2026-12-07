"""Parent rerun of S17 on fresh paths (own code): rate-map correlation between the two rotated rooms, matched by compass cell or by half-turn cell. Peak < 900 MB."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='4'
import numpy as np, torch; torch.set_num_threads(4); torch.set_grad_enabled(False)
K='/home/manasvenkatasairavulapalli/symm/results/project7/robust_20261124/K/check/K3/'; J='/mnt/data/manasvenkatasairavulapalli/symm/scratch/p7_x0/orig/runs_l40s/j3_comp/compartment/'
for mode in ('rotation','translation'):
    d=np.load(K+f'tables_{mode}.npz'); S=d['states'].astype(int); nx=d['nxt']; O=d['obs'].astype(np.float32)/255; room=d['room']; N=len(S)
    g=np.random.default_rng(42424); NP,T=600,200; s=g.integers(N,size=NP); P=np.empty((NP,T),int); V=np.empty((NP,T),np.float32)
    for t in range(T):
        a=g.choice(4,NP,p=[.15,.15,.6,.1]); P[:,t]=s; V[:,t]=a==2; s=nx[a,s]
    # cell index inside each room (compass coordinates)
    cell=np.full(N,-1)
    for q in (0,1):
        m=room==q; cell[m]=(S[m,1]-S[m,1].min())*6+(S[m,0]-S[m,0].min())
    for step in ('80000','0'):
        res=[]
        for sd in range(20,28):
            m=torch.load(f'{J}{mode}/seed_{sd}/ckpt_{step}.pt',map_location='cpu',weights_only=False)['model']; Wi,Wh,b=[m['rnn.cell.'+k].float() for k in ('weight_ih','weight_hh','bias')]
            h=torch.zeros(NP,500)+torch.from_numpy(np.random.default_rng([9,sd]).uniform(0,.1,(NP,500)).astype(np.float32)); F=np.zeros((2,36,500)); C=np.zeros((2,36))
            for t in range(T):
                u=torch.from_numpy(np.concatenate([O[P[:,t]],V[:,t:t+1],np.eye(4,dtype=np.float32)[S[P[:,t],2]]],1)); x=u@Wi.T+h@Wh.T
                x=(x-x.mean(1,keepdim=True))/(x.std(1,keepdim=True,unbiased=False)+1e-4); h=torch.relu(x+b)
                if t<10: continue
                p=P[:,t]; k=np.flatnonzero(room[p]<2)
                Z=h[k].numpy(); np.add.at(F,(room[p[k]],cell[p[k]]),Z); np.add.at(C,(room[p[k]],cell[p[k]]),1)
            F/=C[...,None]; v=F.reshape(-1,500).var(0); top=np.argsort(v)[-100:]; live=np.flatnonzero(v>1e-9)
            def co(A,B):
                A=A-A.mean(0);B=B-B.mean(0); return np.nanmedian((A*B).sum(0)/np.sqrt((A*A).sum(0)*(B*B).sum(0)+1e-30))
            res.append((co(F[0][:,live],F[1][:,live]),co(F[0][:,live],F[1][::-1][:,live])))
        r=np.array(res); print(mode,step,'n',len(r),'compass frame %.3f [%.3f, %.3f]'%(r[:,0].mean(),r[:,0].min(),r[:,0].max()),'half-turn frame %.3f [%.3f, %.3f]'%(r[:,1].mean(),r[:,1].min(),r[:,1].max()),flush=True)
