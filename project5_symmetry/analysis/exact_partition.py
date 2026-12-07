"""Parent check of S3: classes of poses with equal futures given the inputs. Two poses are equal if for every movement input u = (speed bit, heading signal)
possible from both, the distribution of (next view, next class) is equal. Refinement to the fixed point, integer weights."""
import sys, numpy as np; SP=sys.argv[1]; sys.path.insert(0,SP+'/robust/K/K1/scripts'); import k1_lib as L
W=[3,3,12,2]   # left, right, forward, stop in twentieths
for cond in ('s2','s4','s1'):
    ar=L.Arena(cond)
    for sig in ('axis','const','parity','full'):
        sg=[tuple(np.round(L.MAT[sig].T[h],3)) for h in range(4)]; cell=ar.cell; N=ar.N
        # transitions grouped by input u=(moved, signal of next heading)
        tr=[[] for _ in range(N)]
        for s in range(N):
            for a in range(4):
                n=int(ar.nxt[a][s]); tr[s].append(((int(cell[n]!=cell[s]),sg[ar.S[n,2]]),n,W[a]))
        cls=np.array([int(x) for x in ar.obs_id]); cls=np.unique(cls,return_inverse=True)[1]*0   # start: one class
        it=0
        while True:
            key=[]
            for s in range(N):
                d={}
                for u,n,w in tr[s]: d.setdefault(u,{}); k=(int(ar.obs_id[n]),int(cls[n])); d[u][k]=d[u].get(k,0)+w
                key.append(d)
            # two poses in one class need equal conditional laws for every shared u. Use a canonical signature: per u the normalised law
            sigs=[tuple(sorted((u,tuple(sorted((k,v/sum(x.values())) for k,v in x.items()))) for u,x in d.items())) for d in key]
            # signature includes which u are possible (conservative); compare also with the shared-input rule for twins below
            new={}; nc=np.array([new.setdefault((int(cls[s]),sigs[s]),len(new)) for s in range(N)])
            it+=1
            if len(new)==len(set(cls.tolist())) : break
            cls=nc
            if it>30: break
        g=ar.g2; same=(cls==cls[g]).mean(); n4=len(set(cls.tolist()))
        print(cond,sig,'classes',n4,'of',N,'share of poses in the class of the half-turn twin %.3f'%same,'iters',it,flush=True)
