"""Parent check of S3 rooms: share of room poses whose future (next views given the inputs, cut at d steps) equals that of the matched pose in the other room (translated rooms, full heading)."""
import numpy as np,sys
K='/private/tmp/claude-501/-Users-manasvenkatasairavulapalli-Desktop-Research-Work-NeuroAI-Symmetry-Cognitive-Maps/906514e4-5bb3-4a22-97b3-80c94de89630/scratchpad/robust/K/K1/tables/'
for mode in ('translation','rotation'):
    d=np.load(K+f'tables_{mode}.npz'); S=d['states'].astype(int); nx=d['nxt']; oid=d['obs_id']; room=d['room']; N=len(S); W=[3,3,12,2]
    A={}; 
    cell=np.full(N,-1); pos=[(int(s[0]),int(s[1])) for s in S]
    for q in (0,1):
        m=room==q; cell[m]=(S[m,1]-S[m,1].min())*6+(S[m,0]-S[m,0].min())
    idx={(int(room[s]),int(cell[s]),int(S[s,2])):s for s in range(N) if room[s]<2}
    mv=np.array([[int(not np.array_equal(S[nx[a][s],:2],S[s,:2])) for s in range(N)] for a in range(4)])
    cls=np.zeros(N,int); res=[]
    for depth in range(1,16):
        new={}; nc=np.empty(N,int)
        for s in range(N):
            dd={}
            for a in range(4):
                n=int(nx[a][s]); u=(int(mv[a][s]),int(S[n,2])); dd.setdefault(u,{}); k=(int(oid[n]),int(cls[n])); dd[u][k]=dd[u].get(k,0)+W[a]
            sg=tuple(sorted((u,tuple(sorted((k,round(v/sum(x.values()),9)) for k,v in x.items()))) for u,x in dd.items()))
            nc[s]=new.setdefault(sg,len(new))
        cls=nc
        if mode=='translation': tw=[(i,idx[(1,c,h)]) for (r,c,h),i in idx.items() if r==0]
        else: tw=[(i,idx[(1,35-c,(h+2)%4)]) for (r,c,h),i in idx.items() if r==0]
        eq=np.mean([cls[a]==cls[b] for a,b in tw])
        if depth in (1,2,3,5,8,10,12,13,15): print(mode,'depth',depth,'share of room poses equal to the twin: %.4f'%eq)
