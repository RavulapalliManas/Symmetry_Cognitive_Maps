import csv,sys
from pathlib import Path
import numpy as np

def span_rows(root):
    files=sorted(root.glob('*w1*.npz'))
    initial=[]; final=[]
    for f in files:
        z=np.load(f);d=z['contrast']
        initial.append(d[0]);final.append(d[-1])
    mask=z['xyz'][:,:2].sum(1)%2==0
    for stage in (0,1):
        for fold,test in enumerate([mask,~mask]):
            bases={}
            for label,group in [('init',initial),('final',final)]:
                for j,chart in enumerate(group):
                    x=chart[stage,~test,0].astype(float)
                    bases[label,j]=np.linalg.svd(x,full_matrices=False)[2]
            for i,f in enumerate(files):
                v=final[i][stage,test,1].mean(0).astype(float)
                v/=np.linalg.norm(v)
                for k in (1,5,20,50):
                    def projection(label,j):
                        return np.square(bases[label,j][:k]@v).sum()
                    yield (f.stem,stage,fold,k,projection('init',i),np.mean([projection('init',j) for j in range(len(files)) if j!=i]),k/500,projection('final',i))
if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    with out.open('w') as f:
        wr=csv.writer(f);wr.writerow('run stage fold k paired_init other_init isotropic final_control'.split())
        wr.writerows(span_rows(root))
