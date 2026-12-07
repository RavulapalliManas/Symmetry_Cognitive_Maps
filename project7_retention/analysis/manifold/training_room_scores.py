"""Cross-time alignment, held-pose room translation and behavior, with matched seed controls."""
import csv,sys
from pathlib import Path
import numpy as np

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)

def measure(x,fit,last,wrong,initial):
    v=x.mean(0)
    norm2=np.mean(np.sum(x*x,axis=1))
    def cos(y):return float(unit(v)@unit(y))
    return dict(gap=np.sqrt(norm2),shared=1-np.square(x-fit).sum(1).mean()/norm2,
                same_time_cos=cos(fit),final_cos=cos(last),wrong_seed_cos=np.mean([cos(y) for y in wrong]),
                init_cos=cos(initial),future_signed_fraction=float(v@unit(last))/np.sqrt(norm2))

def main(root,out):
    refs={}
    for file in sorted(root.glob('*w1*.npz')):
        z=np.load(file); refs[file.stem[-2:]]=z['contrast'][-1].astype(float)
    rows=[];templates=[]
    assert len(refs)==5
    for file in sorted(root.glob('*.npz')):
        z=np.load(file); d=z['contrast'].astype(float); l=z['logits']
        check=z['xyz'][:,:2].sum(1)%2==0; seed=file.stem[-2:]
        for k,step in enumerate(z['step']):
            for stage in (0,1):
                vals=[]
                for mask in [check,~check]:
                    i=np.where(~mask)[0]
                    source=d[k,stage,i,0].mean(0)
                    final=refs[seed][stage,i,0].mean(0)
                    wrong=[v[stage,i,0].mean(0) for s,v in refs.items() if s!=seed]
                    vals.append(measure(d[k,stage,mask,1],source,final,wrong,d[0,stage,i,0].mean(0)))
                metrics={key:np.mean([v[key] for v in vals]) for key in vals[0]}
                acc=np.nan if not l.size else ((l[k,stage,0]<0).mean()+(l[k,stage,1]>0).mean())/2
                rows.append(dict(run=file.stem,weight=int(file.stem.split('_w')[1][0]),seed=seed,step=step,
                                 stage=['arrival','turn16'][stage],report_acc=acc,**metrics))
    assert len(rows)==480
    with out.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
