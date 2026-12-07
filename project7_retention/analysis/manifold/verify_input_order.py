"""Rebuild normalized interaction from explicit pose pairs and check the additive null."""
import csv
from pathlib import Path
import numpy as np


def power(v):
    # Polarization identity, separate walks; paths occupy the penultimate dimension.
    same=v[...,0,:]+v[...,1,:]
    diff=v[...,0,:]-v[...,1,:]
    return ((same*same).sum(-1)-(diff*diff).sum(-1))/4


def measure(a,b,edges):
    interaction=(a[1]-a[0])-(b[1]-b[0])
    e=np.mean([power(state[:,i]-state[:,j]).mean() for state in (a,b) for i,j in edges])
    return power(interaction).mean()/e


def main():
    directory=Path('input_history_500_20261125271')
    with open(directory.name+'_order.csv') as f:
        table={(int(r['weight']),int(r['seed']),int(r['step']),int(r['delay'])):r for r in csv.DictReader(f)}
    maxerr=0.
    for file in sorted(directory.glob('*.npz')):
        _,_,weight,seed,step=file.stem.split('_')
        with np.load(file) as z:
            xyz=z['xyz']
            edges=[(i,j) for i,p in enumerate(xyz) for j,q in enumerate(xyz) if i<j and p[2]==q[2] and abs(p[:2]-q[:2]).sum()==1]
            for delay in (16,32):
                a,b=(z[f'{key}{delay}_h'].astype(float) for key in ('right','left'))
                actual=measure(a,b,edges)
                published=float(table[int(weight[1:]),int(seed[1:]),int(step),delay]['context_order_edges'])
                maxerr=max(maxerr,abs(actual-published*abs(published)))
                if delay==16 and int(step)==80000:
                    # A shared context translation must yield zero interaction at arbitrary magnitude.
                    translation=(a[1]-a[0]).mean((0,1))
                    assert abs(measure(np.stack([a[0],a[0]+translation]),np.stack([b[0],b[0]+translation]),edges))<1e-20
    assert maxerr<1e-10
    print('120 reconstructed squared effects; max error',maxerr)


if __name__=='__main__':main()
