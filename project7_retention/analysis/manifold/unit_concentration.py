"""Reconstruct concentration curves from path-split full-population activity."""
from pathlib import Path
import csv, sys
import numpy as np

def curve(m,xyz):
    # fold, room, pose, unit
    checker=xyz[:,:2].sum(1)%2==0
    energy=[]; spatial=[]
    for test in (checker,~checker):
        rank=np.argsort(-np.abs((m[0,1,~test]-m[0,0,~test]).mean(0)),kind="stable")
        chart=m[1][:,test].astype(float)
        gap=(chart[1]-chart[0])**2
        energy.append(np.mean(np.cumsum(gap[:,rank],1)/gap.sum(1,keepdims=True),axis=0))
        for h in range(4):
            ix=xyz[test,2]==h
            chart[:,ix]-=chart[:,ix].mean(1,keepdims=True)
        var=(chart**2).sum((0,1))[rank]
        spatial.append(np.cumsum(var)/var.sum())
    return np.mean(energy,0), np.mean(spatial,0)

if __name__=='__main__':
    atlas,move,r3,out=map(Path,sys.argv[1:])
    xyz=np.load(atlas/'paths.npz')['xyz']
    # Known-answer planted contrast on exactly two units.
    m=np.tile(np.arange(144)[None,None,:,None],(2,2,1,10)).astype(float)
    m[:,1,:,:2]+=1
    known,_=curve(m,xyz)
    assert np.allclose(known[:2],[.5,1])
    rows=[]
    for folder,when,pattern in [(atlas,'arrival','*w1*.npz'),(move,'movement','*w1*.npz'),(r3,'movement','*.npz')]:
        for file in sorted(folder.glob(pattern)):
            d=np.load(file)
            m=d['centers'][0] if when=='arrival' else d['charts'][-1,:2].transpose(2,0,1,3)
            e,s=curve(m,xyz)
            for i,(room,place) in enumerate(zip(e,s),1):
                rows.append((file.stem,when,len(e),i,room,place))
    with out.open('w') as f:
        w=csv.writer(f);w.writerow('run stage width units room spatial'.split());w.writerows(rows)
