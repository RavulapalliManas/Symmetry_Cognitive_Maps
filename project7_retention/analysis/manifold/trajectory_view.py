"""Prepare an offline linked movie of both room trajectories and their full-space gap."""
from pathlib import Path
import json,sys
import numpy as np

src,out=map(Path,sys.argv[1:])
def compact(x,n=3):
    return np.asarray(x,dtype=float).round(n).tolist()

data={}
for f in sorted(src.glob('*.npz')):
    z=np.load(f)
    run=f.stem.split('_',2)[-1]
    d={'variance':compact(100*z['fit_fraction'],1)}
    for m in ('walk','turn','stay'):
        d[m]={'pc':compact(z[m+'_pc'].transpose(2,0,1,3)),
              'gap':compact((z[m+'_gap']/z[m+'_gap'][0]).T,6)}
    data[run]=d
meta={'actions':z['a'].T.tolist(),'xyz':z['xyz'].transpose(1,0,2).tolist()}
template=Path(__file__).with_name('trajectory_view.html').read_text()
out.write_text(template.replace('/*TRAJECTORIES*/',json.dumps(data,separators=(',',':'))).replace('/*META*/',json.dumps(meta,separators=(',',':'))))
