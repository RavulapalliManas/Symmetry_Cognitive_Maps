"""Full-space neighbors for inspecting the pooled visualization against source states."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

out={}
for f in sorted(Path('development_maps').glob('*.npz')):
    with np.load(f) as d:
        ids=np.flatnonzero(d['xyz'][:,2]==0)
        z=d['centers'][:,1][:,:,ids].mean(3)
        neighbors=[]
        for frame in z:
            groups=[]
            for room in frame:
                dist=cdist(room,room)
                np.fill_diagonal(dist,np.inf)
                groups.append(np.argsort(dist,axis=1)[:,:5].tolist())
            neighbors.append(groups)
        out[f.stem]=neighbors
        # Each bank uses the identical maze geometry and input encoding.
        if 'views' not in out:
            lookup={tuple(p):i for i,p in enumerate(d['xyz'])}
            out['views']=[[np.rint(255*d['views'][lookup[(*d['xyz'][i,:2],h)]]).astype(int).tolist()
                           for h in range(4)] for i in ids]
Path('input_umap_neighbors.json').write_text(json.dumps(out,separators=(',',':')))
