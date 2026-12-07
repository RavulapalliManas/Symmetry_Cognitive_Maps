"""On original A inputs, compare forecast drift with the actual B-minus-A view at the target pose."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from project7_retention.analysis.audit import repchange
from project7_retention.analysis.continual.core_measures import NEW, REPO
from project7_retention.analysis.symmetry_part1 import load_network
from project7_retention.training import bridge


def score(pair, batches, delta, poses):
    a, _ = load_network(Path(pair['source']))
    b, _ = load_network(Path(pair['target']))
    rng = torch.get_rng_state()
    samples = []
    h = a.k
    for idx,(obs,act) in enumerate(batches):
        torch.set_rng_state(rng)
        old, _, target = a(obs,act)
        torch.set_rng_state(rng)
        new, _, _ = b(obs,act)
        rng = torch.get_rng_state()
        n = target.shape[2]
        pose = torch.tensor(np.stack([poses[idx*8:(idx+1)*8,j:j+n] for j in range(1,h+1)],1)).long()
        # Each 'pose' here is the full discretized world-state id.
        drift = (new-old)[:,1:,:,:delta.shape[1]]
        samples.append((pose.flatten(),drift.flatten(0,2)))
    labels = torch.cat([s[0] for s in samples])
    x = delta[labels]
    y = torch.cat([s[1] for s in samples])
    def measures(x,y):
        dot = (x*y).sum().double()
        return dict(gain=float(dot/x.square().sum()), cosine=float(dot/(x.norm()*y.norm())))
    raw = measures(x,y)
    xc = x-x.mean(0)
    yc = y-y.mean(0)
    # Matched samples except that path p receives the texture change of path p+1.
    sham = xc.reshape(32,h,n,-1).roll(1,0).reshape_as(xc)
    return dict(world=pair['world'],seed=pair['seed'],arm=pair['arm'],
                source=pair['source'],target=pair['target'],n=len(x),states=int(labels.unique().numel()),
                raw=raw,centered=measures(xc,yc),sham=measures(sham,yc))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    rows=[json.loads(s) for s in args.pairs.read_text().splitlines()]
    with torch.inference_mode(),args.output.open('x') as out:
        for name in NEW:
            pairs=[r for r in rows if r['world']==name and r['arm'] in ('CONT_A','SEQ_B')]
            assert len(pairs)==len({(r['seed'],r['arm']) for r in pairs})==10
            cfg=json.loads((Path(pairs[0]['source'])/'config.json').read_text())
            a=repchange.world_for('Y3',cfg,REPO)
            seq=next(r for r in pairs if r['arm']=='SEQ_B')
            cfg_b=json.loads((Path(seq['target'])/'config.json').read_text())
            b=bridge.world_from_entry(dict(params=cfg_b['world_params'], spec_hash=cfg_b['spec_hash']))
            st,ac=bridge.paths(a,32,100,(2026112501,))
            vb=b.channels['vision'].mean()
            va=a.channels['vision'].mean()
            batches=repchange.encode_batches(a,st,ac,8)
            # Check that the ideal table is in the same units as the network targets.
            assert np.allclose(va[st[:8]],batches[0][0].numpy()[...,:va.shape[1]],atol=.00001)
            delta=torch.from_numpy((vb-va).astype('float32'))
            for pair in pairs:
                print(json.dumps(score(pair,batches,delta,st)),file=out,flush=True)
