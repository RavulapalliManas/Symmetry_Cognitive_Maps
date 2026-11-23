#!/usr/bin/env python3
"""World-build check of the Y3 cue variants (pomdp/y3_variants.py; parent decision, 22 Nov 2026), before any training.
Per (sense, variant), on held-out paths 1,400-2,399 (bridge.paths HELDOUT_STREAM, T = 200, observations batch 0,
random-walk oracle WALK) for the registered latent (C: quarter_parity; original and I: quarter_turn):
  event_rate   steps with oracle kl > 0.01 nats per multi-class step;  bits_event: mean kl in bits over them
  required     lag_discriminating at anchors (multi-class, lag >= 1, value[5] > 1e-12): median, p90
  bound        mean oracle posterior of the true value; for C also the quarter_turn bound (expected <= 0.5)
  H(L'|L,A,B)  as hold_entropy.py
Pass rules (parent, fixed before measuring): C: the latent is binary; required median and p90 within 25% of the
original's. I: required median and p90 within 25% of the original's; bits per event about 2 (reported; no numeric bar
was set; 2 bits is the full value of a quarter-turn latent).
CLI: variant_check.py --out FILE.jsonl
Peak memory: 25-path oracle batches over at most 4 x 1,570 lifted odour states: under 1.0 GB.
"""
import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import hold_entropy as he

PRED = Path('project7_retention/predictions/Y3.json')
TAGS = {'wall': 'y3_wall_n1_r1', 'odour': 'y3_odour_n1_r1'}
START, N_PATHS, T, BATCH = 1400, 1000, 200, 25


def stats(w, lat):
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    from project7_retention.pomdp.lagged import chunk_for
    from project7_retention.training import bridge
    Lt = w.latents[lat]
    size = np.bincount(np.asarray(Lt.base))
    acc = {k: [] for k in ('kl', 'ld', 'v5', 'bd', 'st', 'ac')}
    for lo in range(START, START + N_PATHS, BATCH):
        st, ac = bridge.paths(w, BATCH, T, (bridge.HELDOUT_STREAM,), start=lo)
        obs = w.observe(st, ac, bridge.HELDOUT_STREAM, batch=0)
        r = oracle.run(w, WALK, st, obs, latents=[lat], ks=(1, 5), chunk=chunk_for(w.N))[lat]
        acc['kl'].append(np.asarray(r['kl'], float)); acc['ld'].append(np.asarray(r['lag_discriminating']))
        acc['v5'].append(np.asarray(r['value'][5], float)); acc['bd'].append(np.asarray(r['bound'], float))
        acc['st'].append(st); acc['ac'].append(np.asarray(ac))
        del r, obs
    kl, ld, v5, bd, st, ac = (np.concatenate(acc[k]) for k in ('kl', 'ld', 'v5', 'bd', 'st', 'ac'))
    multi = size[np.asarray(Lt.base)[st]] >= 2
    ev = (kl > 0.01) & multi
    anc = multi & (ld >= 1) & (v5 > 1e-12)
    lab, base = np.asarray(Lt.label), np.asarray(Lt.base)
    s0, s1 = st[:, :-1].ravel(), st[:, 1:].ravel()
    a = ac.reshape(len(st), -1)[:, :T].ravel()
    keep = (size[base[s0]] >= 2) & (size[base[s1]] >= 2)
    return dict(latent=lat, values=len(Lt.values), event_rate=float(ev.sum() / max(multi.sum(), 1)),
                bits_event=float(kl[ev].mean() / math.log(2)) if ev.any() else None, n_anchors=int(anc.sum()),
                required_median=float(np.median(ld[anc])) if anc.any() else None,
                required_p90=float(np.percentile(ld[anc], 90)) if anc.any() else None,
                discriminating_fraction=float(((ld == 0) & multi).sum() / max(multi.sum(), 1)),
                bound_mean=float(bd.mean()), value5_mean=float(v5.mean()),
                H_given_L_A_B=he.cond_entropy(lab[s1][keep], lab[s0][keep], a[keep], base[s0][keep]))


def main():
    from project7_retention.pomdp import y3_variants as yv
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    x = ap.parse_args()
    done = {(json.loads(l)['sense'], json.loads(l)['variant']) for l in open(x.out)} if x.out.exists() else set()
    for sense, tag in TAGS.items():
        p = dict(json.load(open(PRED))['entries'][tag]['document']['params'])
        p.pop('family')
        for v in ('original', 'C', 'I'):
            if (sense, v) in done:
                continue
            t0 = time.time()
            w = yv.make_y3_variant(v, **p)
            row = dict(sense=sense, variant=v, tag=tag, N=int(w.N), spec_hash=w.spec_hash(),
                       **stats(w, 'quarter_parity' if v == 'C' else 'quarter_turn'))
            if v == 'C':
                row['quarter_turn_bound_mean'] = stats(w, 'quarter_turn')['bound_mean']
            row['seconds'] = round(time.time() - t0, 1)
            row['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
            with open(x.out, 'a') as f:
                f.write(json.dumps(row, default=float) + '\n')
            print(json.dumps(row, default=float), flush=True)


if __name__ == '__main__':
    main()
