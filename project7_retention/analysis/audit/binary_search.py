#!/usr/bin/env python3
"""EXPLORATORY search for trained worlds with a binary aliasing latent (parent, 22 Nov 2026; latent cardinality).
Stage worlds: every entry of the named prediction files, rebuilt with bridge.world_from_entry; per latent other than
position and heading: the number of values, the largest alias class (base) size, the fraction of states in a class of
two or more, and the declared dynamics. A latent is a binary alias when its largest class holds 2 states.
Stage stats: for the binary candidates (multi-class fraction >= --min-multi, N <= --max-n), on 300 held-out paths (bridge.paths HELDOUT_STREAM from 1,400, T = 200,
observations batch 0, random-walk oracle WALK): the fraction of multi-class steps whose observation tells the twins apart
(lag_discriminating = 0), the required lag (lag_discriminating at anchors: multi-class, lag >= 1, value[5] > 1e-12;
median, p90), the event rate (kl > 0.01 nats per multi-class step), bits per event, and the mean oracle bound.
Stage nets: complete networks per (experiment, world) on the gpu mirrors (config.json world, ckpt_final.pt present).
CLI: binary_search.py worlds --files Y1 Y2 ... --out FILE.jsonl
     binary_search.py stats --worlds FILE.jsonl --out FILE.jsonl
     binary_search.py nets --root ~/symm/results/project7 --files Y1 ... --out FILE.json
Peak memory: one world at a time; 25-path oracle batches: under 1.5 GB.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np

PRED = Path('project7_retention/predictions')


def stage_worlds(a):
    from project7_retention.training import bridge
    done = {(json.loads(l)['file'], json.loads(l)['tag']) for l in open(a.out)} if a.out.exists() else set()
    for f in a.files:
        entries = json.load(open(PRED / f'{f}.json')).get('entries')
        if not isinstance(entries, dict):
            with open(a.out, 'a') as fo:
                fo.write(json.dumps(dict(file=f, tag=None, error='no entries block in the prediction file')) + '\n')
            continue
        for tag, e in entries.items():
            if (f, tag) in done:
                continue
            row = dict(file=f, tag=tag)
            try:
                w = bridge.world_from_entry(e['document'])
                row.update(N=int(w.N), family=w.params.get('family'), latents={})
                for name, lt in w.latents.items():
                    if name in ('position', 'heading'):
                        continue
                    size = np.bincount(np.asarray(lt.base))
                    row['latents'][name] = dict(values=len(lt.values), max_class=int(size.max()),
                                                multi_fraction=float((size[np.asarray(lt.base)] >= 2).mean()),
                                                dynamics=getattr(lt, 'dynamics', None))
                row['channels'] = sorted(w.channels)
            except Exception as ex:                                  # recorded, not hidden
                row['error'] = f'{type(ex).__name__}: {ex}'[:300]
            with open(a.out, 'a') as fo:
                fo.write(json.dumps(row, default=str) + '\n')


def stage_stats(a):
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    from project7_retention.pomdp.lagged import chunk_for
    from project7_retention.training import bridge
    rows = [json.loads(l) for l in open(a.worlds)]
    done = {(json.loads(l)['file'], json.loads(l)['tag'], json.loads(l)['latent']) for l in open(a.out)} if a.out.exists() else set()
    for r in rows:
        for lat, d in (r.get('latents') or {}).items():
            if (d['max_class'] != 2 or d['multi_fraction'] < a.min_multi or r['N'] > a.max_n
                    or (r['file'], r['tag'], lat) in done):
                continue
            e = json.load(open(PRED / f"{r['file']}.json"))['entries'][r['tag']]
            out = dict(file=r['file'], tag=r['tag'], latent=lat)
            try:
                w = bridge.world_from_entry(e['document'])
                size = np.bincount(np.asarray(w.latents[lat].base))
                kl, ld, v5, bd, mu = [], [], [], [], []
                for lo in range(1400, 1700, 25):
                    st, ac = bridge.paths(w, 25, 200, (bridge.HELDOUT_STREAM,), start=lo)
                    obs = w.observe(st, ac, bridge.HELDOUT_STREAM, batch=0)
                    o = oracle.run(w, WALK, st, obs, latents=[lat], ks=(1, 5), chunk=chunk_for(w.N))[lat]
                    kl.append(np.asarray(o['kl'], float)); ld.append(np.asarray(o['lag_discriminating']))
                    v5.append(np.asarray(o['value'][5], float)); bd.append(np.asarray(o['bound'], float))
                    mu.append(size[np.asarray(w.latents[lat].base)[st]] >= 2)
                    del o, obs
                kl, ld, v5, bd, mu = map(np.concatenate, (kl, ld, v5, bd, mu))
                ev = (kl > 0.01) & mu
                anc = mu & (ld >= 1) & (v5 > 1e-12)
                out.update(multi_step_fraction=float(mu.mean()),
                           discriminating_fraction=float(((ld == 0) & mu).sum() / max(mu.sum(), 1)),
                           event_rate=float(ev.sum() / max(mu.sum(), 1)),
                           bits_event=float(kl[ev].mean() / math.log(2)) if ev.any() else None,
                           n_anchors=int(anc.sum()),
                           required_median=float(np.median(ld[anc])) if anc.any() else None,
                           required_p90=float(np.percentile(ld[anc], 90)) if anc.any() else None,
                           bound_mean=float(bd.mean()), value5_mean=float(v5.mean()))
            except Exception as ex:
                out['error'] = f'{type(ex).__name__}: {ex}'[:300]
            with open(a.out, 'a') as fo:
                fo.write(json.dumps(out, default=str) + '\n')


def stage_nets(a):
    res = {}
    for f in a.files:
        for c in glob.glob(str(a.root / 'gpu_mirror_*' / 'runs' / '**' / 'config.json'), recursive=True):
            if f'/runs/{f}/' not in c and f'/cohortA/{f}/' not in c:
                continue
            cfg = json.load(open(c))
            k = f"{f}|{cfg.get('world')}"
            e = res.setdefault(k, dict(complete=0, found=0, seeds=[], dirs=set()))
            e['found'] += 1
            if os.path.exists(os.path.join(os.path.dirname(c), 'ckpt_final.pt')):
                e['complete'] += 1
                e['seeds'].append(int(cfg.get('seed', -1)))
            e['dirs'].add(str(Path(c).parents[1]))
    for e in res.values():
        e['seeds'] = sorted(e['seeds'])
        e['dirs'] = sorted(e['dirs'])[:3]
    with open(a.out, 'x') as fo:
        json.dump(res, fo, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('worlds'); s.add_argument('--files', nargs='+', required=True); s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('stats'); s.add_argument('--worlds', type=Path, required=True); s.add_argument('--out', type=Path, required=True)
    s.add_argument('--min-multi', type=float, default=0.5, help='skip latents aliasing fewer states (entered, exited, visit_ended)')
    s.add_argument('--max-n', type=int, default=8000, help='skip worlds with more states (the L32 lagged worlds, N 22,340)')
    s = sub.add_parser('nets'); s.add_argument('--root', type=Path, required=True); s.add_argument('--files', nargs='+', required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    dict(worlds=stage_worlds, stats=stage_stats, nets=stage_nets)[a.stage](a)


if __name__ == '__main__':
    main()
