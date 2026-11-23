#!/usr/bin/env python3
"""World-build check of the partitioned fourfold arenas (pomdp/partition_worlds.py; parent decision, 22 Nov 2026), before
any training. Per world, on held-out paths 1,400-2,399 (bridge.paths HELDOUT_STREAM, T = 200, observations batch 0,
random-walk oracle WALK, latent quarter_turn), as hold_env.py and hold_entropy.py:
  cue_rate       steps with oracle kl > 0.01 nats per multi-class step
  bits_event     mean kl (bits) over those steps
  required lag   lag_discriminating at anchors (multi-class, lag >= 1, value[5] > 1e-12): median, p90
  quadrant dwell runs of the quadrant of the pose (off-axis cells; an axis cell keeps the previous quadrant): completed
                 runs' median, mean; changes per step. The registered quarter_turn label is the orbit phase, whose
                 boundaries run along diagonals, so its own dwell depends on the labelling; the quadrant is the
                 labelling whose boundaries the partition blocks.
  bound          mean oracle posterior of the true quarter_turn value over all steps
  H(L'|L,A,B)    as hold_entropy.py (tracking is deterministic given the latent, the action and the alias class)
Targets (hold_env.py on the original worlds): wall cue rate 0.0231, bits/event 0.271, required median 14; odour
0.0169, 0.304, 23. Pass rules (fixed before any partition world was measured; parent's draft): cue rate and bits/event
within +-25% of the target; rare variant quadrant dwell median >= 3 x its own required median; frequent variant quadrant
dwell median within +-30% of the original world's; bound within 0.05 of the original world's; H(L'|L,A,B) < 0.01 bits.
CLI: partition_check.py --spec NAME:SENSE_TAG:DOOR_WIDTH:DOOR_OFFSET[:KEY=VALUE,...] ... --out FILE.jsonl
     (one row per world; resumes; the optional KEY=VALUE pairs override sense parameters of the tag, floats)
Peak memory: 25-path oracle batches and the sampled paths: under 1.0 GB.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import hold_entropy as he

START, N_PATHS, T, BATCH = 1400, 1000, 200, 25
PRED = Path('project7_retention/predictions/Y3.json')


def quadrant_runs(cells_path):
    """cells_path: (n, T+1, 2) (col, row). Completed run lengths of the quadrant and the change rate."""
    runs, changes, steps = [], 0, 0
    for path in cells_path:
        c, r = path[:, 0], path[:, 1]
        off = ~(np.isin(c, (9, 10)) | np.isin(r, (9, 10)))
        q = np.where(off, (c > 9).astype(int) * 2 + (r > 9).astype(int), -1)
        cur = None
        seq = []
        for v in q:
            if v >= 0:
                cur = v
            seq.append(-1 if cur is None else cur)
        seq = np.array(seq)
        seq = seq[seq >= 0]
        ch = np.flatnonzero(seq[1:] != seq[:-1]) + 1
        changes += len(ch)
        steps += max(len(seq) - 1, 0)
        runs += list(np.diff(ch))
    return np.asarray(runs), changes / max(steps, 1)


def world_row(name, sense_tag, dw, do, override=None):
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp import partition_worlds as pw
    from project7_retention.pomdp.calibrate import WALK
    from project7_retention.pomdp.lagged import chunk_for
    from project7_retention.training import bridge
    p = dict(json.load(open(PRED))['entries'][sense_tag]['document']['params'])
    p.pop('family')
    p.update(override or {})
    w = pw.make_partition_arena(dw, do, **p)
    lat = 'quarter_turn'
    Lt = w.latents[lat]
    size = np.bincount(np.asarray(Lt.base))
    kl, ld, v5, bound, sts, acs = [], [], [], [], [], []
    for lo in range(START, START + N_PATHS, BATCH):
        st, ac = bridge.paths(w, BATCH, T, (bridge.HELDOUT_STREAM,), start=lo)
        obs = w.observe(st, ac, bridge.HELDOUT_STREAM, batch=0)
        r = oracle.run(w, WALK, st, obs, latents=[lat], ks=(1, 5), chunk=chunk_for(w.N))[lat]
        kl.append(np.asarray(r['kl'], float)); ld.append(np.asarray(r['lag_discriminating']))
        v5.append(np.asarray(r['value'][5], float)); bound.append(np.asarray(r['bound'], float))
        sts.append(st); acs.append(np.asarray(ac))
        del r, obs
    kl, ld, v5, bound, st = map(np.concatenate, (kl, ld, v5, bound, sts))
    ac = np.concatenate(acs)
    multi = size[np.asarray(Lt.base)[st]] >= 2
    ev = (kl > 0.01) & multi
    anchors = multi & (ld >= 1) & (v5 > 1e-12)
    runs, qrate = quadrant_runs(w.pose[st][..., :2])
    lab, base = np.asarray(Lt.label), np.asarray(Lt.base)
    s0, s1 = st[:, :-1].ravel(), st[:, 1:].ravel()
    a = ac.reshape(len(st), -1)[:, :T].ravel()
    keep = (size[base[s0]] >= 2) & (size[base[s1]] >= 2)
    return dict(name=name, sense_tag=sense_tag, door_width=dw, door_offset=do, N=int(w.N), spec_hash=w.spec_hash(),
                params=w.params, cue_rate=float(ev.sum() / max(multi.sum(), 1)),
                bits_event=float(kl[ev].mean() / math.log(2)) if ev.any() else None,
                required_median=float(np.median(ld[anchors])) if anchors.any() else None,
                required_p90=float(np.percentile(ld[anchors], 90)) if anchors.any() else None, n_anchors=int(anchors.sum()),
                quadrant_dwell_median=float(np.median(runs)) if len(runs) else None,
                quadrant_dwell_mean=float(runs.mean()) if len(runs) else None, quadrant_change_rate=float(qrate),
                n_quadrant_runs=int(len(runs)), bound_mean=float(bound.mean()),
                H_given_L_A_B=he.cond_entropy(lab[s1][keep], lab[s0][keep], a[keep], base[s0][keep]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    x = ap.parse_args()
    done = {json.loads(l)['name'] for l in open(x.out)} if x.out.exists() else set()
    for s in x.spec:
        name, tag, dw, do, *ov = s.split(':')
        if name in done:
            continue
        override = {k: float(v) for k, v in (kv.split('=') for kv in ov[0].split(','))} if ov else {}
        t0 = time.time()
        row = world_row(name, tag, int(dw), int(do), override)
        row['override'] = override
        row['seconds'] = round(time.time() - t0, 1)
        row['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        with open(x.out, 'a') as f:
            f.write(json.dumps(row, default=float) + '\n')
        print(json.dumps({k: row[k] for k in row if k not in ('params',)}, default=float), flush=True)


if __name__ == '__main__':
    main()
