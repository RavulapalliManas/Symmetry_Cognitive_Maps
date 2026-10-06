#!/usr/bin/env python3
"""Door distance x lag cut of the K2 decode (program/round6_review/PREDICTIONS_k2_door_20261006.md, D1-D3).

Input: a bisim_predictions.npz from bisimulation_k.py --part decode (per-state path-held-out decoder labels for each
network and for the memoryless code 'mem_logit', plus room, dist, since_last, d5, tid). No model is loaded.

Per state: excess = 1[network label == room] - 1[memoryless label == room]. Per network and cell (lag bin x door
group [x realized d5]), mean excess and n. near = door distance <= 2, far = >= 5.
Validation before any network is scored (aborts on failure):
  V1 gt_room_all (room code on every state) must give excess > 0.3 in every lag x door cell with n >= 50;
  V2 a synthetic door-keeper code (true room where dist <= 2, memoryless label elsewhere) must give
     near - far >= 0.3 at lag > 20 (D1 detects a real door effect);
  V3 gt_room_d5 (room code only where realized d5 = 1) must give d5=1 - d5=0 >= 0.3 at lag > 20, dist <= 2
     (the D3 contrast detects a real d5 effect).
Peak memory: a handful of (n_states,) int8/int64 vectors; n_states = 150,000 -> < 20 MB.

usage: k2_door_lag.py --npz FILE --out DIR [--networks seed_20,...]  (default: every key that is not metadata/null)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

META = {'tid', 't', 'room', 'cells', 'dist', 'since_last', 'since_first', 'd1', 'd3', 'd5', 'd10', 'd20',
        'mem_logit', 'gt_room_all', 'gt_room_d5'}
LAGS = (('6-10', 6, 10), ('11-20', 11, 20), ('>20', 21, 10 ** 6))
DOORS = (('near', 0, 2), ('mid', 3, 4), ('far', 5, 99))


def cells(z, pred):
    room, dist, lag, d5 = z['room'], z['dist'], z['since_last'], z['d5']
    ex = (pred == room).astype(float) - (z['mem_logit'] == room).astype(float)
    out = {}
    for ln, l0, l1 in LAGS:
        ml = (lag >= l0) & (lag <= l1)
        for dn, d0, d1 in DOORS:
            md = ml & (dist >= d0) & (dist <= d1)
            out[(ln, dn, 'all')] = (float(ex[md].mean()) if md.any() else np.nan, int(md.sum()))
            for v in (0, 1):
                mv = md & (d5 == v)
                out[(ln, dn, f'd5={v}')] = (float(ex[mv].mean()) if mv.any() else np.nan, int(mv.sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--networks', default=None)
    a = ap.parse_args()
    z = dict(np.load(a.npz))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    nets = a.networks.split(',') if a.networks else [k for k in z if k not in META and not k.startswith('path')]

    # validation
    c = cells(z, z['gt_room_all'])
    bad = [k for k, (m, n) in c.items() if k[2] == 'all' and n >= 50 and not m > 0.3]
    assert not bad, f'V1 failed: {bad}'
    keeper = np.where(z['dist'] <= 2, z['room'], z['mem_logit'])
    c = cells(z, keeper)
    v2 = c[('>20', 'near', 'all')][0] - c[('>20', 'far', 'all')][0]
    assert v2 >= 0.3, f'V2 failed: {v2}'
    c = cells(z, z['gt_room_d5'])
    v3 = c[('>20', 'near', 'd5=1')][0] - c[('>20', 'near', 'd5=0')][0]
    assert v3 >= 0.3, f'V3 failed: {v3}'
    print(f'validation passed: V2 near-far {v2:.3f}, V3 d5 contrast {v3:.3f}')

    rows, per = [], {}
    for net in nets:
        c = cells(z, z[net])
        per[net] = c
        for (ln, dn, g), (m, n) in c.items():
            rows.append(dict(network=net, lag=ln, door=dn, group=g, mean_excess=m, n=n))
    with open(out / 'k2_door_lag_cells.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    def contrast(fn):
        v = np.array([fn(per[n]) for n in nets])
        v = v[np.isfinite(v)]
        k = int((v > 0).sum())
        p_w = float(wilcoxon(v).pvalue) if len(v) >= 5 and np.any(v != 0) else np.nan
        return dict(n_networks=len(v), mean=float(v.mean()), min=float(v.min()), max=float(v.max()),
                    n_positive=k, sign_test_p=float(binomtest(k, len(v)).pvalue), wilcoxon_p=p_w)

    lines = [f'networks: {len(nets)} ({",".join(nets)})', f'validation V2 = {v2:.3f}, V3 = {v3:.3f}']
    res = {}
    res['D1 near-far, lag>20'] = contrast(lambda c: c[('>20', 'near', 'all')][0] - c[('>20', 'far', 'all')][0])
    for g in ('near', 'far'):
        res[f'D2 {g}: (6-10) - (11-20)'] = contrast(lambda c, g=g: c[('6-10', g, 'all')][0] - c[('11-20', g, 'all')][0])
        res[f'D2 {g}: (11-20) - (>20)'] = contrast(lambda c, g=g: c[('11-20', g, 'all')][0] - c[('>20', g, 'all')][0])
    res['D3 d5=1 - d5=0, lag>20, near'] = contrast(
        lambda c: c[('>20', 'near', 'd5=1')][0] - c[('>20', 'near', 'd5=0')][0])
    for k, r in res.items():
        lines.append(f'{k}: ' + ', '.join(f'{a}={b:.4g}' if isinstance(b, float) else f'{a}={b}' for a, b in r.items()))
    n0 = nets[0]
    lines.append('state counts (first network; identical for all, same states): ' + ', '.join(
        f'{ln}/{dn}/{g}={per[n0][(ln, dn, g)][1]}' for ln, _, _ in LAGS for dn, _, _ in DOORS for g in ('all', 'd5=1')))
    for ln, _, _ in LAGS:
        for dn, _, _ in DOORS:
            v = [per[n][(ln, dn, 'all')][0] for n in nets]
            lines.append(f'mean excess lag {ln} door {dn}: {np.nanmean(v):.3f} (networks {np.nanmin(v):.3f} to {np.nanmax(v):.3f})')
    (out / 'k2_door_lag_summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
