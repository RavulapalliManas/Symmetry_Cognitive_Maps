#!/usr/bin/env python3
"""Follow-up table (exploratory, 22 Nov 2026): per network, the class-mean latent code by lag and the readout alignment
(interp.py) beside the causal rho at the required median lag (latch/extended/extended_score.json; latch/arms/*/
ideal_table.json per_network). Writes interp_20261122/followup/followup_table.json and prints one row per network.

relE_b = latent_energy_h x max(split-half cos, 0) at lag bin b, divided by the same at lag 1 (only when the lag-1
split-half >= 0.3, else NaN) and, separately, by the same at lag 0 (the cue step)."""
import json
import os
import sys

import numpy as np

R = '/home/manasvenkatasairavulapalli/symm/results/project7'
I = R + '/interp_20261122'
L = R + '/weights_20261121/latch'


def rel(d, b, ref):
    pb = {r['bin']: r for r in d['per_bin']}
    r0 = pb.get(ref, {})
    e0, s0 = r0.get('latent_energy_h'), r0.get('split_half_cos')
    e, s = pb.get(b, {}).get('latent_energy_h'), pb.get(b, {}).get('split_half_cos')
    if None in (e0, s0, e, s) or s0 < 0.3:
        return np.nan
    return e * max(s, 0) / (e0 * s0)


def row(d, f, rho):
    pb = {r['bin']: r for r in d['per_bin']}
    return dict(file=f, rho=rho, kQ=d['subspaces']['kQ'], sh_lag0=pb.get(0, {}).get('split_half_cos'),
                sh_lag1=pb.get(1, {}).get('split_half_cos'),
                relE5_l1=rel(d, 5, 1), relE9_l1=rel(d, 9, 1), relE17_l1=rel(d, 17, 1),
                relE1_l0=rel(d, 1, 0), relE5_l0=rel(d, 5, 0), relE9_l0=rel(d, 9, 0), relE17_l0=rel(d, 17, 0),
                readout=d.get('readout', {}).get('spearman_WoutQ_vs_dO'), script=d['script_sha256'][:8])


def main():
    ext = json.load(open(L + '/extended/extended_score.json'))['networks']
    rho_ext = {(n['world'], n['seed'], c): n[f'rho_{c}'] for n in ext for c in ('80000', '160000', '320000')}
    rho_arm = {}
    for a in ('L', 'E', 'orig'):
        for p in json.load(open(f'{L}/arms/{a}/ideal_table.json'))['per_network']:
            rho_arm[(a, p['world'], p['seed'])] = p['rho_at_median']
    rows = []
    for w in ('y3_wall_n1_r1', 'y3_odour_n1_r1'):
        for s in (20, 21, 22):
            f = f'{I}/net/{w}_s{s}_c80000.json'
            if not os.path.exists(f):
                f = f'{I}/net_mac/{w}_s{s}_c80000.json'          # computed on the Mac (torch 2.6)
            rows.append(dict(arm='original', world=w, seed=s, step='80000', **row(json.load(open(f)), f, rho_arm.get(('orig', w, s)))))
            for c in ('80000', '160000', '320000'):
                f = f'{I}/followup/ext/net/{w}_s{s}_c{c}.json'
                if os.path.exists(f):
                    rows.append(dict(arm='extended', world=w, seed=s, step=c, **row(json.load(open(f)), f, rho_ext.get((w, s, c)))))
            for a, sub in (('L', 'armL'), ('E', 'armE')):
                f = f'{I}/followup/{sub}/net/{w}_s{s}_c80000.json'
                if os.path.exists(f):
                    rows.append(dict(arm=a, world=w, seed=s, step='80000', **row(json.load(open(f)), f, rho_arm.get((a, w, s)))))
    json.dump(rows, open(I + '/followup/followup_table.json', 'w'), indent=1, default=float)
    keys = ['rho', 'readout', 'relE5_l1', 'relE9_l1', 'relE17_l1', 'relE1_l0', 'relE9_l0', 'sh_lag1', 'kQ']
    print('arm world seed step | ' + ' '.join(keys))
    for r in rows:
        v = ' '.join('%.3f' % r[k] if isinstance(r[k], float) and np.isfinite(r[k]) else str(r[k]) for k in keys)
        print(r['arm'], r['world'][:8], r['seed'], r['step'], '|', v)


if __name__ == '__main__':
    main()
