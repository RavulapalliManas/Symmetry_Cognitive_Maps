"""Ledger section 98, test 1: does the optimiser cause the cross-mode slowdown of section 39 A3?
Run from ~/symm/repo on cpu-angad: python t1_optimizer.py OUT.csv
For each optimiser (rmsprop: stored networks; sgd and adam: t1_20261126) and seed 20-24, the raised-weight arm (L) minus
the original arm at 80,000 updates: A3 = mean gain change of modes with cue share < 0.05 (belief_modes.a3_stat), the cue-mode
change (share >= 0.2), and the hold ratio rho (ext_score.rho_of against the registered ideal of latch/extended).
Known answer: the stored rmsprop A3 over seeds 23-31 must equal section 39 (wall -0.069) in the primary window.
Peak: one gain file at a time, under 50 MB."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.home() / 'symm/repo'))
from project7_retention.analysis.manifold import belief_modes as bm
from project7_retention.analysis.weights import ext_score as es

R = Path.home() / 'symm/results/project7'; M = R / 'manifold_20261123/A'; T = R / 't1_20261126'; W = 'y3_wall_n1_r1'
NETS = dict(rmsprop=(M / 'nets2', 'orig', 'L'), sgd=(T / 'A/nets_t1', 'sgd_orig', 'sgd_L'), adam=(T / 'A/nets_t1', 'adam_orig', 'adam_L'))
RHO = dict(rmsprop=('rms_orig', 'rms_L'), sgd=('sgd_orig', 'sgd_L'), adam=('adam_orig', 'adam_L'))
ideal = json.loads((R / 'weights_20261121/latch/extended/parts_all' / f'{W}_s9000_cTinf.json').read_text())
med = json.loads((R / 'weights_20261121/latch/extended' / f'oracle_all_{W}.json').read_text())['required_lag']['median']


def g(d, pre, s, w):
    z = np.load(d / f'{pre}_{W}_s{s}_c80000.npz'); return bm.gain(z['num' + w], z['den' + w])


rows = []
for w in ('0', '3'):
    B = bm.basis(M, W, w); cue = B['ok'] & (B['share'] >= 0.2)
    chk = [bm.a3_stat(g(M / 'nets2', 'L', s, w), g(M / 'nets2', 'orig', s, w), B['share'], B['s2'], B['ok'])['mean'] for s in range(23, 32)]
    print('known answer, window', w, 'rmsprop A3 seeds 23-31 mean', round(float(np.mean(chk)), 4), flush=True)
    for opt, (d, po, pl) in NETS.items():
        for s in range(20, 25):
            go, gl = g(d, po, s, w), g(d, pl, s, w); a3 = bm.a3_stat(gl, go, B['share'], B['s2'], B['ok'])
            r = dict(window=w, optimizer=opt, seed=s, a3_mean=a3['mean'], a3_var_weighted=a3['var_weighted'], a3_n=a3['n'],
                     cue_change=float((gl - go)[cue].mean()), cue_n=int(cue.sum()), gain_orig_other=float(go[B['ok'] & (B['share'] < 0.05)].mean()))
            if w == '0':
                ro, rl = RHO[opt]
                r['rho_orig'] = es.rho_of(T / f'rho_{ro}/parts_all/{W}_s{s}_c80000.json', ideal, med)
                r['rho_L'] = es.rho_of(T / f'rho_{rl}/parts_all/{W}_s{s}_c80000.json', ideal, med)
            rows.append(r)
pd.DataFrame(rows).to_csv(sys.argv[1], index=False); print(pd.DataFrame(rows).groupby(['window', 'optimizer']).mean(numeric_only=True).round(4).to_string())
