#!/usr/bin/env python3
"""L1b: GRU with pRNN_th's k=5 rollout against the L1 next-step GRU (same seeds 20-24, same init seeds).

Reads  <results>/L1b/{pb,c1,e1}/gruk5_trained_<hd>_seed_<NN>.csv     (l1b_cpu_pipeline.sh)
       <results>/l1_networks.csv rows arch == gru                     (L1 next-step GRU and untrained GRU)
       <runs>/L1b_gruk5/s2/<hd>/seed_<NN>/training_log.json
       <results>/L1b/init_hash_check.txt                               (untrained GRU-k5 == untrained L1 GRU?)
Writes <results>/L1b/l1b_networks.csv, l1b_summary.csv, l1b_verdicts.txt, l1b_loss_curves.png.
Verdict rules: PREDICTIONS_L1b_20261004T030036Z.txt. Every number comes from these files; n is counted.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

MODES = ('full', 'parity', 'axis', 'const')
METRICS = ('phase_block', 'leak_1', 'transfer_0', 'e1_max_hidden_diff', 'e1_acc_mirror', 'e1_acc_block',
           'selected_step', 'selected_val_loss', 'val_next_step_at_selected')


def one_row(path):
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 1, path
    return rows[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--runs', required=True)
    a = ap.parse_args()
    res, runs = Path(a.results), Path(a.runs)
    out_dir = res / 'L1b'

    nets = []
    for pb in sorted((out_dir / 'pb').glob('gruk5_trained_*.csv')):
        hd, seed = pb.stem[len('gruk5_trained_'):].split('_seed_')
        r = {'objective': 'k5_rollout', 'trained': 'trained', 'hd_mode': hd, 'seed': int(seed)}
        p = one_row(pb)
        assert p['hd_mode'] == hd and int(p['seed']) == int(seed)
        r['phase_block'] = float(p['phase_block'])
        c = one_row(out_dir / 'c1' / pb.name)
        r['leak_1'], r['transfer_0'] = float(c['leak_1']), float(c['transfer_0'])
        e = one_row(out_dir / 'e1' / pb.name)
        assert e['hd_mode'] == hd
        for k in ('max_hidden_diff', 'acc_mirror', 'acc_block'):
            r[f'e1_{k}'] = float(e[k])
        L = json.load(open(runs / 'L1b_gruk5' / 's2' / hd / f'seed_{int(seed):02d}' / 'training_log.json'))
        assert L['meta']['objective'] == 'k5_rollout'
        r['n_steps'] = L['meta']['n_steps']
        r['selected_step'] = L['selected_step']
        r['selected_val_loss'] = L['selected_val_loss']
        r['val_next_step_at_selected'] = L['val_loss_next_step'][L['val_steps'].index(L['selected_step'])]
        nets.append(r)
    for r0 in csv.DictReader(open(res / 'l1_networks.csv')):
        if r0['arch'] != 'gru':
            continue
        r = {'objective': 'next_step', 'trained': r0['trained'], 'hd_mode': r0['hd_mode'], 'seed': int(r0['seed'])}
        for m in ('phase_block', 'leak_1', 'transfer_0', 'e1_max_hidden_diff', 'e1_acc_mirror', 'e1_acc_block',
                  'selected_step', 'selected_val_loss', 'n_steps'):
            if r0.get(m) not in (None, ''):
                r[m] = float(r0[m])
        if r['trained'] == 'trained':
            r['val_next_step_at_selected'] = r.get('selected_val_loss')
        nets.append(r)

    fields = ['objective', 'trained', 'hd_mode', 'seed', 'n_steps'] + list(METRICS)
    with open(out_dir / 'l1b_networks.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(nets)

    g = defaultdict(list)
    for r in nets:
        g[(r['objective'], r['trained'], r['hd_mode'])].append(r)
    summ, lines = [], []
    for key in sorted(g, key=lambda k: (k[1] != 'trained', k[0], MODES.index(k[2]))):
        rs = g[key]
        row = dict(zip(('objective', 'trained', 'hd_mode'), key))
        for m in METRICS:
            v = np.array([r[m] for r in rs if m in r], float)
            row[f'{m}_n'] = len(v)
            if len(v):
                row[f'{m}_mean'], row[f'{m}_min'], row[f'{m}_max'] = v.mean(), v.min(), v.max()
        summ.append(row)
    sf = ['objective', 'trained', 'hd_mode'] + [f'{m}_{s}' for m in METRICS for s in ('mean', 'min', 'max', 'n')]
    with open(out_dir / 'l1b_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sf, extrasaction='ignore'); w.writeheader(); w.writerows(summ)

    fmt = lambda rs, m: (lambda v: f'{v.mean():.3f} [{v.min():.3f}, {v.max():.3f}] n={len(v)}')(
        np.array([r[m] for r in rs if m in r], float)) if any(m in r for r in rs) else '-'
    lines.append('trained GRU, phase_block | leak_1, mean [min, max], n')
    for hd in MODES:
        for obj in ('next_step', 'k5_rollout'):
            rs = g.get((obj, 'trained', hd), [])
            lines.append(f'  {hd:6s} {obj:10s} pb {fmt(rs, "phase_block")} | leak_1 {fmt(rs, "leak_1")}'
                         f' | transfer_0 {fmt(rs, "transfer_0")}')
    k5 = {(r['hd_mode'], r['seed']): r for r in g.get(('k5_rollout', 'trained', 'parity'), [])}
    nx = {(r['hd_mode'], r['seed']): r for r in g.get(('next_step', 'trained', 'parity'), [])}
    par = [k5[k]['phase_block'] for k in sorted(k5)]
    n_hi = sum(v >= 0.93 for v in par)
    verdict = ('SUPPORTS (rollout explains the lift)' if n_hi >= 4 else
               'AGAINST' if np.mean(par) <= 0.905 else 'PARTIAL')
    lines.append(f'MAIN parity GRU-k5 phase_block: {n_hi}/{len(par)} seeds >= 0.93; mean {np.mean(par):.3f} -> {verdict}')
    lines.append('  paired by seed (k5 - next_step), parity phase_block: ' + ', '.join(
        f's{k[1]} {k5[k]["phase_block"] - nx[k]["phase_block"]:+.3f}' for k in sorted(k5) if k in nx))
    fold = [r for r in nets if r['objective'] == 'k5_rollout' and r['hd_mode'] in ('axis', 'const')]
    bad = [r for r in fold if not (r['e1_max_hidden_diff'] == 0 and r['e1_acc_mirror'] == 0.5
                                   and 0.45 <= r['phase_block'] <= 0.55 and 0.8 <= r['leak_1'] <= 1.2)]
    lines.append(f'CONTROL (b) axis/const fold + mirror identity: {len(fold) - len(bad)}/{len(fold)} hold'
                 + ''.join(f'\n    FAIL {r["hd_mode"]} seed {r["seed"]}' for r in bad))
    hc = out_dir / 'init_hash_check.txt'
    un = [r for r in nets if r['objective'] == 'next_step' and r['trained'] == 'untrained'
          and r['hd_mode'] in ('full', 'parity')]
    lines.append(f'CONTROL (c) untrained full/parity phase_block < 0.9: {sum(r["phase_block"] < 0.9 for r in un)}/{len(un)}'
                 f' (L1 untrained GRU; identical to untrained GRU-k5 if: '
                 f'{hc.read_text().strip() if hc.exists() else "HASH CHECK MISSING"})')
    txt = '\n'.join(lines)
    (out_dir / 'l1b_verdicts.txt').write_text(txt + '\n')
    print(txt)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
        for j, hd in enumerate(MODES):
            for s in range(20, 25):
                L = json.load(open(runs / 'L1b_gruk5' / 's2' / hd / f'seed_{s:02d}' / 'training_log.json'))
                ax[0, j].plot(L['val_steps'], L['val_loss'], lw=1)
                ax[0, j].plot(L['selected_step'], L['selected_val_loss'], 'k|', ms=12)
                ax[1, j].plot(L['val_steps'], L['val_loss_next_step'], lw=1)
            ax[0, j].set_title(f'GRU-k5 / {hd}'); ax[0, j].set_yscale('log'); ax[1, j].set_yscale('log')
            ax[1, j].set_xlabel('training step')
        ax[0, 0].set_ylabel('val loss, k5 objective'); ax[1, 0].set_ylabel('val loss, next-step')
        fig.suptitle('L1b validation loss (256 held-out trajectories); | = selected checkpoint')
        fig.tight_layout(); fig.savefig(out_dir / 'l1b_loss_curves.png', dpi=110)
    except ImportError:
        pass


if __name__ == '__main__':
    main()
