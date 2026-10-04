#!/usr/bin/env python3
"""L1: collect the per-network CSVs written by l1_adapter_run.py and the training logs into
  l1_networks.csv      one row per network (trained and untrained)
  l1_summary.csv       arch x trained x hd: mean [min, max] and n of every metric
  l1_loss_curves.csv   long format: arch, hd, seed, kind (train/val), step, loss
  l1_verdicts.txt      P1-P4 of PREDICTIONS_20261003T175327Z.txt, network by network
  l1_loss_curves.png   validation loss per arch x encoding, every seed, selected (early-stopping) step marked
  l1_last_step.csv     SENSITIVITY: last-step (30,000) weights for parity (all archs) and transformer full
  l1_layers.csv        EXPLORATORY: transformer residual stream after block K (layers/{pb,c1}/<tag>_L<K>.csv)
Every number comes from a CSV or JSON on disk; n is counted from the rows.

Layout read: <results>/{pb,c1,e1}/<arch>_<trained|untrained>_<hd>_seed_<NN>.csv and
<runs>/L1_<arch>/s2/<hd>/seed_<NN>/training_log.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARCHS = ('gru', 'lstm', 'transformer')
MODES = ('full', 'parity', 'axis', 'const')


def one_row(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1, f'{path}: {len(rows)} rows'
    return rows[0]


def plateau(steps, vals):
    """Relative drop of the validation loss over the last quarter of training."""
    steps, vals = np.asarray(steps), np.asarray(vals)
    if len(steps) < 3:
        return float('nan')
    v75 = vals[np.argmin(np.abs(steps - 0.75 * steps[-1]))]
    return float((v75 - vals[-1]) / vals[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--runs', required=True)
    a = ap.parse_args()
    res, runs = Path(a.results), Path(a.runs)

    nets, curves = [], []
    for pb in sorted((res / 'pb').glob('*.csv')):
        tag = pb.stem
        arch, trained, rest = tag.split('_', 2)
        hd, seed = rest.split('_seed_')
        r = {'arch': arch, 'trained': trained, 'hd_mode': hd, 'seed': int(seed)}
        p = one_row(pb)
        assert p['hd_mode'] == hd and int(p['seed']) == int(seed), tag
        r['phase_block'] = float(p['phase_block'])
        r['phase_orbit'] = float(p['phase_orbit'])
        c1 = res / 'c1' / f'{tag}.csv'
        if c1.exists():
            c = one_row(c1)
            for k in ('transfer_0', 'transfer_1', 'leak_1'):
                r[k] = float(c[k])
        e1 = res / 'e1' / f'{tag}.csv'
        if e1.exists():
            e = one_row(e1)
            assert e['hd_mode'] == hd, tag
            for k in ('max_act_diff', 'max_hidden_diff', 'acc_block', 'acc_mirror'):
                r[f'e1_{k}'] = float(e[k])
        log = runs / f'L1_{arch}' / 's2' / hd / f'seed_{int(seed):02d}' / 'training_log.json'
        if trained == 'trained' and log.exists():
            L = json.load(open(log))
            r['n_steps'] = L['meta']['n_steps']
            r['selected_step'] = L['selected_step']
            r['selected_val_loss'] = L['selected_val_loss']
            r['val_loss_init'] = L['val_loss'][0]
            r['val_loss_final'] = L['val_loss'][-1]
            r['copy_last_frame_mse'] = L['meta']['copy_last_frame_val_mse']
            r['val_drop_last_quarter'] = plateau(L['val_steps'], L['val_loss'])
            for s, v in zip(L['steps'], L['train_loss']):
                curves.append((arch, hd, int(seed), 'train', s, v))
            for s, v in zip(L['val_steps'], L['val_loss']):
                curves.append((arch, hd, int(seed), 'val', s, v))
        nets.append(r)

    fields = ['arch', 'trained', 'hd_mode', 'seed', 'phase_block', 'phase_orbit', 'leak_1', 'transfer_0',
              'transfer_1', 'e1_max_act_diff', 'e1_max_hidden_diff', 'e1_acc_block', 'e1_acc_mirror',
              'n_steps', 'selected_step', 'selected_val_loss', 'val_loss_init', 'val_loss_final', 'copy_last_frame_mse', 'val_drop_last_quarter']
    with open(res / 'l1_networks.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(nets)
    with open(res / 'l1_loss_curves.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['arch', 'hd_mode', 'seed', 'kind', 'step', 'loss']); w.writerows(curves)

    groups = defaultdict(list)
    for r in nets:
        groups[(r['arch'], r['trained'], r['hd_mode'])].append(r)
    metrics = fields[4:]
    summ = []
    for (arch, trained, hd), rs in sorted(groups.items(),
                                          key=lambda kv: (ARCHS.index(kv[0][0]), kv[0][1], MODES.index(kv[0][2]))):
        row = {'arch': arch, 'trained': trained, 'hd_mode': hd}
        for m in metrics:
            v = np.array([r[m] for r in rs if m in r], float)
            row[f'{m}_n'] = len(v)
            if len(v):
                row[f'{m}_mean'], row[f'{m}_min'], row[f'{m}_max'] = v.mean(), v.min(), v.max()
        summ.append(row)
    sf = ['arch', 'trained', 'hd_mode'] + [f'{m}_{s}' for m in metrics for s in ('mean', 'min', 'max', 'n')]
    with open(res / 'l1_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sf, extrasaction='ignore'); w.writeheader(); w.writerows(summ)

    out = []
    tr = [r for r in nets if r['trained'] == 'trained']
    un = [r for r in nets if r['trained'] == 'untrained']
    fold = [r for r in nets if r['hd_mode'] in ('axis', 'const')]
    p1 = [r for r in fold if 'e1_max_hidden_diff' in r]
    bad = [r for r in p1 if not (r['e1_max_hidden_diff'] == 0 and r['e1_acc_mirror'] == 0.5)]
    out.append(f'P1 axis/const mirror identity (trained+untrained): {len(p1) - len(bad)}/{len(p1)} hold')
    for arch in ARCHS:
        f2 = [r for r in tr if r['arch'] == arch and r['hd_mode'] in ('axis', 'const')]
        b2 = [r for r in f2 if not (0.45 <= r['phase_block'] <= 0.55 and 0.8 <= r.get('leak_1', np.nan) <= 1.2)]
        out.append(f'P2 {arch} fold (axis, const): {len(f2) - len(b2)}/{len(f2)} hold'
                   + ''.join(f'\n    FAIL {r["hd_mode"]} seed {r["seed"]}: phase_block {r["phase_block"]:.4f} '
                             f'leak_1 {r.get("leak_1", float("nan")):.4f}' for r in b2))
        f3 = [r for r in tr if r['arch'] == arch and r['hd_mode'] in ('full', 'parity')]
        b3 = [r for r in f3 if not (r['phase_block'] > 0.9 and abs(r.get('leak_1', np.nan)) < 0.1)]
        out.append(f'P3 {arch} lift (full, parity): {len(f3) - len(b3)}/{len(f3)} hold'
                   + ''.join(f'\n    FAIL {r["hd_mode"]} seed {r["seed"]}: phase_block {r["phase_block"]:.4f} '
                             f'leak_1 {r.get("leak_1", float("nan")):.4f}' for r in b3))
        f4 = [r for r in un if r['arch'] == arch and r['hd_mode'] in ('full', 'parity')]
        b4 = [r for r in f4 if not r['phase_block'] < 0.9]
        out.append(f'P4 {arch} untrained full/parity phase_block < 0.9: {len(f4) - len(b4)}/{len(f4)} hold')
    layers = []
    for pb in sorted((res / 'layers' / 'pb').glob('*.csv')):
        tag, layer = pb.stem.rsplit('_L', 1)
        arch, trained, rest = tag.split('_', 2)
        hd, seed = rest.split('_seed_')
        r = {'arch': arch, 'trained': trained, 'hd_mode': hd, 'seed': int(seed), 'layer': int(layer),
             'phase_block': float(one_row(pb)['phase_block'])}
        c1 = res / 'layers' / 'c1' / pb.name
        if c1.exists():
            c = one_row(c1)
            r |= {k: float(c[k]) for k in ('transfer_0', 'transfer_1', 'leak_1')}
        layers.append(r)
    if layers:
        lf = ['arch', 'trained', 'hd_mode', 'seed', 'layer', 'phase_block', 'transfer_0', 'transfer_1', 'leak_1']
        with open(res / 'l1_layers.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=lf); w.writeheader(); w.writerows(layers)
        lg = defaultdict(list)
        for r in layers:
            lg[(r['trained'], r['hd_mode'], r['layer'])].append(r)
        out.append('EXPLORATORY transformer layer-wise (mean [min, max], n):')
        for (trained, hd, layer), rs in sorted(lg.items()):
            line = f'  {trained:9s} {hd:6s} L{layer}'
            for m in ('phase_block', 'leak_1', 'transfer_0'):
                v = np.array([r[m] for r in rs if m in r])
                if len(v):
                    line += f'  {m} {v.mean():.3f} [{v.min():.3f}, {v.max():.3f}] n={len(v)}'
            out.append(line)

    last = []
    for pb in sorted((res / 'last' / 'pb').glob('*.csv')):
        arch, _, rest = pb.stem.split('_', 2)
        hd, seed = rest.split('_seed_')
        r = {'arch': arch, 'weights': 'last_step_30000', 'hd_mode': hd, 'seed': int(seed),
             'phase_block': float(one_row(pb)['phase_block'])}
        c1 = res / 'last' / 'c1' / pb.name
        if c1.exists():
            c = one_row(c1)
            r |= {k: float(c[k]) for k in ('transfer_0', 'transfer_1', 'leak_1')}
        last.append(r)
    if last:
        lf = ['arch', 'weights', 'hd_mode', 'seed', 'phase_block', 'transfer_0', 'transfer_1', 'leak_1']
        with open(res / 'l1_last_step.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=lf); w.writeheader(); w.writerows(last)
        lg = defaultdict(list)
        for r in last:
            lg[(r['arch'], r['hd_mode'])].append(r)
        out.append('SENSITIVITY last-step weights (30,000 steps) instead of min-val selection (mean [min, max], n):')
        for (arch, hd), rs in sorted(lg.items()):
            line = f'  {arch:11s} {hd:6s}'
            for m in ('phase_block', 'leak_1', 'transfer_0'):
                v = np.array([r[m] for r in rs if m in r])
                if len(v):
                    line += f'  {m} {v.mean():.3f} [{v.min():.3f}, {v.max():.3f}] n={len(v)}'
            out.append(line)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 4, figsize=(16, 10), sharex='row', sharey=True)
        for i, arch in enumerate(ARCHS):
            for j, hd in enumerate(MODES):
                a_ = ax[i, j]
                for r in tr:
                    if r['arch'] != arch or r['hd_mode'] != hd:
                        continue
                    L = json.load(open(runs / f'L1_{arch}' / 's2' / hd / f'seed_{r["seed"]:02d}' / 'training_log.json'))
                    a_.plot(L['val_steps'], L['val_loss'], lw=1)
                    a_.plot(L['selected_step'], L['selected_val_loss'], 'k|', ms=12)
                    a_.axhline(L['meta']['copy_last_frame_val_mse'], color='grey', ls='--', lw=0.8)
                a_.set_yscale('log'); a_.set_title(f'{arch} / {hd}', fontsize=10)
                if j == 0:
                    a_.set_ylabel('validation MSE (256 held-out trajectories)')
                if i == 2:
                    a_.set_xlabel('training step')
        fig.suptitle('L1 validation loss; | = selected checkpoint (min val); dashed = copy-last-frame MSE')
        fig.tight_layout(); fig.savefig(res / 'l1_loss_curves.png', dpi=110)
    except ImportError:
        out.append('(matplotlib missing: no l1_loss_curves.png)')
    txt = '\n'.join(out)
    (res / 'l1_verdicts.txt').write_text(txt + '\n')
    print(txt)
    print(f'networks {len(nets)} (trained {len(tr)}, untrained {len(un)}); curves rows {len(curves)}')


if __name__ == '__main__':
    main()
