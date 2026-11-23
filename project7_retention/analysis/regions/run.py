#!/usr/bin/env python3
"""Driver: the synthetic validation of measures.py, then the measures on the DANDI 000447 sessions.

    validate   planted and null synthetic sessions -> <out>/validation.json
    controls   every <data>/*.npz -> <out>/controls.json, controls_table.csv: the repetition permutation null; splitter,
               decoding and the behaviour baseline on the well half of the stem
    animals    every <data>/*.npz -> <out>/animals.json (per rat, run epoch and region), <out>/animals_table.csv,
               <out>/linearization_<rat>.png (occupancy and fitted skeleton per epoch)

Epochs: run epoch 0, 1, 2 of each file are N, F, N' (the dandiset description: "Novel Wtrack (first exposure) -
Familiar WTrack - Novel WTrack (second exposure)"); the fitted well positions per epoch are written so that the
label can be checked against the geometry (N and N' should share a track frame, F should not).

Simultaneity check per epoch: the number of units per region with >= 100 spikes in the epoch, and the fraction of
10-s bins of the epoch in which both regions fire.

Peak memory: one session at a time (measures.py: under 0.2 GB). Threads: 4 (set by the caller's environment).

usage: python -m project7_retention.analysis.regions.run validate --out DIR
       python -m project7_retention.analysis.regions.run animals --data ~/symm/data/dandi_000447/processed --out DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.regions import measures as M

EPOCH_NAMES = ('N', 'F', "N'")
REGIONS = ('CA1', 'PFC')


def _json(x):
    if isinstance(x, dict):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return _json(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def validate(out: Path):
    res = {}
    for name, kw in (('planted', dict(splitter_frac=0.5, repeat_frac=0.25)), ('empty', {})):
        for seed in (1, 2, 3):
            s = M.synth_session(seed=seed, n_units=60, n_trials=80, **kw)
            tab = M.epoch_tables(s, 0)
            kind = s['truth']['kind']
            units = np.arange(len(kind))
            r = dict()
            for d in ('OUT', 'IN'):
                sp = M.splitter(tab, units, d)
                split, elig = np.array(sp['split_mask']), np.array(sp['eligible_mask'])
                r[f'splitter_{d}'] = dict(
                    fraction_all=sp['fraction'], eligible=sp['eligible'],
                    hit_rate_planted=float(split[kind == 'split'].mean()) if (kind == 'split').any() else None,
                    false_positive_rate=float(split[elig & (kind != 'split')].mean()))
                sh = M.splitter(M.epoch_tables(M.shuffle_trial_labels(s, seed=seed + 10), 0), units, d)
                r[f'splitter_{d}_shuffled_labels'] = dict(fraction_all=sh['fraction'], eligible=sh['eligible'])
            rep_units = np.flatnonzero(kind == 'repeat') if (kind == 'repeat').any() else \
                np.flatnonzero(np.isin(s['truth']['field_seg'], (3, 4)))
            rep = M.repetition(tab, rep_units)
            r['repetition'] = dict(units=('planted repeaters' if (kind == 'repeat').any() else 'single-arm fields'),
                                   ordered=rep['ordered'], shuffled=rep['shuffled'], n_units=rep['n_units'])
            dec_units = np.flatnonzero(kind == 'split') if (kind == 'split').any() else units
            dec = M.decoding(tab, dec_units, 'OUT', n_units=min(10, len(dec_units)), n_draws=5, n_perm=100)
            r['decoding_OUT'] = {k: dec.get(k) for k in ('acc', 'p_perm', 'null_mean', 'behaviour_acc',
                                                          'acc_equal_units', 'n_units_pool', 'n_L', 'n_R')}
            res[f'{name}_seed{seed}'] = r
    (out / 'validation.json').write_text(json.dumps(_json(res), indent=1))
    print(json.dumps(_json(res))[:3000])


def load(npz: Path) -> dict:
    z = np.load(npz, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    ends = d['spike_index']
    starts = np.r_[0, ends[:-1]]
    d['spike_times'] = [d['spike_times'][a:b] for a, b in zip(starts, ends)]
    return d


def simultaneity(sess, k, nspk) -> dict:
    t0, t1 = sess['epoch_start'][k], sess['epoch_stop'][k]
    edges = np.arange(t0, t1 + 10, 10.0)
    fired = {}
    out = {}
    for reg in REGIONS:
        u = np.flatnonzero((sess['unit_region'] == reg) & (nspk >= M.MIN_SPIKES))
        out[f'n_units_{reg}'] = int(len(u))
        out[f'n_units_any_spike_{reg}'] = int(((sess['unit_region'] == reg) & (nspk > 0)).sum())
        st = np.concatenate([sess['spike_times'][i] for i in u]) if len(u) else np.zeros(0)
        fired[reg] = np.histogram(st, edges)[0] > 0
    out['frac_10s_bins_both_fire'] = float(np.mean(fired['CA1'] & fired['PFC']))
    out['n_10s_bins'] = int(len(edges) - 1)
    return out


def animals(data: Path, out: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    res, rows = {}, []
    for npz in sorted(data.glob('*.npz')):
        sess = load(npz)
        rat = npz.stem
        res[rat] = dict(regions_all_units={r: int((sess['unit_region'] == r).sum()) for r in np.unique(sess['unit_region'])},
                        epochs={})
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        for k in range(len(sess['epoch_start'])):
            tab = M.epoch_tables(sess, k)
            nspk = tab['n_spikes']
            ep = dict(name=EPOCH_NAMES[k], start=sess['epoch_start'][k], stop=sess['epoch_stop'][k],
                      geometry={key: tab['geometry'][key] for key in ('C', 'L', 'R', 'JC', 'JL', 'JR')},
                      seg_len_cm=tab['seg_len'],
                      trials={n: int((tab['names'] == n).sum()) for n in M.TYPES.values()},
                      n_samples_on_track=tab['n_samples_on_track'],
                      simultaneity=simultaneity(sess, k, nspk), regions={})
            tm = (sess['trial_start'] >= ep['start']) & (sess['trial_stop'] <= ep['stop'] + 1e-6)
            ep['trials_all'] = int(tm.sum())
            ep['correct_fraction'] = float(sess['trial_correct'][tm].mean()) if tm.any() else None
            pools = {r: np.flatnonzero((sess['unit_region'] == r) & (nspk >= M.MIN_SPIKES)) for r in REGIONS}
            m_eq = min(len(v) for v in pools.values())
            for reg, units in pools.items():
                rr = dict(n_units=int(len(units)))
                for d in ('OUT', 'IN'):
                    sp = M.splitter(tab, units, d, seed=k)
                    rr[f'splitter_{d}'] = {key: sp.get(key) for key in ('fraction', 'eligible', 'splitters', 'n_L', 'n_R')}
                    rr[f'splitter_{d}']['si'] = sp.get('si')
                    rr[f'splitter_{d}']['p'] = sp.get('p')
                    dec = M.decoding(tab, units, d, n_units=m_eq, seed=k)
                    rr[f'decoding_{d}'] = dec
                rep = M.repetition(tab, units)
                rr['repetition'] = {key: rep[key] for key in ('ordered', 'ordered_sd', 'shuffled', 'n_units',
                                                              'n_left_out', 'n_units_input')}
                ep['regions'][reg] = rr
                rows.append(dict(rat=rat, epoch=EPOCH_NAMES[k], region=reg, n_units=len(units),
                                 split_out_frac=rr['splitter_OUT']['fraction'], split_out_elig=rr['splitter_OUT']['eligible'],
                                 split_in_frac=rr['splitter_IN']['fraction'], split_in_elig=rr['splitter_IN']['eligible'],
                                 rep=rep['ordered'], rep_shuffled=rep['shuffled'], rep_n=rep['n_units'],
                                 dec_out=rr['decoding_OUT'].get('acc'), dec_out_p=rr['decoding_OUT'].get('p_perm'),
                                 dec_out_eq=rr['decoding_OUT'].get('acc_equal_units'),
                                 dec_in=rr['decoding_IN'].get('acc'), dec_in_p=rr['decoding_IN'].get('p_perm'),
                                 dec_in_eq=rr['decoding_IN'].get('acc_equal_units'), n_eq=m_eq,
                                 beh_out=rr['decoding_OUT'].get('behaviour_acc'), beh_in=rr['decoding_IN'].get('behaviour_acc'),
                                 n_out_L=ep['trials']['OUT_L'], n_out_R=ep['trials']['OUT_R'],
                                 n_in_L=ep['trials']['IN_L'], n_in_R=ep['trials']['IN_R']))
            res[rat]['epochs'][EPOCH_NAMES[k]] = ep
            ax = axs[k]
            m = (sess['pos_t'] >= ep['start']) & (sess['pos_t'] <= ep['stop'])
            ax.plot(*sess['pos_xy'][m].T, ',', color='0.6')
            g = tab['geometry']
            for p, q in M._segments(g):
                ax.plot([p[0], q[0]], [p[1], q[1]], 'r-')
            ax.set_title(f"{rat} {EPOCH_NAMES[k]}"); ax.set_aspect('equal')
            print(rat, EPOCH_NAMES[k], json.dumps(_json(ep['simultaneity'])), flush=True)
        fig.savefig(out / f'linearization_{rat}.png', dpi=80); plt.close(fig)
        (out / 'animals.json').write_text(json.dumps(_json(res), indent=1))
    with open(out / 'animals_table.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(_json(rows))


def controls(data: Path, out: Path):
    """Per rat, epoch and region: the repetition permutation null, and splitter and decoding (with the behaviour
    baseline) on the well half of the stem only (junction_edge_cm = half the stem length)."""
    res, rows = {}, []
    for npz in sorted(data.glob('*.npz')):
        sess = load(npz)
        rat = npz.stem
        for k in range(len(sess['epoch_start'])):
            tab = M.epoch_tables(sess, k)
            nspk = tab['n_spikes']
            half = dict(tab, junction_edge_cm=tab['seg_len'][0] / 2)
            for reg in REGIONS:
                units = np.flatnonzero((sess['unit_region'] == reg) & (nspk >= M.MIN_SPIKES))
                rn = M.repetition_null(tab, units, seed=k)
                row = dict(rat=rat, epoch=EPOCH_NAMES[k], region=reg, n_units=len(units), rep=rn['ordered'],
                           rep_null_mean=rn['null_mean'], rep_null_p95=rn['null_p95'], rep_p=rn['p'])
                for d in ('OUT', 'IN'):
                    sp = M.splitter(half, units, d, seed=k)
                    dec = M.decoding(half, units, d, n_perm=100, seed=k)
                    row.update({f'half_split_{d.lower()}': sp['fraction'], f'half_split_{d.lower()}_elig': sp['eligible'],
                                f'half_dec_{d.lower()}': dec.get('acc'), f'half_dec_{d.lower()}_p': dec.get('p_perm'),
                                f'half_beh_{d.lower()}': dec.get('behaviour_acc')})
                rows.append(row)
                res.setdefault(rat, {}).setdefault(EPOCH_NAMES[k], {})[reg] = dict(repetition_null=rn, **row)
            print(rat, EPOCH_NAMES[k], flush=True)
        (out / 'controls.json').write_text(json.dumps(_json(res), indent=1))
    with open(out / 'controls_table.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(_json(rows))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('validate', 'animals', 'controls'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', default='~/symm/data/dandi_000447/processed')
    a = ap.parse_args(argv)
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    {'validate': lambda: validate(out), 'animals': lambda: animals(Path(os.path.expanduser(a.data)), out),
     'controls': lambda: controls(Path(os.path.expanduser(a.data)), out)}[a.cmd]()
    (out / f'{a.cmd}.done').write_text(f'{time.time() - t0:.1f} s\n')


if __name__ == '__main__':
    main()
