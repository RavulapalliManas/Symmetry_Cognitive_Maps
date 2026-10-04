"""L6: per model x d' tables (mean [min, max], n) and the verdict on each declared prediction.

Reads the one-row CSVs written by l6_diagnostics.py under --root/{baseline,gated,step0}/ and
writes --root/summary_table.csv and --root/prediction_verdicts.csv. Thresholds are the ones in
PREDICTIONS_20261003T175750Z.txt.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

METRICS = ('repetition', 'block_logit', 'path_logit', 'rate_asymmetry', 'rate_asym_matched',
           'ccgp_room', 'ccgp_pos', 'sd', 'gen', 'seen', 'path_knn', 'within_r2', 'ctx_block_logit')
STORES = ('weakbreak/d0p00', 'weakbreak/d0p86', 'weakbreak/d1p29', 'weakbreak/d1p71')


def load(d):
    rows = []
    for p in sorted(Path(d).glob('*.csv')):
        with open(p) as f:
            rows += list(csv.DictReader(f))
    return rows


def vals(rows, store, m):
    return np.array([float(r[m]) for r in rows if r['store'] == store and r.get(m, '') not in ('', None)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    a = ap.parse_args()
    root = Path(a.root)
    groups = {g: load(root / g) for g in ('baseline', 'gated', 'step0') if (root / g).is_dir()}

    table = []
    for g, rows in groups.items():
        for st in STORES:
            for m in METRICS:
                v = vals(rows, st, m)
                if len(v) == 0:
                    continue
                table.append({'model': g, 'store': st, 'metric': m, 'mean': round(float(v.mean()), 4),
                              'min': round(float(v.min()), 4), 'max': round(float(v.max()), 4), 'n': len(v)})
    with open(root / 'summary_table.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)

    # POST HOC (not in the predictions): per-seed paired difference from the same model's d'0
    # network. Seeds visit the same paths at every d' (same trajectories, same collect order),
    # so the occupancy floor of rate_asymmetry cancels in the difference.
    paired = []
    for g, rows in groups.items():
        by = {(r['store'], r['seed']): r for r in rows}
        for st in STORES[1:]:
            for m in ('rate_asymmetry', 'rate_asym_matched', 'block_logit', 'path_logit', 'ccgp_room', 'sd'):
                dif = np.array([float(by[(st, s)][m]) - float(by[(STORES[0], s)][m])
                                for (st_, s) in by if st_ == st and (STORES[0], s) in by])
                if len(dif):
                    paired.append({'model': g, 'store': st, 'metric': m, 'mean_diff_vs_d0': round(float(dif.mean()), 4),
                                   'min': round(float(dif.min()), 4), 'max': round(float(dif.max()), 4),
                                   'n_pos': int((dif > 0).sum()), 'n': len(dif)})
    if paired:
        with open(root / 'paired_vs_d0_posthoc.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)

    def S(g, st, m):
        return vals(groups.get(g, []), st, m)

    verdicts = []

    def add(pid, what, value, ok):
        verdicts.append({'prediction': pid, 'test': what, 'value': value, 'pass': bool(ok)})

    for g in ('gated', 'baseline'):
        if g not in groups:
            continue
        d0_max = S(g, STORES[0], 'rate_asymmetry').max() if len(S(g, STORES[0], 'rate_asymmetry')) else np.nan
        for st in STORES[1:]:
            rep, blk, asy = S(g, st, 'repetition'), S(g, st, 'block_logit'), S(g, st, 'rate_asymmetry')
            if len(rep) == 0:
                continue
            pa = rep.mean() >= 0.80
            pb = blk.mean() >= 0.55 and int((blk >= 0.55).sum()) >= 5
            pc = asy.mean() > d0_max
            pid = 'P1' if g == 'gated' else 'P2'
            add(pid, f'{g} {st} (a) repetition mean >= 0.80', round(float(rep.mean()), 4), pa)
            add(pid, f'{g} {st} (b) block_logit mean >= 0.55 and >=5/6 seeds',
                f'{blk.mean():.4f}; {int((blk >= 0.55).sum())}/{len(blk)} seeds', pb)
            add(pid, f'{g} {st} (c) rate_asymmetry mean > own d0 max', f'{asy.mean():.4f} vs {d0_max:.4f}', pc)
            if g == 'gated':
                add('P1', f'gated {st} compromise (a and b and c)', '', pa and pb and pc)
            else:
                add('P2', f'baseline {st} fails at least one of (a)-(c)', '', not (pa and pb and pc))
        blk0 = S(g, STORES[0], 'block_logit')
        if len(blk0):
            add('P3', f'{g} d0 block_logit mean < 0.55', round(float(blk0.mean()), 4), blk0.mean() < 0.55)

    for st in STORES[1:]:
        cr, cp, sd = S('gated', st, 'ccgp_room'), S('gated', st, 'ccgp_pos'), S('gated', st, 'sd')
        bsd, bcr = S('baseline', st, 'sd'), S('baseline', st, 'ccgp_room')
        if len(cr) and len(bsd):
            add('P4', f'gated {st} ccgp_room mean >= 0.55', round(float(cr.mean()), 4), cr.mean() >= 0.55)
            add('P4', f'gated {st} ccgp_pos mean >= 0.80', round(float(cp.mean()), 4), cp.mean() >= 0.80)
            add('P4', f'gated {st} sd mean > baseline sd mean', f'{sd.mean():.4f} vs {bsd.mean():.4f}',
                sd.mean() > bsd.mean())
            add('P4', f'baseline {st} ccgp_room mean < 0.55', round(float(bcr.mean()), 4), bcr.mean() < 0.55)

    for m in ('repetition', 'block_logit', 'rate_asymmetry', 'ccgp_room', 'ccgp_pos', 'sd'):
        x, y = S('gated', STORES[1], m), S('gated', STORES[2], m)
        if len(x) and len(y):
            diff = abs(x.mean() - y.mean())
            rng = max(np.ptp(x), np.ptp(y))
            add('P5', f'gated {m}: |mean(d0.86) - mean(d1.29)| < larger seed range',
                f'{diff:.4f} vs {rng:.4f}', diff < rng)

    with open(root / 'prediction_verdicts.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(verdicts[0])); w.writeheader(); w.writerows(verdicts)
    for v in verdicts:
        print(v)
    print(f"wrote {root / 'summary_table.csv'} and {root / 'prediction_verdicts.csv'}")


if __name__ == '__main__':
    main()
