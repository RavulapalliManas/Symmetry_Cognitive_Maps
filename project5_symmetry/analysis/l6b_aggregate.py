"""L6b (2x2 redesign): per arm x tint tables (mean [min, max], n) and verdicts on Q1-Q6 of
PREDICTIONS_L6b_20261003T192555Z.txt.

Reads one-row CSVs from --root/{arms,j6,step0}/ (l6_diagnostics.py with eval_tint), writes
--root/l6b_summary.csv, --root/l6b_verdicts.csv, --root/l6b_paired_vs_t0_posthoc.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

METRICS = ('repetition', 'block_logit', 'path_logit', 'rate_asymmetry', 'rate_asym_matched', 'ccgp_room',
           'ccgp_pos', 'sd', 'ctx_block_logit', 'gen', 'seen', 'path_knn', 'within_r2')
LEVELS = {'t0': 0.0, 't1': 1 / 255, 't2': 2 / 255}
ARMS = ('IM', 'IA', 'EM', 'EA')


def level_of(t):
    return min(LEVELS, key=lambda k: abs(LEVELS[k] - float(t)))


def load(root):
    rows = []
    for sub in ('arms', 'j6', 'step0'):
        for p in sorted((root / sub).glob('*.csv')) if (root / sub).is_dir() else []:
            with open(p) as f:
                for r in csv.DictReader(f):
                    r['model'] = r['arm'] if sub == 'arms' else ('j6' if sub == 'j6' else 'step0')
                    r['level'] = level_of(r['eval_tint'])
                    rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    a = ap.parse_args()
    root = Path(a.root)
    rows = load(root)

    def V(model, lv, m):
        return np.array([float(r[m]) for r in rows if r['model'] == model and r['level'] == lv
                         and r.get(m, '') not in ('', None)])

    models = [m for m in ARMS + ('j6', 'step0') if any(r['model'] == m for r in rows)]
    table = []
    for mo in models:
        for lv in LEVELS:
            for m in METRICS:
                v = V(mo, lv, m)
                if len(v):
                    table.append({'model': mo, 'level': lv, 'metric': m, 'mean': round(float(v.mean()), 4),
                                  'min': round(float(v.min()), 4), 'max': round(float(v.max()), 4), 'n': len(v)})
    with open(root / 'l6b_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)

    paired = []
    for mo in models:
        by = {(r['level'], r['seed']): r for r in rows if r['model'] == mo}
        for lv in ('t1', 't2'):
            for m in ('rate_asymmetry', 'rate_asym_matched', 'block_logit', 'path_logit', 'ccgp_room', 'ctx_block_logit'):
                d = np.array([float(by[(lv, s)][m]) - float(by[('t0', s)][m]) for (l_, s) in by
                              if l_ == lv and ('t0', s) in by and by[(lv, s)].get(m, '') not in ('', None)])
                if len(d):
                    paired.append({'model': mo, 'level': lv, 'metric': m, 'mean_diff_vs_t0': round(float(d.mean()), 4),
                                   'min': round(float(d.min()), 4), 'max': round(float(d.max()), 4),
                                   'n_pos': int((d > 0).sum()), 'n': len(d)})
    if paired:
        with open(root / 'l6b_paired_vs_t0_posthoc.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(paired[0])); w.writeheader(); w.writerows(paired)

    ver = []
    add = lambda q, t, v, ok: ver.append({'prediction': q, 'test': t, 'value': v, 'pass': bool(ok)})

    def compromise(mo, lv):
        rep, blk, asy, a0 = V(mo, lv, 'repetition'), V(mo, lv, 'block_logit'), V(mo, lv, 'rate_asymmetry'), \
            V(mo, 't0', 'rate_asymmetry')
        if not (len(rep) and len(a0)):
            return None
        pa, pb, pc = rep.mean() >= 0.80, blk.mean() >= 0.55 and int((blk >= 0.55).sum()) >= 5, asy.mean() > a0.max()
        detail = (f'rep {rep.mean():.4f}; block {blk.mean():.4f} ({int((blk >= 0.55).sum())}/{len(blk)} >= 0.55); '
                  f'asym {asy.mean():.4f} vs t0 max {a0.max():.4f}; n={len(rep)}')
        return pa, pb, pc, detail

    res = {}
    for mo in models:
        if mo == 'step0':
            continue
        for lv in ('t1', 't2'):
            c = compromise(mo, lv)
            if c is None:
                continue
            res[(mo, lv)] = c[0] and c[1] and c[2]
            add('Q1/Q5', f'{mo} {lv} compromise (a) rep>=0.80 {c[0]} (b) block {c[1]} (c) asym {c[2]}', c[3],
                res[(mo, lv)])
    arms_present = [m for m in ARMS if (m, 't1') in res]
    if arms_present:
        add('Q1', 'some arm meets the compromise at t1 or t2', '',
            any(res.get((m, lv), False) for m in arms_present for lv in ('t1', 't2')))
        ext = all(res.get((m, 't2'), False) for m in ('EM', 'EA'))
        intn = any(res.get((m, 't2'), False) for m in ('IM', 'IA'))
        add('Q2', 'EM and EA meet Q1 at t2, IM and IA do not', f'EM,EA all={ext}; IM/IA any={intn}', ext and not intn)
    if all((m, 't2') in res for m in ('EM', 'EA')):
        for m in ('block_logit', 'rate_asymmetry'):
            em, ea = V('EM', 't2', m), V('EA', 't2', m)
            ok = em.min() <= ea.mean() <= em.max() and ea.min() <= em.mean() <= ea.max()
            add('Q3', f'{m} at t2: EA mean in EM range and EM mean in EA range',
                f'EM {em.mean():.4f} [{em.min():.4f},{em.max():.4f}]; EA {ea.mean():.4f} [{ea.min():.4f},{ea.max():.4f}]', ok)
    for mo in models:
        b0 = V(mo, 't0', 'block_logit')
        if len(b0) and mo != 'step0':
            add('Q4', f'{mo} t0 block_logit mean < 0.55', round(float(b0.mean()), 4), b0.mean() < 0.55)
    for lv in ('t1', 't2'):
        if ('j6', lv) in res:
            add('Q5', f'j6 (no context) fails the compromise at {lv}', '', not res[('j6', lv)])
    for (mo, lv), ok in res.items():
        if ok and mo in ARMS:
            cb, cr, cp = V(mo, lv, 'ctx_block_logit'), V(mo, lv, 'ccgp_room'), V(mo, lv, 'ccgp_pos')
            add('Q6', f'{mo} {lv}: ctx_block_logit >= 0.60, ccgp_room >= 0.55, ccgp_pos >= 0.80',
                f'{cb.mean():.4f}, {cr.mean():.4f}, {cp.mean():.4f}',
                cb.mean() >= 0.60 and cr.mean() >= 0.55 and cp.mean() >= 0.80)
    if ver:
        with open(root / 'l6b_verdicts.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(ver[0])); w.writeheader(); w.writerows(ver)
    for v in ver:
        print(v)


if __name__ == '__main__':
    main()
