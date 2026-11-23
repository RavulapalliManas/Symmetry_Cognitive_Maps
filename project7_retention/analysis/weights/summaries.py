#!/usr/bin/env python3
"""Summaries of the exploratory Q2 and Q3 outputs of the weights brief (21 November 2026). Reads only the files
named below; writes one JSON per stage under --out (never overwritten). 95% t-intervals over the independent unit
named in each stage (networks or seeds).

  q2_y1     q2_y1/y1_lane*of2.jsonl -> q2_y1_summary.json. Per condition (world) and surgery: change of the
            forbidden-merge index from the unsurgered network, against the mean change of its random controls of the
            same dimension (paired per network); change of c_e (correct-cell decoding) for surgery and controls.
  q2_y1_sham  the same on forbidden - forbidden_sham (distance-matched sham targets, symmetry_part1.merge_indices),
            added because the heading surgeries also lower c_e: a general loss of decoding can raise c_g / c_e.
  q2_rooms  q2_rooms/<surgery>/parts/s<seed>_bins.csv (causal_geometry on surgered checkpoints) against
            causal_rooms_20261120/parts/s<seed>_bins.csv (unsurgered), pooled lag row (1-30) -> q2_rooms_summary.json.
            Measures: D_sidek = R_sidek - R_randk_mean (side-ablation cost above random, the causal stage's own refit
            subspace), R_sidek, E_none_value (prediction error of the unablated rollout, general damage).
  q3        q3/q3_<tag>.jsonl -> q3_summary.json: per world, trained, step 0 and trained minus step 0 (paired by seed).
  restore   restore/*.json -> restore_summary.json: restore_registration.json's rule and price per sense and edit.
  restore_nc  restore_nc/*.json -> restore_nc_summary.json: restore_nc_registration.json's rule (with amendment 1).
  restore_nc_posthoc  the same on odour and touch only (post hoc: the vision input calibration diverged, c_in ~ 1e17,
            so the vision networks never received the restoring write) -> restore_nc_summary_odour_touch_posthoc.json.
Peak memory: under 0.2 GB.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def tint(v):
    from project7_retention.analysis.retention_l4 import _t_interval
    v = [x for x in v if x is not None and np.isfinite(x)]
    m, lo, hi = _t_interval(v) if len(v) >= 2 else (float(np.mean(v)) if v else np.nan, np.nan, np.nan)
    return dict(mean=m, lo=lo, hi=hi, n=len(v))


def _write(path, doc):
    if path.exists():
        raise FileExistsError(f'{path} exists; a result is never overwritten')
    with open(path, 'x') as f:
        json.dump(doc, f, indent=1, default=float)


def _metric(r, key):
    if key == 'forbidden_minus_sham':
        return r['forbidden'] - r.get('forbidden_sham', np.nan)
    return r[key]


def stage_q2_y1(a, key='forbidden', fname='q2_y1_summary.json'):
    out = Path(a.out)
    rows = [json.loads(l) for f in sorted(glob.glob(str(out / 'q2_y1' / 'y1_lane*of2.jsonl'))) for l in open(f)]
    by = {}
    for r in rows:
        by.setdefault((r['tag'], r['run']), {})[r['surgery']] = r
    summ = dict(n_networks=len(by), conditions={})
    pairs = {'zero_in': 'rand_in_', 'write_in': 'write_in_rand_', 'read_rec': 'read_rec_rand_', 'write_rec': 'write_rec_rand_'}
    tags = sorted({t for t, _ in by})
    for tag in tags + ['ALL']:
        nets = [v for (t, _), v in by.items() if tag in (t, 'ALL')]
        e = dict(n_networks=len(nets), metric=key, forbidden_none=tint([_metric(v['none'], key) for v in nets]),
                 required_none=tint([v['none']['required'] for v in nets]), c_e_none=tint([v['none']['c_e'] for v in nets]),
                 k=sorted({v['none']['k'] for v in nets}))
        for s, ctrl in pairs.items():
            d_s, d_c, d_diff, dce, dce_r = [], [], [], [], []
            for v in nets:
                if s not in v:
                    continue
                c = [_metric(v[k], key) for k in v if k.startswith(ctrl)]
                ds = _metric(v[s], key) - _metric(v['none'], key)
                dc = float(np.mean(c)) - _metric(v['none'], key) if c else np.nan
                d_s.append(ds); d_c.append(dc); d_diff.append(ds - dc)
                dce.append(v[s]['c_e'] - v['none']['c_e'])
                dce_r.append(float(np.mean([v[k]['c_e'] for k in v if k.startswith(ctrl)])) - v['none']['c_e'])
            e[s] = dict(d_forbidden=tint(d_s), d_forbidden_random=tint(d_c), d_forbidden_minus_random=tint(d_diff),
                        d_c_e=tint(dce), d_c_e_random=tint(dce_r))
        summ['conditions'][tag] = e
    _write(out / fname, summ)
    for tag, e in summ['conditions'].items():
        print(tag, 'n', e['n_networks'], 'forbidden %.3f' % e['forbidden_none']['mean'],
              ' '.join('%s: d %.3f [%.3f, %.3f] rand %.3f diff [%.3f, %.3f]' % (
                  s, e[s]['d_forbidden']['mean'], e[s]['d_forbidden']['lo'], e[s]['d_forbidden']['hi'],
                  e[s]['d_forbidden_random']['mean'], e[s]['d_forbidden_minus_random']['lo'],
                  e[s]['d_forbidden_minus_random']['hi']) for s in pairs if s in e), flush=True)


def _pooled(f):
    r = next(r for r in csv.DictReader(open(f)) if r['pooled'] == 'True')
    g = lambda k: float(r[k]) if r.get(k) not in (None, '') else np.nan  # noqa: E731
    return dict(D_sidek=g('R_sidek') - g('R_randk_mean'), D_side1=g('R_side1') - g('R_rand1_mean'), R_sidek=g('R_sidek'),
                E_none=g('E_none_value'), F_sidek=g('F_p_sidek'), k=g('k'))


def stage_q2_rooms(a):
    out = Path(a.out)
    ref_dir = Path(a.results_root) / 'causal_rooms_20261120' / 'parts'
    surg = ['write_in', 'read_rec', 'write_rec']
    summ = dict(reference=str(ref_dir), surgeries={})
    for s in surg:
        rows = []
        for seed in range(20, 28):
            fs, fc, fr = (out / 'q2_rooms' / s / 'parts' / f's{seed}_bins.csv',
                          out / 'q2_rooms' / f'{s}_rand_0' / 'parts' / f's{seed}_bins.csv', ref_dir / f's{seed}_bins.csv')
            if not (fs.exists() and fc.exists() and fr.exists()):
                continue
            rows.append(dict(seed=seed, ref=_pooled(fr), surg=_pooled(fs), ctrl=_pooled(fc)))
        e = dict(n_networks=len(rows), seeds=[r['seed'] for r in rows])
        for k in ('D_sidek', 'D_side1', 'R_sidek', 'E_none', 'F_sidek'):
            e[k] = dict(reference=tint([r['ref'][k] for r in rows]), surgery=tint([r['surg'][k] for r in rows]),
                        control=tint([r['ctrl'][k] for r in rows]),
                        surgery_minus_control=tint([r['surg'][k] - r['ctrl'][k] for r in rows]),
                        surgery_minus_reference=tint([r['surg'][k] - r['ref'][k] for r in rows]))
        summ['surgeries'][s] = e
    _write(out / 'q2_rooms_summary.json', summ)
    for s, e in summ['surgeries'].items():
        print(s, 'n', e['n_networks'], ' '.join('%s ref %.3f surg %.3f ctrl %.3f surg-ctrl [%.3f, %.3f]' % (
            k, e[k]['reference']['mean'], e[k]['surgery']['mean'], e[k]['control']['mean'],
            e[k]['surgery_minus_control']['lo'], e[k]['surgery_minus_control']['hi']) for k in ('D_sidek', 'E_none')), flush=True)


Q3_KEYS = ('Delta_cue', 'sep_cue', 'write_norm', 'write_on_d', 'write_cos', 'Wih_sense_on_d', 'Wih_sense_norm', 'gain_lag',
           'gain_per_step', 'gain_one_step_first', 'W_hh_quadratic', 'survive', 'sep_scored', 'n_anchors')


def stage_q3(a):
    out = Path(a.out)
    summ = dict(worlds={})
    for f in sorted(glob.glob(str(out / 'q3' / 'q3_*.jsonl'))):
        rows = [json.loads(l) for l in open(f)]
        tag = rows[0]['tag']
        by = {}
        for r in rows:
            by.setdefault(r['seed'], {})[r['net']] = r
        e = dict(source=f, seeds=sorted(by), cos_d_step0_trained=tint([v['trained']['cos_d_step0_trained'] for v in by.values()]))
        for k in Q3_KEYS:
            e[k] = dict(step0=tint([v['step0'][k] for v in by.values()]), trained=tint([v['trained'][k] for v in by.values()]),
                        trained_minus_step0=tint([v['trained'][k] - v['step0'][k] for v in by.values()]))
        summ['worlds'][tag] = e
    _write(out / 'q3_summary.json', summ)
    for tag, e in summ['worlds'].items():
        print(tag, 'cos(d0, d_trained) %.3f' % e['cos_d_step0_trained']['mean'])
        for k in Q3_KEYS:
            v = e[k]
            print('  %-20s step0 %.3f  trained %.3f  diff %.3f [%.3f, %.3f] n %d' % (
                k, v['step0']['mean'], v['trained']['mean'], v['trained_minus_step0']['mean'], v['trained_minus_step0']['lo'],
                v['trained_minus_step0']['hi'], v['trained_minus_step0']['n']), flush=True)


SEI = 0.1


def _rule_restore(dq, dq_ctrl, gap):
    """restore_registration.json reading rule for one sense and edit."""
    diff = tint(np.asarray(dq) - np.asarray(dq_ctrl))
    rho = float(np.mean(dq) / np.mean(gap)) if np.mean(gap) else np.nan
    if diff['lo'] > 0:
        v = 'restores' if rho >= 0.5 else 'partial'
    elif diff['lo'] > -SEI and diff['hi'] < SEI:
        v = 'no useful effect'
    else:
        v = 'inconclusive'
    return dict(dq=tint(dq), dq_ctrl=tint(dq_ctrl), dq_minus_ctrl=diff, rho=rho, verdict=v)


def stage_restore(a):
    """restore/<tag>_s<seed>.json -> restore_summary.json: the registered rule per sense and edit, and the price."""
    out = Path(a.out)
    recs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(out / 'restore' / '*.json')))]
    summ = dict(registration=str(out / 'restore_registration.json'), n_records=len(recs), senses={})
    for tag in sorted({r['tag'] for r in recs}):
        R = [r for r in recs if r['tag'] == tag]
        q = lambda r, k: r['variants'][k]['q']  # noqa: E731
        L = lambda r, k: r['variants'][k]['loss']  # noqa: E731
        gap = [q(r, 'step0') - q(r, 'trained') for r in R]
        e = dict(seeds=[r['seed'] for r in R], q={k: tint([q(r, k) for r in R]) for k in R[0]['variants']},
                 loss={k: tint([L(r, k) for r in R]) for k in R[0]['variants']},
                 sep_cue={k: tint([r['variants'][k]['along_d0']['sep'] for r in R]) for k in R[0]['variants']},
                 calibration=dict(c_in=tint([r['calibration']['c_in'] for r in R]), c_rec=tint([r['calibration']['c_rec'] for r in R]),
                                  write_rel_err=tint([r['calibration']['achieved_write'] / r['targets']['write'] - 1 for r in R]),
                                  gain_rel_err=tint([r['calibration']['achieved_gain1'] / r['targets']['gain1'] - 1 for r in R])),
                 edits={})
        for ed, ctrl in (('a_input', 'a_rand'), ('b_recurrent', 'b_rand'), ('c_both', 'c_rand')):
            dq = [q(r, ed) - q(r, 'trained') for r in R]
            dqc = [q(r, ctrl) - q(r, 'trained') for r in R]
            rule = _rule_restore(dq, dqc, gap)
            dL = [L(r, ed) - L(r, 'trained') for r in R]
            dLc = [L(r, ctrl) - L(r, 'trained') for r in R]
            pr = tint(np.asarray(dL) - np.asarray(dLc))
            price = (('price paid' if pr['lo'] > 0 else 'no price detected' if pr['lo'] <= 0 <= pr['hi'] else 'loss lower than control')
                     if rule['verdict'] in ('restores', 'partial') else 'not applicable (no restoration)')
            rule |= dict(dL=tint(dL), dL_ctrl=tint(dLc), dL_minus_ctrl=pr, dL_rel=tint([x / L(r, 'trained') for x, r in zip(dL, R)]),
                         price=price)
            e['edits'][ed] = rule
        summ['senses'][tag] = e
    _write(out / 'restore_summary.json', summ)
    for tag, e in summ['senses'].items():
        print(tag, 'seeds', e['seeds'], 'q trained %.3f step0 %.3f' % (e['q']['trained']['mean'], e['q']['step0']['mean']))
        for ed, v in e['edits'].items():
            print('  %-12s %-18s rho %.2f dq-ctrl %.3f [%.3f, %.3f] | dL %.5f rel %.2f | %s' % (
                ed, v['verdict'], v['rho'], v['dq_minus_ctrl']['mean'], v['dq_minus_ctrl']['lo'], v['dq_minus_ctrl']['hi'],
                v['dL']['mean'], v['dL_rel']['mean'], v['price']), flush=True)


def stage_restore_nc(a, tags=None, fname='restore_nc_summary.json'):
    """restore_nc/<tag>_s<seed>.json (+ restore records) -> restore_nc_summary.json: the registered rule over 15 networks.
    With tags: the same computation on a subset (post hoc; written to its own file)."""
    out = Path(a.out)
    recs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(out / 'restore_nc' / '*.json')))]
    if tags:
        recs = [r for r in recs if r['tag'] in tags]
    q = lambda r, k: r['variants'][k]['q']  # noqa: E731
    L = lambda r, k: r['variants'][k]['loss']  # noqa: E731
    d1 = tint([q(r, 'c_both') - q(r, 'nc1_write_d0_hold_u') for r in recs])
    d2 = tint([q(r, 'c_both') - q(r, 'nc2_write_u_hold_d0') for r in recs])
    dr_pass = tint([q(r, 'c_both') - q(r, 'c_rand') for r in recs])
    rest = [json.loads(Path(r['restore_record']).read_text()) for r in recs]
    dr_rec = tint([rr['variants']['c_both']['q'] - rr['variants']['c_rand']['q'] for rr in rest])
    align = d1['lo'] > 0 and d2['lo'] > 0
    free_rec = dr_rec['lo'] > -SEI and dr_rec['hi'] < SEI
    free_pass = dr_pass['lo'] > -SEI and dr_pass['hi'] < SEI
    reading = ('the write and the hold must share a direction, and any shared direction serves' if align and free_rec else
               'write and hold must align' if align else 'direction-free' if free_rec else 'neither')
    summ = dict(registration=str(out / 'restore_nc_registration.json'), amendment=str(out / 'restore_nc_amendment1.json'),
                subset=('post hoc: ' + ', '.join(tags)) if tags else 'registered: all 15 networks', n_networks=len(recs), c_both_minus_nc1=d1, c_both_minus_nc2=d2, c_both_minus_c_rand_records=dr_rec,
                c_both_minus_c_rand_same_pass=dr_pass, write_and_hold_must_align=bool(align),
                direction_free_registered=bool(free_rec), direction_free_same_pass=bool(free_pass), reading=reading,
                q={k: tint([q(r, k) for r in recs]) for k in recs[0]['variants']},
                dL={k: tint([L(r, k) - L(r, 'trained') for r in recs]) for k in recs[0]['variants'] if k != 'trained'},
                reproduction_max_absdiff=float(max(max(r['reproduction_q_absdiff'].values()) for r in recs)),
                n_reproduced=int(sum(r['reproduced'] for r in recs)))
    _write(out / fname, summ)
    print(json.dumps({k: v for k, v in summ.items() if k not in ('q', 'dL')}, indent=1, default=float))
    print(json.dumps(dict(q=summ['q'], dL=summ['dL']), indent=0, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('q2_y1', 'q2_y1_sham', 'q2_rooms', 'q3', 'restore', 'restore_nc', 'restore_nc_posthoc'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--results-root', default=str(Path.home() / 'symm/results/project7'))
    a = ap.parse_args(argv)
    dict(q2_y1=stage_q2_y1, q2_rooms=stage_q2_rooms, q3=stage_q3, restore=stage_restore, restore_nc=stage_restore_nc,
         restore_nc_posthoc=lambda a_: stage_restore_nc(a_, ('s2_odour_L8', 's2_touch_L8'),
                                                        'restore_nc_summary_odour_touch_posthoc.json'),
         q2_y1_sham=lambda a_: stage_q2_y1(a_, 'forbidden_minus_sham', 'q2_y1_sham_summary.json'))[a.stage](a)


if __name__ == '__main__':
    main()
