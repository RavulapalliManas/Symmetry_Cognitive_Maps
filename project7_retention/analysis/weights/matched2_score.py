#!/usr/bin/env python3
"""Matched-anchor values for the GRU control and extended training (latch/matched2/matched2_registration.json, 23 Nov 2026).
rho on only the anchors the planted ideal keeps, network F and ideal F on the same anchors (anchor_subset.curve, ideal_ratio
fb98aac1), each network beside its all-anchor value. Gates: the all-anchor curve equals the stored part's F curve within 1e-9
and the anchors equal the ideal's; the ideal's curve reproduces; the all-anchor extended-training readings reproduce
extended_score.json. Peak memory: one npz at a time (under 0.3 GB)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

W2, SEEDS, STEPS = ('y3_wall_n1_r1', 'y3_odour_n1_r1'), (20, 21, 22), ('80000', '160000', '320000')


def extended(rho):
    """T_extended_training.json's test and readings, as ext_score.py, from rho[world, seed, step]."""
    from project7_retention.analysis.weights.ext_score import t_interval
    d = {(w, s): rho[w, s, '320000'] - rho[w, s, '80000'] for w in W2 for s in SEEDS}
    wm = {w: {c: float(np.mean([rho[w, s, c] for s in SEEDS])) for c in STEPS} for w in W2}
    for w in W2:
        wm[w]['delta_mean_df2'] = t_interval([d[w, s] for s in SEEDS], 2)
    m, lo, hi = t_interval(list(d.values()), 5)
    above = any(wm[w]['320000'] > 0.3 for w in W2)
    mono = {w: bool(wm[w]['80000'] <= wm[w]['160000'] <= wm[w]['320000']) for w in W2}
    return dict(delta={f'{w}|{s}': v for (w, s), v in d.items()}, delta_6=dict(mean=m, ci95=[lo, hi], df=5), world_means=wm, monotone=mono,
                readings=dict(finite_training_plateau=bool(above or (lo > 0 and all(mono.values()))),
                              equilibrium_floor=bool(lo <= 0 <= hi and not above), falling=bool(hi < 0)))


def main(argv=None):
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis.weights import anchor_subset as an, ideal_ratio as ir
    from project7_retention.analysis.weights import jacobian_retention as jr, latch as lt
    from project7_retention.analysis.weights.matched_score import curve_gap
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True)
    a = ap.parse_args(argv)
    M = Path(a.root)
    L = M.parent
    if (M / 'matched2_score.json').exists():
        raise FileExistsError(M / 'matched2_score.json')
    if not jr._sha(ir.__file__).startswith('fb98aac1'):
        raise SystemExit('ideal_ratio.py is not the registered version')
    I, shares = {}, []
    for w in W2 + ('y3_vision_patch',):
        z = np.load((M / 'mask' if w == 'y3_vision_patch' else L / 'planted/mask') / f'anchors_{w}_s9000_cTinf.npz')
        d = {k: z[k] for k in ('path', 't', 'lag', 'proj', 'dqq')}
        d['keep'] = np.isfinite(d['proj'])
        d['curve'] = an.curve(d['proj'], d['dqq'], d['lag'], d['keep'], cg.bins())
        d['stored'] = json.loads((L / 'ideal/parts_all' / f'{w}_s9000_cTinf.json').read_text())['F_curve']
        d['gap'] = curve_gap(d['curve'], d['stored'])
        d['med'] = json.loads((L / 'table' / f'oracle_all_{w}.json').read_text())['required_lag']['median']
        I[w] = d
        shares.append(dict(world=w, ideal_repro_max_abs=d['gap'], kept_anchors=float(d['keep'].mean()),
                           kept_dqq=float(d['dqq'][d['keep']].sum() / d['dqq'].sum())))
    if max(d['gap'] for d in I.values()) > 1e-9:
        raise SystemExit(f'an ideal curve does not reproduce: {shares}')

    def score(w, npz, part):
        d, r = I[w], dict(rho_all=np.nan, rho_matched=np.nan, gate='file missing')
        if npz.exists():
            n = np.load(npz)
            full = np.isfinite(n['proj'])
            same = all(np.array_equal(n[k], d[k]) for k in ('path', 't', 'lag'))
            ca = an.curve(n['proj'], n['dqq'], n['lag'], full, cg.bins())
            g = curve_gap(ca, json.loads(part.read_text())['F_curve'])
            r |= dict(gate='pass' if same and g <= 1e-9 else 'FAIL', curve_max_abs=g)
            if r['gate'] == 'pass':
                for k, kp, ref in (('rho_all', full, d['stored']), ('rho_matched', full & d['keep'], d['curve'])):
                    rc = ir.rho_curve(an.curve(n['proj'], n['dqq'], n['lag'], kp, cg.bins()), ref)[0]
                    r[k] = float(lt.f_at(rc, d['med'])) if rc else np.nan
        return r
    nets, ext = [], {'all': {}, 'matched': {}}

    def orig_files(w, s):
        if w == 'y3_vision_patch':
            return M / 'orig' / f'anchors_{w}_s{s}_c80000.npz', L / 'table/parts_all' / f'{w}_s{s}_c80000.json'
        if s <= 22:
            return L / 'review/split' / f'anchors_{w}_s{s}_c80000.npz', L / 'table/parts_all' / f'{w}_s{s}_c80000.json'
        return L / 'matched/orig' / f'anchors_{w}_s{s}_c80000.npz', L / 'confirm/orig/parts_all' / f'{w}_s{s}_c80000.json'
    for w in I:
        for s in (20, 21, 22) if w == 'y3_vision_patch' else (20, 21, 22, 23, 24):
            g = (L / 'arms/gru' if s <= 22 else L / 'confirm/gru') / 'parts_all' / f'{w}_s{s}_c80000.json'
            for arm, (f, p) in (('orig', orig_files(w, s)), ('gru', (M / 'gru' / f'anchors_{w}_s{s}_c80000.npz', g))):
                nets.append(dict(set='gru', arm=arm, world=w, seed=s) | score(w, f, p))
    for w in W2:
        for s in SEEDS:
            for c in STEPS:
                f, p = (orig_files(w, s) if c == '80000' else
                        (M / 'ext' / f'anchors_{w}_s{s}_c{c}.npz', L / 'extended/parts_all' / f'{w}_s{s}_c{c}.json'))
                r = score(w, f, p)
                nets.append(dict(set='extended', world=w, seed=s, step=c) | r)
                ext['all'][w, s, c], ext['matched'][w, s, c] = r['rho_all'], r['rho_matched']
    bad = [n for n in nets if n['gate'] != 'pass']
    reg = json.loads((L / 'extended/extended_score.json').read_text())
    res = {k: extended(v) for k, v in ext.items()} if not [n for n in bad if n['set'] == 'extended'] else {}
    repro = abs(res['all']['delta_6']['mean'] - reg['delta_6']['mean']) if res else np.inf
    ok = bool(res and repro <= 1e-9 and res['all']['readings'] == reg['readings'])
    doc = dict(shares=shares, networks=nets, gates_failed=bad, extended=res, all_anchor_reproduces_registered=ok, repro_delta_abs=repro,
               readings_changed={k: res['all']['readings'][k] != res['matched']['readings'][k] for k in res['all']['readings']} if ok else None,
               script_sha256=jr._sha(__file__))
    with open(M / 'matched2_score.json', 'x') as fh:
        json.dump(jr._jsonable(doc), fh, indent=1)
    print('gates failed', len(bad), 'reproduces', ok, 'delta gap', repro)


if __name__ == '__main__':
    main()
