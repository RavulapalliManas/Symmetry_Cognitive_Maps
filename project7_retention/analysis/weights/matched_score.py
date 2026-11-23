#!/usr/bin/env python3
"""Matched-anchor robustness check of the confirmation (latch/matched/matched_registration.json, 23 Nov 2026): rho of each
of the 45 part A networks on only the anchors its arm's planted ideal keeps (finite ideal proj), network F and ideal F on the
same anchors, ideal_ratio.rho_curve (fb98aac1), latch.f_at at the required lag. Gate per network: the all-anchor F curve of the
saved anchors equals part A's stored curve within 1e-9 (else the network counts as missing). Tests: confirm_score.tests.
Peak memory: one npz at a time plus the ideal's (under 0.3 GB)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

CELLS = (('orig', 'y3_wall_n1_r1'), ('L', 'y3_wall_n1_r1'), ('E', 'y3_wall_n1_r1'), ('orig', 'y3_odour_n1_r1'), ('L', 'y3_odour_n1_r1'))


def curve_gap(a, b):
    """Largest absolute F difference of two curves; inf when the bins differ in number."""
    return max(abs(x[1] - y[1]) for x, y in zip(a, b)) if a and len(a) == len(b) else np.inf


def main(argv=None):
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis.weights import anchor_subset as an, confirm_score as cs, ideal_ratio as ir
    from project7_retention.analysis.weights import jacobian_retention as jr, latch as lt
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True)
    a = ap.parse_args(argv)
    M = Path(a.root)
    L = M.parent
    if (M / 'matched_score.json').exists():
        raise FileExistsError(M / 'matched_score.json')
    if not (jr._sha(ir.__file__).startswith('fb98aac1') and jr._sha(cs.__file__).startswith('418f0226')):
        raise SystemExit('ideal_ratio.py or confirm_score.py is not the registered version')
    pub = {(n['arm'], n['world'], n['seed']): n['rho'] for n in json.loads((L / 'confirm/confirm_score.json').read_text())['networks']}
    rho, nets, shares = {}, [], []
    for arm, w in CELLS:
        ad = L / 'arms' / ('E' if arm == 'E' else 'orig')
        med = json.loads((ad / f'oracle_all_{w}.json').read_text())['required_lag']['median']
        stored = json.loads((ad / 'parts_all' / f'{w}_s9000_cTinf.json').read_text())['F_curve']
        z = np.load((M / 'E' if arm == 'E' else L / 'planted/mask') / f'anchors_{w}_s9000_cTinf.npz')
        I = {k: z[k] for k in ('path', 't', 'lag', 'proj', 'dqq')}
        keep = np.isfinite(I['proj'])
        ic = an.curve(I['proj'], I['dqq'], I['lag'], keep, cg.bins())
        gap = curve_gap(ic, stored)
        b = cg.bin_of(med)
        inb = cg.bin_of(I['lag']) == b
        shares.append(dict(arm=arm, world=w, lag=med, ideal_repro_max_abs=gap, n_anchors=int(len(keep)), kept_anchors=float(keep.mean()),
                           kept_dqq=float(I['dqq'][keep].sum() / I['dqq'].sum()), kept_anchors_required_bin=float(keep[inb].mean()),
                           n_required_bin=int(inb.sum())))
        for s in cs.SEEDS:
            f = M / arm / f'anchors_{w}_s{s}_c80000.npz'
            r = dict(arm=arm, world=w, seed=s, rho_published=pub[arm, w, s], rho_matched=np.nan, gate='file missing')
            if f.exists() and gap <= 1e-9:
                n = np.load(f)
                part = json.loads((L / 'confirm' / arm / 'parts_all' / f'{w}_s{s}_c80000.json').read_text())
                full = np.isfinite(n['proj'])
                same = all(np.array_equal(n[k], I[k]) for k in ('path', 't', 'lag'))
                g = curve_gap(an.curve(n['proj'], n['dqq'], n['lag'], full, cg.bins()), part['F_curve'])
                r |= dict(gate='pass' if same and g <= 1e-9 else 'FAIL', all_anchor_curve_max_abs=g, anchors_same=same)
                if r['gate'] == 'pass':
                    rc = ir.rho_curve(an.curve(n['proj'], n['dqq'], n['lag'], full & keep, cg.bins()), ic)[0]
                    r['rho_matched'] = float(lt.f_at(rc, med)) if rc else np.nan
            rho[arm, w, s] = r['rho_matched']
            nets.append(r)
    prim, sens = cs.tests(rho), cs.tests(rho, tuple(range(25, 32)))
    doc = dict(primary=prim, sensitivity_seeds_25_31=sens, robust={r['test']: bool(r['p_holm'] <= 0.05) for r in prim},
               kept_shares=shares, networks=nets, script_sha256=jr._sha(__file__))
    with open(M / 'matched_score.json', 'x') as fh:
        json.dump(jr._jsonable(doc), fh, indent=1)
    print(json.dumps(jr._jsonable(dict(primary=prim, robust=doc['robust'], shares=shares)), indent=1))


if __name__ == '__main__':
    main()
