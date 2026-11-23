#!/usr/bin/env python3
"""T_extended_training primary test (project7_retention/predictions/T_extended_training.json, content 2781342c).

rho at the required median lag per network and checkpoint with ideal_ratio.py's functions (rho_curve: bins paired by
causal bin index, F_ideal >= 0.1; latch.f_at interpolation), against the existing oracles and ideals of y3_wall_n1_r1
and y3_odour_n1_r1. 80,000 is the parents' ckpt_80000 (latch/table/parts_all); the continued runs' own ckpt_80000 is
scored as an identity check. Registered test: per network delta = rho(320k) - rho(80k); mean over the 6 networks with a
95% t-interval (df 5); per world the mean over 3 networks (df 2). Readings exactly as registered:
  finite_training_plateau: a world mean at 320k above 0.3, or the 6-network delta interval above 0 with
                           rho(80k) <= rho(160k) <= rho(320k) in the world means
  equilibrium_floor:       the delta interval contains 0 and neither world mean exceeds 0.3 at 320k
  falling:                 the delta interval below 0
Writes DIR/extended_score.json. Peak memory: JSON files only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import ideal_ratio as ir  # noqa: E402
from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402
from project7_retention.analysis.weights import latch as lt  # noqa: E402

WORLDS, SEEDS, STEPS = ('y3_wall_n1_r1', 'y3_odour_n1_r1'), (20, 21, 22), ('80000', '160000', '320000')


def rho_of(part, ideal, median):
    rc, _ = ir.rho_curve(json.loads(part.read_text())['F_curve'], ideal['F_curve'])
    return float(lt.f_at(rc, median)) if rc else np.nan


def t_interval(x, df):
    from scipy.stats import t
    x = np.asarray(x, float)
    h = t.ppf(0.975, df) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--table', default=str(Path.home() / 'symm/results/project7/weights_20261121/latch/table'))
    a = ap.parse_args(argv)
    out, tab = Path(a.out), Path(a.table)
    fs = out / 'extended_score.json'
    if fs.exists():
        raise FileExistsError(fs)
    nets, wm = [], {}
    for w in WORLDS:
        ideal = json.loads((out / 'parts_all' / f'{w}_s9000_cTinf.json').read_text())
        med = json.loads((out / f'oracle_all_{w}.json').read_text())['required_lag']['median']
        for s in SEEDS:
            r = dict(world=w, seed=s, required_median=med,
                     rho_parent_80000=rho_of(tab / 'parts_all' / f'{w}_s{s}_c80000.json', ideal, med))
            for c in STEPS:
                r[f'rho_{c}'] = rho_of(out / 'parts_all' / f'{w}_s{s}_c{c}.json', ideal, med)
            r['identity_80000_abs_diff'] = abs(r['rho_80000'] - r['rho_parent_80000'])
            r['delta'] = r['rho_320000'] - r['rho_parent_80000']
            nets.append(r)
        rs = [n for n in nets if n['world'] == w]
        wm[w] = {c: float(np.mean([n['rho_parent_80000' if c == '80000' else f'rho_{c}'] for n in rs])) for c in STEPS}
        wm[w]['delta_mean_df2'] = t_interval([n['delta'] for n in rs], 2)
    d6 = t_interval([n['delta'] for n in nets], 5)
    mono = {w: wm[w]['80000'] <= wm[w]['160000'] <= wm[w]['320000'] for w in WORLDS}
    any_above = any(wm[w]['320000'] > 0.3 for w in WORLDS)
    readings = dict(
        finite_training_plateau=bool(any_above or (d6[1] > 0 and all(mono.values()))),
        equilibrium_floor=bool(d6[1] <= 0 <= d6[2] and not any_above),
        falling=bool(d6[2] < 0))
    doc = dict(registration='project7_retention/predictions/T_extended_training.json (content 2781342c)', networks=nets,
               world_means=wm, delta_6=dict(mean=d6[0], ci95=[d6[1], d6[2]], df=5), world_means_monotone=mono,
               world_mean_320k_above_0_3=any_above, readings=readings,
               ideal_ratio_sha256=jr._sha(ir.__file__), latch_sha256=jr._sha(lt.__file__), script_sha256=jr._sha(__file__))
    with open(fs, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1)
    for n in nets:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in n.items()})
    print(json.dumps(jr._jsonable(dict(world_means=wm, delta_6=doc['delta_6'], monotone=mono, readings=readings)), indent=1))


if __name__ == '__main__':
    main()
