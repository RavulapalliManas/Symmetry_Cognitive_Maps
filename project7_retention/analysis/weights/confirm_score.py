#!/usr/bin/env python3
"""Confirmation of the loss-arm rho on seeds 23-31 (latch/confirm/confirm_registration.json). rho at the registered required
median lag with ideal_ratio.py (fb98aac1) functions; three paired-by-seed one-sided exact sign-flip tests on the mean paired
difference (2^9 assignments), Holm over the three; median paired difference with a 10,000-resample percentile bootstrap over
seeds. A pair with a missing rho counts as difference 0 in the test and is listed. Peak memory: JSON only."""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

TESTS = (('L>orig wall', 'L', 'y3_wall_n1_r1', 1), ('L>orig odour', 'L', 'y3_odour_n1_r1', 1), ('E<orig wall', 'E', 'y3_wall_n1_r1', -1))
SEEDS = tuple(range(23, 32))


def signflip(d):
    """One-sided exact p of the mean of d against the 2^n sign flips (alternative: mean > 0)."""
    d = np.asarray(d, float)
    obs = d.mean()
    s = np.array(list(itertools.product((1, -1), repeat=len(d))))
    return float(np.mean((s * np.abs(d)).mean(1) >= obs - 1e-12))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj.tolist()


def boot_median(d, n=10000, seed=20261123):
    rng = np.random.default_rng(seed)
    m = np.median(np.asarray(d)[rng.integers(0, len(d), (n, len(d)))], axis=1)
    return [float(v) for v in np.quantile(m, (0.025, 0.975))]


def tests(rho, seeds=SEEDS):
    rows = []
    for nm, arm, w, sg in TESTS:
        raw = [sg * (rho[arm, w, s] - rho['orig', w, s]) for s in seeds]
        miss = [s for s, x in zip(seeds, raw) if not np.isfinite(x)]
        d = [x if np.isfinite(x) else 0.0 for x in raw]
        rows.append(dict(test=nm, n=len(seeds), missing_pairs=miss, n_positive=int(sum(x > 0 for x in d)), p=signflip(d),
                         median_signed_diff=float(np.median(d)), median_ci95=boot_median(d), diffs=dict(zip(map(str, seeds), d))))
    for r, a in zip(rows, holm([r['p'] for r in rows])):
        r['p_holm'] = a
    return rows


def main(argv=None):
    from project7_retention.analysis.weights import ideal_ratio as ir, jacobian_retention as jr, latch as lt
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', required=True)
    a = ap.parse_args(argv)
    R, A = Path(a.root), Path(a.root).parent / 'arms'
    if (R / 'confirm_score.json').exists():
        raise FileExistsError(R / 'confirm_score.json')
    if not (jr._sha(ir.__file__).startswith('fb98aac1') and jr._sha(lt.__file__).startswith('3a0e2186')):
        raise SystemExit('ideal_ratio.py or latch.py is not the registered version')
    rho, nets = {}, []
    for arm, w in (('orig', 'y3_wall_n1_r1'), ('L', 'y3_wall_n1_r1'), ('E', 'y3_wall_n1_r1'), ('orig', 'y3_odour_n1_r1'),
                   ('L', 'y3_odour_n1_r1'), ('gru', 'y3_wall_n1_r1'), ('gru', 'y3_odour_n1_r1')):
        ideal = json.loads((A / ('E' if arm == 'E' else 'orig') / 'parts_all' / f'{w}_s9000_cTinf.json').read_text())
        med = json.loads((A / ('E' if arm == 'E' else 'orig') / f'oracle_all_{w}.json').read_text())['required_lag']['median']
        for s in ((23, 24) if arm == 'gru' else SEEDS):
            f, v, g = R / arm / 'parts_all' / f'{w}_s{s}_c80000.json', np.nan, {}
            if f.exists():
                p = json.loads(f.read_text())
                rc, _ = ir.rho_curve(p['F_curve'], ideal['F_curve'])
                v = float(lt.f_at(rc, med)) if rc else np.nan
                g = dict(rollout_check=p['rollout_check'], match_rate=p['match_rate'], peak_rss_mb=p['peak_rss_mb'],
                         F_at_median=float(lt.f_at(p['F_curve'], med)))
            rho[arm, w, s] = v
            nets.append(dict(arm=arm, world=w, seed=s, rho=v, lag=med, part_exists=f.exists(), **g))
    fam, sens = tests(rho), tests(rho, tuple(range(25, 32)))
    cells = {}
    for n in nets:
        cells.setdefault((n['arm'], n['world']), []).append(n['rho'])
    doc = dict(primary=fam, sensitivity_seeds_25_31=sens, networks=nets,
               cells=[dict(arm=k[0], world=k[1], n=int(np.isfinite(v).sum()), median=float(np.nanmedian(v)), min=float(np.nanmin(v)),
                           max=float(np.nanmax(v))) for k, v in cells.items() if np.isfinite(v).any()], script_sha256=jr._sha(__file__))
    with open(R / 'confirm_score.json', 'x') as fh:
        json.dump(jr._jsonable(doc), fh, indent=1)
    print(json.dumps(jr._jsonable(doc), indent=1))


if __name__ == '__main__':
    main()
