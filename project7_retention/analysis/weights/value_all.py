#!/usr/bin/env python3
"""Total value per held-out step (parent request, 22 Nov 2026; exploratory): per world, over ALL steps t < T_READ of the
recipient paths 1,400-2,399 (1,000 paths, latch.inputs, the oracle's predictions as in latch.stage_oracle):
  V   = mean over horizons and outputs of (q - q_reset)^2   (latch value_V), averaged over every step
  dqq = sum over horizons and outputs of (q_twin - q)^2     (the anchor weight of F), averaged over every step
Steps whose state has no twin (single-class alias group) have dq = 0 and count in the mean, as the parent asked.

stages:
  world    --tag T --out DIR      writes DIR/value_all_<tag>.json (M6 tags go through m6_ideal's world_of)
  summary  --out DIR              joins with rho at the required median of latch/ideal/ideal_table.json and
                                  latch/m6/ideal_table.json; writes DIR/value_all.csv and DIR/value_all_summary.json with
                                  the Spearman of rho against each mean across the worlds, with n
Peak memory: one chunk of 20 paths: beliefs 20 x 200 x N x 8 B (N <= 1,570: 50 MB), predictions 3 x 20 x 195 x 5 x D x 8 B
(D <= 160: 75 MB). Under 0.8 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402

LO, N_PATHS, CHUNK = 1400, 1000, 20
LATCH = Path('~/symm/results/project7/weights_20261121/latch').expanduser()


def stage_world(a):
    from project7_retention.analysis.weights import m6_ideal
    m6_ideal.patch()
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.policies import RandomWalk
    out = Path(a.out)
    fo = out / f'value_all_{a.tag}.json'
    if fo.exists():
        raise FileExistsError(fo)
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    L = w.latents[latent]
    label, base = L.label.astype(np.int64), L.base.astype(np.int64)
    perm, O = lt.class_shift(label, base), lt.predicted_O(w, lay)
    probs = RandomWalk().p[:w.A]
    sV = sD = 0.0
    n = 0
    for lo in range(LO, LO + N_PATHS, CHUNK):
        st, obs, _, _ = lt.inputs(w, lay, lo, CHUNK)
        S = st[:, :lt.T1].astype(np.int64)
        q, q_reset, q_twin = lt.oracle_predictions_O(w, probs, S, obs, perm, O, latent)
        sV += float(((q - q_reset) ** 2).mean((2, 3)).sum())
        sD += float(((q_twin - q) ** 2).sum((2, 3)).sum())
        n += q.shape[0] * q.shape[1]
        del q, q_reset, q_twin
    import resource
    doc = dict(tag=a.tag, n_paths=N_PATHS, first_path=LO, n_steps=n, mean_V=sV / n, mean_dqq=sD / n,
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__))
    with open(fo, 'x') as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(doc), flush=True)


def stage_summary(a):
    from scipy.stats import spearmanr
    out = Path(a.out)
    fc, fs = out / 'value_all.csv', out / 'value_all_summary.json'
    for f in (fc, fs):
        if f.exists():
            raise FileExistsError(f)
    rho = {}
    for t in (LATCH / 'ideal' / 'ideal_table.json', LATCH / 'm6' / 'ideal_table.json'):
        for r in json.loads(t.read_text())['table']:
            rho[r['world']] = (r['rho_at_median'], r['cls'], str(t))
    rows = []
    for p in sorted(out.glob('value_all_*.json')):
        if p.name == 'value_all_summary.json':
            continue
        v = json.loads(p.read_text())
        if v['tag'] in rho:
            r, c, src = rho[v['tag']]
            rows.append(dict(world=v['tag'], rho_at_median=r, cls=c, mean_V=v['mean_V'], mean_dqq=v['mean_dqq'],
                             n_steps=v['n_steps'], table=src))
    ok = [r for r in rows if r['rho_at_median'] is not None and np.isfinite(r['rho_at_median'])]
    res = {}
    for k in ('mean_V', 'mean_dqq'):
        s = spearmanr([r[k] for r in ok], [r['rho_at_median'] for r in ok])
        res[k] = dict(spearman=float(s[0]), p=float(s[1]), n=len(ok))
    with open(fc, 'x', newline='') as fh:
        wr = csv.DictWriter(fh, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    doc = dict(note='exploratory; parent request 22 Nov 2026', spearman_vs_rho=res, worlds=[r['world'] for r in ok],
               missing=sorted(set(rho) - {r['world'] for r in rows}), script_sha256=jr._sha(__file__))
    with open(fs, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1)
    for r in sorted(rows, key=lambda r: -r['mean_dqq']):
        print(f"{r['world']:26s} rho {r['rho_at_median']:.3f}  mean_V {r['mean_V']:.3g}  mean_dqq {r['mean_dqq']:.3g}  {r['cls']}")
    print(json.dumps(res), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('world', 'summary'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag')
    a = ap.parse_args(argv)
    dict(world=stage_world, summary=stage_summary)[a.stage](a)


if __name__ == '__main__':
    main()
