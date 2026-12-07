"""Planted checks at real cell yields and trajectories. Reads no real spike times: only the number of spikes per place cell
(to set yields). Writes planted.csv and, with --freeze, frozen.json.

    python -I plant.py --prep DIR --out DIR --cfg Parallel --draws 10 [--kinds a,b] [--part 0/2]
Per draw, kind and rat: alpha per time bin (sessions of the rat pooled), its label-permutation null (mean and sd over
N_PERM, summed over sessions), and the early-minus-late contrast. Peak memory: core.py, one session at a time."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.animal_retention import core, session as S  # noqa: E402

EARLY, LATE = (0, 1), (3, 4)


def curves(sess, n_perm, rng):
    ll = core.loglik_terms(sess, sess.label, core.ALPHAS).sum(-1)
    null = np.stack([core.loglik_terms(sess, core.permuted(sess.label, rng), core.ALPHAS).sum(-1) for _ in range(n_perm)]) if n_perm else None
    return ll, null


def contrast(L):
    """alpha(early bins pooled) - alpha(late bins pooled) from a B x G log likelihood."""
    return core.peak(L[list(EARLY)].sum(0)) - core.peak(L[list(LATE)].sum(0))


def rematch(r, st, sc):
    """Planted spikes through the deposit's loss of time: keep only their positions, in order within each compartment, and
    place them again with rats.match (as prep.prepare does)."""
    from project7_retention.analysis.animal_retention import rats as R
    comp_of = np.where(r.vid >= 0, r.comp[np.maximum(r.vid, 0)], -1)
    loc = r.z['loc'].astype(float)
    a, b = [], []
    for c in range(4):
        idx = np.flatnonzero(comp_of == c); Q = loc[idx]; inv = np.full(len(comp_of), -1); inv[idx] = np.arange(len(idx))
        for n in range(r.N):
            q = np.sort(st[(sc == n) & (comp_of[st] == c)])
            if not len(q):
                continue
            lo, hi = R.match(loc[q], Q)
            ok = (lo >= 0) & (hi >= lo); lo, hi = idx[lo[ok]], idx[hi[ok]]
            same = r.vid[lo] == r.vid[hi]; lo, hi = lo[same], hi[same]
            mid = (lo + hi) // 2; mid = np.where(r.vid[mid] == r.vid[lo], mid, lo)
            a.append(mid); b.append(np.full(len(mid), n))
    return np.concatenate(a), np.concatenate(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', required=True); ap.add_argument('--out', required=True); ap.add_argument('--cfg', default='Parallel')
    ap.add_argument('--draws', type=int, default=10); ap.add_argument('--kinds', default=','.join(S.KINDS)); ap.add_argument('--perms', type=int, default=0)
    ap.add_argument('--rats', default=''); ap.add_argument('--train', default='all', choices=('all', 'early')); ap.add_argument('--part', default='0/1'); ap.add_argument('--rematch', action='store_true')
    a = ap.parse_args(); i, n = map(int, a.part.split('/'))
    files = S.sessions(a.prep, a.rats.split(',') if a.rats else None, a.cfg)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fn = out / f'planted_{a.cfg}_{i}of{n}.csv'
    W = None
    jobs = [(k, d) for d in range(a.draws) for k in a.kinds.split(',')][i::n]
    rats = {f: S.Rat(f) for f in files}
    with open(fn, 'x', newline='') as fh:
        for kind, d in jobs:
            t0 = time.time(); acc = {}
            for j, f in enumerate(files):
                r = rats[f]
                if r.N == 0:
                    continue
                rng = np.random.default_rng([S.KINDS.index(kind), d, j, 41])
                st, sc = S.plant(r, rng, kind)
                if a.rematch:
                    st, sc = rematch(r, st, sc)
                ll, null = curves(r.session(st, sc, train_bins=None if a.train == 'all' else EARLY), a.perms, rng)
                x = acc.setdefault(r.rat, [0, 0]); x[0] = x[0] + ll
                if a.perms:
                    x[1] = x[1] + null
            for rat, (L, NL) in acc.items():
                row = dict(cfg=a.cfg, kind=kind, draw=d, rat=rat, **{f'a{b}': core.peak(L[b]) for b in range(S.NB)}, contrast=contrast(L))
                if a.perms:
                    nb = np.array([[core.peak(NL[p, b]) for b in range(S.NB)] for p in range(a.perms)])
                    nc = np.array([contrast(NL[p]) for p in range(a.perms)])
                    row.update({f'n{b}': nb[:, b].mean() for b in range(S.NB)}, **{f'nhi{b}': np.quantile(nb[:, b], 0.975) for b in range(S.NB)}, n_contrast=nc.mean(), n_contrast_sd=nc.std())
                if W is None:
                    W = csv.DictWriter(fh, fieldnames=list(row)); W.writeheader()
                W.writerow(row); fh.flush()
            print(kind, d, round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
