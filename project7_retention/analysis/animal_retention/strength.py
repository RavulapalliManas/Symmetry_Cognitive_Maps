"""Post hoc (after the real curves were seen): size of the identity signal and the misregistration control.
Held-out gain of the identity maps in bits per spike, LL(alpha = 1) - LL(alpha = 0) over all bins of 'main', for real
spikes, for planted codes and for planted repeated fields seen through displaced tracking frames (shift1-3: each
compartment displaced by a random fixed vector of rms 1, 2, 3 cm; no identity code). Also the split-half reliability of
the maps: same compartment (odd against even visits) and different compartments.

    python -I strength.py --prep DIR --out DIR --draws 4"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.animal_retention import core, session as S  # noqa: E402


def bits(sess, label=None):
    L = core.loglik_terms(sess, sess.label if label is None else label, np.array([0.0, 1.0])).sum((0, 2))
    return (L[1] - L[0]) / np.log(2), sess.tk.sum()


def halves(sess):
    """Mean map correlation, odd against even visits: same compartment, and different compartments (bins with dwell)."""
    r_same, r_diff = [], []
    odd = np.zeros(len(sess.label), bool)
    for c in range(sess.C):
        i = np.flatnonzero(sess.label == c); odd[i[::2]] = True
    lam = np.zeros((2, sess.C, sess.P, sess.kp.shape[2])); ok = np.ones(sess.P, bool)
    for h, m in enumerate((odd, ~odd)):
        for c in range(sess.C):
            q = m & (sess.label == c)
            d = sess.dp[q].sum(0); lam[h, c] = sess.kp[q].sum(0) / np.maximum(d, 1e-9); ok &= d.mean(1) > 0.3
    for n in range(lam.shape[-1]):
        for a in range(sess.C):
            for b in range(sess.C):
                x, y = lam[0, a, ok, n], lam[1, b, ok, n]
                if x.std() > 0 and y.std() > 0:
                    (r_same if a == b else r_diff).append(np.corrcoef(x, y)[0, 1])
    return np.mean(r_same), np.mean(r_diff)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--prep', required=True); ap.add_argument('--out', required=True); ap.add_argument('--draws', type=int, default=4)
    a = ap.parse_args(); T = {}; H = {}
    for f in S.sessions(a.prep, ['5409', '5414']):
        r = S.Rat(f)
        for kind in ('real', 'constant', 'weak_constant', 'none', 'shift1', 'shift2', 'shift3'):
            for d in range(1 if kind == 'real' else a.draws):
                rng = np.random.default_rng([S.KINDS.index(kind) if kind != 'real' else 99, d, 7])
                sess = r.session() if kind == 'real' else r.session(*S.plant(r, rng, kind))
                b, n = bits(sess); x = T.setdefault((r.rat, r.cfg, kind), [0.0, 0.0]); x[0] += b; x[1] += n
                y = H.setdefault((r.rat, r.cfg, kind), []); y.append((*halves(sess), r.N))
                L = core.loglik_terms(sess, sess.label, core.ALPHAS).sum((0, 2)); x += [0] if len(x) == 2 else []; x[2] = x[2] + L if np.ndim(x[2]) else L
        print(f.stem, flush=True)
    rows = []
    for k, (b, n, L) in T.items():
        h = np.array(H[k]); w = h[:, 2]
        rows.append(dict(rat=k[0], cfg=k[1], kind=k[2], bits_per_spike=b / n, alpha_pooled=core.peak(L), r_same_half=np.average(h[:, 0], weights=w), r_diff_half=np.average(h[:, 1], weights=w)))
        print({q: (round(float(v), 4) if isinstance(v, float) else v) for q, v in rows[-1].items()})
    with open(Path(a.out) / 'strength.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
