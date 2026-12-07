"""Post hoc: the 1 s decoder falls with time since entry partly because the rats fire less (speed falls). Test spikes of every
time bin are thinned to the firing rate of the bin with the lowest rate (per session, all cells together), so every bin
has the same spikes per second; the maps stay as they are. Reference: the same decoder, thinned the same way, on planted
spikes of constant identity whose rate also falls with time since entry at the real ratio. Sham rats, 4 draws.

    python -I decode_thinned.py --prep DIR --out DIR"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.animal_retention import core, score, session as S  # noqa: E402


def run(r, st, sc, rng, thin, full=None):
    r2 = r
    old = (r.st, r.sc)
    r2.st, r2.sc = st, sc
    sess = r2.session()
    m, wv, wb, ww, win_of, q = score.decode_session(r2, sess, rng, 0)
    t = np.flatnonzero(m); used = np.unique(r.vid[t]); mp = np.full(len(r.comp), -1); mp[used] = np.arange(len(used))
    keep = q.copy()
    if thin:
        sec = np.bincount(r.tb[t], minlength=S.NB) * S.DT
        nsp = np.bincount(r.tb[st[q]], minlength=S.NB)
        rate = nsp / np.maximum(sec, 1e-9); p = rate.min() / rate
        keep &= rng.random(len(st)) < p[np.maximum(r.tb[st], 0)]
    spikes = (win_of[st[keep]], r.state[st[keep]], sc[keep])
    ac, *_ = core.decode(sess, r.comp[used], None, len(wv), spikes, r.state[t], win_of[t], np.full(len(t), S.DT), wb, mp[wv], ww, rng)
    w = np.array([ww[wb == b].sum() for b in range(S.NB)])
    r2.st, r2.sc = old
    return ac, w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--prep', required=True); ap.add_argument('--out', required=True); ap.add_argument('--draws', type=int, default=4)
    a = ap.parse_args(); acc = {}
    for f in S.sessions(a.prep, ['5409', '5414']):
        r = S.Rat(f); st0, sc0 = r.st, r.sc
        rng = np.random.default_rng([41, int.from_bytes(f.stem.encode(), 'little') % 2 ** 31])
        m = r.mask(); sec = np.bincount(r.tb[m], minlength=S.NB) * S.DT; rt = np.bincount(r.tb[st0[m[st0]]], minlength=S.NB) / np.maximum(sec, 1e-9)
        for d in range(a.draws):
            for kind in ('real', 'real_thinned', 'planted_constant_thinned'):
                if kind == 'real' and d:
                    continue
                if kind.startswith('planted'):
                    st, sc = S.plant(r, rng, 'constant'); ok = rng.random(len(st)) < (rt / rt.max())[np.maximum(r.tb[st], 0)]; st, sc = st[ok], sc[ok]
                else:
                    st, sc = st0, sc0
                ac, w = run(r, st, sc, rng, kind != 'real')
                acc.setdefault((r.rat, r.cfg, kind), []).append((ac, w))
        print(f.stem, flush=True)
    rows = []
    for (rat, cfg, kind), L in acc.items():
        A, W = np.array([x[0] for x in L]), np.array([x[1] for x in L])
        e = np.nansum(A * W, 0) / np.nansum(W * np.isfinite(A), 0)
        rows.append(dict(rat=rat, cfg=cfg, kind=kind, n=len(L), **{f'acc{b}': e[b] for b in range(S.NB)})); print({k: (round(float(v), 3) if isinstance(v, float) else v) for k, v in rows[-1].items()})
    with open(Path(a.out) / 'decode_thinned.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
