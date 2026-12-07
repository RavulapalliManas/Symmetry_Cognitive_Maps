"""Score real spikes (after frozen.json exists), per session; aggregate.py pools over sessions and rats.

    python -I score.py --prep DIR --out DIR --frozen frozen.json [--part 0/2]
Per session and layout: log-likelihood tables of alpha per bin (real and N_PERM label permutations) for the variants
  main        zones matched, direction gain, speed >= 3 cm/s, place cells
  early       identity maps from the first two bins only (secondary readout)
  allspeed    no speed filter
  nozone      no zone weighting
  nodir       no direction gain
  nogain      no slow per-cell gain over the session
  long6       visits of 6 s or more, bins 0-2 (the same visits in every bin)
  allcells    all accepted clusters
  late_exit   main on samples at least 1.5 s before the exit
and, for main, the decoder of 1 s windows and the behaviour per bin (mean speed, seconds, distinct position bins visited).
Saved: one npz per session. Peak memory: core.py; permutation tables 100 x 5 x 91 x 8 B."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.animal_retention import core, session as S, prep  # noqa: E402

VARIANTS = ('main', 'early', 'allspeed', 'nozone', 'nodir', 'nogain', 'long6', 'allcells', 'late_exit')


def tables(sess, n_perm, rng, per_cell=False):
    L = core.loglik_terms(sess, sess.label, core.ALPHAS)
    P = np.stack([core.loglik_terms(sess, core.permuted(sess.label, rng), core.ALPHAS).sum(-1) for _ in range(n_perm)]) if n_perm else np.zeros((0,) + L.shape[:2])
    return (L if per_cell else L.sum(-1)), P


def decode_session(r, sess_main, rng, n_perm, win_s=1.0):
    """1 s windows within a visit and time bin (main mask)."""
    m = r.mask()
    t = np.flatnonzero(m)
    w = np.floor(np.nan_to_num(r.tau) / win_s).astype(int)
    key = r.vid[t] * 100000 + np.minimum(w[t], 99999)
    uq, inv = np.unique(key, return_inverse=True)
    win_visit = uq // 100000
    # a window's bin: the bin of its first sample
    first = np.full(len(uq), -1); first[inv[::-1]] = r.tb[t][::-1]
    win_w = np.zeros(len(uq))
    zw = sess_main.w                                     # (B, S)
    np.add.at(win_w, inv, zw[r.tb[t], r.state[t]] * S.DT)
    win_of = np.full(len(r.vid), -1); win_of[t] = inv
    q = m[r.st]
    return m, win_visit, first, win_w, win_of, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', required=True); ap.add_argument('--out', required=True); ap.add_argument('--frozen', required=True); ap.add_argument('--part', default='0/1')
    a = ap.parse_args(); i, n = map(int, a.part.split('/'))
    fz = json.loads(Path(a.frozen).read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f in S.sessions(a.prep)[i::n]:
        g = out / f.name
        if g.exists():
            continue
        t0 = time.time(); r = S.Rat(f)
        if r.N == 0:
            continue
        rng = np.random.default_rng([fz['seed'], int.from_bytes(f.stem.encode(), 'little') % 2 ** 31])
        res = {}
        for v in VARIANTS:
            rr = S.Rat(f, all_cells=True) if v == 'allcells' else r
            kw = {}
            if v == 'early':
                kw['train_bins'] = (0, 1)
            if v == 'allspeed':
                kw['mask'] = rr.mask(speed=False)
            if v == 'late_exit':
                kw['mask'] = rr.mask() & (rr.z['texit'] >= 1.5)
            if v == 'long6':
                kw['mask'] = rr.mask(min_dur=6.0, first_bins=3); kw['nb'] = 3
            if v == 'nozone':
                kw['unmatched'] = True
            if v == 'nogain':
                kw['visit_time'] = None
            if v == 'nodir':
                kw['direction'] = False
            sess = rr.session(**kw)
            L, P = tables(sess, fz['n_perm'] if v in ('main', 'early') else fz['n_perm_variant'], rng, per_cell=(v == 'main'))
            res[f'{v}_L'], res[f'{v}_P'] = L, P
            res[f'{v}_zones'] = int(sess.keep.sum()); res[f'{v}_n'] = sess.tk.sum((0, 2)).astype(float)
            if v == 'main':
                main_sess = sess
        # decoder
        m, wv, wb, ww, win_of, q = decode_session(r, main_sess, rng, 0)
        full = r.session()                                    # visits with no samples are dropped in Session: map ids
        used = np.unique(r.vid[np.flatnonzero(m)]); mp = np.full(len(r.comp), -1); mp[used] = np.arange(len(used))
        t = np.flatnonzero(m)
        lab = r.comp[used]
        spikes = (win_of[r.st[q]], r.state[r.st[q]], r.sc[q])
        acc = []
        for p in range(fz['n_perm_decode'] + 1):
            lb = lab if p == 0 else core.permuted(lab, rng)
            ac, pm, ok, pt = core.decode(full, lb, None, len(wv), spikes, r.state[t], win_of[t], np.full(len(t), S.DT), wb, mp[wv], ww, rng)
            acc.append(ac if len(ac) == S.NB else np.r_[ac, np.full(S.NB - len(ac), np.nan)])
            if p == 0:
                res['win_ok'], res['win_pt'] = ok, pt
        res.update(dec_acc=acc[0], dec_null=np.array(acc[1:]), win_bin=wb, win_w=ww, win_visit=wv)
        res['beh'] = np.array([[((r.vid >= 0) & (r.tb == b)).sum() * S.DT, (m & (r.tb == b)).sum() * S.DT, r.z['speed'][m & (r.tb == b)].mean() if (m & (r.tb == b)).any() else np.nan,
                                len(np.unique(r.z['pos'][m & (r.tb == b)])), len(r.sc[m[r.st] & (r.tb[r.st] == b)]) / max((m & (r.tb == b)).sum() * S.DT, 1e-9) / r.N] for b in range(S.NB)])
        np.savez_compressed(g, rat=r.rat, date=r.date, cfg=r.cfg, N=r.N, n_visits=len(r.comp), alphas=core.ALPHAS, **res)
        print(f.stem, r.N, round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
