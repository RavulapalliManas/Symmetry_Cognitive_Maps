#!/usr/bin/env python3
"""Workstream Q: decoding of the cue class against lag in the two loss-weight worlds (Y3 wall, odour; K = 4 quarter turns).

bank (per world, network-free): held-out paths 30,000..33,999 (not read by any earlier analysis); oracle.run's lag_discriminating (steps
  since the last input that tells the classes apart); states in complete alias groups (all four classes exist), lag 1..40.
  even paths: at most 60 training states per (group, class); odd paths: at most 700 scored states per lag, random, seeded. The same states
  for every network.
net (one checkpoint): clean forward (latch.inputs, fixed initial states), StandardScaler + multinomial logistic regression (C = 1) on the
  training states; per scored state the three margins logit(true) - logit(other). Pairwise accuracy = share of margins > 0.
Peak memory: training states <= 25,000 x 500 x 4 B = 50 MB (float64 100 MB), scored 28,000 x 500 x 4 = 56 MB, forward chunk 40 x 200 x 500 x 4 B;
oracle beliefs 40 x N x 8 B; torch 450 MB. Bound 1.2 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

Q = Path('~/symm/results/project7/coverage_20261124/Q').expanduser()
LO, NP, CHUNK, LAG_MAX, CAP, QUOTA = 30000, 4000, 40, 40, 60, 700


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def stage_bank(a):
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fz = out / f'bank_{a.tag}.npz'
    if fz.exists():
        raise FileExistsError(fz)
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    L = w.latents[latent]
    label, base, K = L.label.astype(np.int64), L.base.astype(np.int64), int(L.K)
    pairs = np.unique(np.stack([base, label], 1), axis=0)
    complete = (np.bincount(pairs[:, 0], minlength=base.max() + 1) == K)[base]
    probs = RandomWalk().p[:w.A]
    rec = []
    for lo in range(LO, LO + NP, CHUNK):
        st, obs, _, _ = lt.inputs(w, lay, lo, CHUNK)
        S = st[:, :lt.T1].astype(np.int64)
        res = oracle.run(w, probs, S, obs, latents=[latent], ks=(1,))[latent]
        lag, bound, Sa = res['lag_discriminating'][:, :lt.T_READ], res['bound'][:, :lt.T_READ], S[:, :lt.T_READ]
        i, t = np.nonzero(complete[Sa] & (lag >= 1) & (lag <= LAG_MAX))
        rec.append(np.stack([lo + i, t, lag[i, t], label[Sa[i, t]], base[Sa[i, t]], (1e4 * bound[i, t]).astype(int)], 1).astype(np.int32))
    r = np.concatenate(rec)
    rng = np.random.default_rng(13)
    r = r[rng.permutation(len(r))]
    ev = r[:, 0] % 2 == 0
    tr, seen = [], {}
    for x in r[ev]:
        k = (x[4], x[3]); seen[k] = seen.get(k, 0) + 1
        if seen[k] <= CAP:
            tr.append(x)
    te = [r[~ev][r[~ev][:, 2] == l][:QUOTA] for l in range(1, LAG_MAX + 1)]
    tr, te = np.array(tr), np.concatenate(te)
    np.savez_compressed(fz, train=tr, test=te, K=K, n_groups=complete.sum())
    print(json.dumps(dict(tag=a.tag, K=K, eligible=len(r), train=len(tr), test=len(te), groups=int(len(np.unique(base[complete]))),
                          per_lag=np.bincount(te[:, 2], minlength=LAG_MAX + 1).tolist(), bound_mean=float(te[:, 5].mean() / 1e4), rss=rss())))


WIN = ((1, 5), (6, 10), (11, 20), (21, 40))


def fit_margins_windows(Xtr, tr, Xte, te, K, seed):
    """One decoder per lag window: trained on the even-path training states of that window (the balancing needs complete groups inside it)."""
    out = np.full((len(te), K - 1), np.nan, np.float32)
    for lo, hi in WIN:
        a, b_ = np.flatnonzero((tr[:, 2] >= lo) & (tr[:, 2] <= hi)), np.flatnonzero((te[:, 2] >= lo) & (te[:, 2] <= hi))
        from project7_retention.analysis.weights import lag_decode as ld
        if len(ld.balanced(np.arange(len(a)), tr[a, 3], tr[a, 4], K, np.random.default_rng([seed, 0x51]))) >= 400:
            out[b_] = fit_margins(Xtr[a], tr[a, 3], tr[a, 4], Xte[b_], te[b_, 3], K, seed)[0]      # else NaN: no complete group in the window
    return out


def fit_margins(Xtr, ytr, gtr, Xte, yte, K, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from project7_retention.analysis.weights import lag_decode as ld
    tr = ld.balanced(np.arange(len(ytr)), ytr, gtr, K, np.random.default_rng([seed, 0x51]))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xtr[tr], ytr[tr])
    z = m.decision_function(Xte)
    zt = z[np.arange(len(yte)), yte][:, None]
    oth = np.array([[c for c in range(K) if c != y] for y in range(K)])[yte]
    return (zt - np.take_along_axis(z, oth, 1)).astype(np.float32), len(tr)


def stage_net(a):
    import torch
    from project7_retention.analysis.weights import arm_latch as al
    from project7_retention.analysis.weights import jacobian_retention as jr
    from project7_retention.analysis.weights import latch as lt
    al.patch(a.arm_e)
    torch.set_num_threads(4)
    t0 = time.time()
    out = Path(a.out)
    fz = out / f'{a.name}.npz'
    if fz.exists():
        raise FileExistsError(fz)
    b = np.load(out / f'bank_{a.tag}.npz')
    tr, te, K = b['train'], b['test'], int(b['K'])
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    core, seed, sig = lt.load(a.tag, a.checkpoint)
    core.eval()
    X = {s: np.zeros((len(v), 500), np.float32) for s, v in (('tr', tr), ('te', te))}
    for lo in range(LO, LO + NP, CHUNK):
        _, _, xo, xa = lt.inputs(w, lay, lo, CHUNK)
        h0 = torch.rand(CHUNK, 500, generator=torch.Generator().manual_seed(lo)) * sig
        with torch.no_grad():
            h = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0).numpy()
        for s, v in (('tr', tr), ('te', te)):
            ix = np.flatnonzero((v[:, 0] >= lo) & (v[:, 0] < lo + CHUNK))
            X[s][ix] = h[v[ix, 0] - lo, v[ix, 1]]
    marg, ntr = fit_margins(X['tr'], tr[:, 3], tr[:, 4], X['te'], te[:, 3], K, seed)
    np.savez_compressed(fz, margins=marg, margins_w=fit_margins_windows(X['tr'], tr, X['te'], te, K, seed))
    doc = dict(name=a.name, tag=a.tag, checkpoint=a.checkpoint, seed=seed, n_train=ntr, n_test=len(te), sec=round(time.time() - t0), peak_rss_mb=rss(),
               checkpoint_sha256=jr._sha(a.checkpoint), script_sha256=jr._sha(__file__))
    (out / f'{a.name}.json').write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('bank', 'net'))
    ap.add_argument('--out', default=str(Q / 'y3'))
    ap.add_argument('--tag', required=True)
    ap.add_argument('--checkpoint')
    ap.add_argument('--name')
    ap.add_argument('--arm-e', action='store_true')
    a = ap.parse_args(argv)
    dict(bank=stage_bank, net=stage_net)[a.stage](a)


if __name__ == '__main__':
    main()
