#!/usr/bin/env python3
"""Review check 2, amended (latch/review/review_check2b_registration.json, 2026-11-22T15:22:49Z): lag-matched decoding on
every held-out step, without the per-bin quota of the first run (which censored the decoder curves at lags <= 8).

network stage (one network, ckpt_80000), two streamed passes over latch's recipient paths 1,400-9,399 (chunks of 40,
latch's initial-state draws):
  pass 1  oracle.run per chunk (lag_discriminating of the latent); eligible steps: multi-class alias group, lag 1..30;
          even paths -> a training sample capped at CAP states per (alias group, class) (reservoir); odd paths -> their
          (path, step, lag, class, group) kept.
  fit     linear (StandardScaler + multinomial LogisticRegression C = 1) and MLP (64 ReLU, early stopping) on the training
          sample balanced over classes inside each complete group (lag_decode.balanced).
  pass 2  forward of the odd paths again; per eligible step only the correct/incorrect flag of each decoder is kept.
  score   per lag bin (lag_decode.BINS), the flags balanced over classes inside complete groups; d = (acc - 1/K)/(1 - 1/K);
          bins with >= 200 balanced states; T_rel of d against F of latch/table/parts_all/<tag>_s<seed>_c80000.json.
summary stage: the registered reading rule over the 6 networks.

Peak memory: the training sample <= 324 groups x 4 classes x 50 x 500 x 4 B = 130 MB; one chunk's states 40 x 200 x 500
x 4 B = 16 MB; oracle.run on 40 paths (beliefs 40 x N x 8 B per step, N <= 1,570); per odd step 5 small ints and 2 flags
(about 4,000 x 100 x 30 B = 12 MB); torch and sklearn 450 MB. Bound 1.0 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402
from project7_retention.analysis.weights import lag_decode as ld  # noqa: E402
from project7_retention.analysis.weights import latch as lt  # noqa: E402

CAP, LAG_MAX, CHUNK = 50, 30, 40


def stage_network(a):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from project7_retention import provenance
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    core, seed, init_sigma = lt.load(a.tag, a.checkpoint)
    fo = out / f'lagdecode2_{a.tag}_s{seed}.json'
    if fo.exists():
        raise FileExistsError(fo)
    L = w.latents[latent]
    label, base = L.label.astype(np.int64), L.base.astype(np.int64)
    multi, K = lt.multi_class(label, base), int(L.K)
    probs = RandomWalk().p[:w.A]
    H = core.rnn.cell.hidden_size
    rng = np.random.default_rng([seed, 0x1A6E])

    def chunks():
        gen = torch.Generator().manual_seed(seed + 7)
        for lo in range(0, lt.RECIP[1], CHUNK):
            m = min(CHUNK, lt.RECIP[1] - lo)
            h0 = torch.rand(m, H, generator=gen) * init_sigma
            if lo >= lt.RECIP[0]:
                yield lo, m, h0

    # pass 1
    store, seen, odd = {}, {}, []
    for lo, m, h0 in chunks():
        st, obs, xo, xa = lt.inputs(w, lay, lo, m)
        S = st[:, :lt.T1].astype(np.int64)
        lag = oracle.run(w, probs, S, obs, latents=[latent], ks=(1,))[latent]['lag_discriminating'][:, :lt.T_READ]
        Sa = S[:, :lt.T_READ]
        el = multi[Sa] & (lag >= 1) & (lag <= LAG_MAX)
        i, t = np.nonzero(el)
        ev = (lo + i) % 2 == 0
        if ev.any():
            with torch.no_grad():
                Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0).numpy()
            for ii, tt in zip(i[ev], t[ev]):
                key = (int(base[Sa[ii, tt]]), int(label[Sa[ii, tt]]))
                n = seen.get(key, 0) + 1
                seen[key] = n
                lst = store.setdefault(key, [])
                if len(lst) < CAP:
                    lst.append(Hc[ii, tt].copy())
                else:
                    j = rng.integers(n)
                    if j < CAP:
                        lst[j] = Hc[ii, tt].copy()
            del Hc
        od = ~ev
        odd.append((lo, i[od], t[od], lag[i[od], t[od]].astype(np.int16), label[Sa[i[od], t[od]]].astype(np.int8),
                    base[Sa[i[od], t[od]]].astype(np.int32)))
    keys = sorted(store)
    Xtr = np.concatenate([np.stack(store[k]) for k in keys])
    ytr = np.concatenate([np.full(len(store[k]), k[1]) for k in keys])
    gtr = np.concatenate([np.full(len(store[k]), k[0]) for k in keys])
    del store
    tr = ld.balanced(np.arange(len(ytr)), ytr, gtr, K, rng)
    dec = {'linear': make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
           'mlp': make_pipeline(StandardScaler(), MLPClassifier((64,), early_stopping=True, max_iter=300, random_state=seed))}
    for model in dec.values():
        model.fit(Xtr[tr], ytr[tr])
    del Xtr
    # pass 2
    meta = {lo: rest for lo, *rest in odd}
    lags, cls, grp, corr = [], [], [], {nm: [] for nm in dec}
    for lo, m, h0 in chunks():
        i, t, lg, c, g = meta[lo]
        if not len(i):
            continue
        st, obs, xo, xa = lt.inputs(w, lay, lo, m)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0).numpy()
        Xo = Hc[i, t]
        for nm, model in dec.items():
            corr[nm].append(model.predict(Xo) == c)
        lags.append(lg); cls.append(c); grp.append(g)
        del Hc, Xo
    lags, cls, grp = (np.concatenate(v).astype(np.int64) for v in (lags, cls, grp))
    res = dict(tag=a.tag, seed=seed, checkpoint=str(a.checkpoint), K=K, n_train=int(len(tr)), n_odd_steps=int(len(lags)),
               n_train_keys=len(keys), curves={})
    for nm in dec:
        cc = np.concatenate(corr[nm])
        cur = []
        for lo_, hi_ in ld.BINS:
            te = ld.balanced(np.flatnonzero((lags >= lo_) & (lags <= hi_)), cls, grp, K, rng)
            if len(te) < 200:
                continue
            acc = float(cc[te].mean())
            cur.append([float(lags[te].mean()), (acc - 1 / K) / (1 - 1 / K), int(len(te)), acc])
        res['curves'][nm] = cur
        t_rel, t_abs = jr.half_lives([c_[0] for c_ in cur], [c_[1] for c_ in cur])
        res[f'{nm}_T_rel'], res[f'{nm}_T_abs'] = t_rel, t_abs
    part = json.loads((Path(a.table) / 'parts_all' / f'{a.tag}_s{seed}_c80000.json').read_text())
    Fc = [c_ for c_ in part['F_curve'] if c_[0] <= LAG_MAX + 0.5]
    res['F_curve'], res['F_T_rel'] = Fc, lt._fl(part['F_T_rel'])
    from scipy.stats import spearmanr
    for nm in dec:
        common = [(c_[1], lt.f_at(Fc, c_[0])) for c_ in res['curves'][nm] if np.isfinite(lt.f_at(Fc, c_[0]))]
        res[f'{nm}_spearman_vs_F'] = float(spearmanr([u for u, _ in common], [v for _, v in common])[0]) if len(common) >= 4 else np.nan
        res[f'{nm}_bins'] = len(res['curves'][nm])
    res |= dict(peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__),
                manifest=provenance.manifest(vars(a)))
    with open(fo, 'x') as f:
        json.dump(jr._jsonable(res), f, indent=1, default=str)
    print(json.dumps(jr._jsonable({k: v for k, v in res.items() if k not in ('curves', 'F_curve', 'manifest')})), flush=True)


def stage_summary(a):
    """The registered reading rule (unchanged) over lagdecode2_*.json."""
    out = Path(a.out)
    fs = out / 'lagdecode2_summary.json'
    if fs.exists():
        raise FileExistsError(fs)
    recs = [json.loads(p.read_text()) for p in sorted(out.glob('lagdecode2_y3*_s*.json'))]
    rows, n_track, n_out, n_use = [], 0, 0, 0
    for r in recs:
        F = lt._fl(r['F_T_rel'])
        Ts = {nm: lt._fl(r[f'{nm}_T_rel']) for nm in ('linear', 'mlp')}
        best = max(Ts, key=lambda k: Ts[k] if not np.isnan(Ts[k]) else -1)
        Td = Ts[best]
        ratio = Td / F if np.isfinite(F) and F > 0 and not np.isnan(Td) else np.nan
        cls = ('tracks' if np.isfinite(ratio) and 1 / 1.5 <= ratio <= 1.5 else 'decode outlasts use' if ratio > 1.5
               else 'use outlasts decode' if ratio < 1 / 1.5 else 'not computable')
        n_track += cls == 'tracks'; n_out += cls == 'decode outlasts use'; n_use += cls == 'use outlasts decode'
        rows.append(dict(tag=r['tag'], seed=r['seed'], F_T_rel=F, linear_T_rel=Ts['linear'], mlp_T_rel=Ts['mlp'], longer=best,
                         ratio=ratio, cls=cls, linear_bins=r['linear_bins'], mlp_bins=r['mlp_bins'],
                         linear_spearman=r['linear_spearman_vs_F'], mlp_spearman=r['mlp_spearman_vs_F'], n_train=r['n_train'],
                         n_odd_steps=r['n_odd_steps']))
    verdict = ('decoder tracks F: dissociation withdrawn (lag-mismatch artefact)' if n_track >= 5 else
               'decoding outlasts use' if n_out >= 5 else 'use outlasts decoding' if n_use >= 5 else 'mixed')
    doc = dict(registration=str(out / 'review_check2b_registration.json'), n=len(rows), verdict=verdict, rows=rows)
    with open(fs, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1)
    print(json.dumps(jr._jsonable(doc), indent=1), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('network', 'summary'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--table', default=str(Path.home() / 'symm/results/project7/weights_20261121/latch/table'))
    ap.add_argument('--tag')
    ap.add_argument('--checkpoint')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    dict(network=stage_network, summary=stage_summary)[a.stage](a)


if __name__ == '__main__':
    main()
