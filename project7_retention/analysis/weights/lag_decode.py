#!/usr/bin/env python3
"""Review check 2 (registered: latch/review/review_checks_registration.json, 2026-11-22T12:26:27Z): decoding of the latent
at lag k after the cue, at the same all-steps anchors as latch.py's F, against F at lag k.

network stage (one network, ckpt_80000): hidden states at the anchors of latch/table/oracle_all_<tag>.npz (latch's forward,
same paths and initial states); decoders of the class fitted on even paths, scored on odd paths, training and scored
states balanced over classes inside each alias group (groups holding every class), chance 1/K:
  linear  StandardScaler + multinomial LogisticRegression (C = 1, max_iter 2,000)
  mlp     StandardScaler + MLPClassifier (64 ReLU units, early stopping, max_iter 300)
d_k = (accuracy - 1/K) / (1 - 1/K) per lag bin (bins 1..10, 11-15, 16-20, 21-30), against the F curve of
latch/table/parts_all/<tag>_s<seed>_c80000.json; T_rel of each curve (jacobian_retention.half_lives).
summary stage: the registered reading over the 6 networks.

Peak memory: states at the anchors 24,000 x 500 x 4 B = 48 MB, one chunk's forward (40 MB), sklearn fits on at most
24,000 x 500 (96 MB in float64), torch 350 MB. Bound 0.9 GB.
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
from project7_retention.analysis.weights import latch as lt  # noqa: E402

BINS = [(k, k) for k in range(1, 11)] + [(11, 15), (16, 20), (21, 30)]


def balanced(idx, label, group, K, rng):
    """Indices of idx balanced over the K classes inside each group that holds all K classes."""
    keep = []
    for g in np.unique(group[idx]):
        gi = idx[group[idx] == g]
        cnt = np.bincount(label[gi], minlength=K)
        if (cnt[:K] == 0).any():
            continue
        n = cnt[:K].min()
        for c in range(K):
            ci = gi[label[gi] == c]
            keep.append(rng.choice(ci, n, replace=False))
    return np.sort(np.concatenate(keep)) if keep else np.zeros(0, int)


def stage_network(a):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from project7_retention import provenance
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    tab = Path(a.table)
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    core, seed, init_sigma = lt.load(a.tag, a.checkpoint)
    fo = out / f'lagdecode_{a.tag}_s{seed}.json'
    if fo.exists():
        raise FileExistsError(fo)
    oz = dict(np.load(tab / f'oracle_all_{a.tag}.npz'))
    label, base = oz['label'], oz['base']
    K = int(w.latents[latent].K)
    vp, vt, vl, vs = oz['value_path'], oz['value_t'], oz['value_lag'], oz['value_state']
    H = core.rnn.cell.hidden_size
    gen = torch.Generator().manual_seed(seed + 7)
    X = np.zeros((len(vp), H), np.float32)
    for lo in range(0, lt.RECIP[1], a.chunk):                     # the same initial-state draws as latch.stage_network
        m = min(a.chunk, lt.RECIP[1] - lo)
        st, _, xo, xa = lt.inputs(w, lay, lo, m) if lo >= lt.RECIP[0] else (None, None, None, None)
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        if st is None:
            continue
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0)
        idx = np.flatnonzero((vp >= lo) & (vp < lo + m))
        X[idx] = Hc[vp[idx] - lo, vt[idx]].numpy()
        del Hc
    y, g = label[vs], base[vs]
    rng = np.random.default_rng([seed, 0x1A6D])
    even, odd = (vp % 2 == 0), (vp % 2 == 1)
    tr = balanced(np.flatnonzero(even & (vl <= 30)), y, g, K, rng)
    dec = {'linear': make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
           'mlp': make_pipeline(StandardScaler(), MLPClassifier((64,), early_stopping=True, max_iter=300, random_state=seed))}
    res = dict(tag=a.tag, seed=seed, checkpoint=str(a.checkpoint), K=K, n_train=int(len(tr)), curves={})
    for nm, model in dec.items():
        model.fit(X[tr], y[tr])
        cur = []
        for lo_, hi_ in BINS:
            te = balanced(np.flatnonzero(odd & (vl >= lo_) & (vl <= hi_)), y, g, K, rng)
            if len(te) < 200:
                continue
            acc = float((model.predict(X[te]) == y[te]).mean())
            cur.append([float(vl[te].mean()), (acc - 1 / K) / (1 - 1 / K), int(len(te)), acc])
        res['curves'][nm] = cur
        t_rel, t_abs = jr.half_lives([c[0] for c in cur], [c[1] for c in cur])
        res[f'{nm}_T_rel'], res[f'{nm}_T_abs'] = t_rel, t_abs
    part = json.loads((tab / 'parts_all' / f'{a.tag}_s{seed}_c80000.json').read_text())
    Fc = [c for c in part['F_curve'] if c[0] <= 30.5]
    res['F_curve'] = Fc
    res['F_T_rel'] = lt._fl(part['F_T_rel'])
    from scipy.stats import spearmanr
    for nm in dec:
        common = [(c[1], lt.f_at(Fc, c[0])) for c in res['curves'][nm] if np.isfinite(lt.f_at(Fc, c[0]))]
        res[f'{nm}_spearman_vs_F'] = float(spearmanr([u for u, _ in common], [v for _, v in common])[0]) if len(common) >= 4 else np.nan
    res |= dict(peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__),
                manifest=provenance.manifest(vars(a)))
    with open(fo, 'x') as f:
        json.dump(jr._jsonable(res), f, indent=1, default=str)
    print(json.dumps(jr._jsonable({k: v for k, v in res.items() if k not in ('curves', 'F_curve', 'manifest')})), flush=True)


def stage_summary(a):
    out = Path(a.out)
    fs = out / 'lagdecode_summary.json'
    if fs.exists():
        raise FileExistsError(fs)
    recs = [json.loads(p.read_text()) for p in sorted(out.glob('lagdecode_y3*_s*.json'))]
    rows, n_track, n_out, n_use = [], 0, 0, 0
    for r in recs:
        F = lt._fl(r['F_T_rel'])
        Ts = {nm: lt._fl(r[f'{nm}_T_rel']) for nm in ('linear', 'mlp')}
        best = max(Ts, key=lambda k: Ts[k] if np.isfinite(Ts[k]) or np.isinf(Ts[k]) else -1)
        Td = Ts[best]
        ratio = Td / F if np.isfinite(F) and F > 0 else np.nan
        cls = ('tracks' if np.isfinite(ratio) and 1 / 1.5 <= ratio <= 1.5 else 'decode outlasts use' if ratio > 1.5
               else 'use outlasts decode' if ratio < 1 / 1.5 else 'not computable')
        n_track += cls == 'tracks'; n_out += cls == 'decode outlasts use'; n_use += cls == 'use outlasts decode'
        rows.append(dict(tag=r['tag'], seed=r['seed'], F_T_rel=F, linear_T_rel=Ts['linear'], mlp_T_rel=Ts['mlp'], longer=best,
                         ratio=ratio, cls=cls, linear_spearman=r['linear_spearman_vs_F'], mlp_spearman=r['mlp_spearman_vs_F']))
    n = len(rows)
    verdict = ('decoder tracks F: dissociation withdrawn (lag-mismatch artefact)' if n_track >= 5 else
               'decoding outlasts use' if n_out >= 5 else 'use outlasts decoding' if n_use >= 5 else 'mixed')
    doc = dict(registration=str(out / 'review_checks_registration.json'), n=n, verdict=verdict, rows=rows)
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
    ap.add_argument('--chunk', type=int, default=40)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    dict(network=stage_network, summary=stage_summary)[a.stage](a)


if __name__ == '__main__':
    main()
