#!/usr/bin/env python3
"""POST HOC check of F4 (written 24 Nov 2026 after f4_contrasts.csv was seen; not in frozen.json). Question: does the predicted
arm's place-coding advantage exceed a copy of the current reading? Horizon 0 of the loss is the current reading, so a predicted
sense can sit in h as a copy without any memory of it.
Measure: nearest-centroid cell decoding from h (final networks, full inputs, the paths and halves of unimodal.py), fitted and
tested separately inside each symbol of the sense's current reading, so both arms' decoders have the current reading. acc_cond =
accuracy over all test steps; acc_none = accuracy on the steps whose symbol is the last one ('none'); acc = without conditioning.
A symbol with fewer than MIN_TRAIN training steps uses the decoder fitted on every symbol. Compared: predicted minus input-only
per seed, as F4. Known answer (checked in test_features_posthoc.py): a code that is position-aliased plus a copy of the reading
gains nothing over the aliased code with the reading given; a code with the true position gains."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.features import common as C, score as S, unimodal as U  # noqa: E402

MIN_TRAIN = 500


def conditional_accuracy(H, cell, sym, half, K):
    from project7_retention.analysis.symmetry_part1 import centroid_decoder
    pred_all = centroid_decoder(H[half], cell[half], H[~half], K)
    te_sym, te_cell = sym[~half], cell[~half]
    pred = pred_all.copy()
    for s in np.unique(sym):
        tr = half & (sym == s)
        m = te_sym == s
        if tr.sum() >= MIN_TRAIN and m.any():
            pred[m] = centroid_decoder(H[tr], cell[tr], H[~half][m], K)
    last = te_sym == sym.max()
    return dict(acc=float(np.mean(pred_all == te_cell)), acc_cond=float(np.mean(pred == te_cell)), acc_none=float(np.mean(pred[last] == te_cell[last])),
                frac_none=float(last.mean()))


def network(rd, exp, sense):
    core, cfg = C.load(rd, 'final')
    n, T = U.N_PATHS.get(exp, U.N_PATHS['default'])
    I = C.Inputs(cfg, C.world_of(cfg), n, T)
    Hs, sy = [], []
    for lo, b in I.batches():
        x, a = I.encode(lo, b)
        Hs.append(C.forward(core, x[:, :I.T], a, b)[:, :I.read:U.STRIDE].numpy())
        sy.append(x[:, :I.read:U.STRIDE, I.slices[sense]].argmax(-1))
    H = np.concatenate(Hs)
    cell = np.asarray(I.w.latents['position'].label)[I.st[:, :I.read:U.STRIDE]].ravel()
    half = np.repeat(np.arange(n) % 2 == 0, H.shape[1])
    return conditional_accuracy(H.reshape(-1, H.shape[-1]), cell, np.concatenate(sy).ravel(), half, I.w.latents['position'].K)


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser()
    ap.parse_args(argv)
    torch.set_num_threads(4)
    idx = {(r['exp'], r['arm'], r['tag'], r['seed']): r for r in json.loads((C.OUT / 'rows_f2.json').read_text())}
    rows = []
    for name, (exp, ap_, tp, ai, ti, sense) in S.CONTRASTS.items():
        seeds = sorted({k[3] for k in idx if k[:3] == (exp, ap_, tp)} & {k[3] for k in idx if k[:3] == (exp, ai, ti)})
        for s in seeds:
            for arm, key in (('predicted', (exp, ap_, tp, s)), ('input', (exp, ai, ti, s))):
                rows.append(dict(contrast=name, arm=arm, seed=s, sense=sense) | network(idx[key]['dir'], exp, sense))
        print(C.utc(), name, len(seeds), round(C.rss_mb()), 'MB', flush=True)
    S.write(C.OUT / 'f4_posthoc_reading_networks.csv', rows)
    out = []
    for name in S.CONTRASTS:
        for lab, lo in (('primary_seeds_ge22', S.SEED0), ('all_seeds', 0)):
            for m in ('acc', 'acc_cond', 'acc_none'):
                P = {r['seed']: r[m] for r in rows if r['contrast'] == name and r['arm'] == 'predicted' and r['seed'] >= lo}
                Q = {r['seed']: r[m] for r in rows if r['contrast'] == name and r['arm'] == 'input' and r['seed'] >= lo}
                ss = sorted(P)
                t = C.paired_test([P[s] - Q[s] for s in ss])
                out.append(dict(contrast=name, seeds=lab, metric=m, n=len(ss), predicted_mean=float(np.mean([P[s] for s in ss])), input_mean=float(np.mean([Q[s] for s in ss])),
                                diff=t['mean'], lo=t['lo'], hi=t['hi'], p_t=t['p_t'], p_flip=t['p_flip'], n_pos=t['n_pos'], mde_80=t['mde']))
    S.write(C.OUT / 'f4_posthoc_reading.csv', out)


if __name__ == '__main__':
    main()
