#!/usr/bin/env python3
"""Readout-alignment check (exploratory, 22 Nov 2026). interp.py's readout measure is Spearman(load, dO) over output
columns, load_j = |W_out[j] Q|^2 and dO_j = mean over multi-class states of (O[s] - O[twin(s)])_j^2. When most dO_j are
tied (Y3: only the wall columns move), the Spearman value is capped. This script reports, per network JSON:
  ceiling      Spearman(dO, ordinal ranks of dO): the maximum a tie-free load can reach,
  n_cols_dO    columns with dO > 1e-12 * max(dO),
  enrichment   (share of load on those columns) / (share of columns): 1 = chance, higher = readout targets them.
usage: readout_check.py JSON... (each a network output of interp.py; its npz holds Q). Prints one line per file and
writes nothing."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def main(files, arm_e=False):
    from scipy.stats import rankdata, spearmanr
    from project7_retention.analysis.weights import arm_latch
    arm_latch.patch(arm_e)
    from project7_retention.analysis.interp import interp as ip
    from project7_retention.analysis.weights import latch as lt
    cache = {}
    for f in files:
        d = json.load(open(f))
        tag = d['tag']
        if tag not in cache:
            tw, w, latent, lay, exp = ip.world_of(tag)
            L = w.latents[latent]
            label, base = L.label.astype(np.int64), L.base.astype(np.int64)
            perm = lt.class_shift(label, base)
            msk = lt.multi_class(label, base) & (perm != np.arange(len(perm)))
            O = lt.predicted_O(w, lay)
            cache[tag] = ((O[msk] - O[perm[msk]]) ** 2).mean(0)
        dO = cache[tag]
        ck = d['checkpoint'].replace('/Users/manasvenkatasairavulapalli/p7_mac_scratch/interp/ck', '')   # Mac copies
        core, _, _ = ip.load_core(tag, ck)
        Wo = core.outlayer[0].weight.detach().double().numpy()
        Q = np.load(f[:-5] + '.npz')['Q']
        if Q.shape[1] == 0:
            print(Path(f).name, 'kQ 0')
            continue
        load = ((Wo @ Q) ** 2).sum(1)
        on = dO > 1e-12 * dO.max()
        enr = (load[on].sum() / load.sum()) / on.mean()
        print('%-40s rho_s %.3f ceiling %.3f n_cols_dO %d/%d enrichment %.2f kQ %d' % (
            Path(f).parent.parent.name + '/' + Path(f).name, spearmanr(load, dO)[0], spearmanr(dO, rankdata(dO, 'ordinal'))[0], on.sum(), len(on), enr, Q.shape[1]))


if __name__ == '__main__':
    a = sys.argv[1:]
    e = bool(a) and a[0] == '--arm-e'
    main(a[1:] if e else a, e)
