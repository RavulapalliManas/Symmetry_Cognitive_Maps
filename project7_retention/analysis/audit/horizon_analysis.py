#!/usr/bin/env python3
"""Analysis of the prediction-horizon intervention (registration predictions/T_horizon.json).
Per network: rho, the ideal-referenced hold ratio at the world's required median lag, measured with the latch instrument at
the network's own horizon k (oracle k-step predictions, anchors, ideal and required lag all at horizon k).
Primary: the exact world-stratified Jonckheere-Terpstra test of the ordered alternative rho(k=1) < rho(k=5) < rho(k=20):
per world J = sum over group pairs (a < b in k) of #{x_a < x_b} + 0.5 #{x_a = x_b}; its null by every assignment of the
world's values to the three groups (sizes kept); the stratified statistic is the sum over worlds, its null the
convolution of the worlds' nulls; one-sided p = P(J >= observed).
CLI: horizon_analysis.py --rows FILE.json --out FILE.json     (rows: [{world, k, seed, rho}])
"""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np


def jt(groups):
    """groups: list of arrays in the hypothesised increasing order."""
    J = 0.0
    for a, b in itertools.combinations(range(len(groups)), 2):
        for x in groups[a]:
            for y in groups[b]:
                J += (x < y) + 0.5 * (x == y)
    return J


def jt_null(values, sizes):
    """Counter of J over every assignment of `values` to groups of `sizes` (distinct assignments of positions)."""
    n = len(values)
    out = Counter()
    idx = list(range(n))

    def rec(rem, sizes_left, chosen):
        if not sizes_left:
            out[jt([np.array([values[i] for i in g]) for g in chosen])] += 1
            return
        for comb in itertools.combinations(rem, sizes_left[0]):
            rec([i for i in rem if i not in comb], sizes_left[1:], chosen + [comb])
    rec(idx, list(sizes), [])
    return out


def stratified(rows, ks=(1, 5, 20)):
    worlds = sorted({r['world'] for r in rows})
    obs, dist = 0.0, Counter({0.0: 1})
    per_world = {}
    for w in worlds:
        g = [np.array([r['rho'] for r in rows if r['world'] == w and r['k'] == k], float) for k in ks]
        if min(len(x) for x in g) == 0:
            per_world[w] = dict(note='a group is empty')
            continue
        j = jt(g)
        null = jt_null(np.concatenate(g).tolist(), [len(x) for x in g])
        tot = sum(null.values())
        per_world[w] = dict(J=j, p_one_sided=sum(c for v, c in null.items() if v >= j - 1e-9) / tot,
                            means={str(k): float(x.mean()) for k, x in zip(ks, g)}, n=[len(x) for x in g])
        obs += j
        new = Counter()
        for v1, c1 in dist.items():
            for v2, c2 in null.items():
                new[v1 + v2] += c1 * c2 / tot
        dist = new
    p = sum(c for v, c in dist.items() if v >= obs - 1e-9)
    ordered = all('means' in d and d['means']['1'] < d['means']['5'] < d['means']['20'] for d in per_world.values())
    return dict(J=obs, p_one_sided=float(p), per_world=per_world, ordering_in_every_world=bool(ordered),
                outcome=('value account supported: rho rises with the horizon (stratified JT p < 0.05 and the ordering '
                         'k=1 < k=5 < k=20 in every world mean)' if p < 0.05 and ordered else
                         'value account not supported: no monotone rise of rho with the horizon'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    res = stratified(json.load(open(a.rows)))
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
