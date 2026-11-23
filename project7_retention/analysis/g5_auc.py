#!/usr/bin/env python3
"""G5 (predictions/G5.json): which place pairs a network places close, scored by ROC AUC.

Registered measure (G5.json, primary_measure): per network, the area under the ROC curve of -d_5 for the
network's closest 1% of place pairs, minus the same with -geodesic distance. Frozen details are in
predictions/G5_analysis_v1.json (pair set, tie rule, 1% rule, unit, interval). This file reuses the v3 world
caches and the network collection of geometry_g3.py (unchanged); it adds only the AUC and the summary.

Definitions (a "place" is a Markov state of the world, as in geometry_g3.py):
  pairs      every pair of states with at least MIN_VISITS visits and a finite value of every distance used.
  network    Euclidean distance between per-state mean hidden states (pdist), as G3 and figure 5.
  positives  the pairs whose network distance is at most the k-th smallest, k = ceil(FRAC * n_pairs). Pairs tied
             with the k-th value are positives too, so the set can exceed k. Every other pair is a negative.
  AUC(-d)    the probability that a random positive has a smaller d than a random negative, ties counted 0.5
             (Mann-Whitney U with average ranks). 0.5 is chance. NaN when there is no negative.
  measures   pred_k5 (d_5), geodesic (registered pair); predv_k0 (current-view similarity, labelled extra).
  diagnostic pos_same_cell_frac: share of positives whose geodesic distance is 0 (same cell, other heading).

Peak memory: one network at a time. N states give N (N - 1) / 2 pairs; for the G5 worlds N <= 1,032, so about
532,000 pairs x 8 bytes x about 12 arrays = 51 MB, plus the hidden-state sums N x 500 x 8 = 4 MB and the
network and torch about 0.6 GB (the G3 lane peaked at 0.90 GB with N up to 1,296).

usage:
  g5_auc.py score   --runs GLOB --predictions project7_retention/predictions/G5.json --seeds 20-24 [--step 0]
                    --expect 105 --out DIR       (DIR/worlds/ from `geometry_g3.py fig5_worlds` with the same predictions)
  g5_auc.py summary --trained DIR --step0 DIR --out FILE
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata, t as t_dist

FRAC = 0.01
KEYS = ('pred_k5', 'geodesic', 'predv_k0')
FAMILIES = {'g5_irregular': 'irregular', 'g5_tree': 'tree', 'g5_loops': 'loops'}


# ------------------------------------------------------------------ measure
def closest_mask(dn: np.ndarray, frac: float = FRAC) -> np.ndarray:
    """Positives: pairs with network distance <= the k-th smallest, k = ceil(frac * n). Ties are included."""
    n = len(dn)
    k = int(math.ceil(frac * n))
    thr = np.partition(dn, k - 1)[k - 1]
    return dn <= thr


def auc_neg_distance(pos: np.ndarray, d: np.ndarray) -> float:
    """ROC AUC of the score -d for the labels pos (True = positive); ties count 0.5."""
    npos = int(pos.sum())
    nneg = len(pos) - npos
    if npos == 0 or nneg == 0:
        return float('nan')
    r = rankdata(-d)                                      # average ranks; larger score = larger rank
    return float((r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def score_codes(M: np.ndarray, dist: dict, frac: float = FRAC, keys=KEYS, dn=None) -> dict:
    """AUCs for one network. M: (n_states, units) per-state mean hidden states; dist: condensed oracle distances
    over the same states in pdist order (one array per key). dn: the network's condensed distances, when given
    (known-answer tests); otherwise pdist(M)."""
    dn = pdist(M) if dn is None else np.asarray(dn, float)
    ok = np.isfinite(dn)
    for k in keys:
        ok &= np.isfinite(dist[k])
    pos = closest_mask(dn[ok], frac)
    out = dict(n_states=int(len(M)), n_pairs=int(ok.sum()), n_pos=int(pos.sum()))
    for k in keys:
        out[f'auc_{k}'] = auc_neg_distance(pos, dist[k][ok])
    out['pos_same_cell_frac'] = float(np.mean(dist['geodesic'][ok][pos] == 0))
    return out


# ------------------------------------------------------------------ summary
def _t(v) -> dict:
    v = np.asarray(v, float)
    n, m = len(v), float(np.mean(v))
    half = float(t_dist.ppf(0.975, n - 1) * np.std(v, ddof=1) / np.sqrt(n)) if n > 1 else float('nan')
    return dict(n=int(n), mean=m, lo=m - half, hi=m + half)


def quantities(p: dict) -> dict:
    """The reported quantities of one network part."""
    d5, geo, vw = p['auc_pred_k5'], p['auc_geodesic'], p['auc_predv_k0']
    return {'auc_d5': d5, 'auc_geodesic': geo, 'diff_d5_minus_geodesic': d5 - geo,
            'auc_view': vw, 'diff_view_minus_geodesic': vw - geo, 'diff_d5_minus_view': d5 - vw,
            'pos_same_cell_frac': p['pos_same_cell_frac']}


def family_of(tag: str) -> str:
    for pre, name in FAMILIES.items():
        if tag.startswith(pre):
            return name
    return 'other'


def summarize(trained: list, step0: list) -> dict:
    """Per layout (tag; seeds are the replicates), over layouts (21 layout means, t-interval) and by family, for the
    trained parts, the step-0 parts and their seed-matched difference."""
    def table(rows):
        t = {}
        for p in rows:
            t.setdefault(p['tag'], {})[p['seed']] = quantities(p)
        return t
    tt, ss = table(trained), table(step0)
    out = {'registered': ['auc_d5', 'auc_geodesic', 'diff_d5_minus_geodesic'],
           'labelled_extra_not_registered': ['auc_view', 'diff_view_minus_geodesic', 'diff_d5_minus_view'],
           'diagnostic': ['pos_same_cell_frac']}
    qn = list(quantities(trained[0]))
    for name, tab in (('trained', tt), ('step0', ss),
                      ('trained_minus_step0', {g: {s: {q: tt[g][s][q] - ss[g][s][q] for q in qn}
                                                    for s in sorted(set(tt[g]) & set(ss.get(g, {})))}
                                               for g in tt if g in ss})):
        per_layout = {g: {q: _t([v[q] for v in seeds.values()]) for q in qn} for g, seeds in sorted(tab.items())}
        over = {q: _t([per_layout[g][q]['mean'] for g in per_layout]) for q in qn}
        fam = {}
        for f in sorted({family_of(g) for g in per_layout}):
            gs = [g for g in per_layout if family_of(g) == f]
            fam[f] = {q: _t([per_layout[g][q]['mean'] for g in gs]) for q in qn}
        npos = {q: int(sum(per_layout[g][q]['mean'] > 0 for g in per_layout)) for q in qn if q.startswith('diff')}
        out[name] = dict(n_layouts=len(per_layout), per_layout=per_layout, over_layouts=over, by_family=fam,
                         layouts_with_positive_mean=npos)
    return out


# ------------------------------------------------------------------ jobs
def job_score(a):
    import resource
    from project7_retention.analysis import geometry_g3 as g3
    from project7_retention.training import bridge
    import torch
    torch.set_num_threads(4)
    out = Path(a.out).expanduser()
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    hb = g3._beat(out / 'heartbeat_g5_score.txt')
    runs = g3.match_runs(a.runs, a.predictions, g3._parse_seeds(a.seeds), a.step)
    if not runs:
        raise SystemExit('no network matches the prediction entries and seeds')
    if a.expect and len(runs) != a.expect:
        raise SystemExit(f'{len(runs)} networks matched, {a.expect} expected: nothing scored')
    (out / 'runs.json').write_text(json.dumps([str(r) for r, _, _ in runs], indent=0))
    cache = {}
    for i, (rd, cfg, (exp, tag, doc)) in enumerate(runs):
        nid = f"{exp}__{cfg['world']}__seed{cfg['seed']}__{cfg.get('n_steps')}__step{a.step}"
        dest = out / 'parts' / f'{nid}.json'
        if dest.exists():
            continue
        hb.beat(f'net {i + 1} of {len(runs)} {nid}', force=True)
        if cfg['spec_hash'] not in cache:
            cache.clear()
            w = bridge.world_from_entry(doc)
            wc = out / 'worlds' / f"{cfg['spec_hash']}.npz"
            if not wc.exists():
                raise SystemExit(f'{wc} missing: run geometry_g3.py fig5_worlds first')
            idx, d, _ = g3.load_world_cache(wc, cfg['spec_hash'])
            cache[cfg['spec_hash']] = (w, idx, d)
        w, idx, d = cache[cfg['spec_hash']]
        sums, counts, info = g3.collect_trained(rd, w, g3.n_paths_for(w), step=a.step, beat=lambda m: hb.beat(f'{nid} {m}'))
        ok = counts[idx] >= g3.MIN_VISITS
        keep = idx[ok]
        from scipy.spatial.distance import squareform
        dk = {k: (squareform(squareform(d[k], checks=False)[np.ix_(ok, ok)], checks=False) if not ok.all() else d[k]) for k in KEYS}
        res = score_codes(sums[keep] / counts[keep, None], dk)
        row = dict(id=nid, experiment=exp, tag=tag, world=cfg['world'], seed=int(cfg['seed']), step=str(a.step), run=str(rd),
                   spec_hash=cfg['spec_hash'], N=int(w.N), subset_states=int(len(idx)), frac=FRAC, **res, **info,
                   maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
        dest.open('x').write(json.dumps(row, default=g3._json))
        del sums, counts
    hb.beat('done', force=True)
    (out / 'DONE_g5_score').write_text('done\n')


def job_summary(a):
    ld = lambda d: [json.loads(p.read_text()) for p in sorted((Path(d).expanduser() / 'parts').glob('*.json'))]  # noqa: E731
    res = summarize(ld(a.trained), ld(a.step0))
    res['script_sha256'] = __import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest()
    Path(a.out).expanduser().open('x').write(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('job', choices=('score', 'summary'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs')
    ap.add_argument('--predictions', nargs='+', default=[])
    ap.add_argument('--seeds', default='20-24')
    ap.add_argument('--step', default='final')
    ap.add_argument('--expect', type=int, default=0, help='score only if exactly this many networks match')
    ap.add_argument('--trained')
    ap.add_argument('--step0')
    a = ap.parse_args(argv)
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    dict(score=job_score, summary=job_summary)[a.job](a)


if __name__ == '__main__':
    main()
