#!/usr/bin/env python3
"""Task 6 of the cross-figure audit: each figure's registered per-network measure on real held-out states with
three codes: the trained network's code (reference), the same code with its rows shuffled across samples (no
state information: the measure must report no effect), and a planted code built from the ground-truth latent
with a known answer. The planted and shuffled codes replace the hidden state after collection; the network
forward pass is not part of the test (it is covered by test_collect_* in the existing test files).

Figures and registered functions (one network, seed 20, or seed 0 for the twins):
  fig1 Y1  symmetry_part1.measure_fold + merge_indices + the Y1 rule (registered_y1's test), world
           Y1_hexC2_harmonic3. Planted: (a) full-position code (forbidden 0, rule passes); (b) arena-orbit code,
           every rotation twin merged (forbidden near 1, rule fails).
  fig1 Y2  symmetry_part1.measure_partners + y2_pass('equivariant'), world Y2_mirror_const. Planted:
           reflection-equivariant code h = U a(group) + sign(twin) V b(group) (pass; eigenvalues near -1).
  fig4 Y3  senses_retention.collect + score_network (q), world y3_wall_n1_r1, 1,000 paths. Planted: the label
           carried on a fraction p = 0.5 of scored states (else a uniform random label): expected
           R = p + (1 - p) / K, q = (R - c) / (B - c) with the measured B and c.
  fig5 G   geometry_g3.g3_from_codes on the fig5 world cache of g4_rooms_x1 (written by the step-0 fig5 run in
           this audit folder). Planted: classical MDS of pred_k5 (partial > 0, view control > 0) and of
           predv_k0 (view control < 0).
  fig6 A2  figure6.a2_network_rates + a2_measures (repetition, rule v2), world compartments_full, seed 0.
           Planted rates: identical aligned maps in every compartment (repetition near 1) and independent maps
           (near 0); shuffled: real rates with cells permuted.
  fig2 M5  not run here: the causal pipeline's known answers are the synthetic tests in
           tests/project7_retention/test_causal_geometry.py (planted direction, used and unused codes).

Peak memory: the senses collect at 1,000 paths with one network (measured 1.6-1.8 GB for 5 networks in
cohortA_fig4.json); every other part under 0.6 GB. Run under guarded_run.sh (1,900 MB cap).

CLI: planted_null.py --root RESULTS --fig5-cache DIR --out FILE.json  (refuses to overwrite)
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc

RNG = 20261121


def manifest_run(root: Path, exp, world, seed):
    for r in csv.DictReader(open(root / 'audit_20261121' / 'manifest' / 'manifest.csv')):
        if r['experiment'] == exp and r['world'] == world and int(r['seed']) == seed:
            return Path(r['run'])
    raise SystemExit(f'{exp} {world} {seed} not in the manifest')


def random_code(labels, n_units=500, noise=0.5, rng=None):
    """One random vector per label value plus isotropic noise per sample."""
    rng = rng or np.random.default_rng(RNG)
    lab = np.asarray(labels).ravel()
    V = rng.standard_normal((int(lab.max()) + 1, n_units))
    return (V[lab] + noise * rng.standard_normal((len(lab), n_units))).astype(np.float32)


def shuffled(H, rng=None):
    rng = rng or np.random.default_rng(RNG)
    X = H.reshape(-1, H.shape[-1])
    return X[rng.permutation(len(X))].reshape(H.shape)


def fig1_y1(root: Path) -> dict:
    from project7_retention.analysis import symmetry_part1 as sp
    from project7_retention.training import bridge
    world_tag = 'Y1_hexC2_harmonic3'
    run = manifest_run(root, 'Y1', world_tag, 20)
    doc = json.load(open('project7_retention/predictions/Y1.json'))['entries'][world_tag]['document']
    w = bridge.world_from_entry(doc)
    col = sp.collect(run, w, 200)
    st, H = col['states'], col['hidden']
    pos = w.latents['position'].label[st]
    from theory.symmetry import harmonic as hm
    gr = hm.groups(w)
    perms = {k: sp.cell_perm(w, k) for k in gr['arena']}
    orbit = np.min(np.stack([p for p in perms.values()]), 0)           # orbit label: smallest cell index in the orbit
    codes = dict(trained=H, shuffled=shuffled(H),
                 planted_position=random_code(pos).reshape(*pos.shape, -1),
                 planted_orbit=random_code(orbit[pos]).reshape(*pos.shape, -1))
    out = {}
    for name, X in codes.items():
        r = sp.measure_fold(w, st, X)
        row = dict(fold=r['fold'], groups=r['groups'])
        mi = sp.merge_indices(row)
        q = len(r['groups']['quotient'])
        rule = r['off_quotient'] <= 0.1 and (r['F_q'] >= 0.5 if q > 1 else True)
        out[name] = dict(mi, off_quotient=r['off_quotient'], F_q=r['F_q'], rule_pass=bool(rule))
    out['expected'] = dict(planted_position='forbidden 0, rule passes', planted_orbit='forbidden near 1, rule fails',
                           shuffled='no position information: rule fails')
    return dict(world=world_tag, run=str(run), **out)


def fig1_y2(root: Path) -> dict:
    from project7_retention.analysis import symmetry_part1 as sp
    from project7_retention.training import bridge
    world_tag = 'Y2_mirror_const'
    run = manifest_run(root, 'Y2', world_tag, 20)
    doc = json.load(open('project7_retention/predictions/Y2.json'))['entries'][world_tag]['document']
    w = bridge.world_from_entry(doc)
    col = sp.collect(run, w, 200)
    st, H = col['states'], col['hidden']
    L = w.latents['mirror']
    rng = np.random.default_rng(RNG)
    basis = np.linalg.qr(rng.standard_normal((500, 500)))[0]
    U, V = basis[:, :40], basis[:, 40:80]
    a = rng.standard_normal((int(L.base.max()) + 1, 40))
    b = rng.standard_normal((int(L.base.max()) + 1, 40))
    sign = np.where(L.label == 0, 1.0, -1.0)
    code = a[L.base] @ U.T + sign[:, None] * (b[L.base] @ V.T)               # per state
    planted = (code[st] + 0.3 * rng.standard_normal((*st.shape, 500))).astype(np.float32)
    out = {}
    for name, X in dict(trained=H, shuffled=shuffled(H), planted_equivariant=planted).items():
        pm = sp.measure_partners(w, st, X)['mirror']
        out[name] = dict(r2=pm['r2'], r2_identity=pm['r2_identity'], r2_random=pm['r2_random'],
                         n_near_minus1=pm['n_near_minus1'], rule_pass=bool(sp.y2_pass('equivariant', pm)))
    out['expected'] = dict(planted_equivariant='rule passes, eigenvalues near -1', shuffled='rule fails')
    return dict(world=world_tag, run=str(run), **out)


def fig4_y3(root: Path) -> dict:
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.analysis.symmetry_part1 import load_network
    tag = 'y3_wall_n1_r1'
    run = manifest_run(root, 'Y3', tag, 20)
    tw, w, latent, _ = sr.world_of('Y3', tag)
    core, _ = load_network(run, 'final')
    arr, H = sr.collect(tw, w, latent, 'Y3', {20: core})
    H = H[20]
    K = sr.K_CLASSES['Y3']
    rng = np.random.default_rng(RNG)
    p = 0.5
    lab = arr['label'].copy()
    keep_true = rng.random(len(lab)) < p
    noisy = np.where(keep_true, lab, rng.integers(0, K, len(lab)))
    planted = random_code(noisy, noise=0.3, rng=rng)
    out = {}
    for name, X in dict(trained=H, shuffled=H[rng.permutation(len(H))], planted_p05=planted).items():
        out[name] = sr.score_network(arr, X, 20, K=K)['at_scored']
    pl = out['planted_p05']
    R_exp = p + (1 - p) / K
    out['expected'] = dict(planted_R=R_exp, planted_q=(R_exp - pl['c']) / (pl['B'] - pl['c']) if pl.get('B') == pl.get('B') else None,
                           shuffled='q near 0')
    return dict(world=tag, run=str(run), n_states=int(len(lab)), **out)


def fig5_g(root: Path, cache_dir: Path) -> dict:
    from project7_retention.analysis import geometry_g3 as g3
    from project7_retention.training import bridge
    from scipy.spatial.distance import squareform
    tag = 'g4_rooms_x1'
    run = manifest_run(root, 'G4', tag, 20)
    doc = json.load(open('project7_retention/predictions/G4.json'))['entries'][tag]['document']
    w = bridge.world_from_entry(doc)
    idx, d, coll = g3.load_world_cache(cache_dir / 'worlds' / f"{doc['spec_hash']}.npz", doc['spec_hash'])
    sums, counts, info = g3.collect_trained(run, w, g3.n_paths_for(w))
    ok = counts[idx] >= g3.MIN_VISITS
    if not ok.all():
        raise SystemExit('a cached state has too few visits; this harness needs every state')
    M = sums[idx] / counts[idx, None]

    def mds(D, dim=50):
        D2 = squareform(D) ** 2
        n = len(D2)
        J = np.eye(n) - 1 / n
        B = -0.5 * J @ D2 @ J
        ev, vec = np.linalg.eigh(B)
        o = np.argsort(ev)[::-1][:dim]
        return vec[:, o] * np.sqrt(np.clip(ev[o], 0, None))
    rng = np.random.default_rng(RNG)
    out = {}
    for name, X in dict(trained=M, shuffled=M[rng.permutation(len(M))], planted_pred_k5=mds(d['pred_k5']),
                        planted_view=mds(d['predv_k0'])).items():
        r = g3.g3_from_codes(X, d)
        out[name] = dict(partial=r['partial']['pred_k5|view,euclid,geodesic,sr'], view_control=r['view_control'])
    out['expected'] = dict(planted_pred_k5='partial > 0, view control > 0', planted_view='view control < 0',
                           shuffled='partial near 0, view control near 0')
    return dict(world=tag, run=str(run), states=int(len(idx)), **out)


def fig6_a2(root: Path) -> dict:
    from project7_retention.analysis import figure6 as f6
    from project7_retention.analysis import twins
    from project7_retention.analysis.symmetry_part1 import load_network
    from project7_retention.training import bridge
    tag = 'compartments_full'
    run = manifest_run(root, 'A2', tag, 0)
    doc = json.load(open('project7_retention/predictions/A2.json'))['entries'][tag]['document']
    w = bridge.world_from_entry(doc)
    core, cfg = load_network(run, 'final')
    st, ac = f6.held_out_paths(w, cfg.get('policy', 'random_walk'))
    rate, cnt, signed = f6.a2_network_rates(w, f6.hidden_batches(core, w, st, ac))
    bins = twins.aligned_bins(w, 'compartment')
    rng = np.random.default_rng(RNG)
    U = rate.shape[1]
    F = np.exp(rng.standard_normal((bins.shape[1], U)))
    same = np.zeros_like(rate)
    diff = np.zeros_like(rate)
    for k in range(bins.shape[0]):
        same[bins[k]] = F
        diff[bins[k]] = np.exp(rng.standard_normal((bins.shape[1], U)))
    out = {}
    for name, R in dict(trained=rate, shuffled=rate[rng.permutation(len(rate))], planted_same=same,
                        planted_independent=diff).items():
        m = f6.a2_measures(w, 'compartment', R, {})
        out[name] = dict(repetition=m['repetition'], n_units=m['n_units'])
    out['expected'] = dict(planted_same='repetition near 1', planted_independent='repetition near 0',
                           shuffled='repetition near 0')
    return dict(world=tag, run=str(run), **out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--fig5-cache', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only', nargs='*', default=None)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    parts = dict(fig1_y1=lambda: fig1_y1(a.root), fig1_y2=lambda: fig1_y2(a.root), fig6_a2=lambda: fig6_a2(a.root),
                 fig5_g=lambda: fig5_g(a.root, a.fig5_cache), fig4_y3=lambda: fig4_y3(a.root))
    res = {}
    for k, f in parts.items():
        if a.only and k not in a.only:
            continue
        try:
            res[k] = f()
        except Exception as e:                           # recorded, not swallowed: the report lists it as a failure
            res[k] = dict(error=f'{type(e).__name__}: {e}')
        res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, default=float)[:4000])


if __name__ == '__main__':
    main()
