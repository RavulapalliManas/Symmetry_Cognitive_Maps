#!/usr/bin/env python3
"""Amendment 1 to the split-time registration (predictions/T_timing_fig456_amendment1.json): input-feature
predictors, nested likelihood-ratio tests in both orders, the held-out family test and the use outcome.
timing.py (hashed in T_timing_fig456.json) is not changed; this module imports it.

Input predictors (stage `inputs`, before the amendment freeze; step-0 inputs only, no network):
  Per world of figures 4 and 6, held-out paths as timing.PATHS, the training policy of the world's networks
  (config.json of its first registered network), encoded as the network receives them (input_audit's encoding).
  Per input column (observation and action columns of the layout): total variance and the cross-fitted cue energy
  of the world's distinction latent (input_audit.column_stats: residual class means of the column, class mean minus
  the mean over the twins of the same look-alike group, energy per class, even and odd paths cross-fitted).
  cue channel: the column with the largest cue energy. E_total: its total variance. E_dist: its cue energy.
  Scales: log10 E_total; log10 max(E_dist, E_FLOOR), E_FLOOR = 1e-3 (the Y3 input audit put the estimate's noise
  at about 5e-4 on a cue-free column).
Tests (stage `test`, after both registration files are frozen; needs timing.py split output):
  vif6       VIFs of value, delay, bound, G0, E_total, E_dist over the worlds of the pooled test
  nested     pooled Cox (timing.stage_test's data and clock): LR tests of the blocks added in the order
             (bound, G0) -> (E_total, E_dist) -> (value, delay) and in the reverse order; the first block of each
             order is tested against the null model (partial log likelihood at zero coefficients)
  heldout    for each nested model (blocks 1, 1+2, 1+2+3 of the forward order): Cox fitted on the networks of one
             family (figure 4 or 6), predictors standardised with the training family's means and SDs; the
             linear predictor of each held-out world (world-mean G0) gives its predicted hazard; the statistic is
             Kendall tau-b between the predicted order (higher hazard earlier) and the observed world-median order
             (censored worlds tied last); pass: tau > 0 and one-sided permutation p < 0.05 (20,000 permutations of
             the held-out worlds). Both directions. Holm over the 6 tests reported beside the raw p.
  use        causal_geometry applies only to worlds whose spec hash equals rooms_translation's: in figures 4-6 that is
             g4_rooms_x1 (figure 5) alone; every figure 4 and 6 world is "not applicable". For the 5 g4_rooms_x1
             networks: causal_geometry.py network on the final checkpoint with the registered oracle anchors
             (causal_rooms_20261120), then aggregate (D_sidek = ablation cost of the side subspace minus the mean
             of random subspaces, value anchors, lags 1-30); the side distinction's class by timing.classify on the
             repchange.py rows of the side latent (200 x 200 paths). If causal_geometry's config check rejects the
             networks, the outcome is "not applicable" with the rejection message. Descriptive (n = 5).
Peak memory: inputs at 400 x 201 x (155 + 5) x 4 bytes per world (under 0.2 GB); tests read CSV and JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc
from project7_retention.analysis.audit import timing as tm

E_FLOOR = 1e-3
BLOCKS = dict(base=['bound', 'G0'], inputs=['E_total', 'E_dist'], economics=['value', 'delay'])
FORWARD = ['base', 'inputs', 'economics']
REG = tm.PRED / 'T_timing_fig456.json'
AMEND = tm.PRED / 'T_timing_fig456_amendment1.json'


# ================================================================ input predictors (before the freeze)
def encode_columns(world, st, ac):
    """name -> (n, T + 1 or T, width) float64 array of every input column, encoded as the network receives it."""
    from project7_retention.training import bridge
    lay = bridge.layout(world)
    cols = {c.name: [] for c in lay.obs}
    acts = []
    for b, lo in enumerate(range(0, len(st), 50)):
        enc = bridge.encode(world, lay, st[lo:lo + 50], ac[lo:lo + 50], bridge.HELDOUT_STREAM, b)
        j = 0
        for c in lay.obs:
            if c.kind == 'u8':
                cols[c.name].append(enc['u8'].astype(np.float32) * np.float32(1 / 255))
            else:
                cols[c.name].append(enc['extra'][..., j:j + c.width])
                j += c.width
        acts.append(enc['act'])
    out = {k: np.concatenate(v) for k, v in cols.items()}
    A = np.concatenate(acts)
    j = 0
    for c in lay.act:
        out['act:' + c.name] = A[..., j:j + c.width]
        j += c.width
    return out, lay


def world_inputs(exp, world_tag, run: Path) -> dict:
    from project7_retention.analysis.audit.input_audit import column_stats
    cfg = json.load(open(run / 'config.json'))
    world = rc.world_for(exp, cfg, Path('.'))
    n_paths, T = tm.paths_for(exp)
    st, ac = rc.run_paths(world, cfg.get('policy', 'random_walk'), n_paths, T)
    cols, lay = encode_columns(world, st, ac)
    Tl = min(v.shape[1] for v in cols.values())
    lat = rc.EXP_LATENTS[exp][0]
    cls_state, g, nc = rc.latent_arrays(world, lat, st[:, :Tl])
    cls = cls_state.ravel()
    path = np.repeat(np.arange(len(st)), Tl)
    per = {}
    for name, X in cols.items():
        Xf = X[:, :Tl].reshape(-1, X.shape[-1]).astype(np.float64)
        if Xf.var(0).sum() == 0:
            per[name] = dict(total_var=0.0, cue_energy=0.0, width=int(X.shape[-1]))
            continue
        s = column_stats(Xf, cls, g, path, nc)
        per[name] = dict(total_var=s['total_var'], cue_energy=s.get('cue_energy', float('nan')),
                         cue_dim=s.get('cue_dim', float('nan')), width=int(X.shape[-1]))
    finite = {k: v for k, v in per.items() if v['cue_energy'] == v['cue_energy']}
    best = max(finite, key=lambda k: finite[k]['cue_energy']) if finite else None
    return dict(experiment=exp, world=world_tag, latent=lat, policy=cfg.get('policy', 'random_walk'),
                n_paths=n_paths, T=T, cue_channel=best,
                E_total=per[best]['total_var'] if best else float('nan'),
                E_dist=per[best]['cue_energy'] if best else float('nan'), columns=per)


def stage_inputs(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = [r for r in csv.DictReader(open(a.manifest)) if r['figure'] in ('fig4', 'fig6') and r['complete'] == 'True'
            and r.get('registered_seed') == 'True']
    first = {}
    for r in sorted(rows, key=lambda r: int(r['seed'])):
        first.setdefault((r['experiment'], r['world']), Path(r['run']))
    res = []
    for (exp, w), run in sorted(first.items()):
        res.append(world_inputs(exp, w, run))
        print(w, res[-1]['cue_channel'], res[-1]['E_total'], res[-1]['E_dist'], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'x') as f:
        json.dump(dict(worlds=res, E_FLOOR=E_FLOOR,
                       peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20), f, indent=1, default=float)


def input_scales(inp: dict) -> dict:
    return dict(E_total=math.log10(inp['E_total']) if inp['E_total'] > 0 else float('nan'),
                E_dist=math.log10(max(inp['E_dist'], E_FLOOR)))


def world_table(inputs_file: Path, prefreeze_file: Path) -> dict:
    """world -> scaled predictors (value, delay, bound, G0 world mean, E_total, E_dist) where defined."""
    P = tm.predictors()
    I = {x['world']: x for x in json.load(open(inputs_file))['worlds']}
    G = {x['world']: x for x in json.load(open(prefreeze_file))['worlds']}
    out = {}
    for w, inp in I.items():
        p = P[w]
        row = dict(figure=p['figure'], all_defined=p['all_defined'], **input_scales(inp))
        for k in ('value', 'delay', 'bound'):
            row[k] = tm.scale(k, p[k]) if p[k] is not None and not (k == 'value' and p['value_zero']) else float('nan')
        row['G0'] = tm.scale('G0', G[w]['G0_mean']) if w in G else float('nan')
        out[w] = row
    return out


def stage_vif6(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    T = world_table(a.inputs, a.prefreeze)
    keys = ['value', 'delay', 'bound', 'G0', 'E_total', 'E_dist']
    res = {}
    for name, figs in (('fig4', ['fig4']), ('fig6', ['fig6']), ('pooled_fig4_fig6', ['fig4', 'fig6'])):
        ws = [w for w, r in T.items() if r['figure'] in figs and r['all_defined'] and all(r[k] == r[k] for k in keys)]
        X = np.array([[T[w][k] for k in keys] for w in ws])
        if len(ws) < 8:
            res[name] = dict(n_worlds=len(ws), note='too few worlds')
            continue
        v = tm.vifs((X - X.mean(0)) / X.std(0))
        res[name] = dict(n_worlds=len(ws), order=keys, vif=v, any_above_5=bool(max(v) > 5),
                         corr=np.corrcoef(X.T).round(3).tolist())
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res)[:2000])


# ================================================================ tests (after both freezes)
def network_data(split_rows, T):
    """Pooled-test networks (figures 4 and 6, acquired or never, every predictor of the six defined): durations on
    timing.stage_test's clock, events, scaled network-level predictors (network G0)."""
    data = []
    for r in split_rows:
        w = T.get(r['world'])
        if r['figure'] not in ('fig4', 'fig6') or r['cls'] not in ('acquired', 'never') or w is None or not w['all_defined']:
            continue
        g0 = float(r['G0'])
        x = dict(w, G0=tm.scale('G0', g0))
        if not all(x[k] == x[k] for k in ('value', 'delay', 'bound', 'G0', 'E_total', 'E_dist')):
            continue
        dur = float(r['split']) if r['cls'] == 'acquired' else float(r['end'])
        data.append(dict(world=r['world'], figure=r['figure'], dur=math.log10(dur + 1), event=int(r['cls'] == 'acquired'), x=x))
    return data


def cox(data, keys, mu=None, sd=None):
    from statsmodels.duration.hazard_regression import PHReg
    X = np.array([[d['x'][k] for k in keys] for d in data])
    mu = X.mean(0) if mu is None else mu
    sd = X.std(0) if sd is None else sd
    Z = (X - mu) / np.where(sd > 0, sd, 1)
    m = PHReg(np.array([d['dur'] for d in data]), Z, status=np.array([d['event'] for d in data]))
    return m, m.fit(), mu, sd


def nested(data, order) -> list:
    """LR test of each block added in `order`; the first block against the null model (the Cox partial log
    likelihood at zero coefficients does not depend on the covariates)."""
    from scipy.stats import chi2
    out, keys, prev = [], [], None
    for b in order:
        keys = keys + BLOCKS[b]
        m, fit, _, _ = cox(data, keys)
        if prev is None:
            prev = m.loglike(np.zeros(len(keys)))
        lr = 2 * (fit.llf - prev)
        out.append(dict(added=b, keys=list(keys), llf=float(fit.llf), lr=float(lr), df=len(BLOCKS[b]),
                        p=float(chi2.sf(lr, len(BLOCKS[b])))))
        prev = fit.llf
    return out


def heldout(data, split_rows, T, train_fig, test_fig, keys, n_perm=20000, seed=0) -> dict:
    from scipy.stats import kendalltau
    tr = [d for d in data if d['figure'] == train_fig]
    if not tr or sum(d['event'] for d in tr) < 2:
        return dict(note='too few training events')
    _, fit, mu, sd = cox(tr, keys)
    med = [m for m in tm.world_medians(split_rows) if m['figure'] == test_fig]
    pts = []
    for m in med:
        w = T.get(m['world'])
        if w is None or not w['all_defined']:
            continue
        x = dict(w, G0=tm.scale('G0', m['G0']))
        if not all(x[k] == x[k] for k in keys):
            continue
        z = (np.array([x[k] for k in keys]) - mu) / np.where(sd > 0, sd, 1)
        pts.append((float(z @ fit.params), m['median']))
    if len(pts) < 4:
        return dict(n_worlds=len(pts), note='fewer than 4 held-out worlds')
    lp = np.array([p[0] for p in pts])
    obs = np.array([p[1] for p in pts])
    t = kendalltau(-lp, obs)[0]
    rng = np.random.default_rng(seed)
    null = np.array([kendalltau(-lp, rng.permutation(obs))[0] for _ in range(n_perm)])
    p = float((np.sum(null >= t) + 1) / (n_perm + 1))
    return dict(n_worlds=len(pts), tau=float(t), p_one_sided=p, passes=bool(t > 0 and p < 0.05))


def stage_test(a):
    for f in (REG, AMEND):
        if not f.exists() or os.access(f, os.W_OK):
            raise SystemExit(f'{f.name} is not frozen (read-only); no amendment test runs before it')
    if a.out.exists():
        raise FileExistsError(a.out)
    split_rows = list(csv.DictReader(open(a.split)))
    T = world_table(a.inputs, a.prefreeze)
    data = network_data(split_rows, T)
    res = dict(n_networks=len(data), n_events=sum(d['event'] for d in data),
               nested_forward=nested(data, FORWARD), nested_reverse=nested(data, FORWARD[::-1]), heldout=[])
    for i in range(1, 4):
        keys = sum((BLOCKS[b] for b in FORWARD[:i]), [])
        for tr, te in (('fig4', 'fig6'), ('fig6', 'fig4')):
            res['heldout'].append(dict(model='+'.join(FORWARD[:i]), train=tr, test=te, **heldout(data, split_rows, T, tr, te, keys)))
    ps = [(i, h['p_one_sided']) for i, h in enumerate(res['heldout']) if 'p_one_sided' in h]
    order = sorted(ps, key=lambda x: x[1])
    for j, (i, p) in enumerate(order):
        res['heldout'][i]['p_holm'] = float(min(1, max(q * (len(order) - k) for k, (_, q) in enumerate(order[:j + 1]))))
    res['any_block_predicts_heldout_order'] = any(h.get('passes') for h in res['heldout'])
    res['falsifier'] = ('if no block predicts held-out order, there is no transferable acquisition rule in these '
                        'features')
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)


def stage_use(a):
    """Table of the use outcome from causal_geometry's per-network output and the repchange side rows."""
    for f in (REG, AMEND):
        if not f.exists() or os.access(f, os.W_OK):
            raise SystemExit(f'{f.name} is not frozen (read-only)')
    if a.out.exists():
        raise FileExistsError(a.out)
    import glob
    rep = {}
    for f in sorted(glob.glob(str(a.repchange / 'repchange_fig*.jsonl')), key=lambda f: (f.endswith('_fix.jsonl'), f)):
        for l in open(f):
            r = json.loads(l)
            if r['world'] == 'g4_rooms_x1':
                rep[int(r['seed'])] = r['side']
    cp = a.causal / 'causal_per_network.csv'
    causal = {int(r['seed'].lstrip('s')): r for r in csv.DictReader(open(cp))} if cp.exists() else {}
    rows = []
    for s_, m in sorted(rep.items()):
        c = causal.get(s_)
        rows.append(dict(seed=s_, side_class=tm.classify(m) if m.get('n_classes', 0) >= 2 else 'never',
                         D_sidek=float(c['D_sidek']) if c else float('nan'), D_side1=float(c['D_side1']) if c else float('nan')))
    from project7_retention.analysis.audit.untrained import t_interval
    res = dict(world='g4_rooms_x1', rows=rows, D_sidek=t_interval([r['D_sidek'] for r in rows]),
               not_applicable='every figure 4 and figure 6 world (spec hash differs from rooms_translation)',
               causal_source=str(cp) if causal else 'not available')
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, default=float)[:1500])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('inputs')
    s.add_argument('--manifest', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('vif6')
    s.add_argument('--inputs', type=Path, required=True)
    s.add_argument('--prefreeze', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('test')
    s.add_argument('--split', type=Path, required=True)
    s.add_argument('--inputs', type=Path, required=True)
    s.add_argument('--prefreeze', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('use')
    s.add_argument('--repchange', type=Path, required=True)
    s.add_argument('--causal', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    dict(inputs=stage_inputs, vif6=stage_vif6, test=stage_test, use=stage_use)[a.stage](a)


if __name__ == '__main__':
    main()
