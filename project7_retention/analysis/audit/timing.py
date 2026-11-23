#!/usr/bin/env python3
"""Split-time analysis of figures 4-6 (registration: predictions/T_timing_fig456.json). Stages `endpoints` and
`prefreeze` use only ckpt_0 and the final checkpoint and ran before the file was frozen; stages `trajectory`,
`split` and `test` compute timing quantities and run only after it.

Per network (registered seeds only: manifest column registered_seed):
  distinction latent   repchange.EXP_LATENTS[exp][0] (S2: last_room with the registered global grouping)
  held-out paths       PATHS[exp] (paths x steps), the network's training policy, torch seed 0
  acc_TT, acc_T0, acc_00, chance, detect_0, detect_T   repchange.distinction_measures (calibrated, jackknife fix)
  acc_{T->t}           the final checkpoint's within-group decoder (even paths fit, units z-scored at T) read on
                       the odd paths at checkpoint t; acc_{T->0} = acc_T0 and acc_{T->T} = acc_TT
  class                never: not detect_T. present_at_start: detect_0 and (acc_TT - acc_T0 <= 0.05 or
                       acc_00 - chance >= acc_TT - acc_T0). acquired: acc_TT - acc_T0 >= 0.05. never: otherwise.
                       (Order of the rules as written; detect_0 in present_at_start is this file's reading of
                       "the code is present at start".)
  split time           acquired only: first crossing of acc_T0 + 0.5 (acc_TT - acc_T0) by acc_{T->t}, linear in
                       log10(step + 1) between checkpoints; clock: update count, and for G4 worlds trained beyond
                       80,000 updates log10(step + 1) / log10(n_steps + 1)
  G0                   at ckpt_0 on the first G0_PATHS held-out paths: g_t = dL/dh_t (L = F.mse_loss of the
                       network's k-step rollout over every anchor, on the trained columns; eval mode; BPTT through
                       the path; each batch's loss times its path count, so per-sample gradients do not depend on
                       the batch size; batches of 2,000 // (T + 1) paths: 9 at T = 200, 1 at T = 1,000). The
                       random initial hidden state depends on the batch partition: changing the partition moved G0
                       by 0.6% on the pilot network (initial-state sampling noise; deterministic for fixed code).
                       u_c = the step-0 residual class mean of the sample's class, unit length (from all
                       held-out paths at step 0). G0 = sqrt(mean <g_t, u_c>^2) / sqrt(mean |g_t|^2) over samples of
                       kept classes. G0_end: the same with the final residual class means ("uses end-state
                       information"). G0_abs: sqrt(mean <g_t, u_c>^2).
Peak memory (stated before the run): S2 at 100 x 1,000 and Y3 at 500 x 200 hold two hidden arrays of about
200 MB each, a float64 sorted copy for the class sums (about 400 MB) and the jackknife sums (under 200 MB); the G0
graph runs at most G0_STEPS path-steps at a time (S2: 2 paths x 1,000 steps). Class sums in chunks of 20,000 rows. Bound 1.8 GB,
checked by the pilot before the freeze (one chunk: 2.02 GB, over the cap). 4 BLAS threads, nice 19, under guarded_run.sh.

CLI (from the repository root, PYTHONPATH=.):
  timing.py endpoints  --manifest M --figure fig4 --out DIR [--experiment Y3 ...]   one JSON line per network
  timing.py prefreeze  --endpoints DIR --out FILE.json                         predictors, classes, VIFs, power
  timing.py trajectory --manifest M --figure fig4 --out DIR                    (after the freeze only)
  timing.py split      --endpoints DIR --traj DIR --out FILE.csv               (after the freeze only)
  timing.py test       --split FILE.csv --out FILE.json                        (after the freeze only)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np

from project7_retention.analysis.audit import repchange as rc

rc.CHUNK_ROWS = 20_000        # class sums in chunks of 20,000 rows (float64 copy 80 MB, not 390 MB): the pilot peaked
                              # at 2.02 GB with one chunk (21 November 2026)

FIGS = {'fig4': ['Y3', 'Y3b2', 'S2'], 'fig5': ['G1', 'G3', 'G4'], 'fig6': ['A1', 'A2', 'A3', 'A4']}
PATHS = {'Y3': (400, 200), 'Y3b2': (400, 200), 'S2': (80, 1000)}         # default (200, 200); pilot: 500 x 200 and 100 x 1,000 peaked at 1.96 GB, over the 1,900 MiB guard cap
GAIN_BAR = 0.05
G0_PATHS, G0_STEPS = 50, 2000     # G0 batch: at most 2,000 path-steps (S2: 1,000-step paths took 1.0 GB at 10)
VALUE_EPS = 1e-12
ROOT = Path(os.path.expanduser('~/symm/results/project7'))
PRED = Path(__file__).resolve().parents[2] / 'predictions'


def paths_for(exp):
    return PATHS.get(exp, (200, 200))


def rows_for(manifest, figure, experiments=None):
    rows = [r for r in csv.DictReader(open(manifest)) if r['figure'] == figure and r['complete'] == 'True'
            and r.get('registered_seed') == 'True']
    if experiments:
        rows = [r for r in rows if r['experiment'] in experiments]
    return sorted(rows, key=lambda r: (r['experiment'], r['world'], int(r['seed'])))


# ================================================================ class rule
def classify(m: dict) -> str:
    if not m.get('detect_T'):
        return 'never'
    gain = m['acc_TT'] - m['acc_T0']
    if m.get('detect_0') and (gain <= GAIN_BAR or m['acc_00'] - m['chance'] >= gain):
        return 'present_at_start'
    if gain >= GAIN_BAR:
        return 'acquired'
    return 'never'


# ================================================================ decoder fixed at T
def fit_final_decoder(XT, cls, grp_of_cls, keep, fit):
    n_cls = len(keep)
    mu = XT[fit].mean(0)
    sd = XT[fit].std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    sel = fit & keep[cls]
    M, _ = rc.class_means((XT[sel] - mu) / sd, cls[sel], n_cls)
    return dict(M=M, mu=mu, sd=sd)


def read_decoder(dec, X, cls, grp_of_cls, keep, test):
    """Within-group accuracy of a fixed decoder on the test samples of kept classes (rc.decode's rule)."""
    te = test & keep[cls]
    Z = (X[te] - dec['mu']) / dec['sd']
    grp_te = grp_of_cls[cls[te]]
    pred = np.full(te.sum(), -1)
    for g in np.unique(grp_te):
        idx = np.flatnonzero(keep & (grp_of_cls == g))
        rows = np.flatnonzero(grp_te == g)
        if len(idx) < 2:
            continue
        Mg = dec['M'][idx]
        d = (Mg ** 2).sum(1)[None] - 2 * Z[rows] @ Mg.T
        pred[rows] = idx[d.argmin(1)]
    return float(np.mean(pred == cls[te]))


# ================================================================ G0
def g0_measures(core, world, cfg, st, ac, U0, UT, cls_state, keep, torch_seed=0):
    """G0 (step-0 directions U0), G0_end (final directions UT) and G0_abs on the first G0_PATHS paths. U0, UT:
    (n_cls, units) unit residual class means (zero rows for classes not kept). Checks that the loss equals the loss
    from core(obs, act) (the trainer's forward) to 1e-6 relative."""
    import torch
    import torch.nn.functional as F
    from project5_symmetry.training import ensemble as ens
    from project7_retention.training import bridge
    lay = bridge.layout(world)
    cols = ens.loss_columns(torch.as_tensor(lay.loss_mask)) if cfg.get('loss_mask') else None
    n = min(G0_PATHS, len(st))
    bsz = max(1, G0_STEPS // st.shape[1])
    encs = rc.encode_batches(world, st[:n], ac[:n], bsz)
    U0t, UTt = torch.as_tensor(U0, dtype=torch.float32), torch.as_tensor(UT, dtype=torch.float32)
    s0 = sT = sg = 0.0
    cnt = 0
    obs, act = encs[0]                     # the loss below must equal the trainer's forward on the same draws
    torch.manual_seed(torch_seed)
    with torch.no_grad():
        p2, _, t2 = core(obs, act)
        ref = F.mse_loss(p2, t2) if cols is None else F.mse_loss(p2.index_select(-1, cols), t2.index_select(-1, cols))
    check = None
    torch.manual_seed(torch_seed)
    for b, (obs, act) in enumerate(encs):
        T_k = act.size(1) - core.k
        aidx = core._normalize_anchor_idx(None, T_k, obs.device)
        _, target, _ = core.restructure_inputs(obs, act, anchor_idx=aidx)
        with torch.enable_grad():
            h_all = core._forward_main_trajectory(core.droplayer(obs)[:, :act.size(1), :], act)
            h_all.retain_grad()
            pred = core._rollout_from_anchors(h_all, act, aidx)
            ch, ct = min(pred.size(1), target.size(1)), min(pred.size(2), target.size(2))
            p_, t_ = pred[:, :ch, :ct], target[:, :ch, :ct]
            loss = F.mse_loss(p_, t_) if cols is None else F.mse_loss(p_.index_select(-1, cols), t_.index_select(-1, cols))
            (loss * obs.size(0)).backward()      # x paths in the batch: per-sample gradients independent of batch size
        if b == 0:
            check = abs(float(loss) - float(ref)) / max(abs(float(ref)), 1e-12)
            if check > 1e-6:
                raise SystemExit(f'G0 loss {float(loss)} differs from the forward loss {float(ref)}')
        g = h_all.grad[:, :T_k].detach()
        lo = b * bsz
        c = torch.as_tensor(cls_state[lo:lo + g.size(0), :T_k])
        k = torch.as_tensor(keep)[c]
        gk = g[k]
        ck = c[k]
        s0 += float(((gk * U0t[ck]).sum(-1) ** 2).sum())
        sT += float(((gk * UTt[ck]).sum(-1) ** 2).sum())
        sg += float((gk ** 2).sum())
        cnt += int(k.sum())
        core.zero_grad(set_to_none=True)
    if cnt == 0 or sg == 0:
        return dict(G0=float('nan'), G0_end=float('nan'), G0_abs=float('nan'), g0_samples=cnt, g0_loss_check=check)
    return dict(G0=math.sqrt(s0 / sg), G0_end=math.sqrt(sT / sg), G0_abs=math.sqrt(s0 / cnt), g0_samples=cnt,
                g0_loss_check=check)


def unit_residuals(X, cls, grp_of_cls, keep):
    R = np.zeros((len(keep), X.shape[1]))
    R[keep] = rc.residual_means(X, cls, grp_of_cls, keep)
    nrm = np.linalg.norm(R, axis=1, keepdims=True)
    return np.where(nrm > 0, R / np.where(nrm > 0, nrm, 1), 0.0)


# ================================================================ endpoints (before the freeze)
def endpoint(row, repo: Path) -> dict:
    exp, run = row['experiment'], Path(row['run'])
    core0, _, cfg = rc.load_core(run, 0)
    coreT, _, cfg = rc.load_core(run, 'final' if (run / 'ckpt_final.pt').exists() else int(row['n_steps']))
    world = rc.cached_world(exp, cfg, repo)
    n_paths, T = paths_for(exp)
    st, ac = rc.run_paths(world, cfg.get('policy', 'random_walk'), n_paths, T)
    rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20   # noqa: E731
    H0, HT = rc.hidden_many([core0, coreT], world, st, ac, 0)
    rss_hidden = rss()
    lat = rc.EXP_LATENTS[exp][0]
    n, Tl = H0.shape[:2]
    S = st[:, :Tl]
    cls_state, g, nc = rc.latent_arrays(world, lat, S)
    cls = cls_state.ravel()
    path = np.repeat(np.arange(n), Tl)
    X0, XT = H0.reshape(-1, H0.shape[-1]), HT.reshape(-1, HT.shape[-1])
    m = rc.distinction_measures(X0, XT, cls, g, path, nc)
    rss_measures = rss()
    out = dict(figure=row['figure'], experiment=exp, world=row['world'], seed=int(row['seed']), run=str(run),
               n_steps=int(row['n_steps']), latent=lat, n_paths=n_paths, T=T, policy=cfg.get('policy', 'random_walk'),
               **{k: m.get(k) for k in ('n_classes', 'acc_TT', 'acc_T0', 'acc_00', 'chance', 'detect_0', 'detect_T',
                                         'cos_dist', 'gain_dist', 'vfrac_0', 'vfrac_T', 'E0', 'ET', 'n_jack')})
    if m.get('n_classes', 0) >= 2:
        keep = rc.kept_classes(cls, g, path % 2 == 0, nc)
        U0, UT = unit_residuals(X0, cls, g, keep), unit_residuals(XT, cls, g, keep)
        del H0, HT, X0, XT
        out.update(g0_measures(core0, world, cfg, st, ac, U0, UT, cls_state, keep))
        out['class'] = classify(m)
    else:
        out.update(G0=float('nan'), G0_end=float('nan'), G0_abs=float('nan'), g0_samples=0, **{'class': 'never'})
    out.update(rss_after_hidden_gb=rss_hidden, rss_after_measures_gb=rss_measures, rss_after_g0_gb=rss())
    return out


def stage_endpoints(a):
    rows = rows_for(a.manifest, a.figure, a.experiment)
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f"endpoints_{a.figure}{'_' + '_'.join(a.experiment) if a.experiment else ''}.jsonl"
    done = {json.loads(l)['run'] for l in open(target)} if target.exists() else set()
    for i, r in enumerate(rows):
        if r['run'] in done:
            continue
        t0 = time.time()
        res = endpoint(r, Path('.'))
        res['seconds'] = round(time.time() - t0, 1)
        res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        with open(target, 'a') as f:
            f.write(json.dumps(res, default=float) + '\n')
        (a.out / f'HEARTBEAT_{target.stem}').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {i + 1}/{len(rows)}\n')
    (a.out / f'DONE_{target.stem}').write_text(f'{len(rows)} rows\n')


# ================================================================ predictors
def predictors() -> dict:
    """world -> dict(figure, experiment, value, delay, bound, value_zero, sources). Fixed from existing oracle
    files; undefined fields are None."""
    out = {}
    for exp, delay_key in (('Y3', 'delay_secondary_mean'), ('Y3b2', 'delay_secondary_mean'), ('S2', 'delay_secondary')):
        for w, e in json.load(open(PRED / f'{exp}.json'))['entries'].items():
            o = e['oracle']
            d = o.get(delay_key)
            out[w] = dict(figure='fig4', experiment=exp, value=o.get('V1'), bound=o.get('bound'),
                          delay=None if d is None or d != d else d, source=f'predictions/{exp}.json entries.{w}.oracle '
                          f'(V1, bound, {delay_key})')
    tw = ROOT / 'twins_20261120' / 'results_v3'
    a5 = json.load(open(ROOT / 'fig6_20261120' / 'figure_original_A_analysis_1' / 'figure6_stats.json'))['a5_axis']
    a5d = {r['world']: r['delay'] for r in a5}
    for exp in ('A1', 'A2', 'A3', 'A4'):
        for w in json.load(open(PRED / f'{exp}.json'))['entries']:
            if exp == 'A1':
                out[w] = dict(figure='fig6', experiment=exp, value=None, bound=None, delay=a5d.get(w),
                              source='figure6_stats.json a5_axis delay; value and bound not in the oracle files')
                continue
            base = w.replace('_rodent', '')
            f = tw / (f"a3_extend{base.split('_')[-1]}.json" if exp == 'A3' else f'{base}.json')
            o = json.load(open(f))['oracle']
            d = o['delay']['discriminating']['median']
            out[w] = dict(figure='fig6', experiment=exp, value=o['value']['1']['mean'], bound=o['bound']['mean'],
                          delay=None if d is None or d != d else d,
                          source=f'{f} oracle (value[1].mean, bound.mean, delay.discriminating.median)'
                          + ('; random-walk oracle for a rodent-policy world' if w.endswith('_rodent') else ''))
    for w, p in out.items():
        p['value_zero'] = p['value'] is not None and p['value'] <= VALUE_EPS
        p['all_defined'] = all(p[k] is not None for k in ('value', 'delay', 'bound')) and not p['value_zero']
    return out


def scale(k: str, v: float) -> float:
    """The scales of the tests (standardised before the Cox model): log10 value, log2(1 + delay), bound, log10 G0."""
    if k == 'value':
        return math.log10(v)
    if k == 'delay':
        return math.log2(1 + v)
    if k == 'G0':
        return math.log10(v) if v and v > 0 else float('nan')
    return float(v)


def transform(p: dict, g0: float) -> dict:
    return dict(value=scale('value', p['value']), delay=scale('delay', p['delay']), bound=scale('bound', p['bound']),
                G0=scale('G0', g0))


def vifs(X: np.ndarray) -> list:
    out = []
    for j in range(X.shape[1]):
        y = X[:, j]
        A = np.column_stack([np.ones(len(X)), np.delete(X, j, 1)])
        res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        r2 = 1 - res.var() / y.var() if y.var() > 0 else float('nan')
        out.append(float(1 / (1 - r2)) if r2 < 1 else float('inf'))
    return out


def tau_power(n: int, taus=(0.3, 0.5, 0.7), alphas=(0.05, 0.0125), n_null=20000, n_sim=5000, seed=0) -> dict:
    """One-sided Kendall tau-b test over n worlds without ties: critical tau from the permutation null, power by
    simulation of bivariate normal pairs with Pearson r = sin(pi tau / 2) (Greiner's relation)."""
    from scipy.stats import kendalltau
    if n < 3:
        return dict(n=n, note='fewer than 3 worlds')
    rng = np.random.default_rng(seed)
    x = np.arange(n)
    null = np.array([kendalltau(x, rng.permutation(n))[0] for _ in range(n_null)])
    crit = {a: float(np.quantile(null, 1 - a)) for a in alphas}
    out = dict(n=n, critical_tau={str(a): c for a, c in crit.items()}, power={})
    for t in taus:
        r = math.sin(math.pi * t / 2)
        C = np.array([[1, r], [r, 1]])
        sims = np.array([kendalltau(*rng.multivariate_normal([0, 0], C, n).T)[0] for _ in range(n_sim)])
        out['power'][str(t)] = {str(a): float(np.mean(sims > crit[a])) for a in alphas}
    return out


def stage_prefreeze(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = [json.loads(l) for f in sorted(Path(a.endpoints).glob('endpoints_*.jsonl')) for l in open(f)]
    P = predictors()
    worlds = {}
    for r in rows:
        worlds.setdefault((r['figure'], r['experiment'], r['world']), []).append(r)
    table = []
    for (fig, exp, w), rs in sorted(worlds.items()):
        cl = [r['class'] for r in rs]
        g0 = [r['G0'] for r in rs if r['G0'] == r['G0']]
        acq_median = cl.count('acquired') > len(rs) / 2
        table.append(dict(figure=fig, experiment=exp, world=w, n=len(rs), acquired=cl.count('acquired'),
                          present_at_start=cl.count('present_at_start'), never=cl.count('never'),
                          acquired_median=acq_median, G0_mean=float(np.mean(g0)) if g0 else float('nan'),
                          G0_end_mean=float(np.mean([r['G0_end'] for r in rs if r['G0_end'] == r['G0_end']] or [float('nan')])),
                          predictors=P.get(w)))
    res = dict(n_networks=len(rows), worlds=table, per_figure={}, vif={})
    for fig in ('fig4', 'fig5', 'fig6'):
        t = [x for x in table if x['figure'] == fig]
        n_acq = sum(x['acquired_median'] for x in t)
        res['per_figure'][fig] = dict(worlds=len(t), worlds_with_acquired_median=n_acq,
                                      underpowered=n_acq < 8, power=tau_power(n_acq))
    for name, figs in (('fig4', ['fig4']), ('fig6', ['fig6']), ('pooled_fig4_fig6', ['fig4', 'fig6'])):
        t = [x for x in table if x['figure'] in figs and x['predictors'] and x['predictors']['all_defined']
             and x['G0_mean'] == x['G0_mean'] and x['G0_mean'] > 0]
        if len(t) < 6:
            res['vif'][name] = dict(n_worlds=len(t), note='too few worlds')
            continue
        X = np.array([[transform(x['predictors'], x['G0_mean'])[k] for k in ('value', 'delay', 'bound', 'G0')] for x in t])
        v = vifs((X - X.mean(0)) / X.std(0))
        res['vif'][name] = dict(n_worlds=len(t), order=['value', 'delay', 'bound', 'G0'], vif=v,
                                any_above_5=bool(max(v) > 5), corr=np.corrcoef(X.T).round(3).tolist())
    res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ('n_networks', 'per_figure', 'vif')}, default=float)[:3000])


# ================================================================ after the freeze
def ckpt_steps(run: Path) -> list:
    s = sorted(int(f[5:-3]) for f in os.listdir(run) if f.startswith('ckpt_') and f[5:-3].isdigit())
    return s


def trajectory(row, repo: Path) -> dict:
    exp, run = row['experiment'], Path(row['run'])
    coreT, _, cfg = rc.load_core(run, 'final' if (run / 'ckpt_final.pt').exists() else int(row['n_steps']))
    world = rc.cached_world(exp, cfg, repo)
    n_paths, T = paths_for(exp)
    st, ac = rc.run_paths(world, cfg.get('policy', 'random_walk'), n_paths, T)
    HT = rc.hidden_many([coreT], world, st, ac, 0)[0]
    n, Tl = HT.shape[:2]
    lat = rc.EXP_LATENTS[exp][0]
    cls_state, g, nc = rc.latent_arrays(world, lat, st[:, :Tl])
    cls = cls_state.ravel()
    path = np.repeat(np.arange(n), Tl)
    half = path % 2 == 0
    keep = rc.kept_classes(cls, g, half, nc)
    XT = HT.reshape(-1, HT.shape[-1])
    out = dict(figure=row['figure'], experiment=exp, world=row['world'], seed=int(row['seed']), run=str(run),
               n_steps=int(row['n_steps']), steps=[], acc_Tt=[], acc_refit=[], E=[])
    if keep.sum() < 2:
        return out
    dec = fit_final_decoder(XT, cls, g, keep, half)
    del HT
    steps = ckpt_steps(run)
    for s in steps:
        core, _, _ = rc.load_core(run, s)
        Xt = rc.hidden_many([core], world, st, ac, 0)[0].reshape(-1, XT.shape[-1])
        out['steps'].append(s)
        out['acc_Tt'].append(read_decoder(dec, Xt, cls, g, keep, ~half))
        sel = keep[cls]
        mu, sd = Xt[half].mean(0), Xt[half].std(0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        p = rc.decode(Xt[half & sel], cls[half & sel], Xt[~half & sel], g[cls[~half & sel]], nc, g, keep, mu, sd)
        out['acc_refit'].append(float(np.mean(p == cls[~half & sel])))
        RA = rc.residual_means(Xt[half], cls[half], g, keep)
        RB = rc.residual_means(Xt[~half], cls[~half], g, keep)
        out['E'].append(float((RA * RB).sum()) / int(keep.sum()))
        del Xt, core
    return out


def stage_trajectory(a):
    reg = PRED / 'T_timing_fig456.json'
    if not reg.exists() or os.access(reg, os.W_OK):
        raise SystemExit('the registration is not frozen (read-only); no timing quantity is computed before it')
    rows = rows_for(a.manifest, a.figure, a.experiment)
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f"trajectory_{a.figure}{'_' + '_'.join(a.experiment) if a.experiment else ''}.jsonl"
    done = {json.loads(l)['run'] for l in open(target)} if target.exists() else set()
    for i, r in enumerate(rows):
        if r['run'] in done:
            continue
        res = trajectory(r, Path('.'))
        with open(target, 'a') as f:
            f.write(json.dumps(res, default=float) + '\n')
        (a.out / f'HEARTBEAT_{target.stem}').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {i + 1}/{len(rows)}\n')
    (a.out / f'DONE_{target.stem}').write_text(f'{len(rows)} rows\n')


def split_time(steps, acc, acc_T0, acc_TT, n_steps, normalise=False) -> tuple:
    """(clock value of the first half-level crossing, number of later falls below the level)."""
    level = acc_T0 + 0.5 * (acc_TT - acc_T0)
    x = np.log10(np.asarray(steps, float) + 1)
    y = np.asarray(acc, float)
    above = np.flatnonzero(y >= level)
    if not above.size:
        return float('nan'), 0
    i = above[0]
    xc = x[0] if i == 0 else x[i - 1] + (level - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])
    falls = int(np.sum((y[i:-1] >= level) & (y[i + 1:] < level)))
    if normalise:
        return float(xc / math.log10(n_steps + 1)), falls
    return float(10 ** xc - 1), falls


def stage_split(a):
    """Split time per acquired network from trajectory rows and the endpoint classes."""
    if a.out.exists():
        raise FileExistsError(a.out)
    ends = {json.loads(l)['run']: json.loads(l) for f in sorted(Path(a.endpoints).glob('endpoints_*.jsonl')) for l in open(f)}
    rows = []
    for f in sorted(Path(a.traj).glob('trajectory_*.jsonl')):
        for l in open(f):
            t = json.loads(l)
            e = ends[t['run']]
            norm = t['experiment'] == 'G4' and t['n_steps'] > 80_000
            st, falls = (split_time(t['steps'], t['acc_Tt'], e['acc_T0'], e['acc_TT'], t['n_steps'], norm)
                         if e['class'] == 'acquired' else (float('nan'), 0))
            rows.append(dict(figure=t['figure'], experiment=t['experiment'], world=t['world'], seed=t['seed'],
                             cls=e['class'], split=st, clock='log_fraction' if norm else 'updates', falls=falls,
                             end=1.0 if norm else t['n_steps'], G0=e['G0'], G0_end=e['G0_end']))
    with open(a.out, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def world_medians(rows) -> list:
    """Per world (acquired and never networks; present_at_start excluded): median split time; censored (tied last)
    when more than half of the networks are censored."""
    by = {}
    for r in rows:
        by.setdefault((r['figure'], r['world']), []).append(r)
    out = []
    for (fig, w), rs in by.items():
        timed = [r for r in rs if r['cls'] in ('acquired', 'never')]
        if not timed:
            continue
        ev = [float(r['split']) for r in timed if r['cls'] == 'acquired']
        cens = len(timed) - len(ev)
        out.append(dict(figure=fig, world=w, n=len(timed), events=len(ev), censored=cens > len(timed) / 2,
                        median=float(np.median(ev + [float('inf')] * cens)) if cens <= len(timed) / 2 else float('inf'),
                        present_at_start=sum(r['cls'] == 'present_at_start' for r in rs), n_all=len(rs),
                        G0=float(np.mean([float(r['G0']) for r in rs]))))
    return out


def perm_tau(x, y, direction, n_perm=20000, seed=0):
    from scipy.stats import kendalltau
    t = kendalltau(x, y)[0]
    rng = np.random.default_rng(seed)
    null = np.array([kendalltau(x, rng.permutation(y))[0] for _ in range(n_perm)])
    p = float((np.sum(direction * null >= direction * t) + 1) / (n_perm + 1))
    return float(t), p


def stage_test(a):
    """Registered tests: per figure Kendall tau-b (world medians, censored tied last) against each predictor,
    one-sided permutation p, Holm over the 4 predictors; pooled Cox PH (figures 4 and 6, worlds with every predictor
    defined; acquired = event, never = censored; robust SE clustered by world) and the LR test of {value, delay}
    added to {bound, G0}; present_at_start counts per world against each predictor (descriptive)."""
    import statsmodels.api as sm
    from statsmodels.duration.hazard_regression import PHReg
    if a.out.exists():
        raise FileExistsError(a.out)
    rows = list(csv.DictReader(open(a.split)))
    P = predictors()
    med = world_medians(rows)
    DIRS = dict(value=-1, delay=1, bound=-1, G0=-1)
    res = dict(per_figure={}, pooled={}, present_at_start={})
    for fig in ('fig4', 'fig6'):
        m = [x for x in med if x['figure'] == fig]
        res['per_figure'][fig] = {}
        ps = {}
        for k, d in DIRS.items():
            use = [x for x in m if (k == 'G0' and x['G0'] > 0) or (k != 'G0' and P[x['world']].get(k) is not None
                   and not (k == 'value' and P[x['world']]['value_zero']))]
            if len(use) < 3:
                res['per_figure'][fig][k] = dict(n_worlds=len(use), note='fewer than 3 worlds')
                continue
            xv = [scale(k, x['G0'] if k == 'G0' else P[x['world']][k]) for x in use]
            tm = [x['median'] for x in use]
            t, p = perm_tau(xv, tm, d)
            res['per_figure'][fig][k] = dict(n_worlds=len(use), tau=t, p_one_sided=p)
            ps[k] = p
        order = sorted(ps, key=ps.get)
        for i, k in enumerate(order):
            res['per_figure'][fig][k]['p_holm'] = float(min(1, max(ps[q] * (len(order) - j) for j, q in enumerate(order[:i + 1]))))
    data = [r for r in rows if r['figure'] in ('fig4', 'fig6') and r['cls'] in ('acquired', 'never')
            and P[r['world']]['all_defined'] and float(r['G0']) > 0]
    if data:
        tr = [transform(P[r['world']], float(r['G0'])) for r in data]
        X = np.array([[t[k] for k in ('bound', 'G0', 'value', 'delay')] for t in tr])
        X = (X - X.mean(0)) / X.std(0)
        dur = np.array([float(r['split']) if r['cls'] == 'acquired' else float(r['end']) for r in data])
        # one clock for the pooled model: log10(updates + 1) (figures 4 and 6 all train 80,000 updates)
        dur = np.log10(dur + 1)
        ev = np.array([r['cls'] == 'acquired' for r in data], int)
        wid = {w: i for i, w in enumerate(sorted({r['world'] for r in data}))}
        grp = np.array([wid[r['world']] for r in data])
        full = PHReg(dur, X, status=ev).fit(groups=grp)
        base = PHReg(dur, X[:, :2], status=ev).fit()
        full_nr = PHReg(dur, X, status=ev).fit()
        lr = 2 * (full_nr.llf - base.llf)
        from scipy.stats import chi2
        ci = full.conf_int()
        res['pooled'] = dict(n_networks=len(data), events=int(ev.sum()), n_worlds=len({r['world'] for r in data}),
                             order=['bound', 'G0', 'value', 'delay'], coef=full.params.tolist(),
                             ci95=ci.tolist(), lr=float(lr), lr_p=float(chi2.sf(lr, 2)))
    for k in DIRS:          # descriptive: binomial GLM of the present_at_start count per world on each predictor
        use = [x for x in med if x['figure'] in ('fig4', 'fig6') and (x['G0'] > 0 if k == 'G0' else
               P[x['world']].get(k) is not None and not (k == 'value' and P[x['world']]['value_zero']))]
        if len(use) >= 3:
            xv = np.array([scale(k, x['G0'] if k == 'G0' else P[x['world']][k]) for x in use])
            y = np.array([[x['present_at_start'], x['n_all'] - x['present_at_start']] for x in use])
            try:
                fit = sm.GLM(y, sm.add_constant((xv - xv.mean()) / xv.std()), family=sm.families.Binomial()).fit()
                res['present_at_start'][k] = dict(n_worlds=len(use), slope=float(fit.params[1]),
                                                  ci95=fit.conf_int()[1].tolist(), p=float(fit.pvalues[1]), descriptive=True)
            except Exception as e:                           # recorded (for example perfect separation)
                res['present_at_start'][k] = dict(n_worlds=len(use), error=f'{type(e).__name__}: {e}')
    res['world_medians'] = med
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1, default=float)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    for name in ('endpoints', 'trajectory'):
        s = sub.add_parser(name)
        s.add_argument('--manifest', type=Path, required=True)
        s.add_argument('--figure', required=True)
        s.add_argument('--experiment', nargs='*', default=None)
        s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('prefreeze')
    s.add_argument('--endpoints', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('split')
    s.add_argument('--endpoints', type=Path, required=True)
    s.add_argument('--traj', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('test')
    s.add_argument('--split', type=Path, required=True)
    s.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    dict(endpoints=stage_endpoints, prefreeze=stage_prefreeze, trajectory=stage_trajectory, split=stage_split,
         test=stage_test)[a.stage](a)


if __name__ == '__main__':
    main()
