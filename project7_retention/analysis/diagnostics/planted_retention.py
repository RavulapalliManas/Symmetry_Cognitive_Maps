#!/usr/bin/env python3
"""Planted retention for the figure 3 (L4) retention estimator: does the estimator, with the counts of the
real L4 caches, recover a known lag-4 retention, and does the split rule detect it?

The hidden states are synthetic; everything else is real. The kept steps (path, step, state, lag, bound B),
the per-state label and balance-cell tables, and the path grouping come from a real L4 cache
(retention_l4.stage_cache output). The estimator is retention_l4.estimate, imported and called exactly as
retention_l4.stage_score calls it for a pooled set, and rho at lag 4 is retention_l4.rho_at_lag on its rows
(key 'rho_net_logit'). Split detection uses retention_l4.split_time. Nothing in retention_l4.py is changed.

Synthetic code of one kept step (500 units, then one fixed random rotation Q per synthetic network):
  signal coordinate  s(lag) y + sqrt(1 - RUN_SHARE) e + sqrt(RUN_SHARE) r,  y = +1 (room A) or -1 (room B);
                     e is per step, r per cue run (path and cue step), both N(0, 1).
  499 nuisance coordinates  NUIS_BASE E[base] + NUIS_RUN R[run] + NUIS_STEP e', independent of y.
  x (memoryless input, the null code's input)  X[base], 160 dimensions, independent of y.
`base` pairs the two states that differ only in the stored room, so no nuisance coordinate and no input
carries the label. The Bayes accuracy of one step is therefore Phi(s(lag)). The planted rho is
rho(lag) = min(rho4 exp(-(lag - 4) / TAU), RHO_CAP), and s(lag) = Phi^-1(0.5 + rho(lag) (B4 - 0.5)), with B4 the
mean bound of the cache's lag-4 steps and the true F = 0.5. TAU = 2 steps follows the real L8 curves
(seed 20, step 110,429: rho 0.67, 0.37, 0.23, 0.13 at lags 1 to 4).

Subcommands (one writer per output file; a file that exists is refused):
  levels   --world TAG --levels 0 0.1 0.2 0.3 --n-nets 100: one synthetic network per (level, index), rho4
           and the lag-4 row (n, F, B, accuracies) per line of a JSONL file.
  split    --world TAG --ctrl TAG --post 0.2 --kstar 4 --n-nets 30: per synthetic network 10 checkpoints (the
           L4 window steps); true rho4 0 before checkpoint index kstar and `post` from it on; its value-zero
           control (ctrl cache) at true rho4 0 at every checkpoint. Per network and checkpoint a fresh draw of
           the step noise; the rotation, the base and run embeddings, x and the estimator seed stay fixed,
           so the null codes (F) are the same at every checkpoint, as for a real network.
  summary  --dir DIR: recovered rho4 per level (mean, t interval of the mean, 2.5-97.5 percentiles), hit rate
           of drho4 >= 0.1 (network i at the level minus control i at 0), the false-split rate, and the split
           times against the planted one.

Peak memory, stated before the run: the largest cache set (l4_cue_lag_refractory_L32, 9,333 steps) gives H of
9,333 x 500 x 4 B = 19 MB and the 500 x 500 rotation 2 MB; one estimate call copies H through StandardScaler
(about 4 copies, 75 MB) and holds 6 null codes of 9,333 x 176 x 4 B (39 MB); python, numpy, sklearn and the
project imports 400 MB. Bound: 0.8 GB per job. Run under guarded_run.sh (1,900 MB cap), 4 threads, nice 19.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import beta, norm, t as tdist  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis import retention_l4 as rl4  # noqa: E402

N_UNITS = 500
X_DIMS = 160
TAU = 2.0
RHO_CAP = 0.95
RUN_SHARE = 0.5
NUIS_BASE, NUIS_RUN, NUIS_STEP = 0.7, 0.5, 0.5
SET = 'last_room:lag_moved'
STEPS = (32000, 38108, 49720, 64871, 84638, 110429, 144079, 187982, 245264, 320000)   # the scored L4 window
KEY = 20261121


def load_set(cache_dir, tag, set_name=SET):
    z = np.load(Path(cache_dir) / f'cache_{tag}.npz')
    d = {f: np.asarray(z[f'{set_name}__{f}']) for f in ('tid', 'step', 'state', 'lag', 'B', 'label', 'cell', 'base')}
    for f in ('tid', 'step', 'state', 'lag', 'label', 'cell', 'base'):
        d[f] = d[f].astype(np.int64)
    d['B'] = d['B'].astype(float)
    d['B4'] = float(d['B'][d['lag'] == 4].mean())
    return d


def planted_profile(lag, rho4, B4, tau=TAU, cap=RHO_CAP):
    """(true rho per step, signal amplitude s per step in units of the signal noise SD)."""
    lag = np.asarray(lag, float)
    rho = np.minimum(rho4 * np.exp(-(lag - 4.0) / tau), cap) if rho4 > 0 else np.zeros_like(lag)
    return rho, norm.ppf(0.5 + rho * (B4 - 0.5))


def fixed_parts(cs, rng):
    """Per-network parts kept across checkpoints: rotation, base embeddings of H and x."""
    nb = int(cs['base'].max()) + 1
    Q, _ = np.linalg.qr(rng.standard_normal((N_UNITS, N_UNITS)))
    return dict(Q=Q, Eb=rng.standard_normal((nb, N_UNITS - 1)), Ex=rng.standard_normal((nb, X_DIMS)),
                run=np.unique(cs['tid'] * 1000 + (cs['step'] - cs['lag']), return_inverse=True)[1])


def synth_codes(cs, rho4, rng, fixed):
    """H (n, 500) float32, x (n, 160) float32 for the kept steps of cache set cs (module docstring)."""
    n = len(cs['tid'])
    st = cs['state']
    y = np.where(cs['label'][st] == 0, 1.0, -1.0)
    _, s = planted_profile(cs['lag'], rho4, cs['B4'])
    run = fixed['run']
    R = rng.standard_normal((run.max() + 1, N_UNITS))
    e = rng.standard_normal((n, N_UNITS))
    sig = s * y + np.sqrt(1 - RUN_SHARE) * e[:, 0] + np.sqrt(RUN_SHARE) * R[run, 0]
    base = cs['base'][st]
    nuis = NUIS_BASE * fixed['Eb'][base] + NUIS_RUN * R[run, 1:] + NUIS_STEP * e[:, 1:]
    H = (np.column_stack([sig, nuis]) @ fixed['Q']).astype(np.float32)
    return H, fixed['Ex'][base].astype(np.float32)


def score(cs, H, x, seed):
    """retention_l4.estimate as stage_score calls it for a pooled set; rho4 by rho_at_lag on 'rho_net_logit'."""
    ev = dict(H=H, x=x, pos=np.stack([cs['state'], np.zeros(len(H), np.int64)], 1), lag=cs['lag'], tid=cs['tid'],
              B=cs['B'])
    rows, _ = rl4.estimate(ev, cs['label'], cs['cell'], seed, None)
    r4 = next(r for r in rows if r['lo'] == 4 and r['hi'] == 4)
    return dict(rho4=float(rl4.rho_at_lag(rows, rl4.LAG4, 'rho_net_logit')), n4=int(r4['n_scored']),
                F4=r4.get('F'), B4=r4.get('B'), acc4=r4.get('net_logit'), mem4=r4.get('mem_logit'),
                path4=r4.get('path_logit'),
                curve={f"{r['lo']}-{r['hi']}": [int(r['n_scored']), r.get('rho_net_logit')] for r in rows if r['n_scored']})


def _key(tag):
    return int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)


def _open_new(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, 'x', buffering=1)


def _done(path, extra):
    Path(str(path) + '.done').write_text(json.dumps(extra | dict(
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)) + '\n')


def cmd_levels(a):
    cs = load_set(a.cache_dir, a.world, a.set)
    with _open_new(a.out) as fh:
        for i in range(a.n_nets):
            for li, lev in enumerate(a.levels):
                rng = np.random.default_rng([KEY, _key(a.world), li, i])
                fx = fixed_parts(cs, rng)
                H, x = synth_codes(cs, lev, rng, fx)
                seed = 20 + i % 5
                t0 = time.time()
                r = score(cs, H, x, seed)
                fh.write(json.dumps(dict(world=a.world, set=a.set, level=lev, net=i, seed=seed,
                                         true_rho4=float(planted_profile([4], lev, cs['B4'])[0][0]),
                                         sec=round(time.time() - t0, 2)) | r) + '\n')
    _done(a.out, dict(world=a.world, levels=a.levels, n_nets=a.n_nets))


def cmd_split(a):
    cn, cc = load_set(a.cache_dir, a.world, a.set), load_set(a.cache_dir, a.ctrl, a.set)
    with _open_new(a.out) as fh:
        for i in range(a.n_nets):
            rn = np.random.default_rng([KEY, _key(a.world), 99, int(a.post * 1000), a.kstar, i])
            rc = np.random.default_rng([KEY, _key(a.ctrl), 98, int(a.post * 1000), a.kstar, i])
            fn, fc = fixed_parts(cn, rn), fixed_parts(cc, rc)
            seed = 20 + i % 5
            xs = {}
            d4, net, ctl = [], [], []
            for c, step in enumerate(STEPS):
                lev = a.post if c >= a.kstar else 0.0
                Hn, xn = synth_codes(cn, lev, rn, fn)
                Hc, xc = synth_codes(cc, 0.0, rc, fc)
                xs.setdefault('n', xn); xs.setdefault('c', xc)          # x fixed across checkpoints
                sn, sc_ = score(cn, Hn, xs['n'], seed), score(cc, Hc, xs['c'], seed)
                net.append(sn['rho4']); ctl.append(sc_['rho4']); d4.append(sn['rho4'] - sc_['rho4'])
            st = rl4.split_time(list(STEPS), d4)
            fh.write(json.dumps(dict(world=a.world, ctrl=a.ctrl, post=a.post, kstar=a.kstar, planted_step=STEPS[a.kstar],
                                     net=i, seed=seed, rho4=net, rho4_ctrl=ctl, drho4=d4,
                                     split_time=None if not np.isfinite(st) else st)) + '\n')
    _done(a.out, dict(world=a.world, ctrl=a.ctrl, post=a.post, kstar=a.kstar, n_nets=a.n_nets))


def _cp(k, n, level=0.95):
    a = (1 - level) / 2
    return [float(beta.ppf(a, k, n - k + 1)) if k else 0.0, float(beta.ppf(1 - a, k + 1, n - k)) if k < n else 1.0]


def _mean_ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    q = tdist.ppf(0.975, len(v) - 1)
    return dict(n=int(len(v)), mean=float(m), ci95=[float(m - q * se), float(m + q * se)], sd=float(v.std(ddof=1)),
                median=float(np.median(v)), pct2_5_97_5=[float(x) for x in np.percentile(v, [2.5, 97.5])])


def cmd_summary(a):
    d = Path(a.dir)
    rows = [json.loads(line) for f in sorted(d.glob('levels_*.jsonl')) for line in open(f)]
    out = dict(source=[str(f) for f in sorted(d.glob('*.jsonl'))], threshold=rl4.SEI, levels={})
    by = {}
    for r in rows:
        by.setdefault((r['world'], r['level']), []).append(r)
    for (w, lev), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r['net'])
        out['levels'][f'{w}|{lev}'] = dict(world=w, planted=lev, true_rho4=rs[0]['true_rho4'],
                                           rho4=_mean_ci([r['rho4'] for r in rs]),
                                           F4=_mean_ci([r['F4'] for r in rs]), n4=sorted({r['n4'] for r in rs}),
                                           sec_median=float(np.median([r['sec'] for r in rs])))
    pairs = {}
    for (w, lev), rs in by.items():
        ctrl = a.pairs.get(w) if a.pairs else None
        if ctrl is None or (ctrl, 0.0) not in by:
            continue
        c = {r['net']: r['rho4'] for r in by[(ctrl, 0.0)]}
        dd = np.array([r['rho4'] - c[r['net']] for r in rs if r['net'] in c and np.isfinite(r['rho4']) and np.isfinite(c[r['net']])])
        k = int((dd >= rl4.SEI).sum())
        pairs[f'{w}|{lev}'] = dict(control=ctrl, n=len(dd), splits=k, rate=k / len(dd), cp95=_cp(k, len(dd)),
                                   drho4=_mean_ci(dd))
    out['split_rule_single_checkpoint'] = pairs
    sp = {}
    for f in sorted(d.glob('split_*.jsonl')):
        rs = [json.loads(line) for line in open(f)]
        if not rs:
            continue
        P = rs[0]['planted_step']
        t = [r['split_time'] for r in rs]
        n = len(t)
        sp[f.stem] = dict(world=rs[0]['world'], ctrl=rs[0]['ctrl'], post=rs[0]['post'], planted_step=P, n=n,
                          exact=sum(x == P for x in t), earlier=sum(x is not None and x < P for x in t),
                          later=sum(x is not None and x > P for x in t), never=sum(x is None for x in t),
                          split_times=t,
                          drho4_post=_mean_ci([v for r in rs for v in r['drho4'][r['kstar']:]]),
                          drho4_pre=_mean_ci([v for r in rs for v in r['drho4'][:r['kstar']]]))
    out['split_time'] = sp
    f = d / 'summary.json'
    with _open_new(f) as fh:
        json.dump(out, fh, indent=1)
    print(f)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('levels', 'split'):
        p = sub.add_parser(name)
        p.add_argument('--cache-dir', required=True)
        p.add_argument('--world', required=True)
        p.add_argument('--set', default=SET)
        p.add_argument('--n-nets', type=int, required=True)
        p.add_argument('--out', required=True)
    sub.choices['levels'].add_argument('--levels', type=float, nargs='+', required=True)
    sub.choices['split'].add_argument('--ctrl', required=True)
    sub.choices['split'].add_argument('--post', type=float, required=True)
    sub.choices['split'].add_argument('--kstar', type=int, required=True)
    p = sub.add_parser('summary')
    p.add_argument('--dir', required=True)
    p.add_argument('--pairs', type=json.loads, default=None, help='JSON {world: control world} for the hit rate')
    a = ap.parse_args(argv)
    dict(levels=cmd_levels, split=cmd_split, summary=cmd_summary)[a.cmd](a)


if __name__ == '__main__':
    main()
