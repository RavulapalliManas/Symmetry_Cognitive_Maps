#!/usr/bin/env python3
"""Workstream Q scoring (after frozen.json). Stages q3, q1, q2: read the per-network files, count denominators from them, write
Q/score_q3.json, score_q1.json, score_q2.json. Peak memory: one network's anchor arrays (270,000 x 4 B x 8) at a time, under 0.5 GB."""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.objective_or_search import stats as q  # noqa: E402

Q = Path('~/symm/results/project7/coverage_20261124/Q').expanduser()
EPS = 1e-12
LAGB = dict(le10=(0, 10), l11_20=(11, 20), gt20=(21, 999))
KEY = re.compile(r'(r[35])_(\w+?)_s(\d+)_c(\w+)')
NB = 500


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
    return o


def put(name, doc):
    f = Q / name
    if f.exists():
        raise FileExistsError(f)
    f.write_text(json.dumps(_clean(doc | dict(frozen_sha=__import__('hashlib').sha256((Q / 'frozen.json').read_bytes()).hexdigest(),
                                              utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))), indent=1))
    print('wrote', f)


def rooms_files():
    out = {}
    for p in sorted((Q / 'rooms').glob('*.json')):
        run, arm, seed, step = KEY.fullmatch(p.stem).groups()
        out[(run, arm, int(seed), step)] = p.with_suffix('.npz')
    return out


def step_sets(b):
    kn = b['known'].astype(bool)
    roll, pol = kn & (b['Va'] > EPS), kn & (b['Vp'] > EPS)
    room = b['room'] < 2
    s = dict(roll=roll, pol=pol, rest_roll=kn & ~roll, rest_pol=kn & ~pol, pol_only=pol & ~roll, known=kn, unknown=room & ~kn, outside=~room)
    for nm, (lo, hi) in LAGB.items():
        s[f'roll_{nm}'] = roll & (b['lag'] >= lo) & (b['lag'] <= hi)
        s[f'pol_{nm}'] = pol & (b['lag'] >= lo) & (b['lag'] <= hi)
    s['roll_gt10'] = roll & (b['lag'] > 10)
    s['pol_gt10'] = pol & (b['lag'] > 10)
    return s


def paired(vals, arm, base, seeds):
    d = [vals[(arm, s)] - vals[(base, s)] for s in seeds if (arm, s) in vals and (base, s) in vals]
    return q.t_int(d) | dict(per_seed=d)


def stage_q3():
    b = dict(np.load(Q / 'rooms_bank.npz'))
    bj = json.loads((Q / 'rooms_bank.json').read_text())
    sets = step_sets(b)
    files = rooms_files()
    aff = b['Eix']
    lag_aff = b['lag'][aff]
    ob = {nm: dict(n_steps=int(m.sum()), n_paths=int(len(np.unique(b['path'][m]))), lE=float(b['lE'][m].mean()) if m.any() else None,
                   lF=float(b['lF'][m].mean()) if m.any() else None) for nm, m in sets.items()}
    for v in ob.values():
        v['V'] = None if v['lE'] is None else v['lF'] - v['lE']
    # whole-training-loss weights from paths read whole (the shares of step classes), known steps all included
    share_known = bj['counts']['known'] / bj['counts']['all_anchor_steps']
    oth = ~sets['known']
    masks = dict(sets)
    rows, boot_se = [], []
    rng = np.random.default_rng(0)
    for (run, arm, seed, step), f in files.items():
        z = np.load(f)
        r = dict(run=run, arm=arm, seed=seed, step=step)
        for mode in ('clean', 'trained'):
            if f'{mode}_l5' not in z:
                continue
            l5, l0 = z[f'{mode}_l5'], z[f'{mode}_l0']
            lt = (l0 + 5 * l5) / 6
            for nm, m in masks.items():
                r[f'{mode}.l5.{nm}'] = float(l5[m].mean())
                r[f'{mode}.l0.{nm}'] = float(l0[m].mean())
            r[f'{mode}.train_loss.all'] = float(share_known * lt[sets['known']].mean() + (1 - share_known) * lt[oth].mean())
            r[f'{mode}.l5.all'] = float(share_known * l5[sets['known']].mean() + (1 - share_known) * l5[oth].mean())
            pD, DD = z[f'{mode}_pD'], z['DD']
            for nm, (lo, hi) in {**LAGB, 'all': (0, 999), 'gt10': (11, 999)}.items():
                k = (lag_aff >= lo) & (lag_aff <= hi)
                G, C = q.room_part(pD[k], DD[k])
                r[f'{mode}.G.{nm}'], r[f'{mode}.C.{nm}'] = G, C
                # loss per step along D (the room part) and the rest of the five-view loss at the same steps
                l_room = float((DD[k] * (1 - pD[k] / DD[k]) ** 2).mean() / 735)
                r[f'{mode}.lroom.{nm}'] = l_room
                r[f'{mode}.lorth.{nm}'] = float(l5[aff[k]].mean() - l_room)
            if step == 'final' and mode == 'clean':
                # whole-path bootstrap of the five-view loss on roll steps, and of G
                m = np.flatnonzero(sets['roll']); pth = b['path'][m]
                u, inv = np.unique(pth, return_inverse=True)
                num = np.bincount(inv, l5[m]); cnt = np.bincount(inv)
                w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), NB)
                boot_se.append(dict(run=run, arm=arm, seed=seed, l5_roll=float(num.sum() / cnt.sum()), se=float(((w @ num) / (w @ cnt)).std())))
        rows.append(r)
    res = dict(observer=ob, counts=bj['counts'], n_affected=len(aff), n_networks=len(rows), boot=boot_se, rows=rows,
               y_is_exact_prediction=float(np.abs(np.load(next(iter(files.values())))['yD'] / np.load(next(iter(files.values())))['DD'] - 1).max()))
    cmp_ = {}
    steps = sorted({r['step'] for r in rows}, key=lambda s: 10 ** 9 if s == 'final' else int(s))
    metrics = [k for k in rows[0] if k not in ('run', 'arm', 'seed', 'step')]
    for run, arms in (('r3', ('roomaux', 't600')), ('r5', ('room_p008', 'room_p040', 'room_p200', 'roomaux'))):
        for step in steps:
            rr = [r for r in rows if r['run'] == run and r['step'] == step]
            if not rr:
                continue
            for met in metrics:
                vals = {(r['arm'], r['seed']): r[met] for r in rr if met in r}
                if not vals:
                    continue
                seeds = sorted({s for _, s in vals})
                for arm in arms:
                    p = paired(vals, arm, 'base_tr', seeds)
                    if p['n'] >= 2:
                        base = q.t_int([v for (a, s), v in vals.items() if a == 'base_tr'])
                        own = q.t_int([v for (a, s), v in vals.items() if a == arm])
                        cmp_[f'{run}|{step}|{met}|{arm}'] = dict(diff=p, base=base, arm=own)
    put('score_q3.json', res | dict(comparisons=cmp_))


def rooms_curve(f, b, sub, ws):
    z = np.load(f)
    out = {}
    for nm, dv, ix in (('', z['dv'], sub), ('w', z['dvw'], ws)):
        room, lag, path = b['room'][ix], b['lag'][ix].astype(float), b['path'][ix]
        cor = ((dv > 0) == (room == 1)).astype(float)
        L, n, k = q.cells(lag, cor, path, cls=room)
        s = q.curve_summary(L, n, k, with_heldout=nm == '')
        s['curve'] = dict(lag=L.tolist(), n=n.tolist(), acc=(k / n).round(4).tolist(), d=q.z2d(k / n, n).round(3).tolist())
        if nm == '':
            s['gauss'] = q.gauss_check(lag, dv * (room * 2.0 - 1), cor)
            j = lag >= 21
            s['acc_lag_ge21'] = float(cor[j].mean()); s['n_lag_ge21'] = int(j.sum())
        out[nm] = s
    return out[''] | dict(windowed={k: v for k, v in out['w'].items()}, gate=q.gate(out[''], out['w']))


def stage_q1():
    from project7_retention.analysis.objective_or_search import rooms_net as rn
    from project7_retention.analysis.objective_or_search.y3_planted import curve
    b = dict(np.load(Q / 'rooms_bank.npz'))
    sub = rn.decode_subset(b)
    ws = rn.window_subset(b)[0]
    rows = []
    for (run, arm, seed, step), f in rooms_files().items():
        rows.append(dict(fam='rooms', run=run, arm=arm, seed=seed, step=step) | rooms_curve(f, b, sub, ws))
        print(run, arm, seed, step, flush=True)
    for p in sorted((Q / 'y3').glob('*_c*.json')):
        m = re.fullmatch(r'(orig|L|E)_(y3_\w+)_s(\d+)_c(\d+)', p.stem)
        tag = m[2]
        te = np.load(Q / 'y3' / f'bank_{tag}.npz')['test']
        z = np.load(p.with_suffix('.npz'))
        marg = z['margins']
        L, n, k = curve(marg, te)
        prof = int(m[4]) in (0, 80000)
        s = q.curve_summary(L, n, k, with_profile=prof)
        if prof:
            sw = q.curve_summary(*curve(z['margins_w'], te), with_profile=prof, with_heldout=False)
            s['windowed'] = sw
            s['gate'] = q.gate(s, sw)
        s['gauss'] = q.gauss_check(te[:, 2], marg[:, 0], (marg[:, 0] > 0).astype(float), edges=((1, 4), (5, 8), (9, 16), (17, 40)))
        acc = k / n
        s['curve'] = dict(lag=L.tolist(), n=n.tolist(), acc=acc.round(4).tolist(), d=q.z2d(acc, n).round(3).tolist())
        for nm, lo, hi in (('d1_5', 1, 5), ('d6_15', 6, 15), ('d16_30', 16, 30)):
            j = (L >= lo) & (L <= hi)
            s[nm] = float(q.z2d(acc[j], n[j]).mean()) if j.any() else np.nan
        rows.append(dict(fam='y3', run=tag, arm=m[1], seed=int(m[3]), step=m[4]) | s)
        print(p.stem, flush=True)
    res = dict(n_rows=len(rows), rows=rows)
    # summaries: mean over networks of log A, log T (identified only, with counts), d first, beta, held-out winner counts
    tabs = {}
    for fam, run, arm, step in sorted({(r['fam'], r['run'], r['arm'], r['step']) for r in rows}):
        rr = [r for r in rows if (r['fam'], r['run'], r['arm'], r['step']) == (fam, run, arm, step)]
        idn = [r for r in rr if r['T_identified'] and r['n_informative_cells'] >= 3]
        cert = [r for r in rr if r.get('gate', {}).get('certified')]
        tabs[f'{fam}|{run}|{arm}|{step}'] = dict(
            n=len(rr), n_T_identified=len(idn), n_certified=len(cert), gate_ratio=q.t_int([r['gate']['ratio'] for r in rr if 'gate' in r]), logT_cert=q.t_int([np.log(r['T']) for r in cert]), logA_cert=q.t_int([np.log(r['A']) for r in cert]), logT_windowed=q.t_int([np.log(r['windowed']['T']) for r in idn if 'windowed' in r and r['windowed']['T_identified']]), T_hi=[r['T_hi'] for r in rr], n_unresolved=sum(r['n_informative_cells'] < 3 for r in rr),
            logA=q.t_int([np.log(r['A']) for r in idn]), logT=q.t_int([np.log(r['T']) for r in idn]), T_lo=[r['T_lo'] for r in rr],
            lag_first=sorted({r['lag_first'] for r in rr}), lag_last=sorted({r['lag_last'] for r in rr}), d_first=q.t_int([r['d_first'] for r in rr]),
            acc_first=q.t_int([r['acc_first'] for r in rr]), n_first_saturated=sum(r['d_first_saturated'] for r in rr),
            beta=q.t_int([r['beta'] for r in idn]), ho_best={m: sum(r['ho_best'] == m for r in rr) for m in ('probit_exp', 'probit_pow', 'acc_exp')},
            ho_dev={m: q.t_int([r[f'ho_dev_{m}'] for r in rr]) for m in ('probit_exp', 'probit_pow', 'acc_exp')},
            ho_rmse={m: q.t_int([r[f'ho_rmse_{m}'] for r in rr]) for m in ('probit_exp', 'probit_pow', 'acc_exp')},
            acc21=q.t_int([r['acc_lag_ge21'] for r in rr]) if fam == 'rooms' else None)
    res['tables'] = tabs
    # paired differences of log T, log A (both identified) and d first
    prs = {}
    for fam, run, base, arms in (('rooms', 'r3', 'base_tr', ('roomaux', 't600')), ('rooms', 'r5', 'base_tr', ('room_p008', 'room_p040', 'room_p200', 'roomaux')),
                                 ('y3', 'y3_wall_n1_r1', 'orig', ('L', 'E')), ('y3', 'y3_odour_n1_r1', 'orig', ('L',))):
        step = 'final' if fam == 'rooms' else '80000'
        idx = {(r['arm'], r['seed']): r for r in rows if r['fam'] == fam and r['run'] == run and r['step'] == step}
        for arm in arms:
            o = {}
            for nm, f in (('logA', lambda r: np.log(r['A'])), ('logT', lambda r: np.log(r['T'])), ('d_first', lambda r: r['d_first'])):
                d = [f(idx[(arm, s)]) - f(idx[(base, s)]) for s in sorted({k[1] for k in idx}) if (arm, s) in idx and (base, s) in idx
                     and (nm == 'd_first' or all(idx[(a, s)]['T_identified'] and idx[(a, s)]['n_informative_cells'] >= 3 for a in (arm, base)))]
                o[nm] = q.t_int(d) | dict(per_seed=d)
            prs[f'{fam}|{run}|{arm}'] = o
    put('score_q1.json', res | dict(paired=prs))


def gains(arm, tag, seed, A, mo, cm, nc):
    from project7_retention.analysis.manifold import belief_modes as bm
    from project7_retention.analysis.manifold.belief_modes_followup import STEPS
    out = []
    for st in STEPS:
        p = A / 'followup/nets_traj' / f'{arm}_{tag}_s{seed}_c{st}.npz'
        if not p.exists():
            p = A / 'nets2' / f'{arm}_{tag}_s{seed}_c{st}.npz'
        z = np.load(p)
        g = bm.gain(z['num3'], z['den3'])
        out.append([np.mean(g[cm]), np.mean(g[nc])])
    return np.array(out)


def stage_q2():
    from project7_retention.analysis.manifold import belief_modes as bm
    from project7_retention.analysis.manifold.belief_modes_followup import STEPS
    A = Path('~/symm/results/project7/manifold_20261123/A').expanduser()
    q1 = json.loads((Q / 'score_q1.json').read_text())
    res = {}
    for tag in ('y3_wall_n1_r1', 'y3_odour_n1_r1'):
        mo = dict(np.load(A / f'modes_{tag}.npz'))
        share = bm.cue_share(mo['U3'], mo['cue'].shape[0], mo['cue'])
        s2 = mo['s2_3']
        keep = s2 >= 1e-4 * s2.sum()
        cm, nc = keep & (share >= 0.2), keep & (share < 0.05)
        X, Y = (np.stack([gains(arm, tag, s, A, mo, cm, nc) for s in range(23, 32)]) for arm in ('orig', 'L'))
        o = dict(n_orig=len(X), n_L=len(Y), n_cue_modes=int(cm.sum()), n_noncue_modes=int(nc.sum()), steps=list(STEPS), orig_mean=X.mean(0), L_mean=Y.mean(0))
        for nm, f in (('cue', [0]), ('noncue', [1]), ('both', [0, 1])):
            o[nm] = q.rescale_test(STEPS, X[..., f], Y[..., f], 200)
        # level at 80,000 and the largest original level the data reach
        o['final'] = dict(orig=[q.t_int(X[:, -1, i]) for i in (0, 1)], L=[q.t_int(Y[:, -1, i]) for i in (0, 1)])
        # decoder-based
        idx = {(r['arm'], r['seed'], int(r['step'])): r for r in q1['rows'] if r['fam'] == 'y3' and r['run'] == tag}
        st_ = sorted({k[2] for k in idx if k[0] == 'L' and k[2] > 0})
        met = ('d1_5', 'd6_15', 'd16_30')
        Xd, Yd = (np.array([[[idx[(arm, s, t)][m] for m in met] for t in st_] for s in range(23, 32)], float) for arm in ('orig', 'L'))
        o['dec_steps'] = st_
        for nm, f in (('d1_5', [0]), ('d6_15', [1]), ('d16_30', [2]), ('all', [0, 1, 2])):
            o['dec_' + nm] = q.rescale_test(st_, Xd[..., f], Yd[..., f], 200)
        o['dec_mean'] = dict(orig=Xd.mean(0), L=Yd.mean(0))
        # time-free plane: (d1_5, log T) when T is finite, over checkpoints
        plane = {}
        for arm in ('orig', 'L'):
            plane[arm] = [[q.t_int([idx[(arm, s, t)]['d1_5'] for s in range(23, 32)]), q.t_int([np.log(idx[(arm, s, t)]['T']) for s in range(23, 32)]),
                           q.t_int([np.log(idx[(arm, s, t)]['A']) for s in range(23, 32)])] for t in st_]
        o['plane'] = plane
        ratio = {arm: [q.t_int([idx[(arm, s, t)]['d16_30'] / idx[(arm, s, t)]['d1_5'] for s in range(23, 32)]) for t in st_] for arm in ('orig', 'L')}
        o['hold_over_write'] = ratio
        res[tag] = o
        print(tag, {k: o[k] for k in ('cue', 'noncue', 'both', 'dec_all')}, flush=True)
    put('score_q2.json', dict(worlds=_clean({k: {a: (v.tolist() if isinstance(v, np.ndarray) else v) for a, v in o.items()} for k, o in res.items()})))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=('q3', 'q1', 'q2'))
    dict(q3=stage_q3, q1=stage_q1, q2=stage_q2)[ap.parse_args().stage]()
