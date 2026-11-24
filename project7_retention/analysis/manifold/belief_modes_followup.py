#!/usr/bin/env python3
"""Follow-up of analysis A (EXPERIMENT_LEDGER.md section 39; followup/followup_design.json, written first). F1: per-mode learning clock.
F2: optimiser state and gradient replay. CPU only, no training; imports the frozen belief_modes.py unchanged.

  traj    one network's gains at one checkpoint (belief_modes.stage_net with the decoders replaced by a stub)
  f1      T_i (censored), lognormal AFT on log value and age, arm shifts
  f2a     sqrt(square_avg) ratios from the resume files
  f2b     gradient replay at saved checkpoints (one network, one checkpoint)
  f2agg   aggregate f2b parts

Peak memory: traj as stage_net; f2a one resume file at a time (80 MB); f2b: 8 paths x 200 steps x 500 units with BPTT over 200 steps and
32 anchors x 5 rollout steps, about 1.2 GB per process, running sums of two 400k-parameter gradients.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.manifold import belief_modes as bm  # noqa: E402

STEPS = (1133, 1818, 2918, 4683, 7516, 12061, 19356, 31063, 49850, 80000)
CUE_STEPS = (252, 399, 633, 1004, 1591, 2523, 4000, 6342, 10055, 15942, 25275, 40073, 63535, 80000)
R_ = Path('~/symm/results/project7').expanduser()
H_ = dict(y3_wall_n1_r1='054a9afd6f04de86', y3_odour_n1_r1='992ea876563cbcb0')


def run_dir(arm, world, s):
    if arm == 'L':
        return R_ / ('gpu_mirror_61781421/runs/Y3_loss_arms_L/Y3/' + ('9f90e9a1e091ccb0' if 'wall' in world else 'bf6c7abc387718c2')) / f'seed_{s}'
    if arm == 'E':
        return R_ / f'gpu_mirror_61781421/runs/Y3_loss_arms_E/Y3/7ebe1f8cd18019c2/seed_{s}'
    pre = (('gpu_mirror_61665755' if 'wall' in world else 'gpu_mirror_61665759') + '/runs/Y3/' if s <= 24 else
           'gpu_mirror_61781406/runs/cohortA/Y3/Y3/' if s <= 29 else 'gpu_mirror_61781421/runs/Y3_s30_31/Y3/')
    return R_ / f'{pre}{H_[world]}' / f'seed_{s}'


# ================================================================ F1 statistics
def first_crossing(steps, g, thr):
    """(log T, status) per mode: status 0 observed (log-interpolated), 1 right-censored at the last step, -1 left-censored at the first."""
    steps = np.asarray(steps, float)
    ls = np.log(steps)
    T, st = np.empty(g.shape[1]), np.zeros(g.shape[1], int)
    for i in range(g.shape[1]):
        up = np.flatnonzero(g[:, i] >= thr)
        if not len(up):
            T[i], st[i] = ls[-1], 1
        elif up[0] == 0:
            T[i], st[i] = ls[0], -1
        else:
            k = up[0]
            f = (thr - g[k - 1, i]) / (g[k, i] - g[k - 1, i])
            T[i] = ls[k - 1] + f * (ls[k] - ls[k - 1])
    return T, st


def aft(y, st, X, w=None):
    """Censored lognormal regression by maximum likelihood (y = log T, st as first_crossing; X without intercept). Returns coefficients
    (intercept, *X columns, log sigma)."""
    from scipy.optimize import minimize
    from scipy.stats import norm
    A = np.column_stack([np.ones(len(y)), X]) if X is not None else np.ones((len(y), 1))
    mu_, sd_ = A.mean(0), A.std(0)
    sd_[0], mu_[0] = 1, 0
    sd_[sd_ == 0] = 1
    Z = (A - mu_) / sd_                                              # standardised columns
    Z[:, 0] = 1
    w = np.ones(len(y)) if w is None else w
    ob, rc, lc = st == 0, st == 1, st == -1
    b0 = np.zeros(Z.shape[1]); b0[0] = y.mean()

    def nll(p):
        m, s = Z @ p[:-1], np.exp(p[-1])
        r = (y - m) / s
        L = np.zeros(len(y)); dm = np.zeros(len(y)); ds = np.zeros(len(y))
        L[ob] = -0.5 * r[ob] ** 2 - p[-1]
        dm[ob], ds[ob] = r[ob] / s, r[ob] ** 2 - 1
        if rc.any():
            L[rc] = norm.logsf(r[rc]); h = np.exp(norm.logpdf(r[rc]) - L[rc])
            dm[rc], ds[rc] = h / s, h * r[rc]
        if lc.any():
            L[lc] = norm.logcdf(r[lc]); h = np.exp(norm.logpdf(r[lc]) - L[lc])
            dm[lc], ds[lc] = -h / s, -h * r[lc]
        return -(w * L).sum(), -np.r_[Z.T @ (w * dm), (w * ds).sum()]
    p0 = np.r_[b0, np.log(y.std() + 1e-2)]
    r = minimize(nll, p0, jac=True, method='BFGS')
    if not np.all(np.isfinite(r.x)):
        return np.full(len(p0), np.nan)
    b = r.x[:-1].copy()
    b[1:] = b[1:] / sd_[1:]
    b[0] = r.x[0] - (b[1:] * mu_[1:]).sum()
    return np.r_[b, r.x[-1]]


def t_int(v):
    return bm.t_interval(v)


# ================================================================ traj
def stage_traj(a):
    bm.decode = lambda hf, zf, ht, zt, seed, epochs=12: (np.zeros(zf.shape[1]), np.zeros(zf.shape[1]))
    from project7_retention.analysis.weights import arm_latch as al
    al.patch(a.arm_e)
    bm.stage_net(argparse.Namespace(out=a.out, nets='followup/nets_traj', name=a.name, tag=a.tag, checkpoint=a.checkpoint, arm_e=a.arm_e,
                                    chunk=20, n_paths=0))


def traj_jobs(A):
    have = {p.stem for d in ('nets2', 'nets_post', 'followup/nets_traj') for p in (A / d).glob('*.json')}
    jobs = []
    for tag in H_:
        for arm in ('orig', 'L', 'E') if 'wall' in tag else ('orig', 'L'):
            for s in range(20, 32):
                for st in STEPS:
                    n = f'{arm}_{tag}_s{s}_c{st}'
                    if n not in have:
                        jobs.append((n, tag, run_dir(arm, tag, s) / f'ckpt_{st}.pt', '--arm-e' if arm == 'E' else ''))
    for s in range(20, 23):
        for st in (160000, 320000):
            for tag in H_:
                n = f'ext_{tag}_s{s}_c{st}'
                if n not in have:
                    raise SystemExit(f'{n} expected in nets_post')
    for s in range(0, 5):
        for st in CUE_STEPS:
            n = f'orig_cue_delay_10_s{s}_c{st}'
            if n not in have:
                jobs.append((n, 'cue_delay_10', R_ / f'gpu_mirror_61647713/runs/A3/103555ed7abcc60e/seed_{s:02d}/ckpt_{st}.pt', ''))
    for n, t, c, x in jobs:
        if not c.exists():
            raise SystemExit(f'missing {c}')
        print(f'{n} traj --name {n} --tag {t} --checkpoint {c} {x}'.strip())


def load_gain(A, name, v='3'):
    for d in ('nets2', 'nets_post', 'followup/nets_traj'):
        f = A / d / f'{name}.npz'
        if f.exists():
            z = np.load(f)
            return bm.gain(z['num' + v], z['den' + v])
    raise FileNotFoundError(name)


# ================================================================ F1
def fit_net(T, st, lam, age, cue, drop_cue):
    k = np.ones(len(lam), bool) if not drop_cue else ~cue
    return aft(T[k], st[k], np.column_stack([np.log(lam[k]), age[k]]))


def stage_f1(a):
    A = Path(a.out)
    fo = A / 'followup' / 'f1.json'
    if fo.exists():
        raise FileExistsError(fo)
    res = {}
    for tag in list(H_) + ['cue_delay_10']:
        b = bm.basis(A, tag, '3')
        ok = np.flatnonzero(b['ok'])
        lam = b['lam'](np.ones(b['D']))[ok]
        age = b['age'][ok].copy()
        age[~np.isfinite(age)] = np.nanmax(age[np.isfinite(age)])
        share = b['share'][ok]
        cue = share >= 0.2
        steps = STEPS if tag in H_ else CUE_STEPS
        seeds = range(20, 32) if tag in H_ else range(0, 5)
        arms = ('orig', 'L', 'E') if 'wall' in tag else ('orig', 'L') if tag in H_ else ('orig',)
        G = {}
        for arm in arms:
            for s in seeds:
                G[arm, s] = np.stack([load_gain(A, f'{arm}_{tag}_s{s}_c{st}')[ok] for st in steps])
        W = dict(n_modes=len(ok), n_cue=int(cue.sum()), age_iqr=np.percentile(age, [0, 25, 50, 75, 100]).tolist(),
                 age_noncue_iqr=np.percentile(age[share < .05], [0, 25, 50, 75, 100]).tolist() if (share < .05).any() else None,
                 corr_loglam_age=float(np.corrcoef(np.log(lam), age)[0, 1]), steps=list(steps), seeds=list(seeds))
        W['vif'] = float(1 / (1 - W['corr_loglam_age'] ** 2))
        nc = ~cue
        W['corr_loglam_age_noncue'] = float(np.corrcoef(np.log(lam[nc]), age[nc])[0, 1]) if nc.sum() > 3 and age[nc].std() > 0 else None
        for thr in (0.5, 0.3):
            TT = {k: first_crossing(steps, g, thr) for k, g in G.items()}
            out = dict(counts={arm: dict(observed=int(sum((TT[arm, s][1] == 0).sum() for s in seeds)), right=int(sum((TT[arm, s][1] == 1).sum() for s in seeds)),
                                         left=int(sum((TT[arm, s][1] == -1).sum() for s in seeds)),
                                         non_monotone=int(sum((np.diff(G[arm, s], axis=0) < -0.05).any(0).sum() for s in seeds))) for arm in arms})
            for lab, drop in (('all', False), ('cue_out', True)):
                if drop and not cue.any():
                    continue
                F = np.stack([fit_net(*TT['orig', s], lam, age, cue, drop) for s in seeds])       # (a, b, c, log sigma)
                r = dict(b=t_int(F[:, 1]), c=t_int(F[:, 2]), b_sd_seeds=float(F[:, 1].std(ddof=1)), n_fail=int(np.isnan(F[:, 1]).sum()))
                rng = np.random.default_rng(7)
                kk = np.flatnonzero(~cue) if drop else np.arange(len(lam))
                Lg, Ag = np.log(lam), age
                bins_a = np.digitize(Ag[kk], np.quantile(Ag[kk], [1 / 3, 2 / 3])) if Ag[kk].std() > 0 else np.zeros(len(kk), int)
                bins_v = np.digitize(Lg[kk], np.quantile(Lg[kk], [1 / 3, 2 / 3]))
                nb, ncol = [], []
                for _ in range(a.n_perm):
                    L2, A2 = Lg.copy(), Ag.copy()
                    for bb in np.unique(bins_a):
                        ix = kk[bins_a == bb]
                        L2[ix] = Lg[rng.permutation(ix)]
                    for bb in np.unique(bins_v):
                        ix = kk[bins_v == bb]
                        A2[ix] = Ag[rng.permutation(ix)]
                    nb.append(np.nanmean([fit_net(*TT['orig', s], np.exp(L2), Ag, cue, drop)[1] for s in seeds]))
                    ncol.append(np.nanmean([fit_net(*TT['orig', s], lam, A2, cue, drop)[2] for s in seeds]))
                nb, ncol = np.array(nb), np.array(ncol)
                r['b_null_p_neg'] = float((1 + (nb <= np.nanmean(F[:, 1])).sum()) / (1 + len(nb)))
                r['c_null_p_pos'] = float((1 + (ncol >= np.nanmean(F[:, 2])).sum()) / (1 + len(ncol)))
                r['b_null_mean_sd'], r['c_null_mean_sd'] = [float(nb.mean()), float(nb.std())], [float(ncol.mean()), float(ncol.std())]
                out[lab] = r
            # arms
            if 'L' in arms:
                dl = {arm: np.log(b['lam'](bm.arm_weights(A, arm, tag, b['D']))[ok] / lam) for arm in arms[1:]}
                ar = {}
                for arm in arms[1:]:
                    def pooled(sds, sel, slope):
                        ys, ss, X, g_ = [], [], [], []
                        for s in sds:
                            for ai, nm in enumerate(('orig', arm)):
                                T, c_ = TT[nm, s]
                                ys.append(T[sel]); ss.append(c_[sel])
                                M = np.zeros((sel.sum(), sel.sum())); np.fill_diagonal(M, 1)
                                X.append(np.column_stack([M[:, 1:], np.tile(np.full(sel.sum(), ai, float)[:, None], 1),
                                                          (ai * dl[arm][sel])[:, None] if slope else np.zeros((sel.sum(), 0)),
                                                          np.tile([float(s == q) for q in sds[1:]], (sel.sum(), 1))]))
                        f = aft(np.concatenate(ys), np.concatenate(ss), np.concatenate(X))
                        k0 = sel.sum() - 1
                        return f[1 + k0], (f[2 + k0] if slope else np.nan)
                    sets = dict(noncue_only=(share < .05, False), all_modes=(np.ones(len(lam), bool), True), cue_only=(cue, False))
                    ar_ = {}
                    for lab, (sel, sl) in sets.items():
                        if sel.sum() < 3:
                            continue
                        off, slo = pooled(list(seeds), sel, sl)
                        rng = np.random.default_rng(8)
                        bs = []
                        for _ in range(a.n_boot):
                            sd_ = list(rng.choice(list(seeds), len(list(seeds))))
                            bs.append(_safe(pooled, sd_, sel, sl))
                        bs = np.array(bs, float)
                        ar_[lab] = dict(offset=float(off), offset_boot=np.nanpercentile(bs[:, 0], [2.5, 97.5]).tolist(), factor=float(np.exp(off)),
                                        slope=float(slo), slope_boot=np.nanpercentile(bs[:, 1], [2.5, 97.5]).tolist() if sl else None,
                                        n_modes=int(sel.sum()), dl_range=[float(dl[arm][sel].min()), float(dl[arm][sel].max())], n_boot_fail=int(np.isnan(bs[:, 0]).sum()))
                    # direct pairs, uncensored in both
                    pd_ = []
                    for s in seeds:
                        T0, c0 = TT['orig', s]; T1, c1 = TT[arm, s]
                        both = (c0 == 0) & (c1 == 0)
                        pd_.append([(T1 - T0)[both & (share < .05)].mean() if (both & (share < .05)).any() else np.nan,
                                    (T1 - T0)[both & cue].mean() if (both & cue).any() else np.nan, int((both & (share < .05)).sum())])
                    pd_ = np.array(pd_, float)
                    ar_['direct_pairs_noncue'] = t_int(pd_[:, 0]); ar_['direct_pairs_cue'] = t_int(pd_[:, 1])
                    ar_['direct_pairs_noncue_n_modes_per_seed'] = pd_[:, 2].tolist()
                    ar[arm] = ar_
                out['arms'] = ar
            W[f'thr{thr}'] = out
        # extension (seeds 20-22, orig): T beyond 80k
        if tag in H_:
            ext = {}
            for thr in (0.5, 0.3):
                F = []
                for s in (20, 21, 22):
                    g = np.vstack([G['orig', s], np.stack([load_gain(A, f'ext_{tag}_s{s}_c{st}')[ok] for st in (160000, 320000)])])
                    T, st_ = first_crossing(list(STEPS) + [160000, 320000], g, thr)
                    F.append(fit_net(T, st_, lam, age, cue, False))
                F = np.stack(F)
                ext[f'thr{thr}'] = dict(b=t_int(F[:, 1]), c=t_int(F[:, 2]))
            W['extended_to_320k_seeds20_22'] = ext
        res[tag] = W
        print(tag, 'done', flush=True)
    from project7_retention.analysis.weights import jacobian_retention as jr
    with open(fo, 'x') as f:
        json.dump(jr._jsonable(res), f, indent=1)
    print('saved', fo)


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception:
        return (np.nan, np.nan)


# ================================================================ F2a
def resume_index():
    import torch
    idx = {}
    for f in sorted(set(glob.glob(str(R_ / 'gpu_mirror_6*/runs/Y3*/**/resume_*.pt'), recursive=True) + glob.glob(str(R_ / 'gpu_mirror_6*/runs/cohortA/Y3/Y3/resume_*.pt')))):
        if 'Y3b2' in f or '/T_' in f:
            continue
        s = torch.load(f, map_location='cpu', weights_only=False, mmap=False)
        kind = 'L' if 'loss_arms_L' in f else 'E' if 'loss_arms_E' in f else 'orig'
        for i, (t, sd) in enumerate(s['nets']):
            if t in H_:
                idx[kind, t, sd] = (f, i, int(s['step']))
    return idx


def stage_f2a(a):
    import torch
    out = Path(a.out) / 'followup'
    fo = out / 'f2a.json'
    if fo.exists():
        raise FileExistsError(fo)
    idx = resume_index()
    cache = {}

    def v_of(key):
        f, i, step = idx[key]
        if f not in cache:
            cache.clear()
            cache[f] = torch.load(f, map_location='cpu', weights_only=False)['opt']['state']
        st = cache[f]
        return {k: st[j]['square_avg'][i].double().numpy() for j, k in ((0, 'W'), (1, 'W_in'), (2, 'W_out'), (3, 'bias'))}, step
    res = dict(index={f'{k[0]}:{k[1]}:s{k[2]}': [str(v[0]), v[1], v[2]] for k, v in idx.items() if k[2] in range(20, 32)}, rows=[])
    V = {}
    for tag, cue_w in (('y3_wall_n1_r1', 3), ('y3_odour_n1_r1', 2)):
        for arm in ('orig', 'L', 'E') if 'wall' in tag else ('orig', 'L'):
            for s in range(20, 32):
                if (arm, tag, s) in idx:
                    V[arm, tag, s] = v_of((arm, tag, s))[0]
        D = 147 + cue_w
        for arm in ('L', 'E') if 'wall' in tag else ('L',):
            for s in range(20, 32):
                if (arm, tag, s) not in V or ('orig', tag, s) not in V:
                    continue
                o, l = V['orig', tag, s], V[arm, tag, s]
                g = {}
                parts = dict(W=(lambda x: x['W']), bias=(lambda x: x['bias']), W_in_vision=(lambda x: x['W_in'][:, :147]),
                             W_in_cue=(lambda x: x['W_in'][:, 147:D]), W_in_action=(lambda x: x['W_in'][:, D:]),
                             W_out_vision=(lambda x: x['W_out'][:147]), W_out_cue=(lambda x: x['W_out'][147:D]))
                for nm, fn in parts.items():
                    a_, b_ = fn(o).ravel(), fn(l).ravel()
                    g[nm] = dict(rms_ratio=float(np.sqrt(b_.mean() / a_.mean())), median_elementwise=float(np.median(np.sqrt(b_ / np.maximum(a_, 1e-30)))),
                                 sqrt_v_orig_rms=float(np.sqrt(a_.mean())), share_below_10eps_orig=float((np.sqrt(a_) < 1e-5).mean()),
                                 share_below_10eps_arm=float((np.sqrt(b_) < 1e-5).mean()))
                res['rows'].append(dict(tag=tag, arm=arm, seed=s, parts=g))
    agg = {}
    for tag in H_:
        for arm in ('L', 'E'):
            rows = [r for r in res['rows'] if r['tag'] == tag and r['arm'] == arm]
            if rows:
                agg[f'{tag}:{arm}'] = {nm: dict(rms_ratio=t_int([r['parts'][nm]['rms_ratio'] for r in rows]),
                                               median_elementwise=t_int([r['parts'][nm]['median_elementwise'] for r in rows]),
                                               eps_share_orig=float(np.mean([r['parts'][nm]['share_below_10eps_orig'] for r in rows])),
                                               sqrt_v_rms_orig=float(np.mean([r['parts'][nm]['sqrt_v_orig_rms'] for r in rows]))) for nm in rows[0]['parts']}
    # reference: orig seed s+1 vs s (other seeds of one arm), the noise of a 20-step snapshot
    ref = {}
    for tag in H_:
        rows = []
        for s in range(20, 31):
            if ('orig', tag, s) in V and ('orig', tag, s + 1) in V:
                o, l = V['orig', tag, s], V['orig', tag, s + 1]
                rows.append({nm: float(np.sqrt(l[nm2].mean() / o[nm2].mean())) for nm, nm2 in (('W', 'W'), ('W_in', 'W_in'), ('W_out', 'W_out'), ('bias', 'bias'))})
        ref[tag] = {k: t_int([r[k] for r in rows]) for k in rows[0]}
    res['aggregate'], res['seed_to_seed_reference'] = agg, ref
    with open(fo, 'x') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(dict(agg={k: {n: [round(v['rms_ratio']['mean'], 3), round(v['rms_ratio']['lo'], 3), round(v['rms_ratio']['hi'], 3), round(v['median_elementwise']['mean'], 3), round(v['eps_share_orig'], 3)] for n, v in d.items()} for k, d in agg.items()}, ref={k: {n: [round(x['mean'], 3), round(x['lo'], 3), round(x['hi'], 3)] for n, x in d.items()} for k, d in ref.items()}), indent=0))


# ================================================================ F2b
def stage_f2b(a):
    import torch
    out = Path(a.out) / 'followup' / 'f2b'
    out.mkdir(parents=True, exist_ok=True)
    fo = out / f'{a.arm}_{a.tag}_s{a.seed}_c{a.step}.json'
    if fo.exists():
        raise FileExistsError(fo)
    sys.path.insert(0, str(Path('~/symm/scratch/trees/V3y').expanduser()))
    torch.set_num_threads(4)
    from project7_retention.analysis.weights import arm_latch as al
    al.patch(a.arm == 'E')
    from project7_retention.training import bridge
    import importlib.util
    from project5_symmetry.training import ensemble as ens
    spec = importlib.util.spec_from_file_location('v3y_train', Path('~/symm/scratch/trees/V3y/project7_retention/training/train.py').expanduser())
    tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
    from project7_retention.analysis.interp import interp
    tw, w, latent, lay, exp = interp.world_of(a.tag)
    if a.arm == 'E':
        wrld = tw
    else:
        wrld = tw
    ck = run_dir(a.arm, a.tag, a.seed) / f'ckpt_{a.step}.pt'
    cfg = json.loads((ck.parent / 'config.json').read_text())
    obs_dim, act_dim = lay.obs_dim, lay.act_dim
    net = tr.build_net(obs_dim, act_dim, cfg['k'], cfg['hidden'], 0)
    st = torch.load(ck, map_location='cpu', weights_only=False)
    (net.core if hasattr(net, 'core') else net).load_state_dict(st['model'])
    core = net.core
    net.train()
    for nm, p in net.named_parameters():
        p.requires_grad_('core' in nm and nm.split('core.')[1] in ('W', 'W_in', 'W_out', 'bias') or nm in ('core.W', 'core.W_in', 'core.W_out', 'core.bias'))
    cw_L = np.array(bm.arm_weights(Path(a.out), 'L', a.tag, obs_dim), np.float64)
    cue = np.concatenate([np.full(c.width, c.kind != 'u8') for c in lay.obs])
    log = json.loads((ck.parent / 'training_log.json').read_text())
    P = {'W': core.W, 'W_in': core.W_in, 'W_out': core.W_out, 'bias': core.bias}
    for p in P.values():
        p.requires_grad_(True)
    cwE = torch.from_numpy(np.array(cfg.get('gain_w', np.ones(obs_dim)), np.float32))
    rows, sq = [], {}
    gstore = {k: [] for k in ('vis', 'cue')}
    tot_loss = []
    vis_mask = torch.from_numpy(~cue)
    cue_mask = torch.from_numpy(cue)
    acc = dict(vis=[], cue=[])
    torch.manual_seed(1234)
    n_b = a.n_batches
    g_vis_sum, g_cue_sum = None, None
    per = []
    for b_i in range(n_b):
        step = a.step - n_b + 1 + b_i                                    # the last batches before the checkpoint
        if step < 1:
            continue
        bt = bridge.online_batch(wrld, lay, cfg['batch_size'], cfg['path_len'], a.seed, step)
        u8, ex = bt['u8'], bt['extra']
        x = np.concatenate([v for v in ((None if u8 is None else u8.astype(np.float32) / 255.0), ex) if v is not None], -1).astype(np.float32)
        obs = torch.from_numpy(x[:, :])
        act = torch.from_numpy(np.asarray(bt['act'], np.float32))
        Tlen = act.shape[1]
        state, nm_, nr_, aidx = tr.draw_noise(None, cfg['batch_size'], Tlen, cfg['anchors'], cfg['k'], cfg['hidden'], 'cpu')
        out_ = net(obs, act, aidx, state, nm_, nr_)
        pred, target = out_[0], out_[1]
        se = (pred - target) ** 2
        cwl = torch.ones(obs_dim)
        lv = se.index_select(-1, vis_mask.nonzero()[:, 0]).sum(-1).mean() / obs_dim       # vision part of the mean over columns
        lc = se.index_select(-1, cue_mask.nonzero()[:, 0]).sum(-1).mean() / obs_dim
        gv = torch.autograd.grad(lv, list(P.values()), retain_graph=True)
        gc_w = {}
        lossc_col = [(se[..., j]).mean() / obs_dim for j in cue_mask.nonzero()[:, 0].tolist()]
        gcols = [torch.autograd.grad(l, list(P.values()), retain_graph=True) for l in lossc_col]
        # cue gradient under weights 1, L
        wl = cw_L[cue]
        gc1 = [sum(g[k] for g in gcols) for k in range(4)]
        gcL = [sum(float(wl[j]) * g[k] for j, g in enumerate(gcols)) for k in range(4)]
        own = 'L' if a.arm == 'L' else '1'
        G = {'vis': gv, 'cue1': gc1, 'cueL': gcL}
        nrm = lambda q: float(torch.sqrt(sum((x ** 2).sum() for x in q)))           # noqa: E731
        add = lambda p, q: [x + y for x, y in zip(p, q)]                             # noqa: E731
        g1, gL = add(gv, gc1), add(gv, gcL)
        cos = float(sum((x * y).sum() for x, y in zip(gv, gcL)) / (nrm(gv) * nrm(gcL) + 1e-30))
        cosW = float((gv[0] * gcL[0]).sum() / ((gv[0].norm() * gcL[0].norm()) + 1e-30))
        rows.append(dict(step=step, loss_unweighted=float(se.mean()), loss_own=float((se * torch.from_numpy(cw_L.astype(np.float32) if a.arm == 'L' else np.ones(obs_dim, np.float32))).mean()),
                         norm_vis=nrm(gv), norm_cue1=nrm(gc1), norm_cueL=nrm(gcL), norm_tot1=nrm(g1), norm_totL=nrm(gL), norm_vis_W=float(gv[0].norm()), norm_cueL_W=float(gcL[0].norm()),
                         cos_vis_cueL=cos, cos_vis_cueL_W=cosW))
        half = b_i % 2
        for nm, g in (('vis', gv), ('tot1', g1), ('totL', gL), ('cue1', gc1), ('cueL', gcL)):
            cl = [x.detach() for x in g]
            c1 = min(1.0, 1.0 / (nrm(cl) + 1e-6)) if nm in ('tot1', 'totL') else 1.0
            for k, x in zip(P, cl):
                d = sq.setdefault((nm, half, k), [torch.zeros_like(x, dtype=torch.float64), torch.zeros_like(x, dtype=torch.float64)])
                d[0] += x.double(); d[1] += (c1 * x.double()) ** 2
        del out_, pred, target, se, gcols
    n1 = len(rows)
    res = dict(arm=a.arm, tag=a.tag, seed=a.seed, step=a.step, n_batches=n1, rows=rows)
    ll = np.array(log['pred_loss']); ls = np.array(log['steps'])
    m = (ls > a.step - 2000) & (ls <= a.step)
    res['logged_loss'] = dict(mean=float(ll[m].mean()), sd=float(ll[m].std()), n=int(m.sum()))
    res['replay_loss_own_mean'] = float(np.mean([r['loss_own'] for r in rows])); res['replay_loss_unweighted_mean'] = float(np.mean([r['loss_unweighted'] for r in rows]))
    res['share_clipped'] = {k: float(np.mean([r['norm_' + k] > 1 for r in rows])) for k in ('tot1', 'totL')}
    # matched-network denominators and first-order vision speed (halves 0 and 1)
    sv = {}
    for nm in ('tot1', 'totL'):
        for k in P:
            V = (sq[nm, 0, k][1] + sq[nm, 1, k][1]) / n1
            sv[nm, k] = V
    res['sqrt_v_ratio_L_over_1'] = {k: float(torch.sqrt(sv['totL', k].mean() / sv['tot1', k].mean())) for k in P}
    vis_rows = list(range(147))
    for nm, ix in (('W_out_vision', vis_rows),):
        res['sqrt_v_ratio_L_over_1'][nm] = float(torch.sqrt(sv['totL', 'W_out'][ix].mean() / sv['tot1', 'W_out'][ix].mean()))
    res['median_elementwise_sqrt_v_ratio_L_over_1'] = {k: float(torch.sqrt(sv['totL', k] / sv['tot1', k].clamp_min(1e-30)).median()) for k in P}
    lrs = dict(W=8.944271909999159e-05, W_in=0.00016, W_out=8.944271909999159e-05, bias=0.0002)
    def speed(num_net, den, h1=0, h2=1):
        """- first-order vision-loss decrease per step: sum lr * gvis(half a) * g(half b) / sqrt(v_den)."""
        s = 0.0
        for k in P:
            gv_a, gv_b = sq['vis', 0, k][0] / max(1, (n1 + 1) // 2), sq['vis', 1, k][0] / max(1, n1 // 2)
            gt_a, gt_b = sq[num_net, 0, k][0] / max(1, (n1 + 1) // 2), sq[num_net, 1, k][0] / max(1, n1 // 2)
            d = torch.sqrt(sv[den, k]) + 1e-6
            s = s + lrs[k] * 0.5 * float(((gv_a * gt_b + gv_b * gt_a) / d).sum())
        return s
    res['vision_speed'] = dict(own_tot1_den1=speed('tot1', 'tot1'), L_totL_denL=speed('totL', 'totL'), vis_only_den1=speed('vis', 'tot1'), vis_only_denL=speed('vis', 'totL'),
                               cueL_cross_denL=speed('cueL', 'totL'), cue1_cross_den1=speed('cue1', 'tot1'))
    from project7_retention.analysis.weights import jacobian_retention as jr
    with open(fo, 'x') as f:
        json.dump(jr._jsonable(res), f, indent=1)
    print(fo.name, res['logged_loss'], round(res['replay_loss_own_mean'], 5), res['share_clipped'], {k: round(v, 3) for k, v in res['sqrt_v_ratio_L_over_1'].items()}, {k: f'{v:.3g}' for k, v in res['vision_speed'].items()}, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('traj', 'traj_jobs', 'f1', 'f2a', 'f2b'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag'); ap.add_argument('--checkpoint'); ap.add_argument('--name'); ap.add_argument('--arm', default='orig')
    ap.add_argument('--seed', type=int, default=20); ap.add_argument('--step', type=int, default=80000)
    ap.add_argument('--n-batches', type=int, default=24)
    ap.add_argument('--arm-e', action='store_true')
    ap.add_argument('--n-perm', type=int, default=300); ap.add_argument('--n-boot', type=int, default=100)
    a = ap.parse_args(argv)
    if a.stage == 'traj_jobs':
        traj_jobs(Path(a.out))
    else:
        dict(traj=stage_traj, f1=stage_f1, f2a=stage_f2a, f2b=stage_f2b)[a.stage](a)


if __name__ == '__main__':
    main()
