"""Map flexibility after a world change: M1 relearning speed (savings) and M2 structure kept (ledger section, see header).
Stage 1, maps of the fresh networks (torch; run in robust_20261124/EM/ED):
    python -I flex/flex.py --maps OUTDIR FRESH_RUN_ROOT OWN_RUNS
  FRESH_RUN_ROOT = gpu_mirror_61665755/runs/G1 (networks trained from step 0, which are also the parents of W1).
Stage 2, known answers on planted data (no torch): python -I flex/flex.py --ka OUTDIR FBDEV_DIR F1_RUNS FRESH_RUN_ROOT
Stage 3, real statistics (no torch):            python -I flex/flex.py --real OUTDIR FBDEV_DIR F1_RUNS FRESH_RUN_ROOT
Reuses: wall_change.py prefix (worlds, paths) as fb_dev.py does; fb_dev.boot (median, 95% bootstrap, 10,000 resamples);
map_geometry.srsa (Levenstein et al. 2024: Spearman of cosine state distance against Euclidean position distance).
core_of, ratemap and errmap are copied verbatim from fb_dev.maps_main, where they are nested and cannot be imported.
Peak memory, stage 1: one network at a time, states 600 x 200 x 500 x 4 B = 240 MB, plus two worlds of wall_change.py
(about 0.3 GB) and 24 maps x 316 x 500 x 4 B = 15 MB; fb_dev.py measured 1.74 GB with the same loading (bar 2 GB).
Peak, stages 2 and 3: 20 fb_dev files x 12 x 316 x 500 x 4 B = 152 MB, plus 10 fresh files x 24 x 316 x 500 x 4 B = 152 MB,
plus cosine-distance matrices 316 x 316 x 8 B = 0.8 MB each: about 0.4 GB."""
import sys
import glob
import json
import importlib.util
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ('g1_box_18', 'g1_barrier_18')
SEEDS = (20, 21, 22, 23, 24)
QS = (0.9, 0.99, 0.999)          # loss target: fraction of the fresh network's drop from step 0 to its last checkpoint
Q_PRIMARY = 0.99
Q_SRSA = 0.9                     # sRSA target: fraction of the fresh network's rise
PRIMARY_STEP = 20000
KA_FACTORS = (0.5, 0.1)          # KA3: planted cross curve = fresh curve at updates x factor, true savings 1 - factor
TOL_SAV = 0.10
LOG_WIN = 1000                   # training-log secondary: trailing window of updates


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def _first(*paths):
    return next(p for p in paths if p.exists())


fbdev = _load('fb_dev', _first(HERE.parent / 'fbdev' / 'fb_dev.py', HERE / 'fb_dev.py'))
mg = _load('map_geometry', _first(HERE / 'map_geometry.py', HERE.parents[2] / 'map_dynamics' / 'src' / 'map_dynamics' / 'map_geometry.py'))


# ------------------------------------------------------------------ stage 1: fresh-network maps (torch)
def maps_main():
    OUT, FR, OWN = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    wc = HERE.parent / 'wall_change.py'; sys.path.insert(0, str(wc.parent))
    sys.argv = [sys.argv[0], str(HERE / 'wcout')]
    g = dict(__name__='wc_prefix', __file__=str(wc)); exec(compile(wc.read_text().split('\nS = []\n')[0], str(wc), 'exec'), g)
    W, names, run, tabs, torch = (g[k] for k in ('W', 'names', 'run', 'tabs', 'torch'))
    from project7_retention.training import train as T_
    from project7_retention.analysis.features import common as Cm

    def core_of(rd, s):
        core = T_.build_net(147, 5, 5, 500, 0).core
        core.load_state_dict(torch.load(rd / f'ckpt_{s}.pt', map_location='cpu', weights_only=False)['model'], strict=False); return core.eval()

    def ratemap(core, q):
        r = q['r']; H = run(core, q)[:, :r].numpy().reshape(-1, 500)
        M = np.nanmean(tabs(H, q['cell'][:, :r].ravel(), q['hd'][:, :r].ravel(), q['K'], 4)[0], 1); del H; return M.astype(np.float32)

    def errmap(core, q):
        s, n = np.zeros(q['K']), np.zeros(q['K'])
        for lo, b, x, a in q['B']:
            with torch.no_grad(): p, _, t = core(torch.from_numpy(x), torch.from_numpy(a), state=Cm.h0_of(core, len(x), b))
            e = ((p[:, 1] - t[:, 1]) ** 2).mean(-1).numpy()[:, 20:]
            c = q['cell'][lo:lo + len(x), 21:21 + e.shape[1]]
            s += np.bincount(c.ravel(), e.ravel(), q['K']); n += np.bincount(c.ravel(), minlength=q['K'])
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)

    own = {}
    for cf in glob.glob(OWN + '/*/seed_*/config.json'):
        c = json.loads(Path(cf).read_text()); own[(c['world'], int(c['seed']))] = Path(cf).parent
    for cf in sorted(glob.glob(FR + '/*/seed_*/config.json')):
        c = json.loads(Path(cf).read_text()); w, seed, rd = c['world'], int(c['seed']), Path(cf).parent
        if w not in names or seed not in SEEDS: continue
        f = OUT / f'fresh_{w}_{seed}.npz'
        if f.exists(): continue
        ck = sorted(int(p.stem[5:]) for p in rd.glob('ckpt_*.pt') if p.stem[5:].isdigit())
        a = torch.load(rd / f'ckpt_{ck[-1]}.pt', map_location='cpu', weights_only=False)['model']
        b = torch.load(own[(w, seed)] / 'ckpt_0.pt', map_location='cpu', weights_only=False)['model']
        gate = max(float((a[k] - b[k]).abs().max()) for k in a) if set(a) == set(b) else np.inf; del a, b
        q = W[w]; M, E = [], []
        for s in ck:
            core = core_of(rd, s); M.append(ratemap(core, q)); E.append(errmap(core, q)); del core
        np.savez_compressed(f, m=np.stack(M), E=np.stack(E), ck=np.array(ck), xy=q['xy'], gate_parent_maxabs=gate, run=str(rd))
        print('fresh', w, seed, 'checkpoints', len(ck), 'last', ck[-1], 'parent gate max abs', gate, flush=True)


# ------------------------------------------------------------------ instruments (no torch)
def crossing(u, v, target, below=True):
    """First update at which v reaches target (v <= target if below, else >=), linear in v between checkpoints on the
    log(1 + u) axis. Returns (T, censored). T = 0 when the first checkpoint already reaches it; censored when no checkpoint does."""
    u, v = np.asarray(u, float), np.asarray(v, float); hit = (v <= target) if below else (v >= target)
    idx = np.flatnonzero(hit)
    if not idx.size: return float(u[-1]), True
    i = idx[0]
    if i == 0: return float(u[0]), False
    x0, x1 = np.log1p(u[i - 1]), np.log1p(u[i]); y0, y1 = v[i - 1], v[i]
    fr = (target - y0) / (y1 - y0) if y1 != y0 else 1.0
    return float(np.expm1(x0 + fr * (x1 - x0))), False


def savings(Tc, cc, Tf, cf):
    """Savings 1 - T_cross / T_fresh. Censored cross with uncensored fresh: unknown sign beyond an upper bound -> nan
    (counted as not above 0). Censored fresh: T_fresh > last checkpoint, so the value is a lower bound (kept)."""
    if cc: return np.nan
    if Tf <= 0: return np.nan
    return 1.0 - Tc / Tf


def interp_log(u_src, v_src, u_dst):
    return np.interp(np.log1p(np.asarray(u_dst, float)), np.log1p(np.asarray(u_src, float)), np.asarray(v_src, float))


def pv_corr(X, Y):
    """Population-vector correlation (Leutgeb et al. 2005 form, definition not verified from the primary text):
    per cell, Pearson correlation across units of the two rate vectors; median over cells."""
    a = X - X.mean(1, keepdims=True); b = Y - Y.mean(1, keepdims=True)
    d = np.sqrt((a * a).sum(1) * (b * b).sum(1)); r = np.where(d > 0, (a * b).sum(1) / np.where(d > 0, d, 1), np.nan)
    return float(np.nanmedian(r))


def spatial_corr(X, Y, sd_min=1e-3):
    """Per unit, Pearson correlation across cells of the two rate maps; median over units with spatial sd >= sd_min in both."""
    keep = (X.std(0) >= sd_min) & (Y.std(0) >= sd_min)
    a = X[:, keep] - X[:, keep].mean(0); b = Y[:, keep] - Y[:, keep].mean(0)
    return float(np.median((a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0)))) if keep.any() else np.nan


def cosdist(X):
    n = np.linalg.norm(X, axis=1, keepdims=True); U = X / np.maximum(n, 1e-8); return np.clip(1.0 - U @ U.T, 0.0, 2.0)


def geo_rho(X, Y):
    """sRSA-style geometry preservation: Spearman between the upper triangles of the two cosine-distance matrices."""
    iu = np.triu_indices(len(X), 1); return float(np.corrcoef(fbdev.rk(cosdist(X)[iu]), fbdev.rk(cosdist(Y)[iu]))[0, 1])


def cka(X, Y):
    """Linear CKA (Kornblith et al. 2019), states centred over cells."""
    a = X - X.mean(0); b = Y - Y.mean(0)
    return float(np.linalg.norm(b.T @ a) ** 2 / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)))


def m2(X, Y):
    ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1); X, Y = X[ok].astype(float), Y[ok].astype(float)
    return dict(n_cells=int(ok.sum()), pv=pv_corr(X, Y), sc=spatial_corr(X, Y), geo=geo_rho(X, Y), cka=cka(X, Y))


def srsa_of(M, xy):
    ok = np.isfinite(M).all(1); return mg.srsa(M[ok], xy[ok])


def onto(M, xy_src, xy_dst):
    """Rows of M (cells of xy_src) arranged by the cells of xy_dst (nan where absent)."""
    key = {tuple(map(int, p)): i for i, p in enumerate(np.round(xy_src).astype(int))}
    return np.array([M[key[tuple(map(int, p))]] if tuple(map(int, p)) in key else np.full(M.shape[1:], np.nan) for p in np.round(xy_dst).astype(int)])


# ------------------------------------------------------------------ data
def other(w): return NAMES[1 - NAMES.index(w)]


def load_all(fbdir, fresh_dir):
    D = {}
    for f in sorted(glob.glob(str(Path(fbdir) / 'dev_*.npz'))):
        t = Path(f).stem.split('_'); D[(t[1], '_'.join(t[2:-1]), int(t[-1]))] = dict(np.load(f))
    for f in sorted(glob.glob(str(Path(fresh_dir) / 'fresh_*.npz'))):
        t = Path(f).stem.split('_'); D[('fresh', '_'.join(t[1:-1]), int(t[-1]))] = dict(np.load(f))
    return D


def logs(f1_runs, fresh_root):
    """Training-log loss curves: (steps, single-batch training loss) per (arm, world, seed)."""
    out = {}
    for arm, root in (('cross', f1_runs + '/w_cross'), ('own', f1_runs + '/w_own'), ('fresh', fresh_root)):
        for cf in glob.glob(root + '/*/seed_*/config.json'):
            c = json.loads(Path(cf).read_text())
            if c['world'] not in NAMES or int(c['seed']) not in SEEDS: continue
            lg = json.loads((Path(cf).parent / 'training_log.json').read_text())
            out[(arm, c['world'], int(c['seed']))] = (np.array(lg['steps'], float), np.array(lg['loss'], float))
    return out


def window_curve(st, lo):
    """Trailing mean of the logged loss over the window (u - LOG_WIN, u], evaluated at each logged step."""
    return np.array([lo[(st > u - LOG_WIN) & (st <= u)].mean() for u in st])


def curves(v):
    ck = v['ck'].astype(float); L = np.nanmean(v['E'], 1); S = np.array([srsa_of(m, v['xy']) for m in v['m']]); return ck, L, S


# ------------------------------------------------------------------ stage 2: known answers
def ka_main():
    import pandas as pd
    OUT, D = Path(sys.argv[2]), load_all(sys.argv[3], sys.argv[2]); rng = np.random.default_rng(1170); R = []
    C = {k: curves(v) for k, v in D.items()}
    for w in NAMES:
        for s in SEEDS:
            cr, ow_old, fr = D[('cross', w, s)], D[('own', other(w), s)], D[('fresh', w, s)]
            X = cr['m_other']                                              # parent, old world, on test-world cells
            i20 = list(cr['ck']).index(PRIMARY_STEP)
            own_on = [onto(m, ow_old['xy'], cr['xy']) for m in ow_old['m']]
            base = dict(world=w, seed=s, direction='added' if 'barrier' in w else 'removed')
            # KA1a gate: the parent's old-world map equals the own arm's step-0 map and the fresh network's last map
            fr_old = D[('fresh', other(w), s)]
            R.append(dict(base, ka='KA1a_gate', own0_maxabs=float(np.nanmax(np.abs(X - own_on[0]))),
                          fresh_last_maxabs=float(np.nanmax(np.abs(X - onto(fr_old['m'][-1], fr_old['xy'], cr['xy'])))),
                          parent_weight_maxabs=float(fr_old['gate_parent_maxabs'])))
            # KA1b planted kept: X plus the step-20000 drift of another seed's own network in the same (old) world
            s2 = SEEDS[(SEEDS.index(s) + 1) % len(SEEDS)]; o2 = D[('own', other(w), s2)]; j = list(o2['ck']).index(PRIMARY_STEP)
            drift = onto(o2['m'][j] - o2['m'][0], o2['xy'], cr['xy']); Yk = X + drift
            r_k = m2(X, Yk); R.append(dict(base, ka='KA1b_kept', drift_seed=s2, **r_k))
            # KA2a unit permutation of the kept plant
            perm = rng.permutation(X.shape[1]); r_p = m2(X, Yk[:, perm])
            R.append(dict(base, ka='KA2a_unit_perm', geo_minus_kept=r_p['geo'] - r_k['geo'], cka_minus_kept=r_p['cka'] - r_k['cka'], **r_p))
            # KA2b global remap: each unit's map moved by its own random permutation of the cells
            ok = np.isfinite(Yk).all(1); Ys = Yk.copy(); idx = np.flatnonzero(ok)
            for u in range(Ys.shape[1]): Ys[idx, u] = Yk[rng.permutation(idx), u]
            r_s = m2(X, Ys); R.append(dict(base, ka='KA2b_cell_shuffle', cka_ratio_to_kept=r_s['cka'] / r_k['cka'], **r_s))
            # KA rate remap: per-unit gain, log-normal sigma 1
            gsc = np.exp(rng.normal(0, 1, X.shape[1])); R.append(dict(base, ka='KA_rate_gain', **m2(X, X * gsc)))
            # KA3 savings: planted cross curve = fresh curve at updates x factor, on the cross checkpoint grid, own jitter
            ckc = cr['ck'].astype(float); ckf, Lf, Sf = C[('fresh', w, s)]; _, Lo, So = C[('own', w, s)]
            jit_L = Lo / np.median(Lo); jit_S = So - np.median(So)
            for q in QS:
                tgt = Lf[-1] + (1 - q) * (Lf[0] - Lf[-1]); Tf, cf = crossing(ckf, Lf, tgt)
                for fac in KA_FACTORS:
                    P = interp_log(ckf * fac, Lf, ckc) * jit_L; Tc, cc = crossing(ckc, P, tgt)
                    R.append(dict(base, ka='KA3_loss', q=q, factor=fac, true_savings=1 - fac, T_fresh=Tf, fresh_censored=cf,
                                  T_cross=Tc, cross_censored=cc, expected_censored=bool(fac * Tf > ckc[-1]), savings=savings(Tc, cc, Tf, cf)))
            tgt = Sf[0] + Q_SRSA * (Sf[-1] - Sf[0]); Tf, cf = crossing(ckf, Sf, tgt, below=False)
            for fac in KA_FACTORS:
                P = interp_log(ckf * fac, Sf, ckc) + jit_S; Tc, cc = crossing(ckc, P, tgt, below=False)
                R.append(dict(base, ka='KA3_srsa', q=Q_SRSA, factor=fac, true_savings=1 - fac, T_fresh=Tf, fresh_censored=cf,
                              T_cross=Tc, cross_censored=cc, expected_censored=bool(fac * Tf > ckc[-1]), savings=savings(Tc, cc, Tf, cf)))
    df = pd.DataFrame(R); df.to_csv(OUT / 'flex_ka.csv', index=False); print('wrote', OUT / 'flex_ka.csv', len(df), 'rows', flush=True)
    return df


# ------------------------------------------------------------------ stage 3: real statistics
def boot_frac(v):
    v = np.asarray(v, float); return int(np.isfinite(v).sum()), int((v > 0).sum())


def real_main():
    import pandas as pd
    OUT, D = Path(sys.argv[2]), load_all(sys.argv[3], sys.argv[2]); LG = logs(sys.argv[4], sys.argv[5])
    rng = np.random.default_rng(1171); C = {k: curves(v) for k, v in D.items()}; R = []
    for w in NAMES:
        for s in SEEDS:
            cr, ow, ow_old, fr = D[('cross', w, s)], D[('own', w, s)], D[('own', other(w), s)], D[('fresh', w, s)]
            base = dict(world=w, seed=s, direction='added' if 'barrier' in w else 'removed')
            ckf, Lf, Sf = C[('fresh', w, s)]
            # ---- M1, held-out loss (mean over cells of the 1-step view-prediction error) and sRSA, per arm
            for arm, key in (('cross', ('cross', w, s)), ('own', ('own', w, s))):
                ck, L, S = C[key]
                for q in QS:
                    tgt = Lf[-1] + (1 - q) * (Lf[0] - Lf[-1]); Tf, cf = crossing(ckf, Lf, tgt); Tc, cc = crossing(ck, L, tgt)
                    R.append(dict(base, level='M1', arm=arm, measure='heldout_loss', q=q, target=tgt, start=L[0], T_fresh=Tf, fresh_censored=cf,
                                  T=Tc, censored=cc, savings=savings(Tc, cc, Tf, cf), log10_ratio=np.log10((1 + Tf) / (1 + Tc)) if not cc else np.nan))
                tgt = Sf[0] + Q_SRSA * (Sf[-1] - Sf[0]); Tf, cf = crossing(ckf, Sf, tgt, below=False); Tc, cc = crossing(ck, S, tgt, below=False)
                R.append(dict(base, level='M1', arm=arm, measure='srsa', q=Q_SRSA, target=tgt, start=S[0], T_fresh=Tf, fresh_censored=cf,
                              T=Tc, censored=cc, savings=savings(Tc, cc, Tf, cf), log10_ratio=np.log10((1 + Tf) / (1 + Tc)) if not cc else np.nan))
                # secondary: training-log loss, trailing 1,000-update mean
                stf, lof = LG[('fresh', w, s)]; stc, loc_ = LG[(arm, w, s)]; cf_ = window_curve(stf, lof); cc_ = window_curve(stc, loc_)
                tgt = cf_[-1] + (1 - Q_PRIMARY) * (lof[0] - cf_[-1]); Tf, cf = crossing(stf, cf_, tgt); Tc, cc = crossing(stc, cc_, tgt)
                R.append(dict(base, level='M1', arm=arm, measure='trainlog_loss', q=Q_PRIMARY, target=tgt, start=cc_[0], T_fresh=Tf, fresh_censored=cf,
                              T=Tc, censored=cc, savings=savings(Tc, cc, Tf, cf), log10_ratio=np.log10((1 + Tf) / (1 + Tc)) if not cc else np.nan))
            # ---- M2: parent's old-world map against the continued map in the new world; own: same parent, no change
            X = cr['m_other']; own_on = [onto(m, ow_old['xy'], cr['xy']) for m in ow_old['m']]
            X0 = onto(fr['m'][0], fr['xy'], cr['xy'])                     # untrained network (fresh step 0) in the new world
            R.append(dict(base, level='M2', arm='step0', step=0, **m2(X, X0)))
            for i, st in enumerate(cr['ck']):
                R.append(dict(base, level='M2', arm='cross', step=int(st), **m2(X, cr['m'][i])))
                j = list(ow_old['ck']).index(st); R.append(dict(base, level='M2', arm='own', step=int(st), **m2(own_on[0], own_on[j])))
    df = pd.DataFrame(R); S_ = []
    bt = lambda v: fbdev.boot(v, rng)
    m1 = df[df.level == 'M1']
    for (arm, meas, q), g in m1.groupby(['arm', 'measure', 'q']):
        n, npos = boot_frac(g.savings); med, lo, hi = bt(g.savings)
        S_.append(dict(level='summary_M1', arm=arm, measure=meas, q=q, n=len(g), n_finite=n, n_pos=npos, n_censored=int(g.censored.sum()),
                       n_fresh_censored=int(g.fresh_censored.sum()), median=med, lo=lo, hi=hi, T_median=float(g['T'].median()),
                       T_fresh_median=float(g.T_fresh.median())))
        for d in ('added', 'removed'):
            h = g[g.direction == d]; med, lo, hi = bt(h.savings)
            S_.append(dict(level='summary_M1_dir', arm=arm, measure=meas, q=q, direction=d, n=len(h), n_pos=int((h.savings > 0).sum()), median=med, lo=lo, hi=hi))
    m2d = df[df.level == 'M2']
    for st in sorted(m2d.step.unique()):
        c = m2d[(m2d.arm == 'cross') & (m2d.step == st)].set_index(['world', 'seed']); o = m2d[(m2d.arm == 'own') & (m2d.step == st)].set_index(['world', 'seed'])
        z = m2d[m2d.arm == 'step0'].set_index(['world', 'seed'])
        for col in ('pv', 'sc', 'geo', 'cka'):
            for arm, g in (('cross', c), ('own', o)):
                med, lo, hi = bt(g[col]); S_.append(dict(level='summary_M2', arm=arm, step=int(st), measure=col, n=len(g), median=med, lo=lo, hi=hi))
            for nm, ref in (('cross_minus_own', o), ('cross_minus_step0', z)):
                dlt = (c[col] - ref[col].reindex(c.index)).values; med, lo, hi = bt(dlt)
                S_.append(dict(level='summary_M2', arm=nm, step=int(st), measure=col, n=int(np.isfinite(dlt).sum()), n_pos=int((dlt > 0).sum()), median=med, lo=lo, hi=hi))
    z = m2d[m2d.arm == 'step0']
    for col in ('pv', 'sc', 'geo', 'cka'):
        med, lo, hi = bt(z[col]); S_.append(dict(level='summary_M2', arm='step0', step=0, measure=col, n=len(z), median=med, lo=lo, hi=hi))
    ka = pd.read_csv(OUT / 'flex_ka.csv').assign(level='known_answer')
    out = pd.concat([df, pd.DataFrame(S_), ka], ignore_index=True); out.to_csv(OUT / 'map_flex.csv', index=False)
    print('wrote', OUT / 'map_flex.csv', len(out), 'rows', flush=True)


if __name__ == '__main__':
    {'--maps': maps_main, '--ka': ka_main, '--real': real_main}[sys.argv[1]]()
