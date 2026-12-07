"""Ledger section 107: turnover after a barrier against occupancy, immediate vs learned change, and development.
Maps (run in robust_20261124/EM/ED): python fbdev/fb_dev.py OUTDIR W_CROSS_RUNS W_OWN_RUNS
Score (no torch):                    python fb_dev.py --score MAPDIR OUT_CSV
Reuses wall_change.py (its code above 'S = []' runs unchanged) as field_birth.py does.
Peak (maps): one network at a time, states 600 x 200 x 500 x 4 B = 240 MB + two worlds (~0.3 GB) + 12 maps x 324 x 500 x 4 B = 8 MB; section 104 measured 1.74 GB.
Peak (score): 20 files x 8 MB, one at a time."""
import sys
from pathlib import Path
import numpy as np

CK = (0, 10, 22, 50, 110, 245, 546, 1216, 2000, 4037, 8986, 20000); NBOOT = 10_000


def rk(v):
    from scipy.stats import rankdata
    return rankdata(v)


def dummies(v, q=10):
    e = np.unique(np.nanpercentile(v, np.linspace(0, 100, q + 1))); b = np.clip(np.searchsorted(e, v, side='right') - 1, 0, max(len(e) - 2, 0))
    return np.eye(b.max() + 1)[b][:, 1:]


def pc(y, x, dec=(), lev=()):
    """Spearman of y with x after removing decile dummies of each array in dec and level dummies of each array in lev."""
    ok = np.isfinite(y + x)
    for a in tuple(dec) + tuple(lev): ok &= np.isfinite(a)
    if ok.sum() < 20 or np.ptp(y[ok]) == 0 or np.ptp(x[ok]) == 0: return np.nan
    A = [np.ones(ok.sum())] + [dummies(a[ok]) for a in dec] + [np.eye(int(a[ok].max()) + 1)[a[ok].astype(int)][:, 1:] for a in lev]
    A = np.column_stack(A); r = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]; a, b = r(rk(y[ok])), r(rk(x[ok]))
    d = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / d) if d > 0 else np.nan


def maps_main():
    here = Path(__file__).resolve().parent; wc = here.parent / 'wall_change.py'; sys.path.insert(0, str(wc.parent))
    sys.argv = [sys.argv[0], str(here / 'wcout')] + sys.argv[2:]
    g = dict(__name__='wc_prefix', __file__=str(wc)); exec(compile(wc.read_text().split('\nS = []\n')[0], str(wc), 'exec'), g)
    W, names, vw, KIND, run, graph, tabs, torch, move = (g[k] for k in ('W', 'names', 'vw', 'KIND', 'run', 'graph', 'tabs', 'torch', 'move'))
    import json, glob
    from project7_retention.training import train as T_
    from project7_retention.analysis.features import common as Cm
    OUT = here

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

    bar = sorted({(k[0], k[1]) for k, v in KIND.items() if v == 'barrier'}); geo = {}
    for test in names:
        q, other = W[test], names[1 - names.index(test)]; K = q['K']; D = np.full(K, np.nan)
        for i, p in enumerate(q['xy'].astype(int)):
            v = [np.mean((vw[test][k] - vw[other][k]) ** 2) for k in ((p[0], p[1], h) for h in range(4)) if k in vw[test] and k in vw[other]]
            if v: D[i] = np.mean(v)
        Dg = graph(q['cell'], q['xy'], K)[1]; bi = [q['key'][c] for c in bar if c in q['key']]
        xy = q['xy']; Wd = np.minimum.reduce([xy[:, 0] - xy[:, 0].min(), xy[:, 1] - xy[:, 1].min(), xy[:, 0].max() - xy[:, 0], xy[:, 1].max() - xy[:, 1]])
        O = np.bincount(q['cell'][:, 20:q['r']].ravel(), minlength=K).astype(float)
        geo[test] = dict(D=D, B=Dg[:, bi].min(1), xy=xy, Wd=Wd, O=O)
    NETS = []
    for arm, root in (('cross', sys.argv[2]), ('own', sys.argv[3])):
        for cf in sorted(glob.glob(root + '/*/seed_*/config.json')): NETS.append((arm, json.loads(Path(cf).read_text()), Path(cf).parent))
    for arm, cfg, rd in NETS:
        test, seed = cfg['world'], int(cfg['seed']); q = W[test]; other = names[1 - names.index(test)]; f = OUT / f'dev_{arm}_{test}_{seed}.npz'
        if f.exists(): continue
        stored = {int(p.stem[5:]) for p in rd.glob('ckpt_*.pt') if p.stem[5:].isdigit()}; ck = [s for s in CK if s in stored]
        if 0 not in ck: print('MISSING step 0', arm, test, seed, flush=True); continue
        M, E = [], []
        for s in ck:
            c = core_of(rd, s); M.append(ratemap(c, q)); E.append(errmap(c, q))
            if s == 0: m_other = move(ratemap(c, W[other]), W[other], q)
            del c
        np.savez_compressed(f, m=np.stack(M), E=np.stack(E), ck=np.array(ck), m_other=m_other.astype(np.float32), **geo[test])
        print(arm, test, seed, 'checkpoints', ck, flush=True)


def boot(v, rng):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0: return np.nan, np.nan, np.nan
    b = np.median(v[rng.integers(0, len(v), (NBOOT, len(v)))], 1); return float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def score_main():
    import glob
    import pandas as pd
    mdir, csv = Path(sys.argv[2]), Path(sys.argv[3]); rng = np.random.default_rng(107); nets = {}
    for f in sorted(glob.glob(str(mdir / 'dev_*.npz'))):
        t = Path(f).stem.split('_'); nets[(t[1], '_'.join(t[2:-1]), int(t[-1]))] = dict(np.load(f))
    def derived(v):
        m, ck = v['m'], list(v['ck']); sd = np.nanstd(m[0], 0); keep = sd >= 1e-3; s_ = np.where(keep, np.maximum(sd, 1e-3), np.nan)
        T = {s: np.nanmean(np.abs(m[i] - m[0]) / s_, 1) for i, s in enumerate(ck)}
        dT = {ck[i]: np.nanmean(np.abs(m[i] - m[i - 1]) / s_, 1) for i in range(1, len(ck))}
        I = np.nanmean(np.abs(m[0] - v['m_other']) / s_, 1); I[~np.isfinite(v['m_other']).any(1)] = np.nan
        return T, dT, I, {s: v['E'][i] for i, s in enumerate(ck)}
    R = []; dp_of = lambda v: v['D'] > 0
    for (arm, w, seed), v in sorted(nets.items()):
        T, dT, I, E = derived(v); dp = dp_of(v); D, B, O, Wd = v['D'], v['B'], v['O'], v['Wd']; ck = list(v['ck'])
        sub = lambda a: a[dp]
        full = lambda y, x: pc(sub(y), sub(x), (sub(D), sub(O), sub(Wd)), (sub(B),))
        r = dict(level='network', arm=arm, world=w, seed=seed, meanT2000_Dpos=float(np.nanmean(T[2000][dp])),
                 H1_pE0=full(T[2000], E[0]), H1_pO=pc(sub(T[2000]), sub(O), (sub(D), sub(E[0]), sub(Wd)), (sub(B),)),
                 H2_pI_D=pc(sub(I), sub(D), (sub(E[0]), sub(O), sub(Wd)), (sub(B),)), H2_pI_E0=full(I, E[0]))
        r['H2_diff'] = r['H1_pE0'] - r['H2_pI_E0']
        cur, zero = [], []
        for i in range(1, len(ck)):
            s, sp = ck[i], ck[i - 1]; a, b = full(dT[s], E[sp]), full(dT[s], E[0]); cur.append(a); zero.append(b)
            r[f'dev_pEcur_{s}'] = a; r[f'dev_pE0_{s}'] = b; r[f'dev_meanE_{sp}'] = float(np.nanmean(E[sp][dp])); r[f'dev_meanT_{s}'] = float(np.nanmean(T[s][dp]))
            r[f'dev_rhoEcurE0_{sp}'] = float(np.corrcoef(rk(E[sp][dp & np.isfinite(E[sp] + E[0])]), rk(E[0][dp & np.isfinite(E[sp] + E[0])]))[0, 1])
        r['H3_mean_cur_minus_E0'] = float(np.nanmean(np.array(cur) - np.array(zero)))
        R.append(r)
        if arm != 'cross' or ('own', w, seed) not in nets: continue
        vo = nets[('own', w, seed)]; To, _, Io, _ = derived(vo); exc = float(np.nanmean(T[2000][dp]) - np.nanmean(To[2000][dp]))
        for name, wt in (('E0', E[0]), ('O', O), ('D4', D ** 4)):
            wt = np.where(np.isfinite(wt), wt, np.nan); Tp = To[2000] + max(exc, 0) * wt / np.nanmean(wt[dp])
            R.append(dict(level='known_answer', arm=f'planted_{name}', world=w, seed=seed, excess=exc, H1_pE0=full(Tp, E[0])))
        Ip = Io + 0.5 * np.nanmean(Io[dp]) * D / np.nanmean(D[dp])
        R.append(dict(level='known_answer', arm='planted_I_D', world=w, seed=seed, H2_pI_D=pc(sub(Ip), sub(D), (sub(E[0]), sub(O), sub(Wd)), (sub(B),))))
    df = pd.DataFrame(R); S = []
    n = df[df.level == 'network']
    for a in ('cross', 'own'):
        g = n[n.arm == a]
        for c in ('H1_pE0', 'H1_pO', 'H2_pI_D', 'H2_pI_E0', 'H2_diff', 'H3_mean_cur_minus_E0'):
            m_, lo_, hi_ = boot(g[c], rng); S.append(dict(level='summary', arm=a, stat=c, n=int(g[c].notna().sum()), n_pos=int((g[c] > 0).sum()), median=m_, lo=lo_, hi=hi_))
    x, y = n[n.arm == 'cross'].H1_pE0.dropna().values, n[n.arm == 'own'].H1_pE0.dropna().values
    bs = np.median(x[rng.integers(0, len(x), (NBOOT, len(x)))], 1) - np.median(y[rng.integers(0, len(y), (NBOOT, len(y)))], 1)
    S.append(dict(level='contrast', arm='cross_minus_own', stat='H1_pE0', n=len(x), median=float(np.median(x) - np.median(y)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5))))
    k = df[df.level == 'known_answer']
    for a, c in (('planted_E0', 'H1_pE0'), ('planted_O', 'H1_pE0'), ('planted_D4', 'H1_pE0'), ('planted_I_D', 'H2_pI_D')):
        g = k[k.arm == a][c]; S.append(dict(level='summary', arm=a, stat=c, n=int(g.notna().sum()), n_pos=int((g > 0).sum()), median=float(g.median())))
    out = pd.concat([df, pd.DataFrame(S)], ignore_index=True); out.to_csv(csv, index=False)
    print(pd.DataFrame(S).round(3).to_string())


if __name__ == '__main__':
    score_main() if sys.argv[1] == '--score' else maps_main()
