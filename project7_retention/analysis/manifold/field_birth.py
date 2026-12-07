"""Ledger section 104: where do new fields form after a barrier? Prediction error E against view change D and barrier distance B.
Maps (run in robust_20261124/EM/ED, cpu-angad): python fbirth/field_birth.py OUTDIR W_CROSS_RUNS W_OWN_RUNS LANE NLANES
Score (no torch):                              python field_birth.py --score MAPDIR OUT_CSV
Reuses wall_change.py (worlds, views, paths; its code above 'S = []' runs unchanged), as gradient_modes.py does.
Per network: m0, m1 = rate maps (cell x unit, heading-averaged mean hidden state) at step 0 and at late steps 245 and 2000;
z = (m1 - m0 - median over cells) / spatial sd of m0; E = step-0 1-step view-prediction error per cell (assigned to the cell
of the predicted view, t >= 20); D = mean squared view difference to the other world per cell; B = graph distance to the barrier.
Peak (maps): two worlds of wall_change.py (~0.3 GB) + states 600 x 200 x 500 x 4 B = 240 MB, x2 working copies; measured peak 1.74 GB over 20 networks (under 2 GB).
Peak (score): 20 networks x 2 steps x 324 x 500 x 4 B = 26 MB."""
import sys
from pathlib import Path
import numpy as np

LATE, THR_Q, NSHIFT, NBOOT, P_UNIT = (245, 2000), 95.0, 200, 10_000, 0.2


# ------------------------------------------------------------------ statistics (also used by the known-answer check)
def rk(v):
    from scipy.stats import rankdata
    return rankdata(v)


def spear(a, b): return float(np.corrcoef(rk(a), rk(b))[0, 1])


def partial(y, x, Z):
    """Spearman of y with x after linear removal of the ranks of the columns of Z from the ranks of y and x."""
    A = np.column_stack([np.ones(len(y))] + [rk(z) for z in Z]); ry, rx = rk(y), rk(x)
    res = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    a, b = res(ry), res(rx); d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def stats(dens, E, D, B, xy, rng):
    ok = np.isfinite(dens + E + D + B); o = dict(n_cells=int(ok.sum()), n_births=int(dens[ok].sum()))
    if ok.sum() < 10 or np.ptp(dens[ok]) == 0: return dict(o, rho_E=np.nan, rho_D=np.nan, rho_B=np.nan, pE=np.nan, pD=np.nan, pB=np.nan)
    y, e, d, b = dens[ok], E[ok], D[ok], B[ok]
    o.update(rho_E=spear(y, e), rho_D=spear(y, d), rho_B=spear(y, b), pE=partial(y, e, (d, b)), pD=partial(y, d, (e, b)), pB=partial(y, b, (e, d)))
    # torus-shift null of the E map (18 x 18 grid; shifts with both |dx|, |dy| <= 2 excluded)
    g = {tuple(p): i for i, p in enumerate(xy.astype(int))}; L = int(xy.max()) + 1; nul = []
    sh = [(dx, dy) for dx in range(L) for dy in range(L) if min(dx, L - dx) > 2 or min(dy, L - dy) > 2]
    for k in rng.choice(len(sh), NSHIFT, replace=False):
        dx, dy = sh[k]; Es = np.array([E[g[(x + dx) % L, (y_ + dy) % L]] if ((x + dx) % L, (y_ + dy) % L) in g else np.nan for x, y_ in xy.astype(int)])
        u = ok & np.isfinite(Es); nul.append(partial(dens[u], Es[u], (D[u], B[u])))
    nul = np.array(nul); nul = nul[np.isfinite(nul)]
    return dict(o, null_lo=float(np.percentile(nul, 2.5)), null_med=float(np.median(nul)), null_hi=float(np.percentile(nul, 97.5)),
                null_p=float((1 + (nul >= o['pE']).sum()) / (1 + len(nul))))


# ------------------------------------------------------------------ maps (cpu-angad, torch)
def maps_main():
    here = Path(__file__).resolve().parent
    wc = next(p for p in (here / 'wall_change.py', here.parent / 'wall_change.py') if p.exists()); sys.path.insert(0, str(wc.parent))
    g = dict(__name__='wc_prefix', __file__=str(wc))
    exec(compile(wc.read_text().split('\nS = []\n')[0], str(wc), 'exec'), g)
    W, names, vw, KIND, run, graph, tabs, torch = (g[k] for k in ('W', 'names', 'vw', 'KIND', 'run', 'graph', 'tabs', 'torch'))
    import json, glob
    from project7_retention.training import train as T_
    from project7_retention.analysis.features import common as Cm
    OUT = Path(sys.argv[1]); lane, nl = int(sys.argv[4]), int(sys.argv[5])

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
            e = ((p[:, 1] - t[:, 1]) ** 2).mean(-1).numpy()[:, 20:]            # state at t predicts the view at t + 1
            c = q['cell'][lo:lo + len(x), 21:21 + e.shape[1]]
            s += np.bincount(c.ravel(), e.ravel(), q['K']); n += np.bincount(c.ravel(), minlength=q['K'])
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)

    bar = sorted({(k[0], k[1]) for k, v in KIND.items() if v == 'barrier'})
    geo = {}
    for test in names:
        q, other = W[test], names[1 - names.index(test)]; K = q['K']; D = np.full(K, np.nan)
        for i, p in enumerate(q['xy'].astype(int)):
            v = [np.mean((vw[test][k] - vw[other][k]) ** 2) for k in ((p[0], p[1], h) for h in range(4)) if k in vw[test] and k in vw[other]]
            if v: D[i] = np.mean(v)
        Dg = graph(q['cell'], q['xy'], K)[1]; bi = [q['key'][c] for c in bar if c in q['key']]
        geo[test] = dict(D=D, B=Dg[:, bi].min(1), xy=q['xy'], n_bar=len(bi))
        print(test, 'barrier cells', len(bi), 'D>0 cells', int((D > 0).sum()), flush=True)
    NETS = []
    for arm, root in (('cross', sys.argv[2]), ('own', sys.argv[3])):
        for cf in sorted(glob.glob(root + '/*/seed_*/config.json')): NETS.append((arm, json.loads(Path(cf).read_text()), Path(cf).parent))
    for arm, cfg, rd in NETS[lane::nl]:
        test, seed = cfg['world'], int(cfg['seed']); q = W[test]
        stored = sorted(int(p.stem[5:]) for p in rd.glob('ckpt_*.pt') if p.stem[5:].isdigit())
        miss = [s for s in (0,) + LATE if s not in stored]
        if miss: print('MISSING', arm, test, seed, miss, 'excluded', flush=True); continue
        c0 = core_of(rd, 0); m0 = ratemap(c0, q); E = errmap(c0, q); del c0
        sd = np.nanstd(m0, 0); keep = sd >= 1e-3; out = dict(m0=m0, E=E, keep=keep, **geo[test])
        for s in LATE:
            c1 = core_of(rd, s); m1 = ratemap(c1, q); del c1
            d = m1 - m0; d = d - np.nanmedian(d, 0); z = np.where(keep, d / np.maximum(sd, 1e-3), np.nan)
            out[f'z{s}'] = z.astype(np.float32)
        np.savez_compressed(OUT / f'maps_{arm}_{test}_{seed}.npz', **out)
        print(arm, test, seed, 'units kept', int(keep.sum()), flush=True)


# ------------------------------------------------------------------ scoring (no torch)
def boot(v, rng, f=np.median):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0: return np.nan, np.nan, np.nan
    bs = f(v[rng.integers(0, len(v), (NBOOT, len(v)))], axis=1); return float(f(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def score_main():
    import glob
    import pandas as pd
    mdir, csv = Path(sys.argv[2]), Path(sys.argv[3]); rng, rng2 = np.random.default_rng(104), np.random.default_rng(1041)
    nets = {}
    for f in sorted(glob.glob(str(mdir / 'maps_*.npz'))):
        t = Path(f).stem.split('_'); nets[(t[1], '_'.join(t[2:-1]), int(t[-1]))] = dict(np.load(f))
    thr = {s: float(np.nanpercentile(np.concatenate([v[f'z{s}'].ravel() for k, v in nets.items() if k[0] == 'own']), THR_Q)) for s in LATE}
    print('thresholds', thr, 'networks', {a: sum(k[0] == a for k in nets) for a in ('cross', 'own')}, flush=True)
    R = []
    direction = lambda arm, w: ('added' if 'barrier' in w else 'removed') if arm == 'cross' else ('own_barrier' if 'barrier' in w else 'own_box')
    for (arm, w, seed), v in sorted(nets.items()):
        for s in LATE:
            z = v[f'z{s}']; dens = np.where(np.isfinite(z).any(1), (z > thr[s]).sum(1).astype(float), np.nan)
            base = dict(level='network', arm=arm, direction=direction(arm, w), world=w, seed=seed, late=s, threshold=thr[s],
                        new_rate=float(np.nanmean(z > thr[s]) if np.isfinite(z).any() else np.nan), units=int(v['keep'].sum()))
            R.append(dict(base, **stats(dens, v['E'], v['D'], v['B'], v['xy'], rng)))
            if arm != 'cross': continue
            zo = nets.get(('own', w, seed), {}).get(f'z{s}')                          # matched own network: realistic noise
            if zo is None: continue
            keep = np.isfinite(zo).any(0)
            for name, wt in (('planted_E', v['E']), ('planted_B', np.exp(-v['B'] / 2))):
                p = np.where(np.isfinite(wt) & np.isfinite(zo).any(1), wt, 0); p = p / p.sum(); zs = zo.copy()
                for u in np.where(keep & (rng.random(zo.shape[1]) < P_UNIT))[0]: zs[rng.choice(len(p), p=p), u] += 2 * thr[s]
                dz = np.where(np.isfinite(zs).any(1), (zs > thr[s]).sum(1).astype(float), np.nan)
                R.append(dict(base, level='known_answer', arm=name, **stats(dz, v['E'], v['D'], v['B'], v['xy'], rng)))
            # amendment 1 (post hoc): dose matched to the real excess of new fields over the matched own network; own stream
            N = int(max(0, (z > thr[s]).sum() - (zo > thr[s]).sum())); ku = np.where(keep)[0]
            for name, wt in (('dose_E', v['E']), ('dose_B', np.exp(-v['B'] / 2)), ('dose_D', v['D'])):
                p = np.where(np.isfinite(wt) & np.isfinite(zo).any(1), wt, 0); p = p / p.sum(); zs = zo.copy()
                c, u = rng2.choice(len(p), N, p=p), rng2.choice(ku, N); zs[c, u] = np.maximum(zs[c, u], 2 * thr[s])
                dz = np.where(np.isfinite(zs).any(1), (zs > thr[s]).sum(1).astype(float), np.nan)
                R.append(dict(base, level='known_answer_dose', arm=name, n_planted=N, **stats(dz, v['E'], v['D'], v['B'], v['xy'], rng2)))
    df = pd.DataFrame(R); S = []
    for s in LATE:
        n = df[(df.level == 'network') & (df.late == s)]
        groups = [('cross', 'all', n[n.arm == 'cross']), ('own', 'all', n[n.arm == 'own'])] + [(a, d, n[n.direction == d]) for a, d in (('cross', 'added'), ('cross', 'removed'), ('own', 'own_barrier'), ('own', 'own_box'))]
        for a, d, g in groups:
            o = dict(level='summary', arm=a, direction=d, late=s, n=len(g), frac_pE_pos=float((g.pE > 0).mean()), new_rate=float(g.new_rate.mean()))
            for c in ('pE', 'rho_E', 'rho_D', 'rho_B', 'pD', 'pB', 'null_med', 'null_lo', 'null_hi'):
                o[c], o[c + '_lo'], o[c + '_hi'] = boot(g[c], rng)
            S.append(o)
        for a, d in (('all', 'all'), ('added', 'own_barrier'), ('removed', 'own_box')):
            x = n[(n.arm == 'cross') & ((n.direction == a) | (a == 'all'))].pE.dropna().values; y = n[(n.arm == 'own') & ((n.direction == d) | (d == 'all'))].pE.dropna().values
            bs = np.median(x[rng.integers(0, len(x), (NBOOT, len(x)))], 1) - np.median(y[rng.integers(0, len(y), (NBOOT, len(y)))], 1)
            S.append(dict(level='contrast', arm='cross_minus_own', direction=a, late=s, n=len(x), n_own=len(y), pE=float(np.median(x) - np.median(y)),
                          pE_lo=float(np.percentile(bs, 2.5)), pE_hi=float(np.percentile(bs, 97.5))))
        k = df[(df.level == 'known_answer') & (df.late == s)]
        for a in ('planted_E', 'planted_B'):
            g = k[k.arm == a]; o = dict(level='summary', arm=a, direction='all', late=s, n=len(g), frac_pE_pos=float((g.pE > 0).mean()))
            for c in ('pE', 'rho_E', 'rho_B'): o[c], o[c + '_lo'], o[c + '_hi'] = boot(g[c], rng)
            S.append(o)
    for s in LATE:                                                                     # amendment 1 summaries, own stream
        k = df[(df.level == 'known_answer_dose') & (df.late == s)]
        for a in ('dose_E', 'dose_B', 'dose_D'):
            g = k[k.arm == a]; o = dict(level='summary', arm=a, direction='all', late=s, n=len(g), frac_pE_pos=float((g.pE > 0).mean()))
            for c in ('pE', 'rho_E', 'rho_D', 'rho_B'): o[c], o[c + '_lo'], o[c + '_hi'] = boot(g[c], rng2)
            S.append(o)
    out =pd.concat([df, pd.DataFrame(S)], ignore_index=True)
    out.to_csv(csv, index=False); print('wrote', csv, len(out), 'rows', flush=True)


if __name__ == '__main__':
    score_main() if sys.argv[1] == '--score' else maps_main()
