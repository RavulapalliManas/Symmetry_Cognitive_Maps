"""Ledger section 112: do BVC and SR models predict where new place fields form after a wall change as well as E?
Run on cpu-angad in robust_20261124/EM/ED/fbrace (no torch training; stored maps only):
    python -I fb_race.py --stage gates   -> gates.csv, model_maps.npz      (geometry and instrument checks only)
    python -I fb_race.py --stage ka      -> ka.csv                         (known answers only; no real statistic)
    python -I fb_race.py --stage full    -> field_birth_race.csv           (known answers again, same stream, then real rows)
Network inputs: ../fbirth/maps_*.npz (section 104, field_birth.py): z2000, E, D, B, xy per network.
Reused by import: field_birth (partial, spear, boot, rk, NBOOT), fb_dev (pc, non-linear fallback only),
successor.sr_matrix (SR), bvc_tuning.bvc_basis (BVC bank parameters and the box-world gate).
The map loading and the birth-density lines of field_birth.score_main are inline code there (not functions), so the
same lines are repeated here; gate G4 checks that the recomputed threshold equals the field_birth.csv value.
Model change maps: per unit, rate map in the old world (before) and in the test world (after), on test-world cells;
z = (after - before - median over cells) / spatial sd of before (units with sd < 1e-3 dropped), as field_birth.py.
New field: z above the network threshold (95th percentile of pooled own-arm z at step 2,000); the models have no own arm.
Peak memory, estimated: 20 networks x 324 x 500 x 4 B = 13 MB of z maps; model maps 2 worlds x 520 units x 324 x 8 B x 4
arrays = 11 MB; SR 324 x 324 x 8 B = 0.8 MB per solve; plant copies 0.7 MB; bootstrap 10,000 x 10 x 8 B = 0.8 MB;
the torch import that bvc_tuning needs is about 0.5 GB. Total under 1 GB (bar 2 GB)."""
import sys, glob, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / 'fbirth', HERE.parent / 'fbdev', Path.home() / 'symm' / 'repo', HERE.parents[2] if len(HERE.parents) > 2 else HERE):
    if p.exists(): sys.path.append(str(p))
import field_birth as fb                                         # noqa: E402
import fb_dev                                                    # noqa: E402
from project7_retention.models import successor                  # noqa: E402
from project5_symmetry.analysis import bvc_tuning as bt          # noqa: E402

S, Q = 2000, fb.THR_Q
WORLDS = ('g1_box_18', 'g1_barrier_18')
OTHER = {'g1_box_18': 'g1_barrier_18', 'g1_barrier_18': 'g1_box_18'}
DIRV = {'E': (1, 0), 'W': (-1, 0), 'N': (0, 1), 'S': (0, -1), 'NE': (1, 1), 'NW': (-1, 1), 'SE': (1, -1), 'SW': (-1, -1)}
VARIANTS = [dict(name='primary', dirs=4, gamma=0.95, thr_mult=1.0, cont=False),
            dict(name='bvc_8dir', dirs=8, gamma=0.95, thr_mult=1.0, cont=False),
            dict(name='sr_gamma_0.8', dirs=4, gamma=0.8, thr_mult=1.0, cont=False),
            dict(name='sr_gamma_0.99', dirs=4, gamma=0.99, thr_mult=1.0, cont=False),
            dict(name='thr_x0.5', dirs=4, gamma=0.95, thr_mult=0.5, cont=False),
            dict(name='thr_x2', dirs=4, gamma=0.95, thr_mult=2.0, cont=False),
            dict(name='continuous', dirs=4, gamma=0.95, thr_mult=None, cont=True)]
SEED_PLANT, SEED_BOOT = 1120, 1121


# ------------------------------------------------------------------ geometry
def keyof(xy): return {tuple(p): i for i, p in enumerate(np.asarray(xy).astype(int))}


def ray(xy, v):
    """Distance from each cell to the last free cell along v before a non-free cell (0 when the next cell is not free)."""
    k, out = keyof(xy), np.zeros(len(xy))
    for i, (x, y) in enumerate(np.asarray(xy).astype(int)):
        n = 0
        while (x + (n + 1) * v[0], y + (n + 1) * v[1]) in k: n += 1
        out[i] = n * np.hypot(*v)
    return out


def adjacency(xy):
    k = keyof(xy); A = np.zeros((len(xy), len(xy)))
    for i, (x, y) in enumerate(np.asarray(xy).astype(int)):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            j = k.get((x + dx, y + dy))
            if j is not None: A[i, j] = 1
    return A


def bfs(A, src):
    d = np.full(len(A), np.inf); d[src] = 0; fr = list(np.where(src)[0]); n = 0
    while fr:
        n += 1; nxt = [j for i in fr for j in np.where(A[i] > 0)[0] if d[j] == np.inf]
        for j in set(nxt): d[j] = n
        fr = list(set(nxt))
    return d


def bank():
    _, meta = bt.bvc_basis()
    return sorted({m[1] for m in meta}), sorted({m[2] for m in meta})


def bvc_maps(xy, ndir):
    d0s, sigs = bank(); dirs = ('E', 'W', 'N', 'S') if ndir == 4 else tuple(DIRV)
    cols = []
    for th in dirs:
        d = ray(xy, DIRV[th])
        for d0 in d0s:
            for s in sigs: cols.append(np.exp(-((d - d0) ** 2) / (2 * s ** 2)))
    return np.stack(cols, 1)                                      # (cells, units)


def sr_full(xy, gamma):
    A = adjacency(xy); return successor.sr_matrix(A / A.sum(1, keepdims=True), gamma)


# ------------------------------------------------------------------ model change maps on test-world cells
def model_z(before, after):
    d = after - before; d = d - np.nanmedian(d, 0); sd = np.nanstd(before, 0); keep = sd >= 1e-3
    return np.where(keep, d / np.maximum(sd, 1e-3), np.nan)


def model_maps(XY, var):
    """Per test world: z of the BVC bank and of SR columns (units = cells present in both worlds)."""
    out = {}
    for test in WORLDS:
        old = OTHER[test]; xt, xo = XY[test], XY[old]; kt, ko = keyof(xt), keyof(xo)
        it = [i for i, p in enumerate(xt.astype(int)) if tuple(p) in ko]; io = [ko[tuple(p)] for p in xt.astype(int)[it]]
        bt_, bo = bvc_maps(xt, var['dirs']), bvc_maps(xo, var['dirs'])
        bb = np.full_like(bt_, np.nan); bb[it] = bo[io]
        Mt, Mo = sr_full(xt, var['gamma']), sr_full(xo, var['gamma'])
        sa = Mt[:, it]; sb = np.full_like(sa, np.nan); sb[np.ix_(it, range(len(it)))] = Mo[np.ix_(io, io)]
        out[test] = dict(bvc=model_z(bb, bt_), sr=model_z(sb, sa), n_bvc=bt_.shape[1], n_sr=len(it))
    return out


def density(z, thr, cont=False):
    fin = np.isfinite(z).any(1)
    if cont: return np.where(fin, np.nansum(np.maximum(z, 0), 1), np.nan)
    return np.where(fin, (z > thr).sum(1).astype(float), np.nan)


# ------------------------------------------------------------------ statistics on one density map
def nstats(dens, m):
    """m: dict of per-cell maps E, D, B, BVC, SR. All statistics on the cells where every map is finite."""
    ok = np.isfinite(dens)
    for a in m.values(): ok = ok & np.isfinite(a)
    y = dens[ok]; v = {k: a[ok] for k, a in m.items()}; o = dict(n_cells=int(ok.sum()), n_births=float(y.sum()))
    if ok.sum() < 20 or np.ptp(y) == 0: return o
    p = fb.partial
    for k in m: o[f'rho_{k}'] = fb.spear(y, v[k])
    o.update(p_E_g_BVC=p(y, v['E'], (v['BVC'],)), p_E_g_SR=p(y, v['E'], (v['SR'],)), p_E_g_BVC_SR=p(y, v['E'], (v['BVC'], v['SR'])),
             p_BVC_g_E=p(y, v['BVC'], (v['E'],)), p_SR_g_E=p(y, v['SR'], (v['E'],)),
             p_BVC_g_EDB=p(y, v['BVC'], (v['E'], v['D'], v['B'])), p_SR_g_EDB=p(y, v['SR'], (v['E'], v['D'], v['B'])),
             p_E_g_DB=p(y, v['E'], (v['D'], v['B'])))
    nl = fb_dev.pc                                                # registered fallback: decile-dummy controls
    o.update(nl_p_E_g_BVC=nl(y, v['E'], (v['BVC'],)), nl_p_E_g_SR=nl(y, v['E'], (v['SR'],)), nl_p_E_g_BVC_SR=nl(y, v['E'], (v['BVC'], v['SR'])),
             nl_p_BVC_g_E=nl(y, v['BVC'], (v['E'],)), nl_p_SR_g_E=nl(y, v['SR'], (v['E'],)))
    return o


# ------------------------------------------------------------------ loading (same lines as field_birth.score_main)
def load():
    nets = {}
    for f in sorted(glob.glob(str(HERE.parent / 'fbirth' / 'maps_*.npz'))):
        t = Path(f).stem.split('_'); v = np.load(f)
        nets[(t[1], '_'.join(t[2:-1]), int(t[-1]))] = {k: v[k] for k in ('z2000', 'E', 'D', 'B', 'xy')}
    thr = float(np.nanpercentile(np.concatenate([v['z2000'].ravel() for k, v in nets.items() if k[0] == 'own']), Q))
    return nets, thr


def geometry(nets):
    XY = {}
    for (arm, w, seed), v in nets.items():
        if w in XY: assert np.array_equal(XY[w], v['xy'])
        else: XY[w] = v['xy']
    return XY


def gates(nets, thr, XY):
    import pandas as pd
    R = []
    # G1: the 4-direction bank in the box world equals bvc_tuning.bvc_basis() (cell order of bvc_tuning: index (x-1)*18 + (y-1))
    Bref, _ = bt.bvc_basis(); xb = XY['g1_box_18'].astype(int); idx = (xb[:, 0] - 1) * bt.ARENA + (xb[:, 1] - 1)
    g1 = float(np.abs(bvc_maps(XY['g1_box_18'], 4) - Bref.T[idx]).max()); R.append(dict(gate='G1_bvc_box_equals_bvc_tuning', value=g1, passed=g1 < 1e-12))
    # G2: barrier distance from the cell sets (cells in both worlds whose neighbour set differs) reproduces stored B in every network
    worst = 0.0
    for (arm, w, seed), v in nets.items():
        xt, xo = XY[w], XY[OTHER[w]]; kt, ko = keyof(xt), keyof(xo); A = adjacency(xt)
        src = np.array([tuple(p) in ko and any(((p[0] + a, p[1] + b) in kt) != ((p[0] + a, p[1] + b) in ko) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                        for p in xt.astype(int)])
        worst = max(worst, float(np.abs(bfs(A, src) - v['B']).max()))
    R.append(dict(gate='G2_barrier_distance_reproduces_B', value=worst, passed=worst == 0))
    # G3: no world change gives no model births (before = after)
    for name, f in (('bvc', lambda x: bvc_maps(x, 8)), ('sr', lambda x: sr_full(x, 0.95))):
        a = f(XY['g1_barrier_18']); z = model_z(a, a.copy()); n = int(np.nansum(z > 1e-9))
        R.append(dict(gate=f'G3_{name}_identity_no_births', value=n, passed=n == 0))
    # G4: recomputed network threshold equals the section 104 record
    rec = pd.read_csv(HERE.parent / 'fbirth' / 'field_birth.csv'); rv = float(rec[(rec.late == S) & rec.threshold.notna()].threshold.iloc[0])
    R.append(dict(gate='G4_threshold_equals_field_birth_csv', value=thr - rv, passed=abs(thr - rv) < 1e-12, threshold=thr))
    # G5: SR rows sum to 1 / (1 - gamma)
    for gm in (0.8, 0.95, 0.99):
        for w in WORLDS:
            e = float(np.abs(sr_full(XY[w], gm).sum(1) - 1 / (1 - gm)).max()); R.append(dict(gate=f'G5_sr_rowsum_{w}_{gm}', value=e, passed=e < 1e-8))
    # G6: 20 networks, 10 per arm, step 2,000 present
    cnt = {a: sum(k[0] == a for k in nets) for a in ('cross', 'own')}
    R.append(dict(gate='G6_network_count', value=json.dumps(cnt), passed=cnt == {'cross': 10, 'own': 10}))
    return pd.DataFrame(R)


def comp_maps(MM, var, thr):
    t = None if var['cont'] else thr * var['thr_mult']
    return {w: dict(BVC=density(MM[w]['bvc'], t, var['cont']), SR=density(MM[w]['sr'], t, var['cont'])) for w in WORLDS}


def known_answers(nets, thr, MAPS):
    rng = np.random.default_rng(SEED_PLANT); R = []
    for var in VARIANTS:
        CM = MAPS[var['name']]
        for (arm, w, seed), v in sorted(nets.items()):
            if arm != 'cross': continue
            z, zo = v['z2000'], nets[('own', w, seed)]['z2000']; keep = np.isfinite(zo).any(0); ku = np.where(keep)[0]
            N = int(max(0, (z > thr).sum() - (zo > thr).sum())); m = dict(E=v['E'], D=v['D'], B=v['B'], **CM[w])
            for name in ('E', 'BVC', 'SR'):
                wt = m[name]; p = np.where(np.isfinite(wt) & np.isfinite(zo).any(1), wt, 0)
                if p.sum() <= 0:                                      # empty competitor map: no plant possible, recorded as a failure
                    R.append(dict(level='known_answer', variant=var['name'], plant=name, arm='cross', world=w, seed=seed, n_planted=N, note='empty map')); continue
                p = p / p.sum(); zs = zo.copy()
                c, u = rng.choice(len(p), N, p=p), rng.choice(ku, N); zs[c, u] = np.maximum(zs[c, u], 2 * thr)
                R.append(dict(level='known_answer', variant=var['name'], plant=name, arm='cross', world=w, seed=seed, n_planted=N,
                              direction='added' if 'barrier' in w else 'removed', **nstats(density(zs, thr), m)))
    return R


def ka_summary(K):
    """Registered bars. plant BVC (SR): p_C_g_E > 0 in 10/10, |median p_E_g_C| <= 0.1, |median p_E_g_BVC_SR| <= 0.1.
    plant E: p_E_g_BVC, p_E_g_SR, p_E_g_BVC_SR each > 0 in 10/10. Linear and non-linear (fallback) versions."""
    R = []
    for var in K.variant.unique():
        for pre in ('', 'nl_'):
            o = dict(level='ka_summary', variant=var, control='nonlinear' if pre else 'linear')
            for c in ('BVC', 'SR'):
                g = K[(K.variant == var) & (K.plant == c)]
                pos = int((g[f'{pre}p_{c}_g_E'] > 0).sum()); me = float(g[f'{pre}p_E_g_{c}'].median()); mb = float(g[f'{pre}p_E_g_BVC_SR'].median())
                o.update({f'{c}_n': len(g), f'{c}_pos': pos, f'{c}_med_pC': float(g[f'{pre}p_{c}_g_E'].median()), f'{c}_med_pE_g_C': me,
                          f'{c}_med_pE_g_both': mb, f'{c}_pass': bool(pos == 10 and len(g) == 10 and abs(me) <= 0.1 and abs(mb) <= 0.1)})
            g = K[(K.variant == var) & (K.plant == 'E')]
            ps = [int((g[f'{pre}p_E_g_{c}'] > 0).sum()) for c in ('BVC', 'SR', 'BVC_SR')]
            o.update(E_n=len(g), E_pos_g_BVC=ps[0], E_pos_g_SR=ps[1], E_pos_g_both=ps[2], E_med_pE_g_both=float(g[f'{pre}p_E_g_BVC_SR'].median()),
                     E_pass=bool(len(g) == 10 and min(ps) == 10))
            R.append(o)
    return R


def real(nets, thr, MAPS):
    import pandas as pd
    rng = np.random.default_rng(SEED_BOOT); R, S_ = [], []
    direction = lambda arm, w: ('added' if 'barrier' in w else 'removed') if arm == 'cross' else ('own_barrier' if 'barrier' in w else 'own_box')
    for var in VARIANTS:
        CM = MAPS[var['name']]
        for (arm, w, seed), v in sorted(nets.items()):
            m = dict(E=v['E'], D=v['D'], B=v['B'], **CM[w]); dens = density(v['z2000'], thr)
            R.append(dict(level='network', variant=var['name'], arm=arm, direction=direction(arm, w), world=w, seed=seed, **nstats(dens, m)))
            if var['name'] == 'primary' and arm == 'cross':          # collinearity of the predictor maps, cell level
                ok = np.all([np.isfinite(a) for a in m.values()], 0); ks = list(m)
                for i, a in enumerate(ks):
                    for b in ks[i + 1:]:
                        R.append(dict(level='collinearity', variant='primary', arm=arm, direction=direction(arm, w), world=w, seed=seed,
                                      pair=f'{a}-{b}', rho=fb.spear(m[a][ok], m[b][ok]), n_cells=int(ok.sum())))
    df = pd.DataFrame(R); n = df[df.level == 'network']
    cols = [c for c in n.columns if c.startswith(('rho_', 'p_', 'nl_p_'))]
    for var in VARIANTS:
        g0 = n[n.variant == var['name']]
        for a, d in (('cross', 'all'), ('own', 'all'), ('cross', 'added'), ('cross', 'removed'), ('own', 'own_barrier'), ('own', 'own_box')):
            g = g0[(g0.arm == a) & ((g0.direction == d) | (d == 'all'))]; o = dict(level='summary', variant=var['name'], arm=a, direction=d, n=len(g))
            for c in cols:
                o[c], o[c + '_lo'], o[c + '_hi'] = fb.boot(g[c], rng); o[c + '_npos'] = int((g[c] > 0).sum())
            S_.append(o)
        for c in ('p_BVC_g_E', 'p_SR_g_E', 'p_E_g_BVC', 'p_E_g_SR', 'p_E_g_BVC_SR', 'p_BVC_g_EDB', 'p_SR_g_EDB',
                  'nl_p_BVC_g_E', 'nl_p_SR_g_E', 'nl_p_E_g_BVC', 'nl_p_E_g_SR', 'nl_p_E_g_BVC_SR'):
            for a, d in (('all', 'all'), ('added', 'own_barrier'), ('removed', 'own_box')):
                x = g0[(g0.arm == 'cross') & ((g0.direction == a) | (a == 'all'))][c].dropna().values
                y = g0[(g0.arm == 'own') & ((g0.direction == d) | (d == 'all'))][c].dropna().values
                bs = np.median(x[rng.integers(0, len(x), (fb.NBOOT, len(x)))], 1) - np.median(y[rng.integers(0, len(y), (fb.NBOOT, len(y)))], 1)
                S_.append(dict(level='contrast', variant=var['name'], arm='cross_minus_own', direction=a, stat=c, n=len(x), n_own=len(y),
                               value=float(np.median(x) - np.median(y)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5))))
    c = df[df.level == 'collinearity']
    for pr in c.pair.unique():
        g = c[c.pair == pr]; S_.append(dict(level='collinearity_summary', variant='primary', pair=pr, n=len(g), rho=float(g.rho.median()),
                                            rho_min=float(g.rho.min()), rho_max=float(g.rho.max())))
    return R, S_


def model_rows(MAPS, MM_all, XY):
    R = []
    for var in VARIANTS:
        for w in WORLDS:
            m = MAPS[var['name']][w]; D = None
            for c in ('BVC', 'SR'):
                R.append(dict(level='model', variant=var['name'], world=w, model=c, n_units=MM_all[var['name']][w]['n_' + c.lower()],
                              n_cells_finite=int(np.isfinite(m[c]).sum()), total=float(np.nansum(m[c])), n_cells_pos=int((m[c] > 0).sum())))
    return R


def main():
    import pandas as pd
    stage = sys.argv[sys.argv.index('--stage') + 1]
    nets, thr = load(); XY = geometry(nets)
    if stage == 'gates':
        G = gates(nets, thr, XY); G.to_csv(HERE / 'gates.csv', index=False); print(G.to_string(), flush=True)
    MM_all = {v['name']: model_maps(XY, v) for v in VARIANTS}
    MAPS = {v['name']: comp_maps(MM_all[v['name']], v, thr) for v in VARIANTS}
    if stage == 'gates':
        np.savez_compressed(HERE / 'model_maps.npz', **{f'{v}_{w}_{c}': MAPS[v][w][c] for v in MAPS for w in WORLDS for c in ('BVC', 'SR')},
                            **{f'xy_{w}': XY[w] for w in WORLDS})
        print(pd.DataFrame(model_rows(MAPS, MM_all, XY)).to_string(), flush=True); return
    K = pd.DataFrame(known_answers(nets, thr, MAPS)); KS = pd.DataFrame(ka_summary(K))
    if stage == 'ka':
        pd.concat([K, KS], ignore_index=True).to_csv(HERE / 'ka.csv', index=False); print(KS.T.to_string(), flush=True); return
    R, S_ = real(nets, thr, MAPS)
    G = pd.read_csv(HERE / 'gates.csv').assign(level='gate')
    out = pd.concat([G, pd.DataFrame(model_rows(MAPS, MM_all, XY)), K, KS, pd.DataFrame(R), pd.DataFrame(S_)], ignore_index=True)
    out.to_csv(HERE / 'field_birth_race.csv', index=False); print('wrote', len(out), 'rows', flush=True)


if __name__ == '__main__':
    main()
