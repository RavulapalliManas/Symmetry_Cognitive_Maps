"""Ledger section 116: two follow-ups of section 113.
Part A: does the SR change map carry information beyond a smooth geometry-only map centred on the changed cells (A1),
and beyond its own values permuted within barrier-distance bins (A2)?
Part B: a BVC place-cell model (thresholded sums of BVCs, Barry et al. 2006 eq. 3) against E; duplicate fields.
Run on cpu-angad in robust_20261124/EM/ED/fbrace2 (no training; stored maps only):
    python -I fb_race2.py --stage build  -> build.csv, ka2.csv, diag.csv, maps2.npz  (geometry, models, gates, known answers,
                                                                                      diagnostics; no real-network statistic)
    python -I fb_race2.py --stage full   -> field_birth_race2.csv (build rows again, same streams, then real rows)
Reused by import, not reimplemented: fb_race (load, geometry, keyof, adjacency, bfs, bvc_maps, model_maps, comp_maps,
model_z, density, known_answers = the section 113 dose-matched plant; its nstats is replaced by nstats2 for the duration
of a call, and SEED_PLANT and VARIANTS are set per call), field_birth (partial, spear, boot, NBOOT), fb_dev (pc).
Repeated inline lines (they are inline code in fb_race, not functions): the changed-cell set of gate G2 and the
cross-minus-own bootstrap of fb_race.real.
Controls: L = linear rank (fb.partial), N = decile dummies (fb_dev.pc), P = piecewise-linear rank (fb.partial on pw_cols).
Selection run (before registration, plant seeds 1140-1146, outputs sel1/ and sel2/) chose P; the registered known answers
use fresh plant seeds 1160-1166 (permutation seeds +100).
Peak memory, estimated: 20 networks x 324 x 500 x 4 B = 13 MB of z maps; 20 fbdev files read one at a time, 2 x 324 x 500 x
4 B = 1.3 MB kept per file; BVC bank 324 x 260 x 8 B = 0.7 MB; 1,000 place cells x 324 x 8 B x 4 arrays = 10 MB; source
distances 324 x 22 x 8 B; the torch import that bvc_tuning needs about 0.5 GB. Total under 1 GB (bar 2 GB)."""
import sys, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / 'fbrace'))
import fb_race as fr                                              # noqa: E402
fb, fb_dev = fr.fb, fr.fb_dev
pc = fb_dev.pc


def pw_cols(z, q=10):
    """Piecewise-linear rank basis of one conditioning map: decile dummies (fb_dev.dummies) and, per decile bin, the
    bin indicator times rank(z). fb.partial ranks each column; the rank of an indicator is the indicator, and the rank of
    indicator x rank(z) is affine in rank(z) inside the bin, so fb.partial removes a separate line per decile bin."""
    e = np.unique(np.nanpercentile(z, np.linspace(0, 100, q + 1))); b = np.clip(np.searchsorted(e, z, side='right') - 1, 0, max(len(e) - 2, 0))
    r = fb.rk(z); cols = list(fb_dev.dummies(z, q).T) + [np.where(b == k, r, 0.0) for k in np.unique(b)]
    return [c for c in cols if np.ptp(c) > 0]


def ppw(y, x, Z):
    """Partial Spearman with the piecewise-linear rank control (fb.partial on the pw_cols basis of each map in Z)."""
    return fb.partial(y, x, tuple(c for z in Z for c in pw_cols(z)))

W_ADD, W_REM = 'g1_barrier_18', 'g1_box_18'                       # test world of the barrier-added / barrier-removed direction
NPERM, PC_N, PC_K, PC_INPUTS = 200, 1000, 0.8, 10
SEED_PC, SEED_DET, SEED_BOOT = 1150, 1151, 1152
KA_CALLS = [  # name, plant slot target, plant seed (separate from section 113's 1120 and from the selection run's 1140-1146)
    ('A_primary', 'A1', 1160), ('A_bprof', 'BPROF', 1161), ('B_primary', 'PC', 1162),
    ('A_h_x0.5', 'A1h05', 1163), ('A_h_x2', 'A1h2', 1164), ('B_k0.6', 'PC06', 1165), ('B_k0.9', 'PC09', 1166)]
PERM_RNG = [None]


# ------------------------------------------------------------------ geometry
def changed_cells(XY, w):
    """Same expression as fb_race gate G2: cells in both worlds whose 4-neighbour set differs."""
    xt, xo = XY[w], XY[fr.OTHER[w]]; kt, ko = fr.keyof(xt), fr.keyof(xo)
    return np.array([tuple(p) in ko and any(((p[0] + a, p[1] + b) in kt) != ((p[0] + a, p[1] + b) in ko)
                                            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))) for p in xt.astype(int)])


def src_dist(XY, w):
    A = fr.adjacency(XY[w]); src = changed_cells(XY, w)
    return np.stack([fr.bfs(A, np.eye(len(A), dtype=bool)[i]) for i in np.where(src)[0]], 1), fr.bfs(A, src)


def a1_map(Ds, h): return np.exp(-Ds ** 2 / (2 * h ** 2)).sum(1)


def spread(mp, B):
    ok = np.isfinite(mp) & np.isfinite(B); return float((mp[ok] * B[ok]).sum() / mp[ok].sum())


def match_h(Ds, B, target):
    """Bisection on h: spread(A1(h)) = target. spread increases with h."""
    lo, hi = 0.05, 200.0
    if not spread(a1_map(Ds, lo), B) <= target <= spread(a1_map(Ds, hi), B): return np.nan
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if spread(a1_map(Ds, mid), B) < target: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def lag1(mp, xy):
    """Spearman of map values over all 4-neighbour pairs (spatial autocorrelation at lag 1), descriptive."""
    A = fr.adjacency(xy); i, j = np.where(np.triu(A) > 0); ok = np.isfinite(mp[i]) & np.isfinite(mp[j])
    return fb.spear(np.r_[mp[i][ok], mp[j][ok]], np.r_[mp[j][ok], mp[i][ok]])


# ------------------------------------------------------------------ BVC place-cell model (Barry et al. 2006 eq. 3)
def pc_inputs(nb, seed=SEED_PC):
    rng = np.random.default_rng(seed); return np.stack([rng.choice(nb, PC_INPUTS, replace=False) for _ in range(PC_N)])


def pc_rates(bank, idx, T):
    """F_j(x) = Theta(sum_i f_i(x) - T_j), Theta(x) = x for x > 0, else 0 (A = 1). bank (cells, BVCs)."""
    return np.maximum(bank[:, idx].sum(2) - T[None, :], 0)


def pc_world_maps(XY, k, idx=None):
    """Per test world: before (familiar world, on test cells) and after (test world) place-cell maps, z, and full maps."""
    out = {}
    for test in fr.WORLDS:
        old = fr.OTHER[test]; xt, xo = XY[test], XY[old]; ko = fr.keyof(xo)
        it = [i for i, p in enumerate(xt.astype(int)) if tuple(p) in ko]; io = [ko[tuple(p)] for p in xt.astype(int)[it]]
        bt_, bo = fr.bvc_maps(xt, 4), fr.bvc_maps(xo, 4); ix = pc_inputs(bt_.shape[1]) if idx is None else idx
        T = k * bo[:, ix].sum(2).max(0)                           # threshold fixed in the familiar (old) world
        Ft, Fo = pc_rates(bt_, ix, T), pc_rates(bo, ix, T)
        bb = np.full_like(Ft, np.nan); bb[it] = Fo[io]
        out[test] = dict(z=fr.model_z(bb, Ft), Ft=Ft, Fo=Fo, n_active_old=int((Fo.max(0) > 0).sum()))
    return out


# ------------------------------------------------------------------ fields and duplicates
def fields(r, xy, frac=0.5, min_size=3):
    """Fields of one rate map on its own world cells: 4-connected components of cells with
    (r - min) / (max - min) >= frac and at least min_size cells. Returns a list of sets of (x, y)."""
    ok = np.isfinite(r)
    if ok.sum() < 10: return None
    rr, xx = r[ok], xy[ok].astype(int); rg = rr.max() - rr.min()
    if rg < 1e-3: return None
    on = (rr - rr.min()) / rg >= frac; A = fr.adjacency(xx); seen = np.zeros(len(rr), bool); F = []
    for s in np.where(on)[0]:
        if seen[s]: continue
        comp, st = [], [s]; seen[s] = True
        while st:
            i = st.pop(); comp.append(i)
            for j in np.where(A[i] > 0)[0]:
                if on[j] and not seen[j]: seen[j] = True; st.append(j)
        if len(comp) >= min_size: F.append({tuple(xx[i]) for i in comp})
    return F


def classify(fam, xy_f, chg, xy_c, Bc):
    """Per unit: 'single' if one familiar field; 'dup_near' if one familiar field, a changed-world field overlapping it,
    and a changed-world field not overlapping it with a cell at barrier distance <= 2; 'new_far' if such a new field
    exists only farther away. Bc: barrier distance on the changed-world cells xy_c."""
    Ff, Fc = fields(fam, xy_f), fields(chg, xy_c)
    if Ff is None or Fc is None or len(Ff) != 1: return 'not_single'
    f = Ff[0]; bmap = {tuple(p): b for p, b in zip(xy_c.astype(int), Bc)}
    kept = any(g & f for g in Fc); new = [g for g in Fc if not (g & f)]
    if not kept or not new: return 'single'
    return 'dup_near' if any(min(bmap.get(c, np.inf) for c in g) <= 2 for g in new) else 'new_far'


def dup_rates(labels):
    n1 = sum(l != 'not_single' for l in labels)
    return dict(n_units=len(labels), n_single=n1, n_dup_near=sum(l == 'dup_near' for l in labels),
                n_new_far=sum(l == 'new_far' for l in labels),
                frac_dup_near=sum(l == 'dup_near' for l in labels) / n1 if n1 else np.nan,
                frac_new_far=sum(l == 'new_far' for l in labels) / n1 if n1 else np.nan)


def detector_ka(xy, B, rng, trials=500):
    """Synthetic single fields (graph Gaussian, sd 1.5 cells, centre at barrier distance >= 5); plants: none, a bump at
    barrier distance <= 1 and graph distance >= 6 from the centre (near), a bump at barrier distance >= 6 (far)."""
    A = fr.adjacency(xy); G = np.stack([fr.bfs(A, np.eye(len(A), dtype=bool)[i]) for i in range(len(A))])
    res = {k: [] for k in ('none', 'near', 'far')}
    cen = np.where(B >= 5)[0]
    for _ in range(trials):
        c = rng.choice(cen); base = np.exp(-G[c] ** 2 / (2 * 1.5 ** 2))
        for kind in res:
            if kind == 'none': chg = base
            else:
                cand = np.where((G[c] >= 6) & ((B <= 1) if kind == 'near' else (B >= 6)))[0]
                if len(cand) == 0: res[kind].append('no_site'); continue
                chg = base + np.exp(-G[rng.choice(cand)] ** 2 / (2 * 1.5 ** 2))
            res[kind].append(classify(base, xy, chg, xy, B))
    return {k: dup_rates(v) for k, v in res.items()}


# ------------------------------------------------------------------ statistics per density map
def nstats2(dens, m):
    """m holds E, D, B, SR, A1, A1h05, A1h2, PC, PC06, PC09 (and BVC, BPROF slots). Linear rank partials (fb.partial)
    and decile-dummy partials (fb_dev.pc), both co-primary."""
    keys = ('E', 'D', 'B', 'SR', 'A1', 'PC')
    ok = np.isfinite(dens)
    for k in keys: ok = ok & np.isfinite(m[k])
    y = dens[ok]; v = {k: a[ok] for k, a in m.items()}; o = dict(n_cells=int(ok.sum()), n_births=float(y.sum()))
    if ok.sum() < 20 or np.ptp(y) == 0: return o
    for k in ('E', 'SR', 'A1', 'PC', 'B'): o[f'rho_{k}'] = fb.spear(y, v[k])
    L = lambda a, b, Z: fb.partial(y, v[a] if isinstance(a, str) else a, tuple(v[z] for z in Z))
    N = lambda a, b, Z: pc(y, v[a] if isinstance(a, str) else a, dec=tuple(v[z] for z in Z))
    P = lambda a, b, Z: ppw(y, v[a] if isinstance(a, str) else a, tuple(v[z] for z in Z))
    for pre, f in (('L_', L), ('N_', N), ('P_', P)):
        o[pre + 'SR_g_E'] = f('SR', None, ('E',)); o[pre + 'SR_g_E_A1'] = f('SR', None, ('E', 'A1'))
        o[pre + 'A1_g_E_SR'] = f('A1', None, ('E', 'SR')); o[pre + 'SR_g_EDBA1'] = f('SR', None, ('E', 'D', 'B', 'A1'))
        o[pre + 'A1_g_E'] = f('A1', None, ('E',))
        for h in ('A1h05', 'A1h2'):
            o[pre + f'SR_g_E_{h}'] = f('SR', None, ('E', h)); o[pre + f'{h}_g_E_SR'] = f(h, None, ('E', 'SR'))
        for c in ('PC', 'PC06', 'PC09'):
            o[pre + f'{c}_g_E'] = f(c, None, ('E',)); o[pre + f'E_g_{c}'] = f('E', None, (c,))
        o[pre + 'PC_g_EDB'] = f('PC', None, ('E', 'D', 'B')); o[pre + 'PC_g_E_SR'] = f('PC', None, ('E', 'SR'))
        o[pre + 'E_g_PC_SR'] = f('E', None, ('PC', 'SR'))
    # A2: SR values permuted within integer barrier-distance bins (keeps the B profile of SR, destroys the rest)
    rng = PERM_RNG[0]; sr, b = v['SR'], v['B']; bins = [np.where(b == u)[0] for u in np.unique(b)]
    a2 = {k: [] for k in ('L_A2_g_E_A1', 'N_A2_g_E_A1', 'P_A2_g_E_A1', 'L_A2_g_E', 'N_A2_g_E', 'P_A2_g_E')}
    for _ in range(NPERM):
        p = sr.copy()
        for ix in bins: p[ix] = sr[rng.permutation(ix)]
        a2['L_A2_g_E_A1'].append(L(p, None, ('E', 'A1'))); a2['N_A2_g_E_A1'].append(N(p, None, ('E', 'A1')))
        a2['L_A2_g_E'].append(L(p, None, ('E',))); a2['N_A2_g_E'].append(N(p, None, ('E',)))
        a2['P_A2_g_E_A1'].append(P(p, None, ('E', 'A1'))); a2['P_A2_g_E'].append(P(p, None, ('E',)))
    for k, a in a2.items():
        a = np.array(a); o[k] = float(np.nanmedian(a)); ref = o[k.replace('A2', 'SR')]
        o[k + '_permp'] = float((1 + (a >= ref).sum()) / (1 + np.isfinite(a).sum()))
        o[k.replace('A2', 'SRminusA2')] = ref - o[k]
    return o


# ------------------------------------------------------------------ maps
def build_maps(nets, thr, XY):
    var = fr.VARIANTS[0]; MM = fr.model_maps(XY, var); CM = fr.comp_maps(MM, var, thr)
    G, out, info = [], {}, []
    ref = np.load(HERE.parent / 'fbrace' / 'model_maps.npz')
    for w in fr.WORLDS:
        for c in ('BVC', 'SR'):
            d = float(np.nanmax(np.abs(CM[w][c] - ref[f'primary_{w}_{c}']))); G.append(dict(gate=f'H1_{c}_{w}_equals_s113_model_maps', value=d, passed=d == 0))
    PCm = {k: pc_world_maps(XY, k) for k in (PC_K, 0.6, 0.9)}
    # gate H3: one BVC per cell and T = 0 reproduces the section 113 BVC density
    nb = fr.bvc_maps(XY[W_ADD], 4).shape[1]
    for w in fr.WORLDS:
        old = fr.OTHER[w]; xt, xo = XY[w], XY[old]; ko = fr.keyof(xo)
        it = [i for i, p in enumerate(xt.astype(int)) if tuple(p) in ko]; io = [ko[tuple(p)] for p in xt.astype(int)[it]]
        bt_, bo = fr.bvc_maps(xt, 4), fr.bvc_maps(xo, 4); ix = np.arange(nb)[:, None]
        Ft, Fo = pc_rates(bt_, ix, np.zeros(nb)), pc_rates(bo, ix, np.zeros(nb)); bb = np.full_like(Ft, np.nan); bb[it] = Fo[io]
        d = float(np.nanmax(np.abs(fr.density(fr.model_z(bb, Ft), thr) - CM[w]['BVC'])))
        G.append(dict(gate=f'H3_pc_reduces_to_bvc_{w}', value=d, passed=d == 0))
    for w in fr.WORLDS:
        Ds, Bw = src_dist(XY, w); B_net = [v['B'] for k, v in nets.items() if k[1] == w]
        d = max(float(np.abs(Bw - b).max()) for b in B_net); G.append(dict(gate=f'H2_changed_cell_distance_equals_B_{w}', value=d, passed=d == 0))
        sr = CM[w]['SR']; target = spread(sr, Bw); h = match_h(Ds, Bw, target)
        A1 = a1_map(Ds, h); A1h05, A1h2 = a1_map(Ds, h * 0.5), a1_map(Ds, h * 2)
        bprof = sr.copy(); fin = np.isfinite(sr)
        for u in np.unique(Bw[fin]): bprof[fin & (Bw == u)] = np.nanmean(sr[fin & (Bw == u)])
        pcd = {nm: fr.density(PCm[k][w]['z'], thr) for nm, k in (('PC', PC_K), ('PC06', 0.6), ('PC09', 0.9))}
        out[w] = dict(SR=sr, BVC=CM[w]['BVC'], A1=A1, A1h05=A1h05, A1h2=A1h2, BPROF=bprof, **pcd)
        ok = np.isfinite(sr)
        info.append(dict(level='bandwidth', world=w, n_src=int(Ds.shape[1]), h=h, spread_SR=target, spread_A1=spread(A1, Bw),
                         rho_SR_B=fb.spear(sr[ok], Bw[ok]), rho_A1_B=fb.spear(A1[ok], Bw[ok]), rho_SR_A1=fb.spear(sr[ok], A1[ok]),
                         lag1_SR=lag1(sr, XY[w]), lag1_A1=lag1(A1, XY[w]),
                         rho_PC_SR=fb.spear(pcd['PC'][ok], sr[ok]), rho_PC_BVC=fb.spear(pcd['PC'][ok], CM[w]['BVC'][ok]),
                         rho_PC_B=fb.spear(pcd['PC'][ok], Bw[ok]),
                         pc_births=float(np.nansum(pcd['PC'])), pc_cells_pos=int((pcd['PC'] > 0).sum()),
                         pc_active_old=PCm[PC_K][w]['n_active_old'], pc_units_kept=int(np.isfinite(PCm[PC_K][w]['z']).any(0).sum())))
    return out, PCm, G, info


def run_ka(nets, thr, MAPS):
    """fb_race.known_answers with nstats2; the 'BVC' slot carries the plant target of each call."""
    import pandas as pd
    R = []; old = (fr.nstats, fr.SEED_PLANT, fr.VARIANTS)
    try:
        fr.nstats = nstats2
        for name, slot, seed in KA_CALLS:
            fr.SEED_PLANT, fr.VARIANTS = seed, [dict(name=name)]; PERM_RNG[0] = np.random.default_rng(seed + 100)
            CM = {name: {w: dict(MAPS[w], BVC=MAPS[w][slot]) for w in fr.WORLDS}}
            R += [dict(r, call=name, plant=r['plant'] if r['plant'] != 'BVC' else slot) for r in fr.known_answers(nets, thr, CM)]
    finally:
        fr.nstats, fr.SEED_PLANT, fr.VARIANTS = old
    return pd.DataFrame(R)


def ka_bars(K):
    """Registered bars, linear (L_) and decile-dummy (N_) controls, each 10 cross networks."""
    R = []
    def row(call, test, ctrl, stat, kind, val, n):
        bar = {'pos10': 'n_pos == 10', 'abs01': '|median| <= 0.1'}[kind]
        ok = (val == 10 and n == 10) if kind == 'pos10' else (abs(val) <= 0.1 and n == 10)
        R.append(dict(level='ka_bar', call=call, test=test, control=ctrl, stat=stat, bar=bar, value=float(val), n=n, passed=bool(ok)))
    for ctrl in ('L', 'N', 'P'):
        for call, h in (('A_primary', 'A1'), ('A_h_x0.5', 'A1h05'), ('A_h_x2', 'A1h2')):
            sfx = '' if h == 'A1' else '_' + h
            g = K[(K.call == call) & (K.plant == 'SR')]; s1 = f'{ctrl}_SR_g_E{"_A1" if h == "A1" else sfx}'; s2 = f'{ctrl}_{h}_g_E_SR'
            row(call, 'SR_plant', ctrl, s1, 'pos10', int((g[s1] > 0).sum()), len(g)); row(call, 'SR_plant', ctrl, s2, 'abs01', g[s2].median(), len(g))
            g = K[(K.call == call) & (K.plant == h)]
            row(call, 'A1_plant', ctrl, s1, 'abs01', g[s1].median(), len(g)); row(call, 'A1_plant', ctrl, s2, 'pos10', int((g[s2] > 0).sum()), len(g))
        g = K[(K.call == 'A_primary') & (K.plant == 'SR')]; s = f'{ctrl}_SRminusA2_g_E_A1'
        row('A_primary', 'SR_plant_beats_A2', ctrl, s, 'pos10', int((g[s] > 0).sum()), len(g))
        g = K[(K.call == 'A_bprof') & (K.plant == 'BPROF')]; s = f'{ctrl}_SRminusA2_g_E'
        row('A_bprof', 'Bprofile_plant_A2_matches_SR', ctrl, s, 'abs01', g[s].median(), len(g))
        for call, c in (('B_primary', 'PC'), ('B_k0.6', 'PC06'), ('B_k0.9', 'PC09')):
            g = K[(K.call == call) & (K.plant == c)]
            row(call, 'PC_plant', ctrl, f'{ctrl}_{c}_g_E', 'pos10', int((g[f'{ctrl}_{c}_g_E'] > 0).sum()), len(g))
            row(call, 'PC_plant', ctrl, f'{ctrl}_E_g_{c}', 'abs01', g[f'{ctrl}_E_g_{c}'].median(), len(g))
            g = K[(K.call == call) & (K.plant == 'E')]
            row(call, 'E_plant', ctrl, f'{ctrl}_E_g_{c}', 'pos10', int((g[f'{ctrl}_E_g_{c}'] > 0).sum()), len(g))
    return pd_frame(R)


def pd_frame(R):
    import pandas as pd
    return pd.DataFrame(R)


# ------------------------------------------------------------------ diagnosis of the section 113 BVC known answer
def diagnose(nets, thr):
    """Planted data only. fb_race.known_answers and fb_race.nstats unchanged, primary variant, section 113 maps.
    D1 seed 1120 (reproduces ka.csv); D2 ten other plant seeds; D3 noise = own z with cells permuted (same permutation
    for all units; destroys the spatial structure of the noise, keeps its births count, so the dose is unchanged);
    D4 noise = 0 (no noise births; dose = all cross births)."""
    import pandas as pd
    var = fr.VARIANTS[0]; MAPS = {'primary': fr.comp_maps(fr.model_maps(fr.geometry(nets), var), var, thr)}
    old = (fr.SEED_PLANT, fr.VARIANTS); R = []
    def shuf(seed):
        rng = np.random.default_rng(seed); n2 = {}
        for k, v in nets.items():
            if k[0] == 'own':
                z = v['z2000']; n2[k] = dict(v, z2000=z[rng.permutation(len(z))])
            else: n2[k] = v
        return n2
    zero = {k: (dict(v, z2000=np.where(np.isfinite(v['z2000']), 0.0, np.nan)) if k[0] == 'own' else v) for k, v in nets.items()}
    try:
        fr.VARIANTS = [var]
        for tag, seeds, nn in (('D1_seed1120', [1120], lambda s: nets), ('D2_other_seeds', range(2001, 2011), lambda s: nets),
                               ('D3_noise_cells_permuted', range(2001, 2011), lambda s: shuf(s + 500)), ('D4_no_noise', range(2001, 2011), lambda s: zero)):
            for s in seeds:
                fr.SEED_PLANT = s; K = pd.DataFrame(fr.known_answers(nn(s), thr, MAPS))
                for p in ('BVC', 'SR'):
                    g = K[K.plant == p]
                    R.append(dict(level='diag', diag=tag, seed=s, plant=p, n=len(g), med_L_pE_g_C=float(g[f'p_E_g_{p}'].median()),
                                  med_N_pE_g_C=float(g[f'nl_p_E_g_{p}'].median()), npos_L_pC_g_E=int((g[f'p_{p}_g_E'] > 0).sum()),
                                  med_rho_E=float(g.rho_E.median()), med_rho_C=float(g[f'rho_{p}'].median()), med_n_planted=float(g.n_planted.median())))
    finally:
        fr.SEED_PLANT, fr.VARIANTS = old
    return pd.DataFrame(R)


# ------------------------------------------------------------------ real rows (full stage only)
def real(nets, thr, MAPS):
    import pandas as pd
    rng = np.random.default_rng(SEED_BOOT); R, S_ = [], []
    direction = lambda arm, w: ('added' if 'barrier' in w else 'removed') if arm == 'cross' else ('own_barrier' if 'barrier' in w else 'own_box')
    PERM_RNG[0] = np.random.default_rng(1153)
    for (arm, w, seed), v in sorted(nets.items()):
        m = dict(E=v['E'], D=v['D'], B=v['B'], **MAPS[w])
        R.append(dict(level='network', arm=arm, direction=direction(arm, w), world=w, seed=seed, **nstats2(fr.density(v['z2000'], thr), m)))
        if arm == 'cross':
            ok = np.all([np.isfinite(m[k]) for k in ('E', 'D', 'B', 'SR', 'A1', 'PC')], 0)
            for a, b in (('SR', 'A1'), ('E', 'A1'), ('B', 'A1'), ('E', 'PC'), ('SR', 'PC'), ('B', 'PC'), ('E', 'SR')):
                R.append(dict(level='collinearity', arm=arm, direction=direction(arm, w), world=w, seed=seed, pair=f'{a}-{b}', rho=fb.spear(m[a][ok], m[b][ok]), n_cells=int(ok.sum())))
    df = pd.DataFrame(R); n = df[df.level == 'network']
    cols = [c for c in n.columns if c.startswith(('rho_', 'L_', 'N_', 'P_')) and not c.endswith('_permp')]
    for a, d in (('cross', 'all'), ('own', 'all'), ('cross', 'added'), ('cross', 'removed'), ('own', 'own_barrier'), ('own', 'own_box')):
        g = n[(n.arm == a) & ((n.direction == d) | (d == 'all'))]; o = dict(level='summary', arm=a, direction=d, n=len(g))
        for c in cols: o[c], o[c + '_lo'], o[c + '_hi'] = fb.boot(g[c], rng); o[c + '_npos'] = int((g[c] > 0).sum())
        S_.append(o)
    for c in cols:
        if c.startswith('rho_'): continue
        for a, d in (('all', 'all'), ('added', 'own_barrier'), ('removed', 'own_box')):
            x = n[(n.arm == 'cross') & ((n.direction == a) | (a == 'all'))][c].dropna().values
            y = n[(n.arm == 'own') & ((n.direction == d) | (d == 'all'))][c].dropna().values
            bs = np.median(x[rng.integers(0, len(x), (fb.NBOOT, len(x)))], 1) - np.median(y[rng.integers(0, len(y), (fb.NBOOT, len(y)))], 1)
            S_.append(dict(level='contrast', arm='cross_minus_own', direction=a, stat=c, n=len(x), n_own=len(y),
                           value=float(np.median(x) - np.median(y)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5))))
    c = df[df.level == 'collinearity']
    for pr in c.pair.unique():
        g = c[c.pair == pr]; S_.append(dict(level='collinearity_summary', pair=pr, n=len(g), rho=float(g.rho.median()), rho_min=float(g.rho.min()), rho_max=float(g.rho.max())))
    return R, S_


def net_duplicates(XY, Bw):
    """Step 0 (parent): inserted = own_box networks (familiar m[0] box world, changed m_other barrier world);
    removed = cross g1_box_18 networks (familiar m_other barrier world, changed m[0] box world).
    Learned: inserted = cross g1_barrier_18 m[step 2000] against the same seed's parent in the box world (own_box m[0]);
    no-change control = own networks m[step 2000] against m[0] in the same world. Detector known answer on network maps:
    own_box m[0] single-field units, the plant adds a bump (graph Gaussian sd 1.5, amplitude = map range) at barrier distance
    <= 1 of the barrier world and graph distance >= 6 from the field, on the barrier-world cells."""
    R = []; d = HERE.parent / 'fbdev'; ld = lambda a, w, s: np.load(d / f'dev_{a}_{w}_{s}.npz')
    rng = np.random.default_rng(SEED_DET + 1)
    xb, xr = XY[W_REM], XY[W_ADD]; kb = fr.keyof(xb); ir = np.array([kb[tuple(p)] for p in xr.astype(int)])
    Ar = fr.adjacency(xr); Gr = np.stack([fr.bfs(Ar, np.eye(len(Ar), dtype=bool)[i]) for i in range(len(Ar))])
    for s in range(20, 25):
        ob, cb, cr = ld('own', W_REM, s), ld('cross', W_REM, s), ld('cross', W_ADD, s)
        assert np.array_equal(ob['xy'], xb) and np.array_equal(cb['xy'], xb) and np.array_equal(cr['xy'], xr)
        i0 = list(ob['ck']).index(0); fam_b = ob['m'][i0]                  # parent in box world, 324 cells
        chg_r = ob['m_other'][ir]                                         # parent in barrier world on barrier cells
        same = float(np.nanmax(np.abs(chg_r - cr['m'][list(cr['ck']).index(0)])))
        lab = [classify(fam_b[:, u], xb, chg_r[:, u], xr, Bw[W_ADD]) for u in range(500)]
        R.append(dict(level='dup_net', comparison='step0_inserted', seed=s, parent_identity_maxdiff=same, **dup_rates(lab)))
        ifc = list(cb['ck']).index(0); fam_r_full = cb['m_other']; okr = np.isfinite(fam_r_full).all(1)
        lab = [classify(fam_r_full[okr, u], xb[okr], cb['m'][ifc][:, u], xb, Bw[W_REM]) for u in range(500)]
        R.append(dict(level='dup_net', comparison='step0_removed', seed=s, **dup_rates(lab)))
        i2 = list(cr['ck']).index(2000)
        lab = [classify(fam_b[:, u], xb, cr['m'][i2][:, u], xr, Bw[W_ADD]) for u in range(500)]
        R.append(dict(level='dup_net', comparison='step2000_inserted', seed=s, **dup_rates(lab)))
        for w in (W_REM, W_ADD):
            o = ld('own', w, s); j0, j2 = list(o['ck']).index(0), list(o['ck']).index(2000)
            lab = [classify(o['m'][j0][:, u], XY[w], o['m'][j2][:, u], XY[w], Bw[w]) for u in range(500)]
            R.append(dict(level='dup_net', comparison=f'step2000_nochange_{w}', seed=s, **dup_rates(lab)))
        # detector known answer on network maps (barrier-world parent maps, plant on the same map, same world)
        lab = []
        for u in range(500):
            r = chg_r[:, u]; F = fields(r, xr)
            if F is None or len(F) != 1: continue
            fcells = [fr.keyof(xr)[c] for c in F[0]]; dist = Gr[fcells].min(0)
            cand = np.where((dist >= 6) & (Bw[W_ADD] <= 1))[0]
            if len(cand) == 0: lab.append('no_site'); continue
            bump = (np.nanmax(r) - np.nanmin(r)) * np.exp(-Gr[rng.choice(cand)] ** 2 / (2 * 1.5 ** 2))
            lab.append(classify(r, xr, r + bump, xr, Bw[W_ADD]))
        R.append(dict(level='dup_net_ka', comparison='plant_near_on_network_maps', seed=s, **dup_rates([l for l in lab if l != 'no_site']), n_no_site=lab.count('no_site')))
        del ob, cb, cr
    return R


def model_duplicates(PCm, XY, Bw):
    R = []
    for w, comp in ((W_ADD, 'inserted'), (W_REM, 'removed')):
        old = fr.OTHER[w]; Ft, Fo = PCm[PC_K][w]['Ft'], PCm[PC_K][w]['Fo']
        lab = [classify(Fo[:, u], XY[old], Ft[:, u], XY[w], Bw[w]) for u in range(Ft.shape[1])]
        R.append(dict(level='dup_model', comparison=comp, model='BVC_place_cell', **dup_rates(lab)))
    return R


# ------------------------------------------------------------------ main
def main():
    import pandas as pd
    stage = sys.argv[sys.argv.index('--stage') + 1]
    nets, thr = fr.load(); XY = fr.geometry(nets)
    MAPS, PCm, G, info = build_maps(nets, thr, XY)
    Bw = {w: src_dist(XY, w)[1] for w in fr.WORLDS}
    # gate H0: the unchanged section 113 plant and statistics reproduce ka.csv (primary variant)
    ref = pd.read_csv(HERE.parent / 'fbrace' / 'ka.csv'); ref = ref[(ref.level == 'known_answer') & (ref.variant == 'primary')].reset_index(drop=True)
    D = diagnose(nets, thr); d1 = D[D.diag == 'D1_seed1120']
    rb = ref[ref.plant == 'BVC'].p_E_g_BVC.median(); G.append(dict(gate='H0_s113_ka_reproduced_median_pE_g_BVC', value=float(d1[d1.plant == 'BVC'].med_L_pE_g_C.iloc[0] - rb), passed=abs(d1[d1.plant == 'BVC'].med_L_pE_g_C.iloc[0] - rb) < 1e-12))
    G.append(dict(gate='H4_threshold', value=thr, passed=True))
    det = detector_ka(XY[W_ADD], Bw[W_ADD], np.random.default_rng(SEED_DET))
    DET = [dict(level='detector_ka', plant=k, **v) for k, v in det.items()]
    MD = model_duplicates(PCm, XY, Bw)
    K = run_ka(nets, thr, MAPS); KB = ka_bars(K)
    build = pd.concat([pd.DataFrame(G).assign(level='gate'), pd.DataFrame(info), pd.DataFrame(DET), pd.DataFrame(MD)], ignore_index=True)
    if stage == 'build':
        build.to_csv(HERE / 'build.csv', index=False); D.to_csv(HERE / 'diag.csv', index=False)
        pd.concat([K.assign(level='known_answer'), KB], ignore_index=True).to_csv(HERE / 'ka2.csv', index=False)
        np.savez_compressed(HERE / 'maps2.npz', **{f'{w}_{k}': a for w in fr.WORLDS for k, a in MAPS[w].items()})
        print(build.to_string(), flush=True); print(KB.to_string(), flush=True)
        print(D.groupby(['diag', 'plant'])[['med_L_pE_g_C', 'med_N_pE_g_C', 'med_rho_E', 'med_rho_C', 'med_n_planted']].median().to_string(), flush=True)
        return
    R, S_ = real(nets, thr, MAPS); ND = net_duplicates(XY, Bw)
    out = pd.concat([build, D, K.assign(level='known_answer'), KB, pd.DataFrame(R), pd.DataFrame(S_), pd.DataFrame(ND)], ignore_index=True)
    out.to_csv(HERE / 'field_birth_race2.csv', index=False); print('wrote', len(out), 'rows', flush=True)


if __name__ == '__main__':
    main()
