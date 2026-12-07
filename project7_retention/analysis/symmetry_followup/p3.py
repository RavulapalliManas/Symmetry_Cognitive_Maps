#!/usr/bin/env python3
"""P3: step 0 beside the Fig. 2 measures (replicate networks) and silencing / randomising the heading on one network set
(frozen.json, P3). No training.

Stages: rebuild (exact step-0 check), step0 (--set compartment|c4), silence (--set translation|rotation|s1|s2|s4), planted.
Peak memory: 40,000 x 500 x 4 B = 80 MB plus two float64 fold copies (160 MB each), torch 350 MB; bound 0.9 GB.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from project7_retention.analysis.symmetry_followup import common as C  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

OUT = C.P / 'p3'
FRACS = tuple(round(0.1 * i, 1) for i in range(11))
RANDOM = (0.2, 0.4, 0.6, 0.8, 1.0)
N_SIL = 20000
N_SHUF = 20


# ---------------------------------------------------------------- data and states
def load_paths(store, seed, n_states, k=5):
    import torch
    from project5_symmetry.analysis.stage2_retention import LazyTrajectoryDataset
    ds = LazyTrajectoryDataset(str(store))
    out, tot = [], 0
    for idx in torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed)):
        obs, act, pos, hd = ds[int(idx)]
        T = act.shape[0] - k
        out.append((int(idx), obs.numpy(), act.numpy(), pos.numpy().astype(int), hd.numpy().astype(int)))
        tot += T
        if tot >= n_states:
            break
    return out


def lesion_act(A, frac, mode, seed):
    """A (n, T, 5). silence: heading block 0 on a fraction of steps; randomise: a uniformly random one-hot. frac 1 hits every
    step (lesion_compartments.collect_lesioned's rule, one generator for the set)."""
    A = A.copy()
    if frac <= 0:
        return A
    rng = np.random.default_rng([seed, int(round(frac * 1000)), mode == 'randomise'])
    hit = rng.random(A.shape[:2]) < frac
    if mode == 'silence':
        A[..., 1:][hit] = 0.0
    else:
        A[..., 1:][hit] = np.eye(4, dtype=A.dtype)[rng.integers(0, 4, int(hit.sum()))]
    return A


def states(model, paths, frac=0.0, mode='silence', seed=0, k=5):
    import torch
    O = torch.from_numpy(np.stack([p[1] for p in paths])); A0 = np.stack([p[2] for p in paths])
    A = torch.from_numpy(lesion_act(A0, frac, mode, seed))
    T = A.shape[1]
    torch.manual_seed(seed)
    res = []
    with torch.no_grad():
        for b in range(0, len(paths), 100):
            res.append(model._forward_main_trajectory(O[b:b + 100, :T], A[b:b + 100])[:, :T - k].numpy())
    H = np.concatenate(res)
    n, T2, U = H.shape
    pos = np.stack([p[3][:T2] for p in paths]).reshape(-1, 2); hd = np.stack([p[4][:T2] for p in paths]).reshape(-1)
    tid = np.repeat([p[0] for p in paths], T2)
    return H.reshape(-1, U), pos, hd, tid


# ---------------------------------------------------------------- measures
def group_sum(H, code, n):
    import scipy.sparse as sp
    return np.asarray(sp.csr_matrix((np.ones(len(code)), (code, np.arange(len(code)))), shape=(n, len(code))) @ H.astype(np.float64))


def rate_maps(H, pos, size):
    """(U, size, size) occupancy-normalised maps, visited mask, occupancy; positions are (col, row) >= 1."""
    flat = (pos[:, 0] - 1) * size + (pos[:, 1] - 1)
    n = np.bincount(flat, minlength=size * size).astype(float)
    s = group_sum(H, flat, size * size)
    m = np.where(n[:, None] > 0, s / np.maximum(n, 1)[:, None], 0.0)
    return m.T.reshape(-1, size, size), (n > 0).reshape(size, size), n.reshape(size, size)


def si_fields(H, pos, size):
    """Skaggs information and number of fields per unit (cell_properties and field_stats definitions)."""
    from project5_symmetry.analysis.field_stats import count_fields
    r, vis, occ = rate_maps(H, pos, size)
    p = occ[vis] / occ[vis].sum()
    rm = r[:, vis]; rbar = (rm * p).sum(1)
    ratio = np.divide(rm, rbar[:, None], out=np.zeros_like(rm), where=rbar[:, None] > 1e-9)
    si = np.nansum(p * ratio * np.log2(np.where(ratio > 0, ratio, 1.0)), 1)
    nf = np.array([count_fields(r[u], ~vis)[0] for u in range(len(r))])
    return si, nf


def mvl_tables(H, pos, hd, size=40):
    """Position-controlled heading rates (U, 4): mean over the cells visited in all 4 headings of the cell x heading means."""
    cell = (pos[:, 0] * size + pos[:, 1])
    uc, ci = np.unique(cell, return_inverse=True)
    code = ci * 4 + hd
    n = np.bincount(code, minlength=len(uc) * 4).astype(float)
    s = group_sum(H, code, len(uc) * 4)
    n4 = n.reshape(-1, 4); ok = (n4 >= 3).all(1)
    return (s.reshape(-1, 4, H.shape[1])[ok] / n4[ok][:, :, None]).mean(0).T, int(ok.sum())


def mvl(rates):
    """|sum r e^{i theta}| / sum r over 4 headings; 0 where the sum is not positive."""
    tot = rates.sum(1)
    return np.divide(np.abs((rates * np.exp(1j * np.pi / 2 * np.arange(4))).sum(1)), tot, out=np.zeros(len(tot)), where=tot > 1e-9)


def directional(H, pos, hd, tid, seed, n_shuf=N_SHUF):
    """Median MVL, fraction of units above the 95th centile of their own shuffle (heading circularly shifted inside each path
    by 20 or more steps, or a third of a short segment, position left in place), and the shuffle median."""
    rng = np.random.default_rng(seed)
    r, ncell = mvl_tables(H, pos, hd)
    obs = mvl(r)
    starts = np.flatnonzero(np.r_[True, np.diff(tid) != 0]); ends = np.r_[starts[1:], len(tid)]
    sh = np.empty((n_shuf, H.shape[1]))
    for i in range(n_shuf):
        h2 = hd.copy()
        for s_, e_ in zip(starts, ends):
            L = e_ - s_
            if L >= 3:
                lo = min(20, L // 3)
                h2[s_:e_] = np.roll(hd[s_:e_], int(rng.integers(lo, L - lo + 1)))
        sh[i] = mvl(mvl_tables(H, pos, h2)[0])
    q = np.quantile(sh, 0.95, axis=0)
    live = H.std(0) > 1e-8
    return dict(mvl_median=float(np.median(obs[live])), mvl_shuffle_median=float(np.median(np.median(sh, 0)[live])),
                frac_directional=float((obs > q)[live].mean()), n_live=int(live.sum()), n_cells_hd=ncell)


def half_turn_repetition(H, pos, size=18):
    """Median over the 100 most variable units of corr(map, half-turned map)."""
    r, vis, _ = rate_maps(H, pos, size)
    ok = vis & vis[::-1, ::-1]
    top = np.argsort(H.var(0))[-100:]
    rs = []
    for u in top:
        a, b = r[u][ok], r[u][::-1, ::-1][ok]
        if a.std() > 1e-8:
            rs.append(np.corrcoef(a, b)[0, 1])
    return float(np.median(rs))


def room_decoders(H, room, loc, tid, seed, path_too=True):
    """path (GroupKFold 5 by path) and block (paths and local cells split in halves, 2 x 2) logistic room accuracy."""
    from sklearn.model_selection import GroupKFold
    from project5_symmetry.analysis.room_decoding_block import fit_score
    from project5_symmetry.analysis.run_compartments import SIZE, _balance
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    m = room >= 0
    Hm, y, L, t = H[m], room[m], loc[m], tid[m]
    keep = _balance(y, rng)
    Hm, y, L, t = Hm[keep], y[keep], L[keep], t[keep]
    cells = L[:, 0] * SIZE + L[:, 1]
    make = lambda: LogisticRegression(max_iter=2000)  # noqa: E731
    p = np.full_like(y, -1)
    if path_too:
        for tr, te in GroupKFold(n_splits=5).split(Hm, y, groups=t):
            p[te] = fit_score(make, Hm, y, tr, te)
    us, cs = np.unique(t), np.unique(cells)
    rng.shuffle(us); rng.shuffle(cs)
    th, ch = np.array_split(us, 2), np.array_split(cs, 2)
    acc = []
    for i in (0, 1):
        for j in (0, 1):
            tr = np.isin(t, th[i]) & np.isin(cells, ch[j]); te = np.isin(t, th[1 - i]) & np.isin(cells, ch[1 - j])
            if tr.sum() >= 50 and te.sum() >= 50 and len(np.unique(y[tr])) == 2:
                acc.append(np.mean(fit_score(make, Hm, y, np.flatnonzero(tr), np.flatnonzero(te)) == y[te]))
    return (float(np.mean(p == y)) if path_too else np.nan), float(np.mean(acc)), len(y)


def common_units(H, pos, hd, tid, size, seed):
    si, nf = si_fields(H, pos, size)
    place = (si >= 0.3) & (nf >= 1)
    d = dict(spatial_info_all=float(np.mean(si)), fields_all=float(np.mean(nf)), frac_place=float(place.mean()),
             spatial_info=float(si[place].mean()) if place.any() else np.nan,
             fields=float(nf[place].mean()) if place.any() else np.nan)
    return d | directional(H, pos, hd, tid, seed)


def measure(H, pos, hd, tid, setname, seed, full=True):
    from project5_symmetry.analysis.phase_decoding_block import block_decode
    from project5_symmetry.analysis.run_compartments import label_rooms, repetition_index, decode_room
    out = {}
    if setname in ('translation', 'rotation'):
        room, loc = label_rooms(pos, setname)
        k = room >= 0
        rep, nc = repetition_index(H[k], room[k], loc[k])
        path, block, nn = room_decoders(H, room, loc, tid, seed, full)
        gen, seen, r2 = decode_room(H[k], room[k], loc[k], seed=seed) if full else (np.nan, np.nan, np.nan)
        out |= dict(repetition=rep, n_cells=nc, disamb_path=path, disamb_block=block, n_decode=nn, room_gen=gen, room_seen=seen,
                    within_r2=r2, n_room=int(k.sum()))
        out |= common_units(H[k], pos[k], hd[k], tid[k], 24, seed)
    else:
        acc, folds = block_decode(H, pos, tid, 'c2')
        out |= dict(repetition=half_turn_repetition(H, pos), disamb_block=acc, folds=folds)
        out |= common_units(H, pos, hd, tid, 18, seed)
    return out


# ---------------------------------------------------------------- stages
def ck_of(setname, seed, step='final'):
    if setname in ('translation', 'rotation'):
        return C.X0 / f'orig/runs_l40s/j3_comp/compartment/{setname}/seed_{seed}/ckpt_{step}.pt'
    return C.P / f'inputs/runs_l40s/j1_main/{setname}/full/seed_{seed}/ckpt_final.pt'


def seeds_of(setname):
    return {'translation': range(20, 28), 'rotation': range(20, 28), 's1': range(20, 30), 's2': range(20, 30), 's4': range(20, 28)}[setname]


def store_of(setname):
    return C.COMP / setname if setname in ('translation', 'rotation') else C.SYM / setname


def load_model(path):
    import torch
    from project5_symmetry.analysis.run_spectrum import model_from_checkpoint
    ck = torch.load(path, map_location='cpu', weights_only=False)
    return model_from_checkpoint(ck, torch.device('cpu')), ck


def stage_rebuild(a):
    import hashlib
    import torch
    from project5_symmetry.experiments.run_hd_invariance import build_models_k
    from project5_symmetry.experiments.run_multi import torch_seed
    rows = []
    c4 = C.P / 'inputs/runs_l40s/c4r/compartment4/parallel'
    files = [(p, 'compartment') for s in ('translation', 'rotation') for p in sorted((C.X0 / f'orig/runs_l40s/j3_comp/compartment/{s}').glob('seed_*/ckpt_0.pt'))]
    files += [(p, 'compartment4') for p in sorted(c4.glob('seed_*/ckpt_0.pt'))]
    from utils.Architectures import load_prnn_state_dict
    for p, group in files:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        name = ck['meta'].get('mode') or p.parent.parent.name
        e = dict(group=group, name=p.parent.parent.name, seed=int(ck['meta']['seed']))
        m = build_models_k([torch_seed(e)], torch.device('cpu'), 5)[0]
        sd, ref = m.state_dict(), None
        m2 = build_models_k([1], torch.device('cpu'), 5)[0]
        load_prnn_state_dict(m2, ck['model'])
        ref = m2.state_dict()
        diffs = {k: float((sd[k].float() - ref[k].float()).abs().max()) for k in ref if ref[k].shape == sd[k].shape and ref[k].numel()}
        rows.append(dict(path=str(p), group=group, name=e['name'], seed=e['seed'], n_tensors=len(diffs), n_keys=len(ref),
                         max_abs_diff=max(diffs.values()), exact=max(diffs.values()) == 0.0,
                         sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        del name
    C.write_csv(OUT / 'rebuild.csv', rows)
    print(len(rows), 'exact', sum(r['exact'] for r in rows), 'max', max(r['max_abs_diff'] for r in rows), flush=True)


def stage_step0(a):
    import torch
    torch.set_num_threads(4)
    rows = []
    f = OUT / f'step0_{a.set}.csv'
    if f.exists():
        raise FileExistsError(f)
    if a.set == 'c4':
        from project5_symmetry.analysis import room_decoding_block4 as r4
        for seed in range(20, 28):
            for step in ('0', 'final'):
                p = C.P / f'inputs/runs_l40s/c4r/compartment4/parallel/seed_{seed}/ckpt_{step}.pt'
                model, ck = load_model(p)
                paths = load_paths(C.P / 'inputs/data/compartment4/parallel', seed, 40000)
                H, pos, hd, tid = states(model, paths, seed=seed)
                rows.append(dict(set='c4', seed=seed, step=step) | four_room(H, pos, tid, seed))
                print(rows[-1], flush=True)
        del r4
    else:
        for seed in seeds_of(a.set):
            for step in ('0', 'final'):
                model, ck = load_model(ck_of(a.set, seed, step))
                paths = load_paths(store_of(a.set), seed, 40000)
                H, pos, hd, tid = states(model, paths, seed=seed)
                rows.append(dict(set=a.set, seed=seed, step=step) | measure(H, pos, hd, tid, a.set, seed))
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    C.write_csv(f, rows)


def four_room(H, pos, tid, seed):
    """The Fig. 2b measures on the four-room maze (run_compartments4's functions) plus path-held-out room decoding."""
    from project5_symmetry.analysis import run_compartments4 as rc4
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import LogisticRegression
    from project5_symmetry.analysis.room_decoding_block import fit_score
    room, loc = rc4.label_rooms(pos)
    k = room >= 0
    H, room, loc, t = H[k], room[k], loc[k], tid[k]
    gen = rc4.decode_room(H, room, loc, seed=seed)
    rep = rc4.repetition_index(H, room, loc)
    rng = np.random.default_rng(seed)
    n = min((room == c).sum() for c in range(4))
    keep = np.concatenate([rng.choice(np.flatnonzero(room == c), n, replace=False) for c in range(4)])
    p = np.empty(len(keep), int)
    for tr, te in GroupKFold(n_splits=5).split(H[keep], room[keep], groups=t[keep]):
        p[te] = fit_score(lambda: LogisticRegression(max_iter=2000), H[keep], room[keep], tr, te)
    return dict(decode=[float(x) for x in np.atleast_1d(gen)], repetition=[float(x) for x in np.atleast_1d(rep)], disamb_path=float(np.mean(p == room[keep])),
                n_room=int(k.sum()), n_decode=len(keep))


def stage_silence(a):
    import torch
    torch.set_num_threads(4)
    d = OUT / 'silence'
    d.mkdir(parents=True, exist_ok=True)
    for seed in seeds_of(a.set):
        f = d / f'{a.set}_s{seed}.csv'
        if f.exists():
            continue
        model, ck = load_model(ck_of(a.set, seed))
        paths = load_paths(store_of(a.set), seed, N_SIL)
        rows = []
        for mode, fr in [('silence', x) for x in FRACS] + [('randomise', x) for x in RANDOM]:
            H, pos, hd, tid = states(model, paths, fr, mode, seed)
            rows.append(dict(set=a.set, seed=seed, mode=mode, frac=fr, n_states=len(H)) | measure(H, pos, hd, tid, a.set, seed, full=fr in (0.0, 0.5, 1.0)))
        C.write_csv(f, rows)
        print(a.set, seed, [(r['mode'][0], r['frac'], round(r['repetition'], 3), round(r['disamb_block'], 3), round(r['fields'], 2), round(r['mvl_median'], 3)) for r in rows], flush=True)


def stage_calton(a):
    """Calton 2003's comparison measures (cell_properties.properties: in-field directional information, field contrast,
    coherence, fields, split-half stability) at 0 and 1.0, silence and randomise, open arenas. Exploratory addition."""
    import torch
    from project5_symmetry.analysis.cell_properties import properties
    torch.set_num_threads(4)
    f = OUT / 'calton.csv'
    if f.exists():
        raise FileExistsError(f)
    rows = []
    for setname in ('s1', 's2', 's4'):
        for seed in seeds_of(setname):
            model, ck = load_model(ck_of(setname, seed))
            paths = load_paths(store_of(setname), seed, N_SIL)
            for mode, fr in (('silence', 0.0), ('silence', 1.0), ('randomise', 1.0)):
                H, pos, hd, tid = states(model, paths, fr, mode, seed)
                rows.append(dict(set=setname, seed=seed, mode=mode, frac=fr) | properties(H, pos, hd))
        print(setname, flush=True)
    C.write_csv(f, rows)


def stage_planted(a):
    """Known answers for the unit measures on planted activity in the real stores' positions."""
    f = OUT / 'planted.json'
    paths = load_paths(C.SYM / 's1', 1, 20000)
    pos = np.concatenate([p[3][:195] for p in paths]); hd = np.concatenate([p[4][:195] for p in paths]); tid = np.repeat([p[0] for p in paths], 195)
    rng = np.random.default_rng(0)
    n = len(pos); res = {}
    U = 60
    cen = rng.integers(3, 17, (U, 2))
    g = lambda c: np.exp(-((pos[:, None] - c[None]) ** 2).sum(2) / (2 * 1.5 ** 2))  # noqa: E731
    one = g(cen); twin = one + g(19 - cen)
    noise = rng.random((n, U)) * 0.02
    for name, X in dict(one=one + noise, twin=twin + noise).items():
        si, nf = si_fields(X, pos, 18)
        res[f'{name}_fields_mean'] = float(nf.mean()); res[f'{name}_rep'] = half_turn_repetition(X, pos); res[f'{name}_si'] = float(si.mean())
        res |= {f'{name}_{k}': v for k, v in directional(X, pos, hd, tid, 0).items()}
    direct = one * (1 + 0.8 * np.cos(np.pi / 2 * (hd[:, None] - rng.integers(0, 4, U)[None]))) + noise
    res |= {f'directional_{k}': v for k, v in directional(direct, pos, hd, tid, 0).items()}
    res['pass'] = bool(res['one_rep'] < 0.3 and res['twin_rep'] > 0.95 and res['twin_fields_mean'] > res['one_fields_mean'] + 0.5
                       and res['directional_frac_directional'] > 0.9 and res['one_frac_directional'] < 0.15)
    OUT.mkdir(parents=True, exist_ok=True)
    if f.exists():
        raise FileExistsError(f)
    f.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='stage', required=True)
    sp.add_parser('rebuild'); sp.add_parser('planted'); sp.add_parser('calton')
    p = sp.add_parser('step0'); p.add_argument('--set', required=True)
    p = sp.add_parser('silence'); p.add_argument('--set', required=True)
    a = ap.parse_args()
    dict(rebuild=stage_rebuild, planted=stage_planted, calton=stage_calton, step0=stage_step0, silence=stage_silence)[a.stage](a)


if __name__ == '__main__':
    main()
