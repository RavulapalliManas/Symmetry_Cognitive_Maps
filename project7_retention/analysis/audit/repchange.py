#!/usr/bin/env python3
"""Task 2 of the cross-figure audit: did training change the hidden map, or only the readout?

For one network, the step-0 network and the final network run on the same held-out paths (same states, same
initial-state draw). Measures, all on the hidden state h (500 units, unit identity kept across training):

  Distinction code. Each figure's distinction is a world latent: states with the same `base` look alike and
  `label` says which twin a state is (mirror, rotation, side, compartment, ...; G1/G4 use `position`, whose base
  is heading, so the code is the position code). The residual class mean of class (base, label) is its mean h
  minus the unweighted mean over the classes of its base. Only bases with two or more labels contribute.
  Stacking residual means gives R (classes x units) at step 0 (R0) and at the end (RT).
    cos_dist   cross-fitted cosine <R0, RT> / sqrt(<R0, R0> <RT, RT>): every inner product pairs class means from
               different path halves (even and odd paths), so sampling noise does not inflate it. 1: the
               distinction lies in the same unit directions with the same pattern; 0: rebuilt in other
               directions; below 0: flipped.
    gain_dist  sqrt(<RT, RT> / <R0, R0>) (cross-fitted energies): growth of the distinction code.
    vfrac_0, vfrac_T  per-class distinction energy over the per-sample total variance (how small the
               distinction subspace is next to position and view).
    acc_TT, acc_T0, acc_00  within-base decoding of the label: nearest residualised class mean on z-scored
               units, fitted on even paths, read on odd paths. acc_T0 applies the final decoder (its means and
               z-score) to step-0 states; chance is the mean of 1 / (labels in the base).
  Global code. cos_global: the same cross-fitted cosine on centred per-state mean codes. cka_global: linear
  CKA of the sample-level hidden states (dominated by high-variance directions; reported, never used alone).
  var_ratio: total variance at the end over step 0.
  Weights. rel_<key> = ||W_T - W_0||_F / ||W_0||_F for W_in, W (recurrent; aliases rnn.cell.weight_hh),
  W_out, bias and rnn.cell.scale (layer-norm gain).
  Detectability. detect_0, detect_T: the cross-fitted distinction energy at that step exceeds 1.96 jackknife
  SE. cos_dist is read only when both hold; otherwise the code was absent at step 0 (built by training) or is
  absent at the end. Reason: on M5 at step 0 (energy 0.16% of variance, acc_00 0.522 against chance 0.5) the
  planted swap gave cos_dist -0.91 with interval [-3.80, 1.98].
  Uncertainty. cos_dist_ci and gain_dist_ci: estimate +- 1.96 SE of a delete-one-block jackknife over 10
  interleaved path blocks (jackknife_cos).
  Floor. calibrate runs the final network twice with torch seeds 0 and 1; on Y2 and M5 (21 November 2026) the
  hidden states were identical (every measure exactly "no change"), so the per-network measure runs once.

Calibration: tests/project7_retention/test_audit_repchange.py (synthetic: readout only, subspace rebuild at
fixed global variance, emergence, global change with the distinction kept) and `calibrate` below (real network:
readout swap, planted rotation of the distinction code, noise floor).

Peak memory: 3 hidden arrays of n_paths x (T - k) x 500 x 4 bytes (200 x 195 x 500 x 4 = 78 MB each) plus
two 500 x 500 matrices and one world: under 0.6 GB for the largest world (S2, N = 3,876). One checkpoint pair
at a time. Run with 4 BLAS threads and nice 19.

CLI:
  repchange.py measure --manifest FILE --figure fig1 --out DIR [--n-paths 200]  one JSON line per network,
                                                                               appended; done runs skipped
  repchange.py calibrate --run DIR --experiment Y2 --out FILE                   real-network calibration
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

# Y1 square arenas carry half_turn / quarter_turn, hexagonal ones rotation; s1 and hexC1 have no twin latent.
# Y2_arena_s2 carries half_turn only. (Extended 21 November 2026 after the first fig1 pass found no latent there.)
EXP_LATENTS = {'Y1': ['rotation', 'quarter_turn', 'half_turn'], 'Y2': ['mirror', 'half_turn'], 'M5': ['side'], 'M6': ['side'], 'Y3': ['quarter_turn'],
               'Y3b2': ['quarter_turn'], 'S2': ['last_room:global'], 'G1': ['position'], 'G3': ['position', 'mirror'],
               'G4': ['position', 'side'], 'A1': ['morph'], 'A2': ['compartment'], 'A3': ['trial_type'],
               'A4': ['box']}
WEIGHT_KEYS = ('W_in', 'W', 'W_out', 'bias', 'rnn.cell.scale')
MIN_N = 5
N_BLOCKS = 10
CHUNK_ROWS = None          # class_sums in one chunk (bit-identical to np.add.at); timing.py sets 20,000
MAIN_ONLY = True           # identity check passed: sha256 of the Y2 seed 20 row equal (profile_one.py, 21 Nov 2026)
M5_INIT = 'j3_comp'


# ================================================================ measures (numpy)
def linear_cka(X, Y) -> float:
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    xy = np.linalg.norm(X.T @ Y) ** 2
    return float(xy / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def class_sums(X, idx, n):
    """(n, units) float64 sums of the rows of X per index and the counts. Bit-identical to
    np.add.at(zeros((n, units)), idx, X): a stable sort keeps each index's rows in their original order, and
    np.add.reduceat adds them one after another in float64 (21 November 2026: np.add.at took 7.9 of 18.1 s)."""
    idx = np.asarray(idx)
    c = np.bincount(idx, minlength=n)
    S = np.zeros((n, X.shape[1]))
    step = CHUNK_ROWS or max(len(idx), 1)
    for lo in range(0, len(idx), step):      # one chunk by default (exact add.at order); CHUNK_ROWS bounds memory
        ii = idx[lo:lo + step]
        order = np.argsort(ii, kind='stable')
        Xs = np.asarray(X[lo:lo + step])[order].astype(np.float64)
        cc = np.bincount(ii, minlength=n)
        nz = np.flatnonzero(cc)
        starts = np.concatenate([[0], np.cumsum(cc[nz])[:-1]])
        S[nz] += np.add.reduceat(Xs, starts, axis=0)
        del Xs
    return S, c


def class_means(X, cls, n_cls):
    S, c = class_sums(X, cls, n_cls)
    return S / np.maximum(c, 1)[:, None], c


def residual_means(X, cls, grp_of_cls, keep):
    """Residual class means for classes `keep` (bool per class): class mean minus the unweighted mean of the
    kept classes of its group."""
    M, _ = class_means(X, cls, len(keep))
    R = np.zeros_like(M)
    for g in np.unique(grp_of_cls[keep]):
        idx = np.flatnonzero(keep & (grp_of_cls == g))
        R[idx] = M[idx] - M[idx].mean(0)
    return R[keep]


def kept_classes(cls, grp_of_cls, half, n_cls):
    """Classes seen >= MIN_N times in both halves, in groups that keep >= 2 such classes."""
    ok = (np.bincount(cls[half], minlength=n_cls) >= MIN_N) & (np.bincount(cls[~half], minlength=n_cls) >= MIN_N)
    for g in np.unique(grp_of_cls):
        m = grp_of_cls == g
        if (ok & m).sum() < 2:
            ok &= ~m
    return ok


def crossfit_cos(A0, B0, AT, BT) -> dict:
    """Cross-fitted cosine and gain of two matrices estimated on two independent halves (A, B) at two steps."""
    E0, ET = float((A0 * B0).sum()), float((AT * BT).sum())
    C = 0.5 * float((A0 * BT).sum() + (B0 * AT).sum())
    cos = C / np.sqrt(E0 * ET) if E0 > 0 and ET > 0 else float('nan')
    gain = float(np.sqrt(ET / E0)) if E0 > 0 and ET >= 0 else float('nan')
    return dict(cos=float(cos), gain=gain, E0=E0, ET=ET)


def decode(Xfit, cls_fit, Xte, grp_te, n_cls, grp_of_cls, keep, mu, sd):
    """Nearest class mean among the kept classes of the test state's group (units z-scored with mu, sd); the
    group mean is common to all candidates, so this reads the residual code."""
    M, _ = class_means((Xfit - mu) / sd, cls_fit, n_cls)
    Z = (Xte - mu) / sd
    pred = np.full(len(Xte), -1)
    for g in np.unique(grp_te):
        idx = np.flatnonzero(keep & (grp_of_cls == g))
        rows = np.flatnonzero(grp_te == g)
        if len(idx) < 2 or not len(rows):
            continue
        Mg = M[idx]
        d = (Mg ** 2).sum(1)[None] - 2 * Z[rows] @ Mg.T       # |z|^2 is common to the candidates
        pred[rows] = idx[d.argmin(1)]
    return pred


def jackknife_cos(X0, XT, cls, grp_of_cls, path, keep, n_blocks=N_BLOCKS) -> dict:
    """Delete-one-block jackknife of cos_dist and gain_dist: paths go to n_blocks blocks by (path // 2) %
    n_blocks, so each block holds even and odd paths equally; each replicate drops one block. Interval:
    estimate +- 1.96 jackknife SE. Each replicate uses the classes present in both halves after the drop
    (fix of 21 November 2026: the first version skipped a replicate when any class emptied, which left 0-1
    replicates in y3_selfmotion and 7-9 in M6 and A2 odour rodent worlds). Memory: 4 x n_blocks x classes x units x 8 bytes (Y2: 170 MB)."""
    kidx = np.flatnonzero(keep)
    pos = -np.ones(len(keep), np.int64)
    pos[kidx] = np.arange(len(kidx))
    sel = keep[cls]
    k = pos[cls[sel]]
    blk = (path[sel] // 2) % n_blocks
    hb = (path[sel] % 2).astype(np.int64)                # 0: half A (even), 1: half B
    K, Uu = len(kidx), X0.shape[1]
    key = (hb * n_blocks + blk) * K + k
    S = {s: class_sums(X[sel], key, 2 * n_blocks * K)[0].reshape(2, n_blocks, K, Uu) for s, X in (('0', X0), ('T', XT))}
    C = np.bincount(key, minlength=2 * n_blocks * K).astype(float).reshape(2, n_blocks, K)
    g = grp_of_cls[kidx]
    groups = [np.flatnonzero(g == gg) for gg in np.unique(g)]

    cs, gs, e0, eT = [], [], [], []
    for drop in range(n_blocks):
        m = np.arange(n_blocks) != drop
        cA, cB = C[0, m].sum(0), C[1, m].sum(0)
        ok = (cA >= 1) & (cB >= 1)                     # classes present in both halves of this replicate
        okg = [idx[ok[idx]] for idx in groups]
        okg = [idx for idx in okg if len(idx) >= 2]
        if not okg:
            continue
        sel_k = np.concatenate(okg)
        R = {}
        for h, c in ((0, cA), (1, cB)):
            for s_ in ('0', 'T'):
                M = S[s_][h, m].sum(0) / np.maximum(c, 1)[:, None]
                Rm = np.zeros_like(M)
                for idx in okg:
                    Rm[idx] = M[idx] - M[idx].mean(0)
                R[s_, h] = Rm[sel_k]
        cf = crossfit_cos(R['0', 0], R['0', 1], R['T', 0], R['T', 1])
        cs.append(cf['cos'])
        gs.append(cf['gain'])
        e0.append(cf['E0'])
        eT.append(cf['ET'])
    del S
    def se(v):
        """Delete-one-block jackknife SE with the block count n_blocks (a replicate with no usable class is
        missing; with fewer than n_blocks - 1 replicates the SE is not reported)."""
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        if len(v) < n_blocks - 1:
            return float('nan')
        return float(np.sqrt((n_blocks - 1) / n_blocks * np.sum((v - v.mean()) ** 2)))
    return dict(cos_dist_se=se(cs), gain_dist_se=se(gs), E0_se=se(e0), ET_se=se(eT), n_jack=int(len(cs)))


def distinction_measures(X0, XT, cls, grp_of_cls, path, n_cls, boot=True) -> dict:
    """X0, XT (n, units) hidden states of the same samples at two steps; cls (n,) class id; grp_of_cls (n_cls,);
    path (n,) path index (even fit, odd test)."""
    half = path % 2 == 0
    keep = kept_classes(cls, grp_of_cls, half, n_cls)
    out = dict(n_classes=int(keep.sum()), n_groups=int(len(np.unique(grp_of_cls[keep]))) if keep.any() else 0,
               n_samples=int(len(cls)))
    if keep.sum() < 2:
        return out
    R = {(s, h): residual_means(X[m], cls[m], grp_of_cls, keep)
         for s, X in (('0', X0), ('T', XT)) for h, m in (('A', half), ('B', ~half))}
    cf = crossfit_cos(R['0', 'A'], R['0', 'B'], R['T', 'A'], R['T', 'B'])
    tot0 = float(X0.var(0).sum())
    totT = float(XT.var(0).sum())
    k = int(keep.sum())
    out.update(cos_dist=cf['cos'], gain_dist=cf['gain'], vfrac_0=cf['E0'] / k / tot0, vfrac_T=cf['ET'] / k / totT)
    if boot:
        jk = jackknife_cos(X0, XT, cls, grp_of_cls, path, keep)
        out.update(jk, cos_dist_ci=[cf['cos'] - 1.96 * jk['cos_dist_se'], cf['cos'] + 1.96 * jk['cos_dist_se']],
                   gain_dist_ci=[cf['gain'] - 1.96 * jk['gain_dist_se'], cf['gain'] + 1.96 * jk['gain_dist_se']],
                   E0=cf['E0'], ET=cf['ET'],
                   # a distinction code is detectable at a step when its cross-fitted energy exceeds 1.96 SE;
                   # cos_dist is read only when both are detectable (calibration, 21 November 2026: M5 at step 0)
                   detect_0=bool(cf['E0'] > 1.96 * jk['E0_se']), detect_T=bool(cf['ET'] > 1.96 * jk['ET_se']))
    sel = keep[cls]
    te = sel & ~half
    fit = sel & half
    grp_te = grp_of_cls[cls[te]]
    chance = float(np.mean([1.0 / (keep & (grp_of_cls == g)).sum() for g in grp_te]))
    accs = {}
    for a, Xa in (('T', XT), ('0', X0)):
        mu = Xa[fit].mean(0)
        sd = Xa[fit].std(0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        for b, Xb in (('T', XT), ('0', X0)):
            if a == '0' and b == 'T':
                continue
            p = decode(Xa[fit], cls[fit], Xb[te], grp_te, n_cls, grp_of_cls, keep, mu, sd)
            accs[f'acc_{a}{b}'] = float(np.mean(p == cls[te]))
    out.update(accs, chance=chance)
    return out


def global_measures(X0, XT, state, path, n_states) -> dict:
    half = path % 2 == 0
    keep = (np.bincount(state[half], minlength=n_states) >= MIN_N) & (np.bincount(state[~half], minlength=n_states) >= MIN_N)
    def centred(X, m):
        M, _ = class_means(X[m], state[m], n_states)
        M = M[keep]
        return M - M.mean(0)
    cf = crossfit_cos(centred(X0, half), centred(X0, ~half), centred(XT, half), centred(XT, ~half))
    return dict(cos_global=cf['cos'], cka_global=linear_cka(X0, XT),
                var_ratio=float(XT.var(0).sum() / X0.var(0).sum()), n_states_kept=int(keep.sum()))


def weight_change(sd0: dict, sdT: dict) -> dict:
    out = {}
    for k in WEIGHT_KEYS:
        if k in sd0 and k in sdT:
            a, b = sd0[k].double(), sdT[k].double()
            if float(a.norm()) > 0:
                out[f'rel_{k}'] = float((b - a).norm() / a.norm())
            else:                                   # zero at initialisation (bias): absolute change
                out[f'abs_{k}'] = float((b - a).norm())
    return out


def latent_arrays(world, latent, states):
    """(cls (n,), grp_of_cls (n_cls,), n_cls) for the flattened states. latent 'name:global' pools every state
    whose look-alike group holds two or more labels into one group (classes = labels), the registered S2 balancing
    (senses_retention SETTINGS group 'none': last_room is independent of the pose by construction); states of
    single-label groups go to a group of their own and drop out."""
    name, _, mode = latent.partition(':')
    L = world.latents[name]
    lab, base = np.asarray(L.label), np.asarray(L.base)
    if mode == 'global':
        nlab = np.zeros(int(base.max()) + 1, np.int64)
        for b in np.unique(base):
            nlab[b] = len(np.unique(lab[base == b]))
        multi = nlab[base] >= 2
        cls_state = np.where(multi, lab, L.K + lab)            # single-label states: classes K..2K-1, group 1
        grp_of_cls = np.array([0] * L.K + [1] * L.K)
        return cls_state[states], grp_of_cls, 2 * L.K
    nb = int(base.max()) + 1
    cls_state = base * L.K + lab
    n_cls = nb * L.K
    grp_of_cls = np.repeat(np.arange(nb), L.K)
    return cls_state[states], grp_of_cls, n_cls


# ================================================================ networks
def load_core(run: Path, step, world=None):
    """(core, state_dict, cfg) at `step` ('final', 0 or an int). M5 networks (no config.json; ckpt_80000.pt;
    meta runner ensemble_vmap_multi) are rebuilt at step 0 from train.init_seed('j3_comp', seed), which equals
    the base_tr reference ckpt_0 for seeds 20-27 (checked 21 November 2026, max difference 0)."""
    import torch
    from project7_retention.training import train
    run = Path(run)
    if (run / 'config.json').exists():
        from project7_retention.analysis.symmetry_part1 import load_network
        core, cfg = load_network(run, step)
        return core, {k: v.clone() for k, v in core.state_dict().items()}, cfg
    meta = json.load(open(run / 'training_log.json'))['meta']
    seed = int(meta['seed'])
    net = train.build_net(meta['obs_size'], 5, meta['k'], meta['hidden_size'], train.init_seed(M5_INIT, seed))
    core = net.core
    if step != 0:
        ck = torch.load(run / f"ckpt_{meta['n_steps']}.pt", map_location='cpu', weights_only=False)
        core.load_state_dict(ck['model'])
    core.eval()
    cfg = dict(world='rooms_translation', seed=seed, policy='random_walk', k=meta['k'])
    return core, {k: v.clone() for k, v in core.state_dict().items()}, cfg


def run_paths(world, policy, n_paths, T):
    from project7_retention.training import bridge
    if policy == 'random_walk':
        return bridge.paths(world, n_paths, T, (bridge.HELDOUT_STREAM,))
    from project7_retention import rodent
    return rodent.policy_paths(world, n_paths, T, (bridge.HELDOUT_STREAM,), policy=policy)


def encode_batches(world, st, ac, batch=25):
    """[(obs, act)] torch tensors of the held-out paths, encoded as symmetry_part1.collect encodes them."""
    import torch
    from project7_retention.training import bridge
    lay = bridge.layout(world)
    out = []
    for lo in range(0, len(st), batch):
        enc = bridge.encode(world, lay, st[lo:lo + batch], ac[lo:lo + batch], bridge.HELDOUT_STREAM, lo // batch)
        parts = []
        if enc['u8'] is not None:
            parts.append(enc['u8'].astype(np.float32) * np.float32(1 / 255))
        if enc['extra'] is not None:
            parts.append(enc['extra'])
        out.append((torch.from_numpy(np.concatenate(parts, -1)), torch.from_numpy(enc['act'])))
    return out


def hidden_many(cores, world, st, ac, torch_seed=0, batch=25, main_only=None):
    """[(n, T - k, H) float32] hidden states of every core on the same paths. The paths are encoded once; each
    core then runs from torch.manual_seed(torch_seed) over the batches in order, as `hidden` did for one core:
    the forward pass draws the initial hidden state from the torch generator, so each core must see the same
    draws in the same order (21 November 2026: interleaving the cores changed the step-0 states). main_only:
    core._forward_main_trajectory instead of core(obs, act), skipping the discarded rollout; kept only if the
    identity check (profile_one.py) shows bit-identical states."""
    import torch
    main_only = MAIN_ONLY if main_only is None else main_only
    encs = encode_batches(world, st, ac, batch)
    out = []
    for core in cores:
        torch.manual_seed(torch_seed)
        hs = []
        with torch.inference_mode():
            for obs, act in encs:
                if main_only:
                    T_k = act.size(1) - core.k
                    h = core._forward_main_trajectory(core.droplayer(obs)[:, :act.size(1), :], act)[:, :T_k, :]
                else:
                    _, h, _ = core(obs, act)
                hs.append(h.numpy().astype(np.float32))
        out.append(np.concatenate(hs))
    return out


def hidden(core, world, st, ac, torch_seed=0, batch=25):
    return hidden_many([core], world, st, ac, torch_seed, batch)[0]


def world_for(exp, cfg, repo: Path):
    from project7_retention.training import bridge
    if exp == 'M5':
        from project7_retention.analysis import retention_l4 as r4
        return r4.heldout_world('rooms_translation')[0]
    d = json.load(open(repo / 'project7_retention' / 'predictions' / f'{exp}.json'))
    w = bridge.world_from_entry(d['entries'][cfg['world']]['document'])
    if w.spec_hash() != cfg['spec_hash']:
        raise ValueError('world spec_hash differs from the network config')
    return w


def all_measures(world, latents, st, H0, HT, HT1=None) -> dict:
    n, Tl = H0.shape[:2]
    S = st[:, :Tl].ravel()
    path = np.repeat(np.arange(n), Tl)
    X0, XT = H0.reshape(-1, H0.shape[-1]), HT.reshape(-1, HT.shape[-1])
    out = dict(global_measures(X0, XT, S, path, world.N))
    if HT1 is not None:
        X1 = HT1.reshape(-1, HT1.shape[-1])
        fl = global_measures(XT, X1, S, path, world.N)
        out.update({f'floor_{k}': v for k, v in fl.items() if k != 'n_states_kept'})
    for lat in latents:
        if lat.split(':')[0] not in world.latents:
            out[lat] = dict(missing=True)
            continue
        cls, g, nc = latent_arrays(world, lat, S)
        out[lat] = distinction_measures(X0, XT, cls, g, path, nc)
        if HT1 is not None:
            fl = distinction_measures(XT, X1, cls, g, path, nc)
            out[lat].update(floor_cos_dist=fl.get('cos_dist'), floor_gain_dist=fl.get('gain_dist'))
    return out


_WORLDS = {}


def cached_world(exp, cfg, repo: Path):
    """world_for, built once per (experiment, world, spec hash) in a process (3.1 of 18.1 s per network)."""
    key = (exp, cfg['world'], cfg.get('spec_hash', ''))
    if key not in _WORLDS:
        _WORLDS.clear()
        _WORLDS[key] = world_for(exp, cfg, repo)
    return _WORLDS[key]


def measure_network(row: dict, repo: Path, n_paths: int, T: int = 200) -> dict:
    exp, run = row['experiment'], Path(row['run'])
    core0, sd0, cfg = load_core(run, 0)
    coreT, sdT, cfg = load_core(run, 'final' if (run / 'ckpt_final.pt').exists() else int(row['n_steps']))
    world = cached_world(exp, cfg, repo)
    st, ac = run_paths(world, cfg.get('policy', 'random_walk'), n_paths, T)
    H0, HT = hidden_many([core0, coreT], world, st, ac, 0)
    res = all_measures(world, EXP_LATENTS[exp], st, H0, HT)
    del H0, HT
    return dict(figure=row['figure'], experiment=exp, world=row['world'], seed=int(row['seed']), run=str(run),
                n_paths=n_paths, T=T, policy=cfg.get('policy', 'random_walk'), **weight_change(sd0, sdT), **res)


def stage_measure(a):
    rows = [r for r in csv.DictReader(open(a.manifest)) if r['figure'] in a.figure and r['complete'] == 'True']
    rows.sort(key=lambda r: (r['experiment'], r['world'], int(r['seed'])))     # one world build per world
    if a.experiment:
        rows = [r for r in rows if r['experiment'] in a.experiment]
    if a.worlds:
        rows = [r for r in rows if any(r['world'].startswith(w) for w in a.worlds)]
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f"repchange_{'_'.join(a.figure)}{'_' + '_'.join(a.experiment) if a.experiment else ''}{a.suffix}.jsonl"
    done = {json.loads(l)['run'] for l in open(target)} if target.exists() else set()
    for i, r in enumerate(rows):
        if r['run'] in done:
            continue
        t0 = time.time()
        res = measure_network(r, a.repo, a.n_paths)
        res['seconds'] = round(time.time() - t0, 1)
        res['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        with open(target, 'a') as f:
            f.write(json.dumps(res, default=float) + '\n')
        (a.out / f'HEARTBEAT_{target.stem}').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {i + 1}/{len(rows)} {r["run"]}\n')
    (a.out / f'DONE_{target.stem}').write_text(f'{len(rows)} rows\n')


def planted_swap(world, lat, S, n, Tl, X0, H0, frac=0.9, d_max=100) -> dict:
    """Known rebuild on a real code: an exact orthogonal map Q that swaps the distinction subspace A (the top
    principal directions of the residual class means holding `frac` of their energy, at most d_max) with an
    equal-dimension subspace B orthogonal to A, and leaves every other direction unchanged. Total variance and
    linear CKA are unchanged exactly; the distinction now lies in other unit directions. Expected: cos_dist near
    the residual energy outside A (about 1 - frac or less), gain_dist near 1, cka_global = 1."""
    cls, g, nc = latent_arrays(world, lat[0], S)
    path = np.repeat(np.arange(n), Tl)
    keep = kept_classes(cls, g, path % 2 == 0, nc)
    R = residual_means(X0, cls, g, keep)
    _, sv, Vt = np.linalg.svd(R, full_matrices=False)
    cum = np.cumsum(sv ** 2) / (sv ** 2).sum()
    d = int(min(d_max, np.searchsorted(cum, frac) + 1))
    A = Vt[:d].T
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((X0.shape[1], d))
    Z -= A @ (A.T @ Z)
    B, _ = np.linalg.qr(Z)
    Q = np.eye(X0.shape[1]) - A @ A.T - B @ B.T + B @ A.T + A @ B.T
    assert np.abs(Q @ Q.T - np.eye(len(Q))).max() < 1e-8
    Xp = (X0 @ Q).reshape(H0.shape).astype(np.float32)
    res = all_measures(world, lat, S.reshape(n, Tl), H0, Xp)
    res['swap_dim'] = d
    res['energy_in_A'] = float(cum[d - 1])
    return res


def stage_calibrate(a):
    """Real-network calibration on one network: (1) readout swap: step-0 core with the final W_out (and
    outlayer) only, so the hidden map is that of step 0: every hidden measure must say "no change" and only
    rel_W_out may be non-zero; (2) planted swap (planted_swap): cos_dist must fall near 0 while cka_global
    stays 1; (3) floor: final network, two initial-state draws. Superseded plant (attempt 1, kept in
    failed_calib_*_planted_rotation.json): replacing each sample's estimated residual mean by a rotation of it
    made the cross-fit negative by construction (the subtraction leaves half-specific noise anti-correlated)."""
    import torch
    if a.out.exists():
        raise FileExistsError(a.out)
    row = dict(experiment=a.experiment, run=str(a.run), figure='calibration')
    core0, sd0, cfg = load_core(a.run, 0)
    coreT, sdT, cfg = load_core(a.run, 'final')
    world = world_for(a.experiment, cfg, a.repo)
    st, ac = run_paths(world, cfg.get('policy', 'random_walk'), a.n_paths, 200)
    lat = EXP_LATENTS[a.experiment]
    out = dict(run=str(a.run), experiment=a.experiment, n_paths=a.n_paths)
    swap, _, _ = load_core(a.run, 0)
    sw = swap.state_dict()
    for k in ('W_out', 'outlayer.0.weight'):
        sw[k] = sdT[k].clone()
    swap.load_state_dict(sw)
    H0 = hidden(core0, world, st, ac, 0)
    Hs = hidden(swap, world, st, ac, 0)
    out['readout_swap'] = dict(weight_change(sd0, {k: v for k, v in swap.state_dict().items()}),
                               **all_measures(world, lat, st, H0, Hs))
    del Hs
    n, Tl, U = H0.shape
    S = st[:, :Tl].ravel()
    X0 = H0.reshape(-1, U).astype(np.float64)
    out['planted_swap'] = planted_swap(world, lat, S, n, Tl, X0, H0)
    HT = hidden(coreT, world, st, ac, 0)
    HT1 = hidden(coreT, world, st, ac, 1)
    out['floor'] = all_measures(world, lat, st, HT, HT1)
    del HT1
    out['planted_swap_final'] = planted_swap(world, lat, S, n, Tl, HT.reshape(-1, U).astype(np.float64), HT)
    out['trained'] = dict(weight_change(sd0, sdT), **all_measures(world, lat, st, H0, HT))
    out['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, default=float)[:3000])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    m = sub.add_parser('measure')
    m.add_argument('--manifest', type=Path, required=True)
    m.add_argument('--figure', nargs='+', required=True)
    m.add_argument('--experiment', nargs='*', default=None)
    m.add_argument('--repo', type=Path, default=Path('.'))
    m.add_argument('--out', type=Path, required=True)
    m.add_argument('--n-paths', type=int, default=200)
    m.add_argument('--worlds', nargs='*', default=None, help='world-name prefixes to keep')
    m.add_argument('--suffix', default='', help='appended to the output file stem')
    c = sub.add_parser('calibrate')
    c.add_argument('--run', type=Path, required=True)
    c.add_argument('--experiment', required=True)
    c.add_argument('--repo', type=Path, default=Path('.'))
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--n-paths', type=int, default=200)
    a = ap.parse_args(argv)
    {'measure': stage_measure, 'calibrate': stage_calibrate}[a.stage](a)


if __name__ == '__main__':
    main()
