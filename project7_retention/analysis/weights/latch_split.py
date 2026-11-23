#!/usr/bin/env python3
"""latch_split.py: latch_planted.py (sha256 5640551c...) plus --save-anchors; a copy of latch.py (sha256 3a0e2186..., the hold table's version) with the planted-hold hook of review
check 1 (--planted-T, planted_hold.OracleCore) and --skip-dyn; separate so the table's latch.py hash stays unchanged
(parent, 22 Nov 2026); and --save-anchors (exploratory split of F by class changes between cue and anchor, ledger 'Hold
vs world statistics'). Otherwise identical.

Latch-onset test (registered: weights_20261121/latch/latch_registration.json, 2026-11-22T08:16:21Z). CPU analysis.

The donor persistence (donor_patch) and the dynamical half-life (jacobian_retention), generalised from rooms side to a
world's distinction latent with K classes:
  twin         class shift inside the alias group: the state of the same group whose class is the next present class
               (cyclic); for rooms side this is the side twin.
  O            the predicted observation: every obs column of the layout (TableChannel mean, CategoricalChannel P), in
               layout order, the network's output columns.
  dq           oracle predictions of the 5-step rollout under the network's conditioning (causal_geometry.oracle_predictions
               with O and the twin map as arguments): q_twin - q.
  Q            top singular vectors (90% energy, k <= 16) of the within-group residual class means of h on fit paths
               (states in a multi-class group, bound >= 0.99, lag >= 0).
  anchors      recipient steps: multi-class group, bound >= 0.99, lag >= 1, V > VALUE_EPS, quota per causal lag bin.
  F, T_dyn     donor_patch's twin F (first delta in 0..DMAX with exact lag match) and jacobian_retention's amplitude
               gain along Q, both as T_rel over the causal bins (>= MIN_SPLIT anchors); R = T_rel(F) / T_rel(T_dyn).

--anchors all (exploratory follow-up, 22 Nov 2026, parent request): anchors are every multi-class step with lag >= 1 (no bound or
V filter), files oracle_all_<tag>.* and parts_all/; everything else unchanged.
Stages: oracle (per world, network-free) -> latch/oracle_<tag>.npz/.json; network (one checkpoint) ->
latch/parts/<tag>_s<seed>_c<step>.json; rooms_gate (generalised oracle against causal_rooms_20261120's value_dq);
aggregate (the registered rules) -> latch/latch_summary.json, latch_per_checkpoint.csv.

Peak memory: oracle stage, one chunk of 40 paths: beliefs 3 x 40 x 200 x N x 8 B (N <= 2,068: 400 MB), q arrays
3 x 7,800 x 5 x 149 x 8 B = 140 MB; kept dq of the anchors at most 17 bins x 1,500 x 5 x 149 x 4 B = 76 MB. Bound 1.2 GB.
network stage: hidden states of one chunk of 100 paths (40 MB), the donor pool (multi states x 4 lags x 4 x 2 kB, <= 66 MB),
anchors' dq 76 MB, propagation rows small; torch 350 MB. Bound 1.0 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis.weights import jacobian_retention as jr  # noqa: E402

T1, K_H, T_READ = 200, 5, 195
FIT, DONOR, RECIP = (0, 400), (400, 1400), (1400, 9400)        # amendment 1: 8,000 recipient paths (lag coverage)
QUOTA, MIN_SPLIT, VALUE_EPS, BOUND_MIN = 1500, 200, 1e-12, 0.99
DMAX, CAP = 3, 4
ENERGY, K_MAX = 0.90, 16
CHUNK = 40                  # paths per chunk; --chunk overrides (S2 L16: N = 11,204 states)


# ================================================================ world-level pieces (validated by tests and the rooms gate)
def class_shift(label, base):
    """(N,) twin map: inside each base group with >= 2 distinct labels, each state goes to the state carrying the next
    present label (cyclic); identity elsewhere. Requires one state per (group, label)."""
    N = len(label)
    tw = np.arange(N)
    order = np.lexsort((label, base))
    b, l = base[order], label[order]
    starts = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    for i, s0 in enumerate(starts):
        s1 = starts[i + 1] if i + 1 < len(starts) else N
        members, labs = order[s0:s1], l[s0:s1]
        if len(np.unique(labs)) < 2:
            continue
        if len(np.unique(labs)) != len(labs):
            raise ValueError('a group holds two states of one class')
        tw[members] = np.roll(members, -1)
    return tw


def multi_class(label, base):
    """(N,) bool: the state's base group holds >= 2 distinct labels."""
    pairs = np.unique(np.stack([base, label], 1), axis=0)
    n_cls = np.bincount(pairs[:, 0], minlength=base.max() + 1)
    return n_cls[base] >= 2


def predicted_O(world, lay):
    """(N, obs_dim) expected network target per state, in layout order (TableChannel mean + offset, onehot P)."""
    parts = []
    for col in lay.obs:
        ch = world.channels[col.name]
        if col.kind in ('u8', 'float'):
            parts.append(np.asarray(ch.mean(), float) + getattr(col, 'offset', 0.0))
        elif col.kind == 'onehot':
            parts.append(np.asarray(ch.P, float))
        else:
            raise TypeError(col.kind)
    return np.concatenate(parts, 1)


def subspace_K(sums, counts, min_n=20, energy=ENERGY, k_max=K_MAX):
    """Q (H, k) from per-(group, class) sums (G, K, H) and counts (G, K): within-group residual class means of groups
    with >= 2 classes of >= min_n states, stacked; top singular vectors reaching `energy`, k <= k_max."""
    R = []
    for g in range(sums.shape[0]):
        ok = counts[g] >= min_n
        if ok.sum() < 2:
            continue
        m = sums[g, ok] / counts[g, ok][:, None]
        R.append(m - m.mean(0))
    if not R:
        raise ValueError('no group with two classes')
    D = np.concatenate(R).T
    U, s, _ = np.linalg.svd(D, full_matrices=False)
    cum = np.cumsum(s ** 2) / (s ** 2).sum()
    k = int(min(k_max, np.searchsorted(cum, energy) + 1, len(s)))
    return U[:, :k], len(R)


def oracle_predictions_O(W, probs, S, obs, perm, O, latent, horizon=K_H, n_anchor=T_READ):
    """causal_geometry.oracle_predictions with the predicted observation O (N, D) as an argument (there: vision mean)."""
    from project7_retention.pomdp import oracle
    n, T = S.shape
    N = W.N
    probs = np.ascontiguousarray(np.broadcast_to(np.asarray(probs, float), (N, W.A)))
    P = W.policy_matrix(probs)
    PT, TT = P.T.tocsr(), [Ta.T.tocsr() for Ta in W.transition]
    chans = [W.channels[c] for c in sorted(W.channels) if c in obs]
    sp_ch, hd_ch = W.action_channels['speed'], W.channels.get('hd')       # A3 worlds have no hd channel
    p = np.empty((T, N)); p[0] = W.start
    for t in range(T - 1):
        p[t + 1] = PT @ p[t]
    tab = oracle._tables(W.latents[latent])
    b = np.empty((n, T, N)); Lt = np.empty((n, T, N))
    pred = np.broadcast_to(W.start, (n, N))
    la = np.stack([sp_ch.likelihood(obs['speed'][:, t]) for t in range(T - 1)], 1)
    for t in range(T):
        L = np.prod([c.likelihood(obs[c.name][:, t]) for c in chans], axis=0)
        bt = pred * L
        bt /= bt.sum(1, keepdims=True)
        b[:, t], Lt[:, t] = bt, L
        if t < T - 1:
            pred = oracle._predict(TT, PT, probs, bt, la[:, t])
    A = n_anchor
    rows_t, rows_p = np.tile(np.arange(A), n), np.repeat(np.arange(n), A)
    hdl = (np.stack([hd_ch.likelihood(obs['hd'][:, t]) for t in range(T)], 1) if hd_ch is not None
           else np.ones((n, T, N)))                                     # no heading input: rollouts not conditioned on it

    def roll(q0):
        q, out = q0, []
        for j in range(1, horizon + 1):
            q = oracle._predict(TT, PT, probs, q, la[rows_p, rows_t + j - 1])
            q = q * hdl[rows_p, rows_t + j]
            q /= q.sum(1, keepdims=True)
            out.append(q @ O)
        return np.stack(out, 1).reshape(n, A, horizon, -1)

    B0 = b[:, :A].reshape(-1, N)
    w = (p[:A][None] * Lt[:, :A]).reshape(-1, N)
    q = roll(B0)
    q_reset = roll(oracle._reset(B0, tab, w))
    q_twin = roll(B0[:, perm])
    return q, q_reset, q_twin


def world_of(tag):
    """(train_world, world, latent, lay, exp) for a latch world tag or 'rooms_translation'."""
    from project7_retention.training import bridge
    if tag == 'rooms_translation':
        from project7_retention.analysis import retention_l4 as r4
        w, _ = r4.heldout_world('rooms_translation')
        return w, w, 'side', bridge.layout(w), 'rooms'
    from project7_retention.analysis import senses_retention as sr
    if tag.startswith(('compartments', 'cue_delay')):                   # figure 6 worlds (audit/repchange.world_for)
        from project7_retention.analysis.audit import repchange as rc
        exp = 'A2' if tag.startswith('compartments') else 'A3'
        d = json.loads((Path(__file__).resolve().parents[2] / 'predictions' / f'{exp}.json').read_text())
        w = bridge.world_from_entry(d['entries'][tag]['document'])
        return w, w, rc.EXP_LATENTS[exp][0].split(':')[0], bridge.layout(w), exp
    exp = 'S2' if tag.startswith('s2_') else 'Y3b2' if tag.startswith('y3b2') else 'Y3'
    tw, w, lat, _ = sr.world_of(exp, tag)
    return tw, w, lat, bridge.layout(tw), exp


def inputs(world, lay, lo, m):
    """Held-out paths lo..lo+m-1 (bridge.paths key (HELDOUT_STREAM,)): states (m, T1+1), oracle obs over T1 steps
    (batch 0, as causal_geometry.heldout_inputs), network obs (m, T1, obs_dim) and actions (m, T1, act_dim)."""
    from project7_retention.analysis import senses_retention as sr
    from project7_retention.training import bridge
    st, ac = bridge.paths(world, m, T1, (bridge.HELDOUT_STREAM,), start=lo)
    o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=0)
    obs = {k: (v[:, :T1] if k in world.channels else v[:, :T1 - 1]) for k, v in o.items()}
    enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, 0)
    return st, obs, sr.net_inputs(enc)[:, :T1].astype(np.float32), enc['act'].astype(np.float32)


# ================================================================ stage oracle (network-free, per world)
def stage_oracle(a):
    from project7_retention import provenance
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    out = Path(a.out)
    sfx = '' if a.anchors == 'certain' else '_all'
    fz, fj = out / f'oracle{sfx}_{a.tag}.npz', out / f'oracle{sfx}_{a.tag}.json'
    for f in (fz, fj):
        if f.exists():
            raise FileExistsError(f'{f} exists; a result is never overwritten')
    t0 = time.time()
    tw, w, latent, lay, exp = world_of(a.tag)
    probs = RandomWalk().p[:w.A]
    L = w.latents[latent]
    label, base = L.label.astype(np.int64), L.base.astype(np.int64)
    multi, perm, O = multi_class(label, base), class_shift(label, base), predicted_O(w, lay)
    from project7_retention.analysis import causal_geometry as cg
    nb = len(cg.bins())
    filled = np.zeros(nb, int)
    keep = {k: [] for k in ('path', 't', 'state', 'lag', 'V', 'dq')}
    fitk = {k: [] for k in ('path', 't', 'state')}
    don = {k: [] for k in ('path', 't', 'state', 'lag')}
    req = np.zeros(T_READ, np.int64)          # lags of steps where the distinction has value (before the quota)
    for lo in range(0, RECIP[1], a.chunk):
        m = min(a.chunk, RECIP[1] - lo)
        st, obs, _, _ = inputs(w, lay, lo, m)
        S = st[:, :T1].astype(np.int64)
        res = oracle.run(w, probs, S, obs, latents=[latent], ks=(1,))[latent]
        lag, bound = res['lag_discriminating'][:, :T_READ].astype(int), res['bound'][:, :T_READ]
        Sa = S[:, :T_READ]
        if lo < FIT[1]:
            i, t = np.nonzero(multi[Sa] & (bound >= BOUND_MIN) & (lag >= 0))
            fitk['path'].append(lo + i); fitk['t'].append(t); fitk['state'].append(Sa[i, t])
        elif lo < DONOR[1]:
            i, t = np.nonzero(multi[Sa] & (lag >= 0) & (lag <= DMAX))
            don['path'].append(lo + i); don['t'].append(t); don['state'].append(Sa[i, t]); don['lag'].append(lag[i, t])
        else:
            q, q_reset, q_twin = oracle_predictions_O(w, probs, S, obs, perm, O, latent)
            V = ((q - q_reset) ** 2).mean((2, 3))
            req += np.bincount(lag[multi[Sa] & (lag >= 1) & (V > VALUE_EPS)], minlength=T_READ)[:T_READ]
            if a.anchors == 'certain':                               # registered anchors
                el = multi[Sa] & (bound >= BOUND_MIN) & (lag >= 1) & (V > VALUE_EPS)
            else:                                                     # exploratory: every step after the cue
                el = multi[Sa] & (lag >= 1)
            for j in range(m):
                ks = []
                for t in np.flatnonzero(el[j]):
                    b_ = cg.bin_of(lag[j, t])
                    if filled[b_] < QUOTA:
                        filled[b_] += 1
                        ks.append(t)
                ks = np.asarray(ks, int)
                if len(ks):
                    for f, v in (('path', np.full(len(ks), lo + j)), ('t', ks), ('state', Sa[j, ks]), ('lag', lag[j, ks]),
                                 ('V', V[j, ks]), ('dq', (q_twin[j, ks] - q[j, ks]).astype(np.float32))):
                        keep[f].append(v)
            del q, q_reset, q_twin
        del res
    arr = {f'value_{k}': np.concatenate(v) for k, v in keep.items()}
    arr |= {f'fit_{k}': np.concatenate(v) for k, v in fitk.items()}
    arr |= {f'donor_{k}': np.concatenate(v) for k, v in don.items()}
    with open(fz, 'xb') as f:
        np.savez_compressed(f, perm=perm, multi=multi, label=label, base=base, **arr)
    cum = np.cumsum(req) / max(req.sum(), 1)
    req_stats = dict(n=int(req.sum()), median=int(np.searchsorted(cum, 0.5)), p90=int(np.searchsorted(cum, 0.9)),
                     hist=req.tolist())
    doc = dict(tag=a.tag, anchors=a.anchors, chunk=a.chunk, required_lag=req_stats, spec_hash=w.spec_hash(), latent=latent, K=int(L.K), n_value=int(len(arr['value_t'])),
               kept_by_bin=np.bincount(cg.bin_of(arr['value_lag']), minlength=nb).tolist(), n_fit_states=int(len(arr['fit_t'])),
               n_donor_states=int(len(arr['donor_t'])), D=int(O.shape[1]), seconds=round(time.time() - t0, 1),
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__),
               manifest=provenance.manifest(vars(a)))
    with open(fj, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1, default=str)
    print(json.dumps(jr._jsonable({k: doc[k] for k in ('n_value', 'kept_by_bin', 'n_fit_states', 'n_donor_states', 'D', 'seconds',
                                                       'peak_rss_mb')})), flush=True)


# ================================================================ stage rooms_gate
def stage_rooms_gate(a):
    """The generalised oracle on rooms_translation against causal_rooms_20261120's stored value_dq (paths of the first
    stored anchors) and the generic twin map against side_tables' twin."""
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.policies import RandomWalk
    out = Path(a.out)
    f = out / 'rooms_gate.json'
    if f.exists():
        raise FileExistsError(f)
    w, _, latent, lay, _ = world_of('rooms_translation')
    L = w.latents['side']
    perm = class_shift(L.label.astype(np.int64), L.base.astype(np.int64))
    perm_ref, tab = cg.twin_perm(w)
    orc = dict(np.load(Path(a.oracle_dir) / 'oracle_anchors.npz'))
    O = predicted_O(w, lay)
    paths = np.unique(orc['value_path'])[:a.gate_paths]
    md = 0.0
    for p in paths:
        st, obs, _, _ = inputs(w, lay, int(p), 1)
        q, _, q_twin = oracle_predictions_O(w, RandomWalk().p[:w.A], st[:, :T1].astype(np.int64), obs, perm, O, 'side')
        idx = np.flatnonzero(orc['value_path'] == p)
        dq = (q_twin[0, orc['value_t'][idx]] - q[0, orc['value_t'][idx]])
        md = max(md, float(np.abs(dq - orc['value_dq'][idx]).max()))
    doc = dict(perm_equal_side_twin=bool(np.array_equal(perm, perm_ref)), O_equals_vision_mean=bool(np.allclose(O, w.channels['vision'].mean())),
               dq_maxabs_vs_stored=md, n_paths=int(len(paths)), passed=bool(np.array_equal(perm, perm_ref) and md <= 1e-6),
               script_sha256=jr._sha(__file__))
    with open(f, 'x') as fh:
        json.dump(doc, fh, indent=1)
    print(json.dumps(doc), flush=True)
    raise SystemExit(0 if doc['passed'] else 1)


# ================================================================ stage network
def load(tag, ck, planted_T=None):
    from project7_retention.analysis import causal_geometry as cg
    from project7_retention.analysis import symmetry_part1 as sp
    tw, w, latent, lay, exp = world_of(tag)
    if planted_T is not None:                    # review check 1: planted hold of half-life planted_T (planted_hold.py)
        from project7_retention.analysis.weights import planted_hold as ph
        return ph.OracleCore(w, lay, latent, ph.eps_of_half_life(planted_T)), 9000, 0.0
    if tag == 'rooms_translation':
        core, seed, kind, ckd, init_sigma, ident = cg.load_network(ck, tw)
        return core, int(seed), float(init_sigma)
    rd, step = Path(ck).parent, Path(ck).stem.split('_', 1)[1]
    core, cfg = sp.load_network(rd, step)
    if cfg['spec_hash'] != tw.spec_hash():
        raise SystemExit('checkpoint of another world')
    return core, int(cfg['seed']), float(core.rnn.hidden_init_sigma)


def stage_network(a):
    import torch
    from project7_retention import provenance
    from project7_retention.analysis import causal_geometry as cg
    torch.set_num_threads(min(4, a.threads))
    out = Path(a.out)
    tw, w, latent, lay, exp = world_of(a.tag)
    core, seed, init_sigma = load(a.tag, a.checkpoint, a.planted_T)
    step_name = Path(a.checkpoint).stem.split('_', 1)[1]
    sfx = '' if a.anchors == 'certain' else '_all'
    (out / f'parts{sfx}').mkdir(parents=True, exist_ok=True)
    fo = out / f'parts{sfx}' / f'{a.tag}_s{seed}_c{step_name}.json'
    if fo.exists():
        raise FileExistsError(f'{fo} exists; a result is never overwritten')
    t0 = time.time()
    oz = dict(np.load(out / f'oracle{sfx}_{a.tag}.npz'))
    label, base, perm = oz['label'], oz['base'], oz['perm']
    H = core.rnn.cell.hidden_size
    step, readout = cg.prnn_functions(core)
    gen = torch.Generator().manual_seed(seed + 7)

    def forward(lo, m):
        st, _, xo, xa = inputs(w, lay, lo, m)
        h0 = torch.rand(m, H, generator=gen) * init_sigma
        X = torch.cat([torch.from_numpy(xo), torch.from_numpy(xa)], 2)
        with torch.no_grad():
            Hc = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa), state=h0)
        return st, X, Hc, h0, xa

    # fit Q
    G, Kc = int(base.max()) + 1, int(label.max()) + 1
    sums, counts = np.zeros((G, Kc, H)), np.zeros((G, Kc))
    rollout_check = None
    for lo in range(FIT[0], FIT[1], a.chunk):
        st, X, Hc, h0, xa = forward(lo, a.chunk)
        sel = (oz['fit_path'] >= lo) & (oz['fit_path'] < lo + a.chunk)
        p_, t_, s_ = oz['fit_path'][sel] - lo, oz['fit_t'][sel], oz['fit_state'][sel]
        hh = Hc[p_, t_].double().numpy()
        np.add.at(sums, (base[s_], label[s_]), hh)
        np.add.at(counts, (base[s_], label[s_]), 1)
        if rollout_check is None:
            with torch.no_grad():
                ref = core._rollout_from_anchors(Hc[:2], torch.from_numpy(xa[:2]), torch.arange(T_READ))[:, 1:]
                rc = 0.0
                for i in range(2):
                    seq = torch.from_numpy(np.stack([xa[i, t:t + K_H + 1] for t in range(T_READ)]))
                    mine = cg.rollout(step, readout, Hc[i, :T_READ], seq, lay.obs_dim)
                    rc = max(rc, float((mine - ref[i].permute(1, 0, 2)).abs().max()))
                rollout_check = rc
        del Hc
    Q, n_groups = subspace_K(sums, counts)
    Qt = torch.from_numpy(Q.astype(np.float32))
    # donor pool
    pool = {}
    for lo in range(DONOR[0], DONOR[1], a.chunk):
        st, X, Hc, h0, xa = forward(lo, a.chunk)
        sel = (oz['donor_path'] >= lo) & (oz['donor_path'] < lo + a.chunk)
        for p_, t_, s_, l_ in zip(oz['donor_path'][sel] - lo, oz['donor_t'][sel], oz['donor_state'][sel], oz['donor_lag'][sel]):
            key = (int(s_), int(l_))
            if len(pool.get(key, ())) < CAP:
                pool.setdefault(key, []).append(Hc[p_, t_].clone())
        del Hc
    # recipients
    vp, vt, vl, vdq = oz['value_path'], oz['value_t'], oz['value_lag'], oz['value_dq']
    proj, gain = np.full(len(vp), np.nan), np.full(len(vp), np.nan)
    cross = np.zeros(len(vp), bool)          # --save-anchors: the latent class changes on the path between cue and anchor
    dqq = (vdq.astype(np.float64) ** 2).sum((1, 2))
    rng = np.random.default_rng([seed, 0x1A7C])
    chains = matched = 0
    for lo in range(RECIP[0], RECIP[1], a.chunk):
        st, X, Hc, h0, xa = forward(lo, a.chunk)
        idx = np.flatnonzero((vp >= lo) & (vp < lo + a.chunk))
        if not len(idx):
            del Hc
            continue
        S = st[:, :T1].astype(np.int64)
        pp, tt, ll = vp[idx] - lo, vt[idx], vl[idx]
        chg = np.concatenate([np.zeros((S.shape[0], 1), int), np.cumsum(label[S][:, 1:] != label[S][:, :-1], 1)], 1)
        cross[idx] = chg[pp, tt] - chg[pp, tt - ll] > 0
        if not a.skip_dyn:                       # latch_planted: T_dyn is not needed for the F calibration
            M, _ = jr.propagate(step, Hc, X, h0, pp, tt, ll, Qt)
            k = Q.shape[1]
            gain[idx] = np.sqrt((M ** 2).sum((1, 2)) / k)
        cue = tt - ll
        keys, inv = np.unique(np.stack([pp, cue], 1), axis=0, return_inverse=True)
        inv = inv.ravel()
        starts, anchors_of, hs = [], [], []
        for g, (p, c) in enumerate(keys):
            chains += 1
            members = np.flatnonzero(inv == g)
            for d in range(0, min(DMAX, ll[members].max() - 1) + 1):
                s = int(S[p, c + d])
                tw_ = int(perm[s])
                if tw_ != s and (tw_, d) in pool:
                    mem = [(int(idx[i]), int(tt[i])) for i in members if ll[i] > d]
                    if mem:
                        matched += 1
                        starts.append((p, c + d)); anchors_of.append(mem)
                        hs.append(pool[(tw_, d)][int(rng.integers(len(pool[(tw_, d)])))])
                    break
        if starts:
            from project7_retention.analysis.weights import donor_patch as dp
            starts = np.asarray(starts)
            got = dp.propagate_states(step, Hc, X, starts, torch.stack(hs), anchors_of)
            ai = np.array(sorted(got))
            hpt = torch.stack([got[i][1] for i in ai])
            pa, t_ai = vp[ai] - lo, vt[ai]
            seq = torch.from_numpy(np.stack([xa[p_, t_:t_ + K_H + 1] for p_, t_ in zip(pa, t_ai)]))
            with torch.no_grad():
                dpred = (cg.rollout(step, readout, hpt, seq, lay.obs_dim)
                         - cg.rollout(step, readout, Hc[pa, t_ai], seq, lay.obs_dim)).double().numpy()
            proj[ai] = (dpred * vdq[ai].astype(np.float64)).sum((1, 2))
        del Hc
    if a.save_anchors:                       # exploratory split of F by class changes between cue and anchor
        with open(out / f'anchors_{a.tag}_s{seed}_c{step_name}.npz', 'xb') as fz:
            np.savez_compressed(fz, path=vp, t=vt, lag=vl, proj=proj, dqq=dqq, cross=cross)
    # curves and R
    res = dict(tag=a.tag, anchors=a.anchors, seed=seed, checkpoint=str(a.checkpoint), step=step_name, k=int(Q.shape[1]), n_groups_fit=n_groups,
               chains=chains, chains_matched=matched, match_rate=matched / max(chains, 1), rollout_check=rollout_check)
    for nm, vals, ratio in (('F', proj, True), ('dyn', gain, False)):
        cur = []
        for lo_, hi_ in cg.bins():
            if lo_ < 1:
                continue
            mk = np.isfinite(vals) & (vl >= lo_) & (vl <= hi_)
            if mk.sum() >= MIN_SPLIT:
                v = (vals[mk].sum() / dqq[mk].sum()) if ratio else float(vals[mk].mean())
                cur.append((float(vl[mk].mean()), float(v), int(mk.sum())))
        x, y = [c[0] for c in cur], [c[1] for c in cur]
        t_rel, t_abs = jr.half_lives(x, y)
        res |= {f'{nm}_T_rel': t_rel, f'{nm}_T_abs': t_abs, f'{nm}_first': y[0] if y else np.nan,
                f'{nm}_censor_lag': max(x) if x else np.nan, f'{nm}_curve': [[a_, b_, n_] for a_, b_, n_ in cur]}
    fT = res['F_censor_lag'] if np.isinf(res['F_T_rel']) else res['F_T_rel']
    dT = res['dyn_censor_lag'] if np.isinf(res['dyn_T_rel']) else res['dyn_T_rel']
    comp = bool(np.isfinite(res['F_first']) and res['F_first'] >= 0.1 and np.isfinite(fT) and np.isfinite(dT) and dT > 0)
    res |= dict(computable=comp, R=fT / dT if comp else np.nan, F_censored=bool(np.isinf(res['F_T_rel'])),
                dyn_censored=bool(np.isinf(res['dyn_T_rel'])), seconds=round(time.time() - t0, 1),
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, script_sha256=jr._sha(__file__),
                manifest=provenance.manifest(vars(a)))
    with open(fo, 'x') as f:
        json.dump(jr._jsonable(res), f, indent=1, default=str)
    print(json.dumps(jr._jsonable({k: res[k] for k in ('tag', 'seed', 'step', 'k', 'match_rate', 'F_first', 'F_T_rel', 'dyn_T_rel',
                                                       'R', 'computable', 'rollout_check', 'seconds', 'peak_rss_mb')})), flush=True)
    if rollout_check is not None and rollout_check > 1e-5:
        raise SystemExit(f'the batched rollout differs from _rollout_from_anchors by {rollout_check}')


def _fl(v):
    return np.inf if v == 'inf' else (np.nan if v is None else float(v))


def gate_row(p, refF, refD):
    """One gate comparison. A censored value ('inf' in the part file) is not a reproduction: its error is inf (amendment 1:
    the first gate run crashed on the string)."""
    fT, dT = _fl(p['F_T_rel']), _fl(p['dyn_T_rel'])
    return dict(F_T_rel=fT, ref_F_T_rel=refF, err_F=abs(fT / refF - 1), F_censor_lag=p['F_censor_lag'], dyn_T_rel=dT,
                ref_dyn_T_rel=refD, err_dyn=abs(dT / refD - 1), R=p['R'], match_rate=p['match_rate'])


def stage_network_gate(a):
    """Registered gate: the generalised instrument on rooms M5 seeds 20 and 21 (ckpt_80000) reproduces T_rel(F twin) of
    donor_per_network.csv and T_rel of the sidek amplitude gain of q1_per_network.csv within 10%."""
    out = Path(a.out)
    f = out / 'rooms_network_gate.json'
    if f.exists():
        raise FileExistsError(f)
    w_dir = out.parent
    don = {int(r['seed']): r for r in csv.DictReader(open(w_dir / 'donor_per_network.csv'))}
    q1 = {int(r['seed']): r for r in csv.DictReader(open(w_dir / 'q1_per_network.csv')) if r['tag'] == 'trained'}
    rows = []
    for s in (20, 21):
        p = json.loads((out / 'parts' / f'rooms_translation_s{s}_c80000.json').read_text())
        rows.append(gate_row(p, float(don[s]['F_twin_T_rel']), float(q1[s]['T_dyn_rel'])) | dict(seed=s))
    passed = all(bool(r['err_F'] <= 0.10) and bool(r['err_dyn'] <= 0.10) for r in rows)
    doc = dict(passed=passed, rows=rows, sources=[str(w_dir / 'donor_per_network.csv'), str(w_dir / 'q1_per_network.csv')])
    with open(f, 'x') as fh:
        json.dump(jr._jsonable(doc), fh, indent=1)
    print(json.dumps(jr._jsonable(doc)), flush=True)
    raise SystemExit(0 if passed else 1)


def _num(step):
    return 80000 if step == 'final' else int(step)


def stage_aggregate(a):
    """The registered rules (latch_registration.json) over the Y3 parts and audit_20261121/timing/split.csv."""
    from project7_retention.analysis.retention_l4 import _t_interval
    out = Path(a.out)
    fs, fc = out / 'latch_summary.json', out / 'latch_per_checkpoint.csv'
    for f in (fs, fc):
        if f.exists():
            raise FileExistsError(f)
    split = {(r['world'], int(r['seed'])): r for r in csv.DictReader(open(a.split_csv))}
    parts = [json.loads(Path(p).read_text()) for p in sorted((out / 'parts').glob('y3*_s*_c*.json'))]
    rows, nets = [], {}
    for p in parts:
        sp_ = split[(p['tag'], int(p['seed']))]
        r = dict(tag=p['tag'], seed=int(p['seed']), cls=sp_['cls'], split=float(sp_['split']), step=_num(p['step']),
                 R=_fl(p['R']), computable=p['computable'], F_first=_fl(p['F_first']), F_T_rel=_fl(p['F_T_rel']),
                 dyn_T_rel=_fl(p['dyn_T_rel']), k=p['k'], match_rate=p['match_rate'])   # 'inf' / None as stored by _jsonable
        rows.append(r)
        sp_key = -1.0 if not np.isfinite(r['split']) else r['split']      # NaN splits (never) must not split one network
        nets.setdefault((r['tag'], r['seed'], r['cls'], sp_key), []).append(r)
    for v in nets.values():
        v.sort(key=lambda r: r['step'])

    def flank(v, s):
        b = [r for r in v if r['step'] < s]
        f_ = [r for r in v if r['step'] >= s]
        return (b[-1] if b else None), (f_[0] if f_ else None)

    def ratio(v, s):
        b, f_ = flank(v, s)
        if b is None or f_ is None or not (b['computable'] and f_['computable']):
            return np.nan
        return f_['R'] / b['R']

    acq = {k: v for k, v in nets.items() if k[2] == 'acquired'}
    nev = {k: v for k, v in nets.items() if k[2] == 'never'}
    rat = {k: ratio(v, k[3]) for k, v in acq.items()}
    fin = np.array([x for x in rat.values() if np.isfinite(x)])
    p1 = dict(n_computable=int(len(fin)), ratios={f'{k[0]} s{k[1]}': v for k, v in rat.items()},
              frac_ge2=float((fin >= 2).mean()) if len(fin) else np.nan)
    p1['verdict'] = 'not testable' if len(fin) < 4 else ('pass' if p1['frac_ge2'] >= 0.75 else 'fail')
    rev = dict(frac_le_half=float((fin <= 0.5).mean()) if len(fin) else np.nan)
    rev['verdict'] = 'not testable' if len(fin) < 4 else ('reverse outcome' if rev['frac_le_half'] >= 0.75 else 'not the reverse')
    ons = {}
    for k, v in acq.items():
        comp = [r for r in v if r['computable']]
        if not comp:
            ons[f'{k[0]} s{k[1]}'] = dict(onset=None)
            continue
        t_ = comp[0]
        after = [r['step'] for r in v if r['step'] >= k[3]]
        ons[f'{k[0]} s{k[1]}'] = dict(onset=t_['step'], R=t_['R'], split=k[3], ok=bool(t_['R'] >= 2 and t_['step'] in after[:2]))
    with_onset = [o for o in ons.values() if o['onset'] is not None]
    p1b = dict(per_network=ons, n_with_onset=len(with_onset),
               frac_ok=float(np.mean([o['ok'] for o in with_onset])) if with_onset else np.nan)
    p1b['verdict'] = 'not testable' if not with_onset else ('pass' if p1b['frac_ok'] >= 0.75 else 'fail')
    finals = {f'{k[0]} s{k[1]}': next((r for r in v if r['step'] == 80000), None) for k, v in nev.items()}
    comp_f = {n: r['R'] for n, r in finals.items() if r is not None and r['computable']}
    p2 = dict(n_computable=len(comp_f), R_final=comp_f, n_no_code=sum(1 for r in finals.values() if r is not None and not r['computable']))
    p2['verdict'] = 'not testable' if len(comp_f) < 3 else ('pass' if all(x < 2 for x in comp_f.values()) else 'fail')
    rng = np.random.default_rng(0x5A7C)
    keys = list(acq)
    splits = np.array([k[3] for k in keys])
    sham = []
    for _ in range(1000):
        ps = rng.permutation(splits)
        rr = np.array([ratio(acq[k], s) for k, s in zip(keys, ps)])
        rr = rr[np.isfinite(rr)]
        sham.append(float((rr >= 2).mean()) if len(rr) else np.nan)
    sham = np.array(sham)
    shamd = dict(p95=float(np.nanpercentile(sham, 95)) if np.isfinite(sham).any() else np.nan, n_finite=int(np.isfinite(sham).sum()),
                 observed=p1['frac_ge2'])
    shamd['split_specific'] = bool(np.isfinite(shamd['observed']) and np.isfinite(shamd['p95']) and shamd['observed'] > shamd['p95'])
    by = {}
    for r in rows:
        by.setdefault((r['cls'], r['step']), []).append(r)
    table = []
    for (c, s), rs in sorted(by.items()):
        Rv = [r['R'] for r in rs if r['computable']]
        table.append(dict(cls=c, step=s, n=len(rs), n_computable=len(Rv),
                          R_median=float(np.median(Rv)) if Rv else np.nan, R_min=float(min(Rv)) if Rv else np.nan,
                          R_max=float(max(Rv)) if Rv else np.nan,
                          F_first_median=float(np.nanmedian([r['F_first'] for r in rs])),
                          dyn_T_rel_median=float(np.nanmedian([r['dyn_T_rel'] for r in rs])),
                          n_dyn_censored=int(sum(np.isinf(r['dyn_T_rel']) for r in rs)),
                          n_F_censored=int(sum(np.isinf(r['F_T_rel']) for r in rs))))
    summ = dict(registration=str(out / 'latch_registration.json'), n_parts=len(parts), n_acquired=len(acq), n_never=len(nev),
                P1=p1, P1b=p1b, P2=p2, sham=shamd, reverse=rev, R_by_class_and_checkpoint=table)
    jr._write(fc, rows)
    with open(fs, 'x') as f:
        json.dump(jr._jsonable(summ), f, indent=1)
    print(json.dumps(jr._jsonable({k: v for k, v in summ.items() if k != 'R_by_class_and_checkpoint'}), indent=1), flush=True)
    for t in table:
        print(t, flush=True)


MERGE_WORLDS = ('y3_odour_n1_r1', 'y3_wall_n1_r1', 's2_odour_L8', 's2_odour_L16')


def f_at(curve, lag):
    """Linear interpolation of a bin curve [[lag_mean, F, n], ...] at `lag`; NaN outside the reported bins."""
    if not curve:
        return np.nan
    x, y = np.array([c[0] for c in curve]), np.array([c[1] for c in curve])
    return float(np.interp(lag, x, y)) if x[0] <= lag <= x[-1] else np.nan


def stage_table(a):
    """hold_table_registration.json: per world, the required lag (oracle, before the quota), F at the required median and
    p90 lag, T_abs(F) and R of the 80,000 networks (median over networks), and F of the step-0 networks."""
    out = Path(a.out)
    fs, fc = out / 'hold_table.json', out / 'hold_table.csv'
    for f in (fs, fc):
        if f.exists():
            raise FileExistsError(f)
    rows, per = [], []
    for fj in sorted(out.glob('oracle_all_*.json')):
        o = json.loads(fj.read_text())
        tag, rq = o['tag'], o['required_lag']
        parts = [json.loads(p.read_text()) for p in sorted((out / 'parts_all').glob(f'{tag}_s*_c*.json'))]
        tr = [p for p in parts if p['step'] == '80000']
        un = [p for p in parts if p['step'] == '0']
        for p in parts:
            per.append(dict(world=tag, seed=p['seed'], step=p['step'], F_at_median=f_at(p['F_curve'], rq['median']),
                            F_at_p90=f_at(p['F_curve'], rq['p90']), F_first=_fl(p['F_first']), F_T_abs=_fl(p['F_T_abs']),
                            R=_fl(p['R']), computable=p['computable'], match_rate=p['match_rate'], source=str(out / 'parts_all')))
        med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan  # noqa: E731
        Fm = np.array([f_at(p['F_curve'], rq['median']) for p in tr])
        rows.append(dict(world=tag, n=len(tr), n_untrained=len(un), required_n=rq['n'], required_median=rq['median'],
                         required_p90=rq['p90'], F_at_median=med(Fm), F_at_median_min=float(np.nanmin(Fm)) if np.isfinite(Fm).any() else np.nan,
                         F_at_median_max=float(np.nanmax(Fm)) if np.isfinite(Fm).any() else np.nan,
                         F_at_p90=med(np.array([f_at(p['F_curve'], rq['p90']) for p in tr])),
                         F_T_abs=med(np.array([_fl(p['F_T_abs']) for p in tr])), R=med(np.array([_fl(p['R']) for p in tr])),
                         n_R_computable=int(sum(p['computable'] for p in tr)),
                         untrained_F_at_median=med(np.array([f_at(p['F_curve'], rq['median']) for p in un])),
                         untrained_F_first=med(np.array([_fl(p['F_first']) for p in un]))))
    pred = {}
    for r in rows:
        if r['world'] in MERGE_WORLDS:
            pred[r['world']] = dict(rule='F < 0.2', F=r['F_at_median'], holds=bool(r['F_at_median'] < 0.2) if np.isfinite(r['F_at_median']) else None)
        elif r['world'] == 'rooms_translation':
            pred[r['world']] = dict(rule='F > 0.5', F=r['F_at_median'], holds=bool(r['F_at_median'] > 0.5) if np.isfinite(r['F_at_median']) else None)
    doc = dict(registration=str(out / 'hold_table_registration.json'), table=rows, prediction=pred,
               prediction_holds=all(v['holds'] for v in pred.values()) if pred and all(v['holds'] is not None for v in pred.values()) else None,
               per_network=per, script_sha256=jr._sha(__file__))
    jr._write(fc, rows)
    with open(fs, 'x') as f:
        json.dump(jr._jsonable(doc), f, indent=1)
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    print(json.dumps(jr._jsonable(pred), indent=0), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('oracle', 'rooms_gate', 'network', 'network_gate', 'aggregate', 'table'))
    ap.add_argument('--split-csv', default=str(Path.home() / 'symm/results/project7/audit_20261121/timing/split.csv'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag')
    ap.add_argument('--checkpoint')
    ap.add_argument('--oracle-dir', default=str(Path.home() / 'symm/results/project7/causal_rooms_20261120'))
    ap.add_argument('--gate-paths', type=int, default=3)
    ap.add_argument('--skip-dyn', action='store_true', help='latch_planted: skip the T_dyn propagation (F only)')
    ap.add_argument('--save-anchors', action='store_true',
                    help='latch_planted: save per-anchor proj, dqq and whether the latent class changes between cue and anchor')
    ap.add_argument('--planted-T', type=float, default=None,
                    help='review check 1: measure a planted hold (planted_hold.OracleCore) of this half-life (0: none, inf: perfect); --checkpoint names it')
    ap.add_argument('--chunk', type=int, default=CHUNK, help='paths per chunk (oracle and network stages); must divide 400')
    ap.add_argument('--anchors', choices=('certain', 'all'), default='certain',
                    help="certain: the registered anchors; all: exploratory, every multi-class step with lag >= 1 (no bound or V filter)")
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args(argv)
    dict(oracle=stage_oracle, rooms_gate=stage_rooms_gate, network=stage_network, network_gate=stage_network_gate,
         aggregate=stage_aggregate, table=stage_table)[a.stage](a)


if __name__ == '__main__':
    main()
