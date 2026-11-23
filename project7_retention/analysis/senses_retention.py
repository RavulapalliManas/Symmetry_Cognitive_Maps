#!/usr/bin/env python3
"""Figure 4 (Y3 and Y3b; S2 and M6 in extended data): retention of a symmetry break against the ideal
observer's delay, across the senses. Written 20 November 2026, before any Y3, Y3b, S2 or M6 network existed.

Measure, per network (one world, one seed, the final checkpoint):
  q    = (R - c) / (B - c), the fraction of the available information about the break that the hidden state
         carries where the break pays. R: held-out accuracy of a linear decoder of the break's class from the
         hidden state; B: the oracle's mean maximum posterior on the scored states (the paper's B: the accuracy
         of the ideal observer's own guess); c: chance, 1 / (classes present in the state's alias group),
         averaged over the scored states. q is NaN when B - c < MIN_GAP.
  rho  = (R - F) / (B - F), the measure Y3.json registered: F is the same decoder trained on the network's
         current input (observation and action of the step), the memoryless floor. Reported for every world.
         It is not the centre-panel measure (predictions/Y3_analysis_1.json gives the reason: at delay 0 the
         break is in the current input, so F is near B and rho measures nothing; q does not subtract it).
  Scored steps per experiment (`SCORED`): Y3 and Y3b, the payoff onsets of the break (oracle._onsets: a step
  whose next payoff is now, after a step without one; the steps the registered delays are measured at);
  S2, the prediction steps (timer j = payoff_lag - 1); M6, the first payoff onset after each room exit. Every
  world also gets q_all and rho_all over every step whose alias group has two or more classes (the only
  reading for the zero-value worlds, which have no payoff onset).
Decoder: stage2_retention's estimator generalised to K classes (retention_l4.balanced_k): GroupKFold(5) by
  path; training states balanced over classes inside each alias group (so position cannot stand in for the
  class), at most TRAIN_MAX per fold; StandardScaler and multinomial logistic regression; scored states
  balanced the same way. A count rule: fewer than MIN_SCORED balanced scored states gives NaN.
Held-out paths: bridge.paths with key (HELDOUT_STREAM,), N_PATHS paths of T = 200 steps, chunks of CHUNK;
  observations World.observe(seed HELDOUT_STREAM, batch = chunk index), which draws the same noise as
  bridge.encode with the same batch (checked per chunk on every non-vision channel). Hidden states are read
  at steps 0 .. T_READ - 1 (195), as retention_l4.
Validated before use on synthetic codes with known answers (tests/project7_retention/test_senses_retention.py):
  a code that carries the class gives q near 1, a folded code (the alias group only) gives q near 0, a code
  that carries the class on a fraction p of steps gives q near p; the statistics recover a known negative
  slope and return an interval that holds 0 for a null.
Peak memory, stated before any run: per chunk of 100 paths the views (100 x 201 x 147 x 4 bytes, 12 MB), the
  oracle working set (500 x N x 8 x 12 bytes at chunk 500; 250 MB at N = 5,184) and the hidden states
  (100 x 195 x 500 x 4 bytes, 39 MB); kept: TRAIN_PER_PATH steps per path plus the scored steps, at most
  N_PATHS x (40 + 60) x (500 + 160) x 4 bytes = 264 MB. About 0.8 GB with torch and sklearn loaded.
  Measured (20 November 2026, a first version that scored every payoff step, not the onsets): 0.83 GB at
  200 paths and 2 networks, 1.40 GB at 500 paths and 2 networks, 4.56 GB at 1,000 paths and 5 networks; the
  kept steps were 194 per path, not 40 + onsets. Re-measure before a full run.

usage (from the repository root, PYTHONPATH=.):
  senses_retention.py score --exp Y3 --tag y3_floor_n1_r1 --runs RUNS_DIR [RUNS_DIR ...] --out DIR
  senses_retention.py score --exp Y3 --tag y3_floor_n1_r1 --init-seeds 20 21 --out DIR    (untrained networks)
  senses_retention.py score --exp Y3 --predictions FILE --tag TAG --runs RUNS_DIR --out DIR   (another file)
  senses_retention.py aggregate --out DIR
Policy: held-out paths and the oracle use the random walk (bridge.paths, calibrate.WALK) for every network,
whatever policy trained it.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PRED = Path(__file__).resolve().parents[1] / 'predictions'
FILES = dict(Y3='Y3.json', Y3b='Y3b.json', Y3b2='Y3b2.json', S2='S2.json', M6='M6.json')
SCORED = dict(Y3='payoff_onset', Y3b='payoff_onset', Y3b2='payoff_onset', S2='prediction_step',
              M6='first_payoff_after_exit')
N_PATHS, T, T_READ, CHUNK = 1000, 200, 195, 100
TRAIN_PER_PATH = 40
# Per experiment (added 21 November 2026, after the untrained dry run): S2 and M6 events are rare on 200-step paths
# (a cue about 0.04 per path), so they read 1,000-step paths. S2 balances classes globally (group 'none'):
# last_room is independent of the pose by construction (lagged.py), so position cannot stand in for it. Y3, Y3b and
# M6 balance inside the alias group (the class is a function of position there).
SETTINGS = dict(Y3=dict(T=200, n=1000, per=40, group='base'), Y3b=dict(T=200, n=1000, per=40, group='base'),
                Y3b2=dict(T=200, n=1000, per=40, group='base'),
                S2=dict(T=1000, n=2000, per=20, group='none'), M6=dict(T=1000, n=4000, per=10, group='base'))
K_CLASSES = dict(Y3=4, Y3b=4, Y3b2=4, S2=2, M6=2)
# Floor worlds (tag holds 'floor'): onsets lie near the rough quadrant's border, so few alias groups hold all 4 classes;
# 1,000 paths gave 140 scored states for y3b2_floor (rule: 200). They read 3,000 paths at 15 training steps per path.
FLOOR = dict(n=3000, per=15)
TRAIN_MAX = 40_000
MIN_SCORED = 200
MIN_GAP = 0.02
VALUE_EPS = 1e-12


# ---------------------------------------------------------------- estimator (validated on synthetic codes)
def _balanced(label, group, rng, idx):
    from project7_retention.analysis.retention_l4 import balanced_k
    return balanced_k(label, group, rng, idx)


def heldout_predictions(X, label, group, tid, train, scored, seed, train_max=TRAIN_MAX):
    """Predicted class of every scored state from a decoder that never saw its path: GroupKFold(5) by tid
    over train | scored; per fold, training states from `train` balanced over classes per group (at most
    train_max), StandardScaler and multinomial logistic regression. -1 where no decoder was fitted."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    pred = np.full(len(label), -1)
    ix = np.flatnonzero(train | scored)
    for tr, te in GroupKFold(n_splits=5).split(ix, groups=tid[ix]):
        tr, te = ix[tr], ix[te]
        a = _balanced(label, group, rng, tr[train[tr]])
        if len(a) > train_max:
            a = rng.choice(a, train_max, replace=False)
        b = te[scored[te]]
        if len(np.unique(label[a])) < 2 or not len(b):
            continue
        sc = StandardScaler().fit(X[a])
        clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(X[a]), label[a])
        pred[b] = clf.predict(sc.transform(X[b]))
    return pred


def score(pred_net, pred_mem, label, group, tid, scored, maxpost, seed, min_scored=MIN_SCORED, K=None):
    """R, F, B, c, q, rho on a subset of the scored states balanced over classes per group, among states that
    have both predictions. q = (R - c) / (B - c), rho = (R - F) / (B - F); NaN under the count rule or when the
    gap is below MIN_GAP. With K given, only alias groups that hold all K classes among the balanced scored states
    are scored, and c = 1 / K. Reason (tested): in a group that lacks a class, a decoder that reads position learns
    never to predict the missing class, so its chance is 1 / (classes present), while a code without position has
    chance 1 / K; restricting to complete groups makes the chance 1 / K for every code. Two earlier versions failed
    the known-answer tests: c = mean 1 / (classes present) (wrong for codes without position; untrained q to -1.3)
    and c = 1 / K over all groups (a null code that reads position scored q = 0.095)."""
    rng = np.random.default_rng(seed + 11)
    ok = scored & (pred_net >= 0) & (pred_mem >= 0)
    ix = _balanced(label, group, rng, np.flatnonzero(ok))
    if K and len(ix):                                    # only groups that hold all K classes: chance is then 1 / K
        full = {g for g in np.unique(group[ix]) if len(np.unique(label[ix][group[ix] == g])) == K}
        ix = ix[np.isin(group[ix], list(full))]
    out = dict(n_scored=int(len(ix)), n_paths=int(len(np.unique(tid[ix]))) if len(ix) else 0)
    if len(ix) < min_scored:
        return out | dict(R=np.nan, F=np.nan, B=np.nan, c=np.nan, q=np.nan, rho=np.nan)
    c = 1.0 / (K if K else len(np.unique(label[ix])))
    R, F, B = (float(np.mean(pred_net[ix] == label[ix])), float(np.mean(pred_mem[ix] == label[ix])),
               float(np.mean(maxpost[ix])))
    return out | dict(R=R, F=F, B=B, c=c, q=(R - c) / (B - c) if B - c >= MIN_GAP else np.nan,
                      rho=(R - F) / (B - F) if B - F >= MIN_GAP else np.nan)


# ---------------------------------------------------------------- figure-4 statistics (validated on synthetic data)
def t_interval(v, level=0.95):
    from project7_retention.analysis.retention_l4 import _t_interval
    return _t_interval(v, level)


def per_seed_slopes(df, x='logd', y='q', seed='seed'):
    """OLS slope of y on x per seed (worlds with finite y), as a dict seed -> slope."""
    out = {}
    for s, g in df.groupby(seed):
        g = g[np.isfinite(g[y]) & np.isfinite(g[x])]
        if len(g) >= 3 and g[x].nunique() >= 2:
            out[s] = float(np.polyfit(g[x], g[y], 1)[0])
    return out


def slope_effect(df, x='logd', y='q'):
    """Mean over seeds of the per-seed slope, its 95% t-interval (n = seeds), and the count of negative slopes."""
    s = per_seed_slopes(df, x, y)
    m, lo, hi = t_interval(list(s.values()))
    return dict(slope=m, ci95=[lo, hi], n_seeds=len(s), n_negative=int(sum(v < 0 for v in s.values())),
                per_seed={str(k): v for k, v in s.items()})


def pair_tau(df, pairs, y='q'):
    """Per seed, Kendall-type concordance on the given determined pairs (a, b): +1 when y[a] > y[b] (a is
    predicted to keep more), -1 when below, 0 when equal or missing; tau = mean over pairs. Returns mean tau,
    its 95% t-interval over seeds, and the count of seeds with tau > 0."""
    taus = {}
    for s, g in df.groupby('seed'):
        v = dict(zip(g['world'], g[y]))
        sc = [np.sign(v[a] - v[b]) if np.isfinite(v.get(a, np.nan)) and np.isfinite(v.get(b, np.nan)) else 0.0
              for a, b in pairs]
        taus[s] = float(np.mean(sc))
    m, lo, hi = t_interval(list(taus.values()))
    return dict(tau=m, ci95=[lo, hi], n_seeds=len(taus), n_positive=int(sum(t > 0 for t in taus.values())),
                per_seed={str(k): v for k, v in taus.items()})


def sense_and_information(df, y='q'):
    """On world means: F test of sense terms added to y ~ logd (Y3.json test 2), and the residual variance of
    y ~ logd against y ~ bound (test 3)."""
    import statsmodels.formula.api as smf
    w = df.groupby(['world', 'sense'], as_index=False)[[y, 'logd', 'bound']].mean()
    w = w[np.isfinite(w[y])]
    out = dict(n_worlds=int(len(w)))
    if len(w) < 4:
        return out
    m0 = smf.ols(f'{y} ~ logd', w).fit()
    mb = smf.ols(f'{y} ~ bound', w).fit()
    out |= dict(resid_var_delay=float(m0.mse_resid), resid_var_bound=float(mb.mse_resid),
                r2_delay=float(m0.rsquared), r2_bound=float(mb.rsquared))
    if w['sense'].nunique() > 1 and len(w) > w['sense'].nunique() + 2:
        m1 = smf.ols(f'{y} ~ logd + C(sense)', w).fit()
        f, p, _ = m1.compare_f_test(m0)
        out |= dict(sense_F=float(f), sense_p=float(p))
    return out


# ---------------------------------------------------------------- worlds, oracle and networks
def entry(exp, tag, predictions=None):
    f = Path(predictions) if predictions else PRED / FILES[exp]
    return json.loads(f.read_text())['entries'][tag]


def world_of(exp, tag, predictions=None):
    """(training world, analysis world, latent, oracle row). The training world must match the checkpoints'
    spec hash; the analysis world adds layouts.with_pi_twin for the self-motion worlds."""
    from project7_retention.pomdp import layouts
    from project7_retention.training import bridge
    e = entry(exp, tag, predictions)
    w = bridge.world_from_entry(e['document'])
    if exp in ('Y3', 'Y3b', 'Y3b2'):
        if 'hd_error' in w.latents:
            return w, layouts.with_pi_twin(w), 'quarter_turn_pi', e.get('oracle', {})
        return w, w, 'quarter_turn', e.get('oracle', {})
    return w, w, ('last_room' if exp == 'S2' else 'side'), e.get('oracle', {})


def scored_mask(exp, world, latent, res, st, T_READ=T_READ):
    """(n, T_READ) bool: the scored steps of the experiment (module docstring)."""
    from project7_retention.pomdp import oracle
    r = res[latent]
    if SCORED[exp] == 'payoff_onset':
        m = oracle._onsets(r, 1, VALUE_EPS)          # the onsets the registered delays are measured at
    elif SCORED[exp] == 'prediction_step':
        from project7_retention.pomdp import lagged
        m = world.latents['timer'].label[st] == lagged.payoff_lag(world)
    else:
        ex = world.latents['exited'].label[st] == 1
        u = r['next_payoff']
        m = np.zeros(st.shape, bool)
        i, t = np.nonzero(ex)
        uu = u[i, t]
        keep = uu >= 0
        m[i[keep], uu[keep]] = True
    return m[:, :T_READ]


def find_checkpoints(runs, spec_hash):
    """seed -> path of the final checkpoint (ckpt_final.pt, else the largest step) of every run whose
    config.json names spec_hash, under the given runs folders."""
    out = {}
    for root in runs:
        for cfg in glob.glob(str(Path(root).expanduser() / '**' / 'config.json'), recursive=True):
            c = json.loads(Path(cfg).read_text())
            if c.get('spec_hash') != spec_hash:
                continue
            d = Path(cfg).parent
            ck = d / 'ckpt_final.pt'
            if not ck.exists():
                steps = [(int(m.group(1)), p) for p in d.glob('ckpt_*.pt') if (m := re.match(r'ckpt_(\d+)\.pt', p.name))]
                if not steps:
                    continue
                ck = max(steps)[1]
            seed = int(c.get('seed', d.name.split('_')[-1]))
            if seed in out:
                raise SystemExit(f'two runs of seed {seed} for {spec_hash[:12]}: {out[seed]} and {ck}')
            out[seed] = ck
    return out


def select_seeds(ckpts, seeds, tag=''):
    """ckpts restricted to `seeds` (a cohort); every requested seed must be present. Empty `seeds`: unchanged."""
    if not seeds:
        return ckpts
    missing = sorted(set(seeds) - set(ckpts))
    if missing:
        raise SystemExit(f'{tag}: seeds {missing} have no checkpoint')
    return {s: ckpts[s] for s in seeds}


def untrained(world, seed):
    import torch
    from project7_retention.training import bridge, train
    lay = bridge.layout(world)
    torch.manual_seed(seed)
    core = train.build_net(lay.obs_dim, lay.act_dim, 5, 500, seed).core
    core.eval()
    return core


def net_inputs(enc):
    parts = []
    if enc['u8'] is not None:
        parts.append(enc['u8'].astype(np.float32) * np.float32(1 / 255))
    if enc['extra'] is not None:
        parts.append(enc['extra'].astype(np.float32))
    return np.concatenate(parts, -1)


def collect(train_world, world, latent, exp, cores, n_paths=None, seed=0, beat=None):
    """One pass over the held-out paths for every network in `cores` (seed -> core). Returns the per-state
    arrays (label, group, tid, maxpost, bound, lag, train, scored, scored_all, x) and seed -> H."""
    import torch
    from project7_retention.pomdp import oracle
    from project7_retention.pomdp.calibrate import WALK
    from project7_retention.pomdp.lagged import chunk_for
    from project7_retention.training import bridge
    st_ = dict(SETTINGS[exp], **(FLOOR if 'floor' in getattr(train_world, '_tag', '') else {}))
    T, per, n_paths = st_['T'], st_['per'], n_paths or st_['n']
    T_READ = T - 5
    lay = bridge.layout(train_world)
    lat = world.latents[latent]
    size = np.bincount(lat.base)
    rng = np.random.default_rng(seed)
    keep = {k: [] for k in ('label', 'group', 'tid', 'maxpost', 'bound', 'lag', 'train', 'scored', 'scored_all', 'x')}
    H = {s: [] for s in cores}
    for b, lo in enumerate(range(0, n_paths, CHUNK)):
        m = min(CHUNK, n_paths - lo)
        st, ac = bridge.paths(train_world, m, T, (bridge.HELDOUT_STREAM,), start=lo)
        obs = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=b)
        enc = bridge.encode(train_world, lay, st, ac, bridge.HELDOUT_STREAM, batch=b)
        j = 0
        for col in lay.obs:                                   # the network sees what the oracle filters
            if col.kind == 'u8':
                continue
            o = obs[col.name]
            o = np.eye(col.width)[o] if col.kind == 'onehot' else np.asarray(o).reshape(m, T + 1, -1)
            if np.abs(enc['extra'][..., j:j + col.width] - (o + col.offset)).max() > 1e-5:
                raise SystemExit(f'{col.name}: the encoded input differs from the oracle observation')
            j += col.width
        res =oracle.run(world, WALK, st, obs, latents=[latent], ks=(1,), chunk=chunk_for(world.N))
        r = res[latent]
        S = st[:, :T_READ]
        multi = size[lat.base[S]] >= 2
        sc = scored_mask(exp, world, latent, res, st, T_READ) & multi
        tr = np.zeros_like(multi)
        for i in range(m):
            cand = np.flatnonzero(multi[i])
            if len(cand):
                tr[i, rng.choice(cand, min(per, len(cand)), replace=False)] = True
        kept = tr | sc
        x_in = np.concatenate([net_inputs(enc)[:, :T_READ], enc['act'][:, :T_READ]], -1)
        i, t = np.nonzero(kept)
        grp = lat.base[S][i, t] if st_['group'] == 'base' else np.zeros(len(i), np.int64)
        keep['label'].append(lat.label[S][i, t]); keep['group'].append(grp); keep['tid'].append(lo + i)
        keep['maxpost'].append(r['maxpost'][:, :T_READ][i, t]); keep['bound'].append(r['bound'][:, :T_READ][i, t])
        keep['lag'].append(r['lag_discriminating'][:, :T_READ][i, t]); keep['train'].append(tr[i, t])
        keep['scored'].append(sc[i, t]); keep['scored_all'].append(multi[i, t]); keep['x'].append(x_in[i, t])
        obs_net = torch.from_numpy(net_inputs(enc)[:, :T]); act = torch.from_numpy(enc['act'][:, :T])
        with torch.no_grad():
            for s, core in cores.items():
                h = core._forward_main_trajectory(obs_net, act)[:, :T_READ].numpy().astype(np.float32)
                H[s].append(h[i, t])
        del res, obs, enc
        if beat:
            beat(f'chunk {b + 1} of {-(-n_paths // CHUNK)}')
    arr = {k: np.concatenate(v) for k, v in keep.items()}
    return arr, {s: np.concatenate(v) for s, v in H.items()}


def score_network(arr, H, seed, K=None):
    out = {}
    pm = heldout_predictions(arr['x'], arr['label'], arr['group'], arr['tid'], arr['train'], arr['scored'] | arr['scored_all'], seed)
    pn = heldout_predictions(H, arr['label'], arr['group'], arr['tid'], arr['train'], arr['scored'] | arr['scored_all'], seed)
    out['at_scored'] = score(pn, pm, arr['label'], arr['group'], arr['tid'], arr['scored'], arr['maxpost'], seed, K=K)
    out['all_steps'] = score(pn, pm, arr['label'], arr['group'], arr['tid'], arr['scored_all'], arr['maxpost'], seed, K=K)
    return out


class Beat:
    def __init__(self, path):
        self.path, self.msg, self.stop = Path(path), 'start', threading.Event()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stop.is_set():
            self.path.write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {self.msg}\n')
            self.stop.wait(60)

    def __call__(self, msg):
        self.msg = msg

    def done(self):
        self.stop.set()
        self.path.with_suffix('.done').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ\n', time.gmtime()))


def stage_score(a):
    from project7_retention import provenance
    from project7_retention.analysis.retention_l4 import model_and_inputs
    out = Path(a.out).expanduser()
    name = f'{a.exp}_{a.tag}' + ('_init' if a.init_seeds else '')
    path = out / 'scores' / f'{name}.json'
    if path.exists():
        raise FileExistsError(path)
    beat = Beat(out / 'hb' / f'{name}.txt')
    t0 = time.time()
    train_world, world, latent, orc = world_of(a.exp, a.tag, a.predictions)
    train_world._tag = a.tag
    spec = train_world.spec_hash()
    if a.init_seeds:
        cores = {s: untrained(train_world, s) for s in a.init_seeds}
        ckpts = {s: 'untrained' for s in a.init_seeds}
    else:
        ckpts = find_checkpoints(a.runs, spec)
        ckpts = select_seeds(ckpts, a.seeds, a.tag)
        if not ckpts:
            raise SystemExit(f'{a.tag}: no checkpoint with spec hash {spec[:12]} under {a.runs}')
        cores = {}
        for s, ck in sorted(ckpts.items()):
            core, seed, kind, _ = model_and_inputs(ck, train_world)
            cores[s] = core
    arr, H = collect(train_world, world, latent, a.exp, cores, a.n_paths, beat=beat)
    rows = {}
    for s in sorted(cores):
        beat(f'decoding seed {s}')
        rows[str(s)] = score_network(arr, H[s], int(s), K_CLASSES[a.exp])
    doc = dict(exp=a.exp, tag=a.tag, seeds_requested=a.seeds or a.init_seeds or 'all found', settings=dict(SETTINGS[a.exp], **(FLOOR if 'floor' in a.tag else {})), K=K_CLASSES[a.exp], predictions=a.predictions or FILES[a.exp], latent=latent, spec_hash=spec, scored=SCORED[a.exp], n_paths=a.n_paths or (FLOOR if 'floor' in a.tag else SETTINGS[a.exp])['n'],
               checkpoints={str(k): str(v) for k, v in ckpts.items()}, untrained=bool(a.init_seeds),
               n_states=int(len(arr['label'])), n_scored_raw=int(arr['scored'].sum()),
               oracle=orc, seeds=rows, seconds=round(time.time() - t0, 1),
               manifest=provenance.manifest(vars(a)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x') as f:
        json.dump(doc, f, indent=1, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
    beat.done()
    print('wrote', path)


def table(out):
    """One row per (world, seed) from DIR/scores/*.json, with the oracle delay, bound and V5 of the world."""
    import pandas as pd
    rows = []
    for f in sorted(Path(out).glob('scores/*.json')):
        d = json.loads(f.read_text())
        o = d['oracle']
        delay = o.get('delay_secondary_mean', np.nan)
        if not o.get('n_onsets', 1):
            delay = np.inf                                   # no payoff: zero value
        sense = o.get('sense') or d['tag'].split('_')[1]          # the oracle block's sense first (N3b mirrors)
        c = 1.0 / d.get('K', K_CLASSES[d['exp']])
        for s, r in d['seeds'].items():
            for where in ('at_scored', 'all_steps'):
                x = dict(r[where])
                if np.isfinite(x.get('R', np.nan)):                 # q with c = 1 / K, whatever the file stored
                    x['c'] = c
                    x['q'] = (x['R'] - c) / (x['B'] - c) if x['B'] - c >= MIN_GAP else np.nan
                rows.append(dict(exp=d['exp'], world=d['tag'], sense=sense, seed=int(s), untrained=d['untrained'],
                                 where=where, delay=delay, logd=np.log2(1 + delay) if np.isfinite(delay) else np.nan,
                                 bound=o.get('bound', np.nan), V5=o.get('V5', np.nan), file=f.name,
                                 settings=json.dumps(d.get('settings', {})), **x))
    return pd.DataFrame(rows)


def y3b2_pairs():
    return [tuple(p) for p in json.loads((PRED / 'Y3b2.json').read_text())['determined_pairs']]


def with_delta(df):
    """Rows of trained networks with dq = q(trained) - q(untrained, same seed, same world, same steps) and drho
    likewise (predictions/Y3_analysis_2.json): the untrained network of a seed is that seed's trained network at
    step 0 (train.init_seed 'seed')."""
    key = ['exp', 'world', 'seed', 'where']
    base = df[df['untrained']].set_index(key)[['q', 'rho']].rename(columns={'q': 'q0', 'rho': 'rho0'})
    t = df[~df['untrained']].join(base, on=key)
    return t.assign(dq=t['q'] - t['q0'], drho=t['rho'] - t['rho0'])


def stage_aggregate(a):
    out = Path(a.out).expanduser()
    df = table(out)
    if a.untrained:
        d = df[df['untrained'] & (df['where'] == 'at_scored')].assign(dq=lambda x: x['q'], drho=lambda x: x['rho'])
    else:
        d = with_delta(df)
        d = d[d['where'] == 'at_scored']
    pooled = d[d['exp'].isin(['Y3', 'Y3b2', 'S2']) & np.isfinite(d['logd'])].drop_duplicates(['world', 'seed'])
    m = d[d['exp'] == 'Y3b2']
    stats = dict(
        measure='q of untrained networks (baseline)' if a.untrained else 'dq = q(trained) - q(untrained, same seed)',
        pooled_slope=slope_effect(pooled, y='dq') if len(pooled) else None,
        pooled_slope_rho=slope_effect(pooled, y='drho') if len(pooled) else None,
        matched_slope=slope_effect(m, y='dq') if len(m) else None,
        matched_pairs=pair_tau(m, y3b2_pairs(), y='dq') if len(m) else None,
        sense_and_information=sense_and_information(d[d['exp'] == 'Y3'], y='dq') if len(d) else None,
        n_rows=int(len(d)))
    path = out / ('figure4_stats_untrained.json' if a.untrained else 'figure4_stats.json')
    with open(path, 'w' if a.overwrite_stats else 'x') as f:
        json.dump(stats, f, indent=1, default=float)
    d.to_csv(out / ('figure4_table_untrained.csv' if a.untrained else 'figure4_table.csv'), index=False)
    print(json.dumps(stats, indent=1, default=float)[:4000])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='stage', required=True)
    s = sub.add_parser('score')
    s.add_argument('--exp', choices=tuple(FILES), required=True)
    s.add_argument('--tag', required=True)
    s.add_argument('--runs', nargs='*', default=[])
    s.add_argument('--init-seeds', nargs='*', type=int, default=[])
    s.add_argument('--seeds', nargs='*', type=int, default=[],
                   help='score only these seeds (all must be present); default: every seed found')
    s.add_argument('--n-paths', type=int, default=None, help='default: SETTINGS[exp]["n"]')
    s.add_argument('--predictions', help='another prediction file whose entries are built like those of --exp '
                                         '(for example N3b.json with --exp Y3); default: FILES[exp]')
    s.add_argument('--out', required=True)
    g = sub.add_parser('aggregate')
    g.add_argument('--out', required=True)
    g.add_argument('--overwrite-stats', action='store_true')
    g.add_argument('--untrained', action='store_true', help='statistics of the untrained networks (the baseline)')
    a = ap.parse_args(argv)
    (stage_score if a.stage == 'score' else stage_aggregate)(a)


if __name__ == '__main__':
    main()
