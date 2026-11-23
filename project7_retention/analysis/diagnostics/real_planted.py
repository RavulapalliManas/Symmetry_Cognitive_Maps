#!/usr/bin/env python3
"""Planted retention in REAL hidden states: the L4 rho-at-lag-4 estimator and the L3/M5 decoding half-life.

Collection (the networks' own states, the scoring's own paths and steps; retention_l4.py is imported, not changed):
  collect-l4     one L4 checkpoint (the path a score file records) on its world's cache: the hidden state and
                 input of every kept step, by the code of retention_l4.stage_score (same torch seed, same chunks,
                 same batches of 100 paths, so the same random initial states). Identity check written: the real-label
                 estimate's rho4 against the score file's (must be equal).
  collect-rooms  one rooms_translation checkpoint: the amendment-3 secondary-lag set of retention_l4.stage_heldout3
                 (same seed, chunks of 500, batches of 100). Identity check: its half-life against the heldout3 summary.

Planting (draw d of one network): a pseudo-label y = +1 / -1 drawn per cue run (path, step - lag), independent of
the real latent, so the real code carries no information about it; a random unit direction r in the support of
the network's state covariance S (pooled over the set); the state of a step at lag l becomes
h + a(l) y v,  v = S^(1/2) r  (whitened length 1),  a(l) = Phi^-1(0.5 + rho(l) (B - 0.5)) with B the step's bound.
Under a Gaussian state distribution the best linear readout then has accuracy Phi(a(l)): rho(l) is the planted
retention in the network's own noise metric. A model-free check is written per draw: the accuracy of the known
direction S^+ v (no fitting) on the lag bins ('oracle'). The estimator gets per-step label and cell tables
(pos = step index; cell = the real balance cell of the step's state), the real inputs x and the real bounds.
  L4 profile     rho(l) = min(rho4 exp(-(l - 4) / 2), 0.95)   (as planted_retention.py)
  rooms profile  rho(l) = min(2 ** (-l / h), 0.95), planted half-life h

Amendment 1 (registration_real_amendment1.json): --mode reliability. The planted code is strong and partly
unreliable: h + A y' v with A = --amp whitened units, and y' = y with probability p(l) = rho(l) 2 (B - 0.5), else
an independent fair coin, per step. When y' is perfectly decodable the best accuracy for y is 0.5 + p / 2, so the
planted rho is exact whatever the state distribution. A level of -1 is the calibration arm: rho = 0.95 at every lag
(its recovered rho checks that y' is decodable). --mode additive (the default) is the registered design above.

Subcommands: collect-l4, collect-rooms, levels (L4 rho4 per level), split (L4 split time over the 10 checkpoints;
control = the same network's real-label rho4 at each checkpoint), rooms (half-life per planted h). One writer per
output file; existing files are refused.

Peak memory, stated before the run. collect-l4: as stage_score (bound 1.4 GB; measured 0.68-0.80 GB). collect-rooms:
as stage_heldout3 for one clock (measured 1.06 GB for all clocks). levels / split / rooms: one network's set
(L32 9,588 x 500 x 4 B = 19 MB; rooms 27,438 x 500 x 4 B = 55 MB), its covariance and square root (2 MB), one
estimate call (StandardScaler copies about 4 x the set, 6 null codes of n x 652 x 4 B: 430 MB for rooms), imports
400 MB. Bound: 1.2 GB. Run under guarded_run.sh (1,900 MB cap), 4 threads, nice 19.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from project7_retention.analysis import retention_l4 as rl4  # noqa: E402

SET = 'last_room:lag_moved'
L4_TAU, CAP = 2.0, 0.95
KEY = 20261122
STEPS = (32000, 38108, 49720, 64871, 84638, 110429, 144079, 187982, 245264, 320000)


def _key(s):
    return int(hashlib.sha256(str(s).encode()).hexdigest()[:8], 16)


def _new(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    return path


def _done(path, extra=None):
    Path(str(path) + '.done').write_text(json.dumps((extra or {}) | dict(
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)) + '\n')


# ---------------------------------------------------------------- collection
def collect_l4(score_file, cache_dir):
    """stage_score's collection for the checkpoint a score file records. Returns the set arrays, H and x."""
    import torch
    from project7_retention.training import bridge
    sf = json.loads(Path(score_file).read_text())
    ck_path = Path(sf['checkpoint'])
    cfg = json.loads((ck_path.parent / 'config.json').read_text())
    tag = rl4.run_tag(cfg)
    world, _ = rl4.heldout_world(tag)
    core, seed, _, _ = rl4.model_and_inputs(ck_path, world)
    cj = json.loads((Path(cache_dir) / f'cache_{tag}.json').read_text())
    cz = dict(np.load(Path(cache_dir) / f'cache_{tag}.npz'))
    lay = bridge.layout(world)
    sets = list(cj['sets'])
    need = np.unique(np.concatenate([cz[f'{k}__tid'] for k in sets]).astype(int))
    want = {}
    for k in sets:
        for t_, s_ in zip(cz[f'{k}__tid'].astype(int), cz[f'{k}__step'].astype(int)):
            want.setdefault(int(t_), set()).add(int(s_))
    H, X = {}, {}
    torch.manual_seed(seed)
    chunk = int(cj['chunk'])
    for bno in np.unique(need // chunk):
        lo = int(bno) * chunk
        m = min(chunk, int(cj['n_paths']) - lo)
        st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
        enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, int(bno))
        cols = [enc['u8'].astype(np.float32) * np.float32(1 / 255)] + ([enc['extra']] if enc['extra'] is not None else [])
        obs = np.concatenate(cols, -1)
        rows = need[(need >= lo) & (need < lo + m)] - lo
        with torch.no_grad():
            for i in range(0, len(rows), 100):
                rr = rows[i:i + 100]
                h = core._forward_main_trajectory(torch.from_numpy(obs[rr, :200]), torch.from_numpy(enc['act'][rr]))[:, :rl4.T_READ].numpy()
                for j, r_ in enumerate(rr):
                    t_ = lo + int(r_)
                    for s_ in want[t_]:
                        H[(t_, s_)] = h[j, s_].copy()
                        X[(t_, s_)] = np.concatenate([obs[r_, s_], enc['act'][r_, s_]])
                del h
        del enc, obs
    tid, stp = cz[f'{SET}__tid'].astype(int), cz[f'{SET}__step'].astype(int)
    out = dict(H=np.stack([H[(t, s)] for t, s in zip(tid, stp)]).astype(np.float32),
               x=np.stack([X[(t, s)] for t, s in zip(tid, stp)]).astype(np.float32),
               tid=tid, step=stp, state=cz[f'{SET}__state'].astype(int), lag=cz[f'{SET}__lag'].astype(int),
               B=cz[f'{SET}__B'].astype(float), label=cz[f'{SET}__label'].astype(int), cell=cz[f'{SET}__cell'].astype(int))
    return out, dict(tag=tag, seed=seed, step=int(sf['step']), checkpoint=str(ck_path), score_rho4=sf['sets'][SET]['rho4'],
                     score_file=str(score_file))


def real_rho4(d, seed):
    ev = dict(H=d['H'], x=d['x'], pos=np.stack([d['state'], np.zeros(len(d['H']), int)], 1), lag=d['lag'], tid=d['tid'], B=d['B'])
    rows, summ = rl4.estimate(ev, d['label'], d['cell'], seed, None)
    return rl4.rho_at_lag(rows, rl4.LAG4, 'rho_net_logit'), rows, summ


def cmd_collect_l4(a):
    out = _new(a.out)
    d, meta = collect_l4(a.score_file, a.cache_dir)
    r4, _, _ = real_rho4(d, meta['seed'])
    meta |= dict(recomputed_rho4=r4, identical=bool(r4 == meta['score_rho4'] or (np.isnan(r4) and np.isnan(meta['score_rho4']))),
                 abs_diff=float(abs(r4 - meta['score_rho4'])))
    np.savez(out, **d, meta=json.dumps(meta))
    _done(out, meta)
    print(json.dumps(meta), flush=True)


def collect_rooms(ckpt, seed_expected=None, pilot_paths=10_000, chunk=500, quota=3000):
    """stage_heldout3's amendment-3 secondary-lag set (rooms_translation), its labels and cells."""
    import torch
    from project7_retention.analysis import side_retention as sr
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import derived
    from project7_retention.training import bridge
    world, sheet = rl4.heldout_world('rooms_translation')
    core, seed, _, _ = rl4.model_and_inputs(ckpt, world)
    probs = RandomWalk().p[:world.A]
    T_sheet = int(sheet['T']) if sheet else 200
    d1 = derived.derive(world, probs, T_sheet, 1, named=False)
    d4 = derived.derive(world, probs, T_sheet, 4, alias1=d1.alias, named=False)
    lats = {'derived_m1': derived.derived_latent(d1, 'derived_m1'), 'derived_m4': derived.derived_latent(d4, 'derived_m4')}
    named = {n: world.latents[n].label for n in rl4.EXCLUDE_IF_EQUAL if n in world.latents}
    a6 = rl4.a6_target(sheet, {n: np.asarray(v.glabel) for n, v in lats.items()}, named) if sheet else None
    target = (a6['targets'] or [None])[0] if a6 else 'derived_m4'
    lat = lats[target]
    multi = derived._multi_label(lat.base, lat.label)
    side = world.latents.get('side')
    pooled = side is not None and rl4.partition_equals(lat.base, lat.label, side.label) and (side.label[multi] < 2).all()
    if not pooled:
        raise SystemExit('rooms target is not pooled side-oriented: this script covers the pooled estimator only')
    lab = np.where(multi, side.label, -1)
    cell = np.where(multi, lat.base, -1)
    lay = bridge.layout(world)
    d = dict(filled=np.zeros(len(rl4.LOWS_BINS()), int), H=[], x=[], pos=[], lag=[], tid=[], B=[], step=[])
    torch.manual_seed(seed)
    for bno, lo in enumerate(range(0, pilot_paths, chunk)):
        m = min(chunk, pilot_paths - lo)
        st, ac = bridge.paths(world, m, 200, (bridge.HELDOUT_STREAM,), start=lo)
        o = world.observe(st, ac, bridge.HELDOUT_STREAM, batch=bno)
        o = {k: (v[:, :rl4.T_READ] if k in world.channels else v[:, :rl4.T_READ - 1]) for k, v in o.items()}
        S = st[:, :rl4.T_READ].astype(np.int64)
        r = rl4.a3_chunk(world, lat, S, o, probs, value=False)
        enc = bridge.encode(world, lay, st, ac, bridge.HELDOUT_STREAM, 0)
        obs = enc['u8'].astype(np.float32) * np.float32(1 / 255)
        with torch.no_grad():
            Hc = np.concatenate([core._forward_main_trajectory(torch.from_numpy(obs[i:i + 100, :200]),
                                                               torch.from_numpy(enc['act'][i:i + 100]))[:, :rl4.T_READ].numpy()
                                 for i in range(0, len(st), 100)])
        lagc = r['lag_secondary'].astype(int)
        for i in range(len(S)):
            mk = multi[S[i]] & (r['within'][i] >= sr.BOUND_MIN) & (lagc[i] >= 0)
            keep = sr.take(mk, lagc[i], d['filled'], quota)
            if len(keep):
                d['H'].append(Hc[i, keep]); d['x'].append(np.concatenate([obs[i, keep], enc['act'][i, keep]], 1))
                d['pos'].append(np.stack([S[i, keep], np.zeros(len(keep), int)], 1)); d['lag'].append(lagc[i, keep])
                d['tid'].append(np.full(len(keep), lo + i)); d['B'].append(r['within'][i, keep].astype(float))
                d['step'].append(np.asarray(keep, int))
        del Hc, obs, enc, r, o
    ev = {f: np.concatenate(d[f]) for f in ('H', 'x', 'pos', 'lag', 'tid', 'B', 'step')}
    return ev, lab, cell, dict(seed=seed, target=target, checkpoint=str(ckpt))


def cmd_collect_rooms(a):
    out = _new(a.out)
    ev, lab, cell, meta = collect_rooms(a.checkpoint)
    rows, summ = rl4.estimate({k: ev[k] for k in ('H', 'x', 'pos', 'lag', 'tid', 'B')}, lab, cell, meta['seed'], None)
    hl = summ.get('half_lag_net_logit', np.nan)
    import csv
    ref = [r for r in csv.DictReader(open(a.summary)) if r['lag_def'] == 'amendment3_secondary'][0]
    meta |= dict(recomputed_half_life=hl, summary_half_life=float(ref['half_life']), summary_file=str(a.summary),
                 n_elig=int(len(ev['lag'])), summary_n_elig=int(ref['n_elig']),
                 identical=bool(abs(hl - float(ref['half_life'])) < 1e-9 and len(ev['lag']) == int(ref['n_elig'])))
    np.savez(out, H=ev['H'].astype(np.float32), x=ev['x'].astype(np.float32), state=ev['pos'][:, 0], lag=ev['lag'],
             tid=ev['tid'], B=ev['B'], step=ev['step'], label=lab, cell=cell, meta=json.dumps(meta))
    _done(out, meta)
    print(json.dumps(meta), flush=True)


# ---------------------------------------------------------------- planting
def load(npz):
    z = np.load(npz)
    d = {k: z[k] for k in z.files if k != 'meta'}
    return d, json.loads(str(z['meta']))


def whitening(H):
    """(mean, S^(1/2), S^+ , support basis) of the pooled state covariance."""
    Hc = H.astype(float) - H.mean(0)
    S = Hc.T @ Hc / (len(H) - 1)
    w, V = np.linalg.eigh(S)
    keep = w > 1e-8 * w.max()
    w, V = w[keep], V[:, keep]
    return H.mean(0), (V * np.sqrt(w)) @ V.T, (V / w) @ V.T, V


def pseudo_runs(d, rng):
    run = np.unique(d['tid'] * 1000 + (d['step'] - d['lag']), return_inverse=True)[1]
    return np.where(rng.random(run.max() + 1) < 0.5, 1.0, -1.0)[run]


def direction(V, sqrtS, rng):
    r = V @ (V.T @ rng.standard_normal(V.shape[0]))
    return sqrtS @ (r / np.linalg.norm(r))


def amplitude(rho, B):
    return norm.ppf(0.5 + np.asarray(rho) * (np.asarray(B) - 0.5))


def l4_profile(lag, rho4):
    lag = np.asarray(lag, float)
    if rho4 < 0:
        return np.full_like(lag, CAP)
    return np.minimum(rho4 * np.exp(-(lag - 4.0) / L4_TAU), CAP) if rho4 > 0 else np.zeros_like(lag)


def rooms_profile(lag, h):
    lag = np.asarray(lag, float)
    if h < 0:
        return np.full_like(lag, CAP)
    return np.minimum(2.0 ** (-lag / h), CAP) if h > 0 else np.zeros_like(lag)


def planted_score(d, y, v, rho, seed, mode='additive', amp=1.5, rng=None):
    """estimate on the planted states with per-step label and cell tables; rows, the summary and the states.
    additive: h + a(l) y v. reliability: h + amp y' v, y' = y with probability rho (2 B - 1), else a fair coin."""
    if mode == 'additive':
        Hp = (d['H'].astype(float) + (amplitude(rho, d['B']) * y)[:, None] * v[None, :]).astype(np.float32)
    else:
        p = np.clip(np.asarray(rho) * (2 * np.asarray(d['B']) - 1), 0, 1)
        coin = np.where(rng.random(len(y)) < 0.5, 1.0, -1.0)
        yp = np.where(rng.random(len(y)) < p, y, coin)
        Hp = (d['H'].astype(float) + (amp * yp)[:, None] * v[None, :]).astype(np.float32)
    n = len(Hp)
    lab = (y < 0).astype(int)
    cell = d['cell'][d['state']]
    ev = dict(H=Hp, x=d['x'], pos=np.stack([np.arange(n), np.zeros(n, int)], 1), lag=d['lag'], tid=d['tid'], B=d['B'])
    rows, summ = rl4.estimate(ev, lab, cell, seed, None)
    return rows, summ, Hp


def oracle_rho(Hp, mu, Sp, v, y, lag, B, lo, hi):
    sel = (lag >= lo) & (lag <= hi)
    if not sel.any():
        return np.nan
    z = (Hp[sel].astype(float) - mu) @ (Sp @ v)
    acc = float(np.mean(np.sign(z) == y[sel]))
    Bm = float(B[sel].mean())
    return (acc - 0.5) / (Bm - 0.5)


def cmd_levels(a):
    out = _new(a.out)
    with open(out, 'x', buffering=1) as fh:
        for f in a.nets:
            d, meta = load(f)
            mu, sqrtS, Sp, V = whitening(d['H'])
            for lev in a.levels:
                for k in range(a.draws):
                    rng = np.random.default_rng([KEY, _key(meta['tag']), meta['seed'], meta['step'], int(round(lev * 1000)) + 10_000, k])
                    y, v = pseudo_runs(d, rng), direction(V, sqrtS, rng)
                    t0 = time.time()
                    rows, _, Hp = planted_score(d, y, v, l4_profile(d['lag'], lev), meta['seed'], a.mode, a.amp, rng)
                    r4 = next(r for r in rows if r['lo'] == 4 and r['hi'] == 4)
                    fh.write(json.dumps(dict(mode=a.mode, amp=a.amp, world=meta['tag'], seed=meta['seed'], step=meta['step'], level=lev, draw=k,
                                             rho4=float(rl4.rho_at_lag(rows, rl4.LAG4, 'rho_net_logit')), n4=int(r4['n_scored']),
                                             F4=r4.get('F'), oracle4=oracle_rho(Hp, mu, Sp, v, y, d['lag'], d['B'], 4, 4),
                                             control_rho4=meta['score_rho4'],
                                             curve={f"{r['lo']}-{r['hi']}": [int(r['n_scored']), r.get('rho_net_logit')]
                                                    for r in rows if r['n_scored']},
                                             sec=round(time.time() - t0, 2))) + '\n')
            del d
    _done(out)


def cmd_split(a):
    out = _new(a.out)
    with open(out, 'x', buffering=1) as fh:
        for seed in a.seeds:
            nets = [load(Path(a.dir) / f'H_{a.world}_s{seed}_{st}.npz') for st in STEPS]
            W = [whitening(d['H']) for d, _ in nets]
            for k in range(a.draws):
                rng = np.random.default_rng([KEY, _key(a.world), seed, 7, int(a.post * 1000), a.kstar, k])
                y = pseudo_runs(nets[0][0], rng)
                r = rng.standard_normal(nets[0][0]['H'].shape[1])
                rho4s, ctl = [], []
                for c, ((d, meta), (mu, sqrtS, Sp, V)) in enumerate(zip(nets, W)):
                    if not np.array_equal(d['tid'], nets[0][0]['tid']):
                        raise SystemExit('checkpoints of one network hold different steps')
                    rr = V @ (V.T @ r)
                    v = sqrtS @ (rr / np.linalg.norm(rr))
                    lev = a.post if c >= a.kstar else 0.0
                    rows, _, _ = planted_score(d, y, v, l4_profile(d['lag'], lev), seed, a.mode, a.amp,
                                               np.random.default_rng([KEY, _key(a.world), seed, 8, int(a.post * 1000), k, c]))
                    rho4s.append(float(rl4.rho_at_lag(rows, rl4.LAG4, 'rho_net_logit')))
                    ctl.append(float(meta['score_rho4']))
                d4 = [p - q for p, q in zip(rho4s, ctl)]
                st = rl4.split_time(list(STEPS), d4)
                fh.write(json.dumps(dict(mode=a.mode, amp=a.amp, world=a.world, seed=seed, post=a.post, kstar=a.kstar, planted_step=STEPS[a.kstar], draw=k,
                                         rho4=rho4s, control_rho4=ctl, drho4=d4,
                                         split_time=None if not np.isfinite(st) else st)) + '\n')
            del nets, W
    _done(out)


def binned_truth(d, rho_step, mask_rows=None):
    """half_lag of the planted profile averaged per stage2 bin over the set's steps (bins with >= 50 steps)."""
    from project5_symmetry.analysis import stage2_retention as s2
    xs, ys = [], []
    for lo, hi in s2.BINS:
        sel = (d['lag'] >= lo) & (d['lag'] <= hi)
        if sel.sum() >= 50:
            xs.append(float(d['lag'][sel].mean())); ys.append(float(rho_step[sel].mean()))
    return s2.half_lag(xs, ys)


def cmd_rooms(a):
    from project5_symmetry.analysis import stage2_retention as s2
    out = _new(a.out)
    with open(out, 'x', buffering=1) as fh:
        for f in a.nets:
            d, meta = load(f)
            mu, sqrtS, Sp, V = whitening(d['H'])
            for h in a.half_lives:
                rho = rooms_profile(d['lag'], h)
                truth = binned_truth(d, rho)
                for k in range(a.draws):
                    rng = np.random.default_rng([KEY, 9, meta['seed'], int(round(h * 100)) + 10_000, k])
                    y, v = pseudo_runs(d, rng), direction(V, sqrtS, rng)
                    t0 = time.time()
                    rows, summ, Hp = planted_score(d, y, v, rho, meta['seed'], a.mode, a.amp, rng)
                    r = [x for x in rows if x['n_scored'] >= 50]
                    orc = [oracle_rho(Hp, mu, Sp, v, y, d['lag'], d['B'], x['lo'], x['hi']) for x in r]
                    fh.write(json.dumps(dict(mode=a.mode, amp=a.amp, world='rooms_translation', seed=meta['seed'], planted_half_life=h, draw=k,
                                             binned_planted_half_life=truth,
                                             half_life=summ.get('half_lag_net_logit', np.nan),
                                             oracle_half_life=s2.half_lag([x['lag_mean'] for x in r], orc),
                                             curve={f"{x['lo']}-{x['hi']}": [int(x['n_scored']), x.get('rho_net_logit'), o]
                                                    for x, o in zip(r, orc)},
                                             sec=round(time.time() - t0, 2)), default=float) + '\n')
            del d
    _done(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('collect-l4'); p.add_argument('--score-file', required=True); p.add_argument('--cache-dir', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('collect-rooms'); p.add_argument('--checkpoint', required=True); p.add_argument('--summary', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('levels'); p.add_argument('--nets', nargs='+', required=True)
    p.add_argument('--levels', type=float, nargs='+', required=True); p.add_argument('--draws', type=int, required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('split'); p.add_argument('--dir', required=True); p.add_argument('--world', required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True); p.add_argument('--post', type=float, required=True)
    p.add_argument('--kstar', type=int, default=4); p.add_argument('--draws', type=int, required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('rooms'); p.add_argument('--nets', nargs='+', required=True)
    p.add_argument('--half-lives', type=float, nargs='+', required=True); p.add_argument('--draws', type=int, required=True)
    p.add_argument('--out', required=True)
    for name in ('levels', 'split', 'rooms'):
        sub.choices[name].add_argument('--mode', default='additive', choices=['additive', 'reliability'])
        sub.choices[name].add_argument('--amp', type=float, default=1.5)
    a = ap.parse_args(argv)
    {'collect-l4': cmd_collect_l4, 'collect-rooms': cmd_collect_rooms, 'levels': cmd_levels, 'split': cmd_split,
     'rooms': cmd_rooms}[a.cmd](a)


if __name__ == '__main__':
    main()
