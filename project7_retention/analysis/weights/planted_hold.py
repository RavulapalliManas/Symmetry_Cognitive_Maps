#!/usr/bin/env python3
"""Planted holds of known length for calibrating latch.py's all-steps F (registered: latch/review/
review_checks_registration.json, 2026-11-22T12:26:27Z, before this code was written).

OracleCore: a network-shaped exact Bayes filter of a world, usable wherever latch.stage_network uses a trained core.
  hidden h = [belief over the N states, last speed bit] (hidden_size N + 1); a flag value -1 in the last slot marks the
  initial state (no predict step).
  step(x, h): x = [obs (layout obs columns), act (speed bit, hd block)] exactly as bridge.encode gives them.
    predict with the stored speed bit (the oracle's _predict: sum_a T_a^T (b pi(., a) C_speed[a, bit]), normalised; skipped
    after the initial flag), times the likelihood of the encoded view (exact match with the view table), the one-hot
    channels (P @ x) and the heading (P_hd @ x_hd; obs part all zero = no observation, as in the network's rollouts),
    normalised (the heading block is matched to a row of the layout's hd_table, then P_hd of that category; Y3 worlds have
    one category, so the heading likelihood is constant); then the planted class leak b <- (1 - eps) b + eps G b, G the uniform average inside each alias group
    with two or more classes of the latent; then store this step's speed bit.
  readout(h) = b @ O (latch.predicted_O): the expected observation of the current state.
At eps = 0 the class posterior equals oracle.run's (stage validate). The leak erases class contrast at rate eps per step:
hold half-life T = ln 0.5 / ln(1 - eps).

usage: planted_hold.py validate --out DIR --tag y3_wall_n1_r1     (writes DIR/planted_validate.json)
Peak memory: the view likelihood is a (rows, N) distance by norms (rows <= a few thousand: 30 MB; an earlier version built
rows x N x 147 and was killed at the 1,900 MB cap in the calibration runs); dense transitions A x (N + 1)^2 x 8 B (N = 1,296: 54 MB), the alias-group averaging matrix N^2 x 8 B (13 MB),
one chunk of 40 paths x 200 x (N + 1) x 8 B (83 MB); oracle.run on 40 paths. Bound 0.8 GB.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def eps_of_half_life(T):
    """eps with (1 - eps)^T = 0.5; T = 0 -> eps = 1 (no hold); T = inf -> eps = 0 (perfect hold)."""
    if T == 0:
        return 1.0
    if not np.isfinite(T):
        return 0.0
    return float(1 - 0.5 ** (1 / T))


class _Cell:
    def __init__(self, core):
        self.core = core
        self.hidden_size = core.N + 1

    def __call__(self, x, internal, state):
        h = self.core.update(x, state[0])
        return h, (h, 0)


class _RNN:
    def __init__(self, core):
        self.cell = _Cell(core)
        self.hidden_init_sigma = 0.0


class OracleCore:
    def __init__(self, world, lay, latent, eps):
        import torch
        from project7_retention.analysis.weights import latch as lt
        from project7_retention.policies import RandomWalk
        self.N, self.A, self.eps = world.N, world.A, float(eps)
        f64 = torch.float64
        self.T = torch.stack([torch.from_numpy(Ta.toarray()) for Ta in world.transition]).to(f64)      # (A, N, N)
        self.pi = torch.from_numpy(np.broadcast_to(RandomWalk().p[:world.A], (world.N, world.A)).copy()).to(f64)
        self.C = torch.from_numpy(np.asarray(world.action_channels['speed'].C, float))                 # (A, 2)
        self.obs_cols, off = [], 0
        for col in lay.obs:
            ch = world.channels[col.name]
            tab = (np.asarray(ch.mean(), float) + float(getattr(col, 'offset', 0.0)) if col.kind in ('u8', 'float')
                   else np.asarray(ch.P, float))                       # encoded value = mean + column offset
            self.obs_cols.append((col.kind, off, col.width, torch.from_numpy(tab)))
            off += col.width
        self.obs_dim = off
        act = [(c.name, c.kind, c.width) for c in lay.act]
        self.has_hd = [a[0] for a in act] == ['speed', 'hd']
        if not (self.has_hd and act[1][1] == 'hd_block') and [a[0] for a in act] != ['speed']:
            raise ValueError(f'layout act columns {act}: OracleCore expects a speed bit, then optionally an hd block')
        if self.has_hd:                                   # A3 worlds have no hd column: no heading likelihood
            self.hd_table = torch.from_numpy(np.asarray(lay.hd_table, float))          # (categories, block width)
            self.P_hd = torch.from_numpy(np.asarray(world.channels['hd'].P, float))      # (N, categories)
        L = world.latents[latent]
        label, base = L.label.astype(np.int64), L.base.astype(np.int64)
        multi = lt.multi_class(label, base)
        G = np.eye(world.N)
        for g in np.unique(base[multi]):
            m = np.flatnonzero(base == g)
            G[np.ix_(m, m)] = 1.0 / len(m)
        self.G = torch.from_numpy(G)
        self.start = torch.from_numpy(np.asarray(world.start, float))
        self.O = torch.from_numpy(lt.predicted_O(world, lay))
        self.rnn = _RNN(self)
        self.outlayer = lambda h: h[..., :self.N].to(f64) @ self.O
        self.k = 5

    def initial(self, B):
        import torch
        h = torch.zeros(B, self.N + 1, dtype=torch.float64)
        h[:, :self.N] = self.start
        h[:, self.N] = -1.0
        return h

    def update(self, x, h):
        import torch
        x, h = x.to(torch.float64), h.to(torch.float64)
        b, last = h[:, :self.N], h[:, self.N]
        pred = b * 0
        for a in range(self.A):
            la = torch.where(last >= 0, self.C[a, last.clamp_min(0).long()], torch.ones_like(last))
            pred = pred + (b * self.pi[:, a] * la[:, None]) @ self.T[a]
        pred = torch.where((last < 0)[:, None], b, pred / pred.sum(1, keepdim=True))
        xo, xa = x[:, :self.obs_dim], x[:, self.obs_dim:]
        Lk = torch.ones_like(b)
        seen = xo.abs().sum(1) > 0
        for kind, off, w, tab in self.obs_cols:
            xc = xo[:, off:off + w]
            if kind in ('u8', 'float'):           # squared distance by norms (no rows x N x width temporary: the first
                d2 = (tab * tab).sum(1)[None] - 2 * xc @ tab.T + (xc * xc).sum(1)[:, None]   # version used 3 GB)
                lk = (d2 < 1e-8).to(b.dtype)
            else:
                lk = xc @ tab.T
            Lk = Lk * torch.where(seen[:, None], lk, torch.ones_like(lk))
        if self.has_hd:
            cat = (((xa[:, 1:, None] - self.hd_table.T[None]) ** 2).sum(1) < 1e-8).to(b.dtype)   # encoded block -> category
            Lk = Lk * (cat @ self.P_hd.T)
        nb = pred * Lk
        nb = nb / nb.sum(1, keepdim=True)
        if self.eps:
            nb = (1 - self.eps) * nb + self.eps * (nb @ self.G.T)
        return torch.cat([nb, xa[:, :1]], 1)

    def _forward_main_trajectory(self, obs, act, noise_main=None, state=None):
        import torch
        B, T = act.shape[0], act.shape[1]
        h, out = self.initial(B), []
        for t in range(T):
            h = self.update(torch.cat([obs[:, t], act[:, t]], 1), h)
            out.append(h)
        return torch.stack(out, 1)

    def _rollout_from_anchors(self, H, act, anchor_idx, noise_roll=None):
        import torch
        out = []
        for i in range(H.shape[0]):
            h = H[i, anchor_idx]
            per = [self.outlayer(h)]
            for j in range(1, self.k + 1):
                a_ = act[i, anchor_idx + j]
                h = self.update(torch.cat([torch.zeros(len(h), self.obs_dim, dtype=torch.float64), a_.to(torch.float64)], 1), h)
                per.append(self.outlayer(h))
            out.append(torch.stack(per, 0))
        return torch.stack(out, 0)


def stage_validate(a):
    import torch
    from project7_retention.analysis.weights import latch as lt
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    out = Path(a.out)
    f = out / ('planted_validate.json' if a.tag == 'y3_wall_n1_r1' and not a.per_world else f'planted_validate_{a.tag}.json')
    if f.exists():
        raise FileExistsError(f)
    tw, w, latent, lay, exp = lt.world_of(a.tag)
    core = OracleCore(w, lay, latent, 0.0)
    st, obs, xo, xa = lt.inputs(w, lay, 1400, 40)
    S = st[:, :lt.T1].astype(np.int64)
    res = oracle.run(w, RandomWalk().p[:w.A], S, obs, latents=[latent], ks=(1,))[latent]
    with torch.no_grad():
        H = core._forward_main_trajectory(torch.from_numpy(xo), torch.from_numpy(xa))
    Y = np.eye(w.latents[latent].K)[w.latents[latent].label]
    post = H[..., :w.N].numpy() @ Y
    md = float(np.abs(post - res['post'][:, :lt.T1]).max())
    doc = dict(tag=a.tag, max_abs_posterior_difference=md, passed=bool(md <= 1e-6), n_paths=40,
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               script_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())
    with open(f, 'x') as fh:
        json.dump(doc, fh, indent=1)
    print(json.dumps(doc), flush=True)
    raise SystemExit(0 if doc['passed'] else 1)


CONDITIONS = {'Tinf': np.inf, 'T3': 3.0, 'T10': 10.0, 'T30': 30.0, 'T0': 0.0}


def stage_bars(a):
    """The registered bars on the planted runs (latch_planted.py network --planted-T, parts_all/<tag>_s9000_c<name>.json)."""
    from project7_retention.analysis.weights import latch as lt
    out = Path(a.out)
    f = out / 'calibration_bars.json'
    if f.exists():
        raise FileExistsError(f)
    rows, ok_all = [], True
    for nm, T in CONDITIONS.items():
        p = json.loads((out / 'parts_all' / f'{a.tag}_s9000_c{nm}.json').read_text())
        Fv = np.array([c[1] for c in p['F_curve']])
        r = dict(condition=nm, T=T, F_first=lt._fl(p['F_first']), F_T_rel=lt._fl(p['F_T_rel']), F_T_abs=lt._fl(p['F_T_abs']),
                 F_curve=p['F_curve'], match_rate=p['match_rate'])
        if np.isinf(T):
            r['bar'] = 'median F in [0.8, 1.25] and T_abs censored'
            r['median_F'] = float(np.median(Fv)) if len(Fv) else np.nan
            r['passed'] = bool(len(Fv) and 0.8 <= r['median_F'] <= 1.25 and np.isinf(r['F_T_abs']))
        elif T == 0:
            r['bar'] = '|F| <= 0.05 in every reported bin and no half-life (first bin < 0.5)'
            r['max_abs_F'] = float(np.abs(Fv).max()) if len(Fv) else np.nan
            r['passed'] = bool(len(Fv) and r['max_abs_F'] <= 0.05)
        else:
            r['bar'] = 'T_rel(F) within 15% of 1 + T'
            r['known_T_rel'] = 1 + T
            r['err_T_rel'] = abs(r['F_T_rel'] / (1 + T) - 1) if np.isfinite(r['F_T_rel']) else np.inf
            r['err_T_abs_vs_T'] = abs(r['F_T_abs'] / T - 1) if np.isfinite(r['F_T_abs']) else np.inf
            r['passed'] = bool(r['err_T_rel'] <= 0.15)
        ok_all &= r['passed']
        rows.append(r)
    doc = dict(registration=str(out.parent / 'review_checks_registration.json'), tag=a.tag, passed=bool(ok_all), rows=rows,
               script_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())
    with open(f, 'x') as fh:
        json.dump(doc, fh, indent=1, default=lambda x: 'inf' if x == np.inf else str(x))
    for r in rows:
        print({k: v for k, v in r.items() if k != 'F_curve'}, flush=True)
    print('ALL BARS PASSED' if ok_all else 'A BAR FAILED', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=('validate', 'bars'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', default='y3_wall_n1_r1')
    ap.add_argument('--per-world', action='store_true', help='validate: name the output planted_validate_<tag>.json')
    a = ap.parse_args(argv)
    dict(validate=stage_validate, bars=stage_bars)[a.stage](a)


if __name__ == '__main__':
    main()
