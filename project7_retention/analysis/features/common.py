#!/usr/bin/env python3
"""Shared pieces of workstream F (EXPERIMENT_LEDGER.md section 40): the network inventory, the held-out inputs of one
network, forward passes, channel identifiability and paired statistics.

Inputs of one network: the held-out paths of symmetry_part1.collect (bridge.paths, key (HELDOUT_STREAM,); the network's
own policy when it is not the random walk), encoded by bridge.encode at obs_seed HELDOUT_STREAM in batches of BATCH
paths. A column gain recorded in the config layout (loss arm E) multiplies the encoded columns, (sample + offset) x gain,
as in training; bridge.Column has no gain field, so the config is the source. Initial hidden states are drawn once per
batch (uniform in [0, hidden_init_sigma], torch generator seed HIDDEN_SEED + batch) and reused for every input condition,
so that two conditions differ in the inputs only. Dropout and hidden noise are off: the forward pass is
core._forward_main_trajectory on the undropped inputs with the default zero noise."""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = str(min(4, int(os.environ.get(_v, 4))))

import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RES = Path('~/symm/results/project7').expanduser()
OUT = RES / 'coverage_20261124' / 'F'
BATCH = 25
HIDDEN_SEED = 4040
NOISE_EPS = 1e-9            # a channel's reading is stochastic given the state when its noise share exceeds this
RESAMPLE_OFFSET = 1_000_003  # added to HELDOUT_STREAM for the second, independent noise draw


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def rss_mb():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 if sys.platform != 'darwin' else r / 1024 ** 2


def save_json(path, doc):
    """Write a result once: an existing file is never overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x') as f:
        json.dump(doc, f, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))


# ---------------------------------------------------------------- inventory
ARMS = {'Y3': 'orig', 'cohortA/Y3/Y3': 'orig', 'Y3_s30_31/Y3': 'orig', 'Y3_loss_arms_L/Y3': 'L', 'Y3_loss_arms_E/Y3': 'E'}


def inventory():
    """Every network of the sets section 40 names: dicts(exp, arm, tag, seed, dir), counted from the files. exp is the
    experiment id (cohort A, seeds 30 to 31 and the loss arms are folded into their experiment); a folder needs
    ckpt_0.pt and ckpt_final.pt. Two folders of one (exp, arm, tag, seed) raise."""
    rows, seen = [], {}
    for p in sorted(glob.glob(str(RES / 'gpu_mirror_*/runs/**/config.json'), recursive=True)):
        rd = Path(p).parent
        group = '/'.join(str(rd).split('/runs/')[1].split('/')[:-2])
        exp = group.split('/')[-1]
        if group.startswith(('T_', 'L4', 'DIAG')) or exp not in ('A1', 'A2', 'A4', 'G1', 'G4', 'M6', 'Y3', 'S2', 'N1', 'N3b', 'Y3b'):
            continue
        if group.split('/')[0] not in (exp, 'cohortA', 'Y3_s30_31', 'Y3_loss_arms_L', 'Y3_loss_arms_E', 'Y3b2'):
            continue
        c = json.loads(Path(p).read_text())
        if not ((rd / 'ckpt_0.pt').exists() and (rd / 'ckpt_final.pt').exists()):
            continue
        row = dict(exp='Y3b2' if exp == 'Y3b' else exp, arm=ARMS.get(group, 'orig'), tag=c['world'], seed=int(c['seed']), dir=str(rd))
        if row['tag'].endswith('_input'):
            row['arm'] = 'input'
        k = (row['exp'], row['arm'], row['tag'], row['seed'])
        if k in seen:
            raise SystemExit(f'two folders for {k}: {seen[k]} and {rd}')
        seen[k] = rd
        rows.append(row)
    return rows


def name_of(r, step):
    return f"{r['exp']}__{r['arm']}__{r['tag']}__s{r['seed']}__{step}"


def key_of(name):
    exp, arm, tag, s, step = name.split('__')
    return dict(exp=exp, arm=arm, tag=tag, seed=int(s[1:]), step=step)


# ---------------------------------------------------------------- one network's inputs
def world_of(cfg):
    from project7_retention.training import bridge
    return bridge.world_from_entry(dict(params=cfg['world_params'], spec_hash=cfg['spec_hash'], tag=cfg['world']))


def check_step0(rd):
    import torch
    ck = torch.load(Path(rd) / 'ckpt_0.pt', map_location='cpu', weights_only=False)
    s = ck.get('step')
    if s not in (0, None):
        raise SystemExit(f'{rd}: ckpt_0.pt holds step {s}')
    return s


def state_hash(core):
    h = hashlib.sha256()
    for k, v in sorted(core.state_dict().items()):
        h.update(k.encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()[:16]


class Inputs:
    """Held-out paths of one world and policy with the encoded inputs of every channel, per batch of BATCH paths."""

    def __init__(self, cfg, world, n_paths, T):
        from project7_retention.training import bridge
        self.bridge, self.cfg, self.w, self.n, self.T = bridge, cfg, world, n_paths, T
        self.lay = bridge.layout(world)
        key = [(c['name'], c['kind'], c['width'], c['offset']) for c in cfg['layout']['obs']]
        if key != [(c.name, c.kind, c.width, c.offset) for c in self.lay.obs]:
            raise SystemExit('rebuilt layout differs from the config')
        pol = cfg.get('policy', 'random_walk')
        if pol == 'random_walk':
            self.st, self.ac = bridge.paths(world, n_paths, T, (bridge.HELDOUT_STREAM,))
        else:
            from project7_retention import rodent
            self.st, self.ac = rodent.policy_paths(world, n_paths, T, (bridge.HELDOUT_STREAM,), policy=pol)
        self.read = T - cfg['k']                      # hidden states are read at steps 0 .. read - 1, as collect
        self.gain = {c['name']: float(c.get('gain') or 1.0) for c in cfg['layout']['obs']}
        self.predicted = {c['name']: bool(c['predicted']) for c in cfg['layout']['obs']}
        self.slices, j = {}, 0
        for c in self.lay.obs:
            self.slices[c.name] = slice(j, j + c.width)
            j += c.width
        self.obs_dim = j
        self.act_slices, j = {}, 0
        for c in self.lay.act:
            self.act_slices[c.name] = slice(j, j + c.width)
            j += c.width

    def batches(self):
        for lo in range(0, self.n, BATCH):
            yield lo, lo // BATCH

    def encode(self, lo, b, seed=None):
        """(obs (m, T + 1, D) float32, act (m, T, A)) of the batch; seed: another noise stream for the observations."""
        br = self.bridge
        st, ac = self.st[lo:lo + BATCH], self.ac[lo:lo + BATCH]
        e = br.encode(self.w, self.lay, st, ac, br.HELDOUT_STREAM if seed is None else seed, b, None)
        parts = []
        if e['u8'] is not None:
            parts.append(e['u8'].astype(np.float32) * np.float32(1 / 255))
        if e['extra'] is not None:
            parts.append(e['extra'])
        x = np.concatenate(parts, -1)
        for k, s in self.slices.items():
            if self.gain[k] != 1.0:
                x[..., s] *= np.float32(self.gain[k])
        return x, e['act']

    def residual(self, name, x, st):
        """Reading of channel `name` in the encoded input x minus its expectation given the state: (m, T + 1, w)."""
        col = next(c for c in self.lay.obs if c.name == name)
        ch = self.w.channels[name]
        mean = ch.P if col.kind == 'onehot' else ch.mean() + col.offset
        return x[..., self.slices[name]] - (mean[st] * self.gain[name]).astype(np.float32)

    def identifiability(self):
        """Per observation channel: noise share E[Var(reading | state)] / Var(reading) on the held-out states, and whether
        a drive beyond the state can be identified. Action channels are listed as not identifiable."""
        out = {}
        occ = np.bincount(self.st.ravel(), minlength=self.w.N) / self.st.size
        for c in self.lay.obs:
            ch = self.w.channels[c.name]
            if c.kind == 'onehot':
                P = ch.P
                m = occ @ P
                noise = float((occ[:, None] * P * (1 - P)).sum())
                total = float((m * (1 - m)).sum())
            else:
                M = ch.mean()
                noise = float(ch.sigma ** 2 * M.shape[1])
                m = occ @ M
                total = float((occ[:, None] * (M - m) ** 2).sum()) + noise
            share = noise / total if total > 0 else 0.0
            ok = share > NOISE_EPS
            out[c.name] = dict(noise_share=share, identifiable=bool(ok), predicted=self.predicted[c.name], width=c.width,
                               reason='' if ok else 'the reading is a function of the state')
        for c in self.lay.act:
            out[c.name] = dict(noise_share=None, identifiable=False, predicted=False, width=c.width,
                               reason='action channel: it moves the state, or is constant or a function of it')
        return out


def load(rd, step):
    from project7_retention.analysis.symmetry_part1 import load_network
    core, cfg = load_network(Path(rd), step)
    return core, cfg


def h0_of(core, m, b):
    import torch
    g = torch.Generator().manual_seed(HIDDEN_SEED + b)
    return torch.rand(m, core.rnn.cell.hidden_size, generator=g) * float(core.rnn.hidden_init_sigma)


def forward(core, x, act, b):
    """Hidden states (m, T, H) float32 of one batch."""
    import torch
    with torch.no_grad():
        return core._forward_main_trajectory(torch.from_numpy(x), torch.from_numpy(act), state=h0_of(core, len(x), b))


# ---------------------------------------------------------------- statistics over networks
def t_interval(v, level=0.95):
    from scipy import stats
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, sd=np.nan)
    if n == 1:
        return dict(n=1, mean=float(v[0]), lo=np.nan, hi=np.nan, sd=np.nan)
    sd = float(v.std(ddof=1))
    h = float(stats.t.ppf(0.5 + level / 2, n - 1)) * sd / np.sqrt(n)
    return dict(n=n, mean=float(v.mean()), lo=float(v.mean() - h), hi=float(v.mean() + h), sd=sd)


def paired_test(d, power=0.8, alpha=0.05):
    """Paired differences d: t-interval, two-sided t p, exact sign-flip p, positive count, and the minimum detectable
    mean difference at the given power from the observed sd (noncentral t, n = len(d))."""
    from itertools import product
    from scipy import stats
    from scipy.optimize import brentq
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    out = t_interval(d)
    n = len(d)
    if n < 2 or out['sd'] == 0:
        return out | dict(p_t=np.nan, p_flip=np.nan, n_pos=int((d > 0).sum()), mde=np.nan)
    p = float(stats.ttest_1samp(d, 0.0).pvalue)
    if n <= 14:
        signs = np.array(list(product((-1, 1), repeat=n)))
        pf = float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12))
    else:
        pf = np.nan
    tc = stats.t.ppf(1 - alpha / 2, n - 1)
    # power of the two-sided t test at noncentrality nc, by quadrature over the chi distribution of the sample sd
    q = (np.arange(4000) + 0.5) / 4000
    s = np.sqrt(stats.chi2.ppf(q, n - 1) / (n - 1))
    f = lambda nc: float(np.mean(stats.norm.sf(tc * s - nc) + stats.norm.cdf(-tc * s - nc))) - power  # noqa: E731
    nc = brentq(f, 0.01, 60)
    return out | dict(p_t=p, p_flip=pf, n_pos=int((d > 0).sum()), mde=float(nc * out['sd'] / np.sqrt(n)))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, m, run = np.empty(len(p)), len(p), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj
