"""Online batches sampled on the training device: paths, observations and noise drawn in torch from
the worlds' exact tables, batched over networks and paths, with no CPU worker pool in the loop.

    src = GpuSource(worlds, nets, B, T, device)          # build after the device is chosen
    obs, act, label = src.get(b, device)                  # training step b, as sampler.OnlineSource

Interface. The constructor takes the arguments of sampler.OnlineSource that it supports (worlds, nets,
B, T, report, schedules, labels, policies) and get(b, device) returns the same tensors:
obs (S, B, T + 1, obs_dim) float32, act (S, B, T, act_dim) float32, label (S, B, T) int64; after get,
last_cues, last_replayed (zeros) and last_jumps (zeros) per network. close() stops the CPU path pool
(rodent policies only).

What equals the CPU sampler (bridge.online_batch), and how.
  Equal in distribution (tests/project7_retention/test_gpu_sampler.py, chi-square against the exact
  tables at n >= 10^6 steps): the start state, the action given the state, the next state given the
  state and action, the state marginal at each step, and every observation column given the state
  (Gaussian columns: mean, variance, independence).
  Equal value for value, given the same states and actions: every noise-free column (the u8 view
  decoded as u8.float() * (1 / 255), the float columns with their offset, one-hots and head-direction
  blocks of noise-free channels), the report labels and the cue counts.
  Not equal: the random numbers. A GPU batch is not the CPU batch of the same (seed, b).

Paths. One global state space: world w's states are offset[w] + s. Per action a, the next-state table
(A, N_total, K) holds each row's K = max out-degree successors; a stochastic row picks successor k
with k = #{cumulative probability thresholds below u}, u uniform in [0, 1) (inverse CDF, float64).
Policies: 'random_walk' (the paper's walk, policies.RandomWalk(7)), dict(name='turning_bias', bias)
and dict(name='shuttle', eps) (symmetry_worlds.TurningBias, Shuttle) are Markov tables and run on
the device. Any other policy name (rodent.VARIANTS) draws its paths on the CPU with the CPU sampler's
keys (rodent.policy_paths(world, B, T, (ONLINE_STREAM, seed, b), policy)), so those paths equal the
CPU sampler's bit for bit; their observations are still drawn on the device. `cpu_paths=True` draws
every network's paths that way (used by the tests to compare encodings value for value).

Random numbers. One torch.Generator per network and draw, seeded from (stream, network seed, index)
through numpy's SeedSequence: path draws per chunk of `chunk` updates, observation noise per update
and channel. Networks with the same seed draw the same uniforms, so networks that differ only in
report weight, or sit on worlds with equal tables, see the same paths (the common random numbers of
bridge.online_batch). A batch is a function of (seed, b, chunk), so a resumed run draws the same
batches as an uninterrupted one at the same chunk size.

Not supported (raise ValueError; use sampler.OnlineSource): a fixed-data store, compressed replay,
worlds of one ensemble whose action columns differ in kind or width at the same position.

Integration (the trainer owns train.py and launch.py; nothing here edits them). In train.py, add
`--sampler {cpu,gpu}` (default cpu: every existing run and config hash unchanged) and `--chunk`
(default 16). With --sampler gpu and --source online, build the source after `device` and
_enable_tf32, in place of OnlineSource:
    src = GpuSource(worlds, nets, B, PT, device, schedules=schedules, labels=labels,
                    policies=policies, chunk=a.chunk, workers=a.workers)
and record sampler='gpu' and chunk in the config only when the sampler is gpu. Keep OnlineSource for
--source fixed and for replay (GpuSource raises on both). launch.settings must accept a policy dict
(shuttle, turning bias) when the sampler is gpu. Before use: tests/project7_retention/
test_gpu_sampler.py (on CPU, then with GPU_SAMPLER_TEST_DEVICE=cuda on a pool GPU), test_packing.py
and test_training_bridge.py must pass.

Memory (device). Tables: the u8 views N_total x 147 bytes plus float tables N_total x D x 4 bytes and
the transition tables A x N_total x K x 12 bytes (lagged L = 32: 22,340 states, under 20 MB). Per
chunk: S x chunk x B x (T + 1) states (int64) and actions plus the uniforms (float64): at S = 32,
chunk 16, B = 8, T = 200: 823,296 path steps x 32 bytes = 26 MB. Per batch: the outputs,
S x B x (T + 1) x (obs_dim + act_dim) x 4 bytes (S = 32: 31 MB).
"""
from __future__ import annotations

import multiprocessing as mp
import zlib

import numpy as np
import torch

from project7_retention.pomdp.channels import ActionCategorical, CategoricalChannel, TableChannel
from project7_retention.training import bridge
from project7_retention.training.sampler import hd_sigma_at

PATH_STREAM = 0x6A75                   # first entry of the seed key of a chunk's path draws
OBS_STREAM = 0x6A76                    # first entry of the seed key of one update's observation noise
MARKOV = ('random_walk', 'turning_bias', 'shuttle')


# ---------------------------------------------------------------- policies
def policy_name(policy) -> str:
    return policy if isinstance(policy, str) else dict(policy)['name']


def policy_probs(world, policy) -> np.ndarray | None:
    """(N, A) action probabilities of a Markov policy on `world`, or None for a policy without a
    table (a rodent variant: CPU paths). The paper's walk draws from 7 MiniGrid actions; actions
    beyond the world's own must have probability 0."""
    name = policy_name(policy)
    if name == 'random_walk':
        from project7_retention.policies import RandomWalk
        p = RandomWalk().p
    elif name == 'turning_bias':
        from project7_retention.pomdp.symmetry_worlds import TurningBias
        p = TurningBias(float(dict(policy)['bias'])).p
    elif name == 'shuttle':
        from project7_retention.pomdp.symmetry_worlds import Shuttle
        p = Shuttle(world, float(dict(policy).get('eps', 0.05))).P
    else:
        return None
    p = np.asarray(p, np.float64)
    if p.ndim == 1:
        p = np.broadcast_to(p, (world.N, len(p)))
    if p.shape[1] > world.A:
        if p[:, world.A:].max() > 0:
            raise ValueError(f'{world.name}: policy {name} gives probability to actions the world lacks')
        p = p[:, :world.A]
    return np.ascontiguousarray(p)


def _thresholds(P: np.ndarray) -> np.ndarray:
    """Inverse-CDF thresholds of the rows of P (n, M): the first M - 1 cumulative sums, with every
    threshold that rounds to 1 set to 2 (never exceeded by u < 1). Symbol = #{thresholds < u}."""
    P = np.asarray(P, np.float64)
    if P.shape[-1] == 1:
        return np.zeros(P.shape[:-1] + (0,))
    c = np.cumsum(P, axis=-1)[..., :-1]
    return np.where(c >= 1.0 - 1e-12, 2.0, c)


def _seed(*key) -> int:
    return int(np.random.SeedSequence([int(k) & 0xFFFFFFFF for k in key]).generate_state(1, np.uint64)[0] >> 1)


def _onehot_free(T: np.ndarray) -> bool:
    return bool(np.all((T == 0) | (T == 1)))


# ---------------------------------------------------------------- CPU paths (rodent)
_PW: dict = {}


def _init_paths(state):
    import os
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'
    _PW.clear()
    _PW.update(state)


def _cpu_paths(tag, seed, b):
    """The CPU sampler's paths of (tag, seed, b): bridge.online_batch without the encoding."""
    from project7_retention import rodent
    w, pol = _PW['worlds'][tag], _PW['policies'].get(tag, 'random_walk')
    key = (bridge.ONLINE_STREAM, int(seed), int(b))
    if pol == 'random_walk':
        return bridge.paths(w, _PW['B'], _PW['T'], key)
    if not isinstance(pol, str):
        raise ValueError(f'{tag}: policy {pol} has no CPU path sampler in bridge; use the device paths')
    return rodent.policy_paths(w, _PW['B'], _PW['T'], key, pol)


# ---------------------------------------------------------------- the ensemble's tables
class DeviceTables:
    """The worlds of one ensemble as device tables over one global state space (module docstring)."""

    def __init__(self, worlds: dict, tags: list, device, report='room', labels: dict | None = None):
        self.device = dev = torch.device(device)
        self.tags = list(tags)
        ws = [worlds[t] for t in self.tags]
        lays = [bridge.layout(w) for w in ws]
        if len({bridge.graph_key(l) for l in lays}) != 1:
            raise ValueError('every world of one ensemble needs the same input widths and loss mask (layout)')
        acts = {tuple((c.kind, c.width) for c in l.act) for l in lays}
        if len(acts) != 1:
            raise ValueError(f'action columns differ across the worlds ({acts}); use sampler.OnlineSource')
        self.lay = lays[0]
        Ns = [w.N for w in ws]
        self.offset = np.concatenate([[0], np.cumsum(Ns)[:-1]]).astype(np.int64)
        self.Ntot, self.A = int(sum(Ns)), max(w.A for w in ws)
        f64, f32, i64 = torch.float64, torch.float32, torch.int64

        # start: segment w of the global CDF is w + cdf_w, so searchsorted(cdf, w + u) is the state
        cdf = []
        for i, w in enumerate(ws):
            c = np.cumsum(w.start)
            c[-1] = 1.0
            cdf.append(i + c)
        self.start_cdf = torch.tensor(np.concatenate(cdf), dtype=f64, device=dev)

        # transitions: (A, Ntot, K) successors and (A, Ntot, K - 1) thresholds
        K = max(int(np.diff(T.indptr).max()) for w in ws for T in w.transition)
        nxt = np.tile(np.arange(self.Ntot, dtype=np.int64)[None, :, None], (self.A, 1, K))
        thr = np.full((self.A, self.Ntot, max(K - 1, 0)), 2.0)
        for w, o in zip(ws, self.offset):
            for a, T in enumerate(w.transition):
                T = T.tocsr()
                for s in range(w.N):
                    lo, hi = T.indptr[s], T.indptr[s + 1]
                    m = hi - lo
                    nxt[a, o + s, :m] = o + T.indices[lo:hi]
                    nxt[a, o + s, m:] = o + T.indices[hi - 1]
                    if m > 1:
                        thr[a, o + s, :m - 1] = _thresholds(T.data[lo:hi])
        self.K, self.det = K, K == 1
        self.nxt = torch.tensor(nxt.reshape(-1), dtype=i64, device=dev)          # index (a * Ntot + s) * K + k
        self.tr_thr = torch.tensor(thr.reshape(self.A * self.Ntot, -1), dtype=f64, device=dev)

        # observation columns, in layout order
        self.obs_cols = []
        for j, col in enumerate(self.lay.obs):
            chans = [w.channels[l.obs[j].name] for w, l in zip(ws, lays)]
            if col.kind == 'u8':
                tab = np.concatenate([bridge._u8_table(w) for w in ws])
                self.obs_cols.append(dict(kind='u8', tab=torch.tensor(tab, dtype=torch.uint8, device=dev)))
            elif col.kind == 'float':
                self.obs_cols.append(self._float_col(chans, [l.obs[j].offset for l in lays], ws))
            elif col.kind == 'onehot':
                self.obs_cols.append(self._cat_col(chans, col.width, [l.obs[j].name for l in lays]))
            else:
                raise TypeError(f'no device rule for obs column kind {col.kind}')

        # action columns
        self.act_cols = []
        for j, col in enumerate(self.lay.act):
            names = [l.act[j].name for l in lays]
            if col.kind == 'bit' or (col.kind == 'onehot' and names[0] != 'hd'):
                C = np.zeros((len(ws), self.A, col.width if col.kind == 'onehot' else 2))
                for i, (w, nm) in enumerate(zip(ws, names)):
                    ch = w.action_channels[nm]
                    if not isinstance(ch, ActionCategorical):
                        raise TypeError(f'{nm}: no device rule for {type(ch).__name__}')
                    C[i, :ch.C.shape[0]] = ch.C
                    C[i, ch.C.shape[0]:, 0] = 1.0                    # actions the world lacks: never taken
                self.act_cols.append(dict(kind=col.kind, width=col.width, names=names,
                                          free=_onehot_free(C),
                                          sym=torch.tensor(C.argmax(-1), dtype=i64, device=dev),
                                          thr=torch.tensor(_thresholds(C), dtype=f64, device=dev)))
            elif col.kind == 'hd_block':
                chans = [w.channels['hd'] for w in ws]
                c = self._cat_col(chans, None, ['hd'] * len(ws))
                M = max(l.hd_table.shape[0] for l in lays)
                tab = np.zeros((len(ws), M, 4), np.float32)
                for i, l in enumerate(lays):
                    tab[i, :l.hd_table.shape[0]] = l.hd_table
                c.update(kind='hd_block', block=torch.tensor(tab, device=dev))
                self.act_cols.append(c)
            elif col.kind == 'float':                                # harmonic head direction
                chans = [w.channels['hd'] for w in ws]
                c = self._float_col(chans, [0.0] * len(ws), ws)
                c['hd'] = True
                self.act_cols.append(c)
            else:
                raise TypeError(f'no device rule for act column kind {col.kind}')

        lab = [np.asarray(labels[t] if labels and t in labels else bridge.label_of(w, report), np.int64)
               for t, w in zip(self.tags, ws)]
        self.label = torch.tensor(np.concatenate(lab), dtype=i64, device=dev)
        cue = [np.zeros(w.N, bool) if bridge.timer_of(w) is None else bridge.timer_of(w) == 0 for w in ws]
        self.cue = torch.tensor(np.concatenate(cue), dtype=torch.int64, device=dev)

    def _float_col(self, chans, offsets, ws):
        for ch in chans:
            if not isinstance(ch, TableChannel):
                raise TypeError(f'{ch.name}: no device rule for {type(ch).__name__}')
        mean = np.concatenate([(np.asarray(ch.mean(), np.float64) + off).astype(np.float32)
                               for ch, off in zip(chans, offsets)])
        sig = np.concatenate([np.full(w.N, ch.sigma, np.float32) for ch, w in zip(chans, ws)])
        return dict(kind='float', mean=torch.tensor(mean, device=self.device),
                    sigma=torch.tensor(sig, device=self.device), noisy=bool(sig.max() > 0),
                    world_sigma=[float(ch.sigma) for ch in chans])

    def _cat_col(self, chans, width, names):
        for ch in chans:
            if not isinstance(ch, CategoricalChannel):
                raise TypeError(f'{ch.name}: no device rule for {type(ch).__name__}')
        P = np.concatenate([ch.P for ch in chans])
        return dict(kind='onehot', width=width, names=names, free=_onehot_free(P),
                    sym=torch.tensor(P.argmax(1), dtype=torch.int64, device=self.device),
                    thr=torch.tensor(_thresholds(P), dtype=torch.float64, device=self.device))

    # ------------------------------------------------------------ encoding
    @staticmethod
    def _cat_draw(thr, rows, u):
        if thr.shape[-1] == 0:
            return torch.zeros_like(rows)
        return (u.unsqueeze(-1) > thr[rows]).sum(-1)

    def encode(self, states, actions, wid, gens, hd_sigma=None):
        """Trainer tensors for global states (S, B, T + 1) and actions (S, B, T) on the device.
        wid (S,) world index of each network; gens(name) -> one torch.Generator per network (the
        noise of channel `name`); hd_sigma (S,) or None: the harmonic head-direction noise per
        network (staged schedule), else each world's own."""
        S, B, T1 = states.shape
        T = T1 - 1
        dev = self.device
        obs = []
        for c, col in zip(self.obs_cols, self.lay.obs):
            if c['kind'] == 'u8':
                obs.append(c['tab'][states].float().mul_(bridge.DECODE))
            elif c['kind'] == 'float':
                x = c['mean'][states]
                if c['noisy']:
                    z = torch.stack([torch.randn((B, T1, x.shape[-1]), generator=g, device=dev)
                                     for g in gens(col.name)])
                    x = x + c['sigma'][states].unsqueeze(-1) * z
                obs.append(x)
            else:
                if c['free']:
                    sym = c['sym'][states]
                else:
                    u = torch.stack([torch.rand((B, T1), generator=g, device=dev, dtype=torch.float64)
                                     for g in gens(col.name)])
                    sym = self._cat_draw(c['thr'], states, u)
                obs.append(torch.nn.functional.one_hot(sym, col.width).float())
        act = []
        st = states[:, :, :T]
        for c, col in zip(self.act_cols, self.lay.act):
            if col.kind in ('bit', 'onehot'):
                rows = wid.view(S, 1, 1) * self.A + actions
                if c['free']:
                    sym = c['sym'].view(-1)[rows]
                else:
                    u = torch.stack([torch.rand((B, T), generator=g, device=dev, dtype=torch.float64)
                                     for g in gens(col.name)])
                    sym = self._cat_draw(c['thr'].view(-1, c['thr'].shape[-1]), rows, u)
                act.append(sym.unsqueeze(-1).float() if col.kind == 'bit'
                           else torch.nn.functional.one_hot(sym, col.width).float())
            elif col.kind == 'hd_block':
                if c['free']:
                    sym = c['sym'][st]
                else:
                    u = torch.stack([torch.rand((B, T), generator=g, device=dev, dtype=torch.float64)
                                     for g in gens('hd')])
                    sym = self._cat_draw(c['thr'], st, u)
                act.append(c['block'][wid.view(S, 1, 1), sym])
            else:                                                    # harmonic head direction
                x = c['mean'][st]
                sig = c['sigma'][st] if hd_sigma is None else hd_sigma.view(S, 1, 1).expand(S, B, T)
                if c['noisy'] or hd_sigma is not None:
                    z = torch.stack([torch.randn((B, T, x.shape[-1]), generator=g, device=dev)
                                     for g in gens('hd')])
                    x = x + sig.unsqueeze(-1) * z
                act.append(x)
        obs = obs[0] if len(obs) == 1 else torch.cat(obs, -1)
        act = act[0] if len(act) == 1 else torch.cat(act, -1)
        return obs, act, self.label[st]


# ---------------------------------------------------------------- the source
class GpuSource:
    def __init__(self, worlds: dict, nets: list, B: int, T: int, device='cuda', report: str | None = 'room',
                 schedules: dict | None = None, labels: dict | None = None, policies: dict | None = None,
                 chunk: int = 16, workers: int = 4, cpu_paths: bool = False, store=None, replay=None):
        if store is not None:
            raise ValueError('GpuSource: a fixed-data store is not supported; use sampler.OnlineSource')
        if replay:
            raise ValueError('GpuSource: compressed replay is not supported; use sampler.OnlineSource')
        self.device = dev = torch.device(device)
        self.nets, self.B, self.T, self.G = list(nets), int(B), int(T), int(chunk)
        tags = sorted({t for t, _ in nets})
        self.tab = DeviceTables(worlds, tags, dev, report, labels)
        tix = {t: i for i, t in enumerate(tags)}
        self.wid = torch.tensor([tix[t] for t, _ in nets], dtype=torch.int64, device=dev)
        self.seeds = [int(s) for _, s in nets]
        self.schedules = {t: v for t, v in (schedules or {}).items() if v is not None}
        hd_cols = [c for c in self.tab.act_cols if c.get('hd')]
        if self.schedules and not hd_cols:
            raise ValueError('a staged head-direction schedule needs a harmonic head-direction column')
        self.hd_base = [hd_cols[0]['world_sigma'][tix[t]] for t, _ in nets] if hd_cols else None
        pols = {t: (policies or {}).get(t, 'random_walk') or 'random_walk' for t in tags}
        self.cpu = [cpu_paths or policy_name(pols[t]) not in MARKOV for t, _ in nets]
        probs = [policy_probs(worlds[t], pols[t]) for t in tags]
        A = self.tab.A
        P = np.zeros((self.tab.Ntot, A))
        for i, (t, p) in enumerate(zip(tags, probs)):
            o, n = self.tab.offset[i], worlds[t].N
            if p is None:
                P[o:o + n, 0] = 1.0                                 # unused: CPU paths
            else:
                P[o:o + n, :p.shape[1]] = p
        self.state_free = all(p is None or np.all(p == p[:1]) for p in probs)
        self.pol_thr = torch.tensor(_thresholds(P), dtype=torch.float64, device=dev)
        self.pool = None
        if any(self.cpu):
            state = dict(worlds={t: worlds[t] for t in tags}, policies=pols, B=self.B, T=self.T)
            _init_paths(state)
            if workers > 0:
                ctx = mp.get_context('forkserver')
                self.pool = ctx.Pool(int(workers), initializer=_init_paths, initargs=(state,))
        self.chunk_id, self.pending = None, None
        self.last_cues = np.zeros(len(nets), np.int64)
        self.last_replayed = np.zeros(len(nets), np.int64)
        self.last_jumps = np.zeros(len(nets), np.int64)

    # ------------------------------------------------------------ paths
    def _gens(self, *key):
        return [torch.Generator(device=self.device).manual_seed(_seed(*key, s)) for s in self.seeds]

    def device_paths(self, c: int):
        """(states (S, G, B, T + 1), actions (S, G, B, T)) of chunk c, global state indices."""
        tab, dev = self.tab, self.device
        S, G, B, T = len(self.nets), self.G, self.B, self.T
        f64 = torch.float64
        gens = self._gens(PATH_STREAM, c)
        u0 = torch.stack([torch.rand((G, B), generator=g, device=dev, dtype=f64) for g in gens])
        ua = torch.stack([torch.rand((G, B, T), generator=g, device=dev, dtype=f64) for g in gens])
        ut = None if tab.det else torch.stack([torch.rand((G, B, T), generator=g, device=dev, dtype=f64)
                                               for g in gens])
        s = torch.searchsorted(tab.start_cdf, self.wid.view(S, 1, 1).to(f64) + u0, right=True)
        states = torch.empty((S, G, B, T + 1), dtype=torch.int64, device=dev)
        states[..., 0] = s
        if self.state_free:          # one policy row per world: draw every action at once
            row = torch.as_tensor(tab.offset, device=dev)[self.wid].view(S, 1, 1, 1)
            actions = (ua.unsqueeze(-1) > self.pol_thr[row.expand(S, G, B, T)]).sum(-1)
        else:
            actions = torch.empty((S, G, B, T), dtype=torch.int64, device=dev)
        N, K = tab.Ntot, tab.K
        for t in range(T):
            if self.state_free:
                a = actions[..., t]
            else:
                a = (ua[..., t].unsqueeze(-1) > self.pol_thr[s]).sum(-1)
                actions[..., t] = a
            r = a * N + s
            if tab.det:
                s = tab.nxt[r]
            else:
                k = (ut[..., t].unsqueeze(-1) > tab.tr_thr[r]).sum(-1)
                s = tab.nxt[r * K + k]
            states[..., t + 1] = s
        return states, actions

    def _submit_cpu(self, c):
        idx = [i for i, cpu in enumerate(self.cpu) if cpu]
        args = [(self.nets[i][0], self.nets[i][1], c * self.G + g) for i in idx for g in range(self.G)]
        res = [_cpu_paths(*a) for a in args] if self.pool is None else [self.pool.apply_async(_cpu_paths, a) for a in args]
        return c, idx, res

    def _chunk(self, c):
        states, actions = self.device_paths(c) if not all(self.cpu) else (None, None)
        if any(self.cpu):
            if self.pending is None or self.pending[0] != c:
                self.pending = self._submit_cpu(c)
            _, idx, res = self.pending
            self.pending = self._submit_cpu(c + 1) if self.pool is not None else None
            if states is None:
                S, G, B, T = len(self.nets), self.G, self.B, self.T
                states = torch.empty((S, G, B, T + 1), dtype=torch.int64, device=self.device)
                actions = torch.empty((S, G, B, T), dtype=torch.int64, device=self.device)
            parts = res if self.pool is None else [r.get() for r in res]
            for n, i in enumerate(idx):
                o = int(self.tab.offset[int(self.wid[i])])
                st = np.stack([parts[n * self.G + g][0] for g in range(self.G)]).astype(np.int64) + o
                ac = np.stack([parts[n * self.G + g][1] for g in range(self.G)]).astype(np.int64)
                states[i] = torch.from_numpy(st).to(self.device)
                actions[i] = torch.from_numpy(ac).to(self.device)
        self.chunk_id, self.states, self.actions = c, states, actions

    # ------------------------------------------------------------ batches
    def get(self, b: int, device=None):
        c, g = divmod(int(b), self.G)
        if self.chunk_id != c:
            self._chunk(c)
        st, ac = self.states[:, g], self.actions[:, g]
        hd = None
        if self.schedules:
            sig = [hd_sigma_at(self.schedules.get(t), b) for t, _ in self.nets]
            hd = torch.tensor([bs if s is None else s for bs, s in zip(self.hd_base, sig)], dtype=torch.float32,
                              device=self.device)
        crc = {}

        def gens(name):
            if name not in crc:
                crc[name] = self._gens(OBS_STREAM, b, zlib.crc32(name.encode()))
            return crc[name]

        obs, act, label = self.tab.encode(st, ac, self.wid, gens, hd)
        self.last_cues = self.tab.cue[st].sum((1, 2)).cpu().numpy()
        return obs, act, label

    def close(self, timeout: float = 120.0):
        if self.pool is None:
            return
        if self.pending is not None:
            for r in self.pending[2]:
                r.wait(timeout)
        self.pool.close()
        self.pool.join()
        self.pool = None
