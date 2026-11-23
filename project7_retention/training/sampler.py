"""Online batches for an ensemble: one batch per network per training step, drawn in worker
processes ahead of the GPU.

    src = OnlineSource(worlds, nets, B, T, workers, prefetch)   # before CUDA is initialised
    obs, act, label = src.get(b, device)                          # training step b

`nets` lists (tag, network seed) in ensemble order; network i at step b gets
bridge.online_batch(worlds[tag_i], layout, B, T, seed_i, b). A batch depends only on (tag, seed, b),
so a resumed run draws the same batches as an uninterrupted one, whatever the number of workers.
Every world in one source must have the same input widths and loss mask (bridge.graph_key: one
graph per ensemble); each world is encoded with its own Layout (the head-direction block may
differ).

Staged head direction: `schedules` maps a tag to its `hd_sigma_schedule` (the prediction file's
training block, layouts.STAGED form). Batch b of that tag is drawn with
hd_sigma = layouts.staged_hd_sigma(b, **schedule), recomputed for every update (granularity
1 update), b being the update the batch trains (step b of train.py; batch 0 only warms buffers).
A tag without a schedule uses its world's own channel.

Report labels: `labels` maps a tag to an (N,) integer table (bridge.label_of); the batch label is
that table at the states. Without it the label is `report` (the room latent, as before).

Fixed data (L4d): with `store` (tag -> (states, actions) from bridge.store_paths) and
`store_seed`, batch b of network seed s is the store rows bridge.store_draw(N, B, s, b), encoded
path by path (bridge.encode_paths), instead of fresh paths. A staged schedule with a store raises.
A store keyed by (tag, network seed) gives each network its own store (L4d: store seed = network
seed + 1000); a store value may be a pair of .npy paths, opened memory-mapped in each worker, so
the workers share the pages instead of each holding a copy.

Replay (link 2): `replay` = dict(mode, p), mode 'compress' or 'sham': each online path holding a
cue is replaced with probability p by a cut, cue-matched replay path (bridge.online_batch). After
get(b), `last_cues`, `last_replayed` and `last_jumps` hold each network's cue events, replaced paths
and position jumps.

Workers (start_method, default 'forkserver') start from a fresh forkserver interpreter, never from
the trainer: they cannot inherit a CUDA context or the trainer's threads, whenever the source is
built. Each worker gets a pickled copy of the source's state (worlds, layouts, schedules, labels,
store) through the pool initializer; a batch is the same pure function of (world, seed, b) as with
'fork' (tested bit for bit). As with any forkserver or spawn pool, a script that builds a source
must do so under `if __name__ == '__main__':` (a worker imports the main module). start_method='fork' keeps the previous behaviour (state shared by
fork, no pickling; build the source before any CUDA call). Each worker returns uint8 views and float32 extras; the main process decodes the views with
the old store's operation (u8.float() * (1 / 255)) on the device.

Memory: prefetch x S result sets in flight, each B x (T + 1) x (147 + 4 E) bytes plus the actions:
at S = 32, B = 8, T = 200, prefetch = 4, about 31 MB. With 'forkserver' every worker holds its own
copy of the worlds (lagged L = 32: under 100 MB) and of a store (bridge's 100.4 MB per world at
N = 100,000), plus the forkserver itself (one interpreter with torch imported).
"""
from __future__ import annotations

import atexit
import multiprocessing as mp
from collections import deque

import numpy as np
import torch

from project7_retention.pomdp.layouts import staged_hd_sigma
from project7_retention.training import bridge

_W: dict = {}
_MM: dict = {}                  # worker-side cache of memory-mapped stores
CLOSE_TIMEOUT = 120.0           # seconds to wait for each prefetched batch in close()


def hd_sigma_at(schedule, b):
    """hd_sigma of batch b under a staged schedule, or None (no schedule: the world's own)."""
    return None if schedule is None else staged_hd_sigma(b, **schedule)


def _task(tag, seed, b):
    world, lay = _W['worlds'][tag], _W['layouts'][tag]
    report = _W['labels'].get(tag, _W['report'])
    if _W['store'] is not None:
        st, ac = _store(tag, seed)
        idx = bridge.store_draw(len(st), _W['B'], seed, b)
        # observation noise: each network's own store seed (network seed + offset) for per-network stores, so
        # networks do not share one noise draw (review fix, 20 November 2026); the given seed for one store
        obs_seed = seed + _W['store_seed_offset'] if (tag, seed) in _W['store'] else _W['store_seed']
        return bridge.encode_paths(world, lay, st[idx], ac[idx], obs_seed, idx, report)
    return bridge.online_batch(world, lay, _W['B'], _W['T'], seed, b, report,
                               hd_sigma_at(_W['schedules'].get(tag), b), _W.get('replay'),
                               _W.get('policies', {}).get(tag, 'random_walk'))


def _store(tag, seed):
    """(states, actions) of the store of (tag, seed) if keyed per network, else of tag; a pair of
    .npy paths is opened memory-mapped once per process."""
    store = _W['store']
    key = (tag, seed) if (tag, seed) in store else tag
    v = store[key]
    if isinstance(v[0], str):
        if key not in _MM:
            _MM[key] = tuple(np.load(f, mmap_mode='r') for f in v)
        v = _MM[key]
    return v


def _init(state=None):
    import os
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'
    if state is not None:                   # forkserver / spawn: the state arrives pickled
        _W.clear()
        _MM.clear()
        _W.update(state)


def _put(x: np.ndarray, dev, pin: bool):
    t = torch.from_numpy(x)
    return t.pin_memory().to(dev, non_blocking=True) if pin and dev.type == 'cuda' else t.to(dev)


def to_device(parts, device, pin=False):
    """Stack per-network results into (S, B, T + 1, obs_dim), (S, B, T, act_dim), (S, B, T).
    pin: copy from page-locked memory without blocking the host. A copy from pageable memory
    waits for the GPU's queued work, so the host cannot prepare the next step meanwhile. The
    values are the same either way."""
    dev = torch.device(device)
    obs = []
    if parts[0]['u8'] is not None:
        obs.append(_put(np.stack([p['u8'] for p in parts]), dev, pin).float().mul_(bridge.DECODE))
    if parts[0]['extra'] is not None:
        obs.append(_put(np.stack([p['extra'] for p in parts]), dev, pin))
    obs = obs[0] if len(obs) == 1 else torch.cat(obs, dim=-1)
    act = _put(np.stack([p['act'] for p in parts]), dev, pin)
    label = _put(np.stack([p['label'] for p in parts]).astype(np.int64), dev, pin)
    return obs, act, label


class OnlineSource:
    def __init__(self, worlds: dict, nets: list, B: int, T: int, workers: int = 8, prefetch: int = 4,
                 report: str | None = 'room', pin: bool = False, schedules: dict | None = None,
                 labels: dict | None = None, store: dict | None = None, store_seed: int = 0,
                 start_method: str = 'forkserver', replay: dict | None = None, policies: dict | None = None,
                 store_seed_offset: int = 0):
        lays = {tag: bridge.layout(worlds[tag]) for tag, _ in nets}
        if len({bridge.graph_key(lay) for lay in lays.values()}) != 1:
            raise ValueError('every world of one ensemble needs the same input widths and loss mask (layout)')
        schedules = {t: v for t, v in (schedules or {}).items() if v is not None}
        if store is not None and schedules:
            raise ValueError('a staged head-direction schedule and a fixed-data store do not combine')
        policies = {t: p for t, p in (policies or {}).items() if p not in (None, 'random_walk')}
        if store is not None and policies:
            raise ValueError('a fixed-data store holds random-walk paths; it does not combine with another policy')
        if store is not None and replay:
            raise ValueError('compressed replay replaces online paths; it does not combine with a store')
        self.layouts, self.nets, self.prefetch, self.pin = lays, list(nets), int(prefetch), bool(pin)
        tags = {tag for tag, _ in nets}
        state = dict(worlds={t: worlds[t] for t in tags}, layouts=lays, B=int(B), T=int(T), report=report,
                     schedules=schedules, labels=dict(labels or {}),
                     store=None if store is None else {k: v for k, v in store.items()
                                                       if k in tags or (isinstance(k, tuple) and k in set(nets))},
                     store_seed=int(store_seed), replay=replay, policies=policies,
                     store_seed_offset=int(store_seed_offset))
        _W.clear()
        _MM.clear()
        _W.update(state)
        self.pool = None
        if workers > 0:
            ctx = mp.get_context(start_method)
            if start_method == 'forkserver':
                ctx.set_forkserver_preload(['project7_retention.training.sampler'])
            args = () if start_method == 'fork' else (state,)
            self.pool = ctx.Pool(int(workers), initializer=_init, initargs=args)
        if self.pool is not None:           # an exit without close() (an exception) must not reach
            atexit.register(self.close)     # multiprocessing's own terminate() at exit
        self.pending: deque = deque()
        self.next_b = None

    def _submit(self, b):
        if self.pool is None:
            self.pending.append((b, [_task(tag, s, b) for tag, s in self.nets]))
        else:
            self.pending.append((b, [self.pool.apply_async(_task, (tag, s, b)) for tag, s in self.nets]))

    def get(self, b: int, device):
        """The batches of step b. Consecutive calls (b, b + 1, ...) are served from the prefetch
        queue; any other b restarts it."""
        if self.next_b != b:
            self.pending.clear()
            self.next_b = b
            for k in range(self.prefetch):
                self._submit(b + k)
        bb, res = self.pending.popleft()
        assert bb == b
        self._submit(b + self.prefetch)
        self.next_b = b + 1
        parts = res if self.pool is None else [r.get() for r in res]
        self.last_cues = np.array([int(np.sum(p.get('cues', 0))) for p in parts])
        self.last_replayed = np.array([int(p.get('replayed', 0)) for p in parts])
        self.last_jumps = np.array([int(p.get('jumps', 0)) for p in parts])
        return to_device(parts, device, self.pin)

    def close(self, timeout: float = CLOSE_TIMEOUT):
        """Stop the workers. Pool.terminate() with tasks in flight can deadlock (CPython 3.10:
        _terminate_pool joins the task handler while it waits on the queue lock; reproduced on
        cpu-angad, 19 November 2026), so wait for every prefetched task, then close and join.
        terminate() remains only for a task that is not done within `timeout` seconds (a dead
        worker), and says so."""
        if self.pool is None:
            return
        late = 0
        for _, res in self.pending:
            for r in res:
                r.wait(timeout)
                late += not r.ready()
        self.pending.clear()
        self.next_b = None
        if late:
            print(f'OnlineSource.close: {late} prefetched batches not done after {timeout} s: terminate()', flush=True)
            self.pool.terminate()
        else:
            self.pool.close()
            self.pool.join()
        self.pool = None
