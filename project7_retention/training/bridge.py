"""Bridge from a pomdp `World` to the predictive RNN trainer of project5_symmetry.

    layout(world) -> Layout          which channel fills which input column, and which columns
                                     enter the loss
    paths(world, n, T, key)          random-walk paths, equal to World.sample_paths
    encode(world, lay, st, ac, ...)  the trainer's tensors for those paths
    world_from_entry(document)       a World rebuilt from one prediction-file entry

The trainer (project5_symmetry/experiments/run_round3_train.py, pRNN_th) takes two inputs:
`obs` (B, T + 1, obs_dim), which is both input and prediction target, and `act` (B, T, act_dim),
which is input only and is also given during the k-step rollout. Rollout steps see zeros in
place of `obs`.

Column rules (Layout):
  obs   'vision' first. Its view table is a whole multiple of 1/255 when vision_sigma = 0 and
        tint_b = 0; it is then sent as uint8 and decoded as the old store decodes it
        (u8.float() * (1 / 255)), so the input is the legacy input bit for bit. Otherwise the
        sampled float values are used, not quantised.
        Every other state channel but 'hd' follows, by name: a TableChannel as its D columns, a
        CategoricalChannel as a one-hot of its M symbols. `predicted` (the channel flag) decides
        whether the columns enter the loss. A predicted channel whose mean leaves [0, 1] is
        shifted by a constant so its means fit (the output is a sigmoid); a shift keeps every
        squared difference, so the oracle's predictive value is unchanged. The lagged payoff
        (mean -a, 0, +a) becomes 0.5 - a, 0.5, 0.5 + a. A predicted channel whose means span
        more than 1 raises.
  act   'speed' (the efference bit) first, as one column holding the symbol (0 or 1). Then the
        head-direction channel 'hd': for a symbol signal (full, axis, parity, const) the 4-column
        block of project5_symmetry/environments/hd_encodings (M e_h for the observed heading
        class), so 'full' is the one-hot heading of the old SpeedHD vector; 'landmark_corrected'
        is the 'full' block of the integrated reading (layouts.integrated_hd builds its channel as
        the 'full' symbol of the reading); for a harmonic signal its 2 columns (cos n theta,
        sin n theta plus noise); 'absent' has no channel and no columns. Other action channels follow
        by name as one-hots. act[t] holds the speed of action t and the heading class of state t,
        as generate_trajectories._encode_speed_hd does.
  For the translated rooms this gives obs = the 147 view values and act = SpeedHD (5 columns):
  the legacy layout (Layout.legacy), whose obs and act equal the MiniGrid generator's on the same
  pose sequence (tests/project7_retention/test_training_bridge.py).

Random numbers. `paths` gives path j the Generator default_rng([*key, j]) and draws in the order
of World.sample_path (actions, start, then one draw per stochastic transition); with key =
(seed,) it equals World.sample_paths(RandomWalk(), n, T, seed) path for path. `encode` draws each
channel's noise from default_rng([obs_seed, OBS_STREAM, batch, crc32(name)]), the stream of
World.observe. Online training batch b of network seed s uses key (ONLINE_STREAM, s, b) and
obs_seed s, batch b; networks with the same seed on worlds with the same tables see the same
paths (common random numbers). A staged head-direction signal passes `hd_sigma` per batch: the
harmonic channel's noise is then drawn with that sigma from the same stream.

Fixed data (L4d, `store_paths`): path j of the store is paths(world, 1, T, (STORE_STREAM,
store_seed), start=j), the held-out set uses key (HELDOUT_STREAM,) and obs_seed HELDOUT_STREAM.
`encode_paths` encodes each path with batch = its index, so a path's observation noise is fixed
whatever minibatch it lands in. Memory of a store: N x ((T + 1) x 4 + T) bytes (int32 states,
int8 actions); N = 100,000, T = 200: 100,400,000 bytes (100.4 MB) per world; the views are
encoded per minibatch, never stored.

Memory per call: n x (T + 1) x obs_dim bytes of views plus 4 bytes per float column; for one
training batch (n = 8, T = 200) under 1 MB.
"""
from __future__ import annotations

import dataclasses
import hashlib
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.hd_encodings import _matrix as hd_matrix
from project7_retention.policies import RandomWalk
from project7_retention.pomdp.channels import ActionCategorical, CategoricalChannel, TableChannel
from project7_retention.pomdp.model import OBS_STREAM, World

REPO = Path(__file__).resolve().parents[2]
RANDOM_WALK_FILE = 'project7_retention/policies.py'      # policies.RandomWalk, walked by paths() below
RODENT_FILE = 'project7_retention/rodent.py'             # every other policy name: rodent.policy_paths


def policy_file(policy: str = 'random_walk') -> str:
    return RANDOM_WALK_FILE if policy == 'random_walk' else RODENT_FILE


def file_sha256(rel: str) -> str:
    return hashlib.sha256((REPO / rel).read_bytes()).hexdigest()


def policy_record(policy: str = 'random_walk') -> dict:
    """Name, parameters and implementing file (with its sha256) of a path policy. The policy is not in a
    world's spec hash, so every run records this (parent rule, 20 Nov 2026); analyses check the sha256."""
    if policy == 'random_walk':
        params = {}
    else:
        from project7_retention import rodent
        params = (dict(p_stay=rodent.stay_of(policy)) if policy.startswith(rodent.STAY_PREFIX)
                  else dataclasses.asdict(rodent.params_of(policy)))
    f = policy_file(policy)
    return dict(name=policy, params=params, file=f, sha256=file_sha256(f))


ONLINE_STREAM = 0x7A11          # first entry of the path key of an online training batch
STORE_STREAM = 0x5702           # first entry of the path key of a fixed-data store path
HELDOUT_STREAM = 0x4E1D         # path key and obs_seed of the held-out paths of a fixed-data run
DRAW_STREAM = 0x5703            # first entry of the key of a fixed-data minibatch draw
REPLAY_STREAM = 0x5EE5          # first entry of the key of a compressed replay path
YOKE_SEED = 1_000_000           # added to the network seed for the window that supplies yoked needs (forage)
REPLAY_PICK = 0x5EE6            # first entry of the key of the per-path replay decision
DECODE = 1.0 / 255.0            # the old store's decode factor (PackedTrajectoryStore, LeanStore)
HD_SYMBOL = ('full', 'axis', 'parity', 'const')


@dataclass(frozen=True)
class Column:
    """One channel's block of input columns. kind: 'u8' (view table in 1/255 steps), 'float'
    (sampled values plus `offset`), 'onehot' (symbol channel), 'bit' (the speed symbol),
    'hd_block' (hd_encodings block of the heading class)."""
    name: str
    kind: str
    width: int
    predicted: bool
    offset: float = 0.0


@dataclass(frozen=True)
class Layout:
    obs: tuple
    act: tuple
    hd_table: np.ndarray | None = None      # (classes, 4) block per heading class, or None

    @property
    def obs_dim(self) -> int:
        return sum(c.width for c in self.obs)

    @property
    def act_dim(self) -> int:
        return sum(c.width for c in self.act)

    @property
    def predicted(self) -> np.ndarray:
        return np.concatenate([np.full(c.width, c.predicted) for c in self.obs])

    @property
    def loss_mask(self) -> np.ndarray | None:
        """(obs_dim,) bool, True where the column enters the loss; None when every column does."""
        p = self.predicted
        return None if p.all() else p

    @property
    def legacy(self) -> bool:
        """The paper's input: 147 view values, SpeedHD with the full compass."""
        return (len(self.obs) == 1 and self.obs[0] == Column('vision', 'u8', 147, True)
                and [c.kind for c in self.act] == ['bit', 'hd_block'] and self.hd_table is not None
                and np.array_equal(self.hd_table, np.eye(4)))

    def describe(self) -> dict:
        return dict(obs=[c.__dict__ for c in self.obs], act=[c.__dict__ for c in self.act],
                    obs_dim=self.obs_dim, act_dim=self.act_dim, legacy=self.legacy,
                    loss_mask=None if self.loss_mask is None else self.loss_mask.astype(int).tolist(),
                    hd_table=None if self.hd_table is None else self.hd_table.tolist())


def _u8_exact(mean: np.ndarray) -> bool:
    return bool(np.array_equal(np.round(mean * 255.0) / 255.0, mean))


def _offset(name: str, mean: np.ndarray) -> float:
    lo, hi = float(mean.min()), float(mean.max())
    if lo >= 0.0 and hi <= 1.0:
        return 0.0
    if hi - lo > 1.0:
        raise ValueError(f'{name}: predicted means span {hi - lo:.3f} > 1; a sigmoid output cannot fit '
                         'them without a rescaling, which changes the oracle units')
    return 0.5 - 0.5 * (hi + lo)


def _hd_table(world: World) -> np.ndarray:
    signal = world.params.get('hd', 'full')
    if signal == 'landmark_corrected':        # the 'full' symbol of the integrated reading
        signal = 'full'
    if signal not in HD_SYMBOL:
        raise ValueError(f'hd channel is categorical but params hd = {signal!r}')
    M = hd_matrix(signal)
    cls = ce.hd_class('flip' if signal == 'parity' else signal, np.arange(4))
    return np.stack([M[:, int(np.flatnonzero(cls == c)[0])] for c in range(int(cls.max()) + 1)])


def layout(world: World) -> Layout:
    if hasattr(world, 'forage_store'):                # forage.py episodes (--source forage_store)
        from project7_retention import forage
        return forage.layout(world)
    obs, act, table = [], [], None
    names = sorted(world.channels)
    if 'vision' in names:
        ch = world.channels['vision']
        kind = 'u8' if isinstance(ch, TableChannel) and ch.sigma == 0 and _u8_exact(ch.mean()) else 'float'
        obs.append(Column('vision', kind, ch.mean().shape[1], bool(ch.predicted)))
    for name in names:
        if name in ('vision', 'hd'):
            continue
        ch = world.channels[name]
        if isinstance(ch, TableChannel):
            off = _offset(name, ch.mean()) if ch.predicted else 0.0
            obs.append(Column(name, 'float', ch.mean().shape[1], bool(ch.predicted), off))
        elif isinstance(ch, CategoricalChannel):
            obs.append(Column(name, 'onehot', ch.P.shape[1], bool(ch.predicted)))
        else:
            raise TypeError(f'{name}: no column rule for {type(ch).__name__}')
    for name, ch in world.action_channels.items():
        if not isinstance(ch, ActionCategorical):
            raise TypeError(f'{name}: no column rule for {type(ch).__name__}')
    if 'speed' in world.action_channels:
        if world.action_channels['speed'].C.shape[1] != 2:
            raise ValueError('speed must have 2 symbols')
        act.append(Column('speed', 'bit', 1, False))
    if 'hd' in world.channels:
        ch = world.channels['hd']
        if isinstance(ch, TableChannel):
            act.append(Column('hd', 'float', ch.mean().shape[1], False))
        else:
            act.append(Column('hd', 'hd_block', 4, False))
            table = _hd_table(world)
    for name in sorted(set(world.action_channels) - {'speed'}):
        act.append(Column(name, 'onehot', world.action_channels[name].C.shape[1], False))
    return Layout(tuple(obs), tuple(act), table)


def graph_key(lay: Layout) -> tuple:
    """What one ensemble fixes: the input widths and the loss mask (the graph), and the obs column
    kinds (one transfer format). Worlds with equal keys can share an ensemble even when their
    head-direction blocks differ."""
    m = lay.loss_mask
    return (lay.obs_dim, lay.act_dim, tuple((c.kind, c.width) for c in lay.obs),
            None if m is None else tuple(m.tolist()))


# ---------------------------------------------------------------- paths
class _Steps:
    """Per-action CSR arrays of the world, for vectorised stepping."""

    def __init__(self, world: World):
        self.T = world.transition                       # rows are distributions: at least one entry
        self.cnt = np.stack([np.diff(T.indptr) for T in self.T]).astype(np.int64)
        self.first = np.stack([T.indices[T.indptr[:-1]] for T in self.T]).astype(np.int64)
        self.det = bool((self.cnt == 1).all())


def _steps(world: World) -> _Steps:
    st = getattr(world, '_bridge_steps', None)
    if st is None:
        st = world._bridge_steps = _Steps(world)
    return st


def paths(world: World, n: int, T: int, key: tuple, n_actions: int = 7, start: int = 0):
    """(states (n, T + 1) int32, actions (n, T) int8): the paper's random walk. Path j uses
    default_rng([*key, j]) in World.sample_path's order, so key = (seed,) reproduces
    World.sample_paths(RandomWalk(), n, T, seed). `start` offsets j (paths start .. start + n - 1)."""
    walk = RandomWalk(n_actions)
    rngs = [np.random.default_rng([*key, j]) for j in range(start, start + n)]
    actions = np.empty((n, T), np.int8)
    s = np.empty(n, np.int64)
    for j, rng in enumerate(rngs):
        walk.begin(rng, T)
        actions[j] = walk.actions
        s[j] = world.sample_start(rng)
    st = _steps(world)
    states = np.empty((n, T + 1), np.int32)
    states[:, 0] = s
    for t in range(T):
        a = actions[:, t].astype(np.int64)
        nxt = st.first[a, s].astype(np.int64)
        if not st.det:
            for j in np.flatnonzero(st.cnt[a, s] > 1):
                M = st.T[a[j]]
                lo, hi = M.indptr[s[j]], M.indptr[s[j] + 1]
                nxt[j] = rngs[j].choice(M.indices[lo:hi], p=M.data[lo:hi])
        s = nxt
        states[:, t + 1] = s
    return states, actions


# ---------------------------------------------------------------- tensors
def _rng(obs_seed: int, batch: int, name: str) -> np.random.Generator:
    return np.random.default_rng([obs_seed, OBS_STREAM, batch, zlib.crc32(name.encode())])


def _u8_table(world: World) -> np.ndarray:
    tab = getattr(world, '_bridge_u8', None)
    if tab is None:
        tab = np.round(world.channels['vision'].mean() * 255.0).astype(np.uint8)
        world._bridge_u8 = tab
    return tab


def label_of(world: World, latent):
    """(N,) int8 report label: the latent's value where it is 0 or 1, -1 elsewhere (the room
    readout of run_round3_train scores rooms A and B and masks the rest). None: all -1.
    An (N,) integer array is a label table (one class per state, -1 unscored), used as it is."""
    if isinstance(latent, np.ndarray):
        if latent.shape != (world.N,):
            raise ValueError(f'report labels: shape {latent.shape}, the world has {world.N} states')
        return latent.astype(np.int16)
    if latent is None or latent not in world.latents:
        return np.full(world.N, -1, np.int8)
    lab = world.latents[latent].label
    return np.where(lab < 2, lab, -1).astype(np.int8)


def encode(world: World, lay: Layout, states: np.ndarray, actions: np.ndarray, obs_seed: int,
           batch: int = 0, report='room', hd_sigma: float | None = None) -> dict:
    """Trainer arrays for paths (states (n, T + 1), actions (n, T)):
      u8     (n, T + 1, 147) uint8 view values, or None (layout without a u8 vision block)
      extra  (n, T + 1, E) float32, the other obs columns in layout order, or None (E = 0)
      act    (n, T, act_dim) float32
      label  (n, T) int8 (int16 for a label table), label_of(world, report) at states[:, :T]
    obs = concat(u8 * (1 / 255) in float32, extra). hd_sigma: the Gaussian noise of a harmonic
    head-direction channel for this call (staged signal), in place of the world's own."""
    T = actions.shape[1]
    out = dict(u8=None, extra=None)
    extra = []
    for col in lay.obs:
        if col.kind == 'u8':
            out['u8'] = _u8_table(world)[states]
            continue
        ch = world.channels[col.name]
        x = ch.sample(states, _rng(obs_seed, batch, col.name))
        if col.kind == 'onehot':
            x = np.eye(col.width, dtype=np.float32)[x]
        extra.append((np.asarray(x, np.float64) + col.offset).astype(np.float32))
    if extra:
        out['extra'] = np.concatenate(extra, axis=-1)
    act = []
    for col in lay.act:
        if col.name == 'hd':
            ch = world.channels['hd']
            if hd_sigma is not None:
                if col.kind != 'float':
                    raise ValueError('hd_sigma is the noise of a harmonic head-direction signal')
                ch = ch.with_sigma(hd_sigma)
            x = ch.sample(states[:, :T], _rng(obs_seed, batch, 'hd'))
            act.append(lay.hd_table[x].astype(np.float32) if col.kind == 'hd_block' else x.astype(np.float32))
            continue
        x = world.action_channels[col.name].sample(actions.astype(np.int64), _rng(obs_seed, batch, col.name))
        act.append(x[..., None].astype(np.float32) if col.kind == 'bit' else np.eye(col.width, dtype=np.float32)[x])
    out['act'] = np.concatenate(act, axis=-1)
    out['label'] = label_of(world, report)[states[:, :T]]
    return out


def online_batch(world: World, lay: Layout, B: int, T: int, net_seed: int, b: int,
                 report='room', hd_sigma: float | None = None, replay: dict | None = None,
                 policy: str = 'random_walk') -> dict:
    """Online training batch b of network seed `net_seed` (module docstring). replay = dict(mode, p),
    mode 'compress' or 'sham': each path holding at least one cue is replaced, with probability p
    (its own stream REPLAY_PICK; p = 1 in the link-2 design), by replay_path(..., target = its cue
    count, mode); a path without a cue is kept. The online paths and their observation noise are
    otherwise unchanged. The result adds `cues` (cue events per path, after any replacement),
    `replayed` (replaced paths) and `jumps` (position jumps in the replaced windows). policy: the
    movement policy of the paths; 'random_walk' is `paths` itself (every existing batch unchanged),
    any other name is rodent.policy_paths (Part 4 workstream) with the same key."""
    if hasattr(world, 'forage_store'):
        from project7_retention import forage
        rec = forage.draw_windows(forage._open_store(world.forage_store), B, T, net_seed, b, world.burn_in)
        if world.yoked_needs:          # needs of an unrelated window: same process, no relation to this path
            rec['needs'] = forage.draw_windows(forage._open_store(world.forage_store), B, T, net_seed + YOKE_SEED, b,
                                               world.burn_in)['needs']
        return forage.encode(world, rec, net_seed, b, None)
    if policy == 'random_walk':
        st, ac = paths(world, B, T, (ONLINE_STREAM, net_seed, b))
    else:
        if replay and replay['p'] > 0:
            raise ValueError('replay draws random-walk paths; it does not combine with another policy')
        from project7_retention import rodent
        st, ac = rodent.policy_paths(world, B, T, (ONLINE_STREAM, net_seed, b), policy)
    replayed = jumps = 0
    if replay and replay['p'] > 0:
        target = cue_count(world, st)
        pick = np.random.default_rng([REPLAY_PICK, net_seed, b]).random(B) < replay['p']
        for i in np.flatnonzero(pick & (target >= 1)):
            st[i], ac[i], _, nj = replay_path(world, T, (REPLAY_STREAM, net_seed, b, int(i)), int(target[i]),
                                              replay['mode'])
            replayed += 1
            jumps += nj
    out = encode(world, lay, st, ac, net_seed, b, report, hd_sigma)
    out['cues'], out['replayed'], out['jumps'] = cue_count(world, st), replayed, jumps
    return out


# ---------------------------------------------------------------- compressed replay (link 2)
def timer_of(world: World):
    """(N,) the lagged world's timer j per state (-1 when idle), or None for a world without one."""
    lat = world.latents.get('timer')
    return None if lat is None else lat.label.astype(np.int64) - 1


def payoff_labels(world: World) -> np.ndarray:
    """(N,) M3 target: the sign of the pending payoff, last_room (A = 0, B = 1) at the states from the cue
    (j = 0) to the step before the payoff (j = L - 1), -1 elsewhere (no payoff pending, or the payoff
    already in view at j >= L)."""
    j = timer_of(world)
    if j is None:
        raise ValueError(f'{world.name}: no timer latent, no delayed payoff')
    L = int(world.params['lagged']['L'])
    lr = world.latents['last_room']
    values = list(lr.values)
    lab = np.full(world.N, -1, np.int64)
    pend = (j >= 0) & (j <= L - 1)
    lab[pend & (lr.label == values.index('A'))] = 0
    lab[pend & (lr.label == values.index('B'))] = 1
    return lab


def cue_count(world: World, states: np.ndarray) -> np.ndarray:
    """(n,) cue events per path (states with timer j = 0); zeros for a world without a timer."""
    j = timer_of(world)
    return np.zeros(len(states), np.int64) if j is None else (j[states] == 0).sum(1)


def cut(world: World, states: np.ndarray, mode: str = 'compress') -> np.ndarray:
    """Indices of the states one path keeps.
      compress  drops each cue-to-payoff gap: a state with timer j in 1 .. L - 1 whose cue (index t - j)
                is in the path, so the first payoff state (j = L) follows its cue at once;
      sham      keeps every gap and drops, before each cue, the idle states (timer idle) among the
                L - 1 states preceding it: a position jump next to each cue, as in `compress`, with the
                cue-to-payoff distance unchanged."""
    j = timer_of(world)
    if j is None:
        raise ValueError(f'{world.name}: no timer latent, nothing to cut')
    jj, t = j[states], np.arange(len(states))
    L = int(world.params['lagged']['L'])
    if mode == 'compress':
        drop = (jj >= 1) & (jj <= L - 1) & (t - jj >= 0)
    elif mode == 'sham':
        drop = np.zeros(len(states), bool)
        for c in np.flatnonzero(jj == 0):
            lo = max(c - (L - 1), 0)
            drop[lo:c] |= jj[lo:c] == -1
    else:
        raise ValueError(f"mode must be 'compress' or 'sham', got {mode!r}")
    return np.flatnonzero(~drop)


def compress(world: World, states: np.ndarray, actions: np.ndarray, mode: str = 'compress'):
    """One path after cut(): (kept states, the action taken at each kept state but the last)."""
    keep = cut(world, states, mode)
    return states[keep], actions[keep[:-1]]


def replay_path(world: World, T: int, key: tuple, target: int, mode: str = 'compress'):
    """A replacement path of T steps (factor (c), the cue rate): a path of m x T steps from `key` (the
    same path for 'compress' and 'sham': paired), cut (mode), then a window of T + 1 states that holds
    exactly `target` cue events, each with its first payoff state (j = L) inside the window, drawn
    uniformly among such windows (generator default_rng([*key, 7])). Taking the first such window
    instead would put the last cue at the window's end, without its payoff (found in testing). m
    doubles from 4 to 64 until a window exists (cue events are rare: 0.57 per 1,000 random-walk steps
    in the L8 world), else the closest count of the longest path. Returns (states (T + 1,),
    actions (T,), matched, jumps in the window)."""
    j = timer_of(world)
    L = int(world.params['lagged']['L'])
    best = None
    for m in (4, 8, 16, 32, 64):
        st, ac = paths(world, 1, m * T, key)
        keep = cut(world, st[0], mode)
        cs, ca = st[0][keep], ac[0][keep[:-1]]
        if len(cs) < T + 1:
            continue
        gap = np.diff(keep) > 1                               # gap[i]: a jump between kept states i and i + 1
        jc = j[cs]
        cue, pay = np.flatnonzero(jc == 0), np.flatnonzero(jc == L)
        k = np.searchsorted(pay, cue, side='right')
        nxt = np.where(k < len(pay), pay[np.minimum(k, len(pay) - 1)], np.iinfo(np.int64).max)  # payoff of each cue
        csum = np.concatenate([[0], np.cumsum(jc == 0)])
        n = len(cs) - T
        start = np.arange(n)
        counts = csum[start + T + 1] - csum[start]
        if len(cue):
            last = np.searchsorted(cue, start + T, side='right') - 1  # the last cue at or before each window end
            has = (last >= 0) & (cue[np.maximum(last, 0)] >= start)
            complete = ~has | (nxt[np.maximum(last, 0)] <= start + T)
        else:
            complete = np.ones(n, bool)
        ok = np.flatnonzero((counts == target) & complete)
        if len(ok):
            s0 = int(np.random.default_rng([*key, 7]).choice(ok))
            return cs[s0:s0 + T + 1], ca[s0:s0 + T], True, int(gap[s0:s0 + T].sum())
        s0 = int(np.argmin(np.abs(counts - target)))
        best = (cs[s0:s0 + T + 1], ca[s0:s0 + T], False, int(gap[s0:s0 + T].sum()))
    if best is None:
        raise ValueError(f'{world.name}: cut path shorter than {T + 1} states at 64 x {T} steps')
    return best


# ---------------------------------------------------------------- fixed data (L4d)
def store_paths(world: World, n: int, T: int, store_seed: int, chunk: int = 10_000):
    """The n paths of a fixed-data store (module docstring), made in chunks of `chunk` paths."""
    st, ac = np.empty((n, T + 1), np.int32), np.empty((n, T), np.int8)
    for lo in range(0, n, chunk):
        m = min(chunk, n - lo)
        st[lo:lo + m], ac[lo:lo + m] = paths(world, m, T, (STORE_STREAM, store_seed), start=lo)
    return st, ac


def heldout_paths(world: World, n: int, T: int):
    """The held-out paths of a fixed-data run: one fixed key, never a store key."""
    return paths(world, n, T, (HELDOUT_STREAM,))


def encode_paths(world: World, lay: Layout, states: np.ndarray, actions: np.ndarray, obs_seed: int,
                 ids: np.ndarray, report='room') -> dict:
    """encode() path by path with batch = ids[i], stacked: each path's observation noise is a
    function of (obs_seed, its id) only."""
    parts = [encode(world, lay, states[i:i + 1], actions[i:i + 1], obs_seed, int(j), report)
             for i, j in enumerate(ids)]
    out = {key: None if parts[0][key] is None else np.concatenate([p[key] for p in parts]) for key in parts[0]}
    out['cues'], out['replayed'], out['jumps'] = cue_count(world, states), 0, 0
    return out


def store_draw(n_store: int, B: int, net_seed: int, b: int) -> np.ndarray:
    """Store rows of minibatch b of network seed `net_seed`: B distinct rows, a function of
    (net_seed, b) only, so a resumed run draws what an uninterrupted one draws."""
    return np.random.default_rng([DRAW_STREAM, net_seed, b]).choice(n_store, B, replace=False)


# ---------------------------------------------------------------- worlds
def world_from_entry(document: dict, store_root: str | None = None) -> World:
    """The World of one prediction-file entry document; its spec_hash must equal the stored one."""
    from project7_retention.pomdp import lagged, layouts, matched
    p = dict(document['params'])
    if p.get('family') == 'lagged':
        w = lagged.make_lagged(**p['lagged'])
    elif p.get('family') == 'matched':
        w = matched.make_matched(**p['matched'])
    elif p.get('family') == 'forage':                 # Part 4, N4 to N7: episodes come from a store
        from project7_retention import forage
        yoked = bool(p.get('yoked_needs', False))
        w, store = forage.from_document({k: v for k, v in p.items() if k != 'yoked_needs'}, store_root or '')
        w.yoked_needs = yoked
        w.forage_store, w.burn_in, w.name = store, 500, document.get('tag', 'forage')
        w.entry_params = dict(p)                      # with channels, invisible and store name; params is hashed
    elif p.get('family') == 'ridged':                 # Part 2, G6: terrain.make_ridged
        from project7_retention.pomdp import terrain
        p.pop('family')
        w = terrain.make_ridged(**p)
    elif p.get('family') == 'compartments':           # Part 4 N2, Part 5 A2: layouts.make_compartments
        p.pop('family')
        w = layouts.make_compartments(**p)
    else:
        w = layouts.make(p.pop('family'), **p)
    if 'spec_hash' in document and w.spec_hash() != document['spec_hash']:
        raise ValueError(f'{document.get("tag", w.name)}: rebuilt spec_hash {w.spec_hash()} differs from '
                         f'the prediction file {document["spec_hash"]}')
    return w


def training_blocks(path: str, tags=None) -> dict:
    """tag -> the entry's `training` block (a dict), or None for an entry without one."""
    import json
    entries = json.load(open(path))['entries']
    return {t: entries[t].get('training') for t in (list(entries) if tags is None else tags)}


def worlds_from_predictions(path: str, tags=None, store_root: str | None = None) -> dict:
    """tag -> World for the entries of a prediction file (all, or `tags`)."""
    import json
    entries = json.load(open(path))['entries']
    tags = list(entries) if tags is None else list(tags)
    return {t: world_from_entry(entries[t]['document'], store_root) for t in tags}
