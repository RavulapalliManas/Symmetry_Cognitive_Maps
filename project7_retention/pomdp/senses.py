"""Non-visual senses of the gridworld: touch, room odour with a lingering trace, noisy self-motion.

The senses differ in the three things channels.py names, and each function states them:

  sense         depends on                  informative when                    precision of one observation
  touch         pose                        a surface is within `reach` cells   Gaussian `sigma` per dimension
  odour         the sensor content, a       on a sniff, in a marked cell and    `p_sniff`, `confusion`
                latent that is not a        for `trace_steps` steps after it
                function of pose
  self-motion   the action taken            every step                          `eps` (or `flip`)

Every emission model is an exact table, because the filter of model.py multiplies likelihoods.
A sensor with memory (the odour trace) makes the emission depend on the recent past, so
`with_odour` returns a world with more Markov states instead of a channel on the old states.

`without` switches one sense off and `degraded` replaces it by a noisier copy. Both return a new
World and record the change in `params`, so `spec_hash` tells the worlds apart.

Memory: `touch` holds an N x (3 to 6) float64 table. `with_odour` holds at most
N x (1 + M x (1 + trace_steps)) states (see its docstring for the numbers).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.sparse as sp

from project7_retention.pomdp.channels import ActionCategorical, CategoricalChannel, TableChannel, speed_bit
from project7_retention.pomdp.model import Latent, World

# heading -> (dcol, drow); 0=E 1=S 2=W 3=N. A copy of policies.STEP (tests pin the two together):
# importing policies would pull MiniGrid into a module that needs only the tables.
STEP = ((1, 0), (0, 1), (-1, 0), (0, -1))


# ---------------------------------------------------------------- touch
def touch(world: World, texture: dict | None = None, slope: dict | None = None, sigma: float = 0.0,
          reach: int = 1, depends_on: tuple = ('pose',), predicted: bool = True) -> TableChannel:
    """Whiskers: surfaces within `reach` cells, the floor under the agent, in the egocentric frame.

    Mean per state, in this order:
      contact ahead, left, right   1.0 when any of the `reach` nearest cells in that direction is
                                   not passable, else 0.0. Passable cells are the (col, row) in
                                   `world.pose`. Right of heading h is heading h + 1 (MiniGrid).
      texture (when given)         texture[(col, row)] of the current cell; a missing cell is 0.
      slope (when given)           two dimensions. slope[(col, row)] = (dcol, drow) is the height
                                   gradient of the cell (it points uphill); a missing cell is flat.
                                   The channel reports its component along the heading and its
                                   component to the right of the heading, so both change sign when
                                   the heading reverses.
    Gaussian noise `sigma` on every dimension. The emission is a function of pose only, and is
    informative about position only where walls, texture or slope differ: two cells with the
    same wall configuration emit the same contact bits. `depends_on` defaults to ('pose',); a
    caller whose registry holds a latent that the texture or slope separates names it there.
    `predicted` (added 2026-11-20, default True as before) sets whether the network predicts the
    channel; False makes it an input only.
    """
    if reach < 1:
        raise ValueError('reach must be >= 1')
    free = {(int(c), int(r)) for c, r in world.pose[:, :2]}
    rows = []
    for c, r, h in world.pose.tolist():
        ahead, left, right = STEP[h], STEP[(h - 1) % 4], STEP[(h + 1) % 4]
        row = [float(any((c + j * dc, r + j * dr) not in free for j in range(1, reach + 1)))
               for dc, dr in (ahead, left, right)]
        if texture is not None:
            row.append(float(texture.get((c, r), 0.0)))
        if slope is not None:
            gc, gr = slope.get((c, r), (0.0, 0.0))
            row += [gc * ahead[0] + gr * ahead[1], gc * right[0] + gr * right[1]]
        rows.append(row)
    # + 0.0 turns -0.0 into 0.0: TableChannel matches noise-free observations by their bytes.
    return TableChannel('touch', np.array(rows, np.float64) + 0.0, sigma, depends_on=tuple(depends_on),
                        predicted=bool(predicted))


# ---------------------------------------------------------------- odour
def lift(channel, orig: np.ndarray):
    """The same channel on a world whose state i stands for the old state orig[i]."""
    if isinstance(channel, TableChannel):
        return TableChannel(channel.name, channel.mean()[orig], channel.sigma, channel.depends_on,
                            channel.predicted)
    if isinstance(channel, CategoricalChannel):
        return CategoricalChannel(channel.name, channel.P[orig], channel.depends_on, channel.predicted)
    raise TypeError(f'{channel.name}: cannot lift a {type(channel).__name__}')


def _entries(T: sp.csr_matrix, s: np.ndarray):
    """Stored entries of the rows s of a CSR matrix: (position in s, column, value)."""
    n = np.diff(T.indptr)[s]
    k = np.repeat(T.indptr[s], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    keep = T.data[k] != 0
    return np.repeat(np.arange(len(s)), n)[keep], T.indices[k][keep], T.data[k][keep]


def _own_odours(label: np.ndarray, mark: np.ndarray, K: int):
    """(K,) the own odour of each value of a latent, -1 for a value with no marked cell. None
    when the marks define none: the marked cells of some value carry two odours, or two values
    share an odour. label (N,) value index, mark (N,) odour id of the state's cell or -1."""
    pairs = np.unique(np.stack([label[mark >= 0], mark[mark >= 0]], 1), axis=0)
    if any(len(np.unique(col)) < len(pairs) for col in pairs.T):
        return None
    own = np.full(K, -1, np.int64)
    own[pairs[:, 0]] = pairs[:, 1]
    return own


def with_odour(world: World, marks: dict, p_sniff: float = 0.3, confusion: float = 0.1,
               trace_steps: int = 5, name: str = 'odour', predicted: bool = False) -> World:
    """The world with an odour sensor that has memory.

    marks: (col, row) -> odour id in 0..M-1 for the marked cells (M = largest id + 1).

    Sensor content, a deterministic function of the path. In a marked cell the sensor holds that
    cell's odour. After a step into an unmarked cell it keeps the last odour for `trace_steps`
    more steps, then holds nothing. Every step counts, a turn or a stop included. A step into a
    marked cell replaces the content at once.

    Encoding. A new Markov state is (old state, content code), with W = trace_steps + 1 and
        code 0                 nothing
        code 1 + k W + r       odour k; r = 0 in a marked cell now; r = 1..trace_steps is the
                               number of steps the trace still lasts, the current step included
                               (r = trace_steps on the first step outside, r = 1 on the last).
    Only pairs reachable from the support of `start` are kept, ordered by (old state, code). An
    old state that the start distribution cannot reach is dropped: it has probability zero at
    every step. `held_odour` decodes the content.

    Registry. The content is a hidden variable that is not a function of pose, so it enters the
    registry as the latent `<name>_trace`: label = content code, base = old state index. That
    base is the projection to the old chain. Its dynamics are 'sensor_memory': the update is
    deterministic given the move.

    Emission: a CategoricalChannel with M + 1 symbols, symbol k = odour k and symbol M = 'none'.
    With probability `p_sniff` the agent sniffs. A sniff with odour k held reports k with
    probability 1 - confusion and each other odour with probability confusion / (M - 1); when
    M = 1 it reports 'none' with probability confusion. A sniff with nothing held, and every step
    without a sniff, reports 'none'. The emission depends on the content only:
    depends_on = ('<name>_trace',). `predicted` is False unless the argument `predicted` (added
    2026-11-20) is True; params records it only when True.

    Carried over, lifted to the new states: every transition, `start` (a start state holds what
    its cell implies, with no trace), `pose`, every channel (`lift`), the action channels, and
    every latent. `legacy_start` stays True only when the state order is unchanged.

    Twin states. A lifted latent keeps `label` of the old state. Two new states share a `base`
    class when their old states share one and their sensor contents correspond. Two contents
    correspond when neither is a trace (each then holds what its own cell implies: that cell's
    odour, or nothing in an unmarked cell), or when both are traces with the same r that
    correspond under the latent. Which traces correspond depends on the latent:
      own-odour rule   Used when the marks define an own odour per value of the latent: the
                       marked cells of each value carry one odour, and no two values share an
                       odour (`_own_odours`; a value with no marked cell has no own odour). The
                       odour is then implied by the value, so a trace is mapped through the twin
                       relation: two traces correspond when each is the own odour of its own
                       state's value, or when both are the same odour and it is the own odour of
                       neither. The twin of "arm A, trace of odour A" is "arm B, trace of odour
                       B", and a reset of the latent erases what the sensor holds about it.
      same-trace rule  Used otherwise (two values share an odour, or a value's cells carry two):
                       two traces correspond when they are the same odour. A trace is then
                       memory that the twin relation does not map; where the twin state is
                       unreachable the class has one member and a reset leaves the belief there.
    Under either rule a trace and a content that is not a trace never correspond.

    Memory: the new N is at most N x (1 + M x (1 + trace_steps)); a marked cell keeps one content.
    The construction holds one bool and one int64 per (old state, code). For N = 3,000, M = 2 and
    trace_steps = 5 that is at most 39,000 states, and a lifted 147-dimension view table is at
    most 39,000 x 147 x 8 bytes = 46 MB.
    """
    latent = f'{name}_trace'
    if name in world.channels or latent in world.latents:
        raise ValueError(f'the world already has {name!r} or {latent!r}')
    if not (0 <= p_sniff <= 1 and 0 <= confusion <= 1) or trace_steps < 0:
        raise ValueError('p_sniff and confusion must be in [0, 1], trace_steps >= 0')
    cells = [(int(c), int(r)) for c, r in world.pose[:, :2]]
    if set(marks) - set(cells) or any(k < 0 for k in marks.values()):
        raise ValueError('marks must map cells of the world to odour ids >= 0')
    mark = np.array([marks.get(cell, -1) for cell in cells], np.int64)
    N, M, W = world.N, max(marks.values(), default=-1) + 1, trace_steps + 1
    C = 1 + M * W
    code = np.arange(C)
    r = np.where(code > 0, (code - 1) % W, 0)
    decay = np.where(r == 0, code + trace_steps, code - 1)     # content after a step into an unmarked cell
    decay[(r == 1) | (code == 0) | (trace_steps == 0)] = 0
    enter = np.where(mark >= 0, 1 + mark * W, 0)               # content a cell implies, with no trace

    def after(content, nxt):
        return np.where(mark[nxt] >= 0, enter[nxt], decay[content])

    union = sum(world.transition).tocsr()
    reach = np.zeros((N, C), bool)
    s = np.flatnonzero(world.start > 0)
    c = enter[s]
    while len(s):
        reach[s, c] = True
        i, nxt, _ = _entries(union, s)
        new = np.unique(nxt * C + after(c[i], nxt))
        s, c = np.divmod(new[~reach.ravel()[new]], C)
    orig, content = np.nonzero(reach)
    n_new = len(orig)
    pos = np.full((N, C), -1, np.int64)
    pos[orig, content] = np.arange(n_new)

    def lift_transition(T):
        i, nxt, p = _entries(T, orig)
        return sp.csr_matrix((p, (i, pos[nxt, after(content[i], nxt)])), shape=(n_new, n_new))

    start = np.zeros(n_new)
    live = np.flatnonzero(world.start > 0)
    start[pos[live, enter[live]]] = world.start[live]

    held, left = np.where(code > 0, (code - 1) // W, -1)[content], r[content]

    def lift_latent(lat):
        own = _own_odours(lat.label, mark, lat.K)
        trace = held if own is None else np.where(held == own[lat.label[orig]], M, held)   # M: 'own'
        key = np.stack([lat.base[orig], left, np.where(left > 0, trace, 0)], 1)
        return replace(lat, label=lat.label[orig],
                       base=np.unique(key, axis=0, return_inverse=True)[1].ravel())

    latents = {n: lift_latent(lat) for n, lat in world.latents.items()}
    values = ('none',) + tuple(f'odour{k}' + (f'-{j}' if j else '') for k in range(M) for j in range(W))
    latents[latent] = Latent(latent, values, content, orig, 'sensor_memory',
                             note='odour sensor content; deterministic given the move; base = old state')

    E = np.zeros((C, M + 1))
    E[0, M] = 1.0
    for k in range(M):
        rows = slice(1 + k * W, 1 + (k + 1) * W)
        E[rows, :M] = p_sniff * confusion / (M - 1) if M > 1 else 0.0
        E[rows, k] = p_sniff * (1.0 - confusion)
        E[rows, M] = 1.0 - p_sniff + (p_sniff * confusion if M == 1 else 0.0)
    channels = {n: lift(ch, orig) for n, ch in world.channels.items()}
    channels[name] = CategoricalChannel(name, E[content], depends_on=(latent,), predicted=bool(predicted))

    record = dict(marks=sorted([int(col), int(row), int(k)] for (col, row), k in marks.items()),
                  p_sniff=p_sniff, confusion=confusion, trace_steps=trace_steps)
    if predicted:                     # recorded only when set, so a world built before it existed keeps its hash
        record['predicted'] = True
    return replace(world, params={**world.params, name: record},
                   transition=[lift_transition(T) for T in world.transition], start=start,
                   pose=world.pose[orig], latents=latents, channels=channels,
                   action_channels=dict(world.action_channels),
                   legacy_start=bool(world.legacy_start and np.array_equal(orig, np.arange(N))))


def held_odour(world: World, name: str = 'odour'):
    """(held (N,), remaining (N,)) of a `with_odour` world: the odour id the sensor holds at each
    state (-1 = nothing) and r of the encoding (0 in a marked cell, or the steps the trace still
    lasts)."""
    W = world.params[name]['trace_steps'] + 1
    code = world.latents[f'{name}_trace'].label
    return np.where(code > 0, (code - 1) // W, -1), np.where(code > 0, (code - 1) % W, 0)


# ---------------------------------------------------------------- self-motion
def self_motion(n_actions: int = 4, eps: float = 0.0, name: str = 'self_motion') -> ActionCategorical:
    """Efference copy of the action identity with confusion: the true action with probability
    1 - eps, each other action with probability eps / (A - 1). Present at every step; with
    eps > 0 the dead-reckoned pose drifts.

    This is the discrete counterpart of multiplicative velocity noise, which belongs to the
    continuous arena: here an action is a symbol, so its noise is a confusion matrix."""
    C = np.full((n_actions, n_actions), eps / max(n_actions - 1, 1))
    np.fill_diagonal(C, 1.0 - eps)
    return ActionCategorical(name, C)


def noisy_speed_bit(flip: float = 0.0, n_actions: int = 4, forward: int = 2) -> ActionCategorical:
    """The paper's speed bit (channels.speed_bit) reported wrongly with probability `flip`.
    flip = 0 is the paper's table exactly. Like `self_motion`, the discrete counterpart of
    multiplicative velocity noise, which belongs to the continuous arena."""
    C = speed_bit(n_actions, forward).C
    return ActionCategorical('speed', (1.0 - flip) * C + flip * C[:, ::-1])


# ---------------------------------------------------------------- switching and degrading
def without(world: World, name: str) -> World:
    """The world with one state or action channel removed. The process is unchanged: after
    `without(w, 'odour')` the sensor states of `with_odour` remain, the agent no longer reads
    them. params['without'] lists the removed channels."""
    kind = 'channels' if name in world.channels else 'action_channels'
    kept = {n: ch for n, ch in getattr(world, kind).items() if n != name}
    if len(kept) == len(getattr(world, kind)):
        raise KeyError(f'no channel named {name!r}')
    params = {**world.params, 'without': [*world.params.get('without', []), name]}
    return replace(world, params=params, **{kind: kept})


def degraded(world: World, name: str, **knobs) -> World:
    """The world with one channel replaced by a copy with new noise. One knob per channel type:

      TableChannel                           sigma: the new Gaussian standard deviation. It
                                             replaces the old sigma.
      CategoricalChannel, ActionCategorical  mix in [0, 1]: with probability `mix` the symbol is
                                             replaced by one drawn uniformly from the M symbols,
                                             table' = (1 - mix) table + mix / M. It compounds
                                             with the noise already in the table; mix = 1 carries
                                             no information. To change p_sniff, confusion, eps or
                                             flip themselves, rebuild the channel.
    params['degraded'] lists every (name, knobs) applied, in order."""
    state = name in world.channels
    ch = world.channels[name] if state else world.action_channels[name]
    if isinstance(ch, TableChannel) and set(knobs) == {'sigma'}:
        new = ch.with_sigma(knobs['sigma'])
    elif isinstance(ch, (CategoricalChannel, ActionCategorical)) and set(knobs) == {'mix'}:
        mix = knobs['mix']
        if not 0 <= mix <= 1:
            raise ValueError('mix must be in [0, 1]')
        table = ch.P if state else ch.C
        table = (1.0 - mix) * table + mix / table.shape[1]
        new = (CategoricalChannel(name, table, ch.depends_on, ch.predicted) if state
               else ActionCategorical(name, table))
    else:
        raise TypeError(f'{name}: a {type(ch).__name__} has no knobs {sorted(knobs)}')
    kind = 'channels' if state else 'action_channels'
    params = {**world.params, 'degraded': [*world.params.get('degraded', []), [name, knobs]]}
    return replace(world, params=params, **{kind: {**getattr(world, kind), name: new}})
