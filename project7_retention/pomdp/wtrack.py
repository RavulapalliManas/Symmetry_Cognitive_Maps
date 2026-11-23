"""Twin of the continuous-alternation W-track of DANDI 000447 (Tang, Shin, Jadhav 2023, Cell Rep 42:112246): three
parallel arms joined at one end by a connector, a well at the free end of each arm, mirror-symmetric outer arms.
Design source: project5_symmetry/Report/CITATION_PROVENANCE.md, entry "Region-wise comparison: DANDI 000447 and the
W-track twin (added 2026-11-22)". No network is trained here.

    WTrackArena(arm, spacing)    the corridor layout (MiniGrid, plain floor and walls, 7 x 7 egocentric view)
    make_wtrack(...)             one World; Markov state = (pose, trial phase)
    WTrackAlternation(world)     the task's alternation policy, Markov in the world state (probs exists)
    sample_paths(world, policy, n, T, seed)
    segment_table(world)         per state: segment (stem, conn_L, conn_R, arm_L, arm_R) and distance from its start

Scale. One cell is 10 cm (rodent.CELL). The animals' fitted tracks (dandi447 + measures.geometry, 15 run epochs) have
arms of 74 to 88 cm and outer wells about 40 cm from the centre well; ARM = 8 cells and SPACING = 4 cells. Rows 1..ARM
hold the arms (row 1 = the wells), row ARM + 1 the connector; columns m + 1, m + 1 + SPACING and m + 1 + 2 SPACING the
left, centre and right arms, with a wall margin m = VIEW // 2 so that no view of an outer arm reaches the grid edge
(without it the left arm's view showed out-of-grid cells where the right arm's showed walls). The layout is invariant under the mirror about the centre column.

Trial phase (the four trajectory types of the paper): OUT_L, IN_L, OUT_R, IN_R, each with a target well (L, C, R, C).
Entering the target well advances the phase: OUT_L -> IN_L -> OUT_R -> IN_R -> OUT_L. At the centre well the next
outbound side is the correct one (opposite to the last outer arm) with probability 1 - `error`, else the same side
(the rats' errors; `error` = 0 is perfect alternation). The phase is in the Markov state because the policy acts on
it; the policy is then Markov in the full state and the oracle can use `WTrackAlternation.probs`.

Latents.
  trajectory   the phase (4 values); base = pose, so its twins are the same pose in another phase. The views never
               depend on the phase: on the stem, the trajectory type is known only from history (the last outer arm
               for inbound runs; the last outer arm and the alternation rule for outbound runs).
  arm_side     L, R or outside. A state on the left arm (rows 1..ARM, column 1) and its translate on the right arm
               (same row and heading, phase with L and R exchanged) are twins; every other state is a singleton.
               Twin views on the arms are equal unless the 7 x 7 view window holds a connector cell, where the corridor
               turns toward the centre (east on the left arm, west on the right): those views are mirror images, not
               copies (tested).

Channels: vision (the 147-value view / 255, predicted; `vision_sigma` noise), hd (layouts.hd_channel: 'full' stands in
for the room's distal cues, 'const' for none), speed (the efference bit of the paper's walk).

Deviations from the task (each a choice of ours): the rat's speed, pauses and head scans are reduced to a pause
probability `p_pause` per step (action stop); the walk between wells is a shortest path (ties split evenly); there is
no reward signal and no well marker (the wells are the dead ends); the policy key is the Markov state index, not the
pose, because the goal is part of the state (policies.py keys on pose only).
"""
from __future__ import annotations

import functools
from collections import deque

import numpy as np
import scipy.sparse as sp

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.arena import PixelObsWrapper, SymmetryArena
from project7_retention.pomdp.channels import TableChannel, speed_bit
from project7_retention.pomdp.layouts import ACTIONS, HD, POSE, VIEW, hd_channel
from project7_retention.pomdp.model import Latent, World

ARM, SPACING = 8, 4
PHASES = ('OUT_L', 'IN_L', 'OUT_R', 'IN_R')
TARGET = ('L', 'C', 'R', 'C')
NEXT = {0: ((1, 1.0),), 2: ((3, 1.0),)}          # OUT_* -> IN_* on entering the outer well
SEGS = ('stem', 'conn_L', 'conn_R', 'arm_L', 'arm_R')
LEFT, RIGHT, FORWARD, STOP = 0, 1, 2, 3


class WTrackArena(SymmetryArena):
    def __init__(self, arm: int = ARM, spacing: int = SPACING, F: int = VIEW):
        self.arm, self.spacing = int(arm), int(spacing)
        m = F // 2                                    # wall margin: no view of an outer arm reaches the grid edge
        self.cols = dict(L=1 + m, C=1 + m + self.spacing, R=1 + m + 2 * self.spacing)
        self.bottom = self.arm + 1
        self.wells = {k: (1, c) for k, c in self.cols.items()}                       # (row, col)
        self.arms = {k: {(r, c) for r in range(1, self.arm + 1)} for k, c in self.cols.items()}
        self.connector = {(self.bottom, c) for c in range(self.cols['L'], self.cols['R'] + 1)}
        self.passable = set().union(*self.arms.values()) | self.connector
        super().__init__(shape='square', size=max(self.bottom, 2 * self.spacing + 1 + 2 * m), U=0, F=F, seed=0,
                         use_landmarks=True, symmetry_condition=None)

    def _is_passable(self, row: int, col: int) -> bool:
        return (row, col) in self.passable

    def _get_landmark_tiles(self) -> dict:
        return {}


@functools.lru_cache(maxsize=4)
def _tables(arm, spacing):
    return ce.build_world(PixelObsWrapper(WTrackArena(arm, spacing), tile_size=1))


def _phase_next(ph: int, error: float):
    if ph in NEXT:
        return NEXT[ph]
    correct, wrong = (2, 0) if ph == 1 else (0, 2)          # after IN_L the correct outbound side is R
    return ((correct, 1.0 - error), (wrong, error)) if error > 0 else ((correct, 1.0),)


def make_wtrack(arm: int = ARM, spacing: int = SPACING, error: float = 0.0, hd: str = 'full', hd_noise: float = 0.0,
                vision_sigma: float = 0.0, seed: int = 0) -> World:
    if hd not in HD:
        raise ValueError(f'hd must be one of {HD}')
    if not 0 <= error < 1:
        raise ValueError('error must be in [0, 1)')
    W = _tables(int(arm), int(spacing))
    inner, S, nxt = W['inner'], W['states'], W['nxt']
    n = len(S)
    cell_rc = [(int(r), int(c)) for c, r, _ in S]
    well_of = {rc: k for k, rc in inner.wells.items()}
    N = 4 * n
    trans = []
    for a in range(len(ACTIONS)):
        rows, cols, vals = [], [], []
        for ph in range(4):
            for p in range(n):
                q = int(nxt[a, p])
                if well_of.get(cell_rc[q]) == TARGET[ph]:
                    for ph2, w in _phase_next(ph, float(error)):
                        rows.append(ph * n + p); cols.append(ph2 * n + q); vals.append(w)
                else:
                    rows.append(ph * n + p); cols.append(ph * n + q); vals.append(1.0)
        trans.append(sp.csr_matrix((vals, (rows, cols)), shape=(N, N)))
    start = np.zeros(N)
    c_well = [p for p in range(n) if cell_rc[p] == inner.wells['C']]
    for ph in (0, 2):
        start[[ph * n + p for p in c_well]] = 0.5 / len(c_well)
    phase = np.repeat(np.arange(4), n)
    pose_id = np.tile(np.arange(n), 4)
    pose = np.tile(S, (4, 1))
    # arm_side: left-arm states and their right-arm translates with L <-> R phases
    swap = np.array([2, 3, 0, 1])
    index = W['index']
    side = np.full(N, 2)
    base = np.arange(N)
    for p, (c, r, h) in enumerate(S):
        if (int(r), int(c)) in inner.arms['L']:
            q = index[(int(c) + 2 * inner.spacing, int(r), int(h))]
            for ph in range(4):
                side[ph * n + p] = 0
                side[swap[ph] * n + q] = 1
                base[swap[ph] * n + q] = ph * n + p
    base = np.unique(base, return_inverse=True)[1].ravel()
    latents = {'trajectory': Latent('trajectory', PHASES, phase.astype(np.int64), pose_id.astype(np.int64),
                                    'changes_at_doorway', 'advances on entering the target well; the outbound side is '
                                    f'chosen at the centre well (error {error})'),
               'arm_side': Latent('arm_side', ('L', 'R', 'outside'), side.astype(np.int64), base.astype(np.int64),
                                  POSE, 'twin = the translate on the other outer arm, phase L <-> R')}
    vis = np.tile(W['obs'] / 255.0, (4, 1))
    channels = {'vision': TableChannel('vision', vis, float(vision_sigma), ('pose',), True),
                'hd': hd_channel(pose[:, 2].copy(), hd, float(hd_noise))}
    params = dict(family='wtrack', arm=int(arm), spacing=int(spacing), error=float(error), hd=hd,
                  hd_noise=float(hd_noise), vision_sigma=float(vision_sigma), seed=int(seed))
    w = World(name=f'wtrack(error={error}, hd={hd})', params=params, actions=ACTIONS, transition=trans, start=start,
              pose=pose, latents=latents, channels=channels, action_channels={'speed': speed_bit()},
              legacy_start=False)
    w.tables = dict(n_pose=n, phase=phase, pose_id=pose_id, inner=inner, nxt=nxt, cell_rc=cell_rc)
    return w


def segment_table(world: World):
    """Per state: segment index into SEGS (the stem includes the centre junction, an outer arm its corner) and the
    distance in cells from the segment start, as in measures.linearize: the stem from the centre well (row - 1), the
    arms from their junction (bottom - row), the connectors from the centre junction."""
    inner = world.tables['inner']
    seg, dist = np.full(world.N, -1), np.zeros(world.N)
    for i, (c, r, _) in enumerate(world.pose):
        c, r = int(c), int(r)
        if c == inner.cols['C'] and r <= inner.bottom:
            seg[i], dist[i] = 0, r - 1
        elif c == inner.cols['L'] and r <= inner.bottom:
            seg[i], dist[i] = 3, inner.bottom - r
        elif c == inner.cols['R'] and r <= inner.bottom:
            seg[i], dist[i] = 4, inner.bottom - r
        elif r == inner.bottom:
            seg[i], dist[i] = (1, inner.cols['C'] - c) if c < inner.cols['C'] else (2, c - inner.cols['C'])
    return seg, dist


class WTrackAlternation:
    """Shortest path to the phase's target well; with probability `p_pause` the action is stop instead."""

    def __init__(self, world: World, p_pause: float = 0.1):
        self.world, self.p_pause = world, float(p_pause)
        self.name = f'wtrack_alternation_pause{self.p_pause:g}'
        t = world.tables
        n, nxt, inner = t['n_pose'], t['nxt'], t['inner']
        dist = {}
        for k, rc in inner.wells.items():
            back = [[] for _ in range(n)]
            for a in (LEFT, RIGHT, FORWARD):
                for i, j in enumerate(nxt[a]):
                    if i != j:
                        back[int(j)].append(i)
            d = np.full(n, 10 ** 9)
            q = deque([p for p in range(n) if t['cell_rc'][p] == rc])
            d[list(q)] = 0
            while q:
                j = q.popleft()
                for i in back[j]:
                    if d[i] > d[j] + 1:
                        d[i] = d[j] + 1
                        q.append(i)
            dist[k] = d
        P = np.zeros((world.N, world.A))
        for ph in range(4):
            d = dist[TARGET[ph]]
            for p in range(n):
                opts = [(d[nxt[a, p]], a) for a in (LEFT, RIGHT, FORWARD)]
                best = min(o[0] for o in opts)
                moves = [a for v, a in opts if v == best]
                P[ph * n + p, moves] = (1 - self.p_pause) / len(moves)
                P[ph * n + p, STOP] += self.p_pause
        self._probs = P

    def probs(self, world=None) -> np.ndarray:
        return self._probs

    def begin(self, rng, T):
        pass

    def act(self, t, s, rng):
        return int(rng.choice(self._probs.shape[1], p=self._probs[s]))


def sample_paths(world: World, policy, n: int, T: int, seed: int):
    """n paths of T steps; path j uses default_rng([seed, j]) (generate.PathSet's rule). The policy is given the
    Markov state index."""
    st = np.empty((n, T + 1), np.int32)
    ac = np.empty((n, T), np.int8)
    for j in range(n):
        rng = np.random.default_rng([seed, j])
        policy.begin(rng, T)
        s = world.sample_start(rng)
        st[j, 0] = s
        for t in range(T):
            a = policy.act(t, s, rng)
            ac[j, t] = a
            s = world.step(s, a, rng)
            st[j, t + 1] = s
    return st, ac
