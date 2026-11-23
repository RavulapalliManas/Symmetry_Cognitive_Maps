"""Part 5 twins beyond layouts.py: radial compartments (A2), the compartment odour (A2, proposed experiment),
four connected rooms (A4) and the cue-delay track (A3). Design numbers and their sources:
project5_symmetry/Report/CITATION_PROVENANCE.md, sections "Twin worlds A1 and A2" and "Part 5 twins A2-A4".

    make_radial_compartments(...)   four identical compartments rotated by 90 degrees around a common hub
    make_compartments_odour(...)    parallel compartments; each compartment's floor carries an odour that is
                                    sniffed and predicted (identity: one odour per compartment; shared: one
                                    odour in all, the control)
    make_four_rooms(...)            Duvelle et al. 2021: four identical boxes in a square, four doors, dummy doors
    make_cue_delay_track(...)       Sun et al. 2025: the paper's 10-cm symbol sequence, the grey segments lengthened

FAMILIES maps a `params['family']` to its builder; layouts.make dispatches to it, so
training.bridge.world_from_entry rebuilds every twin from a prediction-file entry.

Deviations from the papers (each recorded in the provenance section):
  * radial: Grieves et al. used 60 degrees off a common corridor; a gridworld holds only 90 degree turns, so the
    compartments sit at 0, 90, 180 and 270 degrees around a 3 x 3 hub.
  * four rooms: 60 cm boxes become 5 x 5 cells (odd, so a door can sit at the middle of each wall and the box is
    symmetric under the quarter turn); the distal cues of the room (one distinct cue on each wall) enter as the
    allocentric heading signal they give ('full'); without distal cues the heading signal is uninformative
    ('const'). The gridworld cues carry no parallax.
  * cue-delay track: the paper's RNN symbol sequence, one bin per 10 cm, teleport as one bin; trial types drawn
    with probability 1/2 each (the paper limits repeats to 3, not modelled).
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp
from minigrid.core.world_object import Floor

from project5_symmetry.analysis import ceiling_exact as ce
from project5_symmetry.environments.arena import PixelObsWrapper, SymmetryArena
from project7_retention.pomdp import senses
from project7_retention.pomdp.channels import TableChannel, speed_bit
from project7_retention.pomdp.layouts import (ACTIONS, HD, POSE, VIEW, hd_channel, make_compartments, varies)
from project7_retention.pomdp.model import Latent, World


def _orbit_latent(name, S, index, which, n_values, image, note):
    """A latent whose twin classes are orbits: `which[i]` < n_values names the copy that state i is in,
    `image(c, r, h, k)` maps a state of copy k to its copy-0 member. Other states are singletons."""
    N = len(S)
    base = np.arange(N)
    for i in np.flatnonzero(which < n_values):
        c, r, h = (int(x) for x in S[i])
        base[i] = index[image(c, r, h, int(which[i]))]
    base = np.unique(base, return_inverse=True)[1].ravel()
    values = tuple(str(k + 1) for k in range(n_values)) + ('outside',)
    return Latent(name, values, which.astype(np.int64), base, POSE, note)


def _grid_world(W, name, params, latents_extra, hd, hd_noise, vision_sigma):
    S, nxt, N = W['states'], W['nxt'], W['N']
    cell, h, rows = np.arange(N) // 4, S[:, 2].copy(), np.arange(N)
    cells = tuple((int(c), int(r)) for c, r in S[::4, :2])
    latents = {'position': Latent('position', cells, cell, h, POSE),
               'heading': Latent('heading', ('E', 'S', 'W', 'N'), h, cell, POSE), **latents_extra}
    mean = W['obs'] / 255.0
    twins = tuple(k for k in latents_extra if varies(mean, latents_extra[k].base))
    channels = {'vision': TableChannel('vision', mean, float(vision_sigma), ('pose', *twins), True),
                'hd': hd_channel(h, hd, float(hd_noise))}
    return World(name=name, params=params, actions=ACTIONS,
                 transition=[sp.csr_matrix((np.ones(N), (rows, nxt[a])), shape=(N, N)) for a in range(4)],
                 start=np.full(N, 1.0 / N), pose=S.copy(), latents=latents, channels=channels,
                 action_channels={'speed': speed_bit()}, legacy_start=True)


# ---------------------------------------------------------------- A2 radial compartments
class RadialArena(SymmetryArena):
    """Four compartments (`width` x `depth`, a one-cell doorway in the middle of the hub-facing wall) at the
    end of four `arm`-cell arms from a 3 x 3 hub; the layout is invariant under the quarter turn about the hub
    centre. Plain floor and walls."""

    def __init__(self, width: int = 3, depth: int = 4, arm: int = 2, F: int = VIEW):
        if width % 2 == 0:
            raise ValueError('width must be odd so the doorway is centred')
        self.cw, self.cd, self.arm = int(width), int(depth), int(arm)
        R = 2 + self.arm + self.cd                    # rows from the centre to the far compartment wall
        self.c0 = R + 1                               # centre (row = col), 1-indexed interior
        half = self.cw // 2
        north = {(self.c0 + dr, self.c0 + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)}      # hub
        north |= {(self.c0 - 1 - j, self.c0) for j in range(1, self.arm + 1)}              # arm
        door = (self.c0 - 2 - self.arm, self.c0)
        comp = {(self.c0 - 3 - self.arm - d, self.c0 + dc) for d in range(self.cd) for dc in range(-half, half + 1)}
        self.compartments = [set() for _ in range(4)]
        self.passable = set()
        for k in range(4):
            rot = lambda rc, k=k: self._rot(rc, k)
            self.compartments[k] = {rot(x) for x in comp | {door}}
            self.passable |= {rot(x) for x in north | comp | {door}}
        super().__init__(shape='square', size=2 * R + 1, U=0, F=F, seed=0, use_landmarks=True,
                         symmetry_condition=None)

    def _rot(self, rc, k):
        """(row, col) turned k quarter turns clockwise (on screen) about the centre."""
        r, c = rc
        for _ in range(k % 4):
            y, x = r - self.c0, c - self.c0
            r, c = self.c0 + x, self.c0 - y
        return r, c

    def _is_passable(self, row: int, col: int) -> bool:
        return (row, col) in self.passable

    def _get_landmark_tiles(self) -> dict:
        return {}


@functools.lru_cache(maxsize=4)
def _radial_tables(width, depth, arm):
    return ce.build_world(PixelObsWrapper(RadialArena(width, depth, arm), tile_size=1))


def make_radial_compartments(width: int = 3, depth: int = 4, arm: int = 2, hd: str = 'full', hd_noise: float = 0.0,
                             vision_sigma: float = 0.0, seed: int = 0) -> World:
    """Twin A2, radial arrangement. Latent `compartment` ('1'..'4', 'outside'): a compartment state (interior
    or doorway) and its images under the quarter turns form one twin class; the turn adds one to the heading
    per quarter, so a head-direction signal tells the twins apart and an uninformative one ('const') does not.
    Views of twins are equal (the layout is C4-invariant and plain). N = 4 x cells."""
    if hd not in HD:
        raise ValueError(f'hd must be one of {HD}')
    W = _radial_tables(int(width), int(depth), int(arm))
    inner, S = W['inner'], W['states']
    which = np.full(len(S), 4)
    for k, comp in enumerate(inner.compartments):
        which[[i for i, (c, r, _) in enumerate(S) if (int(r), int(c)) in comp]] = k

    def image(c, r, h, k):                      # back to compartment 0: k quarter turns anticlockwise
        r2, c2 = inner._rot((r, c), (4 - k) % 4)
        return (c2, r2, (h - k) % 4)
    lat = _orbit_latent('compartment', S, W['index'], which, 4, image,
                        'twin is the image under quarter turns about the hub; the hub and arms are singletons')
    params = dict(family='radial_compartments', width=int(width), depth=int(depth), arm=int(arm), hd=hd,
                  hd_noise=float(hd_noise), vision_sigma=float(vision_sigma), seed=int(seed))
    return _grid_world(W, f'radial_compartments(hd={hd})', params, {'compartment': lat}, hd, hd_noise, vision_sigma)


# ---------------------------------------------------------------- A2 the proposed odour experiment
def make_compartments_odour(odour: str = 'identity', p_sniff: float = 0.3, confusion: float = 0.1,
                            trace_steps: int = 5, hd: str = 'full', **kw) -> World:
    """The parallel compartments with an odour on the floor of every compartment interior, sniffed with
    probability `p_sniff`, held as a trace for `trace_steps` steps after leaving, and PREDICTED by the network
    (senses.with_odour, predicted=True). odour = 'identity': compartment k carries odour k, so the next sniff
    depends on which compartment the agent is in and compartment identity pays at once; 'shared': one odour in
    every compartment, the control with the same sniff statistics and no identity information."""
    if odour not in ('identity', 'shared'):
        raise ValueError("odour must be 'identity' or 'shared'")
    base = make_compartments(hd=hd, **kw)
    lab = base.latents['compartment'].label
    door_row = 2 + base.params['depth']
    marks = {}
    for s in np.flatnonzero(lab < base.params['n']):
        c, r, _ = (int(x) for x in base.pose[s])
        if r != door_row:                                   # interior cells, not the doorway
            marks[(c, r)] = int(lab[s]) if odour == 'identity' else 0
    w = senses.with_odour(base, marks, p_sniff=p_sniff, confusion=confusion, trace_steps=trace_steps,
                          predicted=True)
    params = dict(base.params, family='compartments_odour', odour=odour, p_sniff=float(p_sniff),
                  confusion=float(confusion), trace_steps=int(trace_steps))
    from dataclasses import replace
    return replace(w, name=f'compartments_odour({odour}, hd={hd})', params=params)


# ---------------------------------------------------------------- A4 four connected rooms
class SaloonDoor(Floor):
    """A door panel: drawn like a dark floor tile, blocks the view behind it. `passable` = False makes the
    dummy door of the paper (same look, a wall)."""

    def __init__(self, passable: bool = True):
        super().__init__('purple')
        self.passable = passable

    def can_overlap(self):
        return self.passable

    def see_behind(self):
        return False

    def encode(self):
        kind, colour, _ = super().encode()
        return kind, colour, 7                      # the same cache key for real and dummy doors


class FourRoomArena(SymmetryArena):
    """Four identical `side` x `side` boxes in a square, separated by one-cell walls; a real door in the
    middle of every shared wall (4 doors, a cycle of boxes) and a dummy door in the middle of every external
    wall, so every box has a door panel in the middle of each of its four walls."""

    def __init__(self, side: int = 5, F: int = VIEW):
        if side % 2 == 0:
            raise ValueError('side must be odd so each door is centred')
        s = self.side = int(side)
        m = s // 2
        self.boxes = []
        for i in range(2):
            for j in range(2):
                r0, c0 = 2 + i * (s + 1), 2 + j * (s + 1)
                self.boxes.append({(r0 + a, c0 + b) for a in range(s) for b in range(s)})
        mid_wall = 2 + s
        far = 3 + 2 * s
        self.real_doors = {(mid_wall, 2 + m), (mid_wall, 2 + s + 1 + m), (2 + m, mid_wall), (2 + s + 1 + m, mid_wall)}
        self.dummy_doors = {(1, 2 + m), (1, 2 + s + 1 + m), (far, 2 + m), (far, 2 + s + 1 + m),
                            (2 + m, 1), (2 + s + 1 + m, 1), (2 + m, far), (2 + s + 1 + m, far)}
        self.passable = set().union(*self.boxes) | self.real_doors
        super().__init__(shape='square', size=far, U=0, F=F, seed=0, use_landmarks=True, symmetry_condition=None)

    def _is_passable(self, row: int, col: int) -> bool:
        return (row, col) in self.passable

    def _get_landmark_tiles(self) -> dict:
        return {}

    def _gen_grid(self, width, height):
        super()._gen_grid(width, height)
        for (r, c) in self.real_doors:
            self.grid.set(c, r, SaloonDoor(True))
        for (r, c) in self.dummy_doors:
            self.grid.set(c, r, SaloonDoor(False))


@functools.lru_cache(maxsize=4)
def _four_room_tables(side):
    return ce.build_world(PixelObsWrapper(FourRoomArena(side), tile_size=1))


def make_four_rooms(side: int = 5, hd: str = 'full', hd_noise: float = 0.0, vision_sigma: float = 0.0,
                    seed: int = 0) -> World:
    """Twin A4. Latent `box` ('1'..'4', 'outside' = a door cell): a box state and its translates in the other
    boxes form one twin class (all four boxes look the same: a door panel mid-wall on every side). hd 'full' =
    with distal cues (the room's cues give the allocentric heading); 'const' = without distal cues."""
    if hd not in HD:
        raise ValueError(f'hd must be one of {HD}')
    W = _four_room_tables(int(side))
    inner, S = W['inner'], W['states']
    which = np.full(len(S), 4)
    for k, box in enumerate(inner.boxes):
        which[[i for i, (c, r, _) in enumerate(S) if (int(r), int(c)) in box]] = k
    step = int(side) + 1

    def image(c, r, h, k):
        i, j = divmod(k, 2)
        return (c - j * step, r - i * step, h)
    lat = _orbit_latent('box', S, W['index'], which, 4, image,
                        'twin is the translate in another box; door cells are singletons')
    params = dict(family='four_rooms', side=int(side), hd=hd, hd_noise=float(hd_noise),
                  vision_sigma=float(vision_sigma), seed=int(seed))
    return _grid_world(W, f'four_rooms(hd={hd})', params, {'box': lat}, hd, hd_noise, vision_sigma)


# ---------------------------------------------------------------- A3 cue-delay track
SUN_NEAR = (1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 4, 6, 1, 1, 1, 5, 5, 1, 1, 0)   # Sun et al. 2025, Methods
SUN_FAR = (1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 1, 1, 1, 4, 4, 1, 1, 1, 5, 6, 1, 1, 0)
SUN_SYMBOLS = 7                     # 0 teleport, 1 grey, 2/3 near/far cue, 4/5 near/far reward cue, 6 reward


def sun_sequences(extend: int = 0) -> tuple:
    """The near and far sequences with `extend` grey bins added after the indicator and after the first
    reward cue (the paper's stretched trial adds 50 cm to each: extend = 5)."""
    out = []
    for seq in (SUN_NEAR, SUN_FAR):
        s = list(seq)
        s = s[:10] + [1] * extend + s[10:15] + [1] * extend + s[15:]
        out.append(tuple(s))
    return tuple(out)


def make_cue_delay_track(extend: int = 0, p_near: float = 0.5, seed: int = 0) -> World:
    """Twin A3: the 2ACDC track as the paper's symbol sequence. State (bin, trial type); vision = one-hot of
    the bin's symbol (predicted, no noise). Actions as make_morph_track: forward moves one bin, the others stay;
    forward from the teleport bin starts a new trial, near with probability p_near. Latent `trial_type`
    (near, far; base = bin) and `position`. The trial type is seen only in the indicator bins and pays at the
    first reward cue (reward symbol after R1 on near trials, the R1 cue again on far trials), after the grey
    segment of 3 + extend bins."""
    near, far = sun_sequences(int(extend))
    L = len(near)
    N = 2 * L
    b, tt = np.divmod(np.arange(N), 2)
    sym = np.where(tt == 0, np.array(near)[b], np.array(far)[b])
    pr = np.array([p_near, 1 - p_near])
    rows, cols, vals = [], [], []
    for i in range(N):
        if b[i] < L - 1:
            rows.append(i); cols.append(i + 2); vals.append(1.0)
        else:
            rows += [i, i]; cols += [0, 1]; vals += list(pr)
    fwd = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    stay = sp.identity(N, format='csr')
    start = np.zeros(N)
    start[:2] = pr
    latents = {'position': Latent('position', tuple(range(L)), b, tt, POSE),
               'trial_type': Latent('trial_type', ('near', 'far'), tt, b, 'fixed_per_episode',
                                    'set at the teleport; seen only in the indicator bins')}
    channels = {'vision': TableChannel('vision', np.eye(SUN_SYMBOLS)[sym], 0.0, ('pose', 'trial_type'), True)}
    params = dict(family='cue_delay_track', extend=int(extend), p_near=float(p_near), seed=int(seed))
    pose = np.stack([b, np.zeros(N, np.int64), np.zeros(N, np.int64)], 1)
    return World(name=f'cue_delay_track(extend={extend})', params=params, actions=ACTIONS,
                 transition=[stay, stay, fwd, stay], start=start, pose=pose, latents=latents, channels=channels,
                 action_channels={'speed': speed_bit()}, legacy_start=False)


def _morph_track(**p):
    from project7_retention.pomdp.layouts import make_morph_track
    return make_morph_track(**p)


def _compartments(**p):
    return make_compartments(**p)


def _colgin(**p):
    from project7_retention.pomdp.history_twins import make_colgin      # lazy: history_twins imports this module
    return make_colgin(**p)


def _carpenter(**p):
    from project7_retention.pomdp.history_twins import make_carpenter
    return make_carpenter(**p)


def _carpenter_ring(**p):
    from project7_retention.pomdp.carpenter_ring import make_carpenter_ring
    return make_carpenter_ring(**p)


def _rich_export(**p):
    from project7_retention.worlds_rich.world import make_rich         # lazy: the world file is read on demand
    return make_rich(**p)


FAMILIES = {
    'compartments': _compartments,
    'morph_track': _morph_track,
    'radial_compartments': make_radial_compartments,
    'compartments_odour': make_compartments_odour,
    'four_rooms': make_four_rooms,
    'cue_delay_track': make_cue_delay_track,
    'colgin': _colgin,
    'carpenter': _carpenter,
    'carpenter_ring': _carpenter_ring,
    'rich_export': _rich_export,                    # worlds_rich: the rearing raycaster export (22 Nov 2026)
}
