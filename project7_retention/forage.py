"""A compact foraging world (brief Part 4; master spec N0). Written for this program; it is not a
fork of ForageWorld (Simmons-Edler, Badman, Rajan et al., NeurIPS 2025) and shares no code with it.

Layout (`layout_cells`). A size x size open arena (default 12 x 12, 1.2 m at 0.1 m per cell; rows
ad + 2 .. ad + 1 + size) with two identical alcoves (aw x ad = 3 x 3 cells) entered by a one-cell
doorway in the north wall. The alcoves are translates of each other, so their interiors look the
same from inside (the N7 regions); each has a water spout at the centre of its back row. Static
floor tiles: the home nest (2 x 2, yellow) in the south-west corner, three food patches (green,
one cell each), the two spouts (blue), and two red landmark strips on the east and south walls,
so the arena has no symmetry. Rendering, transitions and the view table come from a MiniGrid
CellArena through ceiling_exact.build_world (as in layouts.py); nothing is re-rendered here.

Dynamic content is drawn on the view table. For every dynamic cell (patches, spouts, predator
cells) the view pixels that show it are found by rendering the layout once more with that cell's
tile changed and keeping the pixels that change (`_visibility`), so MiniGrid's occlusion is used as
it is. A visible dynamic cell's pixel is replaced by a colour that codes its content: patch level
0-3 (LEVEL_RGB), spout wet or dry (WET_RGB, DRY_RGB), predator (PRED_RGB). MiniGrid draws the agent,
not the floor, on the agent's own cell, so a patch or spout is not seen from on top of it.

Hidden variables (REGISTRY, every one declared; the ceiling module reads them):
  pose        position and heading (function of pose)
  levels      food level 0..3 of each patch: depletes by one with probability 1 / BITES per step of
              eating, regrows by one with probability 1 / regrow_mean per step (drifts)
  water       which alcove has water (0 or 1); `water_mode` 'fixed' keeps it in alcove 0, 'shift'
              moves it with probability 1 / water_mean per step (changes at random times)
  predator    -1 or the index of the predator cell (a cell next to a patch); appears with
              probability `p_pred` per step when `predator` is on, at a uniformly drawn predator
              cell, and leaves with probability 1 / pred_mean per step (drifts)
  hunger, thirst, fatigue   in [0, 1]: drift up by 1 / tau per step plus Gaussian noise
              `need_noise`; eating, drinking and resting at home lower them (drifts)
  mode        the forager's mode (EXPLORE, GOTO, CONSUME, FLEE, REST) and its target; the policy's
              declared internal mode (master spec 3.1)
  belief      the forager's memory (last seen patch levels and times, believed water alcove)

Forager (`Forager`). A scripted homeostatic policy with rodent-like movement (rodent._move: the
RatInABox continuous agent, discretised to grid actions):
  * a predator visible in the current view: FLEE home (speed x 1.5, rotation x 0.25), then REST;
  * a need above `go` (0.6): GOTO the resource of the largest need (food: the patch with the best
    believed level net of 0.15 x distance; water: the believed wet alcove's spout; rest: home),
    drifting along a shortest path; at the target, CONSUME until the need is below `done` (0.15)
    or the resource is seen empty; REST at home until fatigue is below `done`;
  * otherwise EXPLORE: the rodent tour (progression and stop as a renewal process, head scans).
The forager reads only its observation history and its own body: its pose is its start at home
plus its own moves (deterministic transitions), and patch levels, water and predator enter only
through what it has seen (`leak_test`: an unseen hidden variable changed at t0 does not change any
action before the first view that differs). `thirst_driven` False (N5) replaces the thirst trigger by
a Poisson schedule of water visits with the same mean rate and a fixed drinking time; true thirst
still drifts and is lowered by drinking.

Senses ("as in the gridworlds"): vision (the 147-value view, predicted), touch (contact ahead,
left, right; predicted, pomdp.senses.touch semantics), odour (food odour at the cell:
sum_k level_k exp(-geodesic / ODOUR_LAMBDA) / 3, Gaussian noise 0.05; input only), intero (hunger,
thirst, fatigue plus Gaussian noise 0.03; input only; `channels` may drop it: N5's yoked networks),
the compass (hd, the 'full' block) and the speed bit (the efference copy), as bridge.layout encodes
them for the gridworlds.

Episodes are generated once into a store (`generate_store`: episodes x steps of every hidden
variable and the action; the views are drawn from the tables at batch time), and training batches
are windows of T + 1 steps drawn from the store after `burn_in` steps (`online_batch`). The forager
needs hundreds of steps of history (need cycles), which online generation cannot supply at the
trainer's rate. Drawback: a store of S steps is reused 8 x 201 x n_updates / S times per network.

Memory. Tables: N x 147 bytes of views plus N x K x 49 bools of visibility (N about 700, K about 15:
0.5 MB). Store: 22 bytes per step (REC; 2,000 x 5,001 steps: 220 MB, memory-mapped). One batch: B x (T + 1)
x (147 + 7 x 4) bytes.
"""
from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from project7_retention import rodent

PATCH_LEVELS = 3
BITES = 3                        # eating steps per level, on average
ODOUR_LAMBDA = 3.0               # cells
LEVEL_RGB = np.array([(70, 50, 20), (0, 110, 0), (0, 170, 0), (0, 235, 0)], np.uint8)
WET_RGB = np.array((0, 130, 255), np.uint8)
DRY_RGB = np.array((90, 90, 150), np.uint8)
PRED_RGB = np.array((255, 0, 0), np.uint8)
EXPLORE, GOTO, CONSUME, FLEE, REST = 0, 1, 2, 3, 4
FOOD, WATER, HOME = 0, 1, 2
MODES = ('explore', 'goto', 'consume', 'flee', 'rest')
LAYOUT_KEYS = ('size', 'alcove_w', 'alcove_d', 'alcove_cols', 'patches')    # the parameters that decide the tables


@dataclass(frozen=True)
class ForageParams:
    size: int = 12
    alcove_w: int = 3
    alcove_d: int = 3
    alcove_cols: tuple = (3, 8)            # first column of each alcove
    patches: tuple = ((5, 9), (9, 6), (3, 3))   # (row, col) inside the arena, 1-indexed in arena coordinates
    water_mode: str = 'fixed'              # 'fixed' or 'shift'
    water_mean: float = 1500.0             # steps between shifts ('shift')
    regrow_mean: float = 60.0              # steps per level of regrowth
    predator: bool = False
    p_pred: float = 1.0 / 400.0
    pred_mean: float = 40.0
    tau_hunger: float = 800.0
    tau_thirst: float = 600.0
    tau_fatigue: float = 1200.0
    need_noise: float = 0.005
    eat_gain: float = 0.08
    drink_gain: float = 0.12
    rest_gain: float = 0.03
    go: float = 0.6
    done: float = 0.15
    thirst_driven: bool = True
    drink_steps: int = 8                   # fixed drinking time when not thirst-driven
    cheat_water: bool = False              # positive control of the leak test: the forager reads the water latent
    seed: int = 0


def params_of(p) -> ForageParams:
    if isinstance(p, ForageParams):
        return p
    p = dict(p)
    p.pop('family', None)
    for k in ('alcove_cols', 'patches'):
        if k in p:
            p[k] = tuple(tuple(x) if isinstance(x, (list, tuple)) else x for x in p[k])
    return ForageParams(**p)


def spec_dict(P: ForageParams) -> dict:
    d = asdict(P)
    return {'family': 'forage', **{k: (list(map(list, v)) if k == 'patches' else list(v) if isinstance(v, tuple) else v)
                                   for k, v in d.items()}}


# ---------------------------------------------------------------- layout and tables
def layout_cells(P: ForageParams):
    """(cells, tiles, special): cells and tiles in CellArena's (row, col) 1-indexed convention."""
    top = P.alcove_d + 2                               # first arena row
    arena = {(r, c) for r in range(top, top + P.size) for c in range(1, P.size + 1)}
    alcoves, doors, spouts = [], [], []
    for c0 in P.alcove_cols:
        cells = {(r, c) for r in range(1, P.alcove_d + 1) for c in range(c0, c0 + P.alcove_w)}
        door = (P.alcove_d + 1, c0 + P.alcove_w // 2)
        alcoves.append(cells)
        doors.append(door)
        spouts.append((1, c0 + P.alcove_w // 2))
    cells = arena | set().union(*alcoves) | set(doors)
    home = {(top + P.size - 1, 1), (top + P.size - 1, 2), (top + P.size - 2, 1), (top + P.size - 2, 2)}
    patches = [(top - 1 + r, c) for r, c in P.patches]
    from project5_symmetry.environments.arena import BLUE, GREEN, RED, YELLOW
    tiles = {rc: YELLOW for rc in home}
    tiles.update({rc: GREEN for rc in patches})
    tiles.update({rc: BLUE for rc in spouts})
    for r in range(top + 2, top + 5):                  # red strip on the east wall
        tiles[(r, P.size)] = RED
    for c in range(P.size - 4, P.size - 2):            # red strip on the south wall
        tiles[(top + P.size - 1, c)] = RED
    for rc in tiles:
        assert rc in cells, rc
    pred_cells = []
    for r, c in patches:
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (r + dr, c + dc)
            if q in arena and q not in tiles and q not in pred_cells:
                pred_cells.append(q)
    return cells, tiles, dict(home=sorted(home), patches=patches, spouts=spouts, doors=doors,
                              alcoves=[sorted(a) for a in alcoves], pred_cells=pred_cells, top=top)


def _render(cells, tiles):
    from project5_symmetry.analysis import ceiling_exact as ce
    from project5_symmetry.environments.arena import PixelObsWrapper
    from project7_retention.pomdp.layouts import CellArena
    return ce.build_world(PixelObsWrapper(CellArena(cells, tiles), tile_size=1))


@functools.lru_cache(maxsize=4)
def _tables_cached(key: str):
    P = params_of(json.loads(key))
    cells, tiles, sp = layout_cells(P)
    W = _render(cells, tiles)
    S = W['states']                                     # (N, 3) col, row, heading
    dyn = [*sp['patches'], *sp['spouts'], *sp['pred_cells']]
    from project5_symmetry.environments.arena import RED, BLUE
    vis = np.zeros((W['N'], len(dyn), 49), bool)
    base = W['obs'].reshape(W['N'], 49, 3)
    for k, rc in enumerate(dyn):
        t2 = dict(tiles)
        t2[rc] = BLUE if tiles.get(rc) is not BLUE else RED
        W2 = _render(cells, t2)
        if not np.array_equal(W2['states'], S):
            raise AssertionError('forage: state order differs between renders')
        vis[:, k] = (W2['obs'].reshape(W['N'], 49, 3) != base).any(-1)
    return dict(W=W, vis=vis, special=sp, cells=cells, tiles=tiles, n_patch=len(sp['patches']),
                n_spout=len(sp['spouts']), n_pred=len(sp['pred_cells']))


class ForageWorld:
    """Tables and geometry of one forage configuration (the dynamics are in `simulate`)."""

    def __init__(self, params=None, channels=('vision', 'touch', 'odour', 'intero'), invisible: bool = False):
        """channels: the senses the network receives. invisible: the views show the static layout
        only (no patch levels, water or predator): the N4 yoked control; drop 'odour' with it."""
        self.P = params_of(params or {})
        self.channels = tuple(channels)
        self.invisible = bool(invisible)
        self.params = spec_dict(self.P)
        tb = _tables_cached(json.dumps({k: spec_dict(self.P)[k] for k in LAYOUT_KEYS}, sort_keys=True))
        W = tb['W']                                      # not kept: it holds the MiniGrid env (not picklable)
        self.vis, self.sp, self.tiles = tb['vis'], tb['special'], dict(tb['tiles'])
        self.n_patch, self.n_spout, self.n_pred = tb['n_patch'], tb['n_spout'], tb['n_pred']
        self.N = W['N']
        self.pose = W['states'].copy()
        self.nxt = W['nxt']
        self.views = W['obs']                           # (N, 147) uint8
        self.geo = rodent.Geometry(self)
        cid = lambda rc: int(self.geo.cell_id[rc[0], rc[1]])  # (row, col) -> cell
        self.home_cells = np.array([cid(rc) for rc in self.sp['home']])
        self.patch_cells = np.array([cid(rc) for rc in self.sp['patches']])
        self.spout_cells = np.array([cid(rc) for rc in self.sp['spouts']])
        self.pred_cells = np.array([cid(rc) for rc in self.sp['pred_cells']])
        self.alcove_of = np.full(self.geo.n, -1)
        for a, cells in enumerate(self.sp['alcoves']):
            for rc in cells:
                self.alcove_of[cid(rc)] = a
        if (self.vis.sum(1) > 1).any():
            raise AssertionError('forage: a view pixel shows two dynamic cells')
        self.pix_cell = np.where(self.vis.any(1), self.vis.argmax(1), -1).astype(np.int8)   # (N, 49)
        self.touch_table = self._touch()
        g = self.geo.dist.astype(np.float64)
        self.odour_kernel = np.exp(-g[:, self.patch_cells] / ODOUR_LAMBDA) / PATCH_LEVELS   # (cells, patches)
        self.pred_patch = np.array([int(np.argmin(self.geo.dist[c, self.patch_cells])) for c in self.pred_cells])

    def deterministic_next(self):
        return self.nxt

    def _touch(self):
        out = np.zeros((self.N, 3))
        for s, (c, r, h) in enumerate(self.pose):
            for j, turn in enumerate((0, -1, 1)):       # ahead, left, right
                dc, dr = rodent.DIRS[(h + turn) % 4]
                out[s, j] = 0.0 if self.geo.passable[r + dr, c + dc] else 1.0
        return out

    def spec_hash(self) -> str:
        h = hashlib.sha256(json.dumps(self.params, sort_keys=True).encode())
        h.update(self.views.tobytes())
        h.update(self.vis.tobytes())
        h.update(repr((self.channels, self.invisible)).encode())
        return h.hexdigest()

    # visibility of dynamic cells in a state: index ranges of vis
    def visible(self, s):
        """(patches (n_patch,), spouts (n_spout,), predator cells (n_pred,)) bool: shown in the view."""
        v = self.vis[s].any(-1)
        return v[:self.n_patch], v[self.n_patch:self.n_patch + self.n_spout], v[self.n_patch + self.n_spout:]


# ---------------------------------------------------------------- simulation
REC = np.dtype([('s', np.int16), ('levels', np.int8, (PATCH_LEVELS,)), ('water', np.int8), ('pred', np.int8),
                ('needs', np.float32, (3,)), ('mode', np.int8), ('target', np.int8), ('a', np.int8)])
# levels has one entry per patch; PATCH_LEVELS (3) patches is the default layout, checked in simulate


class Forager:
    """The homeostatic forager's memory and decisions (module docstring)."""

    def __init__(self, fw: ForageWorld, rng):
        self.fw, self.P = fw, fw.P
        self.belief = np.full(fw.n_patch, float(PATCH_LEVELS))
        self.seen_t = np.zeros(fw.n_patch)
        self.water_belief = 0
        self.mode, self.target, self.kind = EXPLORE, -1, -1
        self.progressing, self.stops = True, 0
        self.consumed = 0
        self.next_water = rng.exponential(self.P.tau_thirst * (self.P.go - self.P.done) * 1.0)

    def observe(self, s, levels, water, pred, t):
        pv, sv, qv = self.fw.visible(s)
        self.belief[pv] = levels[pv]
        self.seen_t[pv] = t
        for a in np.flatnonzero(sv):
            self.water_belief = a if water == a else 1 - a
        return bool(pred >= 0 and qv[pred])

    def believed_level(self, t):
        grow = (t - self.seen_t) / self.P.regrow_mean
        return np.minimum(PATCH_LEVELS, self.belief + grow)

    def choose(self, cell, needs, t, sees_pred, at_home, rng):
        P, fw = self.P, self.fw
        if sees_pred:
            self.mode, self.kind, self.target = FLEE, HOME, int(fw.home_cells[0])
            return
        if self.mode == FLEE:
            if at_home:
                self.mode = REST
            return
        if self.mode == CONSUME:
            k = self.kind
            if k == FOOD:
                done = needs[0] < P.done or self.belief[self._patch()] <= 0
            elif P.thirst_driven:
                done = needs[1] < P.done or self.water_belief != fw.alcove_of[cell]
            else:
                done = self.consumed >= P.drink_steps or self.water_belief != fw.alcove_of[cell]
            if done:
                self.mode, self.target, self.kind = EXPLORE, -1, -1
                if k == WATER and not P.thirst_driven and self.consumed >= P.drink_steps:
                    self.next_water = t + rng.exponential(P.tau_thirst * (P.go - P.done))
            return
        if self.mode == REST:
            if needs[2] < P.done:
                self.mode, self.target, self.kind = EXPLORE, -1, -1
            return
        if self.mode == GOTO:
            if cell == self.target:
                self.mode, self.consumed = (REST if self.kind == HOME else CONSUME), 0
            elif self.kind == WATER:            # a spout seen dry on the way: retarget
                self.target = int(fw.spout_cells[self.water_belief])
            return
        # EXPLORE: pick the most urgent need above threshold
        urg = np.array(needs, float)
        if not P.thirst_driven:
            urg[1] = 1.0 if t >= self.next_water else 0.0
        k = int(np.argmax(urg))
        if urg[k] < P.go:
            return
        if k == FOOD:
            score = self.believed_level(t) - 0.15 * fw.geo.dist[cell, fw.patch_cells]
            self.target = int(fw.patch_cells[int(np.argmax(score))])
        elif k == WATER:
            self.target = int(fw.spout_cells[self.water_belief])
        else:
            self.target = int(fw.home_cells[0])
        self.mode, self.kind = GOTO, k
        if cell == self.target:
            self.mode, self.consumed = (REST if k == HOME else CONSUME), 0

    def _patch(self):
        return int(np.flatnonzero(self.fw.patch_cells == self.target)[0])


def simulate(fw: ForageWorld, T: int, seed, trace=None, intervene=None) -> np.ndarray:
    """One episode of T steps from the home nest (heading drawn): a record array of T + 1 entries
    (REC; the action of the last entry is -1). Random numbers: default_rng(seed) (seed may be a
    list), in this order: start heading, initial needs, then per step the forager's continuous
    draws (rodent._move) and the world's draws (one block per step). `intervene` = (t0, field,
    value) sets a hidden variable at step t0 (leak test). `trace`, a list, receives per step the
    continuous state, the translate flag and the target cell (debugging)."""
    P = fw.P
    if fw.n_patch != PATCH_LEVELS:
        raise ValueError('REC holds PATCH_LEVELS patches')
    rng = np.random.default_rng(seed)
    geo = fw.geo
    RP = rodent.VARIANTS['rodent']
    cell = int(fw.home_cells[0])
    h = int(rng.integers(4))
    s = int(geo.state_of[cell, h])
    needs = rng.uniform(0.0, 0.5, 3)
    levels = np.full(fw.n_patch, PATCH_LEVELS, np.int64)
    water = 0 if P.water_mode == 'fixed' else int(rng.integers(2))
    pred = -1
    fg = Forager(fw, rng)
    st = np.array([geo.cells[cell, 0] + 0.5, geo.cells[cell, 1] + 0.5, h * np.pi / 2, 0.0, 0.0])
    sig_v, tau_v, tau_w = RP.speed_mean / rodent.CELL, RP.speed_coherence_time, RP.rot_coherence_time
    sig_w = np.deg2rad(RP.rot_std_deg)
    d_rep = RP.wall_repel_distance / rodent.CELL
    p_prog, p_stop = 1 - np.exp(-rodent.STEP_S / RP.prog_mean_s), 1 - np.exp(-rodent.STEP_S / RP.stop_mean_s)
    rec = np.zeros(T + 1, REC)
    home_set = set(fw.home_cells.tolist())
    for t in range(T + 1):
        if intervene is not None and t == intervene[0]:
            f, v = intervene[1], intervene[2]
            if f == 'water':
                water = int(v)
            elif f == 'pred':
                pred = int(v)
            elif f == 'level':
                levels[int(v[0])] = int(v[1])
        rec[t]['s'], rec[t]['levels'], rec[t]['water'], rec[t]['pred'] = s, levels, water, pred
        rec[t]['needs'] = needs
        if t == T:
            rec[t]['a'], rec[t]['mode'], rec[t]['target'] = -1, fg.mode, -1
            break
        sees = fg.observe(s, levels, water, pred, t)
        if P.cheat_water:
            fg.water_belief = water
        fg.choose(cell, needs, t, sees, cell in home_set, rng)
        nw, nv = rng.standard_normal(rodent.SUB), rng.standard_normal(rodent.SUB)
        u = rng.random(6)
        mode = fg.mode
        if mode == EXPLORE:
            if fg.progressing and u[0] < p_prog:
                fg.progressing = False
            elif not fg.progressing and u[0] < p_stop:
                fg.progressing = True
            translate, target, sw, sv = fg.progressing, -1, sig_w, sig_v
        elif mode in (GOTO, FLEE):
            translate, target = True, fg.target
            sw = sig_w * (RP.return_rot if mode == FLEE else 0.5)
            sv = sig_v * RP.return_speed            # directed travel faster (our choice; homeward trips: Wallace et al. 2002)
        else:                                    # CONSUME, REST: in place, head scans
            translate, target, sw, sv = False, -1, sig_w * RP.home_scan, sig_v
        ccell = geo.cell_id[int(np.floor(st[1])), int(np.floor(st[0]))]
        if ccell >= 0 and geo.dist[ccell, cell] >= RP.hold_lag:
            translate = False
        a = rodent._move(st, cell, h, translate, target, sw, sv, nw, nv, geo.passable, geo.cell_id, geo.cells,
                         geo.nb, geo.dist, sig_v, tau_v, tau_w, RP.thigmotaxis, d_rep, RP.wall_repel_strength,
                         RP.return_drift)
        if trace is not None:
            trace.append((t, st.copy(), translate, target, int(ccell)))
        if mode in (CONSUME, REST):              # stay on the resource: turns only
            a = a if a in (rodent.LEFT, rodent.RIGHT) else rodent.STOP
        rec[t]['a'], rec[t]['mode'], rec[t]['target'] = a, mode, fg.kind
        # consumption and needs (the step's effect on the body)
        if mode == CONSUME and fg.kind == FOOD:
            k = fg._patch()
            if levels[k] > 0:
                needs[0] -= P.eat_gain
                if u[1] < 1.0 / BITES:
                    levels[k] -= 1
            fg.belief[k] = levels[k]                 # felt while eating
            fg.seen_t[k] = t
        elif mode == CONSUME and fg.kind == WATER:
            if water == fw.alcove_of[cell]:
                needs[1] -= P.drink_gain
                fg.consumed += 1
            else:
                fg.water_belief = 1 - int(fw.alcove_of[cell])   # tasted dry
        if mode == REST and cell in home_set:
            needs[2] -= P.rest_gain
        moved = a == rodent.FORWARD
        needs += np.array([1 / P.tau_hunger, 1 / P.tau_thirst, (1 / P.tau_fatigue) * (1.0 + moved)]) \
            + P.need_noise * rng.standard_normal(3)
        np.clip(needs, 0.0, 1.0, out=needs)
        # world: a fixed number of draws per step, so the draws never depend on the hidden state
        u_grow = rng.random(fw.n_patch)
        where = int(rng.integers(fw.n_pred))
        levels = np.where((levels < PATCH_LEVELS) & (u_grow < 1.0 / P.regrow_mean), levels + 1, levels)
        if P.water_mode == 'shift' and u[2] < 1.0 / P.water_mean:
            water = 1 - water
        if P.predator:
            if pred < 0 and u[3] < P.p_pred:
                pred = where
            elif pred >= 0 and u[4] < 1.0 / P.pred_mean:
                pred = -1
        s = int(fw.nxt[a, s])
        cell, h = int(geo.cell_of[s]), int(fw.pose[s, 2])
        if fg.mode == FLEE and cell in home_set:
            fg.mode = REST
    return rec


# ---------------------------------------------------------------- observations
def views(fw: ForageWorld, rec: np.ndarray) -> np.ndarray:
    """(..., 147) uint8 views with the dynamic content drawn (module docstring). One gather: each view
    pixel shows at most one dynamic cell (pix_cell); the colour of every dynamic cell at every step is
    built once. Equal to views_reference (tested)."""
    s = rec['s'].astype(np.int64)
    if fw.invisible:
        return fw.views[s]
    shp = s.shape
    v = fw.views[s].reshape(-1, 49, 3).copy()
    k = fw.pix_cell[s].reshape(-1, 49).astype(np.int64)
    n = v.shape[0]
    col = np.empty((n, fw.n_patch + fw.n_spout + fw.n_pred, 3), np.uint8)
    col[:, :fw.n_patch] = LEVEL_RGB[rec['levels'].reshape(n, -1)[:, :fw.n_patch].astype(np.int64)]
    water = rec['water'].reshape(n).astype(np.int64)
    for a in range(fw.n_spout):
        col[:, fw.n_patch + a] = np.where((water == a)[:, None], WET_RGB, DRY_RGB)
    pred = rec['pred'].reshape(n).astype(np.int64)
    base = fw.n_patch + fw.n_spout
    show = np.zeros((n, fw.n_pred), bool)
    show[np.flatnonzero(pred >= 0), pred[pred >= 0]] = True
    col[:, base:] = PRED_RGB
    draw = k >= 0
    kk = np.maximum(k, 0)
    is_pred = kk >= base
    draw &= ~is_pred | show[np.arange(n)[:, None], np.maximum(kk - base, 0)]
    rows = np.repeat(np.arange(n)[:, None], 49, 1)
    v[draw] = col[rows[draw], kk[draw]]
    return v.reshape(*shp, 147)


def views_reference(fw: ForageWorld, rec: np.ndarray) -> np.ndarray:
    """The first implementation of `views` (one masked overwrite per dynamic cell), kept as the test reference."""
    s = rec['s'].astype(np.int64)
    if fw.invisible:
        return fw.views[s]
    v = fw.views[s].reshape(*s.shape, 49, 3).copy()
    vis = fw.vis[s]                                         # (..., K, 49)
    for k in range(fw.n_patch):
        col = LEVEL_RGB[rec['levels'][..., k].astype(np.int64)]
        v = np.where(vis[..., k, :, None], col[..., None, :], v)
    for a in range(fw.n_spout):
        col = np.where((rec['water'] == a)[..., None], WET_RGB, DRY_RGB)
        v = np.where(vis[..., fw.n_patch + a, :, None], col[..., None, :], v)
    pred = rec['pred'].astype(np.int64)
    for k in range(fw.n_pred):
        on = (pred == k)[..., None] & vis[..., fw.n_patch + fw.n_spout + k, :]
        v = np.where(on[..., None], PRED_RGB, v)
    return v.reshape(*s.shape, 147).astype(np.uint8)


def odour(fw: ForageWorld, rec, rng=None, sigma=0.05):
    cell = fw.geo.cell_of[rec['s'].astype(np.int64)]
    x = (fw.odour_kernel[cell] * rec['levels']).sum(-1, keepdims=True)
    return x if rng is None else x + sigma * rng.standard_normal(x.shape)


def intero(rec, rng=None, sigma=0.03):
    x = rec['needs'].astype(np.float64)
    return x if rng is None else x + sigma * rng.standard_normal(x.shape)


def layout(fw: ForageWorld):
    """bridge.Layout of the forage observations: vision (u8, predicted), then by name intero
    (input), odour (input), touch (predicted); act: the speed bit and the full compass block."""
    from project7_retention.training.bridge import Column, Layout
    obs = [Column('vision', 'u8', 147, True)]
    width = dict(intero=3, odour=1, touch=3)
    pred = dict(intero=False, odour=False, touch=True)
    for name in sorted(set(fw.channels) - {'vision'}):
        obs.append(Column(name, 'float', width[name], pred[name]))
    return Layout(tuple(obs), (Column('speed', 'bit', 1, False), Column('hd', 'hd_block', 4, False)), np.eye(4))


def encode(fw: ForageWorld, rec: np.ndarray, obs_seed: int, batch: int, report=None) -> dict:
    """rec (n, T + 1) -> the bridge.encode dict: u8 (n, T + 1, 147), extra (n, T + 1, E) float32,
    act (n, T, 5) float32 (speed bit, compass one-hot of state t), label (n, T) int8 (-1, or the
    named hidden variable: 'water')."""
    from project7_retention.training.bridge import _rng
    T = rec.shape[1] - 1
    out = dict(u8=views(fw, rec), extra=None)
    ex = []
    for name in sorted(set(fw.channels) - {'vision'}):
        r = _rng(obs_seed, batch, name)
        if name == 'intero':
            ex.append(intero(rec, r))
        elif name == 'odour':
            ex.append(odour(fw, rec, r))
        elif name == 'touch':
            ex.append(fw.touch_table[rec['s'].astype(np.int64)])
    if ex:
        out['extra'] = np.concatenate(ex, -1).astype(np.float32)
    a = rec['a'][:, :T].astype(np.int64)
    h = fw.pose[rec['s'][:, :T].astype(np.int64), 2]
    out['act'] = np.concatenate([(a == rodent.FORWARD)[..., None].astype(np.float32),
                                 np.eye(4, dtype=np.float32)[h]], -1)
    out['label'] = (rec['water'][:, :T].astype(np.int8) if report == 'water'
                    else np.full(a.shape, -1, np.int8))
    return out


# ---------------------------------------------------------------- store
STORE_STREAM = 0xF0A6
DRAW_STREAM = 0xF0A7


def generate_store(fw: ForageWorld, out_dir, n_episodes: int, steps: int, store_seed: int, first: int = 0,
                   heartbeat=None):
    """Episodes first .. first + n_episodes - 1 of a store into out_dir/episodes_<first>.npy, one
    (n_episodes, steps + 1) REC array, episode j from default_rng([STORE_STREAM, store_seed, j]).
    Refuses to overwrite. Peak memory: one episode (the file is written through a memory map)."""
    out = Path(out_dir) / f'episodes_{first:06d}.npy'
    if out.exists():
        raise FileExistsError(out)
    arr = np.lib.format.open_memmap(out.with_suffix('.tmp.npy'), mode='w+', dtype=REC, shape=(n_episodes, steps + 1))
    for j in range(n_episodes):
        arr[j] = simulate(fw, steps, [STORE_STREAM, store_seed, first + j])
        if heartbeat:
            heartbeat('store', f'{j + 1}/{n_episodes}')
    arr.flush()
    del arr
    out.with_suffix('.tmp.npy').rename(out)
    return out


@functools.lru_cache(maxsize=8)
def _open_store(store_dir: str):
    files = sorted(Path(store_dir).glob('episodes_*.npy'))
    if not files:
        raise FileNotFoundError(f'no episodes in {store_dir}')
    return [np.load(f, mmap_mode='r') for f in files]


def draw_windows(store, B: int, T: int, net_seed: int, b: int, burn_in: int) -> np.ndarray:
    """B windows of T + 1 steps: episode and start drawn from default_rng([DRAW_STREAM, net_seed, b])
    uniformly over all (episode, start >= burn_in) of the store, a function of (net_seed, b) only."""
    sizes = np.array([a.shape[0] for a in store])
    L = store[0].shape[1]
    per = L - T - burn_in
    rng = np.random.default_rng([DRAW_STREAM, net_seed, b])
    flat = rng.integers(0, sizes.sum() * per, B)
    ep, off = flat // per, flat % per + burn_in
    bounds = np.cumsum(sizes)
    out = np.empty((B, T + 1), REC)
    for i in range(B):
        f = int(np.searchsorted(bounds, ep[i], side='right'))
        e = int(ep[i] - (bounds[f - 1] if f else 0))
        out[i] = store[f][e, off[i]:off[i] + T + 1]
    return out


def online_batch(fw: ForageWorld, store_dir: str, B: int, T: int, net_seed: int, b: int, report=None,
                 burn_in: int = 500) -> dict:
    """Training batch b of network seed net_seed: B store windows (draw_windows), encoded with
    observation noise from (net_seed, b) (bridge's streams). Networks with the same seed on two
    worlds that share a store (N4, N5 yoked arms) see the same windows: byte-identical streams up
    to the channels each world keeps."""
    rec = draw_windows(_open_store(str(store_dir)), B, T, net_seed, b, burn_in)
    return encode(fw, rec, net_seed, b, report)


# ---------------------------------------------------------------- no-leakage test
def leak_test(fw: ForageWorld, n: int = 50, T: int = 600, seed: int = 0) -> dict:
    """For each hidden variable the forager may not read directly (water, a patch level, the
    predator), change it at step t0 in a copy of an episode (same random numbers) and count the
    episodes whose actions differ before the first step at which the two views differ. A leak-free
    forager has none. t0 = T // 3, except for water: the first step at or after T // 3 at which the
    unchanged episode's forager is heading to water with no spout in view (episodes without such a
    step are skipped and counted), the step at which reading the water would change the route. Positive control: ForageParams(cheat_water=True), a forager that reads the water
    latent; `leak_test` must find leaks there."""
    out = {}
    tests = [('water', lambda rec, t0: 1 - int(rec[t0]['water']))]
    tests.append(('level', lambda rec, t0: (0, 0 if rec[t0]['levels'][0] > 0 else PATCH_LEVELS)))
    if fw.P.predator:
        tests.append(('pred', lambda rec, t0: 0 if rec[t0]['pred'] < 0 else -1))
    for name, make in tests:
        bad, compared, same_t = 0, 0, []
        skipped = 0
        for j in range(n):
            base = simulate(fw, T, [seed, 0x1EA4, j])
            t0 = T // 3
            if name == 'water':
                spout = fw.vis[base['s'].astype(np.int64), fw.n_patch:fw.n_patch + fw.n_spout].any(-1).any(-1)
                cand = np.flatnonzero((np.arange(T + 1) >= T // 3) & (base['mode'] == GOTO)
                                      & (base['target'] == WATER) & ~spout)
                if not len(cand):
                    skipped += 1
                    continue
                t0 = int(cand[0])
            alt = simulate(fw, T, [seed, 0x1EA4, j], intervene=(t0, name, make(base, t0)))
            vb, va = views(fw, base), views(fw, alt)
            diff_view = np.flatnonzero((vb != va).any(-1))
            # the body (needs) also differs after the first consumption that differs: stop there too
            diff_body = np.flatnonzero((base['needs'] != alt['needs']).any(-1))
            stop = min([T] + [int(x[0]) for x in (diff_view, diff_body) if len(x)])
            acts = base['a'][:stop] != alt['a'][:stop]
            compared += max(stop - t0, 0)
            bad += int(acts.any())
            same_t.append(stop - t0)
        out[name] = dict(episodes=n - skipped, skipped=skipped, episodes_with_leak=bad, steps_compared=compared,
                         median_identical_steps=float(np.median(same_t)) if same_t else float('nan'))
    return out


# ---------------------------------------------------------------- the empirical ceiling (pose given)
def water_ceiling(fw: ForageWorld, rec: np.ndarray) -> np.ndarray:
    """(n, T + 1) posterior that the water is in alcove 1, from the views alone with the pose known:
    a two-state hidden Markov model with switch probability 1 / water_mean per step ('shift'; 0
    for 'fixed'), updated exactly when a spout is visible (wet or dry tells the alcove). An upper
    bound on what a learner can know from its inputs, since the learner must also infer its pose."""
    P = fw.P
    hz = 1.0 / P.water_mean if P.water_mode == 'shift' else 0.0
    s = rec['s'].astype(np.int64)
    n, L = s.shape
    post = np.empty((n, L))
    p = np.full(n, 0.5 if P.water_mode == 'shift' else 0.0)
    for t in range(L):
        sv = fw.vis[s[:, t], fw.n_patch:fw.n_patch + fw.n_spout].any(-1)          # (n, n_spout)
        for a in range(fw.n_spout):
            seen = sv[:, a]
            wet = rec['water'][:, t] == a
            p = np.where(seen, np.where(wet, float(a), float(1 - a)), p)
        post[:, t] = p
        p = p * (1 - hz) + (1 - p) * hz
    return post


def evidence_payoff(fw: ForageWorld, rec: np.ndarray) -> dict:
    """Per step: steps since the last view of a spout (the evidence about the water) and steps to the
    next view of a spout (the next payoff: the predicted view of a spout depends on the water). The
    delay of a payoff event is the steps since evidence at its onset. Returns since (n, T + 1),
    until (n, T + 1) (-1 where none), and the delays at payoff onsets."""
    s = rec['s'].astype(np.int64)
    seen = fw.vis[s, fw.n_patch:fw.n_patch + fw.n_spout].any(-1).any(-1)
    n, L = seen.shape
    since = np.full((n, L), -1)
    until = np.full((n, L), -1)
    last = np.full(n, -1)
    for t in range(L):
        last = np.where(seen[:, t], t, last)
        since[:, t] = np.where(last >= 0, t - last, -1)
    nxt = np.full(n, -1)
    for t in range(L - 1, -1, -1):
        nxt = np.where(seen[:, t], t, nxt)
        until[:, t] = np.where(nxt >= 0, nxt - t, -1)
    onset = seen.copy()
    onset[:, 1:] &= ~seen[:, :-1]
    prev = np.full((n, L), -1)
    lastend = np.full(n, -1)
    for t in range(L):
        prev[:, t] = np.where(lastend >= 0, t - lastend, -1)
        lastend = np.where(seen[:, t], t, lastend)
    d = prev[onset]
    return dict(since=since, until=until, delays=d[d >= 0], n_onsets=int(onset.sum()))


# ---------------------------------------------------------------- prediction-file entries
DEFAULT_CHANNELS = ('vision', 'touch', 'odour', 'intero')


def entry_document(tag: str, params: dict, store: str, channels=DEFAULT_CHANNELS, invisible: bool = False) -> dict:
    """The `document` of a prediction-file entry: params (family 'forage', the ForageParams, the
    channels, invisible, the store name), spec_hash of the world, tag. The store name is resolved
    by the trainer under its store directory (from_document)."""
    fw = ForageWorld(params, channels, invisible)
    doc = dict(params=dict(fw.params, channels=list(channels), invisible=bool(invisible), store=store),
               spec_hash=fw.spec_hash(), tag=tag)
    return doc


def from_document(params: dict, store_root: str):
    """(ForageWorld, store directory) of an entry's params; store_root holds one directory per store."""
    p = dict(params)
    channels = tuple(p.pop('channels', DEFAULT_CHANNELS))
    invisible = bool(p.pop('invisible', False))
    store = p.pop('store')
    return ForageWorld(p, channels, invisible), str(Path(store_root) / store)


def visit_delays(fw: ForageWorld, rec: np.ndarray, gap: int = 20) -> dict:
    """Visit-level delay of the water evidence (N7). A visit is a run of steps with a spout in view,
    runs separated by fewer than `gap` steps merged. Evidence: the last spout view of a visit;
    payoff: the first spout view of the next visit; delay: the steps between them, one per visit
    after the first. Also returns per step `since_visit` (steps since the end of the last visit, -1
    before the first, 0 inside a visit)."""
    s = rec['s'].astype(np.int64)
    seen = fw.vis[s, fw.n_patch:fw.n_patch + fw.n_spout].any(-1).any(-1)
    return _visit_delays(seen, gap)


def _visit_delays(seen: np.ndarray, gap: int) -> dict:
    seen = np.atleast_2d(seen)
    delays, since = [], np.full(seen.shape, -1)
    for i, row in enumerate(seen):
        idx = np.flatnonzero(row)
        if not len(idx):
            continue
        cut = np.flatnonzero(np.diff(idx) >= gap)
        starts = np.concatenate([[idx[0]], idx[cut + 1]])
        ends = np.concatenate([idx[cut], [idx[-1]]])
        delays.extend((starts[1:] - ends[:-1]).tolist())
        for a, b in zip(starts, ends):
            since[i, a:b + 1] = 0
        for k, b in enumerate(ends):
            nxt = starts[k + 1] if k + 1 < len(starts) else row.size
            since[i, b + 1:nxt] = np.arange(1, nxt - b)
    return dict(delays=np.array(delays, np.int64), since_visit=since, n_visits=int(sum(
        1 + int((np.diff(np.flatnonzero(r)) >= gap).sum()) for r in seen if r.any())))


def predator_in_view(fw: ForageWorld, rec: np.ndarray) -> np.ndarray:
    """(..., T + 1) bool: the predator is present and its cell is shown in the view."""
    s = rec['s'].astype(np.int64)
    pred = rec['pred'].astype(np.int64)
    vis = fw.vis[s, fw.n_patch + fw.n_spout:].any(-1)                 # (..., n_pred)
    return (pred >= 0) & np.take_along_axis(vis, np.maximum(pred, 0)[..., None], -1)[..., 0]


def predator_value(fw: ForageWorld, rec: np.ndarray, k: int = 5) -> dict:
    """N6: per cell, V(x) = P(the predator is in view at some step in t + 1 .. t + k | at x at t, the
    predator present at t), counted over the steps of `rec` (n, T + 1). The k-step future views differ
    between predator present and absent only through seeing it, or the flight it causes, which starts
    with a sighting, so V is the chance that the predator's presence pays within the horizon.
    Returns value (cells,), n (cells,) the counted steps."""
    rec = np.atleast_2d(rec)
    seen = predator_in_view(fw, rec)
    n, L = seen.shape
    ahead = np.zeros((n, L), bool)
    for j in range(1, k + 1):
        ahead[:, :L - j] |= seen[:, j:]
    present = rec['pred'] >= 0
    cell = fw.geo.cell_of[rec['s'].astype(np.int64)]
    num = np.bincount(cell[present], weights=ahead[present], minlength=fw.geo.n)
    den = np.bincount(cell[present], minlength=fw.geo.n)
    with np.errstate(invalid='ignore', divide='ignore'):
        return dict(value=num / den, n=den)
