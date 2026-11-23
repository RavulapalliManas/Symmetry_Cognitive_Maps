"""Rodent-like movement for the gridworlds (brief Part 4; master spec Part 4.5).

A continuous agent moves with RatInABox's motion model inside the passable cells of a World, and a
grid agent follows it with MiniGrid actions (left, right, forward, stop), one action per grid step.

Continuous model. RatInABox 1.15.3, ratinabox/Agent.py, `Agent.default_params` (lines 70-82) and
`Agent.update`, `_stochastic_velocity_update`, `_drift_velocity_update`, `_wall_velocity_update`
(lines 160-410); utils.ornstein_uhlenbeck, rayleigh_to_normal, normal_to_rayleigh (utils.py lines
347-421). Read from the installed source on 2026-11-20. The defaults used here are those values:
    dt 0.05 s; speed: Rayleigh with sigma `speed_mean` = 0.08 m/s, its normal transform an
    Ornstein-Uhlenbeck (OU) process with coherence time 0.7 s; rotational velocity: OU with
    coherence time 0.08 s and standard deviation 120 deg/s; thigmotaxis 0.5; wall repulsion within
    0.1 m with strength 1.0.
The update order and the Euler scheme are RatInABox's: rotate the velocity by omega dt, redraw the
speed through the normal transform, relax toward a drift velocity (return trips only), then the
wall spring (weight 3 (1 - thigmotaxis)^2) on the velocity and the wall conveyor belt (weight
6 thigmotaxis^2) on the position, then position += velocity dt. RatInABox's Euler step at
dt / tau = 0.625 gives a stationary rotational standard deviation above the 120 deg/s parameter
(the AR(1) variance 2 a / (1 - (1 - a)^2) sigma^2 with a = 0.625: 1.21 x 120 = 145 deg/s); that is
RatInABox's behaviour, kept, and measured in the movement report.
Walls are the edges of impassable cells and the corners of impassable diagonal cells; the wall
terms use the edges of the current cell and those corners, which is a straight wall's distance
inside one cell. A step that crosses a wall bounces as in RatInABox: the velocity is reflected, its
speed set to 0.5 x speed_mean, and the step retaken from the position before the wall push (changed
2026-11-20 from reflecting one component at full speed, which gave 0.223 of time within 0.1 m of
a wall against RatInABox's 0.248).

Scale and time. CELL = 0.1 m per grid cell (brief). STEP_S = 0.5 s per grid step, 10 continuous
steps of RatInABox's 0.05 s: our choice, the coarsest step at which the grid agent keeps up with
progression at the default speeds (one forward move needs one step; the median progression speed
0.094 m/s is 0.47 cells per step). Under the paper's random walk a step moves forward with
probability 0.6.

Grid agent. Each grid step, after the continuous agent has moved for STEP_S:
  * the continuous position lies in another cell: take the first move of a shortest grid path to
    that cell (a direction whose geodesic distance to it is one less), preferring the current
    heading, then the direction of larger continuous displacement; forward if the heading is that
    direction, else a turn toward it (a reversal turns toward the continuous heading's side);
  * same cell: turn toward the continuous heading when it is more than 45 + 15 deg from the grid
    heading (15 deg of hysteresis), else stop. Turns at a stop are the head scans.
When the continuous agent is `hold_lag` = 3 or more cells (geodesic) ahead of the grid agent, it
holds its position for that grid step (it keeps rotating), so the two never separate. Measured on
400 paths of 200 steps (arena s4, translated rooms; 2026-11-20): with no hold the lag has median 0,
99th percentile 2 and maximum 5 cells; a hold at 3 acts on 0.2 % (arena) and 0.1 % (rooms) of steps
and keeps the continuous speed autocorrelation at 0.5 s (0.67 against 0.68 with no hold); a hold at
2 acts on 1.6 % and lowers it to 0.61. The fraction of held steps is reported.

Home-base state machine. Sources (checked against the PubMed abstracts on 2026-11-20): Eilam and
Golani 1989, Behav Brain Res 34:199 (home base; "progression away from base is slower and includes
more stops than progression back"); Golani, Benjamini and Eilam 1993, Behav Brain Res 53:21 ("home
base attraction increases with every additional stop"); Wallace, Hines and Whishaw 2002, J Neurosci
Methods 113:131 (homeward segment: "a rapid direct return to the home base"). The functional forms
and their parameters below are ours:
  HOME    at the home cell, no translation, head scans (rotation at `home_scan` x the OU std);
          leaves after a geometric dwell, mean `home_mean_s`.
  TOUR    progression and stop as a renewal process: progression bouts end with rate 1 /
          `prog_mean_s`, stops with rate 1 / `stop_mean_s` (exponential durations, resolved per
          grid step). No translation during a stop; rotation continues (head scans). When a stop
          ends, the agent returns home with probability 1 - exp(-k / `return_k`), k the stops
          made on this tour (a rising home-base attraction; the form is ours).
  RETURN  the speed sigma x `return_speed` and the rotational std x `return_rot`; the velocity
          relaxes (RatInABox drift, ratio `return_drift`) toward the centre of the next cell of a
          shortest path home. Ends at the home cell (grid agent there) with HOME.
Home is the start cell of the path: its vector is integrated from the agent's own movement, so
no hidden variable enters the decisions (no leakage, master spec 4.5; `twin_test`). A fixed
`home` cell instead starts every path there with a uniform heading. The start mode is HOME with
probability `p_start_home`, else TOUR with no stops made.
The parameters of the state machine (`prog_mean_s`, `stop_mean_s`, `home_mean_s`, `return_k`,
`return_speed`, `return_rot`, `home_scan`) are our choices, not fitted to animal data; the movement
report gives the resulting rates.

Variants (N2): 'rodent' (defaults), 'rodent_no_home' (no HOME and no RETURN: tours forever),
'rodent_no_wall' (thigmotaxis 0: the wall spring only, no wall running). 'rodent_home_corner' (Y5):
home is the corner cell (`corner_cell`: the passable cell with the smallest col + row, then the
smallest col) for every path, and the start state is drawn uniformly. Its return reads the absolute
position, so it fails the no-leakage test by design: in Y5 it is the manipulation (symmetry broken by
movement), not a defect. Everywhere else home is the start cell.
'rodent_thig08' and 'rodent_thig08_no_home' (N2c, owner's decision of 2026-11-20): THIG08_LABEL. Outside home
dwell in the C4 arena (1,000 paths of 200 steps; movement_v5/thigmotaxis_scan.json) near-wall time is
0.286 with the home base and 0.350 without it, against 0.216 and 0.232 at 0.5 and 0.210 for random
placement. The brief's wall-running claim is tested only with these variants.
Speed-matched walk (N2b): 'random_walk_stay<p>' is the paper walk with stop probability raised by p
(action probabilities (1 - p) x (0.15, 0.15, 0.60, 0.10) + p x stop), drawn as bridge.paths draws
(7 categories, actions first, then the start), so p = 0 reproduces bridge.paths exactly. A stop
leaves the state unchanged, so its moves per step are (1 - p) times the paper walk's.

Random numbers. Path j uses default_rng([*key, j]): the start state (world.sample_start, or a
heading for a fixed home), then every draw of the path in one block (`_draws`), so a path is a
function of (key, j) only. The kernel is compiled with numba when it is importable and runs as
Python otherwise; both consume the same arrays (tested equal).

Memory. Per path: 4 x T x SUB float64 noise draws (T = 200: 64 kB) plus the geodesic table of
the world, n_cells^2 int16 (rooms_contrast CORRECTED, about 460 cells: 0.4 MB; cached on the World).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, replace

import numpy as np

try:
    from numba import njit
except ImportError:                    # pragma: no cover - the kernel then runs as Python
    def njit(*a, **k):
        return (lambda f: f) if not a or not callable(a[0]) else a[0]

LEFT, RIGHT, FORWARD, STOP = 0, 1, 2, 3
CELL = 0.1                    # m per grid cell
DT = 0.05                     # s, RatInABox Agent default dt
SUB = 10                      # continuous steps per grid step
STEP_S = DT * SUB             # s per grid step
DIRS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)], np.int64)    # heading -> (dcol, drow): E S W N
HOME, TOUR, RETURN = 0, 1, 2
RATINABOX = dict(speed_mean=0.08, speed_coherence_time=0.7, rotational_velocity_coherence_time=0.08,
                 rotational_velocity_std=120.0, thigmotaxis=0.5, wall_repel_distance=0.1,
                 wall_repel_strength=1.0, dt=0.05)
RATINABOX_SOURCE = ('RatInABox 1.15.3, ratinabox/Agent.py Agent.default_params lines 70-82 and the update '
                    'methods lines 160-410; ratinabox/utils.py lines 347-421 (installed source, read 2026-11-20). '
                    'George, Rastogi, de Cothi, Clopath, Stachenfeld and Barry 2024, eLife 13:e85274 (speed and '
                    'rotation fitted to Sargolini et al. 2006; thigmotaxis 0.5 has no stated data source).')


@dataclass(frozen=True)
class RodentParams:
    speed_mean: float = 0.08            # m/s, Rayleigh sigma (RatInABox)
    speed_coherence_time: float = 0.7   # s (RatInABox)
    rot_coherence_time: float = 0.08    # s (RatInABox)
    rot_std_deg: float = 120.0          # deg/s (RatInABox)
    thigmotaxis: float = 0.5            # (RatInABox)
    wall_repel_distance: float = 0.1    # m (RatInABox)
    wall_repel_strength: float = 1.0    # (RatInABox)
    home_base: bool = True
    prog_mean_s: float = 3.0            # s, mean progression bout (our choice)
    stop_mean_s: float = 1.5            # s, mean stop (our choice)
    home_mean_s: float = 10.0           # s, mean dwell at home (our choice)
    return_k: float = 4.0               # return probability 1 - exp(-k / return_k) after stop k (our choice)
    return_speed: float = 1.5           # speed sigma factor on a return (our choice)
    return_rot: float = 0.25            # rotational std factor on a return (our choice)
    return_drift: float = 10.0          # RatInABox drift_to_random_strength_ratio on a return (our choice)
    home_scan: float = 0.5              # rotational std factor at home (our choice)
    p_start_home: float = 0.3           # probability that a path starts in HOME (our choice)
    hold_lag: int = 3                   # the continuous agent holds when this many cells ahead; 0: never (port check)
    home_fixed: str = ''                # '' : home is the path's start cell; 'corner': the corner cell (Y5)


VARIANTS = {
    'rodent': RodentParams(),
    'rodent_no_home': RodentParams(home_base=False),
    'rodent_no_wall': RodentParams(thigmotaxis=0.0),
    'rodent_home_corner': RodentParams(home_fixed='corner'),
    'rodent_thig08': RodentParams(thigmotaxis=0.8),
    'rodent_thig08_no_home': RodentParams(thigmotaxis=0.8, home_base=False),
}
THIG08_LABEL = 'non-default thigmotaxis chosen to produce wall running (RatInABox default 0.5 gives none)'
STAY_PREFIX = 'random_walk_stay'        # 'random_walk_stay<p>': the paper walk with an added stay probability p


def params_of(policy) -> RodentParams:
    """A variant name, a RodentParams, or a dict of RodentParams fields (missing fields default)."""
    if isinstance(policy, RodentParams):
        return policy
    if isinstance(policy, str):
        return VARIANTS[policy]
    return replace(RodentParams(), **dict(policy))


# ---------------------------------------------------------------- geometry of a World
class Geometry:
    """Passable cells of a World, a padded passability grid, the state index of every pose, and
    the all-pairs geodesic distance between cells (4-neighbour moves)."""

    def __init__(self, world):
        pose = np.asarray(world.pose, np.int64)
        cells, cell_of = np.unique(pose[:, :2], axis=0, return_inverse=True)
        self.cells, self.cell_of = cells, cell_of.ravel()                    # (n, 2) col, row
        self.n = len(cells)
        W, H = int(cells[:, 0].max()) + 2, int(cells[:, 1].max()) + 2
        self.passable = np.zeros((H + 1, W + 1), np.bool_)                    # [row, col]
        self.passable[cells[:, 1], cells[:, 0]] = True
        self.cell_id = np.full((H + 1, W + 1), -1, np.int64)
        self.cell_id[cells[:, 1], cells[:, 0]] = np.arange(self.n)
        # state of (cell, heading): the first state with that pose (worlds with sensor memory hold
        # several states per pose; the policy reads the pose only)
        self.state_of = np.full((self.n, 4), -1, np.int64)
        for s in range(len(pose) - 1, -1, -1):
            self.state_of[self.cell_of[s], pose[s, 2]] = s
        nb = np.full((self.n, 4), -1, np.int64)
        for d, (dc, dr) in enumerate(DIRS):
            nb[:, d] = self.cell_id[cells[:, 1] + dr, cells[:, 0] + dc]
        self.nb = nb
        self.dist = np.full((self.n, self.n), -1, np.int16)
        for src in range(self.n):
            row = self.dist[src]
            row[src] = 0
            q = deque([src])
            while q:
                u = q.popleft()
                for v in nb[u]:
                    if v >= 0 and row[v] < 0:
                        row[v] = row[u] + 1
                        q.append(v)
        if (self.dist < 0).any():
            raise ValueError('rodent policy: the passable cells are not connected')


def corner_cell(geo) -> int:
    """The passable cell with the smallest col + row (then the smallest col): the fixed home of Y5."""
    key = geo.cells[:, 0] + geo.cells[:, 1]
    cand = np.flatnonzero(key == key.min())
    return int(cand[np.argmin(geo.cells[cand, 0])])


def geometry(world) -> Geometry:
    g = getattr(world, '_rodent_geometry', None)
    if g is None:
        g = world._rodent_geometry = Geometry(world)
    return g


# ---------------------------------------------------------------- kernel
@njit(cache=True)
def _wall_terms(x, y, passable, d):
    """Walls within distance d of (x, y): returns arrays of (distance, nx, ny), the unit vector
    from the wall to the agent. Edges of the current cell bordering an impassable cell, and the
    corner points of impassable diagonal cells whose two orthogonal neighbours are passable."""
    c, r = int(np.floor(x)), int(np.floor(y))
    out = np.zeros((8, 3))
    k = 0
    fx, fy = x - c, y - r
    if not passable[r, c + 1] and 1.0 - fx <= d:
        out[k, 0], out[k, 1], out[k, 2] = 1.0 - fx, -1.0, 0.0; k += 1
    if not passable[r, c - 1] and fx <= d:
        out[k, 0], out[k, 1], out[k, 2] = fx, 1.0, 0.0; k += 1
    if not passable[r + 1, c] and 1.0 - fy <= d:
        out[k, 0], out[k, 1], out[k, 2] = 1.0 - fy, 0.0, -1.0; k += 1
    if not passable[r - 1, c] and fy <= d:
        out[k, 0], out[k, 1], out[k, 2] = fy, 0.0, 1.0; k += 1
    for dc in (-1, 1):
        for dr in (-1, 1):
            if not passable[r + dr, c + dc] and passable[r, c + dc] and passable[r + dr, c]:
                px = c + (1.0 if dc > 0 else 0.0)
                py = r + (1.0 if dr > 0 else 0.0)
                vx, vy = x - px, y - py
                dd = np.sqrt(vx * vx + vy * vy)
                if dd <= d and dd > 1e-9:
                    out[k, 0], out[k, 1], out[k, 2] = dd, vx / dd, vy / dd; k += 1
    return out[:k]


@njit(cache=True)
def _ndtr(z):
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


@njit(cache=True)
def _ndtri(p):
    """Inverse standard normal CDF (Acklam's rational approximation, refined by one Halley step
    with erfc: absolute error below 1e-12 on [1e-6, 1 - 1e-6])."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    dd = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    plow = 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((dd[0] * q + dd[1]) * q + dd[2]) * q + dd[3]) * q + 1)
    elif p > 1 - plow:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((dd[0] * q + dd[1]) * q + dd[2]) * q + dd[3]) * q + 1)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    e = 0.5 * math.erfc(-x / math.sqrt(2)) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


@njit(cache=True)
def _ray2norm(s, sigma):
    u = 1.0 - np.exp(-(s * s) / (2.0 * sigma * sigma))
    u = min(max(1e-6, u), 1.0 - 1e-6)
    return _ndtri(u)


@njit(cache=True)
def _norm2ray(z, sigma):
    u = _ndtr(z)
    return sigma * np.sqrt(-2.0 * np.log(1.0 - u))


@njit(cache=True)
def _step_dir(cur, tgt, h, dx, dy, nb, dist):
    """First direction of a shortest path from cell cur to cell tgt: prefer heading h, then the
    largest projection of the displacement (dx, dy: continuous target minus current); exact ties go
    to the first direction clockwise from h, so the choice is equivariant under rotations."""
    best = -1
    dcur = dist[tgt, cur]
    if nb[cur, h] >= 0 and dist[tgt, nb[cur, h]] == dcur - 1:
        return h
    score = -np.inf
    for i in range(4):                  # ties resolved in the order of the turn from h: no absolute direction
        d = (h + i) % 4
        v = nb[cur, d]
        if v >= 0 and dist[tgt, v] == dcur - 1:
            s = dx * (1.0 if d == 0 else (-1.0 if d == 2 else 0.0)) + dy * (1.0 if d == 1 else (-1.0 if d == 3 else 0.0))
            if s > score:
                score, best = s, d
    return best


@njit(cache=True)
def _move(st, cell, h, translate, target, sw, sv, nw, nv, passable, cell_id, cells, nb, dist,
          sig_v, tau_v, tau_w, thig, d_rep, k_rep, ret_drift):
    """One grid step of the continuous agent and the grid action that follows it. st = [x, y,
    theta, w, z] is updated in place; nw, nv: the (SUB,) noise draws of this step. target >= 0:
    the velocity relaxes toward the next cell of a shortest path to that cell. Returns the action."""
    dt = 0.05
    x, y, theta, w, z = st[0], st[1], st[2], st[3], st[4]
    sub = nw.shape[0]
    for k in range(sub):
        # rotational velocity: RatInABox OU (Euler), drift 0
        w += (1.0 / tau_w) * (0.0 - w) * dt + np.sqrt(2.0 * sw * sw / (tau_w * dt)) * nw[k] * dt
        theta += w * dt
        if not translate:
            continue
        speed = _norm2ray(z, sv)
        vx, vy = speed * np.cos(theta), speed * np.sin(theta)
        # speed: OU on the normal transform (noise 1, coherence tau_v)
        z += (1.0 / tau_v) * (0.0 - z) * dt + np.sqrt(2.0 / (tau_v * dt)) * nv[k] * dt
        snew = _norm2ray(z, sv)
        vx, vy = vx * snew / max(speed, 1e-12), vy * snew / max(speed, 1e-12)
        if target >= 0:          # drift toward the next cell of a shortest path to the target
            cc = cell_id[int(np.floor(y)), int(np.floor(x))]
            if cc == target:
                tx, ty = cells[target, 0] + 0.5, cells[target, 1] + 0.5
            else:
                hp = int(np.floor(theta / (np.pi / 2.0) + 0.5)) % 4      # own heading: no absolute preference
                d = _step_dir(cc, target, hp, cells[target, 0] + 0.5 - x, cells[target, 1] + 0.5 - y, nb, dist)
                nxt = nb[cc, d]
                tx, ty = cells[nxt, 0] + 0.5, cells[nxt, 1] + 0.5
            ex, ey = tx - x, ty - y
            en = np.sqrt(ex * ex + ey * ey) + 1e-12
            dvx, dvy = ex / en * sv * 1.2533, ey / en * sv * 1.2533     # Rayleigh mean = 1.2533 sigma
            a = dt * ret_drift / tau_v
            vx += a * (dvx - vx)
            vy += a * (dvy - vy)
        # walls: spring on the velocity, conveyor belt on the position (RatInABox)
        x0, y0 = x, y                     # RatInABox's prev_pos: before the conveyor belt
        walls = _wall_terms(x, y, passable, d_rep)
        vrep = k_rep * sig_v
        kk = vrep * vrep / (d_rep * d_rep)
        ax = ay = px = py = 0.0
        for i in range(walls.shape[0]):
            dd, nx_, ny_ = walls[i, 0], walls[i, 1], walls[i, 2]
            acc = kk * (d_rep - dd)
            ax += acc * nx_
            ay += acc * ny_
            ws = vrep * (1.0 - np.sqrt(max(0.0, 1.0 - (d_rep - dd) ** 2 / (d_rep * d_rep))))
            px += ws * nx_
            py += ws * ny_
        vx += 3.0 * (1.0 - thig) ** 2 * ax * dt
        vy += 3.0 * (1.0 - thig) ** 2 * ay * dt
        x += 6.0 * thig ** 2 * px * dt
        y += 6.0 * thig ** 2 * py * dt
        # integrate; a step from prev_pos that crosses a wall bounces as in RatInABox
        # (_check_and_handle_wall_collisions): the velocity is reflected off the wall, its speed set
        # to 0.5 x speed_mean, and the position is prev_pos + velocity dt, checked again. Two walls
        # crossed at once (a corner) reflect both components (one rule for both axes; RatInABox
        # takes the first wall of its list).
        nxp, nyp = x + vx * dt, y + vy * dt
        c0, r0 = int(np.floor(x0)), int(np.floor(y0))
        for _ in range(4):
            c1, r1 = int(np.floor(nxp)), int(np.floor(nyp))
            x_hit = not passable[r0, c1]
            y_hit = not passable[r1, c0]
            corner = (not x_hit) and (not y_hit) and (not passable[r1, c1])
            if not (x_hit or y_hit or corner):
                break
            if x_hit or corner:
                vx = -vx
            if y_hit or corner:
                vy = -vy
            sp_ = np.sqrt(vx * vx + vy * vy) + 1e-12
            vx, vy = vx * 0.5 * sig_v / sp_, vy * 0.5 * sig_v / sp_
            nxp, nyp = x0 + vx * dt, y0 + vy * dt
        else:
            nxp, nyp = x0, y0
        x, y = nxp, nyp
        sp_ = np.sqrt(vx * vx + vy * vy)
        if sp_ > 1e-12:
            theta = np.arctan2(vy, vx)
            z = _ray2norm(sp_, sv)
    # grid action
    ccell = cell_id[int(np.floor(y)), int(np.floor(x))]
    if ccell >= 0 and ccell != cell:
        d = _step_dir(cell, ccell, h, x - (cells[cell, 0] + 0.5), y - (cells[cell, 1] + 0.5), nb, dist)
        if d == h:
            a = 2
        elif d == (h + 1) % 4:
            a = 1
        elif d == (h + 3) % 4:
            a = 0
        else:                    # reversal: turn toward the continuous heading's side
            rel = np.sin(theta - h * np.pi / 2.0)
            a = 1 if rel >= 0 else 0
    else:
        dth = np.arctan2(np.sin(theta - h * np.pi / 2.0), np.cos(theta - h * np.pi / 2.0))
        if dth > np.pi / 4 + np.pi / 12:
            a = 1
        elif dth < -(np.pi / 4 + np.pi / 12):
            a = 0
        else:
            a = 3
    st[0], st[1], st[2], st[3], st[4] = x, y, theta, w, z
    return a


@njit(cache=True)
def _kernel(cell0, h0, home, mode0, passable, cell_id, cells, nb, dist,
            nw, nv, u_ev, u_ret, z0, w0,
            sig_v, tau_v, tau_w, sig_w, thig, d_rep, k_rep, home_base,
            p_end_prog, p_end_stop, p_end_home, return_k, ret_speed, ret_rot, ret_drift, home_scan, hold_lag):
    """One path. Units: cells and seconds. Returns actions (T,), grid cell and heading (T + 1,),
    mode (T,), continuous x, y (T + 1,), held (T,) and moving (T,) flags."""
    T = nw.shape[0]
    actions = np.empty(T, np.int64)
    gcell = np.empty(T + 1, np.int64)
    gh = np.empty(T + 1, np.int64)
    modes = np.empty(T, np.int64)
    xs = np.empty(T + 1)
    ys = np.empty(T + 1)
    held = np.zeros(T, np.bool_)
    moving = np.zeros(T, np.bool_)
    cell, h = cell0, h0
    x = cells[cell, 0] + 0.5
    y = cells[cell, 1] + 0.5
    theta = h * np.pi / 2.0
    w = w0
    z = z0
    mode = mode0
    progressing = True
    stops = 0
    gcell[0], gh[0], xs[0], ys[0] = cell, h, x, y
    for t in range(T):
        # mode transitions at the start of the step (resolved per grid step)
        if mode == 0:
            if u_ev[t] < p_end_home:
                mode, progressing, stops = 1, True, 0
        elif mode == 1:
            if progressing:
                if u_ev[t] < p_end_prog:
                    progressing = False
            else:
                if u_ev[t] < p_end_stop:
                    stops += 1
                    if home_base and u_ret[t] < 1.0 - np.exp(-stops / return_k):
                        mode = 2
                    progressing = True
        ccell = cell_id[int(np.floor(y)), int(np.floor(x))]
        hold = hold_lag > 0 and dist[ccell, cell] >= hold_lag
        held[t] = hold
        translate = (mode == 2 or (mode == 1 and progressing)) and not hold
        moving[t] = translate
        sw = sig_w * (ret_rot if mode == 2 else (home_scan if mode == 0 else 1.0))
        sv = sig_v * (ret_speed if mode == 2 else 1.0)
        st = np.array([x, y, theta, w, z])
        a = _move(st, cell, h, translate, home if mode == 2 else -1, sw, sv, nw[t], nv[t], passable, cell_id,
                  cells, nb, dist, sig_v, tau_v, tau_w, thig, d_rep, k_rep, ret_drift)
        x, y, theta, w, z = st[0], st[1], st[2], st[3], st[4]
        actions[t] = a
        modes[t] = mode
        if a == 0:
            h = (h + 3) % 4
        elif a == 1:
            h = (h + 1) % 4
        elif a == 2:
            if nb[cell, h] >= 0:
                cell = nb[cell, h]
        if mode == 2 and cell == home:
            mode = 0
        gcell[t + 1], gh[t + 1], xs[t + 1], ys[t + 1] = cell, h, x, y
    return actions, gcell, gh, modes, xs, ys, held, moving


# ---------------------------------------------------------------- paths
def _draws(rng, T, P: RodentParams):
    nw = rng.standard_normal((T, SUB))
    nv = rng.standard_normal((T, SUB))
    u_ev = rng.random(T)
    u_ret = rng.random(T)
    z0 = float(rng.standard_normal())
    w0 = float(rng.standard_normal()) * np.deg2rad(P.rot_std_deg)
    mode0 = HOME if (P.home_base and rng.random() < P.p_start_home) else TOUR
    return nw, nv, u_ev, u_ret, z0, w0, mode0


def _run(geo: Geometry, cell0, h0, home, draws, P: RodentParams):
    nw, nv, u_ev, u_ret, z0, w0, mode0 = draws
    hz = lambda mean: 1.0 - np.exp(-STEP_S / mean)
    return _kernel(int(cell0), int(h0), int(home), int(mode0), geo.passable, geo.cell_id, geo.cells, geo.nb,
                   geo.dist, nw, nv, u_ev, u_ret, z0, w0,
                   P.speed_mean / CELL, P.speed_coherence_time, P.rot_coherence_time, np.deg2rad(P.rot_std_deg),
                   P.thigmotaxis, P.wall_repel_distance / CELL, P.wall_repel_strength, P.home_base,
                   hz(P.prog_mean_s), hz(P.stop_mean_s), hz(P.home_mean_s), P.return_k, P.return_speed,
                   P.return_rot, P.return_drift, P.home_scan, P.hold_lag)


def paths_full(world, n: int, T: int, key: tuple, policy='rodent', start: int = 0, home=None,
               starts=None) -> dict:
    """n rodent paths with everything the movement report needs:
    states (n, T + 1) int32, actions (n, T) int8, mode (n, T), x, y (n, T + 1) continuous (cells),
    held, moving (n, T) bool, home (n,) home cell. `home` = (col, row) fixes the home cell (paths
    start there, heading uniform); else home is the start cell. `starts` (n,) gives explicit start
    states (the twin test) and skips the start draw. The world's transitions step the states; a
    stochastic transition draws from the path's Generator after the policy draws."""
    P = params_of(policy)
    geo = geometry(world)
    det = world.deterministic_next()
    out = dict(states=np.empty((n, T + 1), np.int32), actions=np.empty((n, T), np.int8),
               mode=np.empty((n, T), np.int8), x=np.empty((n, T + 1)), y=np.empty((n, T + 1)),
               held=np.empty((n, T), bool), moving=np.empty((n, T), bool), home=np.empty(n, np.int64))
    fixed = None if home is None else int(geo.cell_id[int(home[1]), int(home[0])])
    if home is not None and fixed < 0:
        raise ValueError(f'home {home} is not a passable cell')
    corner = None
    if P.home_fixed == 'corner' and home is None:
        corner = corner_cell(geo)              # home fixed, start drawn uniformly (module docstring)
    elif P.home_fixed not in ('', 'corner'):
        raise ValueError(f'home_fixed must be empty or corner, got {P.home_fixed!r}')
    for j in range(n):
        rng = np.random.default_rng([*key, start + j])
        if starts is not None:
            s0 = int(starts[j])
        elif fixed is not None:
            s0 = int(geo.state_of[fixed, int(rng.integers(4))])
        else:
            s0 = world.sample_start(rng)
        c0, h0 = int(geo.cell_of[s0]), int(world.pose[s0, 2])
        hc = fixed if fixed is not None else (corner if corner is not None else c0)
        acts, gcell, gh, modes, xs, ys, held, moving = _run(geo, c0, h0, hc, _draws(rng, T, P), P)
        st = np.empty(T + 1, np.int64)
        st[0] = s0
        for t in range(T):
            st[t + 1] = det[acts[t], st[t]] if det is not None else world.step(int(st[t]), int(acts[t]), rng)
        if not (np.array_equal(geo.cell_of[st], gcell) and np.array_equal(world.pose[st, 2], gh)):
            raise AssertionError('rodent kernel pose differs from the world transition')
        out['states'][j], out['actions'][j], out['mode'][j] = st, acts, modes
        out['x'][j], out['y'][j], out['held'][j], out['moving'][j], out['home'][j] = xs, ys, held, moving, hc
    return out


def paths(world, n: int, T: int, key: tuple, policy='rodent', start: int = 0, home=None):
    """(states (n, T + 1) int32, actions (n, T) int8): the signature of training.bridge.paths, so
    the online sampler can call it in place of the random walk (key = (ONLINE_STREAM, seed, b))."""
    out = paths_full(world, n, T, key, policy, start, home)
    return out['states'], out['actions']


class Rodent:
    """The policies.py interface (begin, act) for World.sample_path and generate.py. The whole path
    is computed at t = 0 from the start pose; act checks the pose at every step. Home is the start
    cell. The random-number order differs from `paths` (begin draws before the start state)."""

    def __init__(self, world, policy='rodent'):
        self.world, self.P = world, params_of(policy)
        self.geo = geometry(world)
        self.name = policy if isinstance(policy, str) else 'rodent_custom'

    def begin(self, rng, T):
        self.draws, self.actions = _draws(rng, T, self.P), None

    def act(self, t, key, rng):
        c, r, h = key
        cell = int(self.geo.cell_id[r, c])
        if t == 0:
            home = corner_cell(self.geo) if self.P.home_fixed == 'corner' else cell
            res = _run(self.geo, cell, h, home, self.draws, self.P)
            self.actions, self.gcell, self.gh = res[0], res[1], res[2]
        if self.gcell[t] != cell or self.gh[t] != h:
            raise AssertionError('Rodent.act: the pose differs from the planned path')
        return int(self.actions[t])


# ---------------------------------------------------------------- the paper's random walk, same output
def random_walk_full(world, n: int, T: int, key: tuple, start: int = 0) -> dict:
    """bridge.paths (the paper's random walk) in the paths_full format, for the movement report."""
    from project7_retention.training.bridge import paths as rw_paths
    st, ac = rw_paths(world, n, T, key, start=start)
    geo = geometry(world)
    xy = geo.cells[geo.cell_of[st]] + 0.5
    return dict(states=st, actions=ac, mode=np.full((n, T), TOUR, np.int8), x=xy[..., 0], y=xy[..., 1],
                held=np.zeros((n, T), bool), moving=ac == FORWARD, home=geo.cell_of[st[:, 0]])


def stay_paths(world, n: int, T: int, key: tuple, p_stay: float, start: int = 0):
    """The speed-matched walk 'random_walk_stay<p>' (module docstring): (states, actions)."""
    from project5_symmetry.environments.arena import PAPER_ACTION_PROBS
    p7 = np.asarray(PAPER_ACTION_PROBS[:7], float)
    p7 = p7 / p7.sum() * (1.0 - p_stay)
    p7[STOP] += p_stay
    det = world.deterministic_next()
    states, actions = np.empty((n, T + 1), np.int32), np.empty((n, T), np.int8)
    for j in range(n):
        rng = np.random.default_rng([*key, start + j])
        ac = rng.choice(7, size=T, p=p7)
        s = world.sample_start(rng)
        states[j, 0] = s
        for t in range(T):
            s = det[ac[t], s] if det is not None else world.step(int(s), int(ac[t]), rng)
            states[j, t + 1] = s
        actions[j] = ac
    return states, actions


def stay_of(policy: str) -> float:
    if not policy.startswith(STAY_PREFIX):
        raise ValueError(policy)
    p = float(policy[len(STAY_PREFIX):])
    if not 0.0 <= p < 1.0:
        raise ValueError(f'{policy}: stay probability must be in [0, 1)')
    return p


def policy_paths(world, n, T, key, policy='random_walk', start=0, home=None):
    """One entry point for every policy name: 'random_walk' (bridge.paths), 'random_walk_stay<p>'
    (stay_paths) or a rodent variant."""
    if policy == 'random_walk':
        from project7_retention.training.bridge import paths as rw_paths
        return rw_paths(world, n, T, key, start=start)
    if policy.startswith(STAY_PREFIX):
        return stay_paths(world, n, T, key, stay_of(policy), start)
    return paths(world, n, T, key, policy, start, home)


# ---------------------------------------------------------------- no-leakage tests
def twin_test(world, latent: str, n_pairs: int = 200, T: int = 200, seed: int = 0, policy='rodent',
              channels=('vision', 'hd'), home=None) -> dict:
    """Exact leakage test for one symmetry latent. For twin start states (same `base` class,
    different label) the policy runs with common random numbers. While the two observation streams
    (the noise-free means of `channels`) are identical, a policy that reads only its observation
    history and its own draws takes identical actions. Counts pairs and steps with different
    actions before the streams first differ. Home is each path's start cell; a fixed `home` cell
    (col, row) is the positive control: the return then reads the absolute position."""
    lat = world.latents[latent]
    P = params_of(policy)
    rng = np.random.default_rng([seed, 0x7717])
    base, lab = lat.base, lat.label
    pairs = []
    order = rng.permutation(world.N)
    for s in order:
        mates = np.flatnonzero((base == base[s]) & (lab != lab[s]))
        if len(mates):
            pairs.append((int(s), int(rng.choice(mates))))
        if len(pairs) >= n_pairs:
            break
    means = [world.channels[c].mean() for c in channels if c in world.channels]
    bad_pairs = bad_steps = steps_compared = 0
    first_diff = []
    for i, (s0, s1) in enumerate(pairs):
        outs = [paths_full(world, 1, T, (seed, 0x7718, i), P, starts=[s], home=home) for s in (s0, s1)]
        st0, st1 = outs[0]['states'][0], outs[1]['states'][0]
        same = np.ones(T + 1, bool)
        for m in means:
            same &= (m[st0] == m[st1]).all(1)
        diverge = int(np.argmin(same)) if not same.all() else T + 1
        k = min(diverge, T)                    # actions 0 .. diverge - 1 follow identical streams
        diff = outs[0]['actions'][0][:k] != outs[1]['actions'][0][:k]
        steps_compared += k
        bad_steps += int(diff.sum())
        bad_pairs += int(diff.any())
        first_diff.append(diverge)
    return dict(latent=latent, pairs=len(pairs), pairs_with_leak=bad_pairs, leak_steps=bad_steps,
                steps_compared=steps_compared, median_identical_steps=float(np.median(first_diff)) if pairs else 0.0)


def conditional_mi(a: np.ndarray, z: np.ndarray, post: np.ndarray, bins: int = 10, n_perm: int = 200,
                   seed: int = 0, null: str = 'paths', group: int = 0) -> dict:
    """Plug-in estimate of I(a; z | post) in bits: strata are the posterior vectors rounded to
    1 / bins; within each stratum the plug-in mutual information of the action and the latent value,
    weighted by the stratum's share. Null: z permuted within strata (n_perm times). For an exact
    posterior b = P(z | history), a policy that reads only the history gives I(a; z | b) = 0
    (b is sufficient for z given the history). Returns mi, the null mean and 95th percentile,
    excess = mi - null mean, and the permutation p-value.

    Null. 'iid': z permuted within strata across all samples. It treats autocorrelated steps as
    exchangeable and is anti-conservative for a policy with long bouts (measured 2026-11-20: the
    home-base rodent in the C4 arena without compass, where the exact twin test finds no leak, gave
    an excess of 0.0009 bits at p = 0.01). 'shift': a, z and post given as (paths, steps); z and
    post of each path rolled together by an offset in [steps / 4, 3 steps / 4]; also anti-conservative
    (the wrap point adds a bout boundary, which lowers the surrogate's bias; known-answer test).
    'paths' (default): the paths' (z, post) pairs are permuted across paths, so action path i meets
    the latent and posterior of path j; exact for independent paths under independence of a from
    (z, post), and conservative for conditional independence when a depends on post. It is not
    exact when the latent's sequence depends on the action sequence at other times (the timing of
    a change of quadrant depends on movement), which the permutation breaks.
    'group' (for a latent whose first `group` values are permuted cyclically by an exact symmetry of
    the world, such as quarter_turn with group = 4): each path's z is shifted by a random element of
    the cyclic group (values >= group unchanged) and post's first `group` columns are rolled the same
    way. Under no leakage and a symmetric start, the shifted path has the same distribution as the
    original, so the null is exact."""
    kind = null
    a2, z2 = np.asarray(a), np.asarray(z)
    p2 = np.asarray(post).reshape(*z2.shape, -1)
    if null in ('shift', 'paths') and a2.ndim != 2:
        raise ValueError(f"null={null!r} needs (paths, steps) arrays")
    a = a2.ravel()
    z = z2.ravel()
    post = p2.reshape(len(a), -1)
    A, K = int(a.max()) + 1, int(z.max()) + 1

    def strata_of(pp):
        key = np.round(pp * bins).astype(np.int64)
        return np.unique(key, axis=0, return_inverse=True)[1].ravel()

    strata = strata_of(post)

    def mi_of(zz, strata=strata):
        joint = np.zeros((strata.max() + 1, A, K))
        np.add.at(joint, (strata, a, zz), 1.0)
        n_s = joint.sum((1, 2))
        pa = joint.sum(2) / np.maximum(n_s, 1)[:, None]
        pz = joint.sum(1) / np.maximum(n_s, 1)[:, None]
        pj = joint / np.maximum(n_s, 1)[:, None, None]
        with np.errstate(divide='ignore', invalid='ignore'):
            term = np.where(pj > 0, pj * np.log2(pj / (pa[:, :, None] * pz[:, None, :])), 0.0)
        return float((term.sum((1, 2)) * n_s).sum() / n_s.sum())

    mi = mi_of(z)
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_perm)
    if null == 'iid':
        order = np.argsort(strata, kind='stable')
        bounds = np.flatnonzero(np.diff(strata[order])) + 1
        for i in range(n_perm):
            zz = z.copy()
            for g in np.split(order, bounds):
                zz[g] = z[rng.permutation(g)]
            nulls[i] = mi_of(zz)
    elif null == 'shift':
        n, T = z2.shape
        rows = np.arange(n)[:, None]
        for i in range(n_perm):
            off = rng.integers(T // 4, 3 * T // 4 + 1, size=n)
            idx = (np.arange(T)[None, :] + off[:, None]) % T
            zz, pp = z2[rows, idx].ravel(), p2[rows, idx].reshape(len(a), -1)
            nulls[i] = mi_of(zz, strata_of(pp))
    elif null == 'group':
        if not 2 <= group <= K:
            raise ValueError('null=group needs 2 <= group <= number of latent values')
        n = z2.shape[0]
        for i in range(n_perm):
            k = rng.integers(group, size=n)[:, None]
            zz = np.where(z2 < group, (z2 + k) % group, z2)
            pp = p2.copy()
            for j in range(n):
                pp[j, :, :group] = np.roll(p2[j, :, :group], int(k[j, 0]), axis=-1)
            nulls[i] = mi_of(zz.ravel(), strata_of(pp.reshape(len(a), -1)))
    elif null == 'paths':
        n = z2.shape[0]
        for i in range(n_perm):
            perm = rng.permutation(n)
            nulls[i] = mi_of(z2[perm].ravel(), strata_of(p2[perm].reshape(len(a), -1)))
    else:
        raise ValueError(f'null must be iid, shift, paths or group, got {null!r}')
    null = nulls
    return dict(mi_bits=mi, null_mean=float(null.mean()), null_p95=float(np.quantile(null, 0.95)),
                excess_bits=float(mi - null.mean()), p=float((1 + (null >= mi).sum()) / (1 + n_perm)),
                n=len(a), strata=int(strata.max() + 1), null_kind=kind)


def oracle_leak(world, latent: str, states, actions, seed: int = 0, chunk: int = 200, **mi_kw) -> dict:
    """I(a_t; latent_t | exact posterior) along given paths. The filter observes every state
    channel of the world and the full action identity (an exact efference copy replaces the world's
    action channels); with a policy that reads only the history, pi(a | s, history) does not depend
    on s and cancels, so a uniform pi gives the exact posterior. Peak memory: oracle.run on
    `chunk` paths (its docstring)."""
    from dataclasses import replace as dc_replace
    from project7_retention.pomdp import oracle, senses
    w = dc_replace(world, action_channels={'self_motion': senses.self_motion(world.A, 0.0)})
    obs = w.observe(np.asarray(states), np.asarray(actions, np.int64), seed)
    res = oracle.run(w, np.full(w.A, 1.0 / w.A), states, obs, latents=[latent], ks=(1,), chunk=chunk)[latent]
    T = actions.shape[1]
    post = res['post'][:, :T]
    return conditional_mi(np.asarray(actions, np.int64), res['true'][:, :T], post, **mi_kw)


# ---------------------------------------------------------------- movement report
def movement_stats(world, out: dict, near_wall_cells: int = 1) -> dict:
    """Per-policy movement descriptors (master spec 4.10), from paths_full output:
    speed (m/s) of the continuous agent per grid step and its quantiles; turning rate (deg/s) from
    the continuous heading; grid action fractions; time near walls (grid cell within
    `near_wall_cells` of an impassable cell); stop rate and scan rate (per minute: a stop is a grid
    step with no translation following one with translation; a scan is a turn action at a step
    with no forward move in the step before or after); home-base strength (fraction of steps in the
    home cell); coverage over time (mean fraction of cells visited after t steps)."""
    geo = geometry(world)
    st, ac = out['states'], out['actions'].astype(np.int64)
    n, T = ac.shape
    x, y = out['x'] * CELL, out['y'] * CELL
    v = np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)) / STEP_S
    heading = np.arctan2(np.diff(y, axis=1), np.diff(x, axis=1))
    ok = v > 1e-6
    turn = np.abs(np.angle(np.exp(1j * (heading[:, 1:] - heading[:, :-1]))))[ok[:, 1:] & ok[:, :-1]]
    cell = geo.cell_of[st]
    c, r = geo.cells[cell, 0], geo.cells[cell, 1]
    k = near_wall_cells
    near = np.zeros_like(cell, bool)
    for dc in range(-k, k + 1):
        for dr in range(-k, k + 1):
            near |= ~geo.passable[np.clip(r + dr, 0, geo.passable.shape[0] - 1),
                                  np.clip(c + dc, 0, geo.passable.shape[1] - 1)]
    fwd = ac == FORWARD
    moved = cell[:, 1:] != cell[:, :-1]
    stop_onsets = (~moved[:, 1:] & moved[:, :-1]).sum()
    still = ~moved
    still_ctx = still.copy()
    still_ctx[:, 1:] &= still[:, :-1]
    scans = ((ac == LEFT) | (ac == RIGHT)) & still_ctx
    minutes = n * T * STEP_S / 60.0
    visited = np.zeros((n, geo.n), bool)
    cover = np.empty(T + 1)
    for t in range(T + 1):
        visited[np.arange(n), cell[:, t]] = True
        cover[t] = visited.sum(1).mean() / geo.n
    return dict(
        n_paths=n, T=T, step_s=STEP_S, cell_m=CELL,
        speed_mean_ms=float(v.mean()), speed_q=[float(q) for q in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])],
        speed_moving_mean_ms=float(v[ok].mean()) if ok.any() else 0.0,
        turn_deg_per_step_median=float(np.rad2deg(np.median(turn))) if turn.size else float('nan'),
        action_fraction={nm: float((ac == i).mean()) for i, nm in enumerate(('left', 'right', 'forward', 'stop'))},
        moves_per_step=float(moved.mean()),
        near_wall_fraction=float(near.mean()), near_wall_fraction_cells=float(_near_cells(geo, k)),
        near_wall_outside_home=float(near[:, :-1][out['mode'] != HOME].mean()) if (out['mode'] != HOME).any() else None,
        near_wall_moving=float(near[:, :-1][moved].mean()) if moved.any() else None,
        stops_per_min=float(stop_onsets / minutes), scans_per_min=float(scans.sum() / minutes),
        home_fraction=float((cell == out['home'][:, None]).mean()),
        mode_fraction={nm: float((out['mode'] == i).mean()) for i, nm in enumerate(('home', 'tour', 'return'))},
        held_fraction=float(out['held'].mean()),
        speed_by_mode_ms={nm: float(v[(out['mode'] == i) & ok].mean()) if ((out['mode'] == i) & ok).any() else None
                          for i, nm in enumerate(('home', 'tour', 'return'))},
        straightness_by_mode=_straightness(out, geo),
        coverage=cover.tolist())


def _straightness(out, geo):
    """Per mode, the mean over bouts of net displacement / path length of the continuous agent
    (1 = straight), over bouts of at least 4 steps with a path of at least 1 cell."""
    res = {}
    for i, nm in ((TOUR, 'tour'), (RETURN, 'return')):
        vals = []
        for j in range(out['mode'].shape[0]):
            m = out['mode'][j] == i
            edges = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(int), [0]])))
            for a, b in zip(edges[::2], edges[1::2]):
                if b - a < 4:
                    continue
                x, y = out['x'][j, a:b + 1], out['y'][j, a:b + 1]
                L = np.hypot(np.diff(x), np.diff(y)).sum()
                if L >= 1.0:
                    vals.append(np.hypot(x[-1] - x[0], y[-1] - y[0]) / L)
        res[nm] = dict(mean=float(np.mean(vals)) if vals else None, n_bouts=len(vals))
    return res


def _near_cells(geo, k):
    c, r = geo.cells[:, 0], geo.cells[:, 1]
    near = np.zeros(geo.n, bool)
    for dc in range(-k, k + 1):
        for dr in range(-k, k + 1):
            near |= ~geo.passable[r + dr, c + dc]
    return near.mean()


def describe() -> dict:
    """Parameters and sources, for result files."""
    return dict(cell_m=CELL, dt_s=DT, sub=SUB, step_s=STEP_S, ratinabox=RATINABOX, source=RATINABOX_SOURCE,
                variants={k: asdict(v) for k, v in VARIANTS.items()})
