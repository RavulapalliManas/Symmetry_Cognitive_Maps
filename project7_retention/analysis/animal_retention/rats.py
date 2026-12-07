"""Harland et al. 2017 deposit (hdl 11667/99): sessions, time order, visits and spike times.

The deposit has no timestamps. Per cell: five sample columns (four compartments, one corridor), each in time order.
The session is rebuilt by interleaving the columns: at each door, an exact alignment (dynamic programming) chooses where
the corridor path is interrupted and where the compartment path is cut, so that the summed step cost (distance from the
constant-velocity prediction) is least. The corridor column fixes the order across doors. Every sample is used once.
Spikes are stored as the positions of the sample they fell on, in time order within a column. A spike is placed by a
monotone match: earliest feasible sample (forward pass) and latest feasible sample (backward pass).

Frames: 'raw' = camera pixels. Parallel compartments are stored in raw pixels. Radial ones are stored turned with the
door at low y; raw = centre + R(theta - 90 deg) (p - centre), theta = direction of the compartment from the hub
(harland_partner.py). Local cm: u 0..36 across, v 0..42 from the door (box 35 x 40 cm, edges as in harland_partner).

Peak memory: one session, 5.5e4 samples; alignment tables of a door 2,500 x 4,000 x 18 B = 180 MB, cost tables
2 x 2,500 x 4,000 x 8 B = 160 MB (measured peak in run logs).
"""
from __future__ import annotations

import numpy as np
import numba as nb

from project5_symmetry.analysis import harland_partner as HP

DT = 0.02
PX_PER_CM = 114.24 / 36.0      # the box is rescaled to 36 cm across in harland_partner; see verify()
S_PX, CAP, CROSS_PEN = 1.5, 15.0, 0.5     # px, cost units, cost units; chosen on synthetic sessions (synth_path), not on spikes
NEAR_V, NEAR_U = 12.0, 45.0    # px: a sample is at the door if it is this near the door line and the door's middle


def rotation(theta_deg):
    a = np.deg2rad(theta_deg - 90.0)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def step_cost(A, B, V, s_px, cap):
    """Cost of the step A -> B when the previous step was V: distance from A + 0.7 V (at most the plain distance + 3 px),
    in units of s_px, capped. Tracking losses sit at the cap."""
    d = np.hypot(B[..., 0] - A[..., 0], B[..., 1] - A[..., 1])
    r = np.hypot(B[..., 0] - A[..., 0] - 0.7 * V[..., 0], B[..., 1] - A[..., 1] - 0.7 * V[..., 1])
    return np.minimum(np.minimum(r, d + 3.0) / s_px, cap + d / 100.0)


@nb.njit(cache=False)
def lattice(stay_c, stay_r, inn, out, pen):
    """Exact (dynamic programming) alignment of one compartment's candidate cuts with the corridor's candidate cuts at its
    door. O(p, b): outside, compartment paused at cut p, corridor cut b to decide. I(a, b): inside, compartment cut a to
    decide, corridor paused at cut b. O(p,b)->O(p,b+1) stay_r[b]; O(p,b)->I(p+1,b) inn[b,p]+pen; I(a,b)->I(a+1,b)
    stay_c[a]; I(a,b)->O(a,b+1) out[a,b]+pen. Cut 0 = before the first sample, the last cut = after the last sample.
    Returns the visits (enter cut p, leave cut a, corridor cut b) and the total cost."""
    n, m = len(stay_c), len(stay_r)
    O = np.full((n, m + 1), 1e18); I = np.full((n + 1, m + 1), 1e18)
    bO = np.zeros((n, m + 1), np.int8); bI = np.zeros((n + 1, m + 1), np.int8)
    O[0, 0] = 0.0
    for b in range(m + 1):
        for a in range(n):
            if b > 0 and O[a, b - 1] + stay_r[b - 1] < O[a, b]:
                O[a, b] = O[a, b - 1] + stay_r[b - 1]; bO[a, b] = 1
            if b > 0 and I[a, b - 1] + out[a, b - 1] + pen < O[a, b]:
                O[a, b] = I[a, b - 1] + out[a, b - 1] + pen; bO[a, b] = 2
            if b < m and O[a, b] + inn[b, a] + pen < I[a + 1, b]:
                I[a + 1, b] = O[a, b] + inn[b, a] + pen; bI[a + 1, b] = 2
            if I[a, b] + stay_c[a] < I[a + 1, b]:
                I[a + 1, b] = I[a, b] + stay_c[a]; bI[a + 1, b] = 1
    vis = []
    a, b, inside, leave = n - 1, m, False, -1
    while True:
        if not inside:
            if a == 0 and b == 0:
                break
            if bO[a, b] == 1:
                b -= 1
            elif bO[a, b] == 2:
                b -= 1; inside = True; leave = a
            else:
                break
        else:
            if bI[a, b] == 1:
                a -= 1
            else:
                a -= 1; inside = False; vis.append((a, leave, b))
    return vis, O[n - 1, m]


BIG = 1e12


def align(raw, near, s_px=S_PX, cap=CAP, pen=CROSS_PEN, end_pen=10.0):
    """Interleave the columns. Returns col (T,) and the list of crossings costs; every door is solved on its own."""
    R = raw[4]; M = len(R)
    vr = np.r_[[[0, 0]], np.diff(R, axis=0)]
    events, total = [], 0.0
    for k in range(4):
        C = raw[k]; N = len(C)
        vc = np.r_[[[0, 0]], np.diff(C, axis=0)]
        nc, nr = near[k][:, k], near[4][:, k]
        cc = np.r_[0, np.flatnonzero(nc[1:] | nc[:-1]) + 1, N]
        rc = np.r_[0, np.flatnonzero(nr[1:] | nr[:-1]) + 1, M]
        i, j = cc[1:-1], rc[1:-1]
        stay_c = np.r_[BIG, step_cost(C[i - 1], C[i], vc[i - 1], s_px, cap), BIG]
        stay_r = np.r_[0.0, step_cost(R[j - 1], R[j], vr[j - 1], s_px, cap), 0.0]
        inn = np.full((len(rc), len(cc)), end_pen); out = np.full((len(cc), len(rc)), end_pen)
        inn[1:-1, :-1] = step_cost(R[j - 1][:, None], C[cc[:-1]][None], vr[j - 1][:, None], s_px, cap)
        out[1:, 1:-1] = step_cost(C[cc[1:] - 1][:, None], R[j][None], vc[cc[1:] - 1][:, None], s_px, cap)
        inn[:, -1] = BIG; out[0] = BIG; inn[-1] = BIG; out[:, 0] = BIG
        vis, cost = lattice(stay_c, stay_r, inn, out, pen)
        total += cost
        for (p, a, b) in vis:
            jr = rc[b]
            events.append((int(jr), k, int(cc[p]), int(cc[a])))
    events.sort()
    col, dup = [], 0
    prev = 0
    for q, (jr, k, i0, i1) in enumerate(events):
        dup += int(q > 0 and jr == events[q - 1][0])
        col.append(np.full(jr - prev, 4)); col.append(np.full(i1 - i0, k)); prev = jr
    col.append(np.full(M - prev, 4))
    return np.concatenate(col).astype(np.int8), events, total, dup


def order_of(col, L):
    """Sample index within its column for every step."""
    i = np.zeros(len(col), int)
    for c in range(5):
        m = col == c
        assert m.sum() == L[c]
        i[m] = np.arange(L[c])
    return i


@nb.njit(cache=False)
def match(S, Q):
    """Earliest and latest feasible sample of each spike (monotone, several spikes per sample allowed).
    Returns lo, hi (-1 where the spike cannot be matched)."""
    n, m = len(S), len(Q)
    lo = np.full(n, -1); hi = np.full(n, -1)
    j = 0
    for s in range(n):
        k = j
        while k < m and (abs(S[s, 0] - Q[k, 0]) > 0.01 or abs(S[s, 1] - Q[k, 1]) > 0.01):
            k += 1
        if k < m:
            lo[s] = k; j = k
    j = m - 1
    for s in range(n - 1, -1, -1):
        k = j
        while k >= 0 and (abs(S[s, 0] - Q[k, 0]) > 0.01 or abs(S[s, 1] - Q[k, 1]) > 0.01):
            k -= 1
        if k >= 0:
            hi[s] = k; j = k
    return lo, hi


def door_flags(raw, centres, theta, boxes):
    """near[column][sample, compartment]: the sample is at that compartment's door (door line at local low y)."""
    near = []
    for p in raw:
        f = np.zeros((len(p), 4), bool)
        for c in range(4):
            q = (p - centres[c]) @ rotation(theta[c]); h2 = (boxes[c][3] - boxes[c][2]) / 2
            f[:, c] = (np.abs(q[:, 1] + h2) < NEAR_V) & (np.abs(q[:, 0]) < NEAR_U)
        near.append(f)
    return near


def load_session(rat, date, cfg, cells, mirror=False, **kw):
    row = 1 if cfg == 'Parallel' else 2
    P0 = HP.load_cell_array(cells[0][2], 'position_accu')
    pos = [P0[row, c].astype(float) for c in range(5)]
    boxes = [HP.comp_box(pos[c]) for c in range(4)]
    centres = np.array([[(b[0] + b[1]) / 2, (b[2] + b[3]) / 2] for b in boxes])
    if cfg == 'Radial':
        hx, hy, _ = HP.fit_circle(centres)
        theta = np.degrees(np.arctan2(centres[:, 1] - hy, centres[:, 0] - hx))
    else:
        theta = np.full(4, 90.0)
    raw = []
    for c in range(4):
        d = pos[c] - centres[c]
        if mirror:
            d = d * [-1, 1]
        raw.append(centres[c] + d @ rotation(theta[c]).T)
    raw.append(pos[4])
    near = door_flags(raw, centres, theta, boxes)
    col, events, cost, dup = align(raw, near, **kw)
    L = np.array([len(p) for p in pos])
    ix = order_of(col, L)
    T = len(col)
    XY = np.zeros((T, 2)); loc = np.full((T, 2), np.nan)
    t_of = []
    for c in range(5):
        m = np.flatnonzero(col == c)
        t_of.append(m)
        XY[m] = raw[c]
        if c < 4:
            b = boxes[c]
            loc[m] = np.c_[(pos[c][:, 0] - b[0]) / (b[1] - b[0]) * HP.BOX_W, (pos[c][:, 1] - b[2]) / (b[3] - b[2]) * HP.BOX_H]
    spikes, stats = [], []
    for cid, fs, fp in cells:
        S = HP.load_cell_array(fs, 'spikes_accu')
        lo_t, hi_t, nun, n_all, bad = [], [], 0, 0, 0
        for c in range(5):
            s = S[row, c]
            s = s.astype(float) if s.size else np.zeros((0, 2))
            n_all += len(s)
            fin = np.isfinite(s).all(1); bad += int((~fin).sum()); s = s[fin]
            if not len(s):
                continue
            lo, hi = match(s, pos[c])
            ok = (lo >= 0) & (hi >= 0) & (lo <= hi)
            nun += int((~ok).sum())
            lo_t.append(t_of[c][lo[ok]]); hi_t.append(t_of[c][hi[ok]])
        lo_t = np.concatenate(lo_t) if lo_t else np.zeros(0, int); hi_t = np.concatenate(hi_t) if hi_t else np.zeros(0, int)
        spikes.append((lo_t, hi_t)); stats.append(dict(cell=cid, n=n_all, unmatched=nun, nan=bad))
    return dict(rat=rat, date=date, cfg=cfg, col=col, ix=ix, XY=XY, loc=loc, cost=cost, events=events, dup=dup, L=L, theta=theta, boxes=boxes,
                centres=centres, spikes=spikes, stats=stats, cells=[c[0] for c in cells], raw=raw, pos=pos)


def visits(col, min_gap_s):
    """Compartment visits: runs of one compartment; corridor runs shorter than min_gap_s between two runs of the same
    compartment do not end the visit. Returns (visit id per sample, -1 outside a compartment), list of (comp, t0, t1)."""
    T = len(col)
    e = np.flatnonzero(np.diff(col) != 0) + 1
    lo = np.r_[0, e]; hi = np.r_[e, T]
    V = []
    for a, b in zip(lo, hi):
        c = col[a]
        if c == 4:
            continue
        if V and V[-1][0] == c and (a - V[-1][2]) * DT < min_gap_s:
            V[-1][2] = b
        else:
            V.append([int(c), int(a), int(b)])
    vid = np.full(T, -1)
    for i, (c, a, b) in enumerate(V):
        s = np.arange(a, b); vid[s[col[s] == c]] = i
    return vid, [tuple(v) for v in V]


