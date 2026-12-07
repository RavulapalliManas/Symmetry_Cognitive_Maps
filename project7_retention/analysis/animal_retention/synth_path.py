"""Synthetic parallel-maze sessions with a known time order, split into the deposit's five columns, to test rats.align.
Geometry in pixels as in the deposit: four boxes 114 x 133 px side by side, openings 64 px wide in the side facing a
corridor of 66 px. The walker has a persistent heading, a log-normal speed (median step 1.0 px, 99th percentile about
6 px at 50 Hz, as measured in the deposit) and pauses; positions are rounded to whole pixels; tracking losses delete
samples (about 1.5% of the session). Peak memory: 5.4e4 x 8 doubles, under 10 MB."""
from __future__ import annotations

import numpy as np

W, H, GAP, DOOR, CORR = 114.0, 133.0, 20.0, 64.0, 66.0


def region(x, y):
    """0-3 compartment, 4 corridor, -1 wall."""
    total = 4 * W + 3 * GAP
    if -CORR <= y < 0 and 0 <= x <= total:
        return 4
    if 0 <= y <= H:
        for k in range(4):
            x0 = k * (W + GAP)
            if x0 <= x <= x0 + W:
                return k
    return -1


def legal(x0, y0, x1, y1):
    a, b = region(x0, y0), region(x1, y1)
    if b < 0:
        return False
    if a == b:
        return True
    if a != 4 and b != 4:
        return False
    k = a if a != 4 else b
    mid = k * (W + GAP) + W / 2
    return abs(x1 - mid) < DOOR / 2 and abs(x0 - mid) < DOOR / 2


def session(seed, T=53000):
    r = np.random.default_rng(seed)
    x, y, th = 250.0, -30.0, 0.0
    pause, ls = 0, 0.0
    P = np.zeros((T, 2)); R = np.zeros(T, int)
    goal, left = None, 0
    for t in range(T):
        ls = 0.97 * ls + 0.24 * r.normal() * 0.9
        if pause == 0 and r.random() < 0.006:
            pause = int(r.exponential(60))
        sp = 0.0 if pause > 0 else 1.3 * np.exp(0.75 * ls)
        pause = max(0, pause - 1)
        if left == 0:                          # walk toward a random place of the maze's present or a neighbouring region
            k = r.integers(4) if r.random() < 0.6 else region(x, y) % 4
            goal = (k * (W + GAP) + r.uniform(5, W - 5), r.uniform(5, H - 5)) if r.random() < 0.75 else (r.uniform(5, 4 * W), r.uniform(-60, -5))
            left = int(r.exponential(350)) + 30
        left -= 1
        here, there = region(x, y), region(*goal)
        tx, ty = goal
        if here != there:
            k = here if here != 4 else there
            mid = k * (W + GAP) + W / 2
            tx, ty = mid + 22 * np.sin(0.01 * t), (-12.0 if here != 4 else 12.0)
            if abs(x - mid) > DOOR / 2 - 6 and here == 4:
                ty = -20.0
            if here != 4 and abs(x - mid) > DOOR / 2 - 6:
                ty = 14.0
        if np.hypot(tx - x, ty - y) < 6 and here == there:
            left = 0
        dth = np.arctan2(ty - y, tx - x) - th
        th += 0.12 * np.arctan2(np.sin(dth), np.cos(dth)) + 0.12 * r.normal()
        nx, ny = x + sp * np.cos(th), y + sp * np.sin(th)
        if legal(x, y, nx, ny):
            x, y = nx, ny
        else:
            th += r.normal() * 1.5
        P[t] = x, y; R[t] = region(x, y)
    keep = np.ones(T, bool)
    for s in r.integers(0, T - 60, 25):
        keep[s:s + r.integers(5, 60)] = False
    return np.round(P[keep] + 150.0), R[keep]


def columns(P, R):
    """The five columns plus the true time of every sample, and the geometry rats.align needs."""
    raw = [P[R == c].astype(float) for c in range(5)]
    t = [np.flatnonzero(R == c) for c in range(5)]
    boxes = [(150 + k * (W + GAP), 150 + k * (W + GAP) + W, 150.0, 150.0 + H) for k in range(4)]
    centres = np.array([[(b[0] + b[1]) / 2, (b[2] + b[3]) / 2] for b in boxes])
    return raw, t, boxes, centres, np.full(4, 90.0)
