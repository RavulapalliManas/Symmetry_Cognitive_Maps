#!/usr/bin/env python3
"""Figure 1 (overview), redrawn as one visual system.

Contract
  Claim: a network that predicts its next view from its view and its movement must give one state to positions
         that a symmetry relates, unless its head-direction signal reads differently there; this predicts
         repeated fields in translated rooms and remapping in rotated rooms.
  a  the model: environment x_t -> egocentric view o_t -> recurrent world model (state h_t), driven by the
     movement input a_t -> predicted views o_{t+1..t+k}.
  b  the principle: symmetry -> identical inputs -> one state -> the folded arena X/G, with C1/C2/C4 as cases
     and one orbit collapsing under the quotient map pi.
  c  the consequence: translated rooms share a directional frame (fields repeat), rotated rooms do not
     (fields remap), with the animal studies that report each.
  Archetype: schematic-led composite. Backend: Python/matplotlib. Width 180 mm (eLife full width), every
  glyph >= 6 pt, editable text (pdf.fonttype 42).

Colour semantics (fixed across panels)
  blue    spatial layout: landmarks and floor geometry (shades = distinct landmark identities)
  orange  heading: the agent's heading, the heading input, rotations
  navy    symmetry and quotient: orbits, the map pi, X/G, translations of a layout
  grey    background, walls, unobserved space
  green   animal data (citations of the observed result)

Landmark geometry is the real geometry of the arenas (environments/arena.py, environments/compartment_arenas.py).
usage: python3 project5_symmetry/analysis/fig1_overview_v2.py --figs project5_symmetry/Report/elife/figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project5_symmetry.environments import arena as A  # noqa: E402
from project5_symmetry.environments.compartment_arenas import CompartmentArena  # noqa: E402

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'mathtext.fontset': 'stixsans',
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
})

# ---- semantic palette --------------------------------------------------------------------------
BLUE = ['#1F4E79', '#4A7FB5', '#8DB3DA', '#C3D7EC']     # landmark identities, dark to light
FLOOR, GRIDC, WALL = '#F1F2F4', '#E1E3E7', '#8C9096'
ORANGE, NAVY, GREEN, INK, MUTE = '#D9822B', '#1B2A49', '#2E7D5B', '#1E1E1E', '#7A7F87'
LW_ARROW, LW_THIN = 0.9, 0.6
FS_LETTER, FS_TITLE, FS_MAIN, FS_SUB, FS_CITE = 9.5, 8.0, 7.6, 7.2, 6.4   # pt; math subscripts of FS_SUB stay >= 5 pt
MM = 1 / 25.4

# landmark RGB (environments/arena.py) -> identity index
LM_INDEX = {tuple(A.BLUE): 0, tuple(A.RED): 1, tuple(A.GREEN): 2, tuple(A.YELLOW): 3}


def tiles_for(cond):
    env = A.SymmetryArena(shape='square', size=18, U=4, symmetry_condition=cond, use_landmarks=True)
    return env._get_landmark_tiles()                            # {(row, col): rgb}, 1-based


def colour(rgb, ident_map=None):
    k = LM_INDEX.get(tuple(rgb), 0)
    return BLUE[ident_map[k] if ident_map else k]


# ---- primitives (all in millimetres of the band axes) ------------------------------------------
def arrow(ax, p0, p1, color=INK, lw=LW_ARROW, rad=0.0, z=5):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=6.5, lw=lw, color=color,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0, zorder=z))


def arena(ax, x0, y0, size, tiles, N=18, ident_map=None, grid=False, wall_lw=0.7):
    c = size / N
    ax.add_patch(Rectangle((x0, y0), size, size, facecolor=FLOOR, edgecolor='none', zorder=1))
    if grid:
        for i in range(1, N):
            ax.plot([x0 + i * c] * 2, [y0, y0 + size], color=GRIDC, lw=0.25, zorder=1.5)
            ax.plot([x0, x0 + size], [y0 + i * c] * 2, color=GRIDC, lw=0.25, zorder=1.5)
    for (r, cc), rgb in tiles.items():
        ax.add_patch(Rectangle((x0 + (cc - 1) * c, y0 + (N - r) * c), c, c, facecolor=colour(rgb, ident_map),
                               edgecolor='none', zorder=2))
    ax.add_patch(Rectangle((x0, y0), size, size, facecolor='none', edgecolor=WALL, lw=wall_lw, zorder=3))


def agent(ax, x, y, s, heading, color=ORANGE, z=7):
    """Triangle pointing along heading (0 E, 1 S, 2 W, 3 N), centred at (x, y), side ~ s."""
    ang = {0: 0, 1: -90, 2: 180, 3: 90}[heading] * np.pi / 180
    pts = [(x + s * 0.62 * np.cos(ang + a), y + s * 0.62 * np.sin(ang + a)) for a in (0, 2.45, -2.45)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor='white', lw=0.4, zorder=z))


def ego_view(tiles, pos, heading, F=7, N=18):
    """The agent's F x F egocentric view, computed from the tile map: forward is up, agent at bottom centre.
    Returns an (F, F) array of identity indices: -1 floor, -2 outside the arena, 0..3 landmark identity."""
    fwd = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}[heading]           # (dcol, drow)
    right = {0: (0, 1), 1: (-1, 0), 2: (0, -1), 3: (1, 0)}[heading]
    V = np.full((F, F), -1)
    for j in range(F):
        d = F - 1 - j
        for i in range(F):
            l = i - F // 2
            c = pos[0] + d * fwd[0] + l * right[0]
            r = pos[1] + d * fwd[1] + l * right[1]
            if not (1 <= c <= N and 1 <= r <= N):
                V[j, i] = -2
            elif (r, c) in tiles:
                V[j, i] = LM_INDEX.get(tuple(tiles[(r, c)]), 0)
    return V


def view(ax, x0, y0, size, V, ident_map=None):
    F = V.shape[0]; c = size / F
    for j in range(F):
        for i in range(F):
            v = V[j, i]
            col = '#B9BDC3' if v == -2 else FLOOR if v == -1 else BLUE[ident_map[v] if ident_map else v]
            ax.add_patch(Rectangle((x0 + i * c, y0 + (F - 1 - j) * c), c, c, facecolor=col,
                                   edgecolor='white', lw=0.25, zorder=2))
    ax.add_patch(Rectangle((x0, y0), size, size, facecolor='none', edgecolor=WALL, lw=0.6, zorder=3))
    agent(ax, x0 + size / 2, y0 + c * 0.5, c * 0.9, 3)


def rot_icon(ax, x, y, r, color, label, deg=300):
    """Circular arrow (rotation) as a thin arc with one head."""
    t = np.linspace(np.pi * 0.6, np.pi * 0.6 + np.radians(deg), 60)
    ax.plot(x + r * np.cos(t), y + r * np.sin(t), color=color, lw=0.9, solid_capstyle='round', zorder=6)
    p1 = (x + r * np.cos(t[-1]), y + r * np.sin(t[-1]))
    p0 = (x + r * np.cos(t[-4]), y + r * np.sin(t[-4]))
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=5.5, lw=0.9, color=color, zorder=6))
    ax.text(x, y, label, fontsize=FS_SUB, color=color, ha='center', va='center', zorder=6)


def band(fig, top_mm, h_mm, W_mm, H_mm):
    ax = fig.add_axes([0, (H_mm - top_mm - h_mm) / H_mm, 1, h_mm / H_mm])
    ax.set_xlim(0, W_mm); ax.set_ylim(0, h_mm); ax.set_aspect('equal'); ax.axis('off')
    return ax


def header(ax, h, letter, title):
    ax.text(2, h - 1.5, letter, fontsize=FS_LETTER, fontweight='bold', color=INK, ha='left', va='top')
    ax.text(7.5, h - 1.85, title, fontsize=FS_TITLE, color=INK, ha='left', va='top')


# ---- panel a -----------------------------------------------------------------------------------
def panel_a(ax, h):
    header(ax, h, 'a', 'Predictive world model')
    tiles = tiles_for('s2')
    pos, hd, k = (5, 15), 3, 3                                    # (col, row), facing north
    y_mid = h / 2 - 1
    # environment
    S = 32; ex, ey = 8, y_mid - S / 2 + 2
    arena(ax, ex, ey, S, tiles, grid=True)
    c = S / 18
    ax_x, ax_y = ex + (pos[0] - 0.5) * c, ey + (18 - pos[1] + 0.5) * c
    ax.add_patch(Rectangle((ax_x - 3.5 * c, ax_y - 0.5 * c), 7 * c, 7 * c, facecolor=ORANGE, alpha=0.13,
                           edgecolor=ORANGE, lw=0.5, ls=(0, (2, 1.5)), zorder=4))
    agent(ax, ax_x, ax_y, c * 1.4, hd)
    ax.text(ex + S / 2, ey - 2.2, r'environment, position $x_t$', fontsize=FS_SUB, color=MUTE, ha='center', va='top')
    # current view
    V0 = ego_view(tiles, pos, hd)
    vs = 17; vx, vy = 56, y_mid - vs / 2 + 4
    view(ax, vx, vy, vs, V0)
    ax.text(vx + vs / 2, vy - 2.2, r'view $o_t$', fontsize=FS_SUB, color=MUTE, ha='center', va='top')
    arrow(ax, (ex + S + 2, y_mid + 4), (vx - 2, y_mid + 4))
    # world model
    bx, bw, bh = 86, 30, 17; by = y_mid + 4 - bh / 2
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle='round,pad=0,rounding_size=2', facecolor='white',
                                edgecolor=INK, lw=0.8, zorder=3))
    ax.text(bx + bw / 2, by + bh - 3.2, 'recurrent network', fontsize=FS_MAIN, color=INK, ha='center', va='center')
    # latent state: small flat graph
    gcx, gcy, gr = bx + bw / 2, by + 6, 3.6
    ang = np.linspace(0, 2 * np.pi, 7, endpoint=False) + 0.3
    pts = [(gcx + gr * np.cos(a), gcy + gr * 0.62 * np.sin(a)) for a in ang]
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 0), (0, 3), (1, 5), (2, 6)]:
        ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color='#9AA4B1', lw=0.45, zorder=4)
    for p in pts:
        ax.add_patch(Circle(p, 0.75, facecolor='#5C6B7C', edgecolor='white', lw=0.3, zorder=5))
    ax.text(bx + bw + 1.2, gcy, r'state $h_t$', fontsize=FS_SUB, color=MUTE, ha='left', va='center')
    # recurrence loop
    ax.add_patch(FancyArrowPatch((bx + bw - 6, by + bh), (bx + bw - 13, by + bh), arrowstyle='-|>',
                                 mutation_scale=5.5, lw=0.7, color=INK, connectionstyle='arc3,rad=0.9',
                                 shrinkA=0, shrinkB=0, zorder=5))
    arrow(ax, (vx + vs + 2, y_mid + 4), (bx - 1.5, y_mid + 4))
    # movement input
    cx0, cy0, cw = bx + 3.5, 3.0, 4.4
    names = ['speed', 'E', 'S', 'W', 'N']
    for i, nm in enumerate(names):
        on = nm in ('speed', 'N')
        fc = (ORANGE if nm == 'N' else '#5C6B7C') if on else 'white'
        ax.add_patch(Rectangle((cx0 + i * cw, cy0), cw * 0.9, cw * 0.9, facecolor=fc, edgecolor=WALL, lw=0.4, zorder=3))
        ax.text(cx0 + i * cw + cw * 0.45, cy0 - 1.0, nm, fontsize=FS_CITE, color=MUTE, ha='center', va='top',
                style='normal' if nm == 'speed' else 'italic')
    ax.text(cx0 - 1.5, cy0 + cw * 0.45, r'movement $a_t$', fontsize=FS_SUB, color=MUTE, ha='right', va='center')
    arrow(ax, (cx0 + 2.5 * cw, cy0 + cw + 0.6), (cx0 + 2.5 * cw, by - 0.8))
    # prediction
    px, pvs = 140, 17; py = y_mid - pvs / 2 + 4
    Vk = ego_view(tiles, (pos[0], pos[1] - k), hd)
    view(ax, px, py, pvs, Vk)
    ax.text(px + pvs / 2, py - 2.2, r'predicted views $\hat{o}_{t+1},\dots,\hat{o}_{t+k}$', fontsize=FS_SUB,
            color=MUTE, ha='center', va='top')
    arrow(ax, (bx + bw + 13, y_mid + 4), (px - 2, y_mid + 4))
    ax.text(px + pvs + 2.5, y_mid + 4, 'trained only to\npredict the next\n$k$ views', fontsize=FS_CITE,
            color=MUTE, ha='left', va='center', linespacing=1.15)


# ---- panel b -----------------------------------------------------------------------------------
def panel_b(ax, h):
    header(ax, h, 'b', 'A symmetry makes positions indistinguishable')
    # principle chain
    steps = ['arena symmetry $G$', 'identical inputs', 'one network state', r'map of $X/G$']
    xs = [20, 56, 90, 122]
    yc = h - 10.5
    for i, (x, s) in enumerate(zip(xs, steps)):
        ax.text(x, yc, s, fontsize=FS_MAIN, color=NAVY, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.8', fc='white', ec=NAVY, lw=0.6))
        if i < 3:
            arrow(ax, (x + {0: 13.5, 1: 12.5, 2: 13.5}[i], yc), (xs[i + 1] - {0: 12, 1: 13.5, 2: 10}[i], yc), color=NAVY)
    ax.text(150, yc, 'unless the head-direction\nsignal differs between\ncorresponding positions', fontsize=FS_CITE,
            color=ORANGE, ha='left', va='center', linespacing=1.15)
    # three arenas
    S, y0 = 24, 9
    cases = [('s1', '$C_1$', 'no symmetry', '1 position per orbit', None),
             ('s2', '$C_2$', '2-fold rotation', '2 positions per orbit', {0: 0, 1: 1}),
             ('s4', '$C_4$', '4-fold rotation', '4 positions per orbit', {0: 0})]
    for i, (cond, g, desc, n, imap) in enumerate(cases):
        x0 = 8 + i * 32
        arena(ax, x0, y0, S, tiles_for(cond), ident_map=imap)
        ax.text(x0 + S / 2, y0 + S + 4.0, g, fontsize=FS_MAIN, color=INK, ha='center', va='bottom')
        ax.text(x0 + S / 2, y0 + S + 1.0, desc, fontsize=FS_SUB, color=MUTE, ha='center', va='bottom')
        ax.text(x0 + S / 2, y0 - 1.5, n, fontsize=FS_SUB, color=MUTE, ha='center', va='top')
        if cond == 's2':
            ax.add_patch(Rectangle((x0, y0 + S / 2), S, S / 2, facecolor='none', edgecolor=NAVY, lw=0.7,
                                   ls=(0, (2.2, 1.4)), zorder=4))
            rot_icon(ax, x0 + S + 3.6, y0 + S - 3.2, 2.2, ORANGE, '')
        if cond == 's4':
            ax.add_patch(Rectangle((x0, y0 + S / 2), S / 2, S / 2, facecolor='none', edgecolor=NAVY, lw=0.7,
                                   ls=(0, (2.2, 1.4)), zorder=4))
            rot_icon(ax, x0 + S + 3.6, y0 + S - 3.2, 2.2, ORANGE, '')
    ax.text(8, y0 - 6.0, 'dashed outline: a fundamental domain, the region the symmetry copies onto the rest',
            fontsize=FS_CITE, color=MUTE, ha='left', va='top')
    # quotient construction
    qS = 27; qx, qy = 112, y0 - 1
    ax.add_patch(Rectangle((qx, qy), qS, qS, facecolor=FLOOR, edgecolor=WALL, lw=0.7, zorder=1))
    cx, cy = qx + qS / 2, qy + qS / 2
    p = np.array([qx + 6.0, qy + qS - 6.5])
    orbit = []
    for kk in range(4):
        v = p - [cx, cy]
        for _ in range(kk):
            v = np.array([v[1], -v[0]])
        orbit.append(v + [cx, cy])
    for kk, q in enumerate(orbit):
        ax.add_patch(Circle(q, 1.25, facecolor=NAVY, edgecolor='white', lw=0.4, zorder=5))
    lab = ['x', 'gx', 'g²x', 'g³x']
    off = [(-2.2, 2.2), (2.2, 2.2), (2.2, -2.2), (-2.2, -2.2)]
    for q, l, (dx, dy) in zip(orbit, lab, off):
        ax.text(q[0] + dx, q[1] + dy, l, fontsize=FS_SUB, color=NAVY, ha='center', va='center', zorder=6,
                style='italic')
    ax.add_patch(Circle((cx, cy), np.linalg.norm(p - [cx, cy]), facecolor='none', edgecolor=NAVY, lw=0.5,
                        ls=(0, (1.5, 1.5)), zorder=4))
    ax.text(cx, qy + qS + 4.0, r'physical positions $X$', fontsize=FS_MAIN, color=INK, ha='center', va='bottom')
    ax.text(cx, qy + qS + 1.0, 'orbit {x, gx, g²x, g³x}', fontsize=FS_SUB, color=NAVY, ha='center', va='bottom')
    ax.text(cx, qy - 1.5, '4 positions per orbit', fontsize=FS_SUB, color=MUTE, ha='center', va='top')
    # pi
    arrow(ax, (qx + qS + 2.5, cy), (qx + qS + 13, cy), color=NAVY, lw=1.0)
    ax.text(qx + qS + 7.7, cy + 1.6, r'$\pi$', fontsize=FS_MAIN, color=NAVY, ha='center', va='bottom')
    dS = qS / 2; dx0, dy0 = qx + qS + 15.5, cy - dS / 2
    ax.add_patch(Rectangle((dx0, dy0), dS, dS, facecolor=FLOOR, edgecolor=NAVY, lw=0.7, ls=(0, (2.2, 1.4)), zorder=1))
    ax.add_patch(Circle((dx0 + 3.5, dy0 + dS - 3.5), 1.25, facecolor=NAVY, edgecolor='white', lw=0.4, zorder=5))
    ax.text(dx0 + 3.5 + 2.4, dy0 + dS - 3.5, '[x]', fontsize=FS_SUB, color=NAVY, ha='left', va='center',
            style='italic')
    ax.text(dx0 + dS / 2, qy + qS + 4.0, r'identifiable states $X/G$', fontsize=FS_MAIN, color=INK, ha='center',
            va='bottom')
    ax.text(dx0 + dS / 2, dy0 - 1.5, '1 state per orbit', fontsize=FS_SUB, color=MUTE, ha='center', va='top')


# ---- panel c -----------------------------------------------------------------------------------
ROOM_A_FIELD = (4, 11)                                            # (row, col) inside room A


def two_rooms(ax, x0, y0, cell, kind):
    """The real two-room maze, with one place field and one agent pose in room A and the corresponding
    field and pose in room B. Returns the drawing's width and height (mm)."""
    ar = CompartmentArena(kind)
    pas, tiles = ar.passable, ar._get_landmark_tiles()
    rows = [p[0] for p in pas]; cols = [p[1] for p in pas]
    r1, c0 = max(rows), min(cols)
    xy = lambda r, c: (x0 + (c - c0) * cell, y0 + (r1 - r) * cell)
    for r, c in pas:
        ax.add_patch(Rectangle(xy(r, c), cell, cell, facecolor=FLOOR, edgecolor=GRIDC, lw=0.2, zorder=1))
    for (r, c), rgb in tiles.items():
        ax.add_patch(Rectangle(xy(r, c), cell, cell, facecolor=colour(rgb), edgecolor='none', zorder=2))
    for room in (ar.room_a, ar.room_b):
        rr = [q[0] for q in room]; cc = [q[1] for q in room]
        x, y = xy(max(rr), min(cc))
        ax.add_patch(Rectangle((x, y), (max(cc) - min(cc) + 1) * cell, (max(rr) - min(rr) + 1) * cell,
                               facecolor='none', edgecolor=WALL, lw=0.6, zorder=3))
    ra, ca = ROOM_A_FIELD
    if kind == 'translation':
        rb, cb, hb = ra + 13, ca, 3                              # same spot, same heading reading
    else:
        rb, cb, hb = 22 - ra, 23 - ca, 1                         # rotated spot, opposite heading reading
    fa = xy(ra, ca); fb = xy(rb, cb)
    ax.add_patch(Circle((fa[0] + cell / 2, fa[1] + cell / 2), 1.5 * cell, facecolor='#F2C66D', alpha=0.85,
                        edgecolor='none', zorder=4))
    if kind == 'translation':
        ax.add_patch(Circle((fb[0] + cell / 2, fb[1] + cell / 2), 1.5 * cell, facecolor='#F2C66D', alpha=0.85,
                            edgecolor='none', zorder=4))
    else:
        ax.add_patch(Circle((fb[0] + cell / 2, fb[1] + cell / 2), 1.5 * cell, facecolor='none', edgecolor='#C98A1C',
                            lw=0.6, ls=(0, (1.5, 1.2)), zorder=4))
    agent(ax, fa[0] + cell / 2, fa[1] + cell / 2, cell * 1.3, 3)
    agent(ax, fb[0] + cell / 2, fb[1] + cell / 2, cell * 1.3, hb)
    return (max(cols) - c0 + 1) * cell, (r1 - min(rows) + 1) * cell


def panel_c(ax, h):
    header(ax, h, 'c', 'Predicted and observed remapping in identical rooms')
    ax.text(7.5, h - 7.2, 'Prediction: at corresponding spots, the head-direction signal reads the same in translated rooms '
            'and differently in rotated rooms.', fontsize=FS_SUB, color=INK, ha='left', va='top')
    cols = [('translation', 'rooms side by side (translation)', 'same reading', 'shared directional frame',
             'fields repeat', 'Spiers et al. 2015; Grieves et al. 2016'),
            ('rotation', 'rooms rotated (radial arrangement)', 'opposite reading', 'distinct directional frames',
             'fields remap', 'Grieves et al. 2016; a head-direction lesion\nrestores repetition (Harland et al. 2017)')]
    y0 = 3.5
    for i, (kind, geom, reading, frame, outcome, cite) in enumerate(cols):
        x0 = 10 + i * 88
        cell = 1.45 if kind == 'translation' else 1.45
        W, H = two_rooms(ax, x0, y0, cell, kind)
        tx = x0 + (W if kind == 'translation' else W) + 6
        tc = NAVY if kind == 'translation' else ORANGE
        ax.text(tx, y0 + H - 0.5, geom, fontsize=FS_MAIN, color=INK, ha='left', va='top')
        ax.text(tx, y0 + H - 5.5, f'head direction: {reading}', fontsize=FS_SUB, color=ORANGE, ha='left', va='top')
        ax.text(tx, y0 + H - 9.5, frame, fontsize=FS_SUB, color=tc, ha='left', va='top')
        arrow(ax, (tx + 3, y0 + H - 14.0), (tx + 3, y0 + H - 19.0), color=INK)
        ax.text(tx, y0 + H - 20.5, outcome, fontsize=FS_MAIN, color=INK, ha='left', va='top', fontweight='bold')
        ax.text(tx, y0 + H - 26.0, cite, fontsize=FS_CITE, color=GREEN, ha='left', va='top', linespacing=1.15)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--figs', required=True); a = ap.parse_args()
    W, hA, hB, hC, gap = 180.0, 44.0, 60.0, 50.0, 1.5
    H = hA + hB + hC + 2 * gap
    fig = plt.figure(figsize=(W * MM, H * MM))
    panel_a(band(fig, 0, hA, W, H), hA)
    panel_b(band(fig, hA + gap, hB, W, H), hB)
    panel_c(band(fig, hA + hB + 2 * gap, hC, W, H), hC)
    out = Path(a.figs) / 'fig1_overview.pdf'
    fig.savefig(out); fig.savefig(out.with_suffix('.svg'))
    fig.savefig(out.with_suffix('.png'), dpi=300); fig.savefig(out.with_suffix('.tiff'), dpi=600)
    print('wrote', out)


if __name__ == '__main__':
    main()
