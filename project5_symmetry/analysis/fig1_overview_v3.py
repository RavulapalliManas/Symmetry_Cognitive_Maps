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
FLOOR, GRIDC, WALL = '#FFFFFF', '#E6E9EE', '#9AA0A8'
CARD, CARD_EDGE, SOFT = '#F5F7FB', '#E2E7EF', '#E9EEF6'
RAT, RAT_EAR, FIELD = '#A3A8B0', '#EBC3BC', '#F2B84B'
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


def rat(ax, x, y, size, heading, z=8):
    """Top-down rat, nose along heading (0 E, 1 S, 2 W, 3 N); size = body length in mm."""
    ang = {0: 0.0, 1: -90.0, 2: 180.0, 3: 90.0}[heading] * np.pi / 180
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    T = lambda pts: [tuple(np.array([x, y]) + size * R @ np.array(p)) for p in pts]
    t = np.linspace(0, 1, 30)                                       # tail
    tail = T([(-0.45 - 0.55 * u, 0.10 * np.sin(u * 3.2)) for u in t])
    ax.plot([q[0] for q in tail], [q[1] for q in tail], color=RAT, lw=max(0.5, size * 0.11),
            solid_capstyle='round', zorder=z)
    th = np.linspace(0, 2 * np.pi, 60)
    body = T([(0.50 * np.cos(a) - 0.05, 0.27 * np.sin(a)) for a in th])
    ax.add_patch(Polygon(body, closed=True, facecolor=RAT, edgecolor='white', lw=0.35, zorder=z + 0.1))
    head = T([(0.42 + 0.24 * np.cos(a) - 0.06 * np.cos(a) ** 3 * (np.cos(a) > 0), 0.17 * np.sin(a)) for a in th])
    ax.add_patch(Polygon(head, closed=True, facecolor=RAT, edgecolor='white', lw=0.35, zorder=z + 0.2))
    for sgn in (1, -1):
        ax.add_patch(Circle(T([(0.36, 0.16 * sgn)])[0], size * 0.085, facecolor=RAT_EAR, edgecolor='white',
                            lw=0.3, zorder=z + 0.3))
    ax.add_patch(Circle(T([(0.68, 0.0)])[0], size * 0.03, facecolor='#5A5F66', edgecolor='none', zorder=z + 0.4))
    # heading cue: a small orange chevron ahead of the nose
    tip = T([(0.98, 0.0), (0.84, 0.09), (0.84, -0.09)])
    ax.add_patch(Polygon(tip, closed=True, facecolor=ORANGE, edgecolor='none', zorder=z + 0.4))


def card(ax, x0, y0, w, h):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle='round,pad=0,rounding_size=2.5', facecolor=CARD,
                                edgecolor=CARD_EDGE, lw=0.5, zorder=0))


def glow(ax, x, y, r, color=FIELD, z=4):
    for f, a in ((1.0, 0.18), (0.72, 0.28), (0.45, 0.45), (0.22, 0.7)):
        ax.add_patch(Circle((x, y), r * f, facecolor=color, edgecolor='none', alpha=a, zorder=z))


def arena(ax, x0, y0, size, tiles, N=18, ident_map=None, grid=False, wall_lw=0.7):
    c = size / N
    ax.add_patch(FancyBboxPatch((x0, y0), size, size, boxstyle='round,pad=0,rounding_size=0.8', facecolor=FLOOR,
                                edgecolor='none', zorder=1))
    if grid:
        for i in range(1, N):
            ax.plot([x0 + i * c] * 2, [y0, y0 + size], color=GRIDC, lw=0.25, zorder=1.5)
            ax.plot([x0, x0 + size], [y0 + i * c] * 2, color=GRIDC, lw=0.25, zorder=1.5)
    for (r, cc), rgb in tiles.items():
        ax.add_patch(Rectangle((x0 + (cc - 1) * c, y0 + (N - r) * c), c, c, facecolor=colour(rgb, ident_map),
                               edgecolor='none', zorder=2))
    ax.add_patch(FancyBboxPatch((x0, y0), size, size, boxstyle='round,pad=0,rounding_size=0.8', facecolor='none',
                                edgecolor=WALL, lw=wall_lw, zorder=3))


def agent(ax, x, y, s, heading, color=ORANGE, z=7):
    """Triangle pointing along heading (0 E, 1 S, 2 W, 3 N), centred at (x, y), side ~ s."""
    ang = {0: 0, 1: -90, 2: 180, 3: 90}[heading] * np.pi / 180
    pts = [(x + s * 0.62 * np.cos(ang + a), y + s * 0.62 * np.sin(ang + a)) for a in (0, 2.45, -2.45)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor='white', lw=0.4, zorder=z))


# ---- isometric drawing (BioRender-style arenas) -------------------------------------------------
# World coordinates in cells: x east, y north, z up; cell (row r, col c) of an N-row map spans
# x in [c-1, c], y in [N-r, N-r+1]. The south-west corner projects to (ox, oy); the north-east corner is at the back.
WALL_N, WALL_E, WALL_TOP = '#D9E0EA', '#C6CFDC', '#F3F5F9'
WALL_S, WALL_W = '#AEB8C7', '#BCC5D3'


class Iso:
    def __init__(self, ox, oy, s):
        self.ox, self.oy, self.s = ox, oy, s

    def __call__(self, x, y, z=0.0):
        return (self.ox + (x - y) * self.s * 0.866, self.oy + (x + y) * self.s * 0.5 + z * self.s)

    def poly(self, ax, pts, fc, ec='none', lw=0.0, z=1.0, alpha=1.0):
        ax.add_patch(Polygon([self(*p) for p in pts], closed=True, facecolor=fc, edgecolor=ec, lw=lw,
                             zorder=z, alpha=alpha, joinstyle='round'))


def iso_cell(iso, ax, x, y, fc, z=1.0, ec=None, lw=0.0):
    iso.poly(ax, [(x, y, 0), (x + 1, y, 0), (x + 1, y + 1, 0), (x, y + 1, 0)], fc, ec or fc, lw or 0.15, z)


def iso_glow(iso, ax, x, y, r, z, color=FIELD):
    th = np.linspace(0, 2 * np.pi, 48)
    for f, a in ((1.0, 0.16), (0.72, 0.26), (0.46, 0.42), (0.24, 0.65)):
        iso.poly(ax, [(x + r * f * np.cos(t), y + r * f * np.sin(t), 0.02) for t in th], color, z=z, alpha=a)


def iso_ring(iso, ax, x, y, r, z, color='#C98A1C'):
    th = np.linspace(0, 2 * np.pi, 48)
    pts = [iso(x + r * np.cos(t), y + r * np.sin(t), 0.02) for t in th]
    ax.plot([q[0] for q in pts] + [pts[0][0]], [q[1] for q in pts] + [pts[0][1]], color=color, lw=0.6,
            ls=(0, (1.5, 1.2)), zorder=z)


def iso_rat(iso, ax, x, y, size, heading, z):
    """Rat standing on the floor at world (x, y), nose along heading (0 E, 1 S, 2 W, 3 N), size in cells."""
    f = np.array({0: (1, 0), 1: (0, -1), 2: (-1, 0), 3: (0, 1)}[heading], float)
    l = np.array([-f[1], f[0]])
    W = lambda a, b, h=0.0: (x + size * (a * f[0] + b * l[0]), y + size * (a * f[1] + b * l[1]), h)
    th = np.linspace(0, 2 * np.pi, 60)
    # shadow
    iso.poly(ax, [W(0.55 * np.cos(t) - 0.05, 0.30 * np.sin(t), 0.0) for t in th], '#000000', z=z, alpha=0.10)
    t = np.linspace(0, 1, 30)
    tail = [iso(*W(-0.45 - 0.6 * u, 0.12 * np.sin(u * 3.2), 0.05)) for u in t]
    ax.plot([q[0] for q in tail], [q[1] for q in tail], color='#C9A7A1', lw=max(0.6, size * iso.s * 0.10),
            solid_capstyle='round', zorder=z + 0.05)
    hb = 0.18                                                     # body height above the floor
    iso.poly(ax, [W(0.50 * np.cos(a) - 0.05, 0.27 * np.sin(a), hb * 0.5) for a in th], '#8D939C', z=z + 0.1)
    iso.poly(ax, [W(0.47 * np.cos(a) - 0.05, 0.25 * np.sin(a), hb) for a in th], RAT, ec='white', lw=0.3,
             z=z + 0.2)
    iso.poly(ax, [W(0.30 * np.cos(a) - 0.12, 0.12 * np.sin(a) + 0.04, hb + 0.01) for a in th], '#BCC1C8',
             z=z + 0.25)                                         # highlight
    iso.poly(ax, [W(0.42 + 0.24 * np.cos(a), 0.165 * np.sin(a), hb) for a in th], RAT, ec='white', lw=0.3,
             z=z + 0.3)
    for sgn in (1, -1):
        iso.poly(ax, [W(0.34 + 0.09 * np.cos(a), 0.17 * sgn + 0.09 * np.sin(a), hb + 0.02) for a in th],
                 RAT_EAR, ec='white', lw=0.3, z=z + 0.35)
    for sgn in (1, -1):
        iso.poly(ax, [W(0.56 + 0.03 * np.cos(a), 0.07 * sgn + 0.03 * np.sin(a), hb + 0.02) for a in th],
                 '#3E434A', z=z + 0.4)
    iso.poly(ax, [W(0.66 + 0.035 * np.cos(a), 0.035 * np.sin(a), hb + 0.02) for a in th], '#E59A93', z=z + 0.4)
    iso.poly(ax, [W(0.98, 0.0, 0.05), W(0.82, 0.10, 0.05), W(0.82, -0.10, 0.05)], ORANGE, z=z + 0.4)


def iso_box(iso, ax, N, tiles, ident_map=None, h=1.4, hf=0.45, objects=(), domain=None, view=None, z0=1.0):
    """Open-field box: back walls full height, front walls low, landmark floor tiles, then objects."""
    # back walls (north: y = N, east: x = N), inner faces
    iso.poly(ax, [(0, N, 0), (N, N, 0), (N, N, h), (0, N, h)], WALL_N, z=z0)
    iso.poly(ax, [(N, 0, 0), (N, N, 0), (N, N, h), (N, 0, h)], WALL_E, z=z0)
    iso.poly(ax, [(0, N, h), (N, N, h), (N, N + 0.35, h), (0, N + 0.35, h)], WALL_TOP, ec='#C9D1DC', lw=0.2, z=z0 + 0.01)
    iso.poly(ax, [(N, 0, h), (N + 0.35, 0, h), (N + 0.35, N + 0.35, h), (N, N + 0.35, h)], WALL_TOP, ec='#C9D1DC',
             lw=0.2, z=z0 + 0.01)
    # floor and grid
    iso.poly(ax, [(0, 0, 0), (N, 0, 0), (N, N, 0), (0, N, 0)], FLOOR, z=z0 + 0.02)
    for i in range(1, N):
        a, b = iso(i, 0), iso(i, N); ax.plot([a[0], b[0]], [a[1], b[1]], color=GRIDC, lw=0.2, zorder=z0 + 0.03)
        a, b = iso(0, i), iso(N, i); ax.plot([a[0], b[0]], [a[1], b[1]], color=GRIDC, lw=0.2, zorder=z0 + 0.03)
    for (r, c), rgb in tiles.items():
        iso_cell(iso, ax, c - 1, N - r, colour(rgb, ident_map), z=z0 + 0.04)
    if view is not None:                                          # (x0, y0, w, h) highlight on the floor
        x0, y0, w, hh = view
        iso.poly(ax, [(x0, y0, 0.01), (x0 + w, y0, 0.01), (x0 + w, y0 + hh, 0.01), (x0, y0 + hh, 0.01)], ORANGE,
                 z=z0 + 0.05, alpha=0.16)
        iso.poly(ax, [(x0, y0, 0.01), (x0 + w, y0, 0.01), (x0 + w, y0 + hh, 0.01), (x0, y0 + hh, 0.01)], 'none',
                 ec=ORANGE, lw=0.5, z=z0 + 0.06)
    if domain is not None:
        x0, y0, w, hh = domain
        pts = [iso(x0, y0, 0.02), iso(x0 + w, y0, 0.02), iso(x0 + w, y0 + hh, 0.02), iso(x0, y0 + hh, 0.02)]
        ax.plot([q[0] for q in pts] + [pts[0][0]], [q[1] for q in pts] + [pts[0][1]], color=NAVY, lw=0.7,
                ls=(0, (2.2, 1.4)), zorder=z0 + 0.07)
    for k, obj in enumerate(objects):
        obj(z0 + 0.1 + 0.05 * k)
    # front walls (south: y = 0, west: x = 0), low, outer faces
    zf = z0 + 2.0
    iso.poly(ax, [(0, 0, 0), (N, 0, 0), (N, 0, hf), (0, 0, hf)], WALL_S, z=zf)
    iso.poly(ax, [(0, 0, 0), (0, N, 0), (0, N, hf), (0, 0, hf)], WALL_W, z=zf)
    iso.poly(ax, [(0, -0.35, hf), (N + 0.35, -0.35, hf), (N + 0.35, 0, hf), (0, 0, hf)], WALL_TOP, ec='#C9D1DC',
             lw=0.2, z=zf + 0.01)
    iso.poly(ax, [(-0.35, -0.35, hf), (0, -0.35, hf), (0, N, hf), (-0.35, N, hf)], WALL_TOP, ec='#C9D1DC',
             lw=0.2, z=zf + 0.01)


def iso_maze(iso, ax, passable, tiles, h=0.9, objects=(), z0=1.0):
    """A maze of passable cells (row, col), walls on every passable/impassable edge, drawn far to near."""
    rows = [p[0] for p in passable]; R = max(rows) + 1
    P = set(passable)
    W = lambda r, c: (c - 1, R - r)                               # world SW corner of a cell
    for (r, c) in passable:
        x, y = W(r, c)
        iso_cell(iso, ax, x, y, FLOOR, z=z0, ec=GRIDC, lw=0.15)
    for (r, c), rgb in tiles.items():
        x, y = W(r, c); iso_cell(iso, ax, x, y, colour(rgb), z=z0 + 0.01)
    segs = []
    for (r, c) in passable:
        x, y = W(r, c)
        if (r - 1, c) not in P: segs.append(((x, y + 1), (x + 1, y + 1), WALL_N))      # north edge
        if (r + 1, c) not in P: segs.append(((x, y), (x + 1, y), WALL_S))              # south edge
        if (r, c + 1) not in P: segs.append(((x + 1, y), (x + 1, y + 1), WALL_E))      # east edge
        if (r, c - 1) not in P: segs.append(((x, y), (x, y + 1), WALL_W))              # west edge
    segs.sort(key=lambda sg: -(sg[0][0] + sg[0][1] + sg[1][0] + sg[1][1]))
    for i, ((x0, y0), (x1, y1), col) in enumerate(segs):
        front = col in (WALL_S, WALL_W)
        zz = (z0 + 1.0 if front else z0 + 0.2) + 0.001 * i
        iso.poly(ax, [(x0, y0, 0), (x1, y1, 0), (x1, y1, h), (x0, y0, h)], col, ec='#9AA5B4', lw=0.15, z=zz)
        a, b = iso(x0, y0, h), iso(x1, y1, h)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=WALL_TOP, lw=0.9, solid_capstyle='round', zorder=zz + 0.0005)
    for k, obj in enumerate(objects):
        obj(z0 + 0.6 + 0.05 * k)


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
                                   edgecolor=GRIDC if v == -1 else 'white', lw=0.3, zorder=2))
    ax.add_patch(FancyBboxPatch((x0, y0), size, size, boxstyle='round,pad=0,rounding_size=0.8', facecolor='none',
                                edgecolor=WALL, lw=0.6, zorder=3))
    agent(ax, x0 + size / 2, y0 + c * 0.5, c * 0.85, 3)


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


def header(ax, h, letter, title, W=180.0):
    card(ax, 0.6, 0.4, W - 1.2, h - 0.8)
    ax.text(3.0, h - 2.2, letter, fontsize=FS_LETTER, fontweight='bold', color=INK, ha='left', va='top')
    ax.text(8.0, h - 2.55, title, fontsize=FS_TITLE, color=INK, ha='left', va='top', fontweight='semibold')


# ---- panel a -----------------------------------------------------------------------------------
def panel_a(ax, h):
    header(ax, h, 'a', 'Predictive world model')
    tiles = tiles_for('s2')
    pos, hd, k = (5, 15), 3, 3                                    # (col, row), facing north
    y_mid = h / 2 - 1
    # environment, isometric
    N, sc = 18, 1.30
    ex = 6.0; ey = 6.0
    iso = Iso(ex + N * 0.866 * sc, ey, sc)
    wx, wy = pos[0] - 0.5, N - pos[1] + 0.5
    iso_box(iso, ax, N, tiles, view=(pos[0] - 4, N - pos[1], 7, 7),
            objects=[lambda z: iso_rat(iso, ax, wx, wy, 3.4, hd, z)])
    S = 2 * N * 0.866 * sc
    ax.text(ex + S / 2, ey - 2.0, r'environment, position $x_t$', fontsize=FS_SUB, color=MUTE, ha='center', va='top')
    # current view
    V0 = ego_view(tiles, pos, hd)
    vs = 17; vx, vy = 56, y_mid - vs / 2 + 4
    view(ax, vx, vy, vs, V0)
    ax.text(vx + vs / 2, vy - 2.2, r'view $o_t$', fontsize=FS_SUB, color=MUTE, ha='center', va='top')
    arrow(ax, (ex + S + 1.5, y_mid + 4), (vx - 2, y_mid + 4))
    # world model
    bx, bw, bh = 86, 30, 17; by = y_mid + 4 - bh / 2
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle='round,pad=0,rounding_size=2.2', facecolor=SOFT,
                                edgecolor='#5C6B7C', lw=0.7, zorder=3))
    ax.text(bx + bw / 2, by + bh - 3.2, 'recurrent network', fontsize=FS_MAIN, color=INK, ha='center', va='center')
    # latent state: small flat graph
    gcx, gcy = bx + bw / 2, by + 6.2
    layers = [[(gcx - 9, gcy + d) for d in (-2.6, 0, 2.6)],
              [(gcx + 3.4 * np.cos(a), gcy + 2.9 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False) + 0.5],
              [(gcx + 9, gcy + d) for d in (-2.6, 0, 2.6)]]
    for a_ in layers[0]:
        for b_ in layers[1]:
            ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color='#B7C2CF', lw=0.3, zorder=4)
    for a_ in layers[1]:
        for b_ in layers[2]:
            ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color='#B7C2CF', lw=0.3, zorder=4)
    ring = layers[1] + layers[1][:1]
    ax.plot([q[0] for q in ring], [q[1] for q in ring], color='#5C6B7C', lw=0.6, zorder=4.5)
    for q in layers[0] + layers[2]:
        ax.add_patch(Circle(q, 0.85, facecolor='white', edgecolor='#5C6B7C', lw=0.5, zorder=5))
    for q in layers[1]:
        ax.add_patch(Circle(q, 0.95, facecolor='#5C6B7C', edgecolor='white', lw=0.35, zorder=5))
    ax.text(gcx, by - 0.2 + 0.0, '', fontsize=1)
    ax.text(bx + bw + 1.2, gcy + 3.0, r'state $h_t$', fontsize=FS_SUB, color=MUTE, ha='left', va='center')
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
                bbox=dict(boxstyle='round,pad=0.45,rounding_size=1.0', fc=SOFT, ec=NAVY, lw=0.6))
        if i < 3:
            arrow(ax, (x + {0: 13.5, 1: 12.5, 2: 13.5}[i], yc), (xs[i + 1] - {0: 12, 1: 13.5, 2: 10}[i], yc), color=NAVY)
    ax.text(150, yc, 'unless the head-direction\nsignal differs between\ncorresponding positions', fontsize=FS_CITE,
            color=ORANGE, ha='left', va='center', linespacing=1.15)
    # three arenas
    S, y0 = 24, 10.5
    cases = [('s1', '$C_1$', 'no symmetry', '1 position per orbit', None, None),
             ('s2', '$C_2$', '2-fold rotation', '2 positions per orbit', {0: 0, 1: 1}, (0, 9, 18, 9)),
             ('s4', '$C_4$', '4-fold rotation', '4 positions per orbit', {0: 0}, (0, 9, 9, 9))]
    sc = 0.80
    for i, (cond, g, desc, n, imap, dom) in enumerate(cases):
        x0 = 6 + i * 34
        iso = Iso(x0 + 18 * 0.866 * sc, y0 - 1.0, sc)
        iso_box(iso, ax, 18, tiles_for(cond), ident_map=imap, h=1.6, hf=0.5, domain=dom)
        Wd = 2 * 18 * 0.866 * sc
        ax.text(x0 + Wd / 2, y0 + 18 * sc + 1.6 * sc + 4.6, g, fontsize=FS_MAIN, color=INK, ha='center', va='bottom')
        ax.text(x0 + Wd / 2, y0 + 18 * sc + 1.6 * sc + 1.6, desc, fontsize=FS_SUB, color=MUTE, ha='center', va='bottom')
        ax.text(x0 + Wd / 2, y0 - 2.5, n, fontsize=FS_SUB, color=MUTE, ha='center', va='top')
        if cond in ('s2', 's4'):
            rot_icon(ax, x0 + Wd + 1.0, y0 + 9 * sc, 2.0, ORANGE, '')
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


def two_rooms(ax, x0, y0, sc, kind):
    """The real two-room maze in isometric view, with the place field and rat pose in room A and at the
    corresponding spot in room B. Returns the drawing's width and height (mm)."""
    ar = CompartmentArena(kind)
    pas, tiles = ar.passable, ar._get_landmark_tiles()
    rows = [q[0] for q in pas]; cols = [q[1] for q in pas]
    R = max(rows) + 1
    xmin, xmax = min(cols) - 1, max(cols)
    ymin, ymax = R - max(rows), R - min(rows) + 1
    ox = x0 - (xmin - ymax) * 0.866 * sc
    oy = y0 - (xmin + ymin) * 0.5 * sc
    iso = Iso(ox, oy, sc)
    ra, ca = ROOM_A_FIELD
    rb, cb, hb = (ra + 13, ca, 3) if kind == 'translation' else (22 - ra, 23 - ca, 1)
    A = (ca - 0.5, R - ra + 0.5); B = (cb - 0.5, R - rb + 0.5)
    objs = [lambda z: iso_glow(iso, ax, A[0], A[1], 2.3, z)]
    if kind == 'translation':
        objs.append(lambda z: iso_glow(iso, ax, B[0], B[1], 2.3, z))
    else:
        objs.append(lambda z: iso_ring(iso, ax, B[0], B[1], 2.0, z))
    objs += [lambda z: iso_rat(iso, ax, A[0], A[1], 2.9, 3, z), lambda z: iso_rat(iso, ax, B[0], B[1], 2.9, hb, z)]
    iso_maze(iso, ax, pas, tiles, objects=objs)
    Wd = ((xmax - xmin) + (ymax - ymin)) * 0.866 * sc
    Hd = ((xmax - xmin) + (ymax - ymin)) * 0.5 * sc + 0.9 * sc
    return Wd, Hd


def panel_c(ax, h):
    header(ax, h, 'c', 'Predicted and observed remapping in identical rooms')
    ax.text(7.5, h - 7.2, 'Prediction: at corresponding spots, the head-direction signal reads the same in translated rooms '
            'and differently in rotated rooms.', fontsize=FS_SUB, color=INK, ha='left', va='top')
    cols = [('translation', 'Translated rooms', 'same head-direction\nreading', 'fields repeat',
             'Spiers et al. 2015;\nGrieves et al. 2016'),
            ('rotation', 'Rotated rooms', 'opposite head-direction\nreading', 'fields remap',
             'Grieves et al. 2016;\nlesion restores repetition:\nHarland et al. 2017')]
    top = h - 11.0
    for kind, geom, reading, outcome, cite in cols:
        x0, sc = (6.0, 1.55) if kind == 'translation' else (91.0, 1.30)
        # measure, then place the maze so its top sits at `top`
        ar = CompartmentArena(kind); pas = ar.passable
        rows = [q[0] for q in pas]; cols_ = [q[1] for q in pas]
        span = (max(cols_) - min(cols_) + 1) + (max(rows) - min(rows) + 1)
        Hd = span * 0.5 * sc + 0.9 * sc
        W, H = two_rooms(ax, x0, top - Hd, sc, kind)
        tx = x0 + W + 3.0
        ax.text(tx, top - 1.0, geom, fontsize=FS_MAIN, color=INK, ha='left', va='top', fontweight='semibold')
        ax.text(tx, top - 6.0, reading, fontsize=FS_SUB, color=ORANGE, ha='left', va='top', linespacing=1.15)
        arrow(ax, (tx + 3, top - 14.0), (tx + 3, top - 19.5), color=INK)
        ax.text(tx, top - 21.0, outcome, fontsize=FS_MAIN, color=INK, ha='left', va='top', fontweight='bold')
        ax.text(tx, top - 27.0, cite, fontsize=FS_CITE, color=GREEN, ha='left', va='top', linespacing=1.15)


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
