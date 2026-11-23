#!/usr/bin/env python3
"""Natural scene statistics for the gridworlds (master spec Part 4.3) and the scene descriptors of
the information sheet (Part 4.10).

The spec names this module worlds/scenes.py. It lives here because project7_retention/worlds.py
already exists: a package worlds/ with an __init__.py hides that module (and layouts.py imports
worlds.TwinRoomArena), and without an __init__.py worlds.scenes cannot be imported (checked).

    texture(shape, alpha, anisotropy, kurtosis, edges, dark, seed) -> (H, W) field, mean 0, SD 1
    spectral_slope(img), anisotropy_ratio(img), excess_kurtosis(x), dark_fraction(x)   estimators
    surface_maps(family, p, shape)         per-cell colours of walls and floor for a layout family
    textured_env(env, family, p)           the layout's MiniGrid env with walls and floor redrawn
    noise_vision(...)                      the vision channel of walls = 'random_cells'
    describe(world, ...)                   the scene descriptors of one world

Generator. Rule of the spec: randomness goes into layouts and placements, never into independent
per-cell pixels. A field is made by circular convolution of a sparse white input with filters whose
power spectrum is
    P(f, theta) = f^-alpha (1 + c cos 4 theta),   c = (a - 1) / (a + 1),
f in cycles per sample and theta the orientation of the frequency vector, so the power at the
horizontal and vertical orientations is a = `anisotropy` times the power at the obliques. DC is 0.
Three filter components share this amplitude A = sqrt(P): an even one (blobs) and two odd ones
(edges), the Hilbert transform of the even filter along x and along y, H = -i sign(f . u) A. The odd
filters keep |H| = A, so the spectrum is unchanged; on the line f . u = 0 and at the Nyquist row or
column the even filter is used, which keeps the output real. `edges` is the variance share of the two
edge components (half each).
Kurtosis. Each component's input is Bernoulli-Gaussian, x = b g / sqrt(p), b ~ Bernoulli(p),
g ~ N(0, 1): excess kurtosis 3 / p - 3. A linear filter h scales the fourth cumulant, so the output
of component c has excess kurtosis k_in r_c, r_c = sum h_c^4 / (sum h_c^2)^2, and the sum of
independent components with variance shares v_c has excess kurtosis k_in sum_c r_c v_c^2. The input
density p is set from that formula so the expected output excess kurtosis equals `kurtosis`.
`kurtosis` = 0 uses Gaussian inputs. The input is white, so the spectrum does not depend on p.
Dark bias. `dark` is the target fraction of samples darker than the mean (0.5: off). The field y
(SD 1) becomes exp(s y) with s = 2 Phi^-1(dark), then is standardised: for a Gaussian y the
fraction below the mean is exactly Phi(s / 2). This pointwise map changes the spectrum and the
kurtosis; the validation measures by how much and reports it.
Units. Fields are standardised (mean 0, SD 1 over the sample); a world turns them into raw grey
values round(mean + sd z), clipped to [1, 255] (0 is avoided: a raw value is the state slot of
MiniGrid's tile-cache key, and 0 is the key of the plain wall and floor), and the clipped fraction is
reported.

Worlds (layouts option `walls` of the families in FAMILIES: rooms (translation), arena, mirror,
rectangle, box; `layouts._tables` calls `textured_env`).
  'plain'         the legacy world (no table change, no spec-hash change: tested).
  'natural'       walls and floor take colours from two independent fields (seeds [scene_seed, k, .],
                  k = 0 walls, 1 floor) sampled at the cell centres.
  'white'         the natural fields with one shuffle of their values over the symmetry orbits
                  (default_rng [scene_seed, 2, k]): the same values, no spatial correlation; frozen.
  'random_cells'  every colour channel of every wall and floor pixel of the view redrawn at every step:
                  the flat world (walls at wall_mean, floor at floor_mean) plus independent Gaussian
                  noise with the per-channel SD of the frozen textures. Exact for the oracle.
  The three are matched in mean and in per-channel SD, per surface (wall_mean, floor_mean,
  texture_sd). Walls are brighter than the floor, as in the legacy world (unlit 100 against 50), so
  the wall-floor boundary stays visible in every wall type: with one mean for both, the boundary
  vanished from the mean view of 'random_cells' (found by NoiseChannel's check). A frozen field is
  standardised over its orbit values (one value per orbit) before scaling; clipping is reported. Cells
  weight orbits by how often they occur in the grid, so a mean over grid cells can differ slightly.
  Symmetry. A texture is constant on the orbits of the layout's own symmetry group (`symmetry`), so
  every twin class whose views are identical in the legacy world stays identical (tested): the
  translated rooms (and rooms_contrast, the base of the cue-lag worlds) use fields periodic in rows
  with the translation period, which keeps the twins equivalent along the whole link column; the arena uses the sum of
  its rotation images (s1 none, s2 half turn, s4 quarter turns); the mirror arena its reflection; the
  rectangle the half turn and both reflections; the box none.
  Colour. 'luminance': (v, v, v). 'green_uv': R is held at the surface mean, G is the green-like field and
  B the UV-like field (correlation uv_corr with the green field, SD uv_scale x texture_sd). Walls
  stand for the upper visual field and the floor for the lower one, so uv_scale_wall and
  uv_scale_floor set the UV contrast of the two fields separately.
  Drawing. Walls and floor are SurfaceWall and SurfaceFloor tiles drawn by MiniGrid; landmark tiles and
  floor subclasses (cue marks) are untouched (placed objects). A wall is one pixel per cell in this
  view, so a wall's texture is the floor-plane field sampled at wall cells.
  Placed objects (`scene_objects`): `card` = north, east, south or west puts a cue card of card_cells
  wall cells (raw CARD) centred on that outer wall of an open family; position, size and colour are
  recorded. Distal cues (`distal` = s1, s2 or s4): a channel 'distal' with the RING - 1 sectors of a
  ring at infinite distance seen in a 300-degree field; it depends on the heading only, and the ring
  pattern sets its symmetry. Stable and variable features: walls, floor, cards and the ring are stable;
  `lighting` = r in (0, 1) adds the variable feature 'lighting' (dim or bright, drawn per episode,
  declared as a hidden variable with dynamics fixed_per_episode; the dim view is (1 - r) x the view).
  Pixel gain. MiniGrid lights a visible tile (out = 0.7 in + 76.5) and blanks an occluded one, so a
  pixel's gain to the raw value is 0.7 or 0 (measured in the rooms). `pixel_gain` finds the gain of
  every (state, view pixel) to the wall and to the floor colour from three flat renders.

Descriptors (`describe`, Part 4.10; the random walk, sampled paths):
  correlation      Pearson correlation of two views of one path (each pixel centred on its mean
                   over the sample) against the cell distance between the two poses (same
                   heading) and against the heading change (same cell); correlation length = the
                   first distance at which the mean correlation falls below 1/e (linear
                   interpolation), or None.
  predictable      1 - E|o_t - E[o_t | o_<t, efference]|^2 / E|o_t - mean o|^2 per channel, from
                   the exact filter of the oracle (its _likelihood and _predict); t >= 1.
  discriminability mean Euclidean distance between the mean views of two states of the same
                   heading, per pixel (/ sqrt(D)), against their geodesic distance (4-neighbour
                   steps between cells), and the fraction of such pairs with identical means.
  contrast         excess kurtosis and dark fraction of the view luminance (mean over R, G, B)
                   along the paths, and of the texture fields on the cells when the world has them.
  scene_pixels     correlation, predictable fraction and contrast again, on the view pixels that show
                   a wall or floor tile only. Blank (out-of-view) pixels dominate the whole-view
                   numbers: in a smoke test of the C4 arena both natural and random_cells gave a dark
                   fraction of 0.3168, the share of blank pixels, and excess kurtosis -1.25.
  stability        variance of the per-pose mean of the sampled emission / its total variance: the
                   share fixed by the pose alone (per-step noise and variable lighting lower it).
The predictable-fraction band of Part 4.10 is not stated in any config; it is reported as not set.

Memory: a texture of shape (H, W) holds about 12 float64 arrays of H x W (512 x 512: 25 MB).
`describe` holds n x (T + 1) x D float64 of views (n = 200, T = 200, D = 147: 47 MB) and the filter
(n x N float64, a few MB); the likelihood of the noise channel is computed in row blocks of
LIK_BLOCK rows (n x LIK_BLOCK x D float64: 500 x 32 x 147: 19 MB).
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from minigrid.core.world_object import Floor, Wall
from minigrid.utils.rendering import fill_coords, point_in_rect
from scipy.stats import kurtosis as _kurtosis
from scipy.stats import norm

WALLS = ('plain', 'random_cells', 'white', 'natural')
# Defaults. alpha 2 (spec Part 4.3). From the Qiu et al. 2021 crops (Zenodo 4812404, every 10th of
# 1,500 crops per field, medians; cpu-angad:~/symm/results/project7/scenes_20261120/, qiu2021_statistics):
# anisotropy 1.5 (green and UV, both fields: 1.35 to 1.76), uv_corr 0.8 (0.83 upper, 0.745 lower),
# uv_scale_wall 1.45 and uv_scale_floor 0.45 (UV / green SD: 1.448 upper, 0.45 lower), kurtosis 3
# (green: 4.64 upper, 3.04 lower). Not taken from the footage: its slopes (2.78 to 4.15, steeper than
# natural-image values; camera blur is a candidate cause, not tested) and its dark fraction (0.56 to
# 0.66), because the dark transform raises the excess kurtosis to 126 at dark = 0.7 (validation table).
SCENE_DEFAULTS = dict(walls='plain', scene_seed=0, alpha=2.0, anisotropy=1.5, kurtosis=3.0, edges=0.5,
                      dark=0.5, wall_mean=160.0, floor_mean=96.0, texture_sd=20.0, colour='luminance', uv_corr=0.8,
                      uv_scale_wall=1.45, uv_scale_floor=0.45, card='', card_cells=3, distal='', lighting=0.0)
CARD = 250                           # raw value of a cue card (green and UV, or all three channels)
RING = 8                             # distal cue sectors, 45 degrees apart
RING_PATTERNS = {'s1': (1, 0, 0, 0.5, 0, 0, 0, 0), 's2': (1, 0, 0.5, 0, 1, 0, 0.5, 0),
                 's4': (1, 0, 1, 0, 1, 0, 1, 0)}   # luminance per sector; symmetry of the ring
GAIN_STEP = 50                       # raw step between the flat renders of pixel_gain
LIK_BLOCK = 32
MIN_BIN = 32                         # fewest frequencies in a radial bin that enters the slope fit


# ---------------------------------------------------------------- generator
def _grid(shape):
    H, W = shape
    fy, fx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing='ij')
    return fy, fx, np.hypot(fx, fy), np.arctan2(fy, fx)


def amplitude(shape, alpha: float = 2.0, anisotropy: float = 1.0) -> np.ndarray:
    """sqrt(P) of the module docstring on the FFT grid of `shape`; 0 at DC."""
    if anisotropy <= 0:
        raise ValueError('anisotropy must be > 0')
    _, _, f, th = _grid(shape)
    c = (anisotropy - 1.0) / (anisotropy + 1.0)
    with np.errstate(divide='ignore'):
        P = f ** -float(alpha) * (1.0 + c * np.cos(4.0 * th))
    P[0, 0] = 0.0
    return np.sqrt(P)


def _filters(shape, alpha, anisotropy, edges):
    """[(H_c, v_c)]: the even filter and the two odd ones, with their variance shares."""
    if not 0.0 <= edges <= 1.0:
        raise ValueError('edges must be in [0, 1]')
    A = amplitude(shape, alpha, anisotropy)
    fy, fx, _, _ = _grid(shape)
    out = [(A.astype(complex), 1.0 - edges)]
    for comp in (fx, fy):
        sgn = np.sign(comp)
        sgn[comp == -0.5] = 0.0                       # Nyquist: its own mirror, must stay real
        out.append((np.where(sgn == 0, A, -1j * sgn * A), edges / 2.0))
    return [(Hc, v) for Hc, v in out if v > 0]


def _r(Hc) -> tuple:
    h = np.fft.ifft2(Hc).real
    s2 = (h ** 2).sum()
    return float((h ** 4).sum() / s2 ** 2), float(s2)


def input_density(shape, kurtosis: float, alpha: float = 2.0, anisotropy: float = 1.0,
                  edges: float = 0.5) -> float:
    """Bernoulli density p of the input that gives the expected output excess `kurtosis`."""
    if kurtosis < 0:
        raise ValueError('kurtosis (excess) must be >= 0')
    if kurtosis == 0:
        return 1.0
    gain = sum(_r(Hc)[0] * v ** 2 for Hc, v in _filters(shape, alpha, anisotropy, edges))
    p = 3.0 / (kurtosis / gain + 3.0)
    return float(p)


def texture(shape, alpha: float = 2.0, anisotropy: float = 1.0, kurtosis: float = 0.0,
            edges: float = 0.5, dark: float = 0.5, seed=0) -> np.ndarray:
    """(H, W) periodic field, mean 0 and SD 1 over its samples (module docstring)."""
    if not 0.0 < dark < 1.0:
        raise ValueError('dark must be in (0, 1)')
    rng = np.random.default_rng(seed)
    p = input_density(shape, kurtosis, alpha, anisotropy, edges)
    if p * shape[0] * shape[1] < 1.0:
        raise ValueError(f'kurtosis {kurtosis}: input density {p:.2e} leaves under one event in the field')
    y = np.zeros(shape)
    for Hc, v in _filters(shape, alpha, anisotropy, edges):
        x = rng.standard_normal(shape)
        if p < 1.0:
            x = x * (rng.random(shape) < p) / np.sqrt(p)
        yc = np.fft.ifft2(Hc * np.fft.fft2(x))
        y += np.sqrt(v / _r(Hc)[1]) * yc.real
    if dark != 0.5:
        y = (y - y.mean()) / y.std()
        y = np.exp(2.0 * norm.ppf(dark) * y)
    return (y - y.mean()) / y.std()


# ---------------------------------------------------------------- estimators
def _power(img, window: bool):
    x = np.asarray(img, float)
    x = x - x.mean()
    if window:
        x = x * np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
    return np.abs(np.fft.fft2(x)) ** 2


def _band(shape, f_lo, f_hi):
    _, _, f, th = _grid(shape)
    f_lo = 2.0 / min(shape) if f_lo is None else f_lo
    return f, th, (f >= f_lo) & (f <= f_hi), f_lo


def spectral_slope(img, f_lo=None, f_hi: float = 0.25, n_bins: int = 20, window: bool = False) -> float:
    """alpha of P ~ f^-alpha: least squares of log mean power on log f over n_bins log-spaced radial
    bins in [f_lo, f_hi] (f_lo default 2 / min(shape)). Only bins with at least MIN_BIN frequencies
    enter: the log of a mean of n periodogram values is biased low by about 1 / (2 n), and the first
    version, which kept bins of 4 to 12 frequencies, fitted 0.883 at alpha = 1 (4 seeds, 256 x 256).
    window: Hann taper, for non-periodic images."""
    P = _power(img, window)
    f, _, band, f_lo = _band(P.shape, f_lo, f_hi)
    edges = np.geomspace(f_lo, f_hi, n_bins + 1)
    idx = np.digitize(f[band], edges) - 1
    keep = [(np.log(f[band][idx == i].mean()), np.log(P[band][idx == i].mean()))
            for i in range(n_bins) if (idx == i).sum() >= MIN_BIN]
    if len(keep) < 3:
        raise ValueError(f'fewer than 3 radial bins hold {MIN_BIN} frequencies; the image is too small')
    lf, lp = np.array(keep).T
    return float(-np.polyfit(lf, lp, 1)[0])


def anisotropy_ratio(img, alpha=None, f_lo=None, f_hi: float = 0.25, window: bool = False) -> float:
    """a of the module docstring: least squares of the whitened power P f^alpha on 1 + c cos 4 theta
    over the band, a = (1 + c) / (1 - c). alpha None: the fitted spectral slope."""
    P = _power(img, window)
    alpha = spectral_slope(img, f_lo, f_hi, window=window) if alpha is None else alpha
    f, th, band, _ = _band(P.shape, f_lo, f_hi)
    w = P[band] * f[band] ** alpha
    X = np.stack([np.ones(band.sum()), np.cos(4.0 * th[band])], 1)
    a0, a1 = np.linalg.lstsq(X, w, rcond=None)[0]
    c = a1 / a0
    return float((1.0 + c) / (1.0 - c))


def excess_kurtosis(x) -> float:
    return float(_kurtosis(np.asarray(x, float).ravel(), fisher=True, bias=True))


def dark_fraction(x) -> float:
    x = np.asarray(x, float).ravel()
    return float((x < x.mean()).mean())


def neighbour_correlation(z) -> float:
    """Mean Pearson correlation of horizontally and vertically adjacent samples (periodic)."""
    z = np.asarray(z, float)
    return float(np.mean([np.corrcoef(z.ravel(), np.roll(z, 1, ax).ravel())[0, 1] for ax in (0, 1)]))


# ---------------------------------------------------------------- textured worlds
FAMILIES = ('rooms', 'rooms_contrast', 'arena', 'mirror', 'rectangle', 'box')   # with the `walls` option
COLOURS = ('luminance', 'green_uv')
RAW_MIN = 6                          # raw values in [RAW_MIN, 255]: keys (kind, g, b) with g >= 6 never
                                     # equal a standard MiniGrid encoding (colour index 0..5)


class _Surface:
    """A wall or floor tile drawn as the colour `rgb`. `encode` returns (kind, g, b), which is
    MiniGrid's tile-cache key: g >= RAW_MIN keeps it apart from every standard object, and r is a
    function of (g, b) in both colour modes, so equal keys mean equal tiles."""

    def _set(self, rgb):
        self.rgb = tuple(int(v) for v in rgb)

    def encode(self):
        kind = super().encode()[0]
        return kind, self.rgb[1], self.rgb[2]

    def render(self, img):
        fill_coords(img, point_in_rect(0, 1, 0, 1), self.rgb)


class SurfaceWall(_Surface, Wall):
    def __init__(self, rgb):
        Wall.__init__(self, 'grey')
        self._set(rgb)


class SurfaceFloor(_Surface, Floor):
    def __init__(self, rgb):
        Floor.__init__(self, 'grey')
        self._set(rgb)


def scene_params(p: dict) -> dict:
    """Every scene parameter, the defaults filled in."""
    return {k: p.get(k, d) for k, d in SCENE_DEFAULTS.items()}


def symmetry(family: str, p: dict):
    """('period', shift) for the translated rooms, else the list of grid maps (functions of an
    (h, w) array) of the layout's symmetry group, and the region (h, w) they act on."""
    from project7_retention import worlds
    if family == 'rooms':
        if p.get('mode', 'translation') != 'translation':
            raise ValueError('rooms: textures are built for mode translation only')
        g = worlds.geometry(p['side'])
        return ('period', g['shift']), (g['arena'] + 2, g['arena'] + 2)
    if family == 'rooms_contrast':        # period = rows from junction A to junction B (the twin shift)
        from project7_retention.pomdp.layouts import STUB, contrast_geometry
        g = contrast_geometry(p['side'], p.get('stub', STUB), p.get('link', 0))
        return ('period', g['shift']), (g['arena'] + 2, g['arena'] + 2)
    eye = [lambda a: a]
    if family == 'arena':
        n = 18 * p.get('scale', 1) + 2
        k = {'s1': 1, 's2': 2, 's4': 4}[p['symmetry']]
        return [lambda a, j=j: np.rot90(a, j * 4 // k) for j in range(k)], (n, n)
    if family == 'mirror':
        return eye + [np.fliplr], (p['size'] + 2, p['size'] + 2)
    if family == 'rectangle':
        return eye + [lambda a: np.rot90(a, 2), np.fliplr, np.flipud], (p['height'] + 2, p['width'] + 2)
    if family == 'box':
        return eye, (p['height'] + 2, p['width'] + 2)
    raise ValueError(f'walls other than plain are built for {FAMILIES}, not {family!r}')


def _orbit_field(group, region, sp: dict, seed) -> tuple:
    """(field over the region, orbit id per cell): a standardised texture constant on every orbit of
    the group. Point groups: the sum of the group images of a field generated on a torus twice the
    region (so opposite edges are not wrapped together), with the input kurtosis multiplied by the
    group order (a sum of m independent copies divides the excess kurtosis by m; the realised value
    is reported by `describe`)."""
    h, w = region
    if group[0] == 'period':
        shift = group[1]
        z = texture((shift, 2 * w), sp['alpha'], sp['anisotropy'], sp['kurtosis'], sp['edges'], sp['dark'],
                    seed=seed)[:, :w]
        z = (z - z.mean()) / z.std()                 # over the orbit values in use (one per orbit)
        orbit = (np.arange(h)[:, None] % shift) * w + np.arange(w)[None, :]
        return z[np.arange(h) % shift], orbit
    m = len(group)
    f = texture((2 * h, 2 * w), sp['alpha'], sp['anisotropy'], sp['kurtosis'] * m, sp['edges'], sp['dark'],
                seed=seed)[:h, :w]
    g = sum(t(f) for t in group)
    ids = np.arange(h * w).reshape(h, w)
    orbit = np.unique(np.minimum.reduce([t(ids) for t in group]), return_inverse=True)[1].reshape(h, w)
    rep = g.ravel()[np.unique(orbit.ravel(), return_index=True)[1]]
    return (g - rep.mean()) / rep.std(), orbit       # standardised over the orbit values


def surface_maps(family: str, p: dict, shape) -> dict:
    """(H, W, 3) uint8 colours of the wall and floor tiles for grid `shape`, the standardised fields
    and the clipped fractions. Colour 'luminance': (v, v, v). 'green_uv': r = the surface mean, g the
    green-like field, b the UV-like field = uv_corr x green + sqrt(1 - uv_corr^2) x an independent
    field, scaled by uv_scale_wall (walls: upper field) or uv_scale_floor (floor: lower field)."""
    sp = scene_params(p)
    if sp['walls'] not in WALLS or sp['colour'] not in COLOURS:
        raise ValueError(f'walls must be in {WALLS} and colour in {COLOURS}')
    group, region = symmetry(family, p)
    H, W = region if shape is None else shape         # None: the symmetry region alone
    out = dict(fields={}, clipped={})
    for k, surf in enumerate(('wall', 'floor')):
        mu = sp['wall_mean'] if surf == 'wall' else sp['floor_mean']
        rgb = np.full((H, W, 3), float(mu))
        if sp['walls'] in ('white', 'natural'):
            zg, orbit = _orbit_field(group, region, sp, [sp['scene_seed'], k, 0])
            zu = zg
            if sp['colour'] == 'green_uv':
                zi, _ = _orbit_field(group, region, sp, [sp['scene_seed'], k, 1])
                zu = sp['uv_corr'] * zg + np.sqrt(1 - sp['uv_corr'] ** 2) * zi
                rep = zu.ravel()[np.unique(orbit.ravel(), return_index=True)[1]]
                zu = (zu - rep.mean()) / rep.std()
            if sp['walls'] == 'white':           # one shuffle of the orbit values, shared by g and UV
                perm = np.random.default_rng([sp['scene_seed'], 2, k]).permutation(orbit.max() + 1)
                first = np.unique(orbit.ravel(), return_index=True)[1]
                zg = zg.ravel()[first][perm][orbit]
                zu = zu.ravel()[first][perm][orbit]
            uv = sp['uv_scale_wall'] if surf == 'wall' else sp['uv_scale_floor']
            h, w = region
            if sp['colour'] == 'luminance':
                rgb[:h, :w] = mu + sp['texture_sd'] * zg[..., None]
            else:
                rgb[:h, :w, 1] = mu + sp['texture_sd'] * zg
                rgb[:h, :w, 2] = mu + uv * sp['texture_sd'] * zu
            out['fields'][surf] = (zg, zu)
        v = np.round(rgb)
        out['clipped'][surf] = float(((v < RAW_MIN) | (v > 255)).any(-1).mean())
        out[surf] = np.clip(v, RAW_MIN, 255).astype(np.uint8)
    out['objects'] = scene_objects(family, p)
    for obj in out['objects']:
        for r, c in obj['cells']:
            out['wall'][r, c] = obj['rgb']
    return out


def scene_objects(family: str, p: dict) -> list:
    """Placed objects, each with its kind, cells (row, col of the MiniGrid grid), size and colour.
    `card` = 'north', 'east', 'south' or 'west': a cue card of `card_cells` wall cells centred on
    that outer wall (open families only), drawn after the texture, so it breaks the layout's
    symmetry as a single cue card does in an open arena."""
    sp = scene_params(p)
    if not sp['card']:
        return []
    if family == 'rooms' or sp['walls'] == 'plain':
        raise ValueError('a cue card is built for the open families with walls other than plain')
    (h, w), k = symmetry(family, p)[1], int(sp['card_cells'])
    side = sp['card']
    if side in ('north', 'south'):
        r, c0 = (0 if side == 'north' else h - 1), (w - k) // 2
        cells = [(r, c0 + i) for i in range(k)]
    elif side in ('west', 'east'):
        c, r0 = (0 if side == 'west' else w - 1), (h - k) // 2
        cells = [(r0 + i, c) for i in range(k)]
    else:
        raise ValueError(f"card must be '', 'north', 'east', 'south' or 'west', got {side!r}")
    rgb = (CARD,) * 3 if sp['colour'] == 'luminance' else (int(round(sp['wall_mean'])), CARD, CARD)
    return [dict(kind='cue_card', wall=side, cells=cells, size=k, rgb=rgb, stability='stable')]


def raw_values(z, mean: float, sd: float) -> tuple:
    """(uint8 values clip(round(mean + sd z), RAW_MIN, 255), clipped fraction)."""
    v = np.round(mean + sd * np.asarray(z))
    return np.clip(v, RAW_MIN, 255).astype(np.uint8), float(((v < RAW_MIN) | (v > 255)).mean())


def retexture(env, wall: np.ndarray, floor: np.ndarray):
    """The env with every Wall and plain grey Floor redrawn from the (H, W, 3) colour maps; landmark
    tiles and subclasses (cue marks) are untouched. The inner env's class is swapped for a subclass
    whose _gen_grid redraws after the original, so every reset keeps the textures."""
    inner = env.unwrapped
    base = type(inner)

    def _gen_grid(self, width, height):
        base._gen_grid(self, width, height)
        for y in range(height):
            for x in range(width):
                obj = self.grid.get(x, y)
                if type(obj) is Wall:
                    self.grid.set(x, y, SurfaceWall(wall[y, x]))
                elif type(obj) is Floor and obj.color == 'grey':
                    self.grid.set(x, y, SurfaceFloor(floor[y, x]))
    inner.__class__ = type('Textured' + base.__name__, (base,), {'_gen_grid': _gen_grid})
    return env


def textured_env(env, family: str, p: dict):
    """layouts._tables calls this on the plain env of a world whose `walls` is not 'plain'."""
    inner = env.unwrapped
    maps = surface_maps(family, p, (inner.height, inner.width))
    return retexture(env, maps['wall'], maps['floor'])


def pixel_gain(family: str, key: tuple) -> np.ndarray:
    """(2, N, D) gain of every view pixel to the raw value of the wall (0) or floor (1) tile it shows,
    from three flat renders, GAIN_STEP raw units apart. key: layouts._layout(family, p)."""
    return _pixel_gain(family, key)


@functools.lru_cache(maxsize=8)
def _pixel_gain(family: str, key: tuple) -> np.ndarray:
    from project5_symmetry.analysis import ceiling_exact as ce
    from project7_retention.pomdp import layouts
    p = dict(zip(layouts._layout_keys(family), key))
    mw, mf = int(round(p['wall_mean'])), int(round(p['floor_mean']))
    if not (RAW_MIN <= min(mw, mf) and max(mw, mf) + GAIN_STEP <= 255):
        raise ValueError(f'wall_mean and floor_mean (+ {GAIN_STEP}) must lie in [{RAW_MIN}, 255]')
    tabs = []
    for dw, df in ((0, 0), (GAIN_STEP, 0), (0, GAIN_STEP)):
        env = layouts._env(family, p)
        H, W = env.unwrapped.height, env.unwrapped.width
        tabs.append(ce.build_world(retexture(env, np.full((H, W, 3), mw + dw, np.uint8),
                                             np.full((H, W, 3), mf + df, np.uint8))))
    if not all(np.array_equal(tabs[0]['states'], t['states']) for t in tabs[1:]):
        raise AssertionError('the flat renders enumerate different states')
    gain = np.stack([np.round((t['obs'].astype(float) - tabs[0]['obs']) / GAIN_STEP, 1) for t in tabs[1:]])
    if not np.isin(gain, (0.0, 0.7, 1.0)).all():
        raise AssertionError(f'unexpected pixel gains {np.unique(gain)}')
    return gain


class NoiseChannel:
    """Vector emission mean[s] + independent Gaussian noise of SD sd[s, d] per dimension; sd = 0 is
    exact. Likelihood: a state whose noiseless dimensions do not equal the observation has 0; among
    the others only those with the most noiseless dimensions count (a point mass beats a density);
    each gets prod_d N(o_d; mean, sd) over its noisy dimensions. Requires that states with equal
    means have equal sd rows (checked), so derived.py's emission code (equal means) stays exact."""

    def __init__(self, name: str, mean: np.ndarray, sd: np.ndarray, depends_on: tuple = ('pose',),
                 predicted: bool = True):
        self.name, self.depends_on, self.predicted = name, tuple(depends_on), bool(predicted)
        self._mean = np.ascontiguousarray(mean, dtype=np.float64) + 0.0
        self._sd = np.ascontiguousarray(sd, dtype=np.float64)
        if self._mean.shape != self._sd.shape or self._mean.ndim != 2 or self._sd.min() < 0:
            raise ValueError('mean and sd must be (N, D), sd >= 0')
        self.sigma = float(self._sd.max())
        rows, rid = np.unique(np.hstack([self._mean, self._sd]), axis=0, return_inverse=True)
        self._row_id = rid.ravel()
        D = self._mean.shape[1]
        self._m, self._s = rows[:, :D], rows[:, D:]
        if len(np.unique(self._m, axis=0)) != len(rows):
            raise ValueError(f'{name}: two states share a mean and differ in sd')
        self._zero = self._s == 0
        self._nzero = self._zero.sum(1)
        self._logs = np.where(self._zero, 0.0, np.log(np.where(self._zero, 1.0, self._s))).sum(1)

    def mean(self):
        return self._mean

    def spec(self) -> bytes:
        return (repr(('noise_table', self.depends_on, self.predicted)).encode() + self._mean.tobytes()
                + self._sd.tobytes())

    def sample(self, states, rng):
        states = np.asarray(states)
        return self._mean[states] + self._sd[states] * rng.standard_normal(states.shape + (self._mean.shape[1],))

    def likelihood(self, obs):
        obs = np.ascontiguousarray(obs, dtype=np.float64)
        n, R = len(obs), len(self._m)
        ll = np.full((n, R), -np.inf)
        for lo in range(0, R, LIK_BLOCK):
            m, s, z = self._m[lo:lo + LIK_BLOCK], self._s[lo:lo + LIK_BLOCK], self._zero[lo:lo + LIK_BLOCK]
            d = obs[:, None, :] - m[None]
            ok = ~np.any(z[None] & (d != 0), axis=2)
            q = np.where(z[None], 0.0, d / np.where(z, 1.0, s)[None])
            val = -0.5 * (q ** 2).sum(2) - self._logs[lo:lo + LIK_BLOCK][None]
            ll[:, lo:lo + LIK_BLOCK] = np.where(ok, val, -np.inf)
        valid = np.isfinite(ll)
        if not valid.any(1).all():
            raise ValueError(f'{self.name}: an observation matches no state')
        best = np.where(valid, self._nzero[None], -1).max(1, keepdims=True)
        ll = np.where(valid & (self._nzero[None] == best), ll, -np.inf)
        ll -= ll.max(1, keepdims=True)
        return np.exp(ll)[:, self._row_id]

    def dprime(self, s0, s1):
        m0, m1, v0, v1 = self._mean[s0], self._mean[s1], self._sd[s0] ** 2, self._sd[s1] ** 2
        exact = (v0 == 0) & (v1 == 0)
        inf = np.any(exact & (m0 != m1), axis=-1)
        q = np.where(exact, 0.0, (m0 - m1) ** 2 / np.where(exact, 1.0, 0.5 * (v0 + v1)))
        return np.where(inf, np.inf, np.sqrt(q.sum(-1)))


def noise_vision(mean: np.ndarray, family: str, key: tuple, p: dict, vision_sigma: float,
                 depends_on: tuple) -> NoiseChannel:
    """The vision channel of walls = 'random_cells': each colour channel of each wall and floor pixel
    redrawn at every step, with the per-channel SD of the frozen textures (luminance: texture_sd on
    R, G and B; green_uv: 0 on R, texture_sd on G, uv_scale x texture_sd on B, wall or floor)."""
    sp = scene_params(p)
    s = sp['texture_sd'] / 255.0
    if sp['colour'] == 'luminance':
        per = [np.array([s, s, s])] * 2
    else:
        per = [np.array([0.0, s, sp['uv_scale_wall'] * s]), np.array([0.0, s, sp['uv_scale_floor'] * s])]
    gain = pixel_gain(family, key)
    D = mean.shape[1]
    sd = sum(g * np.tile(c, D // 3)[None] for g, c in zip(gain, per))
    sd = np.sqrt(sd ** 2 + vision_sigma ** 2)
    return NoiseChannel('vision', mean, sd, depends_on, True)


def distal_table(h: np.ndarray, pattern: str) -> np.ndarray:
    """(len(h), RING - 1) luminance of the distal ring seen at heading h (90 degrees x h): the RING
    sectors in egocentric order starting straight ahead, without the one straight behind (a 300-degree
    field). The ring is at infinite distance, so the reading depends on the heading alone."""
    L = np.asarray(RING_PATTERNS[pattern], float)
    rot = np.stack([np.roll(L, -2 * int(x)) for x in range(4)])
    keep = [i for i in range(RING) if i != RING // 2]
    return rot[np.asarray(h)][:, keep]


def finish(world, family: str, p: dict):
    """Distal cues and variable lighting, added after the layout's own channels (layouts.make)."""
    from dataclasses import replace
    import scipy.sparse as sp_
    from project7_retention.pomdp.channels import TableChannel
    from project7_retention.pomdp.model import Latent
    sc = scene_params(p)
    if not sc['distal'] and not sc['lighting']:
        return world
    if sc['distal']:
        if sc['distal'] not in RING_PATTERNS:
            raise ValueError(f'distal must be one of {tuple(RING_PATTERNS)}')
        tab = distal_table(world.pose[:, 2], sc['distal'])
        world = replace(world, channels={**world.channels, 'distal': TableChannel(
            'distal', tab, p.get('vision_sigma', 0.0), ('heading',), True)})
    r = sc['lighting']
    if not r:
        return world
    if not 0 < r < 1:
        raise ValueError('lighting must be in (0, 1): the dim level is 1 - lighting')
    N = world.N
    s, lev = np.tile(np.arange(N), 2), np.repeat([0, 1], N)       # level 0 dim, 1 bright
    gain = np.where(lev == 0, 1.0 - r, 1.0)[:, None]

    def lift(ch):
        if isinstance(ch, NoiseChannel):
            m, sd = ch.mean()[s], ch._sd[s]
            return NoiseChannel(ch.name, m * gain if ch.name == 'vision' else m,
                                sd * gain if ch.name == 'vision' else sd, (*ch.depends_on, 'lighting'), ch.predicted)
        if isinstance(ch, TableChannel) and ch.name == 'vision':
            return TableChannel(ch.name, ch.mean()[s] * gain, ch.sigma, (*ch.depends_on, 'lighting'), ch.predicted)
        from project7_retention.pomdp import senses
        return senses.lift(ch, s)

    def classes(*keys):
        return np.unique(np.stack(keys, 1), axis=0, return_inverse=True)[1].ravel()
    lat = {k: replace(v, label=v.label[s], base=classes(v.base[s], lev)) for k, v in world.latents.items()}
    lat['lighting'] = Latent('lighting', ('dim', 'bright'), lev, s, 'fixed_per_episode',
                             f'drawn per episode; the view is multiplied by {1 - r} when dim (variable feature)')
    T = [sp_.block_diag([Ta, Ta]).tocsr() for Ta in world.transition]
    return replace(world, transition=T, start=np.concatenate([world.start, world.start]) / 2,
                   pose=world.pose[s], latents=lat, channels={k: lift(c) for k, c in world.channels.items()},
                   legacy_start=False)


# ---------------------------------------------------------------- descriptors
def _geodesic(cells: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """(len(sources), len(cells)) 4-neighbour step distances between cells ((col, row) rows)."""
    index = {(int(c), int(r)): i for i, (c, r) in enumerate(cells)}
    out = np.full((len(sources), len(cells)), -1, np.int64)
    for k, s in enumerate(sources):
        out[k, s] = 0
        q = deque([s])
        while q:
            i = q.popleft()
            c, r = cells[i]
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                j = index.get((int(c + dc), int(r + dr)))
                if j is not None and out[k, j] < 0:
                    out[k, j] = out[k, i] + 1
                    q.append(j)
    return out


def correlation_along_path(world, states, obs, max_lag: int = 20, max_dist: int = 10, mask=None) -> dict:
    """mask: (N, D) bool, the dimensions that count at each state (None: all). A pixel is centred on
    its mean over the samples where it counts, and a pair of views is compared on the dimensions
    that count in both."""
    D = obs.shape[-1]
    M = np.ones(states.shape + (D,), bool) if mask is None else mask[states]
    flat, fm = obs.reshape(-1, D), M.reshape(-1, D)
    mu = (flat * fm).sum(0) / np.maximum(fm.sum(0), 1)
    o = (obs - mu) * M
    pose = world.pose[states]
    by_d = {d: [] for d in range(max_dist + 1)}
    by_h = {h: [] for h in range(4)}
    for lag in range(1, max_lag + 1):
        both = (M[:, :-lag] & M[:, lag:]).reshape(-1, D)
        a, b = o[:, :-lag].reshape(-1, D) * both, o[:, lag:].reshape(-1, D) * both
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        ok = (na > 0) & (nb > 0)
        r = np.full(len(a), np.nan)
        r[ok] = (a[ok] * b[ok]).sum(1) / (na[ok] * nb[ok])
        pa, pb = pose[:, :-lag].reshape(-1, 3), pose[:, lag:].reshape(-1, 3)
        dist = np.hypot(*(pa[:, :2] - pb[:, :2]).T)
        dh = (pb[:, 2] - pa[:, 2]) % 4
        for d in range(max_dist + 1):
            sel = ok & (dh == 0) & (np.abs(dist - d) < 0.5)
            by_d[d].append(r[sel])
        for h in range(4):
            by_h[h].append(r[ok & (dist == 0) & (dh == h)])
    dist_curve = {d: dict(mean=float(np.concatenate(v).mean()) if sum(map(len, v)) else None,
                          n=int(sum(map(len, v)))) for d, v in by_d.items()}
    turn_curve = {90 * h: dict(mean=float(np.concatenate(v).mean()) if sum(map(len, v)) else None,
                               n=int(sum(map(len, v)))) for h, v in by_h.items()}
    length = None
    pts = [(d, c['mean']) for d, c in dist_curve.items() if c['mean'] is not None]
    for (d0, c0), (d1, c1) in zip(pts, pts[1:]):
        if c0 >= 1 / np.e > c1:
            length = float(d0 + (c0 - 1 / np.e) / (c0 - c1) * (d1 - d0))
            break
    return dict(by_distance=dist_curve, by_turn_degrees=turn_curve, length_cells=length,
                rule='first distance with mean correlation < 1/e, same heading; None if not reached')


def predictable_fraction(world, probs, states, obs, names, masks=None) -> dict:
    """Per channel in `names` and pooled (module docstring), from the oracle's exact filter.
    masks: channel -> (N, D) bool of the dimensions that count at each state (default all)."""
    from project7_retention.pomdp import oracle
    n, T1 = states.shape
    N, A = world.N, world.A
    probs = np.ascontiguousarray(np.broadcast_to(np.asarray(probs, float), (N, A)))
    PT = world.policy_matrix(probs).T.tocsr()
    TT = [Ta.T.tocsr() for Ta in world.transition]
    chans = [world.channels[c] for c in sorted(world.channels) if c in obs]
    achans = [world.action_channels[c] for c in sorted(world.action_channels) if c in obs]
    err = {c: 0.0 for c in names}
    masks = {c: (masks or {}).get(c) for c in names}
    W = {c: (np.ones(states.shape + (obs[c].shape[-1],)) if masks[c] is None else masks[c][states].astype(float))
         for c in names}
    # the baseline is each dimension's mean over all samples; a mask restricts where both errors are
    # summed, never the baseline (a baseline from masked samples alone would know the mask)
    tot_mean = {c: obs[c][:, 1:].reshape(-1, obs[c].shape[-1]).mean(0) for c in names}
    tot = {c: 0.0 for c in names}
    sl = slice(0, n)
    pred = np.broadcast_to(world.start, (n, N))
    for t in range(T1):
        if t >= 1:
            for c in names:
                mhat = pred @ world.channels[c].mean()
                err[c] += float((W[c][:, t] * (obs[c][:, t] - mhat) ** 2).sum())
                tot[c] += float((W[c][:, t] * (obs[c][:, t] - tot_mean[c]) ** 2).sum())
        b = pred * oracle._likelihood(chans, obs, sl, t, (n, N))
        b /= b.sum(1, keepdims=True)
        if t < T1 - 1:
            la = oracle._likelihood(achans, obs, sl, t, (n, A)) if achans else None
            pred = oracle._predict(TT, PT, probs, b, la)
    out = {c: dict(fraction=1.0 - err[c] / tot[c], unpredictable=err[c] / (n * (T1 - 1)),
                   total=tot[c] / (n * (T1 - 1))) for c in names}
    out['overall'] = dict(fraction=1.0 - sum(err.values()) / sum(tot.values()))
    return out


def discriminability(world, name: str = 'vision', max_pairs: int = 20_000, seed: int = 0) -> dict:
    mean = world.channels[name].mean()
    D = mean.shape[1]
    cell_of = world.latents['position'].label
    cells = np.array(world.latents['position'].values)
    rng = np.random.default_rng(seed)
    i = rng.integers(world.N, size=max_pairs)
    by_h = [np.flatnonzero(world.pose[:, 2] == h) for h in range(4)]
    j = np.array([by_h[h][rng.integers(len(by_h[h]))] for h in world.pose[i, 2]])
    keep = j != i
    i, j = i[keep], j[keep]
    src = np.unique(cell_of[i])
    geo = _geodesic(cells, src)
    g = geo[np.searchsorted(src, cell_of[i]), cell_of[j]]
    dist = np.linalg.norm(mean[i] - mean[j], axis=1) / np.sqrt(D)
    out = {}
    for d in np.unique(g):
        sel = g == d
        out[int(d)] = dict(mean_distance=float(dist[sel].mean()), identical=float((dist[sel] == 0).mean()),
                           n=int(sel.sum()))
    return dict(by_geodesic=out, pairs=int(len(i)), units='Euclidean distance of mean views / sqrt(D)')


def scene_mask(world):
    """(N, D) bool: vision dimensions that show a wall or floor tile, for the families in FAMILIES
    (any `walls`, plain included: the gain comes from flat renders of the layout); None otherwise.
    A world with variable lighting repeats its layout's states, so the mask is tiled."""
    from project7_retention.pomdp import layouts
    p = world.params
    if p.get('family') not in FAMILIES or 'vision' not in world.channels:
        return None
    fam = p['family']
    g = pixel_gain(fam, layouts._layout(fam, layouts._fill(fam, {k: v for k, v in p.items() if k != 'family'})))
    m = (g.sum(0) > 0)
    return np.tile(m, (world.N // len(m), 1)) if world.N != len(m) else m


def p_has_scene(p: dict) -> bool:
    return p.get('family') in FAMILIES and p.get('walls', 'plain') != 'plain'


def contrast_stats(values) -> dict:
    return dict(excess_kurtosis=excess_kurtosis(values), dark_fraction=dark_fraction(values),
                n=int(np.size(values)))


def stability(world, states, obs, name: str) -> float:
    """Share of the sampled emission variance explained by the pose alone (the variance of the per-
    pose mean over the samples / the total variance): what stays fixed across steps and episodes.
    Per-step noise and episode-level variable features (lighting) lower it."""
    o = obs[name].reshape(-1, obs[name].shape[-1])
    key = np.unique(world.pose[states.ravel()], axis=0, return_inverse=True)[1].ravel()
    cnt = np.bincount(key)
    mean = np.stack([np.bincount(key, weights=o[:, d]) for d in range(o.shape[1])], 1) / cnt[:, None]
    return float(mean[key].var(0).sum() / o.var(0).sum())


def describe(world, n: int = 200, T: int = 200, seed: int = 0, max_lag: int = 20) -> dict:
    """The scene descriptors of `world` under the paper's random walk (module docstring)."""
    from project7_retention.policies import RandomWalk
    policy = RandomWalk()
    states, actions = world.sample_paths(policy, n, T, seed)
    obs = world.observe(states, actions, seed)
    names = [c for c in sorted(world.channels) if c != 'hd' and np.asarray(world.channels[c].mean()).ndim == 2
             and not hasattr(world.channels[c], 'P')]
    probs = policy.p[:world.A]                    # as info_sheet.py: the walk's action probabilities
    out = dict(spec_hash=world.spec_hash(), params=world.params, n_paths=n, T=T, seed=seed,
               policy=type(policy).__name__, channels=names)
    vis = obs['vision']
    out['correlation'] = correlation_along_path(world, states, vis, max_lag)
    out['predictable'] = predictable_fraction(world, probs, states, obs, names)
    mask = scene_mask(world)
    if mask is not None:
        lum = vis.reshape(-1, vis.shape[-1] // 3, 3).mean(-1)
        lm = mask[states].reshape(-1, vis.shape[-1] // 3, 3).any(-1)
        out['scene_pixels'] = dict(
            rule='only the view pixels that show a wall or floor tile (pixel_gain > 0 at the state); blank, '
                 'landmark and agent pixels are left out, because blank pixels dominate the whole-view numbers',
            fraction_of_pixels=float(mask[states].mean()),
            correlation=correlation_along_path(world, states, vis, max_lag, mask=mask),
            predictable=predictable_fraction(world, probs, states, obs, ['vision'], masks={'vision': mask}),
            contrast=contrast_stats(lum.ravel()[lm.ravel()]))
    out['predictable_band'] = 'not set: no config states the band of Part 4.10'
    out['discriminability'] = discriminability(world, 'vision')
    out['contrast_views'] = contrast_stats(vis.reshape(-1, vis.shape[-1] // 3, 3).mean(-1)
                                           if vis.shape[-1] % 3 == 0 else vis)
    out['stability'] = {c: stability(world, states, obs, c) for c in names}
    if p_has_scene(world.params):
        out['objects'] = scene_objects(world.params['family'], world.params)
    p = world.params
    if p.get('walls', 'plain') in ('white', 'natural'):
        maps = surface_maps(p['family'], p, None)
        out['contrast_cells'] = {}
        for k, (zg, zu) in maps['fields'].items():
            out['contrast_cells'][k] = dict(green=contrast_stats(zg), uv=contrast_stats(zu),
                                            neighbour_correlation=neighbour_correlation(zg),
                                            green_uv_correlation=float(np.corrcoef(zg.ravel(), zu.ravel())[0, 1]))
    return out


# ---------------------------------------------------------------- validation table and CLI
def validate(size: int = 256, seeds=(0, 1, 2, 3)) -> list:
    """Known-answer table of the generator: one row per setting, the mean over seeds."""
    rows = []
    grid = [dict(alpha=a, anisotropy=1.0, kurtosis=0.0) for a in (1.0, 2.0, 3.0)]
    grid += [dict(alpha=2.0, anisotropy=r, kurtosis=0.0) for r in (2.0, 4.0)]
    grid += [dict(alpha=2.0, anisotropy=1.0, kurtosis=k) for k in (3.0, 10.0)]
    grid += [dict(alpha=2.0, anisotropy=2.0, kurtosis=3.0), dict(alpha=2.0, anisotropy=1.0, kurtosis=0.0, dark=0.7)]
    for g in grid:
        z = [texture((size, size), seed=[s, 7], **g) for s in seeds]
        rows.append(dict(**g, size=size, seeds=len(seeds),
                         slope=float(np.mean([spectral_slope(x) for x in z])),
                         anisotropy_hat=float(np.mean([anisotropy_ratio(x, alpha=g['alpha']) for x in z])),
                         kurtosis_hat=float(np.mean([excess_kurtosis(x) for x in z])),
                         dark_hat=float(np.mean([dark_fraction(x) for x in z]))))
    return rows


def image_statistics(images, alpha_for_anisotropy=None) -> dict:
    """Median over images of: spectral slope and anisotropy ratio (Hann window, the images are not
    periodic), excess kurtosis and dark fraction of the pixel values, RMS contrast (SD / mean).
    images: (n, H, W) float. The images of one movie are not independent; n is not a sample size."""
    x = np.asarray(images, float)
    slope = np.array([spectral_slope(im, window=True) for im in x])
    a = alpha_for_anisotropy
    aniso = np.array([anisotropy_ratio(im, alpha=a if a is not None else sl, window=True)
                      for im, sl in zip(x, slope)])
    kurt = np.array([excess_kurtosis(im) for im in x])
    dark = np.array([dark_fraction(im) for im in x])
    m = x.reshape(len(x), -1).mean(1)
    rms = x.reshape(len(x), -1).std(1) / np.where(m > 0, m, np.nan)
    q = lambda v: dict(median=float(np.nanmedian(v)), q25=float(np.nanpercentile(v, 25)),
                       q75=float(np.nanpercentile(v, 75)))
    return dict(slope=q(slope), anisotropy=q(aniso), excess_kurtosis=q(kurt), dark_fraction=q(dark),
                rms_contrast=q(rms), n_images=len(x))


def footage(paths: dict, step: int = 10) -> dict:
    """Statistics of the Qiu et al. 2021 image crops (Zenodo 4812404, CC BY 4.0): every `step`-th
    crop of each file. Channel 0 (B of BGR) is read as UV and channel 1 (G) as green; channel 2 is
    empty in the files (checked). The channel assignment is inferred from the file name and the
    camera, not from the authors' code."""
    import h5py
    out = {}
    for field, path in paths.items():
        with h5py.File(path, 'r') as h:
            x = h['movie_bgr_real'][::step].astype(float)
        uv, green = x[..., 0], x[..., 1]
        r = [np.corrcoef(u.ravel(), g.ravel())[0, 1] for u, g in zip(uv, green)]
        ratio = uv.reshape(len(x), -1).std(1) / green.reshape(len(x), -1).std(1)
        out[field] = dict(green=image_statistics(green), uv=image_statistics(uv),
                          green_uv_correlation=float(np.nanmedian(r)),
                          uv_over_green_sd=float(np.nanmedian(ratio)), crops=len(x), step=step,
                          empty_channel_max=float(x[..., 2].max()))
    return out


def windowed_check(size: int = 128, seeds=range(8)) -> dict:
    """Known answer for the windowed estimators on non-periodic crops: a 128 x 128 corner of a
    512 x 512 field of known alpha and anisotropy (the footage path)."""
    rows = {}
    for alpha in (1.0, 2.0, 3.0):
        z = [texture((4 * size, 4 * size), alpha, 2.0, seed=[s, 5])[:size, :size] for s in seeds]
        rows[alpha] = dict(slope=float(np.mean([spectral_slope(x, window=True) for x in z])),
                           anisotropy=float(np.mean([anisotropy_ratio(x, alpha=alpha, window=True) for x in z])))
    return dict(rows=rows, anisotropy_set=2.0, size=size, seeds=len(list(seeds)))


def picture(family: str, params: dict, out, T: int = 150, seed: int = 0, tile: int = 8) -> None:
    """One figure per layout: a row per wall type with the top-down layout and a random-walk path of
    T steps, then three egocentric vision frames (sampled, so 'random_cells' shows its noise)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import layouts
    fig, axes = plt.subplots(len(WALLS), 4, figsize=(11, 2.9 * len(WALLS)),
                             gridspec_kw=dict(width_ratios=(2.2, 1, 1, 1)))
    for row, walls in zip(axes, WALLS):
        p = {**params, 'walls': walls} if walls != 'plain' else {k: v for k, v in params.items()
                                                                if k not in SCENE_DEFAULTS}
        world = layouts.make(family, **p)
        inner = layouts._tables(family, *layouts._layout(family, layouts._fill(family, p)))['inner']
        img = inner.get_full_render(False, tile)
        st, ac = world.sample_paths(RandomWalk(), 1, T, seed)
        xy = world.pose[st[0], :2] * tile + tile / 2
        row[0].imshow(img)
        row[0].plot(xy[:, 0], xy[:, 1], '-', color='w', lw=0.8, alpha=0.9)
        row[0].plot(*xy[0], 'o', color='w', ms=4)
        row[0].set_title(f'{walls}: layout, {T}-step random walk', fontsize=8)
        frames = world.observe(st, ac, seed)['vision'][0]
        for ax, t in zip(row[1:], (0, T // 2, T)):
            ax.imshow(np.clip(frames[t].reshape(7, 7, 3), 0, 1), interpolation='nearest')
            ax.set_title(f'view, step {t}', fontsize=8)
        for ax in row:
            ax.set_xticks([]), ax.set_yticks([])
    colour = params.get('colour', SCENE_DEFAULTS['colour'])
    fig.suptitle(f'{family} {params}: scene types (colour {colour}; green_uv shows G = green-like, '
                 f'B = UV-like)', fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('validate')
    v.add_argument('--out', required=True)
    pi = sub.add_parser('picture')
    pi.add_argument('--family', required=True)
    pi.add_argument('--param', action='append', default=[], metavar='KEY=VALUE')
    pi.add_argument('--out', required=True)
    fo = sub.add_parser('footage')
    fo.add_argument('--upper', required=True)
    fo.add_argument('--lower', required=True)
    fo.add_argument('--out', required=True)
    d = sub.add_parser('describe')
    d.add_argument('--factory', required=True)
    d.add_argument('--param', action='append', default=[], metavar='KEY=VALUE')
    d.add_argument('--n', type=int, default=200)
    d.add_argument('--T', type=int, default=200)
    d.add_argument('--seed', type=int, default=0)
    d.add_argument('--tag', required=True)
    d.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from project7_retention import provenance  # noqa: F401  (recorded by the caller's run record)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'picture':
        from project7_retention.analysis.pomdp_quantities import parse_value
        params = {k: parse_value(v) for k, v in (kv.split('=', 1) for kv in a.param)}
        path = out / f'scenes_{a.family}.png'
        if path.exists():
            raise SystemExit(f'{path} exists; refusing to overwrite')
        picture(a.family, params, path)
        print(path)
        return
    if a.cmd == 'validate':
        path = out / 'texture_validation.json'
        doc = dict(rows=validate(), windowed=windowed_check())
    elif a.cmd == 'footage':
        path = out / 'qiu2021_statistics.json'
        doc = dict(source='Qiu et al. 2021, Zenodo 10.5281/zenodo.4812404 v1.0, CC BY 4.0',
                   files=dict(upper=a.upper, lower=a.lower), statistics=footage(dict(upper=a.upper, lower=a.lower)))
    else:
        import importlib
        from project7_retention.analysis.pomdp_quantities import parse_value
        mod, fn = a.factory.split(':')
        params = dict(kv.split('=', 1) for kv in a.param)
        world = getattr(importlib.import_module(mod), fn)(**{k: parse_value(x) for k, x in params.items()})
        doc = describe(world, a.n, a.T, a.seed)
        doc['tag'] = a.tag
        path = out / f'scene_{a.tag}_{doc["spec_hash"][:16]}.json'
    if path.exists():
        raise SystemExit(f'{path} exists; refusing to overwrite')
    path.write_text(json.dumps(doc, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    print(path)


if __name__ == '__main__':
    main()
