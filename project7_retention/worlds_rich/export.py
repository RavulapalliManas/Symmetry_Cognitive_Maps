#!/usr/bin/env python3
"""Export one discrete-pose world from the rearing repository's 2.5D raycaster into a static world file.

Run once, with the rearing package importable (its own environment: numpy 2.2.6, scipy 1.15.1, powerbox 1.0.0,
scikit-image 0.26.0, dacite, rfc8785, minigrid for the encoder card's fold-paper reference world). This module
imports nothing from project7; the output is read by world.py with numpy alone.

Two layouts (DESIGNS), the same surfaces and card scheme. Surfaces: rearing's band-limited pattern set
("pattern" kind, one pattern on all floors and one on all walls), period 4 cells, so rooms whose pitch is a multiple
of 4 cells read the same texels; the distant panorama is 1/f noise (slope 1, powerbox). 8 headings (45 degrees),
actions forward, left, right, stay, step d = 4 cm. Each room has two plain cue cards, full wall height:
    approach card  outside the room, on a wall no pose inside the room sees
    far card       on the room's north wall, centred; visible from most of the room
Grey levels are 130 except in the paired rooms. A target distinction is the binary latent "room a or room b" over
the room-frame cells of the two rooms; twin states share the room-frame cell and the heading. far targets carry
their cue where it pays off; door targets carry it outside, and the rooms behind are identical, so their
information has to be held; mixed targets carry a door-type approach card plus a far card only 4 grey levels apart,
which makes the room identifiable inside (for a noise-free observer any difference is complete information) while
adding almost no input energy. The cards break the rotation symmetry, so rearing reads textures at world
coordinates (order 1); twins are identical in geometry and texture by the period and differ in the cards and in what
the openings show. export() counts the identical twin rows.

'line' (DESIGN; v1 had 13 rooms and no door_35 or mixed pairs, card_rooms_v1.json holds it). The line geometry of
rearing's room_array (line_cells): 19 rooms of 6 x 6 cells, pitch 8, a 2 x 3 door stub under each, one corridor 2
cells wide below them. The approach card is on the corridor's north wall just west of the stub (its face lies in
the plane of the stub's opening). Room frame: the room, its stub and the 6 x 2 corridor stretch in front of it.
    rooms 1-6     far_120 (190 / 70), far_60 (160 / 100), far_30 (145 / 115)
    rooms 8-13    door_140 (approach 200 / 60), door_70 (165 / 95), door_35 (148 / 113)
    rooms 14-17   mixed_116 (approach 188 / 72, far 132 / 128), mixed_157 (approach 208 / 51, far 132 / 128)
    rooms 0, 7, 18  neutral buffers
  The mixed approach contrasts were set from the v1 sheet so that their energy brackets far_60 and far_120:
  door energy rose as contrast^2.18 between door_70 and door_140 (0.0309, 0.1398).

'grid' (DESIGN_GRID): not a line off a corridor. 2 x 3 rooms of 6 x 6 cells at pitch 12, each joined to its east
and north neighbours by a 1-cell-wide passage with two bends, so no room sees into another: a room's west passage
is (x0-6, y0), (x0-5, y0..y0+4), (x0-4..x0-1, y0+4); its south passage is the same shape transposed. Every room has
all four openings: on the outer walls the passages are dead ends of the same shape, so all six interiors and what
they see are identical. The dead ends are extended straight outward, beyond the bends, to 512 free cells, so the
centroid rearing centres coordinates on is exact (grid_rooms_v1, 386 cells, lost the twins to rounding). Room frame: the room, its west passage and its south passage. The approach card is in the
room's own west passage, on the east wall of (x0-5, y0+2..y0+3), which no room sees.
    rooms (row-major from the south-west) 0, 1 far_60; 2, 3 door_140; 4, 5 mixed_116 (as in the line)

Pipeline (rearing code, unchanged): spec -> compile_world -> render_world (in memory) -> encode_ring per
position -> input_table (pose = position x 8 + heading, dimension 960) -> encoder card (make_encoder_card over
rearing's four reference worlds: card mean and step distance) -> rodent policy table and its stationary
distribution -> observer.py posteriors on 3 held-out paths at d' = 1 and 3 (the reference for the
reproduction test).

Output, refusing to overwrite: <out>/<name>.npz and <out>/<name>.json (manifest: rearing commit and per-file
sha256 of the snapshot that ran, package versions, the spec and its hashes, array sha256, timings, peak RSS).

Peak memory (stated before launch): the render holds n_positions x 180 x 720 x 6 bytes (750 positions: 583 MB,
measured peak 832 MB for card_rooms_v1; line v2, 1,098 positions: 854 MB); the encoder card renders its reference worlds one at a time (open arena, 625 positions: 486 MB),
after the world's render is freed. Under 1.3 GB.

CLI: export.py --out DIR --name NAME --rearing-root PATH --rearing-commit SHA [--design line|grid]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

FORMAT = 'project7_retention.worlds_rich/v1'
SURFACES = dict(card_width=2, card_bottom_cm=0.0, card_top_cm=30.0, neutral_level=130, floor_pattern=1, wall_pattern=5,
                pattern=dict(n=8, tile_cells=4, max_cycles=2, contrast=0.3, levels=[40.0, 130.0], set_seed=0),
                distant=dict(kind='noise', level=128, contrast=0.3, slope=1.0, seed=2))
DESIGN = dict(SURFACES, layout='line', n_rooms=19, room_width=6, room_height=6, room_gap=2, corridor_width=2,
              corridor_length=3,
              approach_level=[130] * 8 + [200, 60, 165, 95, 148, 113, 188, 72, 208, 51, 130],
              far_level=[130, 190, 70, 160, 100, 145, 115] + [130] * 7 + [132, 128, 132, 128, 130],
              targets={'far_120': [1, 2], 'far_60': [3, 4], 'far_30': [5, 6], 'door_140': [8, 9], 'door_70': [10, 11],
                       'door_35': [12, 13], 'mixed_116': [14, 15], 'mixed_157': [16, 17]})
DESIGN_GRID = dict(SURFACES, layout='grid', cols=3, rows=2, room_width=6, room_height=6, pitch=12, pad_to=512,
                   approach_level=[130, 130, 200, 60, 188, 72], far_level=[160, 100, 130, 130, 132, 128],
                   targets={'far_60': [0, 1], 'door_140': [2, 3], 'mixed_116': [4, 5]})
# line v3 (22 Nov 2026): v2 gave both mixed pairs the faint far levels 132 / 128, so rooms 14 and 16 (and 15 and 17)
# were identical inside and the mixed bound fell to 0.963. v3 moves mixed_157's far card to 134 / 126; nothing else.
DESIGN_V3 = dict(DESIGN, far_level=DESIGN['far_level'][:16] + [134, 126, 130])
DESIGNS = {'line': DESIGN, 'line_v3': DESIGN_V3, 'grid': DESIGN_GRID}
REF_SEED, REF_PATHS, REF_VIEWS, REF_DPRIME = 20261122, 3, 50, (1.0, 3.0)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(a.dtype.str.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def grid_frame(d: dict = DESIGN_GRID) -> dict:
    """cell -> (room, local) for every free cell of the grid; room -1 for the dead ends beyond the east and north
    rooms (they belong to no room frame). local = (y - y0 + 6) x 12 + (x - x0 + 6)."""
    P, rw, rh = d['pitch'], d['room_width'], d['room_height']
    if P % d['pattern']['tile_cells'] or (rw, rh, P) != (6, 6, 12):
        raise ValueError('the grid passages are drawn for 6 x 6 rooms at pitch 12 (a multiple of the texture period)')
    out = {}

    def add(cells, room, x0, y0):
        for c in cells:
            if c in out:
                raise ValueError(f'cell {c} drawn twice')
            out[c] = (room, (c[1] - y0 + 6) * 12 + (c[0] - x0 + 6) if room >= 0 else -1)

    def west(x0, y0):
        return [(x0 - 6, y0)] + [(x0 - 5, y0 + j) for j in range(5)] + [(x0 - 4 + j, y0 + 4) for j in range(4)]

    def south(x0, y0):
        return [(x0, y0 - 6)] + [(x0 + j, y0 - 5) for j in range(5)] + [(x0 + 4, y0 - 4 + j) for j in range(4)]

    for cy in range(d['rows']):
        for cx in range(d['cols']):
            r, x0, y0 = cy * d['cols'] + cx, cx * P, cy * P
            add([(x0 + i, y0 + j) for i in range(rw) for j in range(rh)] + west(x0, y0) + south(x0, y0), r, x0, y0)
            if cx == d['cols'] - 1:
                add(west(x0 + P, y0), -1, 0, 0)
            if cy == d['rows'] - 1:
                add(south(x0, y0 + P), -1, 0, 0)
    # Pad to pad_to cells (a power of 2), so the free-cell centroid that rearing centres every coordinate on is
    # exact in binary: grid_rooms_v1 (386 cells) had twin rooms whose wall texels differed by rounding (3 of 448
    # door twins identical). The pad cells extend the 10 dead ends straight outward, beyond the bends, where no
    # room sees them; they belong to no room frame.
    ends = []
    for cy in range(d['rows']):
        ends.append(((-6, cy * P), (-1, 0)))                                              # west dead ends
        ends.append((((d['cols'] - 1) * P + 11, cy * P + 4), (1, 0)))                     # east dead ends
    for cx in range(d['cols']):
        ends.append(((cx * P, -6), (0, -1)))                                              # south dead ends
        ends.append(((cx * P + 4, (d['rows'] - 1) * P + 11), (0, 1)))                     # north dead ends
    need = d.get('pad_to', 0) - len(out)
    if need < 0:
        raise ValueError(f'{len(out)} cells exceed pad_to')
    for i, ((x, y), (dx, dy)) in enumerate(ends):
        k = need // len(ends) + (i < need % len(ends))
        add([(x + dx * j, y + dy * j) for j in range(1, k + 1)], -1, 0, 0)
    return out


def cells_of(d: dict) -> list:
    return line_cells(d) if d['layout'] == 'line' else sorted(grid_frame(d))


def room_frame(positions: np.ndarray, d: dict = DESIGN):
    """(room (n,), local (n,)): the room frame of each position, -1 outside every frame (line_room_frame or
    grid_frame)."""
    if d.get('layout', 'line') == 'line':
        return line_room_frame(positions, d)
    f = grid_frame(d)
    rl = np.array([f[(int(x), int(y))] for x, y in positions], np.int64)
    return rl[:, 0], rl[:, 1]


def line_room_frame(positions: np.ndarray, d: dict = DESIGN):
    """(room (n,) int, -1 for the corridor's gap columns; local (n,) int, the room-frame cell id y x rw + x - i x
    pitch, -1 where room is -1). Room i's frame is the columns [i x pitch, i x pitch + rw) at every height: the
    room, its stub and the corridor in front of it."""
    pitch, rw = d['room_width'] + d['room_gap'], d['room_width']
    x, y = positions[:, 0].astype(np.int64), positions[:, 1].astype(np.int64)
    lx = x - (x // pitch) * pitch
    room = np.where(lx < rw, x // pitch, -1)
    return room, np.where(room >= 0, y * rw + lx, -1)


def line_cells(d: dict = DESIGN) -> list:
    """The free cells of the line of rooms: room i is the rw x rh block at (i x pitch, cl + cw), its door stub the
    cw x cl block at (i x pitch + (rw - cw) / 2, cw), and the corridor the block of height cw from x = 0 to the
    last room's east wall. The same layout as room_array 'line' with no overhang (rearing working tree,
    uncommitted at 26d60d81, so it is written out here)."""
    pitch, rw, rh, cw, cl, n = (d['room_width'] + d['room_gap'], d['room_width'], d['room_height'],
                                d['corridor_width'], d['corridor_length'], d['n_rooms'])
    if (rw - cw) % 2:
        raise ValueError('room_width - corridor_width must be even to centre the doors')
    cells = set()
    for i in range(n):
        cells |= {(i * pitch + x, cl + cw + y) for x in range(rw) for y in range(rh)}
        cells |= {(i * pitch + (rw - cw) // 2 + x, cw + y) for x in range(cw) for y in range(cl)}
    cells |= {(x, y) for x in range((n - 1) * pitch + rw) for y in range(cw)}
    return sorted(cells)


def design_spec(seed: int = 0, d: dict = DESIGN):
    """The WorldSpec: the layout's cells (cells_of), our cards and surfaces."""
    from project6_rearing.lattice import get_lattice
    from project6_rearing.spec import NEUTRAL_SENSORY, PLAIN_SURFACES, WorldSpec

    lat = get_lattice('square', 8)
    base = dict(geometry=dict(lattice='square', n_headings=8, cells=[list(c) for c in cells_of(d)],
                              scale_family=False))
    k = d['card_width']

    def card(name, level, side, cells):
        return {'kind': 'cue_card', 'appearance': f'{name}_{level}', 'side': lat.directions.index(side),
                'cells': [list(c) for c in cells], 'bottom_cm': d['card_bottom_cm'], 'top_cm': d['card_top_cm'],
                'texture': {'kind': 'plain', 'level': int(level)}, 'contrast': 1.0}

    cards = []
    if d['layout'] == 'line':
        pitch, rw, rh, cw, cl = (d['room_width'] + d['room_gap'], d['room_width'], d['room_height'],
                                 d['corridor_width'], d['corridor_length'])
        for i in range(d['n_rooms']):
            stub = i * pitch + (rw - cw) // 2
            cards.append(card('approach', d['approach_level'][i], (0, 1), [(stub - k + j, cw - 1) for j in range(k)]))
            far = i * pitch + (rw - k) // 2
            cards.append(card('far', d['far_level'][i], (0, 1), [(far + j, cl + cw + rh - 1) for j in range(k)]))
    else:
        P, rw, rh = d['pitch'], d['room_width'], d['room_height']
        for cy in range(d['rows']):
            for cx in range(d['cols']):
                i, x0, y0 = cy * d['cols'] + cx, cx * P, cy * P
                cards.append(card('approach', d['approach_level'][i], (1, 0), [(x0 - 5, y0 + 2 + j) for j in range(k)]))
                cards.append(card('far', d['far_level'][i], (0, 1), [(x0 + (rw - k) // 2 + j, y0 + rh - 1)
                                                                      for j in range(k)]))
    p = d['pattern']

    def pattern(index):
        level = p['levels'][0] + index * (p['levels'][1] - p['levels'][0]) / (p['n'] - 1)
        return dict(kind='pattern', index=index, level=level, **p)

    surfaces = {'floor': pattern(d['floor_pattern']), 'wall': pattern(d['wall_pattern']), 'distant': dict(d['distant']),
                'sky': dict(PLAIN_SURFACES['sky'])}
    return WorldSpec(generator='p7_card_rooms', seed=seed, params=json.loads(json.dumps(d)),
                     geometry=base['geometry'], landmarks=tuple(cards), surfaces=surfaces,
                     sensory=dict(NEUTRAL_SENSORY))


def twin_check(table: np.ndarray, positions: np.ndarray, nh: int, d: dict = DESIGN) -> dict:
    """Per target: twin pose pairs, the number with identical rows, the median and max row distance."""
    room, local = room_frame(positions, d)
    out = {}
    for name, (a, b) in d['targets'].items():
        ia = {int(l): i for i, (r, l) in enumerate(zip(room, local)) if r == a}
        ib = {int(l): i for i, (r, l) in enumerate(zip(room, local)) if r == b}
        if set(ia) != set(ib):
            raise ValueError(f'{name}: the two rooms have different cell sets')
        pa = np.array([ia[l] * nh + h for l in sorted(ia) for h in range(nh)])
        pb = np.array([ib[l] * nh + h for l in sorted(ia) for h in range(nh)])
        dist = np.linalg.norm(table[pa].astype(np.float64) - table[pb].astype(np.float64), axis=1)
        out[name] = dict(n_pairs=int(len(pa)), n_identical=int((dist == 0).sum()), median_distance=float(np.median(dist)),
                         max_distance=float(dist.max()))
    return out


def reference_posteriors(O, model, sigma: float, sigma_u: float, states, actions, eps, xi) -> np.ndarray:
    """rearing observer.beliefs on the reference paths: pose marginals (n, n_views, n_poses)."""
    moves = O._moves(model)
    p = states // 4
    y = model.codes[p[:, :REF_VIEWS]] + sigma * eps
    u = model.motion[p[:, :REF_VIEWS - 1], actions[:, :REF_VIEWS - 1]] + sigma_u * xi
    out = np.empty((len(states), REF_VIEWS, model.n_poses))
    for t, belief in O.beliefs(model, moves, y, p[:, :REF_VIEWS], u, sigma, sigma_u, REF_VIEWS):
        out[:, t] = O._pose_marginal(belief).T
    return out


def export(out: Path, name: str, rearing_root: Path, rearing_commit: str, d: dict = DESIGN) -> dict:
    from project6_rearing import observer as O
    from project6_rearing.compile import compile_world, symmetry_group
    from project6_rearing.config import RearingConfig
    from project6_rearing.encode import encode_ring, input_table, make_encoder, make_encoder_card
    from project6_rearing.manifest import package_tree_sha256
    from project6_rearing.policy import STEP_LENGTH, policy_table, stationary
    from project6_rearing.render import contact_sheet, render_world

    npz, man = out / f'{name}.npz', out / f'{name}.json'
    for f in (npz, man):
        if f.exists():
            raise FileExistsError(f'{f} exists; an export is never overwritten')
    out.mkdir(parents=True, exist_ok=True)
    clock = {}
    cfg = RearingConfig()
    spec = design_spec(d=d)
    world = compile_world(spec, max_positions=cfg.world.max_positions)
    nh = world.lattice.n_headings
    group = symmetry_group(world, with_landmarks=True)

    t0 = time.time()
    rendered = render_world(world, cfg)
    clock['render_s'] = time.time() - t0
    enc = make_encoder(cfg)
    t0 = time.time()
    rings = np.stack([encode_ring(enc, rendered.panorama[i]) for i in range(world.n_positions)])
    table = np.asarray(input_table(enc, rings, nh))
    clock['encode_s'] = time.time() - t0
    room, local = room_frame(world.positions, d)
    sheet_poses = []                       # a contact sheet: each target's two rooms seen from the same pose
    for a, b in d['targets'].values():
        cell = int(np.median(local[room == a]))          # a cell of the room frame
        sheet_poses += [int(np.flatnonzero((room == r) & (local == cell))[0]) for r in (a, b)]
    contact_sheet(np.asarray(rendered.panorama[sheet_poses]), out / f'{name}_contact.png')
    render_sha, n_pos = rendered.sha256(), world.n_positions
    del rendered, rings

    t0 = time.time()
    card = make_encoder_card(cfg)
    clock['encoder_card_s'] = time.time() - t0
    t0 = time.time()
    pol = policy_table(world, cfg.policy)
    stat = stationary(world, pol)
    clock['policy_s'] = time.time() - t0

    model = O.make_model(world, table, card.mean, pol, stat['states'])
    rng = np.random.default_rng([REF_SEED, 1])
    states, actions = O.sample_trajectories(model, REF_PATHS, REF_VIEWS, REF_SEED)
    eps = rng.standard_normal((REF_PATHS, REF_VIEWS, table.shape[1]))
    xi = rng.standard_normal((REF_PATHS, REF_VIEWS - 1, 2))
    sigma_u = cfg.motion.self_motion_sd
    t0 = time.time()
    ref = {f'ref_post_d{dp:g}': reference_posteriors(O, model, card.step_distance / dp, sigma_u, states, actions, eps, xi)
           for dp in REF_DPRIME}
    clock['reference_s'] = time.time() - t0

    arrays = dict(positions=world.positions.astype(np.int32), T=world.T.astype(np.int32), disp=world.disp.astype(np.uint8),
                  turn=world.turn.astype(np.int8), step_length=np.asarray(STEP_LENGTH, np.float64),
                  table=table.astype(np.float32), card_mean=np.asarray(card.mean, np.float64),
                  policy=np.asarray(pol, np.float64), mu_states=np.asarray(stat['states'], np.float64),
                  room=room.astype(np.int16), local=local.astype(np.int16),
                  ref_states=states.astype(np.int64), ref_actions=actions.astype(np.int64), ref_eps=eps, ref_xi=xi, **ref)
    with open(npz, 'xb') as f:
        np.savez_compressed(f, **arrays)

    src = Path(rearing_root) / 'project6_rearing'
    files = {p.relative_to(rearing_root).as_posix(): sha256_file(p) for p in sorted(src.rglob('*.py'))
             if '__pycache__' not in p.parts}
    ref_root = Path(rearing_root) / 'third_party' / 'symmetry_cognitive_maps'
    ref_files = {p.relative_to(ref_root).as_posix(): sha256_file(p) for p in sorted(ref_root.rglob('*.py'))}
    versions = {}
    for m in ('numpy', 'scipy', 'skimage', 'powerbox', 'dacite', 'rfc8785', 'minigrid', 'gymnasium', 'yaml'):
        try:
            versions[m] = __import__(m).__version__
        except Exception as e:          # recorded, not hidden
            versions[m] = f'unavailable: {e}'
    manifest = dict(
        format=FORMAT, name=name, design=d,
        rearing=dict(commit=rearing_commit, root=str(rearing_root), files_sha256=files,
                     package_tree_sha256=package_tree_sha256(src),
                     reference_commit='d89dfd732d612dd8648052eda5189d511e1e2a75', reference_files_sha256=ref_files,
                     config=asdict(cfg)),
        python=platform.python_version(), versions=versions,
        spec=spec.to_dict(), hashes=dict(spec=spec.sha256(), world=world.sha256(), render=render_sha,
                                         encoder_card=card.sha256()),
        rotation_group_with_landmarks=list(group.angles),
        sizes=dict(n_positions=int(n_pos), n_headings=int(nh), n_poses=int(world.n_poses), dim=int(table.shape[1])),
        encoder=dict(dim=int(enc.dim), radius=int(enc.radius), width=int(enc.width), code_shape=list(enc.code_shape)),
        noise=dict(step_distance=float(card.step_distance), s_ref=float(card.s_ref), self_motion_sd=float(sigma_u),
                   reference_dprime=list(REF_DPRIME),
                   note=("step_distance / d' is the ideal observer's view noise only (the reproduction reference at "
                         "reference_dprime). The trainer world uses noise-free views (world.make_rich, dprime None), "
                         "as rearing's trainer does.")),
        policy=dict(config=asdict(cfg.policy), stationary_iterations=int(stat['iterations']),
                    stationary_step=float(stat['step']), unreachable_poses=int((~stat['reachable']).sum())),
        reference=dict(seed=REF_SEED, paths=REF_PATHS, views=REF_VIEWS,
                       note='rearing observer.beliefs pose marginals; eps (paths, views, dim), xi (paths, views-1, 2)'),
        twins=twin_check(table, world.positions, nh, d),
        table_range=[float(table.min()), float(table.max())],
        arrays={k: sha256_array(v) for k, v in arrays.items()},
        npz_sha256=sha256_file(npz), contact_sheet=dict(file=f'{name}_contact.png', poses_by_position=sheet_poses),
        clock_s=clock, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        argv=sys.argv)
    with open(man, 'x') as f:
        json.dump(manifest, f, indent=1, sort_keys=True, default=float)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--name', default='card_rooms_v1')
    ap.add_argument('--rearing-root', type=Path, required=True)
    ap.add_argument('--rearing-commit', required=True)
    ap.add_argument('--design', choices=sorted(DESIGNS), default='line')
    a = ap.parse_args(argv)
    sys.path.insert(0, str(a.rearing_root))
    m = export(a.out, a.name, a.rearing_root, a.rearing_commit, DESIGNS[a.design])
    print(json.dumps(dict(sizes=m['sizes'], twins=m['twins'], clock_s=m['clock_s'], peak_rss_mb=m['peak_rss_mb'],
                          rotation_group=m['rotation_group_with_landmarks'], npz_sha256=m['npz_sha256']), indent=1))


if __name__ == '__main__':
    main()
