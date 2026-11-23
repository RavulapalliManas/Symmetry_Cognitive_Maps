"""Y3 cue variants for the cardinality and informativeness interventions (parent decision, 22 Nov 2026;
docs/what_a_predictive_map_keeps.md section 9, interventions 9 and 10). A new module: layouts.py, senses.py and the hashes
of the worlds and bridge the cohort uses stay unchanged.

Base: the Y3 arena (layouts.make('arena', symmetry='s4', ...)) of y3_wall_n1_r1 or y3_odour_n1_r1, with the same
geometry, policy, heading signal and cue knobs (wall: confusion, rate, target; odour: p_sniff, confusion, trace, target).
Only what the cue emits at its contact states changes. The cue's orbit under the quarter turn g is the same in every
variant, so the states where an observation can tell twins apart are the same:
  wall   seg_0 = the west-wall segment of layouts.wall_rough ('segment'), seg_k = g^k seg_0; a state is a contact with
         seg_k when a wall cell ahead, left or right of it lies in seg_k (no state touches two segments; tested)
  odour  patch_0 = the PATCH x PATCH corner of layouts.pattern_classes ('patch'), patch_k = g^k patch_0
Variants (symbols at a contact with seg_k / a stay in patch_k):
  original  wall: rough on seg_0, plain on seg_1..3 (layouts.sampled_binary); odour: odour 0 on patch_0 only.
            Rebuilds the Y3 world exactly (spec_hash; tested).
  C         cardinality: the cue is identical within each pair of opposite copies: wall rough on seg_0 and seg_2;
            odour 0 on patch_0 and patch_2. Twin states g^k s and g^(k+2) s then never differ in any channel, so the
            quarter-turn latent is coarsened to its parity: latent `quarter_parity` (values even, odd; label =
            quarter_turn label mod 2; base = the pairs of labels {0, 1} and {2, 3} within each quarter-turn orbit, as
            model.Latent needs one state per value in a class), the registered latent of the variant.
  I         informativeness: a 4-symbol cue. wall: symbols (plain, seg_0, seg_1, seg_2, seg_3, none); a contact with
            seg_k reads seg_k with probability rate (1 - confusion) and each other non-none symbol with probability
            rate confusion / 4; a contact with another wall reads plain with probability rate (1 - confusion) and each
            seg symbol with rate confusion / 4; 'none' otherwise, as sampled_binary. odour: patch_k carries odour k
            (senses.with_odour with 4 odour ids; a sniff reports the held odour with 1 - confusion, each other with
            confusion / 3). One event can reveal the copy, so about 2 bits. The registered latent stays quarter_turn.
    make_y3_variant(variant, **arena_params) -> World       (arena_params as a Y3.json entry's params, without family)
params: {'family': 'y3_variant', 'variant': V, **filled arena params} (variant original: the Y3 world's own params).
A training tree rebuilds it from a document with one dispatch line in its copy of bridge.world_from_entry
(family 'y3_variant' -> make_y3_variant); the repository's bridge.py is not changed.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from project7_retention import scenes
from project7_retention.pomdp import layouts as L
from project7_retention.pomdp import senses
from project7_retention.pomdp.channels import CategoricalChannel
from project7_retention.pomdp.model import Latent, World

FAMILY = 'y3_variant'
VARIANTS = ('original', 'C', 'I')
N_SIDE = L.ARENA_SIDE
WALL_KEYS = ('wall_pattern', 'wall_confusion', 'wall_rate', 'wall_target')
ODOUR_KEYS = ('odour_pattern', 'odour_confusion', 'odour_p_sniff', 'odour_trace', 'odour_target')


def g(cell):
    """The quarter turn on (col, row) cells of the 18 x 18 arena (and its walls): (c, r) -> (r, 19 - c)."""
    c, r = cell
    return (r, N_SIDE + 1 - c)


def copies(cells):
    out = [set(cells)]
    for _ in range(3):
        out.append({g(x) for x in out[-1]})
    return out


def wall_segments():
    return copies({(0, r) for r in range(1, N_SIDE // 2 + 1)})


def odour_patches():
    return copies({(c, r) for c in range(1, L.PATCH + 1) for r in range(1, L.PATCH + 1)})


def segment_contacts(world: World):
    """(N,) bool wall contact and (N,) int: the index k of the segment seg_k the state touches, -1 for none."""
    seg = wall_segments()
    free = {(int(c), int(r)) for c, r in world.pose[:, :2]}
    contact, k = np.zeros(world.N, bool), np.full(world.N, -1, np.int64)
    for i, (c, r, h) in enumerate(world.pose.tolist()):
        for d in (senses.STEP[h], senses.STEP[(h - 1) % 4], senses.STEP[(h + 1) % 4]):
            cell = (c + d[0], r + d[1])
            if cell in free:
                continue
            contact[i] = True
            for j, s in enumerate(seg):
                if cell in s:
                    if k[i] not in (-1, j):
                        raise ValueError('a state touches two segments')
                    k[i] = j
    return contact, k


def wall_channel(world, variant, confusion, rate, predicted, twins):
    contact, k = segment_contacts(world)
    if variant in ('original', 'C'):
        rough = (k == 0) if variant == 'original' else np.isin(k, (0, 2))
        return L.sampled_binary('wall', (contact, rough), confusion, rate, predicted, twins)
    true = np.where(k >= 0, k + 1, 0)                     # 0 plain, 1..4 seg_0..seg_3, 5 none
    P = np.zeros((world.N, 6))
    P[:, 5] = 1.0 - rate * contact
    for s in range(5):
        hit = contact & (true == s)
        P[hit, s] += rate * (1.0 - confusion)
        for o in range(5):
            if o != s:
                P[hit, o] += rate * confusion / 4
    return CategoricalChannel('wall', P, depends_on=('pose', *twins), predicted=predicted)


def odour_marks(variant):
    patches = odour_patches()
    if variant == 'original':
        return {x: 0 for x in patches[0]}
    if variant == 'C':
        return {x: 0 for x in patches[0] | patches[2]}
    return {x: j for j, p in enumerate(patches) for x in p}


def parity_latent(world: World) -> Latent:
    qt = world.latents['quarter_turn']
    lab = np.asarray(qt.label)
    return Latent('quarter_parity', ('even', 'odd'), lab % 2, np.asarray(qt.base) * 2 + (lab >= 2), qt.dynamics,
                  'quarter_turn label mod 2; base pairs labels {0, 1} and {2, 3} of each quarter-turn orbit (in variant '
                  'C the copies g^k s and g^(k+2) s never differ in any channel, so either pairing is equivalent)')


def make_y3_variant(variant: str, **params) -> World:
    if variant not in VARIANTS:
        raise ValueError(f'variant must be one of {VARIANTS}, got {variant!r}')
    p = L._fill('arena', dict(params, symmetry='s4'))
    L._check_senses('arena', p)
    wall, odour = bool(p.get('wall_pattern')), bool(p.get('odour_pattern'))
    if wall == odour or (wall and p['wall_pattern'] != 'segment') or (odour and p['odour_pattern'] != 'patch') \
            or any(p.get(f'{s}_pattern') for s in ('touch', 'floor', 'tint')):
        raise ValueError("exactly one cue: wall_pattern 'segment' or odour_pattern 'patch'")
    base = {k: v for k, v in p.items() if k not in WALL_KEYS + ODOUR_KEYS}
    w = L.make('arena', **{k: v for k, v in base.items()})
    sym = [k for k in w.latents if k not in ('position', 'heading')]
    if wall:
        probe = wall_channel(w, variant, p.get('wall_confusion', 0.0), p.get('wall_rate', 1.0), False, ())
        twins = tuple(k for k in sym if L.varies(probe.P, w.latents[k].base))
        ch = wall_channel(w, variant, p.get('wall_confusion', 0.0), p.get('wall_rate', 1.0),
                          bool(p.get('wall_target', False)), twins)
        w = replace(w, channels={**w.channels, 'wall': ch})
    else:
        w = senses.with_odour(w, odour_marks(variant), p.get('odour_p_sniff', 0.3), p.get('odour_confusion', 0.0),
                              p.get('odour_trace', 5), predicted=bool(p.get('odour_target', False)))
    w = scenes.finish(w, 'arena', p)
    if variant == 'original':
        return replace(w, params={'family': 'arena', **p})
    if variant == 'C':
        w = replace(w, latents={**w.latents, 'quarter_parity': parity_latent(w)})
    return replace(w, params={'family': FAMILY, 'variant': variant, **p},
                   name=f'{FAMILY}({variant}, {"wall" if wall else "odour"})')
