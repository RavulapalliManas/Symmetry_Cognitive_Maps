"""The rooms_contrast cue design (layouts `cue_cells`, `contrast_b`) and the payoff horizon of
the delays (oracle `payoff_k`).

1. Every world of the first oracle table keeps its spec_hash
   (project7_retention/reports/data/pomdp_quantities_dev.csv), with the new parameters omitted
   or at their defaults.
2. More cue cells and the junction-B mark keep the views inside the rooms identical.
3. payoff_k = 1 (the default) gives the delays of the original rule; payoff_k = 5 gives the
   room of the translated rooms payoff onsets, which it has none of at k = 1. The room has no
   lag event of its own; with the lag of `side` its delays are finite.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from project5_symmetry.environments.arena import PAPER_ACTION_PROBS
from project7_retention.analysis import pomdp_quantities as pq
from project7_retention.policies import RandomWalk
from project7_retention.pomdp import layouts, oracle

TABLE = Path(__file__).resolve().parents[2] / 'project7_retention/reports/data/pomdp_quantities_dev.csv'
# tag in TABLE -> make(**params); the ridged worlds come from terrain.py, which is unchanged
TAGGED = {
    'rooms_translation': dict(family='rooms', mode='translation', side=6),
    'rooms_rotation': dict(family='rooms', mode='rotation', side=6),
    **{f'rooms_contrast_{c}': dict(family='rooms_contrast', side=6, contrast=c)
       for c in (0, 5, 10, 20, 40, 80)},
    'arena_s4_full': dict(family='arena', symmetry='s4', hd='full'),
    'mirror_hd_full': dict(family='mirror', hd='full'),
    'mirror_hd_const': dict(family='mirror', hd='const'),
    'rectangle_hd_full': dict(family='rectangle', hd='full'),
    'rectangle_hd_const': dict(family='rectangle', hd='const'),
}


def stored_hashes() -> dict:
    with open(TABLE) as f:
        return {r['tag']: r['spec_hash'] for r in csv.DictReader(f)}


@pytest.mark.parametrize('tag', sorted(TAGGED))
def test_existing_worlds_keep_their_spec_hash(tag):
    want = stored_hashes()[tag]
    w = layouts.make(**TAGGED[tag])
    assert w.spec_hash() == want
    optional = layouts.optional(TAGGED[tag]['family'])        # every parameter added after the table
    assert not set(optional) & set(w.params)
    same = layouts.make(**TAGGED[tag], **optional)            # each one given at its default
    assert same.spec_hash() == want and same.params == w.params
    if TAGGED[tag]['family'] == 'rooms_contrast':
        assert {'cue_cells', 'contrast_b', 'stub', 'link', 'payoff_cells', 'hd_sigma'} <= set(optional)
        assert w.name == f'rooms_contrast(side=6, contrast={TAGGED[tag]["contrast"]})'


def views(w):
    return np.rint(w.channels['vision'].mean() * 255).astype(int)


@pytest.mark.parametrize('side', (3, 6))
@pytest.mark.parametrize('cue_cells, contrast_b', ((2, 0), (8, 0), (8, 34)))
def test_cue_cells_keep_the_rooms_aliased(side, cue_cells, contrast_b):
    plain = layouts.make('rooms_contrast', side=side)
    one = layouts.make('rooms_contrast', side=side, contrast=144)
    w = layouts.make('rooms_contrast', side=side, contrast=144, cue_cells=cue_cells,
                     contrast_b=contrast_b)
    assert w.params['cue_cells'] == cue_cells and layouts.make(**w.params).spec_hash() == w.spec_hash()
    assert w.spec_hash() != one.spec_hash()
    assert np.array_equal(w.pose, plain.pose) and np.array_equal(w.deterministic_next(),
                                                                plain.deterministic_next())
    assert w.channels['vision'].depends_on == ('pose', 'side')       # the room views stay equal
    room = w.latents['room']
    assert not layouts.varies(w.channels['vision'].mean(), room.base)
    v, v0, v1 = views(w), views(plain), views(one)
    changed = (v != v0).any((1, 2, 3)) if v.ndim == 4 else (v != v0).any(1)
    assert (room.label[changed] == 2).all()                          # no room state sees a mark
    assert changed.sum() > ((v1 != v0).any((1, 2, 3)) if v.ndim == 4 else (v1 != v0).any(1)).sum()
    assert set(np.unique(v[v != v0])) <= {255, 77}                   # plain floor 111 + 144, - 34
    assert (77 in v[v != v0]) == bool(contrast_b)


def first_sightings(w, plain, start):
    """The states that show a mark and are one action from a state that shows none and is
    reached from `start` through states that show none: where an agent that leaves `start` first
    sees a mark."""
    marked = (views(w) != views(plain)).any(1)
    nxt = w.deterministic_next()
    reached = start & ~marked
    while True:
        step = np.zeros(w.N, bool)
        step[nxt[:, reached].ravel()] = True
        grown = reached | (step & ~marked)
        if (grown == reached).all():
            return np.flatnonzero(step & marked)
        reached = grown


@pytest.mark.parametrize('geometry', ({}, layouts.CORRECTED), ids=('stub7', 'corrected'))
@pytest.mark.parametrize('n', (1, 2, 4, 8))
def test_payoff_cells_keep_the_rooms_aliased_and_the_first_sighting(geometry, n):
    kw = dict(side=6, **geometry)
    plain = layouts.make('rooms_contrast', **kw)
    w = layouts.make('rooms_contrast', contrast=80, payoff_cells=n, **kw)
    assert w.params['payoff_cells'] == n and 'cue_cells' not in w.params
    assert layouts.make(**w.params).spec_hash() == w.spec_hash()
    assert np.array_equal(w.pose, plain.pose) and np.array_equal(w.deterministic_next(),
                                                                plain.deterministic_next())
    assert w.channels['vision'].depends_on == ('pose', 'side')       # the room views stay equal
    room = w.latents['room']
    assert not layouts.varies(w.channels['vision'].mean(), room.base)
    v, v0 = views(w), views(plain)
    changed = (v != v0).any(1)
    assert changed.any() and (room.label[changed] == 2).all()        # no room state sees a mark
    assert set(np.unique((v - v0)[v != v0])) == {80}
    # the marked cells are the first n of PAYOFF_ORDER: a state on one of them sees one mark fewer
    geo = layouts.contrast_geometry(6, **geometry)
    (r, c), cell = geo['junction_a'], [(int(y), int(x)) for x, y, _ in w.pose]
    marks = [(r + dr, c + dc) for dr, dc in layouts.PAYOFF_ORDER[:n]]
    assert marks[0] == (r, c - 1) and (n < 2 or marks[1] == (r, c))
    full = layouts.make('rooms_contrast', contrast=80, payoff_cells=8, **kw)
    more = ((views(full) != v0).reshape(w.N, -1, 3).any(2).sum(1)
            - (v != v0).reshape(w.N, -1, 3).any(2).sum(1))           # marks in view, 8 cells against n
    assert (more >= 0).all() and ((more > 0).any() == (n < 8))
    # an agent that leaves room A first sees a mark from the door cell, facing the arm, and that
    # view is the same for every n: the arm cell next to the junction, 6 cells ahead
    door = [i for i, x in enumerate(cell) if x == geo['door_a'] and w.pose[i, 2] == 0]
    assert first_sightings(w, plain, room.label == 0).tolist() == door
    assert np.array_equal(v[door], views(layouts.make('rooms_contrast', contrast=80, payoff_cells=1, **kw))[door])
    assert np.flatnonzero((v[door[0]] != v0[door[0]]).reshape(7, 7, 3).any(2).ravel()).tolist() == [3]
    # the junction mark of cue_cells = 1 is first seen one cell later, from the arm
    one = layouts.make('rooms_contrast', contrast=80, **kw)
    late = first_sightings(one, plain, room.label == 0)
    assert [cell[i] for i in late] == [(geo['door_a'][0], geo['door_a'][1] + 1)]
    if n in (2, 8):                                                  # the same cells as cue_cells = n
        same = layouts.make('rooms_contrast', contrast=80, cue_cells=n, **kw)
        assert np.array_equal(views(same), v) and same.spec_hash() != w.spec_hash()


@pytest.mark.parametrize('geometry, first', (({}, 2), (dict(stub=9), 4), (dict(stub=17), 7), (layouts.CORRECTED, None)),
                         ids=('stub7', 'stub9', 'stub17', 'corrected'))
def test_side_value_with_no_mark_starts_at_the_structural_horizon(geometry, first):
    """Contrast 0, side 6, 60 random-walk paths of 200 steps, seed 0. The k-step value of `side`
    is 0 (no entry above 1e-20) for k < min(stub - 5, link - 6) and above 0 from there on: the
    stubs and the link, not a mark, give `side` its value at contrast 0. CORRECTED has none
    through k = 16."""
    ks = tuple(range(1, 17))
    w = layouts.make('rooms_contrast', side=6, **geometry)
    st, ac = w.sample_paths(RandomWalk(), 60, 200, seed=0)
    value = oracle.run(w, PAPER_ACTION_PROBS[:4], st, w.observe(st, ac, seed=0), latents=['side'],
                       ks=ks)['side']['value']
    nonzero = [k for k in ks if value[k].max() > 1e-20]
    print(f'{w.name}: largest value per k: {[float(f"{value[k].max():.3g}") for k in ks]}, n = {value[1].size} steps')
    assert nonzero == (list(range(first, 17)) if first else [])


def test_bad_payoff_parameters_are_rejected():
    for bad in (dict(payoff_cells=-1), dict(payoff_cells=9), dict(payoff_cells=1.5),
                dict(payoff_cells=2, cue_cells=2), dict(payoff_cells=8, stub=2), dict(cue_cells=3, stub=0)):
        with pytest.raises(ValueError):
            layouts.make('rooms_contrast', contrast=20, **bad)
    with pytest.raises(TypeError):
        layouts.make('rooms', payoff_cells=2)
    assert 'payoff_cells' not in layouts.make('rooms_contrast', contrast=20, payoff_cells=0).params


def test_bad_cue_parameters_are_rejected():
    for bad in (dict(cue_cells=0), dict(cue_cells=9), dict(cue_cells=1.5), dict(contrast_b=-1),
                dict(contrast_b=35)):
        with pytest.raises(ValueError):
            layouts.make('rooms_contrast', contrast=20, **bad)
    with pytest.raises(TypeError):
        layouts.make('rooms', cue_cells=2)


# ---------------------------------------------------------------- payoff horizon of the delays
def old_delays(result, name, which='discriminating'):
    """oracle.delays before payoff_k existed, verbatim."""
    r = result[name]
    pay = r['next_payoff'] == np.arange(r['next_payoff'].shape[1])
    onset = pay.copy()
    onset[:, 1:] &= ~pay[:, :-1]
    lag = r[f'lag_{which}'][onset]
    return dict(delays=lag[lag >= 0], n_onsets=int(onset.sum()),
                n_no_information=int((lag < 0).sum()))


@pytest.fixture(scope='module')
def translation_rooms():
    w = layouts.make('rooms', mode='translation', side=6)
    st, ac = w.sample_paths(RandomWalk(), 60, 200, seed=0)
    return w, oracle.run(w, PAPER_ACTION_PROBS[:4], st, w.observe(st, ac, seed=0), ks=(1, 5, 20))


def test_default_delays_equal_the_original_rule(translation_rooms):
    w, res = translation_rooms
    for name in res:
        for which in ('discriminating', 'moved'):
            old, new = old_delays(res, name, which), oracle.delays(res, name, which)
            assert np.array_equal(old['delays'], new['delays'])
            assert (old['n_onsets'], old['n_no_information']) == (new['n_onsets'], new['n_no_information'])
            # value[1] > eps defines the same onsets as next_payoff
            assert oracle.delays(res, name, which, payoff_k=1)['n_onsets'] == new['n_onsets']
    assert oracle.summary(w, res, 'side')['delay'] == oracle.summary(w, res, 'side', payoff_k=1)['delay']


def test_payoff_k5_gives_the_room_a_delay(translation_rooms):
    _, res = translation_rooms
    assert oracle.delays(res, 'room')['n_onsets'] == 0                 # no 1-step payoff
    assert (res['room']['lag_discriminating'] == -1).all() and (res['room']['lag_moved'] == -1).all()
    for which in ('discriminating', 'moved'):
        own = oracle.delays(res, 'room', which, payoff_k=5)
        assert own['n_onsets'] > 0 and own['n_no_information'] == own['n_onsets']
        d = oracle.delays(res, 'room', which, payoff_k=5, lag_from='side')
        assert d['n_onsets'] == own['n_onsets'] == len(d['delays']) + d['n_no_information']
        assert len(d['delays']) > 0 and (d['delays'] >= 0).all()
        print(f'room, lag_{which}, payoff_k=5: median {np.median(d["delays"])}, 90th percentile '
              f'{np.percentile(d["delays"], 90)}, n = {len(d["delays"])} of {d["n_onsets"]} onsets')


def test_script_payoff_k_adds_columns_and_keeps_the_rest(tmp_path):
    args = ['--factory', 'project7_retention.pomdp.layouts:make', '--param', 'family=rooms_contrast',
            '--param', 'contrast=144', '--param', 'cue_cells=8', '--n', '20', '--T', '60', '--out',
            str(tmp_path)]
    pq.main(args + ['--tag', 'plain'])
    pq.main(args + ['--tag', 'k5', '--payoff-k', '5', '--lag-from', 'room=side'])
    for bad in (['--payoff-k', '3'], ['--lag-from', 'room=side'], ['--payoff-k', '5', '--lag-from', 'room=x']):
        with pytest.raises(ValueError):
            pq.main(args + ['--tag', 'bad', *bad])
    assert not list(tmp_path.glob('bad*'))
    rows = {}
    for tag in ('plain', 'k5'):
        with open(tmp_path / f'{tag}.csv') as f:
            rows[tag] = list(csv.DictReader(f))
    extra = set(rows['k5'][0]) - set(rows['plain'][0])
    assert extra and all(k.startswith('delay_payoff_k5_') for k in extra)
    assert 'delay_payoff_k5_discriminating_p90' in extra
    for a, b in zip(rows['plain'], rows['k5']):
        assert {k: v for k, v in a.items() if k != 'tag'} == {k: b[k] for k in a if k != 'tag'}
    room = next(r for r in rows['k5'] if r['latent'] == 'room')
    assert room['delay_discriminating_n'] == '0' and int(room['delay_payoff_k5_discriminating_n_onsets']) >= 0
