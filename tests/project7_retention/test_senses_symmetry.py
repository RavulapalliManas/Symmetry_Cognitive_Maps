"""Known-answer tests for the multi-sense options (S1, S2, Y3; added 2026-11-20).

  S1  the matched routes (pomdp/matched.py): with the route's channel switched off, the exit bound on
      `side` is chance (0.5).
  S2  the cue through touch and odour (pomdp/lagged.py, make_lagged(cue_sense=...)): the payoff comes
      L steps after the last step that can carry the cue; with the cue channel switched off the bound
      at the prediction step is chance (0.5).
  Y3  the arena sense options (pomdp/layouts.py, SENSE_OPTIONAL): a symmetric sense aliases the twins
      (quarter_turn bound 0.25), a breaking sense lifts the bound, and switching it off returns the bound
      to chance; a C2 pattern keeps the half turn; an input-only breaking sense carries no predictive value.
  Hashes: every world built before these options keeps its stored spec hash.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from project7_retention.policies import RandomWalk
from project7_retention.pomdp import lagged, layouts, matched, oracle, senses
from project7_retention.pomdp.calibrate import WALK, exit_bound
from project7_retention.training import bridge

PRED = Path(__file__).resolve().parents[2] / 'project7_retention' / 'predictions'
S4 = dict(family='arena', symmetry='s4', hd='const')


def _stored(file, tag):
    return json.loads((PRED / file).read_text())['entries'][tag]['document']


def _bounds(world, latents, n=12, T=80, seed=0, drop=()):
    states, actions = world.sample_paths(RandomWalk(), n, T, seed)
    obs = {k: v for k, v in world.observe(states, actions, seed).items() if k not in drop}
    return oracle.run(world, WALK, states, obs, latents=list(latents), ks=(1,)), states


# ---------------------------------------------------------------- hashes of earlier worlds
@pytest.mark.parametrize('file,tag', [('L4.json', 'arena_s4_hd_const'), ('L4.json', 'arena_s4_hd_harmonic1'),
                                      ('L4.json', 'l4_cue_lag_refractory_L8'),
                                      ('matched_information.json', 'matched_texture'),
                                      ('matched_information.json', 'matched_odour')])
def test_earlier_worlds_keep_their_hash(file, tag):
    doc = _stored(file, tag)
    assert bridge.world_from_entry(doc).spec_hash() == doc['spec_hash']


# ---------------------------------------------------------------- Y3: the arena patterns
def test_quadrant_turns_with_the_quarter_turn():
    w = layouts.make(**S4)
    cells = w.pose[::4, :2]
    q = layouts.quadrant(cells)
    rot = np.stack([cells[:, 1], 19 - cells[:, 0]], 1)
    assert np.array_equal(layouts.quadrant(rot), (q + 1) % 4)
    assert np.bincount(q).tolist() == [81, 81, 81, 81]
    c4 = layouts.pattern_classes('C4', cells) >= 0
    marked = {tuple(x) for x in cells[c4].tolist()}
    assert len(marked) == 36 and {(r, 19 - c) for c, r in marked} == marked
    assert (layouts.pattern_classes('patch', cells) >= 0).sum() == 9


def test_symmetric_senses_alias_the_twins():
    w = layouts.make(**S4, touch_pattern='C4', touch_sigma=1 / 6, odour_pattern='C4', odour_confusion=0.1)
    assert 'quarter_turn' not in w.channels['touch'].depends_on
    for name in ('touch', 'odour'):
        assert not layouts.informative_states(w, 'quarter_turn')[name].any()
    r, _ = _bounds(w, ['quarter_turn', 'half_turn'])
    assert np.abs(r['quarter_turn']['bound'] - 0.25).max() < 1e-9
    assert np.abs(r['half_turn']['bound'] - 0.5).max() < 1e-9


@pytest.mark.parametrize('opts,channel', [(dict(touch_pattern='C1', touch_sigma=0.0), 'touch'),
                                          (dict(odour_pattern='C1', odour_confusion=0.0, odour_p_sniff=1.0), 'odour'),
                                          (dict(tint_pattern='C1', tint_amount=0.5), 'vision')])
def test_breaking_sense_lifts_the_bound_and_its_removal_returns_chance(opts, channel):
    w = layouts.make(**S4, **opts)
    r, _ = _bounds(w, ['quarter_turn'])
    assert r['quarter_turn']['bound'][:, 1:].min() > 1 - 1e-9          # every cell informs, noise free
    r0, _ = _bounds(w, ['quarter_turn'], drop=(channel,))
    assert np.abs(r0['quarter_turn']['bound'] - 0.25).max() < 1e-9


def test_c2_pattern_keeps_the_half_turn():
    w = layouts.make(**S4, touch_pattern='C2', touch_sigma=0.0)
    r, _ = _bounds(w, ['quarter_turn', 'half_turn'])
    assert np.abs(r['half_turn']['bound'] - 0.5).max() < 1e-9
    assert np.abs(r['quarter_turn']['bound'][:, 1:] - 0.5).max() < 1e-9


def test_patch_informs_only_on_the_patch():
    w = layouts.make(**S4, touch_pattern='patch', touch_sigma=0.0)
    inf = layouts.informative_states(w, 'quarter_turn')['touch']
    cells = layouts.pattern_classes('C4', w.pose[:, :2]) >= 0
    assert inf.sum() > 0 and not inf[~cells].any()               # the patch and its three twins only


def test_input_only_break_has_no_value_and_a_target_has_value():
    vals = {}
    for target in (False, True):
        w = layouts.make(**S4, touch_pattern='C1', touch_sigma=1 / 6, touch_target=target)
        states, actions = w.sample_paths(RandomWalk(), 8, 60, 0)
        obs = w.observe(states, actions, 0)
        vals[target] = oracle.run(w, WALK, states, obs, latents=['quarter_turn'], ks=(1, 5))['quarter_turn']['value'][5]
    assert vals[False].max() < 1e-20
    assert vals[True].mean() > 1e-6


def test_arena_sense_worlds_rebuild_and_fit_the_trainer():
    for opts in (dict(touch_pattern='C1', touch_sigma=1 / 6, touch_target=True),
                 dict(odour_pattern='patch', odour_confusion=0.1, odour_target=True),
                 dict(tint_pattern='C2', tint_amount=0.5, touch_pattern='C1', touch_sigma=1 / 6)):
        w = layouts.make(**S4, **opts)
        assert bridge.world_from_entry(dict(params=w.params, spec_hash=w.spec_hash())).spec_hash() == w.spec_hash()
        bridge.layout(w)                                           # raises if a predicted channel does not fit
    with pytest.raises(ValueError):
        layouts.make(**S4, touch_sigma=0.5)                          # a knob without its pattern
    with pytest.raises(TypeError):
        layouts.make('rooms', touch_pattern='C1')                    # arena only


# ---------------------------------------------------------------- S2: the cue through each sense
@pytest.mark.parametrize('sense,knob', [('touch', dict(sigma=0.0)), ('odour', dict(confusion=0.0, p_sniff=1.0))])
def test_sense_cue_timing_and_switch_off(sense, knob):
    L = 8
    w = lagged.make_lagged(L, refractory=True, cue_sense=sense, **knob)
    assert lagged.make_lagged(**w.params['lagged']).spec_hash() == w.spec_hash()
    states, actions = w.sample_paths(RandomWalk(), 60, 400, 0)
    obs = w.observe(states, actions, 0)
    j = w.latents['timer'].label[states] - 1
    pay = obs['payoff'][..., 0] != 0
    pos = w.latents['position'].label[states]
    n_checked = 0
    for i, t in zip(*np.nonzero(j == 0)):
        if t + 1 <= 400 and j[i, min(t + 1, 400)] == 0:
            if sense == 'touch':
                assert pos[i, t + 1] == pos[i, t]                    # the timer holds only on the same cell
            continue
        first = np.flatnonzero(pay[i, t + 1:])
        if first.size and t + lagged.payoff_lag(w) <= 400:
            assert first[0] + 1 == lagged.payoff_lag(w)              # L after the last j = 0 step (+ w - 1 for odour)
            n_checked += 1
    assert n_checked > 5
    if sense == 'touch':                                             # a stay at j = 0 keeps j = 0, and stays occur
        i, t = np.nonzero(j[:, :-1] == 0)
        stay = pos[i, t + 1] == pos[i, t]
        assert stay.sum() > 5 and (j[i[stay], t[stay] + 1] == 0).all()
    if sense == 'odour':
        w5 = w.params['lagged']['trace_steps']
        sym = obs['odour']
        assert (sym[(j < 0) | (j > w5 - 1)] == 2).all()             # no odour outside the trace
    r = oracle.run(w, WALK, states, obs, latents=['last_room'], ks=(1,))['last_room']
    at = w.latents['timer'].label[states] == lagged.payoff_lag(w)
    assert r['bound'][at].min() > 1 - 1e-9                          # noise free: the room is known
    sub = {k: v for k, v in obs.items() if k != sense}
    r0 = oracle.run(w, WALK, states, sub, latents=['last_room'], ks=(1,))['last_room']
    assert np.abs(r0['bound'][at] - 0.5).max() < 1e-9


def test_vision_cue_is_unchanged_and_payoff_lag_is_L():
    w = lagged.make_lagged(8, sigma=0.65625, refractory=True)
    assert 'cue_sense' not in w.params['lagged'] and lagged.payoff_lag(w) == 8
    wo = lagged.make_lagged(8, refractory=True, cue_sense='odour', trace_steps=5)
    assert lagged.payoff_lag(wo) == 12 and wo.params['lagged']['sigma'] == 0.0


# ---------------------------------------------------------------- S1: the routes with their channel removed
@pytest.mark.parametrize('condition,channel,knob', [('doorway_cue', 'cue', dict(sigma=0.71875)),
                                                    ('texture', 'touch', dict(sigma=6.0)),
                                                    ('odour', 'odour', dict(confusion=0.3125))])
def test_route_without_its_channel_is_at_chance(condition, channel, knob):
    w = matched.make_matched(condition, **knob)
    off = senses.without(w, channel)
    b = exit_bound(off, WALK, 'side', n=40, T=300, seed=0)
    assert b['n_events'] > 0 and abs(b['mean'] - 0.5) < 1e-9


# ---------------------------------------------------------------- Y3 under the full-paper brief
@pytest.mark.parametrize('opts,channel', [(dict(floor_pattern='quadrant'), 'floor'),
                                          (dict(wall_pattern='segment'), 'wall')])
def test_floor_and_wall_break_where_felt_and_switch_off_to_chance(opts, channel):
    w = layouts.make(**S4, **opts)
    r, states = _bounds(w, ['quarter_turn'], n=16, T=120)
    b = r['quarter_turn']['bound']
    if channel == 'floor':
        felt = layouts.quadrant(w.pose[states.ravel(), :2]).reshape(states.shape) == 0
    else:
        felt = layouts.wall_rough('segment', w)[1][states]
    assert felt.sum() > 3 and b[felt].min() > 1 - 1e-9              # noise free, rate 1: known where felt
    assert b.min() >= 0.25 - 1e-9
    r0, _ = _bounds(w, ['quarter_turn'], n=16, T=120, drop=(channel,))
    assert np.abs(r0['quarter_turn']['bound'] - 0.25).max() < 1e-9


@pytest.mark.parametrize('opts', [dict(floor_pattern='C4', floor_confusion=0.1, floor_rate=0.5),
                                  dict(wall_pattern='C4', wall_confusion=0.1, wall_rate=0.5)])
def test_symmetric_floor_and_wall_alias(opts):
    w = layouts.make(**S4, **opts)
    r, _ = _bounds(w, ['quarter_turn'])
    assert np.abs(r['quarter_turn']['bound'] - 0.25).max() < 1e-9


def test_wall_reads_only_on_contact():
    w = layouts.make(**S4, wall_pattern='segment', wall_rate=1.0)
    contact, _ = layouts.wall_rough('segment', w)
    P = w.channels['wall'].P
    assert np.all(P[~contact, 2] == 1.0) and np.all(P[contact, 2] == 0.0)
    assert 0 < contact.mean() < 0.5


def test_path_integration_twin():
    w = layouts.with_pi_twin(layouts.make(**S4 | dict(hd='landmark_corrected', hd_drift=0.2)))
    r, _ = _bounds(w, ['quarter_turn_pi'], n=20, T=150)
    b = r['quarter_turn_pi']['bound']
    assert np.abs(b[:, 0] - 1.0).max() < 1e-9                        # the start (error 0) breaks the pairing
    # Measured, and a failure of the brief's design: the drift does NOT erode the break. Moves are deterministic
    # and the views fix the pose up to the quarter turn, so once the start fixes the twin the observer keeps it.
    assert np.abs(b - 1.0).max() < 1e-9
    w0 = layouts.with_pi_twin(layouts.integrated_hd(layouts.make(**S4), 0.0))
    r0, _ = _bounds(w0, ['quarter_turn_pi'], n=10, T=100)
    assert np.abs(r0['quarter_turn_pi']['bound'] - 1.0).max() < 1e-9  # no drift: kept for ever
    sym = layouts.replace(w, start=np.full(w.N, 1.0 / w.N), legacy_start=False)
    rs, _ = _bounds(sym, ['quarter_turn_pi'], n=10, T=60)
    assert np.abs(rs['quarter_turn_pi']['bound'] - 0.25).max() < 1e-9  # a symmetric start: aliased
    states, actions = w.sample_paths(RandomWalk(), 8, 60, 0)
    v = oracle.run(w, WALK, states, w.observe(states, actions, 0), latents=['quarter_turn_pi'],
                   ks=(1, 5))['quarter_turn_pi']['value'][5]
    assert v.max() < 1e-20                                          # vision symmetric, heading not predicted


def test_brief_worlds_rebuild_and_fit_the_trainer():
    for opts in (dict(floor_pattern='quadrant', floor_confusion=0.1, floor_rate=0.5, floor_target=True),
                 dict(wall_pattern='segment', wall_confusion=0.1, wall_rate=0.3, wall_target=True),
                 dict(odour_pattern='patch', odour_confusion=0.1, odour_p_sniff=0.6, odour_target=True,
                      floor_pattern='C4', wall_pattern='C4')):
        w = layouts.make(**S4, **opts)
        assert bridge.world_from_entry(dict(params=w.params, spec_hash=w.spec_hash())).spec_hash() == w.spec_hash()
        bridge.layout(w)


def test_lagged_scene_pass_through():
    plain = lagged.make_lagged(8, sigma=0.65625, refractory=True)
    w = lagged.make_lagged(8, sigma=0.65625, refractory=True, scene=dict(walls='natural'))
    assert w.params['lagged']['scene'] == {'walls': 'natural'} and 'scene' not in plain.params['lagged']
    assert w.spec_hash() != plain.spec_hash() and w.N == plain.N
    assert lagged.make_lagged(**w.params['lagged']).spec_hash() == w.spec_hash()
    assert np.array_equal(w.latents['last_room'].base, plain.latents['last_room'].base)
