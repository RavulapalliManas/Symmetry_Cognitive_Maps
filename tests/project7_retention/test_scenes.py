"""Known-answer tests of project7_retention/scenes.py (master spec Part 4.3) and of the `walls`
option of layouts 'rooms' (S4). Tolerances were fixed before the first run.

Generator: the fitted spectral slope recovers alpha within 0.1 (alpha = 1, 2, 3, and alpha = 2 at
the natural defaults); white noise gives a slope near 0 (negative case). The fitted anisotropy ratio
is within 10% of the requested one, and an isotropic field gives 1 within 0.1 (negative case). The
excess kurtosis is within 0.15 x target + 0.2 of the target, and Gaussian inputs give |k| < 0.2
(negative case). The dark fraction is within 0.02 of the target. Mean over seeds of 256 x 256
fields.
Worlds: the legacy rooms keep their stored spec hash; every wall type keeps the twin views identical;
'white' has the histogram of 'natural'; 'random_cells' has the flat mean and an exact noise model.
Descriptor: the predictable fraction recovers var / (var + sigma^2) on a two-state alternation and 0
on an independent chain.
"""
import numpy as np
import pytest
import scipy.sparse as sp

from project7_retention import scenes
from project7_retention.pomdp.channels import TableChannel
from project7_retention.pomdp.model import World

SIZE = 256
SEEDS = (0, 1, 2, 3)
LEGACY_ROOMS = '81a60bcce7d02714413e705aa11b33837eedafe00d16ce5f240c55bdef701eaf'   # pomdp_quantities.csv


def _fields(seeds=SEEDS, **kw):
    return [scenes.texture((SIZE, SIZE), seed=[s, 11], **kw) for s in seeds]


@pytest.mark.parametrize('alpha', [1.0, 2.0, 3.0])
def test_slope_recovers_alpha(alpha):
    z = _fields(alpha=alpha)
    assert abs(np.mean([scenes.spectral_slope(x) for x in z]) - alpha) < 0.1
    assert all(abs(x.mean()) < 1e-12 and abs(x.std() - 1) < 1e-12 for x in z)


def test_slope_at_natural_defaults():
    z = _fields(alpha=2.0, anisotropy=2.0, kurtosis=3.0, edges=0.5)
    assert abs(np.mean([scenes.spectral_slope(x) for x in z]) - 2.0) < 0.1


def test_slope_of_white_noise_is_zero():
    z = [np.random.default_rng(s).standard_normal((SIZE, SIZE)) for s in SEEDS]
    assert abs(np.mean([scenes.spectral_slope(x) for x in z])) < 0.1


@pytest.mark.parametrize('ratio', [2.0, 4.0])
def test_anisotropy_recovered(ratio):
    z = _fields(alpha=2.0, anisotropy=ratio)
    assert abs(np.mean([scenes.anisotropy_ratio(x, alpha=2.0) for x in z]) / ratio - 1) < 0.1


def test_isotropic_field_has_ratio_one():
    z = _fields(alpha=2.0, anisotropy=1.0)
    assert abs(np.mean([scenes.anisotropy_ratio(x, alpha=2.0) for x in z]) - 1) < 0.1


@pytest.mark.parametrize('k', [3.0, 10.0])
def test_kurtosis_recovered(k):
    z = _fields(seeds=range(8), alpha=2.0, kurtosis=k)
    assert abs(np.mean([scenes.excess_kurtosis(x) for x in z]) - k) <= 0.15 * k + 0.2


def test_gaussian_input_has_no_excess_kurtosis():
    z = _fields(seeds=range(8), alpha=2.0, kurtosis=0.0)
    assert abs(np.mean([scenes.excess_kurtosis(x) for x in z])) < 0.2


@pytest.mark.parametrize('dark', [0.5, 0.7])
def test_dark_fraction(dark):
    z = _fields(alpha=2.0, kurtosis=0.0, dark=dark)
    assert abs(np.mean([scenes.dark_fraction(x) for x in z]) - dark) < 0.02


def test_kurtosis_alone_keeps_the_spectrum_independent_of_density():
    """The input is white, so the expected spectrum does not depend on the input density p."""
    assert scenes.input_density((SIZE, SIZE), 10.0) < scenes.input_density((SIZE, SIZE), 3.0) < 1.0
    assert scenes.input_density((SIZE, SIZE), 0.0) == 1.0


def test_fields_are_continuous_and_white_is_not():
    z = scenes.texture((13, 64), 2.0, 2.0, 3.0, seed=[0, 0])
    w = z.ravel()[np.random.default_rng(1).permutation(z.size)].reshape(z.shape)
    assert scenes.neighbour_correlation(z) > 0.5
    assert abs(scenes.neighbour_correlation(w)) < 0.15


# ---------------------------------------------------------------- the rooms worlds
@pytest.fixture(scope='module')
def rooms():
    from project7_retention.pomdp import layouts
    return {w: layouts.make('rooms', mode='translation', walls=w) for w in scenes.WALLS}


def test_legacy_rooms_hash_unchanged(rooms):
    from project7_retention.pomdp import layouts
    assert rooms['plain'].spec_hash() == LEGACY_ROOMS
    assert 'walls' not in rooms['plain'].params
    assert layouts.make('rooms', mode='translation').spec_hash() == LEGACY_ROOMS


def _identical(world, name):
    """(classes,) bool: every member of the latent's twin class has the same mean view."""
    mean, base = world.channels['vision'].mean(), world.latents[name].base
    _, first, inv = np.unique(base, return_index=True, return_inverse=True)
    same = (mean == mean[first[inv.ravel()]]).all(1)
    return np.array([same[base == b].all() for b in np.unique(base)])


@pytest.mark.parametrize('walls', ['random_cells', 'white', 'natural'])
def test_scene_worlds_keep_the_twins(rooms, walls):
    from project7_retention.pomdp import layouts
    w, plain = rooms[walls], rooms['plain']
    assert w.N == plain.N and np.array_equal(w.pose, plain.pose)
    for name in ('room', 'side'):           # a twin class is identical here iff it is in the legacy world
        assert np.array_equal(_identical(w, name), _identical(plain, name)), name
    assert not layouts.varies(w.channels['vision'].mean(), w.latents['room'].base)
    assert w.channels['vision'].depends_on == plain.channels['vision'].depends_on
    assert w.params['walls'] == walls and w.spec_hash() != LEGACY_ROOMS
    assert layouts.make(**w.params).spec_hash() == w.spec_hash()


@pytest.mark.parametrize('walls', ['white', 'natural'])
def test_frozen_scenes_are_rendered_tables(rooms, walls):
    mean = rooms[walls].channels['vision'].mean()
    assert np.array_equal(np.round(mean * 255) / 255, mean)          # the bridge's uint8 path
    assert not np.array_equal(mean, rooms['plain'].channels['vision'].mean())
    plain = rooms['plain'].channels['vision'].mean().reshape(len(mean), -1, 3)
    colour = (plain.max(2) != plain.min(2))                           # landmark tiles are not grey
    assert colour.any()
    assert np.array_equal(mean.reshape(plain.shape)[colour], plain[colour])   # placed objects untouched


def test_white_has_the_values_of_natural():
    p = dict(side=6, mode='translation')
    nat = scenes.surface_maps('rooms', {**p, 'walls': 'natural'}, None)['fields']
    wht = scenes.surface_maps('rooms', {**p, 'walls': 'white'}, None)['fields']
    for k in ('wall', 'floor'):
        a, b = nat[k][0], wht[k][0]
        assert np.allclose(np.sort(np.unique(a)), np.sort(np.unique(b)))
        assert scenes.neighbour_correlation(a) > scenes.neighbour_correlation(b) + 0.3


@pytest.mark.parametrize('walls', ['white', 'natural'])
@pytest.mark.parametrize('colour', ['luminance', 'green_uv'])
def test_frozen_textures_are_matched_in_mean_and_sd(walls, colour):
    m = scenes.surface_maps('rooms', dict(side=6, mode='translation', walls=walls, colour=colour), None)
    for k in ('wall', 'floor'):
        for z in m['fields'][k]:                     # one value per orbit: exactly standardised
            v = np.unique(z)
            assert abs(v.mean()) < 1e-9 and abs(v.std() - 1) < 1e-9
        assert m['clipped'][k] < 0.01


def test_random_cells_noise_model(rooms):
    ch = rooms['random_cells'].channels['vision']
    from project7_retention.pomdp import layouts
    gw, gf = scenes.pixel_gain('rooms', layouts._layout('rooms', rooms['random_cells'].params))
    assert set(np.unique(gw)) == set(np.unique(gf)) == {0.0, 0.7}   # lit (0.7 in + 76.5) or blanked
    assert not ((gw > 0) & (gf > 0)).any()
    gain = gw + gf
    states = np.random.default_rng(0).integers(rooms['random_cells'].N, size=(400, 1))
    assert set(np.unique(gain)) == {0.0, 0.7}
    o = ch.sample(states, np.random.default_rng(1))[:, 0]
    resid = (o - ch.mean()[states[:, 0]])[gain[states[:, 0]] == 0.7]
    assert abs(resid.std() - 0.7 * 20.0 / 255) < 0.005
    L = ch.likelihood(o[:50])
    assert (L[np.arange(50), states[:50, 0]] > 0).all()
    exact = np.isin(gain[states[:50, 0]], 0.0)
    assert np.array_equal(o[:50][exact], ch.mean()[states[:50, 0]][exact])


def test_random_cells_oracle_runs_and_loses_nothing(rooms):
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import oracle
    w = rooms['random_cells']
    pol = RandomWalk()
    st, ac = w.sample_paths(pol, 20, 60, 0)
    res = oracle.run(w, pol.p[:w.A], st, w.observe(st, ac, 0), latents=['position', 'room'], ks=(1, 5))
    assert np.isfinite(res['position']['bound']).all()
    assert (res['room']['bound'] <= 1 + 1e-9).all()


# ---------------------------------------------------------------- predictable fraction
class _Const:
    name = 'const'

    def begin(self, rng, T):
        pass

    def act(self, t, key, rng):
        return 0


def _two_state(P, sigma):
    pose = np.array([[0, 0, 0], [1, 0, 0]])
    return World(name='two', params={'family': 'test'}, actions=('go',), transition=[sp.csr_matrix(P)],
                 start=np.array([0.5, 0.5]), pose=pose,
                 channels={'vision': TableChannel('vision', np.array([[0.0], [1.0]]), sigma)})


def test_predictable_fraction_alternation():
    w = _two_state(np.array([[0.0, 1.0], [1.0, 0.0]]), 0.5)
    st, ac = w.sample_paths(_Const(), 200, 200, 0)
    pf = scenes.predictable_fraction(w, np.array([1.0]), st, w.observe(st, ac, 0), ['vision'])
    assert abs(pf['vision']['fraction'] - 0.25 / (0.25 + 0.25)) < 0.02


def test_predictable_fraction_independent_chain_is_zero():
    w = _two_state(np.full((2, 2), 0.5), 0.5)
    st, ac = w.sample_paths(_Const(), 200, 200, 0)
    pf = scenes.predictable_fraction(w, np.array([1.0]), st, w.observe(st, ac, 0), ['vision'])
    assert abs(pf['vision']['fraction']) < 0.02


# ---------------------------------------------------------------- the C4 arena and other families
@pytest.fixture(scope='module')
def arenas():
    from project7_retention.pomdp import layouts
    return {w: layouts.make('arena', symmetry='s4', walls=w, colour='green_uv') for w in scenes.WALLS}


@pytest.mark.parametrize('walls', ['random_cells', 'white', 'natural'])
def test_c4_arena_scenes_keep_the_quotient(arenas, walls):
    from project7_retention.pomdp import layouts
    w, plain = arenas[walls], layouts.make('arena', symmetry='s4')
    assert w.N == plain.N
    for name in ('half_turn', 'quarter_turn'):
        assert np.array_equal(_identical(w, name), _identical(plain, name)), name
    assert layouts.make(**w.params).spec_hash() == w.spec_hash()


def test_c4_scene_breaks_nothing_but_c1_scene_has_no_constraint():
    from project7_retention.pomdp import layouts
    nat = layouts.make('arena', symmetry='s4', walls='natural').channels['vision'].mean()
    rot = layouts.make('arena', symmetry='s4').latents['quarter_turn'].base
    assert not layouts.varies(nat, rot)
    c1 = scenes.surface_maps('arena', dict(symmetry='s1', walls='natural'), None)['fields']['floor'][0]
    assert not np.allclose(c1, np.rot90(c1))          # negative case: no symmetry imposed on s1
    c4 = scenes.surface_maps('arena', dict(symmetry='s4', walls='natural'), None)['fields']['floor'][0]
    assert np.allclose(c4, np.rot90(c4))


def test_rectangle_keeps_its_half_turn_twins():
    from project7_retention.pomdp import layouts
    plain, w = layouts.make('rectangle'), layouts.make('rectangle', walls='natural')
    assert np.array_equal(_identical(w, 'half_turn'), _identical(plain, 'half_turn'))
    assert not np.array_equal(w.channels['vision'].mean(), plain.channels['vision'].mean())


@pytest.mark.parametrize('walls', ['plain', 'natural'])
def test_mirror_twins_see_the_mirror_image(walls):
    """A reflection is a detectable relabelling: the twin's view is the lateral flip of the view, so
    textures keep the symmetry (equivariance) while fewer views are identical than on bare floor."""
    from project7_retention.pomdp import layouts
    w = layouts.make('mirror', walls=walls)
    lat = w.latents['mirror']
    m = w.channels['vision'].mean().reshape(w.N, 7, 7, 3)
    pairs = [np.flatnonzero(lat.base == b) for b in np.unique(lat.base)]
    pairs = [q for q in pairs if len(q) == 2]
    assert len(pairs) > 100
    for i, j in pairs:
        assert np.array_equal(m[j], m[i][:, ::-1])     # columns of the view are the lateral axis


# ---------------------------------------------------------------- distal cues, cue card, lighting
@pytest.mark.parametrize('ring,keeps', [('s4', True), ('s2', False), ('s1', False)])
def test_distal_ring_keeps_only_its_own_symmetry(ring, keeps):
    """Heading only; the quarter-turn twins of the C4 arena read the same ring only when the ring is C4."""
    from project7_retention.pomdp import layouts
    w = layouts.make('arena', symmetry='s4', distal=ring)
    tab = w.channels['distal'].mean()
    assert w.channels['distal'].depends_on == ('heading',) and tab.shape == (w.N, scenes.RING - 1)
    h = w.latents['heading'].label
    assert all(np.array_equal(tab[i], tab[j]) for i, j in zip(*np.nonzero(h[:, None] == h[None, :50])))
    assert (not layouts.varies(tab, w.latents['quarter_turn'].base)) == keeps


def test_cue_card_is_recorded_drawn_and_breaks_c4():
    from project7_retention.pomdp import layouts
    p = dict(symmetry='s4', walls='natural', card='north')
    objs = scenes.scene_objects('arena', p)
    assert len(objs) == 1 and objs[0]['size'] == 3 and all(r == 0 for r, _ in objs[0]['cells'])
    m = scenes.surface_maps('arena', p, None)
    assert all(tuple(m['wall'][r, c]) == objs[0]['rgb'] for r, c in objs[0]['cells'])
    w = layouts.make('arena', **p)
    assert layouts.varies(w.channels['vision'].mean(), w.latents['quarter_turn'].base)
    assert not layouts.varies(layouts.make('arena', symmetry='s4', walls='natural').channels['vision'].mean(),
                              w.latents['quarter_turn'].base)
    with pytest.raises(ValueError):
        scenes.scene_objects('rooms', dict(side=6, mode='translation', walls='natural', card='north'))


def test_lighting_is_a_declared_episode_variable():
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import layouts, oracle
    base = layouts.make('rooms', mode='translation', walls='natural')
    w = layouts.make('rooms', mode='translation', walls='natural', lighting=0.3)
    N = base.N
    assert w.N == 2 * N and w.latents['lighting'].dynamics == 'fixed_per_episode'
    lev = w.latents['lighting'].label
    for T in w.transition:                                  # the level never changes within an episode
        i, j = T.nonzero()
        assert np.array_equal(lev[i], lev[j])
    v = w.channels['vision'].mean()
    assert np.allclose(v[:N], 0.7 * v[N:]) and np.array_equal(v[N:], base.channels['vision'].mean())
    pol = RandomWalk()
    st, ac = w.sample_paths(pol, 30, 20, 0)
    res = oracle.run(w, pol.p[:w.A], st, w.observe(st, ac, 0), latents=['lighting'], ks=(1,))
    assert res['lighting']['bound'][:, -1].mean() > 0.99      # positive: one view tells the level
    plain = layouts.make('rooms', mode='translation', walls='natural', lighting=0.3)
    assert plain.spec_hash() == w.spec_hash()


def test_stability_matches_its_expected_value():
    """Known answer: frozen scene 1; random_cells V_pose / (V_pose + mean noise variance), where the
    noise variance is the channel's own sd table at the sampled states."""
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import layouts
    for walls in ('natural', 'random_cells'):
        w = layouts.make('rooms', mode='translation', walls=walls)
        st, ac = w.sample_paths(RandomWalk(), 200, 200, 0)
        got = scenes.stability(w, st, w.observe(st, ac, 0), 'vision')
        if walls == 'natural':
            assert abs(got - 1.0) < 1e-9
            continue
        m = w.channels['vision'].mean()[st.ravel()]
        noise = (w.channels['vision']._sd[st.ravel()] ** 2).sum(1).mean()
        want = m.var(0).sum() / (m.var(0).sum() + noise)
        assert got < 1.0 and abs(got - want) < 0.005


def test_contrast_rooms_keep_their_twins():
    """The base of the cue-lag worlds (CORRECTED geometry): side twins identical exactly as in plain."""
    from project7_retention.pomdp import layouts
    plain = layouts.make('rooms_contrast', contrast=0, **layouts.CORRECTED)
    w = layouts.make('rooms_contrast', contrast=0, walls='natural', colour='green_uv', **layouts.CORRECTED)
    for name in ('room', 'side'):
        assert np.array_equal(_identical(w, name), _identical(plain, name)), name
    assert layouts.make(**w.params).spec_hash() == w.spec_hash() != plain.spec_hash()


def test_scene_mask_all_true_reproduces_the_whole_view():
    from project7_retention.policies import RandomWalk
    from project7_retention.pomdp import layouts
    w = layouts.make('rooms', mode='translation', walls='natural')
    st, ac = w.sample_paths(RandomWalk(), 30, 60, 0)
    obs = w.observe(st, ac, 0)
    full = np.ones_like(w.channels['vision'].mean(), bool)
    a = scenes.predictable_fraction(w, RandomWalk().p[:w.A], st, obs, ['vision'])
    b = scenes.predictable_fraction(w, RandomWalk().p[:w.A], st, obs, ['vision'], masks={'vision': full})
    assert abs(a['vision']['fraction'] - b['vision']['fraction']) < 1e-12
    c1 = scenes.correlation_along_path(w, st, obs['vision'])['by_distance'][1]['mean']
    c2 = scenes.correlation_along_path(w, st, obs['vision'], mask=full)['by_distance'][1]['mean']
    assert abs(c1 - c2) < 1e-12
    m = scenes.scene_mask(w)
    assert m.shape == full.shape and 0 < m.mean() < 1


# ---------------------------------------------------------------- extended-data measures (analysis/scenes_ed.py)
def test_cell_twin_and_orbits():
    from project7_retention.analysis import scenes_ed
    from project7_retention.pomdp import layouts
    rooms = layouts.make('rooms', mode='translation')
    tw = scenes_ed.cell_twin(rooms)
    inroom = np.flatnonzero(tw >= 0)
    assert len(inroom) == 72 and np.array_equal(tw[tw[inroom]], inroom)          # 2 rooms of 6 x 6, an involution
    cells = np.array(rooms.latents['position'].values)
    assert set(np.abs(cells[inroom, 1] - cells[tw[inroom], 1])) == {13}            # translated by the shift
    orb = scenes_ed.cell_orbits(layouts.make('arena', symmetry='s4'))
    assert len(np.unique(orb)) == 81 and set(np.bincount(orb)) == {4}             # 324 cells in quarter-turn orbits


def test_ci95_known_answer():
    from project7_retention.analysis import scenes_ed
    c = scenes_ed.ci95([1.0, 2.0, 3.0])
    assert abs(c['mean'] - 2) < 1e-12 and abs((c['hi'] - c['lo']) / 2 - 4.302652729911275 / np.sqrt(3)) < 1e-9


@pytest.mark.parametrize('separate,want', [(True, 0.0), (False, 0.5)])
def test_decoder_twin_confusion_known_answer(separate, want):
    """A code that separates the twin rooms: confusion ~0. A code identical for twins: ~0.5 (chance)."""
    from project7_retention.analysis import scenes_ed
    from project7_retention.pomdp import layouts
    w = layouts.make('rooms', mode='translation')
    rng = np.random.default_rng(0)
    states = rng.integers(w.N, size=(40, 200))
    cell = w.latents['position'].label
    tw = scenes_ed.cell_twin(w)
    key = cell if separate else np.where(tw[cell] >= 0, np.minimum(cell, tw[cell]), cell)
    E = rng.standard_normal((w.latents['position'].K, 30))
    H = E[key[states]] + 0.05 * rng.standard_normal(states.shape + (30,))
    d = scenes_ed.decode(w, states, H)
    assert abs(d['twin_confusion'] - want) < 0.05
    assert d['position_acc'] > (0.99 if separate else 0.55)


def test_policy_kernel_check():
    """Held-out rodent paths must come from the kernel the network trained with (known positive and negative)."""
    import hashlib
    from pathlib import Path
    from project7_retention import rodent
    from project7_retention.analysis import scenes_ed
    now = hashlib.sha256(Path(rodent.__file__).read_bytes()).hexdigest()
    assert scenes_ed.check_policy_kernel({'policy': 'random_walk'}) is None
    assert scenes_ed.check_policy_kernel({'policy': 'rodent', 'policy_record': {'sha256': now}}) == now
    with pytest.raises(ValueError):
        scenes_ed.check_policy_kernel({'policy': 'rodent', 'policy_record': {'sha256': '0' * 64}})
    with pytest.raises(ValueError):
        scenes_ed.check_policy_kernel({'policy': 'rodent'})
