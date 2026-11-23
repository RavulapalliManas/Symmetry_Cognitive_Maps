"""Rich world exported from the rearing raycaster (project7_retention/worlds_rich).

Known-answer tests on a synthetic export (no file needed):
  * the observer world filtered by oracle.run equals an independent re-implementation of rearing's
    observer.beliefs recursion (pose x previous action, Gaussian view and self-motion likelihoods);
  * the masked channel ignores a NaN observation and equals TableChannel otherwise;
  * the trainer world's target latents pair the same room-frame cell and heading, and its transitions are
    rearing's T in MiniGrid action order.
Tests on the real export (skipped where the file is absent; it lives on cpu-angad):
  * oracle.run on the observer world reproduces rearing observer.py's stored posteriors on the 3 held-out
    reference paths to 1e-9, at d' = 1 and 3; a model with the wrong noise does not (it differs by > 1e-3);
  * the trainer world (noise-free by default) builds through bridge.world_from_entry (twin_worlds.FAMILIES), with
    960 float vision columns in [0, 1] and 4 action columns.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from project7_retention.pomdp import oracle
from project7_retention.pomdp.channels import TableChannel
from project7_retention.worlds_rich import export as ex_mod
from project7_retention.worlds_rich import world as rw

EXPORTS = ('card_rooms_v1.npz', 'card_rooms_v2.npz', 'grid_rooms_v2.npz')
TOL = 1e-9


def _real(name):
    path = rw.locate(name)
    if not path.exists():
        pytest.skip(f'{path} is not on this host')
    return rw.load(name)


# ---------------------------------------------------------------- synthetic export
def _synthetic(seed=0, nh=2, D=6, V=12, n=3):
    rng = np.random.default_rng(seed)
    design = dict(ex_mod.DESIGN, n_rooms=3, targets={'pair': [0, 2]})
    cells = np.array(ex_mod.line_cells(design))
    room, local = ex_mod.room_frame(cells, design)
    P = len(cells) * nh
    T = rng.integers(P, size=(P, 4))
    T[:, 1:] = np.arange(P)[:, None] // nh * nh + (np.arange(P)[:, None] % nh + np.array([1, -1, 0])) % nh
    disp = np.zeros((P, 4), np.int64)
    disp[:, 0] = np.where(T[:, 0] != np.arange(P), rng.integers(1, 3, P), 0)
    policy = rng.random((P, 5, 4)) + 0.05
    policy /= policy.sum(2, keepdims=True)
    mu = rng.random((P, 4))
    mu /= mu.sum()
    st = np.empty((n, V + 1), np.int64)
    ac = np.empty((n, V), np.int64)
    st[:, 0] = rng.choice(4 * P, size=n, p=mu.ravel())
    for t in range(V):
        p, prev = st[:, t] // 4, st[:, t] % 4
        a = np.array([rng.choice(4, p=policy[i, j]) for i, j in zip(p, prev)])
        ac[:, t] = a
        st[:, t + 1] = 4 * T[p, a] + a
    man = dict(noise=dict(step_distance=0.8, self_motion_sd=0.3), sizes=dict(n_headings=nh), reference=dict(views=V),
               design=design)
    return dict(T=T, disp=disp, turn=np.array([0, 1, -1, 0], np.int8), step_length=np.array([0.0, 1.0, np.sqrt(2)]),
                table=(rng.standard_normal((4, D))[rng.integers(4, size=P)]          # 4 look-alike codes, so the
                       + 0.05 * rng.standard_normal((P, D))).astype(np.float32),     # posterior stays uncertain
                policy=policy, mu_states=mu,
                positions=cells.astype(np.int32), room=room, local=local, ref_states=st, ref_actions=ac,
                ref_eps=rng.standard_normal((n, V, D)), ref_xi=rng.standard_normal((n, V - 1, 2)), manifest=man)


def _rearing_recursion(ex, dprime):
    """observer.beliefs re-implemented: belief over (pose, previous action), started from mu, each step
    weighted by pi(a | pose, prev) N(u; m(pose, a), sigma_u^2), moved to (T[pose, a], a), times the view
    likelihood, normalised. Returns pose marginals (n, V, P)."""
    man = ex['manifest']
    V, sigma, su = man['reference']['views'], man['noise']['step_distance'] / dprime, man['noise']['self_motion_sd']
    codes = ex['table'].astype(np.float64)
    P = len(codes)
    motion = np.stack([ex['step_length'][ex['disp']], np.broadcast_to(ex['turn'].astype(float), (P, 4))], axis=2)
    out = []
    for st, ac, eps, xi in zip(ex['ref_states'], ex['ref_actions'], ex['ref_eps'], ex['ref_xi']):
        p = st // 4
        post = np.empty((V, P))
        b = ex['mu_states'].copy()
        for t in range(V):
            if t:
                u = motion[p[t - 1], ac[t - 1]] + su * xi[t - 1]
                w = b[:, :, None] * ex['policy'][:, :4, :] * np.exp(-((motion - u) ** 2).sum(-1) / (2 * su ** 2))[:, None, :]
                nb = np.zeros_like(b)
                for a in range(4):
                    np.add.at(nb[:, a], ex['T'][:, a], w[:, :, a].sum(1))
                b = nb
            y = codes[p[t]] + sigma * eps[t]
            d2 = ((codes - y) ** 2).sum(1)
            b = b * np.exp(-(d2 - d2.min()) / (2 * sigma ** 2))[:, None]
            b /= b.sum()
            post[t] = b.sum(1)
        out.append(post)
    return np.stack(out)


@pytest.mark.parametrize('dprime', [1.0, 3.0])
def test_observer_world_equals_rearing_recursion(dprime):
    ex = _synthetic()
    world, probs = rw.observer_world(ex, dprime)
    states, obs = rw.reference_inputs(ex, dprime)
    res = oracle.run(world, probs, states, obs, latents=['pose'], ks=(1,), chunk=len(states))
    want = _rearing_recursion(ex, dprime)
    assert np.abs(res['pose']['post'] - want).max() <= TOL
    assert want.max(2).min() < 0.9                       # the posterior is not trivial


def test_wrong_noise_is_detected():
    ex = _synthetic(seed=1)
    world, probs = rw.observer_world(ex, 3.0)
    states, obs = rw.reference_inputs(ex, 3.0)
    res = oracle.run(world, probs, states, obs, latents=['pose'], ks=(1,), chunk=len(states))
    assert np.abs(res['pose']['post'] - _rearing_recursion(ex, 2.0)).max() > 1e-3


def test_masked_channel():
    rng = np.random.default_rng(0)
    mean = rng.standard_normal((7, 2))
    m, t = rw.MaskedTableChannel('m', mean, 0.4), TableChannel('m', mean, 0.4)
    obs = rng.standard_normal((5, 2))
    obs[2] = np.nan
    L = m.likelihood(obs)
    assert np.array_equal(L[2], np.ones(7))
    keep = [0, 1, 3, 4]
    assert np.array_equal(L[keep], t.likelihood(obs[keep]))


def test_trainer_world_tables(tmp_path, monkeypatch):
    ex = _synthetic(nh=8, D=4)
    arrays = {k: v for k, v in ex.items() if k != 'manifest'}
    path = tmp_path / 'syn.npz'
    np.savez(path, **arrays)
    import hashlib
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / 'syn.json').write_text(json.dumps(dict(ex['manifest'], npz_sha256=sha)))
    monkeypatch.setenv('P7_RICH_DIR', str(tmp_path))
    rw._read.cache_clear()
    w = rw.make_rich('syn.npz', sha, 3.0)
    for a in range(4):
        assert np.array_equal(w.transition[a].indices, ex['T'][:, rw.FROM_P7[a]])
    lat = w.latents['pair']
    pos = np.arange(w.N) // 8
    pair = np.isin(ex['room'][pos], [0, 2])
    assert pair.sum() == 2 * (ex['room'] == 0).sum() * 8
    for b in np.unique(lat.base[pair]):
        s = np.flatnonzero(lat.base == b)
        assert len(s) == 2 and set(lat.label[s]) == {0, 1}
        assert len({int(ex['local'][pos[i]]) for i in s}) == 1 and len({int(i % 8) for i in s}) == 1
    m = w.channels['vision'].mean()
    assert m.min() == 0.0 and abs(m.max() - 1.0) < 1e-12


# ---------------------------------------------------------------- the real export
@pytest.mark.parametrize('name', EXPORTS)
def test_reference_reproduction(name):
    ex = _real(name)
    for dprime in ex['manifest']['noise']['reference_dprime']:
        world, probs = rw.observer_world(ex, dprime)
        states, obs = rw.reference_inputs(ex, dprime)
        post = oracle.run(world, probs, states, obs, latents=['pose'], ks=(1,), chunk=len(states))['pose']['post']
        ref = ex[f'ref_post_d{dprime:g}']
        err = np.abs(post - ref).max()
        print(f"{name} d'={dprime:g}: max |oracle - rearing observer| = {err:.3e} over {ref.size} values; "
              f'max posterior at the last view {ref[:, -1].max(1).round(4).tolist()}')
        assert err <= TOL
        assert ref[:, 0].max(1).max() < 0.99                # the first view alone does not settle the pose


@pytest.mark.parametrize('name', EXPORTS)
def test_reference_wrong_noise_fails(name):
    ex = _real(name)
    world, probs = rw.observer_world(ex, 2.0)
    states, obs = rw.reference_inputs(ex, 2.0)
    post = oracle.run(world, probs, states, obs, latents=['pose'], ks=(1,), chunk=len(states))['pose']['post']
    assert np.abs(post - ex['ref_post_d3']).max() > 1e-3


def test_rich_export_is_a_family():
    from project7_retention.pomdp import twin_worlds
    assert 'rich_export' in twin_worlds.FAMILIES


@pytest.mark.parametrize('name', EXPORTS)
def test_trainer_world_through_bridge(name):
    from project7_retention.training import bridge
    ex = _real(name)
    w = rw.make_rich(name, ex['sha256'])                    # the trainer default: noise-free views
    assert w.channels['vision'].sigma == 0.0
    doc = dict(params=w.params, spec_hash=w.spec_hash())
    w2 = bridge.world_from_entry(doc)
    assert w2.spec_hash() == w.spec_hash()
    lay = bridge.layout(w2)
    assert lay.obs_dim == ex['manifest']['sizes']['dim'] <= 960 and lay.act_dim == 4
    assert [(c.name, c.kind, c.predicted) for c in lay.obs] == [('vision', 'float', True)]
    m = w2.channels['vision'].mean()
    assert m.min() == 0.0 and abs(m.max() - 1.0) < 1e-12
    batch = bridge.online_batch(w2, lay, 2, 20, 0, 0)
    assert batch['extra'].shape == (2, 21, lay.obs_dim) and batch['act'].shape == (2, 20, 4)
