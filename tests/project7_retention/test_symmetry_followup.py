"""Known-answer checks of the symmetry follow-up (ledger section 41, workstream P)."""
import numpy as np
import pytest

from project7_retention.analysis.symmetry_followup import common as C
from project7_retention.analysis.symmetry_followup import p1, p2, p3


def test_ratio_f_recovers_mixture():
    rng = np.random.default_rng(0)
    dq = rng.standard_normal((200, 5, 7)); mid = rng.standard_normal((200, 5, 7))
    for c in (1.0, 0.5, 0.0, -0.3):
        base = mid - 0.5 * c * dq
        sw = mid + 0.5 * c * dq
        pr, dpp, gn = p1.score_rollout(sw, base, dq, mid)
        dqq = (dq * dq).sum((1, 2))
        assert C.ratio_f(pr, dqq) == pytest.approx(c, abs=1e-9)
        assert 2 * C.ratio_f(gn, dqq) == pytest.approx(c, abs=1e-9)
    assert np.isnan(C.ratio_f([0.0], [0.0]))


def _decode_set(kind, seed=0, n_paths=300, per=40):
    rng = np.random.default_rng(seed)
    tid = np.repeat(np.arange(n_paths), per)
    room = np.repeat(rng.integers(0, 2, n_paths * 4), per // 4)
    cells = rng.integers(0, 9, len(tid)); key = cells * 4 + rng.integers(0, 4, len(tid))
    lag = np.tile(np.arange(1, per + 1), n_paths)
    sg = 2.0 * room - 1
    sign = rng.choice([-1.0, 1.0], 36)
    amp = {'linear': sg, 'none': 0 * sg, 'xor': sg * sign[key]}[kind]
    ch = np.eye(36)[key]
    X = np.concatenate([ch * 3 + 0.3 * rng.standard_normal(ch.shape), amp[:, None] * 2 + 0.3 * rng.standard_normal((len(tid), 4))], 1)
    return X.astype(np.float32), room, cells, key, tid, p1.bin_of(lag), lag


@pytest.mark.parametrize('kind,lo,hi', [('linear', 0.95, 1.01), ('none', 0.4, 0.6)])
def test_decode_all_positive_and_negative(kind, lo, hi):
    X, room, cells, key, tid, lb, _ = _decode_set(kind)
    pred = p1.decode_all(X, room, cells, key, tid, lb, np.ones(len(room), bool))
    for w, q in pred.items():
        assert (q >= 0).mean() > 0.9, w
        acc = np.mean(q[q >= 0] == room[q >= 0])
        assert lo <= acc <= hi, (w, acc)


def test_xor_needs_the_nonlinear_decoder():
    X, room, cells, key, tid, lb, _ = _decode_set('xor')
    pred = p1.decode_all(X, room, cells, key, tid, lb, np.ones(len(room), bool), which=('logit', 'knn'))
    assert np.mean(pred['logit'] == room) < 0.75
    assert np.mean(pred['knn'] == room) > 0.9


def test_decode_all_never_trains_on_the_test_path():
    """A path-identity code decodes nothing across paths."""
    X, room, cells, key, tid, lb, _ = _decode_set('none', 3)
    v = np.random.default_rng(1).standard_normal((tid.max() + 1, 64)).astype(np.float32)
    room = (tid % 2).astype(int)
    pred = p1.decode_all(v[tid], room, cells, key, tid, lb, np.ones(len(room), bool), which=('logit', 'knn'))
    assert abs(np.mean(pred['logit'] == room) - 0.5) < 0.2


def test_realised_ties():
    post = np.array([[0.5, 0.5], [0.9, 0.1], [0.2, 0.8]])
    assert np.allclose(p2.realised(post, np.array([0, 0, 0])), [0.5, 1.0, 0.0])


def _toy(name):
    from project5_symmetry.analysis import ceiling_exact as ce
    env = ce.make_world_env(name)
    W = ce.build_world(env)
    S, speed = ce.sample_trajectories(env, W, 6, 25, 0)
    return ce, W, S, speed.astype(int)


def test_window_observer_limits():
    ce, W, S, speed = _toy('toy_unique')
    lab = ce.half_four_labels(W, 4)['half'][0]
    key = W['obs_id'] * 4 + ce.hd_class('full', W['states'][:, 2])
    oh = np.eye(2)[lab]; mu = np.full(W['N'], 1 / W['N']); pi = ce.stationary(W)
    rp, rt = np.repeat(np.arange(6), 25), np.tile(np.arange(25), 6)
    full = p2.window_posterior(W, key, oh, S, speed, 25, pi, mu, rp, rt)
    hist = p2.history_posterior(W, key, oh, S, speed, mu)
    out, _ = ce.run_filter(W, S, speed, 'full', {'half': (lab, 2, None)})
    assert np.allclose(full, hist[rp, rt], atol=1e-10)
    assert np.allclose(hist.max(2), out['half'], atol=1e-10)
    w1 = p2.window_posterior(W, key, oh, S, speed, 1, pi, mu, rp, rt)
    tab = np.zeros((key.max() + 1, 2)); np.add.at(tab, (key, lab), pi)
    t = tab[key[S[rp, rt]]]; t = t / t.sum(1, keepdims=True)
    assert np.allclose(w1[rt > 0], t[rt > 0], atol=1e-10)


def test_window_observer_folds_in_the_symmetric_toy():
    ce, W, S, speed = _toy('toy_c2')
    lab = ce.half_four_labels(W, 4)['half'][0]
    key = W['obs_id'] * 4 + ce.hd_class('const', W['states'][:, 2])
    oh = np.eye(2)[lab]; mu = np.full(W['N'], 1 / W['N']); pi = ce.stationary(W)
    post = p2.window_posterior(W, key, oh, S, speed, 10, pi, mu, np.repeat(np.arange(6), 25), np.tile(np.arange(25), 6))
    assert np.allclose(post, 0.5, atol=1e-8)


def test_block_folds_equal_block_decode():
    from project5_symmetry.analysis.phase_decoding_block import block_decode
    rng = np.random.default_rng(0)
    n = 4000
    pos = rng.integers(1, 19, (n, 2)); tid = np.repeat(np.arange(40), 100)
    H = np.concatenate([pos - 9.5, rng.standard_normal((n, 10))], 1)
    phase, folds = p2.block_folds(pos, tid)
    accs, _, _ = p2.fit_folds(H, phase, folds)
    assert np.mean(accs) == pytest.approx(block_decode(H, pos, tid, 'c2')[0], abs=1e-12)


def test_mvl_known_values():
    assert np.allclose(p3.mvl(np.array([[1.0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]])), [1, 0, 0])


def test_lesion_act():
    A = np.zeros((3, 50, 5), np.float32); A[..., 0] = 1; A[..., 2] = 1
    s = p3.lesion_act(A, 1.0, 'silence', 0)
    assert (s[..., 1:] == 0).all() and (s[..., 0] == 1).all()
    r = p3.lesion_act(A, 1.0, 'randomise', 0)
    assert np.allclose(r[..., 1:].sum(-1), 1) and 0.1 < (r[..., 2] == 1).mean() < 0.45
    h = p3.lesion_act(A, 0.3, 'silence', 0)
    assert 0.15 < (h[..., 1:].sum(-1) == 0).mean() < 0.45
    assert np.array_equal(p3.lesion_act(A, 0.0, 'silence', 0), A)


def test_ref_codes():
    import torch
    from project7_retention.analysis.symmetry_followup import p1_clocks as pc
    O, A = torch.randn(2, 30, 147), torch.randn(2, 30, 5)
    w = pc.Ref('window5', 0)._forward_main_trajectory(O, A)
    O2 = O.clone(); O2[:, 3] += 5
    d = (pc.Ref('window5', 0)._forward_main_trajectory(O2, A) - w).abs().sum((0, 2)) > 1e-4
    assert d.nonzero().ravel().tolist() == [3, 4, 5, 6, 7]
    lk = pc.Ref('leaky', 0, 0.5)
    h = lk._forward_main_trajectory(O, A)
    X = torch.cat([O, A], 2) @ lk.W.T
    assert torch.allclose(h[:, 1], 0.5 * X[:, 0] + X[:, 1], atol=1e-5)
    e = pc.Ref('esn0.9', 0)
    assert abs(np.abs(np.linalg.eigvals(e.Wr.numpy())).max() - 0.9) < 1e-3


def test_group_sum():
    rng = np.random.default_rng(0)
    H, code = rng.standard_normal((200, 7)), rng.integers(0, 11, 200)
    s = np.zeros((11, 7)); np.add.at(s, code, H)
    assert np.allclose(p3.group_sum(H, code, 11), s)


def test_repetition_of_planted_maps():
    rng = np.random.default_rng(0)
    pos = np.stack(np.meshgrid(np.arange(1, 19), np.arange(1, 19)), -1).reshape(-1, 2).repeat(5, 0)
    f = rng.standard_normal((20, 20, 30))
    X = f[pos[:, 0], pos[:, 1]]
    Y = X + f[19 - pos[:, 0], 19 - pos[:, 1]]
    assert p3.half_turn_repetition(Y, pos) > 0.999 and abs(p3.half_turn_repetition(X, pos)) < 0.15
