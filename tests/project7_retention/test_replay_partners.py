"""Ground truth for analysis/replay_partners.py (P1, P2), before any network is read.

1. partners: a C4 cell has its three quarter-turn images; a translated-room cell has the room-shifted cell; a
   corridor cell has none.
2. jump_stats, known positive: a path that alternates between a cell and its quarter-turn image gives a jump at
   every step, each a partner jump. Known negative: a continuous walk gives no jump; a path of jumps to cells
   far from every image gives no partner jump. The random-target null of the alternating path is about half the
   jumps: a permuted landing equals its own source (not a partner) with probability 1/2. (The first version of
   this test expected the null to equal the observed count; that expectation was wrong, the code was right.)
3. aliasing_gap: a code that depends only on the orbit (a perfect fold) gives 0; independent random vectors per
   cell give a value near 1 (0.9 to 1.1); a fold plus small noise lies between.
"""
from __future__ import annotations

import numpy as np
import pytest

from project7_retention.analysis import replay_partners as R


def test_partners():
    im, ok = R.partners(np.array([[3, 5]]), 'c4')
    assert ok.all() and sorted(map(tuple, im[0])) == sorted([(5, 16), (16, 14), (14, 3)])
    im, ok = R.partners(np.array([[10, 3], [10, 16], [16, 9]]), 'translation')
    assert ok[:, 0].tolist() == [True, True, False]
    assert tuple(im[0, 0]) == (10, 16) and tuple(im[1, 0]) == (10, 3)


def test_jump_stats_positive_and_negatives():
    a = np.array([3, 5]); b = np.array([14, 3])            # b is a quarter-turn image of a (16 - row ... checked above)
    alt = np.array([a, b] * 50)
    s = R.jump_stats(alt, 'c4')
    assert s['jumps'] == 99 and s['partner_jumps'] == 99
    assert 45 < s['null_partner_jumps'] < 54                # half the permuted landings equal their own source
    walk = np.array([[3 + abs((t % 18) - 9), 5] for t in range(100)])   # back and forth, one cell per step
    assert R.jump_stats(walk, 'c4')['jumps'] == 0
    far = np.array([[3, 5], [9, 9]] * 50)                    # (9, 9) is not within one cell of any image of (3, 5)
    s = R.jump_stats(far, 'c4')
    assert s['jumps'] == 99 and s['partner_jumps'] == 0


def test_aliasing_gap_fold_and_random():
    from project5_symmetry.analysis.run_phase_decoding import canonical
    rng = np.random.default_rng(0)
    P = np.array([(x, y) for x in range(1, 19) for y in range(1, 19)] * 3)
    can = canonical(P, 'c4', 18)
    keys, inv = np.unique(can, axis=0, return_inverse=True)
    V = rng.normal(size=(len(keys), 50))
    fold = V[inv.ravel()]
    assert R.aliasing_gap(fold, P, 'c4') == pytest.approx(0.0, abs=1e-12)
    cells, cinv = np.unique(P, axis=0, return_inverse=True)
    rand = rng.normal(size=(len(cells), 50))[cinv.ravel()]
    assert 0.9 < R.aliasing_gap(rand, P, 'c4') < 1.1
    noisy = fold + 0.3 * rng.normal(size=fold.shape)
    g = R.aliasing_gap(noisy, P, 'c4')
    assert 0.0 < g < 0.9


def test_moving_stats_stationary_and_walk():
    still = np.tile([[9.0, 9.0]], (100, 1)) + 0.01 * np.random.default_rng(0).normal(size=(100, 2))
    assert R.moving_stats(still)['move_cont'] == 0.0          # the registered continuity gives 1.0 here
    walk = np.array([[3 + abs((t % 18) - 9), 5] for t in range(100)], float)
    assert R.moving_stats(walk)['move_cont'] > 0.9
    jumps = np.array([[3, 5], [15, 15]] * 50, float)
    assert R.moving_stats(jumps)['move_cont'] == 0.0


def _core(obs_dim=154, act_dim=5, hidden=32, seed=0):
    import torch
    from project7_retention.training import train
    core = train.build_net(obs_dim, act_dim, 5, hidden, seed).core.eval()
    with torch.no_grad():                                   # trained-like weights: no exact zeros in W_out
        core.W_out.normal_(0, 0.3, generator=torch.Generator().manual_seed(seed))
    return core


def test_window_states_match_the_model():
    import torch
    core = _core()
    rng = np.random.default_rng(0)
    obs = torch.from_numpy(rng.random((1, 40, 154)).astype(np.float32))
    act = torch.from_numpy(rng.random((1, 40, 5)).astype(np.float32))
    h0 = R.initial_state(core, 3)
    ref = core._forward_main_trajectory(obs, act, state=h0)[0]
    assert torch.allclose(torch.from_numpy(np.asarray(R.window_states(core, obs[0], act[0], 3))), ref, atol=1e-5)


def test_rollout_all_predicted_is_the_fold_paper_rollout():
    import torch
    from project5_symmetry.analysis.run_replay import offline_rollout, random_actions
    core = _core()
    h0 = R.initial_state(core, 1)
    acts = random_actions(50, np.random.default_rng(2))      # a tensor
    assert np.array_equal(R.rollout(core, h0, acts), offline_rollout(core, h0[0], acts).numpy())   # it takes a 1-D state


def test_rollout_fixed_and_held_columns():
    import torch
    from project5_symmetry.analysis.run_replay import random_actions
    core = _core()
    pred = list(range(147)) + [151, 152, 153]               # vision and touch; intero 147-149 and odour 150 input
    hold = np.full(154, 0.5, np.float32)
    acts = random_actions(30, np.random.default_rng(4))
    h0 = R.initial_state(core, 0)
    hungry = {147: 0.8, 148: 0.1, 149: 0.3}
    thirsty = {147: 0.1, 148: 0.8, 149: 0.3}
    H1, X1 = R.rollout(core, h0, acts, pred, hold, hungry, return_inputs=True)
    H2, X2 = R.rollout(core, h0, acts, pred, hold, thirsty, return_inputs=True)
    assert np.allclose(X1[:, 147:150], [0.8, 0.1, 0.3]) and np.allclose(X2[:, 147:150], [0.1, 0.8, 0.3])
    assert np.allclose(X1[:, 150], 0.5)                     # odour held at its last real value
    W = core.W_out.detach()
    assert np.allclose(X1[0, pred], torch.sigmoid(torch.as_tensor(h0) @ W.t())[0, pred].numpy(), atol=1e-6)
    assert np.allclose(X1[1, pred], torch.sigmoid(torch.from_numpy(H1[:1]) @ W.t())[0, pred].numpy(), atol=1e-6)
    assert not np.allclose(H1, H2)                          # the fixed block reaches the state
    with torch.no_grad():
        core.rnn.cell.weight_ih[:, 147:150] = 0             # known negative: a network blind to the block
    assert np.allclose(R.rollout(core, h0, acts, pred, hold, hungry), R.rollout(core, h0, acts, pred, hold, thirsty))
    with pytest.raises(ValueError):
        R.rollout(core, h0, acts, pred, None, hungry)       # odour neither predicted, fixed nor held


# ---------------------------------------------------------------- P1b and the P2 order index (20 Nov 2026)
_STEP = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])


def _walk(n, seed, side=18):
    rng = np.random.default_rng(seed)
    p, h, out = rng.integers(1, side + 1, 2), 0, []
    for _ in range(n):
        if rng.random() < 0.3:
            h = (h + rng.choice([1, 3])) % 4
        q = p + _STEP[h]
        if (q >= 1).all() and (q <= side).all():
            p = q
        out.append(p.copy())
    return np.array(out)


def _decoder(code, n_paths=100):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    P = np.concatenate([_walk(200, s) for s in range(n_paths)])
    H = code(P)
    sc = StandardScaler().fit(H)
    keys, lab = np.unique(P, axis=0, return_inverse=True)
    knn = KNeighborsClassifier(n_neighbors=R.K_NN).fit(sc.transform(H), lab.ravel())

    def decode(X):
        pr = knn.predict_proba(X)
        return keys[pr.argmax(1)], pr.max(1)
    return sc, decode


def _codes():
    from project5_symmetry.analysis.srsa_reference import place_code
    rng = np.random.default_rng(0)
    c = rng.uniform(1, 18, size=(300, 2))
    noise = lambda P: 0.05 * np.random.default_rng(len(P)).normal(size=(len(P), 300))   # noqa: E731
    folded = lambda P: place_code(P, c, 2.4, 'C2') + noise(P)                           # noqa: E731
    partial = lambda P: place_code(P, c, 2.4, 'C2') + 0.25 * place_code(P, c, 2.4) + noise(P)   # noqa: E731
    return folded, partial


def _teleport(P, p, seed):
    """A walk that jumps to the half-turn image of its current cell with probability p per step."""
    from project5_symmetry.analysis.run_phase_decoding import rot180
    rng = np.random.default_rng(seed)
    P, flip, out = P.copy(), False, []
    for x in P:
        flip ^= rng.random() < p
        out.append(rot180(x[None], 18)[0] if flip else x)
    return np.array(out)


def test_p1b_ambiguity_alone_gives_no_excess():
    folded, _ = _codes()
    sc, decode = _decoder(folded)
    wake = [sc.transform(folded(_walk(200, 1000 + s))) for s in range(20)]
    off = [sc.transform(folded(_walk(200, 2000 + s))) for s in range(20)]
    e = R.conditioned_excess(decode, off, wake, 'c2')
    assert e['p1b_expected'] > 0.1                          # the folded code is ambiguous: wake jumps to twins
    assert abs(e['p1b_excess']) < 0.03


def test_p1b_replay_between_merged_places_gives_excess():
    _, partial = _codes()
    sc, decode = _decoder(partial)
    wake = [sc.transform(partial(_walk(200, 1000 + s))) for s in range(20)]
    calm = [sc.transform(partial(_walk(200, 2000 + s))) for s in range(20)]
    jumpy = [sc.transform(partial(_teleport(_walk(200, 2000 + s), 0.2, s))) for s in range(20)]
    e0, e1 = R.conditioned_excess(decode, calm, wake, 'c2'), R.conditioned_excess(decode, jumpy, wake, 'c2')
    assert abs(e0['p1b_excess']) < 0.03
    assert e1['p1b_excess'] > 0.05


@pytest.mark.xfail(strict=True, reason='P1b fails this negative control (20 Nov 2026): conditioning on the decoded '
                   'source mixes steps truly at the source with steps the decoder put on the twin, and that mix '
                   'depends on which side of the orbit the path occupies. Seven stratifications were tried; '
                   'a walk confined to one corner read +0.07 to +0.18 with no replay. Kept as a record.')
def test_p1b_occupancy_alone_gives_no_excess():
    from project5_symmetry.analysis.srsa_reference import place_code
    c = np.random.default_rng(0).uniform(1, 18, size=(300, 2))
    code = lambda P: (place_code(P, c, 2.4, 'C2') + 0.05 * place_code(P, c, 2.4)       # noqa: E731
                      + 0.05 * np.random.default_rng(len(P) + int(P.sum())).normal(size=(len(P), 300)))
    sc, decode = _decoder(code)
    wake = [sc.transform(code(_walk(200, 1000 + s))) for s in range(40)]
    corner = [sc.transform(code(_walk(200, 4000 + s, side=7))) for s in range(20)]
    assert abs(R.conditioned_excess(decode, corner, wake, 'c2')['p1b_excess']) < 0.03


def test_order_index_known_answers():
    rng = np.random.default_rng(0)
    walk = _walk(200, 3)
    assert R.ordered_adjacency(walk, None, rng) > 0.5
    assert R.ordered_adjacency(np.tile([[5, 5]], (200, 1)), None, rng) == 0.0                 # does not move
    box = np.random.default_rng(1).integers(5, 7, size=(200, 2))                              # 2 x 2 cells
    assert abs(R.ordered_adjacency(box, None, rng)) < 0.05
    iid = np.random.default_rng(2).integers(1, 19, size=(200, 2))
    assert abs(R.ordered_adjacency(iid, None, rng)) < 0.05
    # a walk with twin teleports keeps its order in the quotient
    assert R.ordered_adjacency(_teleport(walk, 0.2, 0), 'c2', rng) > 0.4
    # a path that mostly stays and sometimes steps between two neighbouring cells (the untrained pattern):
    # version 1 read it as less ordered than chance; version 2 reads near 0
    stay = np.array(([[5, 5]] * 30 + [[5, 6]] * 10) * 5)
    assert abs(R.ordered_adjacency(stay, None, rng)) < 0.05
    sticky = np.repeat(_walk(40, 5), 5, axis=0)                 # an ordered walk that dwells 5 steps per cell
    assert R.ordered_adjacency(sticky, None, rng) > 0.4


# ---------------------------------------------------------------- P1c: retention along a path (predictions/P1c.json)
def _side_code(n_loops, T, amp, q, seed, n_classes=2, dims=40):
    """Synthetic states: a shared place component, plus amp * v[side] while the side is held. In the open loop
    the side is lost for good with probability q per step (q = 0: held). Returns wake training data and the
    open-loop and wake arrays of retention_along_path."""
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(n_classes, dims))
    place = lambda n: rng.normal(size=(n, dims))                        # noqa: E731  (look-alike places)
    noise = lambda shape: rng.normal(size=shape)                        # noqa: E731
    s_fit = rng.integers(0, n_classes, 20_000)
    H_fit = place(20_000) + amp * V[s_fit] + noise((20_000, dims))
    side = rng.integers(0, n_classes, n_loops)
    held = np.ones((n_loops, T), bool)
    if q > 0:
        loss = rng.geometric(q, n_loops)                                # first step without the side
        held = np.arange(1, T + 1)[None, :] < loss[:, None]
    S = np.repeat(side[:, None], T, 1)
    base = rng.normal(size=(n_loops, T, dims))
    OX = base + amp * V[S] * held[..., None] + noise((n_loops, T, dims))
    WX = base + amp * V[S] + noise((n_loops, T, dims))
    return H_fit, s_fit, OX, S, WX, S, n_classes


def _lambda(amp, q, seed=0, n_loops=2000, T=60):
    H, s, OX, OS, WX, WS, k = _side_code(n_loops, T, amp, q, seed)
    sc, clf = R.fit_side_decoder(H, s)
    return R.retention_along_path(sc, clf, OX, OS, WX, WS, k)


def test_p1c_holding_code_gives_no_drift():
    out = _lambda(amp=0.8, q=0.0)
    assert out['p1c_eligible'] and out['p1c_lambda'] < 0.01


@pytest.mark.parametrize('q', [0.02, 0.05, 0.1])
def test_p1c_recovers_a_known_forgetting_rate(q):
    out = _lambda(amp=0.8, q=q)
    assert out['p1c_lambda'] == pytest.approx(-np.log(1 - q), rel=0.2)


def test_p1c_ambiguity_alone_gives_no_drift():
    out = _lambda(amp=0.1, q=0.0)        # amp 0.06 (first version) gave a wake margin of 0.073, below eligibility
    assert 0.1 <= out['p1c_acc_wake'] - out['p1c_chance'] <= 0.25     # a weakly encoded side, still eligible
    assert out['p1c_lambda'] < 0.02


def test_p1c_track_mask_known_answers():
    """Exploratory P1c-track: an all-true mask gives the P1c result; masking out the steps after the loss
    leaves a code that holds side wherever it is scored, so lambda is about 0."""
    H, s, OX, OS, WX, WS, k = _side_code(2000, 60, 0.8, 0.05, 0)
    sc, clf = R.fit_side_decoder(H, s)
    full = R.retention_along_path(sc, clf, OX, OS, WX, WS, k)
    same = R.retention_along_path(sc, clf, OX, OS, WX, WS, k, open_mask=np.ones(OS.shape, bool))
    assert same['p1c_lambda'] == pytest.approx(full['p1c_lambda'], abs=1e-9)
    rng = np.random.default_rng(0)
    loss = rng.geometric(0.05, 2000)
    H2, s2, OX2, OS2, WX2, WS2, _ = _side_code(2000, 60, 0.8, 0.0, 1)
    held = np.arange(1, 61)[None, :] < loss[:, None]
    OX2 = np.where(held[..., None], OX2, rng.normal(size=OX2.shape))   # after the loss: a state off the code
    sc2, clf2 = R.fit_side_decoder(H2, s2)
    assert R.retention_along_path(sc2, clf2, OX2, OS2, WX2, WS2, k)['p1c_lambda'] > 0.03
    assert R.retention_along_path(sc2, clf2, OX2, OS2, WX2, WS2, k, open_mask=held)['p1c_lambda'] < 0.01


def test_p1_sign_convention_with_planted_avoidance():
    """P1's excess is offline minus wake: offline paths that flip to the quarter-turn image less often than wake
    paths give a negative excess (planted avoidance), and the independent counter of p1_sign_check agrees with
    jump_stats on every path."""
    from project7_retention.analysis import p1_sign_check as C
    rng = np.random.default_rng(0)

    def flipping(rate, n=20, L=200, seed=0):
        r = np.random.default_rng(seed)
        out = []
        for _ in range(n):
            w, k, path = _walk(L, int(r.integers(1e6))), 0, []
            for x in w:
                if r.random() < rate:
                    k = (k + int(r.integers(1, 4))) % 4
                y = x[None]
                for _ in range(k):
                    y = C.rot90(y)
                path.append(y[0])
            out.append(np.array(path))
        return out
    wake, off = flipping(0.3, seed=1), flipping(0.1, seed=2)
    pool = lambda P: sum(R.jump_stats(D, 'c4', rng)['partner_jumps'] for D in P) / sum(len(D) - 1 for D in P)   # noqa: E731
    assert pool(off) - pool(wake) < -0.1
    for D in wake + off:
        assert C.count(D)['partner'] == R.jump_stats(D, 'c4', rng)['partner_jumps']
        assert C.count(D)['jumps'] == R.jump_stats(D, 'c4', rng)['jumps']
